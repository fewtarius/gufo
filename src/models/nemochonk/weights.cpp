#include "weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#include "engine.hpp"
#include "shape.hpp"
#include "third_party/inkling2/json.hpp"

namespace gufo::models::nemochonk {
namespace {

namespace json = ::nemochonk_text::json;

// GGML's MXFP4 storage type. Core's GgmlType predates it, so the reader hands
// such a tensor over unsized with the numeric type intact; the block layout is
// one E8M0 scale byte and 16 code bytes per 32 weights.
constexpr std::uint16_t kGgmlMxfp4 = 39;
constexpr std::size_t kMxfp4Block = 32, kMxfp4BlockBytes = 17;

// The layer pattern as blocks: each 'M' or '*' starts a block whose FFN, when
// the next character is '-' or 'E', lives in the sublayer that follows. A
// checkpoint names its tensors by sublayer index (params.json's n_layers is
// the sublayer count); a GGUF names them by block index.
struct Layout {
  static constexpr int kSlots = 96;  // 40 mixers plus their FFNs is 72
  int blocks{0};
  std::array<int, kSlots> mixer_sub{};
  std::array<int, kSlots> ffn_sub{};
  std::array<int, kSlots> mixer_block{};
  std::array<int, kSlots> ffn_block{};
  std::array<bool, kSlots> gdp{};
  std::array<bool, kSlots> moe{};
  std::array<bool, kSlots> dense{};

  Layout() {
    mixer_block.fill(-1);
    ffn_block.fill(-1);
    const std::string_view pattern = kLayerPattern;
    for (int sub = 0; sub < static_cast<int>(pattern.size());) {
      const char mixer = pattern[sub];
      if (mixer != 'M' && mixer != '*')
        throw std::logic_error(
            "nemochonk: layer pattern does not start with a mixer");
      const int b = blocks++;
      mixer_sub[b] = sub;
      gdp[b] = mixer == 'M';
      ffn_sub[b] = -1;
      mixer_block[sub] = b;
      int next = sub + 1;
      if (next < static_cast<int>(pattern.size()) &&
          (pattern[next] == 'E' || pattern[next] == '-')) {
        ffn_sub[b] = next;
        ffn_block[next] = b;
        moe[b] = pattern[next] == 'E';
        dense[b] = pattern[next] == '-';
        next += 1;
      }
      sub = next;
    }
  }
};

const Layout& ShapeLayout() {
  static const Layout layout;
  return layout;
}

// The pattern's block structure has to agree with the shapes the kernels are
// compiled for; a pattern edited without the kernels fails here rather than
// loading a layer into the wrong block.
static_assert(kLayerPattern.size() <= Layout::kSlots,
              "the layout table holds every sublayer");

template<class Fn>
void ParallelFor(int n, Fn&& fn) {
  if (n <= 1) {
    for (int i = 0; i < n; ++i)
      fn(i);
    return;
  }
  const unsigned hardware = std::thread::hardware_concurrency();
  const int workers = std::min<int>(n, std::max(1u, hardware));
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (int w = 0; w < workers; ++w)
    pool.emplace_back([&] {
      for (int i; (i = next++) < n;)
        fn(i);
    });
  for (auto& t : pool)
    t.join();
}

std::uint16_t ToBf16(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float FromBf16(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void SplitShape(const core::GgufTensorInfo& tensor, int* cols, int* rows,
                int* experts) {
  const auto& dims = tensor.dimensions;
  if (dims.empty())
    throw std::runtime_error("nemochonk: tensor " + std::string(tensor.name) +
                             " has no dimensions");
  *cols = static_cast<int>(dims[0]);
  *rows = dims.size() > 1 ? static_cast<int>(dims[1]) : 1;
  std::int64_t e = 1;
  for (std::size_t i = 2; i < dims.size(); ++i)
    e *= static_cast<std::int64_t>(dims[i]);
  *experts = static_cast<int>(e);
}

// ---- The safetensors checkpoint: Mistral's consolidated release ------------

class SafetensorsSource final : public WeightSource {
public:
  explicit SafetensorsSource(const std::string& dir) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
      if (entry.path().extension() == ".safetensors")
        Open(entry.path());
    }
    if (tensors_.empty())
      throw std::runtime_error("nemochonk: no safetensors files in " + dir);
  }
  ~SafetensorsSource() override {
    for (const auto& [p, n] : maps_)
      munmap(p, n);
  }
  SafetensorsSource(const SafetensorsSource&) = delete;

  std::vector<float> Floats(std::string_view name,
                            std::size_t n) const override {
    const Entry& e = Get(name);
    if (e.dtype == safetensors::Dtype::kF32) {
      if (n * sizeof(float) > e.bytes)
        throw SizeError(name, n, e);
      std::vector<float> out(n);
      std::memcpy(out.data(), e.data, n * sizeof(float));
      return out;
    }
    if (e.dtype != safetensors::Dtype::kBF16)
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " is not BF16 or F32");
    if (n * 2 > e.bytes)
      throw SizeError(name, n, e);
    const auto* raw = reinterpret_cast<const std::uint16_t*>(e.data);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = FromBf16(raw[i]);
    return out;
  }

  void Bf16Rows(std::string_view name, std::size_t row0, std::size_t rows,
                std::size_t cols, std::uint16_t* out) const override {
    const Entry& e = Get(name);
    if (e.dtype == safetensors::Dtype::kBF16) {
      if ((row0 + rows) * cols * 2 > e.bytes)
        throw SizeError(name, (row0 + rows) * cols, e);
      std::memcpy(out,
                  reinterpret_cast<const std::uint16_t*>(e.data) + row0 * cols,
                  rows * cols * 2);
      return;
    }
    if (e.dtype == safetensors::Dtype::kF32) {
      if ((row0 + rows) * cols * sizeof(float) > e.bytes)
        throw SizeError(name, (row0 + rows) * cols, e);
      const auto* raw = reinterpret_cast<const float*>(e.data) + row0 * cols;
      for (std::size_t i = 0; i < rows * cols; ++i)
        out[i] = ToBf16(raw[i]);
      return;
    }
    throw std::runtime_error("nemochonk: " + std::string(name) +
                             " is not BF16 or F32");
  }

  std::vector<std::uint8_t> Expert(std::string_view name,
                                   std::size_t bytes) const override {
    const Entry& e = Get(name);
    if (e.bytes != bytes)
      throw SizeError(name, bytes / 2, e);
    std::vector<std::uint8_t> out(bytes);
    std::memcpy(out.data(), e.data, bytes);
    return out;
  }

  void ReadWeights(std::string_view logit, float mix[3]) const override {
    const auto v = Floats(logit, 3);
    for (int i = 0; i < 3; ++i)
      mix[i] = 1.f / (1.f + std::exp(-v[i]));
  }

  void WriteWeights(std::string_view connection, float keep[3],
                    float gain[3]) const override {
    const std::string c(connection);
    const auto k = Floats(c + ".writer.discount.retention_logit", 3);
    const auto g = Floats(c + ".writer.write_logit", 3);
    for (int i = 0; i < 3; ++i) {
      keep[i] = 1.f - .1f / (1.f + std::exp(k[i]));
      gain[i] = 2.f / (1.f + std::exp(-g[i]));
    }
  }

private:
  struct Entry {
    const std::byte* data{};
    std::size_t bytes{};
    safetensors::Dtype dtype{safetensors::Dtype::kU8};
  };

  std::runtime_error SizeError(std::string_view name, std::size_t elements,
                               const Entry& e) const {
    return std::runtime_error("nemochonk: " + std::string(name) + " size " +
                              std::to_string(elements) + " does not fit " +
                              std::to_string(e.bytes) + " bytes");
  }

  const Entry& Get(std::string_view name) const {
    const auto it = tensors_.find(std::string(name));
    if (it == tensors_.end())
      throw std::runtime_error("nemochonk: no tensor " + std::string(name));
    return it->second;
  }

  void Open(const std::filesystem::path& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st))
      throw std::runtime_error("nemochonk: cannot open " + path.string());
    void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
      throw std::runtime_error("nemochonk: cannot map " + path.string());
    maps_.emplace_back(p, st.st_size);
    const auto* base = static_cast<const std::byte*>(p);
    const auto header =
        safetensors::Parse({base, static_cast<std::size_t>(st.st_size)});
    for (const auto& t : header.tensors) {
      tensors_[t.name] = {base + header.payload_offset + t.begin,
                          static_cast<std::size_t>(t.end - t.begin), t.dtype};
    }
  }

  std::vector<std::pair<void*, std::size_t>> maps_;
  std::unordered_map<std::string, Entry> tensors_;
};

// ---- The GGUF checkpoint: llama.cpp's conversion of the release ------------

class GgufSource final : public WeightSource {
public:
  GgufSource(const std::string& path, const std::string& mtp_path) {
    const core::GgufOpenOptions open{.allow_unsized_tensors = true};
    std::string error;
    trunk_ = core::GgufReader::OpenFile(path, &error, open);
    if (trunk_ == nullptr)
      throw std::runtime_error("nemochonk: cannot open " + path + ": " + error);
    CheckArchitecture(*trunk_, path);
    layout_ = &ShapeLayout();
    const auto blocks =
        trunk_->GetMetadataUint32("nemochonk.block_count").value_or(0);
    if (blocks == static_cast<std::uint32_t>(layout_->blocks)) {
      // The MTP head was exported to its own GGUF: the last block of that file.
      if (mtp_path.empty())
        throw std::runtime_error("nemochonk: " + path +
                                 " has no MTP layer; pass the MTP head's GGUF "
                                 "(--mtp-model)");
      mtp_ = core::GgufReader::OpenFile(mtp_path, &error, open);
      if (mtp_ == nullptr)
        throw std::runtime_error("nemochonk: cannot open " + mtp_path + ": " +
                                 error);
      CheckArchitecture(*mtp_, mtp_path);
      const auto mblocks =
          mtp_->GetMetadataUint32("nemochonk.block_count").value_or(0);
      if (mblocks < 2 || mtp_->FindTensor("blk." + std::to_string(mblocks - 1) +
                                          ".nextn.eh_proj.weight") == nullptr)
        throw std::runtime_error("nemochonk: " + mtp_path +
                                 " is not an MTP head GGUF");
      mtp_block_ = static_cast<int>(mblocks) - 1;
      mtp_reader_ = mtp_.get();
    } else if (blocks == static_cast<std::uint32_t>(layout_->blocks) + 1) {
      // The MTP head is the last block of the same file.
      mtp_block_ = layout_->blocks;
      if (trunk_->FindTensor("blk." + std::to_string(mtp_block_) +
                             ".nextn.eh_proj.weight") == nullptr)
        throw std::runtime_error("nemochonk: " + path +
                                 " declares a block the MTP head is not in");
      mtp_reader_ = trunk_.get();
    } else {
      throw std::runtime_error(
          "nemochonk: " + path + " has " + std::to_string(blocks) +
          " blocks; this build serves " + std::to_string(layout_->blocks));
    }
  }

  std::vector<float> Floats(std::string_view name,
                            std::size_t n) const override;
  void Bf16Rows(std::string_view name, std::size_t row0, std::size_t rows,
                std::size_t cols, std::uint16_t* out) const override;
  std::vector<std::uint8_t> Expert(std::string_view name,
                                   std::size_t bytes) const override;
  void ReadWeights(std::string_view logit, float mix[3]) const override;
  void WriteWeights(std::string_view connection, float keep[3],
                    float gain[3]) const override;

private:
  enum class Kind {
    kPlain,
    kGdpK,
    kGdpV,
    kGdpBeta,
    kConvQ,
    kConvK,
    kConvV,
    kAlog,
    kReadLogit,
    kWriteLogit,
    kRetention,
    kExpertWeight,
    kExpertScale,
  };

  struct Ref {
    const core::GgufTensorInfo* tensor{};
    Kind kind{Kind::kPlain};
    int cols{0};
    int rows{0};
    int experts{1};
    int nth{0};
  };

  static void CheckArchitecture(const core::GgufReader& reader,
                                const std::string& path) {
    const auto arch = reader.GetMetadataString("general.architecture");
    if (!arch || *arch != "nemochonk")
      throw std::runtime_error("nemochonk: " + path +
                               " is not a NemoChonk GGUF");
  }

  const core::GgufReader* ReaderFor(std::string_view name) const {
    if (name.starts_with("mtp_layers.0.") || name.starts_with("mtp_"))
      return mtp_reader_;
    return trunk_.get();
  }

  Ref Resolve(std::string_view name) const;

  // Rows the tensor offers, per kind.
  static std::size_t OutputRows(const Ref& r) {
    switch (r.kind) {
      case Kind::kConvQ:
        return GH * KD;
      case Kind::kConvK:
        return GH * HP * KD;
      case Kind::kConvV:
        return GH * HP * VD;
      default:
        return static_cast<std::size_t>(r.rows);
    }
  }

  // Row `j` of the engine's matrix in the GGUF tensor: the GGUF conversion
  // reorders the Householder updates of the GDP mixer so each update runs
  // over every head, and the engine reads the checkpoint's head-major order.
  static std::size_t SourceRow(const Ref& r, std::size_t j) {
    const auto gdp = [](std::size_t j, int dim) {
      const std::size_t c = j % dim;
      const std::size_t p = (j / dim) % HP;
      const std::size_t h = j / (static_cast<std::size_t>(dim) * HP);
      return (p * GH + h) * dim + c;
    };
    switch (r.kind) {
      case Kind::kGdpK:
        return gdp(j, KD);
      case Kind::kGdpV:
        return gdp(j, VD);
      case Kind::kGdpBeta:
        return (j % HP) * GH + j / HP;
      case Kind::kConvQ:
        return j;
      case Kind::kConvK:
        return static_cast<std::size_t>(GH * KD) + gdp(j, KD);
      case Kind::kConvV:
        return static_cast<std::size_t>(GH * KD * (1 + HP)) + gdp(j, VD);
      default:
        return j;
    }
  }

  static void RowToFloat(core::GgmlType type, const std::byte* src, float* dst,
                         std::size_t cols);
  static std::size_t RowBytes(const Ref& r);

  std::unique_ptr<core::GgufReader> trunk_, mtp_;
  const core::GgufReader* mtp_reader_{nullptr};
  const Layout* layout_{nullptr};
  int mtp_block_{0};
};

void GgufSource::RowToFloat(core::GgmlType type, const std::byte* src,
                            float* dst, std::size_t cols) {
  if (type == core::GgmlType::kF32) {
    std::memcpy(dst, src, cols * sizeof(float));
    return;
  }
  if (type == core::GgmlType::kBF16) {
    for (std::size_t i = 0; i < cols; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, sizeof(bits));
      dst[i] = FromBf16(bits);
    }
    return;
  }
  if (!quant::DequantizeRow(type, src, dst, cols))
    throw std::runtime_error("nemochonk: GGUF tensor storage type " +
                             std::to_string(static_cast<std::uint16_t>(type)) +
                             " cannot be read");
}

std::size_t GgufSource::RowBytes(const Ref& r) {
  const std::size_t bytes = core::EncodedSizeBytes(r.tensor->type, r.cols);
  if (bytes == 0)
    throw std::runtime_error(
        "nemochonk: tensor " + std::string(r.tensor->name) + " type " +
        std::to_string(static_cast<std::uint16_t>(r.tensor->type)) +
        " cannot be read");
  return bytes;
}

GgufSource::Ref GgufSource::Resolve(std::string_view name) const {
  const auto plain = [&](const core::GgufReader* reader,
                         const std::string& tensor) {
    const auto* t = reader->FindTensor(tensor);
    if (t == nullptr)
      throw std::runtime_error("nemochonk: the GGUF has no tensor " + tensor +
                               " for " + std::string(name));
    Ref ref;
    ref.tensor = t;
    SplitShape(*t, &ref.cols, &ref.rows, &ref.experts);
    return ref;
  };
  const auto with = [&](const Ref& ref, Kind kind) {
    Ref out = ref;
    out.kind = kind;
    return out;
  };
  const auto trunk = trunk_.get();

  // Global tensors.
  if (name == "tok_embeddings.weight")
    return plain(trunk, "token_embd.weight");
  if (name == "norm.weight")
    return plain(trunk, "output_norm.weight");
  if (name == "output.weight")
    return plain(trunk, "output.weight");
  if (name == "wide_residual_readout.read_logit")
    return with(plain(trunk, "hc_head_read.weight"), Kind::kReadLogit);

  const core::GgufReader* reader = ReaderFor(name);
  if (name == "mtp_linear.weight")
    return plain(reader,
                 "blk." + std::to_string(mtp_block_) + ".nextn.eh_proj.weight");
  if (name == "mtp_norm_e.weight")
    return plain(reader,
                 "blk." + std::to_string(mtp_block_) + ".nextn.enorm.weight");
  if (name == "mtp_norm_h.weight")
    return plain(reader,
                 "blk." + std::to_string(mtp_block_) + ".nextn.hnorm.weight");
  if (name == "mtp_norm.weight")
    return plain(reader, "blk." + std::to_string(mtp_block_) +
                             ".nextn.shared_head_norm.weight");

  // Layer tensors: the checkpoint names them by sublayer, the GGUF by block.
  std::string_view rest;
  int block = -1;
  bool gdp = false;
  if (name.starts_with("mtp_layers.0.")) {
    rest = name.substr(std::string_view("mtp_layers.0.").size());
    block = mtp_block_;
    gdp = false;
  } else {
    const auto begin = std::string_view("layers.").size();
    const auto dot = name.find('.', begin);
    if (!name.starts_with("layers.") || dot == std::string_view::npos)
      throw std::runtime_error("nemochonk: unknown weight " +
                               std::string(name));
    int sub = 0;
    for (const char c : name.substr(begin, dot - begin)) {
      if (c < '0' || c > '9')
        throw std::runtime_error("nemochonk: unknown weight " +
                                 std::string(name));
      sub = sub * 10 + (c - '0');
    }
    if (sub < 0 || sub >= static_cast<int>(layout_->mixer_sub.size()))
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " has sublayer " + std::to_string(sub));
    rest = name.substr(dot + 1);
    if (rest.starts_with("attention")) {
      block = layout_->mixer_block[sub];
    } else {
      // A MoE block's FFN tensors carry the mixer's sublayer number; a dense
      // FFN has its own.
      const int mixer = layout_->mixer_block[sub];
      block =
          mixer >= 0 && layout_->moe[mixer] ? mixer : layout_->ffn_block[sub];
    }
    if (block < 0)
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " names a sublayer that holds no such tensor");
    gdp = layout_->gdp[block];
  }
  const std::string prefix = "blk." + std::to_string(block) + ".";
  const auto t = [&](std::string_view suffix) {
    return prefix + std::string(suffix);
  };

  // The wide-residual connections. The GGUF conversion already applied the
  // sigmoid and gain scales, so these come back through the inverse.
  if (rest == "attention_norm.weight")
    return plain(reader, t("attn_norm.weight"));
  if (rest == "attention_connection.reader.read_logit")
    return with(plain(reader, t("hc_attn_read.weight")), Kind::kReadLogit);
  if (rest == "attention_connection.writer.write_logit")
    return with(plain(reader, t("hc_attn_write.weight")), Kind::kWriteLogit);
  if (rest == "attention_connection.writer.discount.retention_logit")
    return with(plain(reader, t("hc_attn_mix.weight")), Kind::kRetention);
  if (rest == "ffn_norm.weight")
    return plain(reader, t("ffn_norm.weight"));
  if (rest == "ffn_connection.reader.read_logit")
    return with(plain(reader, t("hc_ffn_read.weight")), Kind::kReadLogit);
  if (rest == "ffn_connection.writer.write_logit")
    return with(plain(reader, t("hc_ffn_write.weight")), Kind::kWriteLogit);
  if (rest == "ffn_connection.writer.discount.retention_logit")
    return with(plain(reader, t("hc_ffn_mix.weight")), Kind::kRetention);
  if (rest == "shortcut_moe_pre_norm.weight")
    return plain(reader, t("ffn_pre_exp_norm.weight"));
  if (rest == "shortcut_moe_reader.read_logit")
    return with(plain(reader, t("hc_moe_read.weight")), Kind::kReadLogit);

  if (rest.starts_with("attention.")) {
    const auto suffix = rest.substr(std::string_view("attention.").size());
    if (gdp) {
      if (suffix == "wq.weight")
        return plain(reader, t("attn_q.weight"));
      if (suffix == "wk.weight")
        return with(plain(reader, t("attn_k.weight")), Kind::kGdpK);
      if (suffix == "wv.weight")
        return with(plain(reader, t("attn_v.weight")), Kind::kGdpV);
      if (suffix == "wo.weight")
        return plain(reader, t("attn_output.weight"));
      if (suffix == "wo_gate.weight")
        return plain(reader, t("attn_gate.weight"));
      if (suffix == "w_decay.weight")
        return plain(reader, t("ssm_alpha.weight"));
      if (suffix == "w_beta.weight")
        return with(plain(reader, t("ssm_beta.weight")), Kind::kGdpBeta);
      if (suffix == "q_conv1d.weight")
        return with(plain(reader, t("ssm_conv1d.weight")), Kind::kConvQ);
      if (suffix == "k_conv1d.weight")
        return with(plain(reader, t("ssm_conv1d.weight")), Kind::kConvK);
      if (suffix == "v_conv1d.weight")
        return with(plain(reader, t("ssm_conv1d.weight")), Kind::kConvV);
      if (suffix == "o_norm.weight")
        return plain(reader, t("ssm_norm.weight"));
      if (suffix == "decay.A_log")
        return with(plain(reader, t("ssm_a.weight")), Kind::kAlog);
      if (suffix == "decay.dt_bias")
        return plain(reader, t("ssm_dt.bias"));
      throw std::runtime_error("nemochonk: unknown GDP weight " +
                               std::string(name));
    }
    if (suffix == "wq.weight")
      return plain(reader, t("attn_q.weight"));
    if (suffix == "wk.weight")
      return plain(reader, t("attn_k.weight"));
    if (suffix == "wv.weight")
      return plain(reader, t("attn_v.weight"));
    if (suffix == "wo.weight")
      return plain(reader, t("attn_output.weight"));
    if (suffix == "indexer.q_input_norm.weight")
      return plain(reader, t("indexer.q_norm.weight"));
    if (suffix == "indexer.q_input_norm.bias")
      return plain(reader, t("indexer.q_norm.bias"));
    if (suffix == "indexer.wq_b.weight")
      return plain(reader, t("indexer.attn_q_b.weight"));
    if (suffix == "indexer.wk.weight")
      return plain(reader, t("indexer.attn_k.weight"));
    if (suffix == "indexer.k_norm.weight")
      return plain(reader, t("indexer.k_norm.weight"));
    if (suffix == "indexer.k_norm.bias")
      return plain(reader, t("indexer.k_norm.bias"));
    if (suffix == "indexer.weights_proj.weight")
      return plain(reader, t("indexer.proj.weight"));
    throw std::runtime_error("nemochonk: unknown MQA weight " +
                             std::string(name));
  }

  if (rest == "ffn.ffn.w1.weight")
    return plain(reader, t("ffn_up.weight"));
  if (rest == "ffn.ffn.w2.weight")
    return plain(reader, t("ffn_down.weight"));
  if (rest == "gate.weight")
    return plain(reader, t("ffn_gate_inp.weight"));
  if (rest == "router_biases")
    return plain(reader, t("exp_probs_b.bias"));
  if (rest == "routed_expert_down_proj.weight")
    return plain(reader, t("ffn_latent_down.weight"));
  if (rest == "routed_expert_up_proj.weight")
    return plain(reader, t("ffn_latent_up.weight"));
  if (rest == "routed_expert_norm.weight")
    return plain(reader, t("ffn_routed_norm.weight"));
  if (rest == "shared_experts.w1.weight")
    return plain(reader, t("ffn_up_shexp.weight"));
  if (rest == "shared_experts.w2.weight")
    return plain(reader, t("ffn_down_shexp.weight"));
  if (rest.starts_with("experts.")) {
    const auto dot = rest.find('.', std::string_view("experts.").size());
    if (dot == std::string_view::npos)
      throw std::runtime_error("nemochonk: unknown expert weight " +
                               std::string(name));
    int nth = 0;
    for (const char c :
         rest.substr(std::string_view("experts.").size(),
                     dot - std::string_view("experts.").size())) {
      if (c < '0' || c > '9')
        throw std::runtime_error("nemochonk: unknown expert weight " +
                                 std::string(name));
      nth = nth * 10 + (c - '0');
    }
    const auto suffix = rest.substr(dot + 1);
    const bool up = suffix.starts_with("w1.");
    if (!up && !suffix.starts_with("w2."))
      throw std::runtime_error("nemochonk: unknown expert weight " +
                               std::string(name));
    const bool scale = suffix.ends_with(".weight_scale");
    if (!scale && suffix != (up ? "w1.weight" : "w2.weight"))
      throw std::runtime_error("nemochonk: unknown expert weight " +
                               std::string(name));
    Ref ref =
        plain(reader, t(up ? "ffn_up_exps.weight" : "ffn_down_exps.weight"));
    ref.kind = scale ? Kind::kExpertScale : Kind::kExpertWeight;
    ref.nth = nth;
    if (nth < 0 || nth >= ref.experts)
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " names an expert the GGUF does not hold");
    return ref;
  }
  throw std::runtime_error("nemochonk: unknown weight " + std::string(name));
}

std::vector<float> GgufSource::Floats(std::string_view name,
                                      std::size_t n) const {
  const Ref r = Resolve(name);
  const std::size_t cols = static_cast<std::size_t>(r.cols);
  const std::size_t row_bytes = RowBytes(r);
  const auto* base = static_cast<const std::uint8_t*>(r.tensor->data);
  const auto row = [&](std::size_t i, float* dst) {
    RowToFloat(r.tensor->type,
               reinterpret_cast<const std::byte*>(base) + i * row_bytes, dst,
               cols);
  };
  switch (r.kind) {
    case Kind::kPlain: {
      if (n != static_cast<std::size_t>(r.rows) * cols)
        throw std::runtime_error(
            "nemochonk: " + std::string(name) + " has " +
            std::to_string(static_cast<std::size_t>(r.rows) * cols) +
            " values, not " + std::to_string(n));
      std::vector<float> out(n);
      for (std::size_t i = 0; i < static_cast<std::size_t>(r.rows); ++i)
        row(i, out.data() + i * cols);
      return out;
    }
    case Kind::kAlog: {
      // The conversion stores -exp(A_log); the GDP kernel applies the exp.
      if (n != cols || r.rows != 1)
        throw std::runtime_error("nemochonk: " + std::string(name) +
                                 " is not a decay vector");
      std::vector<float> out(n);
      row(0, out.data());
      for (auto& v : out)
        v = std::log(-v);
      return out;
    }
    case Kind::kReadLogit:
    case Kind::kWriteLogit:
    case Kind::kRetention:
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " is a residual weight, not a float vector");
    default:
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " is not a float vector");
  }
}

void GgufSource::Bf16Rows(std::string_view name, std::size_t row0,
                          std::size_t rows, std::size_t cols,
                          std::uint16_t* out) const {
  const Ref r = Resolve(name);
  if (cols != static_cast<std::size_t>(r.cols))
    throw std::runtime_error("nemochonk: " + std::string(name) + " has " +
                             std::to_string(r.cols) + " columns, not " +
                             std::to_string(cols));
  if (row0 + rows > OutputRows(r))
    throw std::runtime_error("nemochonk: " + std::string(name) + " has " +
                             std::to_string(OutputRows(r)) + " rows, not " +
                             std::to_string(row0 + rows));
  const std::size_t row_bytes = RowBytes(r);
  const auto type = r.tensor->type;
  const auto* base = static_cast<const std::uint8_t*>(r.tensor->data);
  const bool bf16 = type == core::GgmlType::kBF16 && r.kind == Kind::kPlain;
  ParallelFor(static_cast<int>(rows), [&](int i) {
    const std::size_t j = row0 + static_cast<std::size_t>(i);
    const std::size_t source = SourceRow(r, j);
    std::uint16_t* dst = out + static_cast<std::size_t>(i) * cols;
    const std::byte* src =
        reinterpret_cast<const std::byte*>(base) + source * row_bytes;
    if (bf16) {
      std::memcpy(dst, src, cols * sizeof(std::uint16_t));
      return;
    }
    thread_local std::vector<float> values;
    if (values.size() < cols)
      values.resize(cols);
    RowToFloat(type, src, values.data(), cols);
    for (std::size_t c = 0; c < cols; ++c)
      dst[c] = ToBf16(values[c]);
  });
}

void GgufSource::ReadWeights(std::string_view logit, float mix[3]) const {
  const Ref r = Resolve(logit);
  if (r.kind != Kind::kReadLogit || r.rows != 1 || r.cols != 3)
    throw std::runtime_error("nemochonk: " + std::string(logit) +
                             " is not a 3-stream read");
  RowToFloat(r.tensor->type, reinterpret_cast<const std::byte*>(r.tensor->data),
             mix, 3);
}

void GgufSource::WriteWeights(std::string_view connection, float keep[3],
                              float gain[3]) const {
  const std::string c(connection);
  // The conversion stores the write gains and the diagonal retention matrix
  // already scaled, so they are the engine's values directly.
  const Ref g = Resolve(c + ".writer.write_logit");
  if (g.kind != Kind::kWriteLogit || g.rows != 1 || g.cols != 3)
    throw std::runtime_error("nemochonk: " + c +
                             " has no 3-stream write weight");
  RowToFloat(g.tensor->type, reinterpret_cast<const std::byte*>(g.tensor->data),
             gain, 3);
  const Ref m = Resolve(c + ".writer.discount.retention_logit");
  if (m.kind != Kind::kRetention || m.rows != 3 || m.cols != 3)
    throw std::runtime_error("nemochonk: " + c +
                             " has no 3x3 retention matrix");
  const std::size_t row_bytes = RowBytes(m);
  float diag[9];
  for (std::size_t i = 0; i < 3; ++i)
    RowToFloat(
        m.tensor->type,
        reinterpret_cast<const std::byte*>(m.tensor->data) + i * row_bytes,
        diag + i * 3, 3);
  for (int i = 0; i < 3; ++i)
    keep[i] = diag[i * 3 + i];
}

std::vector<std::uint8_t> GgufSource::Expert(std::string_view name,
                                             std::size_t bytes) const {
  const Ref r = Resolve(name);
  if (r.kind != Kind::kExpertWeight && r.kind != Kind::kExpertScale)
    throw std::runtime_error("nemochonk: " + std::string(name) +
                             " is not an expert payload");
  const auto type = static_cast<std::uint16_t>(r.tensor->type);
  if (type != kGgmlMxfp4)
    throw std::runtime_error("nemochonk: expert tensor " +
                             std::string(r.tensor->name) + " is GGML type " +
                             std::to_string(type) +
                             "; only MXFP4 (39) experts are served");
  const std::size_t cols = static_cast<std::size_t>(r.cols);
  const std::size_t rows = static_cast<std::size_t>(r.rows);
  if (cols % kMxfp4Block != 0)
    throw std::runtime_error(
        "nemochonk: expert tensor " + std::string(r.tensor->name) + " has " +
        std::to_string(cols) + " columns, not a multiple of 32");
  const std::size_t blocks = cols / kMxfp4Block;
  const std::size_t row_bytes = blocks * kMxfp4BlockBytes;
  const std::size_t expert_bytes = rows * row_bytes;
  if (r.tensor->size_bytes < expert_bytes * static_cast<std::size_t>(r.experts))
    throw std::runtime_error("nemochonk: expert tensor " +
                             std::string(r.tensor->name) + " is truncated");
  const auto* base = static_cast<const std::uint8_t*>(r.tensor->data) +
                     static_cast<std::size_t>(r.nth) * expert_bytes;

  if (r.kind == Kind::kExpertScale) {
    if (bytes != rows * blocks)
      throw std::runtime_error("nemochonk: " + std::string(name) +
                               " scale is " + std::to_string(rows * blocks) +
                               " bytes, not " + std::to_string(bytes));
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t row = 0; row < rows; ++row) {
      const std::uint8_t* src = base + row * row_bytes;
      std::uint8_t* dst = out.data() + row * blocks;
      for (std::size_t b = 0; b < blocks; ++b)
        dst[b] = src[b * kMxfp4BlockBytes];
    }
    return out;
  }

  if (bytes != rows * blocks * kMxfp4Block / 2)
    throw std::runtime_error("nemochonk: " + std::string(name) + " weight is " +
                             std::to_string(rows * blocks * kMxfp4Block / 2) +
                             " bytes, not " + std::to_string(bytes));
  std::vector<std::uint8_t> out(bytes);
  for (std::size_t row = 0; row < rows; ++row) {
    const std::uint8_t* src = base + row * row_bytes;
    std::uint8_t* dst = out.data() + row * blocks * (kMxfp4Block / 2);
    for (std::size_t b = 0; b < blocks; ++b) {
      const std::uint8_t* qs = src + b * kMxfp4BlockBytes + 1;
      std::uint8_t* codes = dst + b * (kMxfp4Block / 2);
      // GGML holds element j and j + 16 in one byte; the engine's kernel reads
      // element 2i from the low nibble of byte i.
      for (int i = 0; i < 8; ++i)
        codes[i] = static_cast<std::uint8_t>((qs[2 * i] & 0x0f) |
                                             ((qs[2 * i + 1] & 0x0f) << 4));
      for (int i = 8; i < 16; ++i)
        codes[i] = static_cast<std::uint8_t>((qs[2 * i - 16] >> 4) |
                                             ((qs[2 * i - 15] >> 4) << 4));
    }
  }
  return out;
}

}  // namespace

bool IsGgufCheckpoint(const std::string& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec);
}

std::uint32_t GgufContext(const core::GgufReader& reader) {
  return reader.GetMetadataUint32("nemochonk.context_length").value_or(0);
}

std::uint32_t CheckpointContext(const std::string& path) {
  if (IsGgufCheckpoint(path)) {
    std::string error;
    const auto reader = core::GgufReader::OpenFile(
        path, &error, {.allow_unsized_tensors = true});
    return reader ? GgufContext(*reader) : 0;
  }
  std::ifstream in(std::filesystem::path(path) / "params.json");
  if (!in)
    return 0;
  const std::string text{std::istreambuf_iterator<char>(in), {}};
  json::Value root;
  if (!json::Parse(text, &root) || !root.IsObject())
    return 0;
  const auto* value = root.Find("max_position_embeddings");
  if (value == nullptr || value->IsString())
    return 0;
  return static_cast<std::uint32_t>(value->AsDouble());
}

std::unique_ptr<WeightSource> OpenCheckpoint(const std::string& path,
                                             const std::string& mtp_path) {
  if (IsGgufCheckpoint(path))
    return std::make_unique<GgufSource>(path, mtp_path);
  return std::make_unique<SafetensorsSource>(path);
}

}  // namespace gufo::models::nemochonk
