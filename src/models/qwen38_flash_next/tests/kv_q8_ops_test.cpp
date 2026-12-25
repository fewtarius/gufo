// The q8_0 K/V cache: what the writers store and what the readers read.
//
// Every check runs the same inputs through two caches, one in f16 and one in
// q8_0, and compares the results. The format only changes how a K/V value is
// stored, so the two must agree to the codec's block step and no further: an
// error larger than one block step means a writer or a reader disagrees about
// the layout, not that the cache is lossy.
//
// Coverage: StoreKv (decode round trip), PrepareAttention (decoded packed rows
// against the f16 rows, queries and gates bitwise), the two readers over the
// same rows, and RerotateKeys (a packed cache rotated to a target rope scaling
// against a packed cache built with that scaling directly).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/kv_format.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/runtime/quant/kv_codec/codec.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace codec = gufo::core::kv_codec;
namespace qfn = gufo::models::qwen4exp;
using qfn::KvFormat;

namespace {

// The model's full-attention geometry: 24 query heads over 2 KV heads,
// head_dim 256, 4-token selection blocks.
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kQWidth = kHeads * kDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
constexpr std::uint32_t kRotary = 64;
constexpr float kTheta = 1e7F;
constexpr float kEps = 1e-6F;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] const T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float magnitude) {
  std::vector<float> host(count);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < count; ++i) {
    const float unit =
        static_cast<float>(NextRandom(&state) >> 8) / 8388608.0F - 1.0F;
    host[i] = unit * magnitude;
  }
  return host;
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(),
                     source.size() * sizeof(T), hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> Download(const HipBuffer<T>* source, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(hipMemcpy(host.data(), source->get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "download");
  return host;
}

std::size_t CacheBytes(KvFormat format, std::uint32_t rows) {
  return static_cast<std::size_t>(rows) * qfn::KvRowBytes(kKvWidth, format);
}

/// A cache read back as the values attention sees.
std::vector<float> DecodeCache(const HipBuffer<std::byte>& cache,
                               std::uint32_t rows, KvFormat format) {
  const std::vector<std::byte> bytes = Download(&cache, cache.bytes());
  const std::size_t row_bytes = qfn::KvRowBytes(kKvWidth, format);
  std::vector<float> values(static_cast<std::size_t>(rows) * kKvWidth);
  if (format == KvFormat::kF16) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      __half value = __float2half(0.0F);
      std::memcpy(&value, bytes.data() + i * sizeof(__half), sizeof(__half));
      values[i] = __half2float(value);
    }
    return values;
  }
  for (std::uint32_t row = 0; row < rows; ++row) {
    codec::DecodeRow(
        std::span<const std::byte>(bytes.data() + row * row_bytes, row_bytes),
        codec::RowCodec::kQ8_0,
        std::span<float>(values.data() + std::size_t(row) * kKvWidth,
                         kKvWidth));
  }
  return values;
}

/// Largest magnitude in each 32-value block.
std::vector<float> BlockPeaks(const std::vector<float>& values) {
  std::vector<float> peaks(values.size() / codec::kBlockElements, 0.0F);
  for (std::size_t i = 0; i < values.size(); i += codec::kBlockElements) {
    float peak = 0.0F;
    for (std::size_t j = 0; j < codec::kBlockElements; ++j) {
      peak = std::max(peak, std::abs(values[i + j]));
    }
    peaks[i / codec::kBlockElements] = peak;
  }
  return peaks;
}

/// One block step is peak/127, so a stored value lands within half of it; the
/// f16 row a packed row is compared against adds at most one binary16 ulp.
void CheckPacked(const std::vector<float>& packed,
                 const std::vector<float>& exact, double steps,
                 const char* label) {
  const auto peaks = BlockPeaks(exact);
  double worst = 0.0, budget_max = 0.0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    const double step = peaks[i / codec::kBlockElements] / 127.0;
    const double budget = steps * step + std::abs(exact[i]) / 1024.0;
    const double error = std::abs(packed[i] - exact[i]);
    worst = std::max(worst, error);
    budget_max = std::max(budget_max, budget);
    if (error > budget) {
      throw std::runtime_error(std::string(label) + " moved by " +
                               std::to_string(error) + " at element " +
                               std::to_string(i) + ", budget " +
                               std::to_string(budget));
    }
  }
  std::cout << "  " << label << ": max error " << worst << " of " << budget_max
            << " (" << steps << " step)\n";
}

/// A packed V row perturbs the output by its own quantisation, and a packed K
/// row adds score noise to the softmax weights.
void CheckOutput(const std::vector<float>& packed,
                 const std::vector<float>& exact, const char* label) {
  double scale = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    scale = std::max(scale, static_cast<double>(std::abs(exact[i])));
    worst =
        std::max(worst, static_cast<double>(std::abs(packed[i] - exact[i])));
  }
  const double budget = 0.02 * scale + 1e-4;
  std::cout << "  " << label << ": max error " << worst << " of " << scale
            << " (budget " << budget << ")\n";
  if (worst > budget) {
    throw std::runtime_error(std::string(label) +
                             " diverged: " + std::to_string(worst) + " over " +
                             std::to_string(budget));
  }
}

qfn::YarnRope Yarn(float factor) {
  return qfn::MakeYarnRope({.factor = factor, .original_context = 262144}, 64,
                           kTheta);
}

/// StoreKv must give the row back.
void CheckStoreRoundTrip(std::uint32_t n, std::uint32_t start) {
  const std::size_t elements = static_cast<std::size_t>(n) * kKvWidth;
  const auto values = MakeValues(elements, 271, 2.0F);
  HipBuffer<float> source(elements);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&source, values);
  Upload(&pos, std::vector<std::uint32_t>{start});
  const std::uint32_t rows = start + n + 1;
  HipBuffer<std::byte> cache(CacheBytes(KvFormat::kQ8_0, rows));
  q::StoreKv(source.get(), cache.get(), n, kKvWidth, pos.get(), nullptr,
             KvFormat::kQ8_0);
  CheckHip(hipDeviceSynchronize(), "store ready");
  const auto decoded = DecodeCache(cache, rows, KvFormat::kQ8_0);
  std::cout << "q8_0 store round trip n=" << n << " start=" << start << ":\n";
  for (std::uint32_t row = start; row < start + n; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * kKvWidth;
    const std::size_t first = static_cast<std::size_t>(row - start) * kKvWidth;
    CheckPacked(std::vector<float>(decoded.begin() + base,
                                   decoded.begin() + base + kKvWidth),
                std::vector<float>(values.begin() + first,
                                   values.begin() + first + kKvWidth),
                0.5, "row");
  }
}

/// One packed input into two caches: f16 and q8_0.
struct Preparation {
  HipBuffer<float> packed, q_gamma, k_gamma, query16, gate16, query_q8, gate_q8;
  HipBuffer<std::byte> k16, v16, k_q8, v_q8;
  HipBuffer<std::uint32_t> pos;
  std::uint32_t n{0}, start{0}, rows{0}, stride{0};

  Preparation(std::uint32_t tokens, std::uint32_t first,
              const qfn::YarnRope& yarn)
      : packed(std::size_t(tokens) * 2 * (kQWidth + kKvWidth)),
        q_gamma(kDim),
        k_gamma(kDim),
        query16(std::size_t(tokens) * kQWidth),
        gate16(std::size_t(tokens) * kQWidth),
        query_q8(std::size_t(tokens) * kQWidth),
        gate_q8(std::size_t(tokens) * kQWidth),
        k16(CacheBytes(KvFormat::kF16, first + tokens + 2)),
        v16(CacheBytes(KvFormat::kF16, first + tokens + 2)),
        k_q8(CacheBytes(KvFormat::kQ8_0, first + tokens + 2)),
        v_q8(CacheBytes(KvFormat::kQ8_0, first + tokens + 2)),
        pos(1),
        n(tokens),
        start(first),
        rows(first + tokens + 2),
        stride(2 * (kQWidth + kKvWidth)) {
    Upload(&packed, MakeValues(packed.bytes() / sizeof(float), 17, 4.0F));
    auto qg = MakeValues(kDim, 37, 0.5F);
    auto kg = MakeValues(kDim, 91, 0.5F);
    for (auto& x : qg) {
      x += 1.0F;
    }
    for (auto& x : kg) {
      x += 1.0F;
    }
    Upload(&q_gamma, qg);
    Upload(&k_gamma, kg);
    Upload(&pos, std::vector<std::uint32_t>{first});
    const auto prepare = [&](KvFormat format, float* query, float* gate,
                             void* k, void* v) {
      if (!q::PrepareAttention(packed.get(), stride, q_gamma.get(),
                               k_gamma.get(), query, gate, k, v, n, kHeads,
                               kKvHeads, kDim, kRotary, pos.get(), kTheta, kEps,
                               nullptr, nullptr, true, yarn, {}, format))
        throw std::runtime_error("preparation rejected the geometry");
    };
    prepare(KvFormat::kF16, query16.get(), gate16.get(), k16.get(), v16.get());
    prepare(KvFormat::kQ8_0, query_q8.get(), gate_q8.get(), k_q8.get(),
            v_q8.get());
    CheckHip(hipDeviceSynchronize(), "preparation ready");
  }
};

void CheckPreparation(std::uint32_t n, std::uint32_t start,
                      const qfn::YarnRope& yarn = {}) {
  Preparation p(n, start, yarn);
  const std::size_t count = std::size_t(n) * kQWidth;
  if (Download(&p.query16, count) != Download(&p.query_q8, count))
    throw std::runtime_error("q8_0 preparation changed the queries");
  if (Download(&p.gate16, count) != Download(&p.gate_q8, count))
    throw std::runtime_error("q8_0 preparation changed the gates");
  std::cout << "q8_0 preparation n=" << n << " start=" << start
            << " yarn=" << yarn.enabled << ":\n";
  CheckPacked(DecodeCache(p.k_q8, p.rows, KvFormat::kQ8_0),
              DecodeCache(p.k16, p.rows, KvFormat::kF16), 0.5, "keys");
  CheckPacked(DecodeCache(p.v_q8, p.rows, KvFormat::kQ8_0),
              DecodeCache(p.v16, p.rows, KvFormat::kF16), 0.5, "values");
}

/// Both readers over the rows Preparation wrote.
void CheckReaders(std::uint32_t n, std::uint32_t start) {
  Preparation p(n, start, {});
  const std::size_t count = std::size_t(n) * kQWidth;
  std::cout << "q8_0 readers n=" << n << " start=" << start << ":\n";

  HipBuffer<float> wmma16(count), wmma_q8(count);
  if (!q::WmmaCausalAttention(p.query16.get(), p.gate16.get(), p.k16.get(),
                              p.v16.get(), nullptr, 0, wmma16.get(), n, start,
                              kHeads, kKvHeads, kDim, kRatio, nullptr, false,
                              KvFormat::kF16))
    throw std::runtime_error("f16 WMMA attention rejected the geometry");
  if (!q::WmmaCausalAttention(p.query_q8.get(), p.gate_q8.get(), p.k_q8.get(),
                              p.v_q8.get(), nullptr, 0, wmma_q8.get(), n, start,
                              kHeads, kKvHeads, kDim, kRatio, nullptr, false,
                              KvFormat::kQ8_0))
    throw std::runtime_error("q8_0 WMMA attention rejected the geometry");
  CheckHip(hipDeviceSynchronize(), "WMMA attention ready");
  CheckOutput(Download(&wmma_q8, count), Download(&wmma16, count),
              "WMMA attention");

  HipBuffer<float> dense16(count), dense_q8(count);
  // The reader takes the position from device memory, so the session's control
  // block is what a decode graph replays against.
  HipBuffer<std::uint32_t> position(1);
  Upload(&position, std::vector<std::uint32_t>{start});
  q::Attention(p.query16.get(), p.k16.get(), p.v16.get(), nullptr, 0,
               dense16.get(), nullptr, 1, n, position.get(), kHeads, kKvHeads,
               kDim, kRatio, nullptr, nullptr, nullptr, 0, 0, false, nullptr,
               nullptr, KvFormat::kF16);
  q::Attention(p.query_q8.get(), p.k_q8.get(), p.v_q8.get(), nullptr, 0,
               dense_q8.get(), nullptr, 1, n, position.get(), kHeads, kKvHeads,
               kDim, kRatio, nullptr, nullptr, nullptr, 0, 0, false, nullptr,
               nullptr, KvFormat::kQ8_0);
  CheckHip(hipDeviceSynchronize(), "attention ready");
  CheckOutput(Download(&dense_q8, count), Download(&dense16, count),
              "attention");
}

/// A packed cache rotated onto the target rope scaling stands where a packed
/// cache built with that scaling stands.
void CheckRerotation(std::uint32_t n, std::uint32_t start) {
  Preparation source(n, start, Yarn(1.5625F));
  Preparation target(n, start, Yarn(2.5F));
  // The kernel takes the slice's first row as the pointer and the row number
  // as the rope position, so the caller offsets the plane.
  auto* slice =
      source.k_q8.get() + static_cast<std::size_t>(start) *
                              qfn::KvRowBytes(kKvWidth, KvFormat::kQ8_0);
  q::RerotateKeys(slice, slice, start, n, kKvHeads, kDim, kRotary, 1, kTheta,
                  nullptr, Yarn(1.5625F), Yarn(2.5F), nullptr, KvFormat::kQ8_0);
  CheckHip(hipDeviceSynchronize(), "rerotation ready");
  std::cout << "q8_0 rerotation n=" << n << " start=" << start << ":\n";
  CheckPacked(DecodeCache(source.k_q8, source.rows, KvFormat::kQ8_0),
              DecodeCache(target.k_q8, target.rows, KvFormat::kQ8_0), 2.0,
              "rotated keys");
}

}  // namespace

int main() {
  try {
    CheckStoreRoundTrip(4, 0);
    CheckStoreRoundTrip(8, 4096);
    CheckPreparation(1, 0);
    CheckPreparation(8, 4096);
    CheckPreparation(8, 4096, Yarn(1.5625F));
    CheckReaders(8, 0);
    CheckReaders(8, 4096);
    CheckRerotation(8, 4096);
  } catch (const std::exception& e) {
    std::cerr << "q8_0 K/V check failed: " << e.what() << '\n';
    return 1;
  }
  std::cout << "Flash-Next q8_0 K/V checks passed.\n";
  return 0;
}
