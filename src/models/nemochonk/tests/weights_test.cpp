// weights_test DIR GGUF MTP [profile]: the GGUF view of a checkpoint against
// the safetensors view the engine was written for. The two must agree exactly
// where the conversion is lossless (MXFP4 experts, the F32 and BF16 tensors,
// the reordered GDP projections) and within Q8_0's rounding where it is not.
#include "../weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../shape.hpp"
#include "../text.hpp"

using namespace gufo::models::nemochonk;
using gufo::core::GgufReader;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.substr(0, 240).c_str());
  }
}

struct Error {
  double relative{0};
  double absolute{0};
};

Error Compare(const std::vector<float>& a, const std::vector<float>& b) {
  Error e;
  if (a.size() != b.size())
    return {1e9, 1e9};
  double scale = 0;
  for (const float v : b)
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
    e.absolute = std::max(e.absolute, d);
    e.relative = std::max(e.relative, d);
  }
  e.relative = scale > 0 ? e.relative / scale : e.relative;
  return e;
}

std::vector<float> Widen(const std::vector<std::uint16_t>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint32_t u = static_cast<std::uint32_t>(v[i]) << 16;
    float f = 0;
    std::memcpy(&f, &u, sizeof(f));
    out[i] = f;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: %s DIR GGUF MTP\n", argv[0]);
    return 2;
  }
  const auto dir = OpenCheckpoint(argv[1], "");
  const auto gguf = OpenCheckpoint(argv[2], argv[3]);

  const auto rows = [](const WeightSource& f, const std::string& name,
                       std::size_t n, std::size_t cols) {
    std::vector<std::uint16_t> out(n * cols);
    f.Bf16Rows(name, 0, n, cols, out.data());
    return Widen(out);
  };

  // Names that are lossless in the GGUF: F32 or BF16 there, BF16 in the
  // checkpoint.
  const struct {
    const char* name;
    std::size_t rows, cols;
  } exact[] = {
      {"norm.weight", 1, D},
      {"mtp_norm_e.weight", 1, D},
      {"mtp_norm_h.weight", 1, D},
      {"mtp_norm.weight", 1, D},
      {"layers.0.attention.q_conv1d.weight", GH * KD, 4},
      {"layers.0.attention.k_conv1d.weight", GH * HP * KD, 4},
      {"layers.0.attention.v_conv1d.weight", GH * HP * VD, 4},
      {"layers.0.attention.o_norm.weight", 1, GOUT},
      {"layers.0.attention.decay.dt_bias", 1, GH},
      {"layers.0.attention_norm.weight", 1, D},
      {"layers.1.ffn_norm.weight", 1, D},
      {"layers.5.gate.weight", 64, D},
      {"layers.5.router_biases", 1, NE},
      {"layers.5.routed_expert_norm.weight", 1, LAT},
      {"layers.5.attention.indexer.q_input_norm.weight", 1, D},
      {"layers.5.attention.indexer.q_input_norm.bias", 1, D},
      {"layers.5.attention.indexer.k_norm.weight", 1, ID},
      {"layers.5.attention.indexer.k_norm.bias", 1, ID},
      {"layers.5.attention.indexer.weights_proj.weight", IH, D},
      {"mtp_layers.0.attention_norm.weight", 1, D},
      {"mtp_layers.0.ffn_norm.weight", 1, D},
      {"mtp_layers.0.shortcut_moe_pre_norm.weight", 1, D},
      {"mtp_layers.0.routed_expert_norm.weight", 1, LAT},
  };
  for (const auto& e : exact) {
    const auto a = rows(*dir, e.name, e.rows, e.cols);
    const auto b = rows(*gguf, e.name, e.rows, e.cols);
    const Error err = Compare(a, b);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "%s exact (rel %.3g)", e.name,
                  err.relative);
    Check(err.relative <= 1e-6, msg);
  }

  // The quantized tensors: the same shape and values within Q8_0's rounding.
  const struct {
    const char* name;
    std::size_t rows, cols;
  } approx[] = {
      {"tok_embeddings.weight", 16, D},
      {"output.weight", 16, D},
      {"layers.1.ffn.ffn.w1.weight", 64, D},
      {"layers.1.ffn.ffn.w2.weight", 64, DENSE_FFN},
      {"layers.5.routed_expert_down_proj.weight", 64, D},
      {"layers.5.routed_expert_up_proj.weight", 64, LAT},
      {"layers.5.shared_experts.w1.weight", 64, D},
      {"layers.0.attention.wq.weight", 64, D},
      {"layers.0.attention.wk.weight", 64, D},
      {"layers.0.attention.wv.weight", 64, D},
      {"layers.0.attention.wo.weight", 64, GOUT},
      {"layers.0.attention.wo_gate.weight", 64, D},
      {"layers.0.attention.w_decay.weight", 1, D},
      {"layers.0.attention.w_beta.weight", GH * HP, D},
      {"layers.5.attention.wq.weight", 64, D},
      {"layers.5.attention.wo.weight", 64, QH * HD},
      {"layers.5.attention.indexer.wq_b.weight", 64, D},
      {"mtp_linear.weight", 64, 2 * D},
  };
  for (const auto& e : approx) {
    const auto a = rows(*dir, e.name, e.rows, e.cols);
    const auto b = rows(*gguf, e.name, e.rows, e.cols);
    const Error err = Compare(a, b);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "%s q8 (rel %.3g abs %.3g)", e.name,
                  err.relative, err.absolute);
    Check(err.relative <= 0.02, msg);
  }

  // The MXFP4 experts: the GGUF repacked the checkpoint's own bytes, so the
  // engine's payloads must match bit for bit.
  for (const char* kind : {"w1", "w2"}) {
    for (const int e : {0, 17, 511}) {
      for (const char* suffix : {"weight", "weight_scale"}) {
        const std::string name = std::string("layers.5.experts.") +
                                 std::to_string(e) + "." + kind + "." + suffix;
        const std::size_t bytes =
            std::string(suffix) == "weight"
                ? (std::string(kind) == "w1"
                       ? static_cast<std::size_t>(EH) * LAT / 2
                       : static_cast<std::size_t>(LAT) * EH / 2)
                : (std::string(kind) == "w1"
                       ? static_cast<std::size_t>(EH) * LAT / 32
                       : static_cast<std::size_t>(LAT) * EH / 32);
        const auto a = dir->Expert(name, bytes);
        const auto b = gguf->Expert(name, bytes);
        Check(a == b, name + " mxfp4 payload matches the checkpoint");
      }
      const std::string mtp = std::string("mtp_layers.0.experts.") +
                              std::to_string(e) + ".w1.weight";
      const auto a = dir->Expert(mtp, static_cast<std::size_t>(EH) * LAT / 2);
      const auto b = gguf->Expert(mtp, static_cast<std::size_t>(EH) * LAT / 2);
      Check(a == b, mtp + " mxfp4 payload matches the checkpoint");
    }
  }

  // The decay rate: the GGUF stores -exp(A_log).
  {
    const auto a = dir->Floats("layers.0.attention.decay.A_log", GH);
    const auto b = gguf->Floats("layers.0.attention.decay.A_log", GH);
    double worst = 0;
    for (int i = 0; i < GH; ++i)
      worst = std::max(worst, std::fabs(std::exp(static_cast<double>(a[i])) -
                                        std::exp(static_cast<double>(b[i]))) /
                                  std::exp(static_cast<double>(a[i])));
    Check(worst <= 1e-3,
          "A_log round trips (rel " + std::to_string(worst) + ")");
  }

  // The wide-residual weights: the GGUF conversion stored them already scaled,
  // so the engine's values must match the checkpoint's formula.
  {
    const char* reads[] = {
        "wide_residual_readout.read_logit",
        "layers.0.attention_connection.reader.read_logit",
        "layers.1.ffn_connection.reader.read_logit",
        "layers.5.shortcut_moe_reader.read_logit",
    };
    for (const char* name : reads) {
      float a[3], b[3];
      dir->ReadWeights(name, a);
      gguf->ReadWeights(name, b);
      double worst = 0;
      for (int i = 0; i < 3; ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
      Check(worst <= 1e-5, std::string(name) + " read mixes agree (" +
                               std::to_string(worst) + ")");
    }
    const char* writes[] = {
        "layers.0.attention_connection",
        "layers.1.ffn_connection",
    };
    for (const char* name : writes) {
      float ka[3], ga[3], kb[3], gb[3];
      dir->WriteWeights(name, ka, ga);
      gguf->WriteWeights(name, kb, gb);
      double worst_keep = 0, worst_gain = 0;
      for (int i = 0; i < 3; ++i) {
        worst_keep =
            std::max(worst_keep, std::fabs(static_cast<double>(ka[i]) - kb[i]));
        worst_gain =
            std::max(worst_gain, std::fabs(static_cast<double>(ga[i]) - gb[i]));
      }
      Check(worst_keep <= 5e-3, std::string(name) + " keep agrees (" +
                                    std::to_string(worst_keep) + ")");
      Check(worst_gain <= 1e-5, std::string(name) + " gain agrees (" +
                                    std::to_string(worst_gain) + ")");
    }
  }

  // The tokenizer built from the GGUF's metadata against the tekken.json one.
  {
    std::string why;
    const auto reader =
        GgufReader::OpenFile(argv[2], &why, {.allow_unsized_tensors = true});
    Check(reader != nullptr, "the GGUF opens: " + why);
    if (reader != nullptr) {
      const Tokenizer from_dir(std::string(argv[1]) + "/tekken.json");
      const Tokenizer from_gguf = Tokenizer::FromGguf(*reader);
      Check(from_dir.size() == from_gguf.size(),
            "tokenizer sizes agree (" + std::to_string(from_dir.size()) +
                " vs " + std::to_string(from_gguf.size()) + ")");
      const char* texts[] = {
          "Hello, world!",
          "The quick brown fox jumps over the lazy dog.",
          "1234567890 and some pünctuation—yes.",
          "<s>[INST] What is 2+2? [/INST]The answer is 4.</s>",
          "\n\n    indented\n    code\twith tabs",
      };
      for (const char* text : texts) {
        std::vector<std::int32_t> a, b;
        from_dir.Encode(text, &a);
        from_gguf.Encode(text, &b);
        Check(a == b, std::string("tokens agree for ") + text);
        std::vector<std::int32_t> ra = from_dir.EncodeRaw(text),
                                  rb = from_gguf.EncodeRaw(text);
        Check(ra == rb, std::string("raw tokens agree for ") + text);
      }
    }
  }

  // The native context the runner takes from the checkpoint.
  const auto dir_context = CheckpointContext(argv[1]);
  const auto gguf_context = CheckpointContext(argv[2]);
  Check(dir_context == 1048576 && gguf_context == 1048576,
        "native context is 1048576 (dir " + std::to_string(dir_context) +
            ", gguf " + std::to_string(gguf_context) + ")");

  if (failures != 0) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("weights_test: GGUF view matches the safetensors checkpoint\n");
  return 0;
}
