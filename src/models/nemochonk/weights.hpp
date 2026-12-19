// The NemoChonk checkpoint as the engine loads it.
//
// A checkpoint is either Mistral's consolidated safetensors directory or a
// llama.cpp GGUF file (the MTP head then lives in a second GGUF file). Both
// are read through this interface, which answers in the tensor names and
// layout the engine was written against: the safetensors checkpoint's.
#pragma once

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::nemochonk {

class WeightSource {
public:
  virtual ~WeightSource() = default;

  /// `n` values of a small tensor (a norm, a bias, a logit vector) as float.
  [[nodiscard]] virtual std::vector<float> Floats(std::string_view name,
                                                  std::size_t n) const = 0;

  /// `rows` rows of `cols` values from row `row0`, rounded to bf16.
  virtual void Bf16Rows(std::string_view name, std::size_t row0,
                        std::size_t rows, std::size_t cols,
                        std::uint16_t* out) const = 0;

  /// One vector of `n` values rounded to bf16.
  [[nodiscard]] std::vector<std::uint16_t> Bf16(std::string_view name,
                                                std::size_t n) const {
    std::vector<std::uint16_t> out(n);
    Bf16Rows(name, 0, 1, n, out.data());
    return out;
  }

  /// An MXFP4 payload in the engine's storage: a name ending in `.weight` is
  /// `bytes` of packed 4-bit codes (element 2i in the low nibble of byte i),
  /// one ending in `.weight_scale` is one E8M0 byte per 32 weights, row-major.
  [[nodiscard]] virtual std::vector<std::uint8_t> Expert(
      std::string_view name, std::size_t bytes) const = 0;

  /// The three stream weights a wide-residual read sums, as the engine uses
  /// them (the checkpoint's sigmoid applied).
  virtual void ReadWeights(std::string_view logit, float mix[3]) const = 0;

  /// The keep and gain a wide-residual write applies to the three streams, as
  /// the engine uses them.
  virtual void WriteWeights(std::string_view connection, float keep[3],
                            float gain[3]) const = 0;
};

/// True when `path` names a GGUF checkpoint file rather than a directory.
[[nodiscard]] bool IsGgufCheckpoint(const std::string& path);

/// The native context of a GGUF checkpoint, or 0 when it states none.
[[nodiscard]] std::uint32_t GgufContext(const core::GgufReader& reader);

/// The native context of a checkpoint: `max_position_embeddings` of
/// params.json, or the GGUF's `nemochonk.context_length`; 0 when unknown.
[[nodiscard]] std::uint32_t CheckpointContext(const std::string& path);

/// Opens a checkpoint. `mtp_path` is the MTP head's GGUF for a GGUF
/// checkpoint, empty for a directory (whose MTP layer is inside it). Throws
/// std::runtime_error naming what is wrong.
[[nodiscard]] std::unique_ptr<WeightSource> OpenCheckpoint(
    const std::string& path, const std::string& mtp_path);

}  // namespace gufo::models::nemochonk
