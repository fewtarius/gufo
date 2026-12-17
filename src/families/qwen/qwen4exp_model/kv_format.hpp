// The storage format of one qwen4exp attention K/V row.
//
// A row is the 2 key-value heads of one token: 2 x 256 = 512 values. F16
// stores each value as a binary16; q8_0 stores each group of 32 values as one
// binary16 scale and 32 signed codes, which is 53.125% of the F16 bytes. The
// format and the numeric rules that let attention read a packed row back are
// the shared codec's: see docs/kv-codec.md and src/runtime/quant/kv_codec/.
//
// Flash-Next and Qwen4-35B-A3B keep K/V for every full-attention layer
// of every token, so the
// cache is the part of a session that grows with the context: 12 full-attention
// layers x 2 planes x 512 values is 24 MiB per 1024 tokens in f16 and 12.75 MiB
// in q8_0.
//
// The selection is QWEN_KV_CACHE_TYPE, the variable the Qwen extension already
// reads: this is a Qwen model and an operator setting it means "store the K/V
// rows packed" whichever of the two extensions serves the file.
//
// Host and device: the header has no dependency a kernel cannot carry.
#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_KV_FORMAT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_KV_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::qwen4exp {

/// Values one q8_0 block holds.
inline constexpr std::uint32_t kKvBlockElements = 32;

/// Bytes one q8_0 block occupies: a binary16 scale and 32 signed codes.
inline constexpr std::size_t kKvBlockBytes = 34;

enum class KvFormat : std::uint8_t {
  kF16,
  kQ8_0,
};

/// Bytes one K or V row of `elements` values occupies in `format`.
///
/// A packed row needs a whole number of blocks; the geometry the kernels
/// accept (2 x 256) divides evenly. Any other shape throws, so a packed row
/// can never be declared short and read past its end.
[[nodiscard]] constexpr std::size_t KvRowBytes(std::uint32_t elements,
                                               KvFormat format) {
  if (format == KvFormat::kQ8_0) {
    if (elements % kKvBlockElements != 0) {
      throw std::invalid_argument(
          "q8_0 K/V rows must hold a whole number of 32-element blocks");
    }
    return static_cast<std::size_t>(elements / kKvBlockElements) *
           kKvBlockBytes;
  }
  return static_cast<std::size_t>(elements) * sizeof(std::uint16_t);
}

/// True when rows are stored as packed blocks rather than halves.
[[nodiscard]] constexpr bool KvFormatIsPacked(KvFormat format) noexcept {
  return format == KvFormat::kQ8_0;
}

/// The format a stored ordinal names.
///
/// A serialized header carries the format as a `std::uint32_t`; the only other
/// value this build writes is 0, so 0 is f16. A value from another build is
/// compared as an ordinal by the reader before it is interpreted here, so this
/// maps it to the default rather than throwing inside a size computation.
[[nodiscard]] constexpr KvFormat KvFormatFromOrdinal(
    std::uint32_t value) noexcept {
  return value == static_cast<std::uint32_t>(KvFormat::kQ8_0) ? KvFormat::kQ8_0
                                                              : KvFormat::kF16;
}

/// The format an operator asked for.
///
/// A null or empty `value` is F16, which is the default everywhere. Anything
/// other than `f16` or `q8_0` throws, so a typo is refused at model load
/// instead of silently running the wrong path.
[[nodiscard]] KvFormat ParseKvFormat(const char* value);

/// The environment variable `ParseKvFormat` reads.
inline constexpr const char* kKvCacheTypeEnv = "QWEN_KV_CACHE_TYPE";

/// The format `kKvCacheTypeEnv` selects.
[[nodiscard]] KvFormat KvFormatFromEnvironment();

/// The format's name, as the cache identity and the load log spell it. The
/// cache identity carries it so a checkpoint written by a q8_0 session is
/// never restored into an f16 one, or the reverse.
[[nodiscard]] constexpr const char* KvFormatName(KvFormat format) noexcept {
  return format == KvFormat::kQ8_0 ? "q8_0" : "f16";
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_KV_FORMAT_HPP_
