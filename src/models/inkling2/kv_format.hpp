// The storage format of one Inkling 2 Mini attention K/V row.
//
// A row is the 8 key-value heads of one visit for one token: 8 x 128 = 1024
// values. F16 stores each value as a binary16; q8_0 stores each group of 32
// values as one binary16 scale and 32 signed codes, which is 53.125% of the
// F16 bytes. The format and the numeric rules that let attention read a packed
// row back are the shared codec's: see docs/kv-codec.md and
// src/runtime/quant/kv_codec/.
//
// Inkling holds K/V for all 48 visits of every token (8 global visits that keep
// the whole history and 40 sliding-window visits that keep 1024 rows), so the
// cache is the part of a session that grows with the context, and q8_0 is what
// lets a long context fit at all.
//
// Host and device: the enum has no dependency a kernel cannot carry.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace gufo::models::inkling2 {

/// Values of one K or V row: n_head_kv x head_dim.
inline constexpr std::uint32_t kKvRowElements = 1024;

enum class KvCacheType : std::uint8_t {
  kF16,
  kQ8_0,
};

/// Bytes one K or V row occupies in `type`.
[[nodiscard]] constexpr std::size_t KvRowBytes(KvCacheType type) noexcept {
  // 34 bytes per 32 values: a binary16 scale and 32 signed codes.
  return type == KvCacheType::kQ8_0 ? (kKvRowElements / 32) * 34
                                    : kKvRowElements * 2;
}

/// The format an operator asked for. A null or empty `value` is F16, which is
/// the default everywhere. Anything other than `f16` or `q8_0` throws, so a
/// typo is refused at model load instead of silently running the wrong path.
[[nodiscard]] KvCacheType ParseKvCacheType(const char* value);

/// The environment variable `ParseKvCacheType` reads.
inline constexpr const char* kKvCacheTypeEnv = "INKLING_KV_CACHE_TYPE";

/// The format's name, as the cache identity and the load log spell it. The
/// cache identity carries it so a checkpoint written by a q8_0 session is never
/// restored into an f16 one, or the reverse.
[[nodiscard]] constexpr const char* KvCacheTypeName(KvCacheType type) noexcept {
  return type == KvCacheType::kQ8_0 ? "q8_0" : "f16";
}

}  // namespace gufo::models::inkling2
