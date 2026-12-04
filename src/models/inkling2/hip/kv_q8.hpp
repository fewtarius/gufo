// Device-side q8_0 K/V access for the Inkling 2 Mini attention paths.
//
// The numerics live in src/runtime/quant/kv_codec/kv_q8_device.hpp so the
// contract has one home for every model; this header only does Inkling's
// addressing and forwards to them.
//
// A K or V plane holds one row per (visit, position). Row `row` starts at
// element `row * kKvRowElements`, and within a row key-value head `kvh`
// occupies the 128 elements at `kvh * 128`. So every Inkling read is described
// by a row and an offset inside that row, which is exactly what decides the
// block: block `offset / 32`, coordinate `offset % 32`.
//
// The group loaders take an offset that is a multiple of 8 or 4 and therefore
// inside one block. Every Inkling read satisfies that: heads start at
// `kvh * 128` and the lane offsets inside a head are multiples of 4 or 8, and
// 4 and 8 both divide the 32-element block.
//
// See docs/kv-codec.md.
#ifndef GUFO_MODELS_INKLING2_HIP_KV_Q8_HPP_
#define GUFO_MODELS_INKLING2_HIP_KV_Q8_HPP_

#include "gufo/ext/kv_codec.hpp"
#include "src/models/inkling2/kv_format.hpp"

namespace gufo::models::inkling2::fast {

using Q8KvBlock = gufo::core::kv_codec::device::Q8KvBlock;
using gufo::core::kv_codec::device::DequantizeQ8Group;
using gufo::core::kv_codec::device::Q8KvClamp;
using gufo::core::kv_codec::device::Q8KvCode;
using gufo::core::kv_codec::device::Q8KvScale;

/// Blocks in one packed K or V row.
inline constexpr std::uint32_t kQ8KvBlocksPerRow = kKvRowElements / 32;

/// Bytes in one packed K or V row: 34 per 32 values.
inline constexpr std::size_t kQ8KvRowBytes =
    kQ8KvBlocksPerRow * sizeof(Q8KvBlock);

#if defined(__HIPCC__)

using gufo::core::kv_codec::device::WarpMaxAbs;

/// The block of `element` within row `row` of a packed plane.
[[nodiscard]] __device__ __forceinline__ const Q8KvBlock& KvQ8BlockAt(
    const void* plane, std::size_t row, std::size_t element) {
  return static_cast<const Q8KvBlock*>(
      plane)[row * kQ8KvBlocksPerRow + element / 32];
}

/// One element of a packed row as binary32, reconstructed through binary16 as
/// the codec's decode contract requires.
[[nodiscard]] __device__ __forceinline__ float KvQ8Float(const void* plane,
                                                         std::size_t row,
                                                         std::size_t element) {
  return gufo::core::kv_codec::device::Q8KvDequantize(
      KvQ8BlockAt(plane, row, element),
      static_cast<std::uint32_t>(element % 32));
}

/// Eight consecutive elements of a packed row as eight binary16 values in one
/// uint4. `element` must be a multiple of 8.
[[nodiscard]] __device__ __forceinline__ uint4
KvQ8LoadHalf8(const void* plane, std::size_t row, std::size_t element) {
  return DequantizeQ8Group(&KvQ8BlockAt(plane, row, element),
                           static_cast<std::uint32_t>(element % 32));
}

/// Four consecutive elements of a packed row as one binary16 pair, holding the
/// first two. `element` must be a multiple of 4.
[[nodiscard]] __device__ __forceinline__ __half2
KvQ8LoadHalf4(const void* plane, std::size_t row, std::size_t element) {
  const Q8KvBlock& block = KvQ8BlockAt(plane, row, element);
  const std::uint32_t offset = static_cast<std::uint32_t>(element % 32);
  const float scale = __half2float(block.scale);
  return __halves2half2(
      __float2half(static_cast<float>(block.values[offset]) * scale),
      __float2half(static_cast<float>(block.values[offset + 1]) * scale));
}

/// The producer primitives are the codec's: a block gathered from registers,
/// a warp's 32 lanes, or eight lanes' four values each.
using gufo::core::kv_codec::device::Q8KvStoreGroup;
using gufo::core::kv_codec::device::Q8KvStoreQuad;
using gufo::core::kv_codec::device::Q8KvStoreWarp;

#endif  // defined(__HIPCC__)

}  // namespace gufo::models::inkling2::fast

#endif  // GUFO_MODELS_INKLING2_HIP_KV_Q8_HPP_
