// Device-side q8_0 K/V access for the Inkling 2 Mini attention paths.
//
// The numerics live in src/core/kv_codec/kv_q8_device.hpp so the contract has
// one home for every model; this header only does Inkling's addressing and
// forwards to them.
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

/// Quantizes 32 values into one packed block.
///
/// `values` holds the group and `stride` is the gap between consecutive members
/// of it, so a caller whose group is contiguous in registers passes 1 and one
/// reading across a wider row passes that row's stride.
__device__ __forceinline__ void KvQ8StoreGroup(Q8KvBlock* dst,
                                               const float* values,
                                               std::size_t stride) {
  float amax = 0.0F;
#pragma unroll
  for (std::uint32_t i = 0; i < 32; ++i) {
    const float v = values[i * stride];
    amax = fmaxf(amax, fabsf(v));
  }
  const float scale = Q8KvScale(amax);
  dst->scale = __float2half(scale);
#pragma unroll
  for (std::uint32_t i = 0; i < 32; ++i) {
    dst->values[i] = Q8KvClamp(Q8KvCode(values[i * stride], scale));
  }
}

/// Quantizes one warp's 32 values into one packed block.
///
/// Each lane holds the value of one element, and `lane` is that element's index
/// within the block, so the lanes of one warp together fill exactly one block.
/// The block's scale is the warp's largest magnitude, which is why this needs a
/// whole warp: a caller whose lanes are not one block's worth has to gather the
/// group and use `KvQ8StoreGroup` instead.
///
/// All 32 lanes must reach this call. A divergent warp would reduce over
/// whatever the inactive lanes happened to hold.
__device__ __forceinline__ void KvQ8StoreWarp(Q8KvBlock* dst, float value,
                                              std::uint32_t lane) {
  const float scale = Q8KvScale(WarpMaxAbs(fabsf(value)));
  if (lane == 0) {
    dst->scale = __float2half(scale);
  }
  dst->values[lane] = Q8KvClamp(Q8KvCode(value, scale));
}

/// Quantizes eight lanes' four values each into one packed block.
///
/// `values` is the lane's four consecutive elements and `lane` the lane's own
/// index. A lane owns four elements and a block holds 32, so eight consecutive
/// lanes fill one block and `lane / 8` is which block that is; the scale is the
/// largest magnitude across those eight lanes.
///
/// `dst` is the block holding this lane's elements. All eight lanes of the
/// block must reach this call, and they must be in one warp: the reduction is a
/// warp shuffle, so a divergent warp would reduce over whatever the inactive
/// lanes happened to hold.
__device__ __forceinline__ void KvQ8StoreQuad(Q8KvBlock* dst,
                                              const float values[4],
                                              std::uint32_t lane) {
  float amax = 0.0F;
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    amax = fmaxf(amax, fabsf(values[i]));
  }
  // The eight lanes of one block are consecutive, so xoring the low three bits
  // keeps every exchange inside the block's own lanes.
  amax = fmaxf(amax, __shfl_xor(amax, 1));
  amax = fmaxf(amax, __shfl_xor(amax, 2));
  amax = fmaxf(amax, __shfl_xor(amax, 4));
  const float scale = Q8KvScale(amax);
  const std::uint32_t slot = lane & 7;
  if (slot == 0) {
    dst->scale = __float2half(scale);
  }
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    dst->values[slot * 4 + i] = Q8KvClamp(Q8KvCode(values[i], scale));
  }
}
#endif  // defined(__HIPCC__)

}  // namespace gufo::models::inkling2::fast

#endif  // GUFO_MODELS_INKLING2_HIP_KV_Q8_HPP_
