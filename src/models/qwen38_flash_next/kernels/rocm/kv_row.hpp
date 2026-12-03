// Device-side K/V row access for the Flash-Next attention paths.
//
// A K or V plane holds one row per position. Row `row` starts at value
// `row * row_elements`, and within a row key-value head `kvh` occupies the
// `head_dim` values at `kvh * head_dim`. In f16 that is a plain binary16
// pointer walk; in q8_0 the row is a sequence of 34-byte blocks and the
// element decides the block. Both formats are read through this header so the
// attention kernels differ in one `if constexpr` and nowhere else.
//
// The numerics live in src/core/kv_codec/kv_q8_device.hpp so the contract has
// one home for every model; this header only does Flash-Next's addressing.
//
// Every group load here takes an offset that is a multiple of 8 and therefore
// inside one 32-element block: heads start at `kvh * 256`, the lane offsets
// inside a head are multiples of 8, and 8 divides 32.
//
// See docs/kv-codec.md.
#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KV_ROW_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KV_ROW_HPP_

#include <cstddef>
#include <cstdint>

#include "src/models/qwen38_flash_next/kv_format.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hip_vector_types.h>

#include "gufo/ext/kv_codec.hpp"
#endif

namespace gufo::models::qwen38_flash_next::rocm {

#if defined(__HIPCC__)

using Q8KvBlock = gufo::core::kv_codec::device::Q8KvBlock;
using gufo::core::kv_codec::device::DequantizeQ8Group;
using gufo::core::kv_codec::device::Q8KvClamp;
using gufo::core::kv_codec::device::Q8KvCode;
using gufo::core::kv_codec::device::Q8KvDequantize;
using gufo::core::kv_codec::device::Q8KvScale;
using gufo::core::kv_codec::device::Q8KvStoreWarp;
using gufo::core::kv_codec::device::WarpMaxAbs;

/// The block holding `element` of `row` in a packed plane.
[[nodiscard]] __device__ __forceinline__ const Q8KvBlock& KvQ8BlockAt(
    const void* plane, std::size_t row, std::size_t element,
    std::uint32_t row_elements) {
  return static_cast<const Q8KvBlock*>(plane)
      [row * (row_elements / kKvBlockElements) +
       element / kKvBlockElements];
}

/// The block holding `element` of `row` in a packed plane, for writing.
[[nodiscard]] __device__ __forceinline__ Q8KvBlock* KvQ8MutableBlockAt(
    void* plane, std::size_t row, std::size_t element,
    std::uint32_t row_elements) {
  return static_cast<Q8KvBlock*>(plane) +
         row * (row_elements / kKvBlockElements) +
         element / kKvBlockElements;
}

/// Eight consecutive values of `row` as eight binary16 values in one uint4.
/// `element` must be a multiple of 8.
template<KvFormat kFormat>
[[nodiscard]] __device__ __forceinline__ uint4 LoadKvGroup(
    const void* plane, std::size_t row, std::size_t element,
    std::uint32_t row_elements) {
  if constexpr (kFormat == KvFormat::kQ8_0) {
    const Q8KvBlock& block = KvQ8BlockAt(plane, row, element, row_elements);
    return DequantizeQ8Group(
        &block, static_cast<std::uint32_t>(element % kKvBlockElements));
  }
  uint4 packed;
  __builtin_memcpy(&packed,
                   static_cast<const __half*>(plane) +
                       row * row_elements + element,
                   sizeof(packed));
  return packed;
}

/// One value of `row` as binary32. A packed value is reconstructed through
/// binary16, as the codec's decode contract requires.
template<KvFormat kFormat>
[[nodiscard]] __device__ __forceinline__ float LoadKvElement(
    const void* plane, std::size_t row, std::size_t element,
    std::uint32_t row_elements) {
  if constexpr (kFormat == KvFormat::kQ8_0) {
    const Q8KvBlock& block = KvQ8BlockAt(plane, row, element, row_elements);
    return Q8KvDequantize(block,
                          static_cast<std::uint32_t>(element % kKvBlockElements));
  }
  return __half2float(static_cast<const __half*>(plane)[row * row_elements +
                                                       element]);
}

/// Stores one 32-element block: each lane holds the value of one element and
/// `lane` is that element's index inside the block.
///
/// `element_base` is the block's first element. The lanes of one warp fill
/// exactly one block, and all 32 lanes must reach the call: the scale is a warp
/// reduction, so a divergent warp would reduce over whatever the inactive lanes
/// held.
template<KvFormat kFormat>
__device__ __forceinline__ void StoreKvBlockWarp(void* plane,
                                                 std::size_t row,
                                                 std::size_t element_base,
                                                 std::uint32_t row_elements,
                                                 float value,
                                                 std::uint32_t lane) {
  if constexpr (kFormat == KvFormat::kQ8_0) {
    Q8KvStoreWarp(KvQ8MutableBlockAt(plane, row, element_base, row_elements),
                  value, lane);
  } else {
    static_cast<__half*>(plane)[row * row_elements + element_base + lane] =
        __float2half(value);
  }
}

#endif  // defined(__HIPCC__)

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KV_ROW_HPP_
