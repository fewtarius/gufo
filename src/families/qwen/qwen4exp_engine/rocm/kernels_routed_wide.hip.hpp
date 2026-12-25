#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_WIDE_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_WIDE_HIP_HPP_

// Routed expert entry points that Laguna S 2.1 asks of the shared kernels: a
// wider Q8_0 tile for the down projection and the paired gate/up launch with
// a selectable tile width and an output scale. Private to
// kernels_gemm.hip.cpp, which includes this at the end of its translation
// unit so the kernels these launch are already defined.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

// Experimental 128-row-per-tile variant of RoutedF16Gemm for Q8_0 only,
// bypassing the tile width cap RoutedF16Gemm's dispatch enforces for that
// type. Laguna-only for now; promote into RoutedF16Gemm's dispatch if it
// proves out, since other Q8_0 MoE models (Flash-Next) may benefit too.
bool RoutedF16GemmQ8Wide(const void* w, const __half* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, const float* swiglu_gate,
                         float* out, __half* out_half, std::size_t m,
                         std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 2;
  if (m == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, kBN, kBK>),
                     grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds,
                     rows_in, rows_out, swiglu_gate, out, out_half, m, k, k);
  return true;
}

// Paired gate/up launch on the shared routed F16 GEMM kernel, with a
// selectable tile width and an output scale.
//
// The two projections share one launch and never materialize the gate
// output; `out_scale` multiplies the F32 result before it is narrowed to
// F16, so a caller whose inputs carry a quantization scale can divide it
// back out without a separate pass.
template<int BN>
bool LaunchRoutedGatedF16(const void* gate, const void* up, WeightType type,
                          const __half* x, const std::int32_t* tiles,
                          std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream,
                          float out_scale) {
  // K-quant weights need complete 256-element superblocks.
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  constexpr int kRows = 64;
  const dim3 grid(static_cast<unsigned int>((m + kRows - 1) / kRows), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kQ4_K, BN>), grid,
                         dim3(kThreads), 0, stream, gate, up, x, tiles,
                         pad_bounds, rows_in, rows_out, out, m, k, k,
                         out_scale);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kQ5_K, BN>), grid,
                         dim3(kThreads), 0, stream, gate, up, x, tiles,
                         pad_bounds, rows_in, rows_out, out, m, k, k,
                         out_scale);
      return true;
    default:
      return false;
  }
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, std::uint32_t tile_rows,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        float out_scale) {
  switch (tile_rows) {
    case 256:
      return LaunchRoutedGatedF16<256>(gate, up, type, x, tiles, n_tiles,
                                       pad_bounds, rows_in, rows_out, out, m, k,
                                       stream, out_scale);
    case 128:
      return LaunchRoutedGatedF16<128>(gate, up, type, x, tiles, n_tiles,
                                       pad_bounds, rows_in, rows_out, out, m, k,
                                       stream, out_scale);
    case 64:
      return LaunchRoutedGatedF16<64>(gate, up, type, x, tiles, n_tiles,
                                      pad_bounds, rows_in, rows_out, out, m, k,
                                      stream, out_scale);
    default:
      return false;
  }
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_WIDE_HIP_HPP_
