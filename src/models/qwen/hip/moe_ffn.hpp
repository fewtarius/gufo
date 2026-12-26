#ifndef GUFO_MODELS_QWEN_HIP_MOE_FFN_HPP_
#define GUFO_MODELS_QWEN_HIP_MOE_FFN_HPP_

#include "gufo/ext/experimental/hip_profile.hpp"
#include "gufo/ext/model_config.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace gufo::hip {

/// The mixture-of-experts feed-forward for one token.
///
/// The router picks `num_experts_used` of the `num_experts` routed experts
/// on the device; their outputs are scaled by the renormalized router
/// probability and summed with the shared expert's, scaled by the sigmoid
/// of its own gate.
///
/// `x` and `out` are the single token's normalized input and the feed-
/// forward's output. `scratch` holds the router's logits, the selected
/// experts and their outputs; `row` is the scratch row this token uses.
void MoeFfnToken(const models::QwenLayerWeights& layer,
                 const core::ModelConfig& config, const QwenMoeScratch& scratch,
                 std::uint32_t row, const float* x, float* out,
                 hipStream_t stream);

/// The same feed-forward for a run of consecutive tokens.
///
/// `x` is `[rows][hidden_size]` and `out` is `[rows][hidden_size]`, both
/// already normalized. The router, the shared expert and the combine each
/// run once for the whole run; the routed projections run once per tile,
/// where the tile width is the most a single gated projection can take for
/// the layer's weight format. Inside a tile every weight row a token reads
/// is read once for the whole tile, which is the reason this exists: walked
/// one token at a time, the same expert weights are fetched again for every
/// token that selects them.
///
/// Falls back to `MoeFfnToken` per row when the layer's formats have no
/// batched route. `rows` must not exceed the scratch's row count.
void MoeFfnBatch(const models::QwenLayerWeights& layer,
                 const core::ModelConfig& config, const QwenMoeScratch& scratch,
                 std::size_t rows, const float* x, float* out,
                 hipStream_t stream, hipblasHandle_t blas = nullptr);

/// One gated routed projection: the gate and up of each selected expert in a
/// single pass over the token's input. `rows` is the gate weight's row count,
/// `k` the input width, `tokens` the run length. Returns non-zero when the
/// format has no gated kernel, which is what `GatedRouteSupported` decides.
inline int LaunchGatedMoe(core::GgmlType type, const void* gate, const void* up,
                          const float* x, const std::int32_t* ids, float* out,
                          int rows, int k, int tokens, int experts, int used,
                          hipStream_t stream) {
  return qwen4exp_mmq_moe_gated_vec(static_cast<int>(type), gate, up, x, ids,
                                    out, rows, k, tokens, experts, used,
                                    stream);
}

/// One down projection through the vector route: one slot row per token and
/// one expert per row, launched a tile at a time by the caller.
inline int LaunchDownVectorMoe(core::GgmlType type, const void* weights,
                               const float* x, const std::int32_t* ids,
                               float* out, int rows, int k, int tokens,
                               int experts, int used, hipStream_t stream) {
  return qwen4exp_mmq_moe_vec(static_cast<int>(type), weights, x, ids, out,
                              rows, k, tokens, experts, used, stream, nullptr,
                              nullptr);
}

/// One down projection through the grouped matrix route. Returns non-zero
/// when the format has no matrix kernel, which is what `DownMatrixSupported`
/// decides.
inline int LaunchMatrixMoe(core::GgmlType type, const void* weights,
                           const float* x, const std::int32_t* ids, float* out,
                           int rows, int k, int tokens, int experts, int used,
                           hipStream_t stream) {
  switch (type) {
    case core::GgmlType::kQ4_K:
      return qwen4exp_mmq_q4_K_moe_raw(weights, x, ids, out, rows, k, tokens,
                                       experts, used, stream);
    case core::GgmlType::kQ5_K:
      return qwen4exp_mmq_q5_K_moe_raw(weights, x, ids, out, rows, k, tokens,
                                       experts, used, stream);
    case core::GgmlType::kQ5_1:
      return qwen4exp_mmq_q5_1_moe_raw(weights, x, ids, out, rows, k, tokens,
                                       experts, used, stream);
    case core::GgmlType::kQ6_K:
      return qwen4exp_mmq_q6_K_moe_raw(weights, x, ids, out, rows, k, tokens,
                                       experts, used, stream);
    case core::GgmlType::kIQ4_XS:
      return qwen4exp_mmq_iq4_XS_moe_raw(weights, x, ids, out, rows, k, tokens,
                                         experts, used, stream);
    case core::GgmlType::kQ8_0:
      return qwen4exp_mmq_q8_0_moe_raw(weights, x, ids, out, rows, k, tokens,
                                       experts, used, stream);
    default:
      return -1;
  }
}

/// Runs every layer's expert kernels once outside a graph capture, so the
/// matrix library's workspace pool is sized before the decode graph is
/// captured.
/// The feed-forward's sub-stage clock, shared across every layer of a chunk.
/// Exposed so the chunk trailer can flush it once instead of once per layer.
SubStageClock& FfnClock();

/// Reports and resets the accumulated feed-forward stages.
void FlushFfnProfile();

void WarmMoeDecode(const models::QwenModelWeights& weights,
                   const core::ModelConfig& config,
                   const QwenMoeScratch& scratch, const float* x,
                   hipStream_t stream);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_MOE_FFN_HPP_
