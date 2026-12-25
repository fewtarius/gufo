#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <span>
#include <sstream>
#include <stdexcept>

#include "gufo/ext/experimental/hip_profile.hpp"
#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/hip_common/gemm_route.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/moe_ffn.hpp"

namespace gufo::hip {

namespace {

/// Env-gated phase timing for the layer loop.
///
/// Marks are GPU events on the arena stream, so the report is device time per
/// phase rather than host launch time, and the loop needs no synchronisation to
/// be measured. Three marks per layer (layer start, attention start, attention
/// end) plus a trailer: the feed-forward time of a layer is the gap from the
/// end of its attention to the start of the next layer's, and the chunk trailer
/// closes the last one.
///
/// This exists because host timing over an async launch measures queueing, and
/// guessing at which stage is hot is how effort goes into the wrong kernel.
class PhaseClock {
public:
  PhaseClock() : on_(std::getenv("GUFO_PROFILE") != nullptr) {}

  void SetStream(hipStream_t stream) { stream_ = stream; }

  void Mark() {
    if (!on_) {
      return;
    }
    hipEvent_t event{};
    if (hipEventCreate(&event) != hipSuccess ||
        hipEventRecord(event, stream_) != hipSuccess) {
      on_ = false;
      return;
    }
    marks_.push_back(event);
  }

  /// Note whether the layer about to be measured runs full attention or the
  /// state-space mixer. The two have different cost curves, and the report only
  /// becomes actionable once they are separate.
  void LayerKind(bool full_attention) {
    if (on_) {
      full_.push_back(full_attention);
    }
  }

  void Report(std::uint32_t layers) {
    if (!on_) {
      return;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
      return;
    }
    double norm = 0.0;
    double attention = 0.0;
    double attention_full = 0.0;
    double attention_mixer = 0.0;
    double feed_forward = 0.0;
    for (std::uint32_t l = 0; l < layers; ++l) {
      const std::size_t base = 1 + static_cast<std::size_t>(l) * 3;
      if (base + 3 >= marks_.size()) {
        break;
      }
      float n = 0.0F;
      float a = 0.0F;
      float f = 0.0F;
      (void)hipEventElapsedTime(&n, marks_[base + 0], marks_[base + 1]);
      (void)hipEventElapsedTime(&a, marks_[base + 1], marks_[base + 2]);
      (void)hipEventElapsedTime(&f, marks_[base + 2], marks_[base + 3]);
      norm += n;
      attention += a;
      if (l < full_.size() && full_[l]) {
        attention_full += a;
      } else {
        attention_mixer += a;
      }
      feed_forward += f;
    }
    full_.clear();
    for (hipEvent_t event : marks_) {
      (void)hipEventDestroy(event);
    }
    marks_.clear();
    const double total = norm + attention + feed_forward;
    const auto share = [total](double part) {
      return total > 0.0 ? 100.0 * part / total : 0.0;
    };
    std::fprintf(stderr,
                 "[profile] chunk total=%.0f ms  norm=%.0f (%.1f%%)  "
                 "attn=%.0f (%.1f%%) [full %.0f / mixer %.0f]  ffn=%.0f "
                 "(%.1f%%)\n",
                 total, norm, share(norm), attention, share(attention),
                 attention_full, attention_mixer, feed_forward,
                 share(feed_forward));
    std::fflush(stderr);
  }

private:
  bool on_ = false;
  hipStream_t stream_ = nullptr;
  std::vector<hipEvent_t> marks_;
  std::vector<bool> full_;
};

/// Env-gated numeric audit of the row the sampler reads.
///
/// A prefill that ends in a non-finite logit reports only that the row held no
/// finite value, which names neither the chunk nor the layer that produced it.
/// This downloads that one row and reports its finite range, once per chunk and
/// once per layer on the chunk that computes logits, so the first bad row is
/// localised instead of inferred. The stream is synchronised per report, which
/// is why it runs only when GUFO_NUMERIC_AUDIT is set.
class NumericAudit {
public:
  NumericAudit() : on_(std::getenv("GUFO_NUMERIC_AUDIT") != nullptr) {}

  [[nodiscard]] explicit operator bool() const noexcept { return on_; }

  void Report(std::string_view phase, const float* device_row,
              std::size_t elements, std::uint32_t position, std::int32_t layer,
              hipStream_t stream) {
    if (!on_ || device_row == nullptr || elements == 0) {
      return;
    }
    host_.resize(elements);
    if (hipMemcpyAsync(host_.data(), device_row, elements * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      return;
    }
    std::size_t non_finite = 0;
    std::size_t first = 0;
    float low = 0.0F;
    float high = 0.0F;
    bool any = false;
    for (std::size_t i = 0; i < elements; ++i) {
      const float value = host_[i];
      if (!std::isfinite(value)) {
        if (non_finite++ == 0) {
          first = i;
        }
        continue;
      }
      if (!any) {
        low = value;
        high = value;
        any = true;
        continue;
      }
      low = std::min(low, value);
      high = std::max(high, value);
    }
    {
      const std::scoped_lock lock{detail::DispatchTelemetryOutputMutex()};
      std::clog << "{\"component\":\"gufo.numeric\",\"event\":\"" << phase
                << "\",\"position\":" << position << ",\"layer\":" << layer
                << ",\"elements\":" << elements
                << ",\"nonFinite\":" << non_finite
                << ",\"firstNonFinite\":" << first << ",\"min\":" << low
                << ",\"max\":" << high << "}\n";
      std::clog.flush();
    }
  }

  /// Scan a whole row range, not just the row the sampler reads.
  ///
  /// A poisoned residual carries forward through every later layer, so the
  /// first report with a non-finite value is the layer that produced it and
  /// the rest only relay it. Scanning stops reporting after that layer, which
  /// keeps the download to one chunk's worth of traffic per run.
  void ReportRows(std::string_view phase, const float* device_base,
                  std::size_t rows, std::size_t row_elements,
                  std::uint32_t first_position, std::int32_t layer,
                  hipStream_t stream) {
    if (!on_ || poisoned_ || device_base == nullptr || rows == 0 ||
        row_elements == 0) {
      return;
    }
    const std::size_t elements = rows * row_elements;
    host_.resize(elements);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(host_.data(), device_base, elements * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      return;
    }
    std::size_t non_finite = 0;
    std::size_t last_row_non_finite = 0;
    std::size_t first_row = 0;
    std::size_t first_element = 0;
    float low = 0.0F;
    float high = 0.0F;
    bool any = false;
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t i = 0; i < row_elements; ++i) {
        const float value = host_[(row * row_elements) + i];
        if (!std::isfinite(value)) {
          if (non_finite++ == 0) {
            first_row = row;
            first_element = i;
          }
          if (row + 1 == rows) {
            ++last_row_non_finite;
          }
          continue;
        }
        if (!any) {
          low = value;
          high = value;
          any = true;
          continue;
        }
        low = std::min(low, value);
        high = std::max(high, value);
      }
    }
    if (non_finite != 0) {
      poisoned_ = true;
    }
    {
      const std::scoped_lock lock{detail::DispatchTelemetryOutputMutex()};
      std::clog << "{\"component\":\"gufo.numeric\",\"event\":\"" << phase
                << "\",\"layer\":" << layer << ",\"rows\":" << rows
                << ",\"rowElements\":" << row_elements
                << ",\"firstRow\":" << first_row
                << ",\"firstPosition\":" << (first_position + first_row)
                << ",\"firstNonFinite\":" << first_element
                << ",\"nonFinite\":" << non_finite << ",\"min\":" << low
                << ",\"max\":" << high
                << ",\"lastRowNonFinite\":" << last_row_non_finite << "}\n";
      std::clog.flush();
    }
  }

  /// Queue one row for a single download at the end of the chunk.
  ///
  /// A copy followed by a synchronise per layer drains the pipeline and hides
  /// the ordering faults this audit exists to find, so the rows are collected
  /// on the device and downloaded once, in Flush().
  void Record(std::string_view phase, const float* device_row,
              std::size_t elements, std::uint32_t position, std::int32_t layer,
              hipStream_t stream) {
    if (!on_ || device_row == nullptr || elements == 0)
      return;
    // Every record is one row, so the slot width is fixed once and can never
    // invalidate the rows already queued behind a different-width record.
    if (elements > slot_elements_)
      return;
    constexpr std::size_t kSlots = 128;
    if (slab_ == nullptr) {
      if (hipMalloc(&slab_, kSlots * slot_elements_ * sizeof(float)) !=
          hipSuccess) {
        slab_ = nullptr;
        return;
      }
      host_.resize(kSlots * slot_elements_);
    }
    if (rows_.size() >= kSlots)
      return;
    auto* slot = static_cast<float*>(slab_) + (rows_.size() * slot_elements_);
    if (hipMemcpyAsync(slot, device_row, elements * sizeof(float),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess)
      return;
    rows_.push_back(Row{std::string{phase}, position, layer, elements});
  }

  /// Download and report the rows Record() queued, then empty the slab.
  void Flush(hipStream_t stream) {
    if (!on_ || rows_.empty())
      return;
    if (slab_ == nullptr ||
        hipMemcpyAsync(host_.data(), slab_,
                       rows_.size() * slot_elements_ * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      rows_.clear();
      return;
    }
    for (std::size_t r = 0; r < rows_.size(); ++r) {
      const Row& row = rows_[r];
      ReportValues(row.phase, host_.data() + (r * slot_elements_), row.elements,
                   row.position, row.layer);
    }
    rows_.clear();
  }

private:
  struct Row {
    std::string phase;
    std::uint32_t position = 0;
    std::int32_t layer = -1;
    std::size_t elements = 0;
  };

  void ReportValues(std::string_view phase, const float* values,
                    std::size_t elements, std::uint32_t position,
                    std::int32_t layer) {
    std::size_t non_finite = 0;
    std::size_t first = 0;
    float low = 0.0F;
    float high = 0.0F;
    bool any = false;
    for (std::size_t i = 0; i < elements; ++i) {
      const float value = values[i];
      if (!std::isfinite(value)) {
        if (non_finite++ == 0)
          first = i;
        continue;
      }
      if (!any) {
        low = value;
        high = value;
        any = true;
        continue;
      }
      low = std::min(low, value);
      high = std::max(high, value);
    }
    const std::scoped_lock lock{detail::DispatchTelemetryOutputMutex()};
    std::clog << "{\"component\":\"gufo.numeric\",\"event\":\"" << phase
              << "\",\"position\":" << position << ",\"layer\":" << layer
              << ",\"elements\":" << elements << ",\"nonFinite\":" << non_finite
              << ",\"firstNonFinite\":" << first << ",\"min\":" << low
              << ",\"max\":" << high << "}\n";
    if (non_finite != 0 && std::getenv("GUFO_NUMERIC_AUDIT_DUMP") != nullptr) {
      std::ostringstream path;
      path << "/tmp/gufo_audit_" << phase << "_" << layer << "_" << position
           << ".bin";
      std::ofstream out{path.str(), std::ios::binary};
      out.write(reinterpret_cast<const char*>(values),
                static_cast<std::streamsize>(elements * sizeof(float)));
    }
    std::clog.flush();
  }

  bool on_ = false;
  bool poisoned_ = false;
  std::vector<float> host_;
  void* slab_ = nullptr;
  // One row of any buffer this audit records fits well inside this width.
  std::size_t slot_elements_ = 65536;
  std::vector<Row> rows_;
};

}  // namespace

namespace {
constexpr std::array<LoraSlot, 3> kAttentionInputs{kLoraAttnQ, kLoraAttnK,
                                                   kLoraAttnV};
constexpr std::array<LoraSlot, 4> kRecurrentInputs{kLoraSsmQkv, kLoraSsmGate,
                                                   kLoraSsmAlpha, kLoraSsmBeta};

bool UseQwen27bFp16Prefill(const models::QwenModelWeights& weights) {
  const auto& config = weights.config;
  // Qwen27B low-bit prefill is qualified independently from the Q8
  // target and from the small-batch decode/verification kernels. The width of
  // the pass must not select the arithmetic: a cache hit prefills only the
  // rows after its checkpoint and has to match the pass that ran all of them.
  if (config.hidden_size != 5120 || config.intermediate_size != 17408 ||
      config.num_layers != 64 || config.AttentionSize() != 6144 ||
      config.ssm_inner_size != 6144)
    return false;
  const auto supported = [](const models::QwenTensorRef& tensor) {
    return tensor.type == core::GgmlType::kQ8_0 ||
           detail::IsNativeWmmaQuant(tensor.type);
  };
  bool low_bit_ffn = false;
  for (const auto& layer : weights.layers) {
    if (!supported(layer.ffn_gate) || !supported(layer.ffn_up) ||
        !supported(layer.ffn_down))
      return false;
    low_bit_ffn |= detail::IsNativeWmmaQuant(layer.ffn_gate.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_up.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_down.type);
    if (layer.is_full_attention) {
      if (!supported(layer.attn_q) || !supported(layer.attn_k) ||
          !supported(layer.attn_v) || !supported(layer.attn_output))
        return false;
    } else if (!supported(layer.attn_qkv) || !supported(layer.attn_gate) ||
               !supported(layer.ssm_alpha) || !supported(layer.ssm_beta) ||
               !supported(layer.ssm_out))
      return false;
  }
  return low_bit_ffn;
}
}  // namespace

double QwenGpuExecutor::PrefillPassCost(std::size_t rows) const {
  // Measured on gfx1151 at depth 2048 (gufo-org/gufo#1178): every pass reads
  // all weights once, about 120 ms, and each row then costs about 2.25 ms,
  // or 1.80 ms on the FP16 route of a low-bit target.
  return 120.0 + static_cast<double>(rows) *
                     (UseQwen27bFp16Prefill(weights_) ? 1.80 : 2.25);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  if (lora_) {
    DeviceLoraPlan::Submission submission{*lora_, arena_.stream};
    return ForwardPromptChunkImpl<true>(prompt_tokens, start_pos,
                                        compute_logits);
  }
  return ForwardPromptChunkImpl<false>(prompt_tokens, start_pos,
                                       compute_logits);
}

template<bool Adapted>
tokenization::TokenId QwenGpuExecutor::ForwardPromptChunkImpl(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t batch_size = prompt_tokens.size();
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const float eps = 1e-6F;

  if (batch_size == 0) {
    return 0;
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  arena_.EnsureKvRows(start_pos + static_cast<std::uint32_t>(batch_size));
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(batch_size));
  auto scratch = arena_.GetScratchView(batch_size);
  const auto attention_workspace =
      arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.Size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.Resize(prompt_capture_offset +
                            batch_size * target_layer_count * hidden_size);
  }

  // 1. Copy prompt token IDs to GPU
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  // 2. Batched Embedding lookup: d_hidden [B, hidden_size]
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);

  vision_input_.Inject(scratch.decode.hidden.data(), start_pos, batch_size,
                       hidden_size, 1, arena_.stream);

  const bool half_prefill = UseQwen27bFp16Prefill(weights_);
  const auto gemm_weight = [&](const models::QwenTensorRef& w,
                               const void* bf16_input, const float* fp32_input,
                               float* output, std::size_t m, std::size_t k,
                               const void* q8_act = nullptr) {
    if (half_prefill) {
      LaunchBatchedQuantGEMMFp16(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
      return;
    }
    const auto resolution = models::qwen::ResolveQwenGemmRoute(
        {.type = w.type,
         .batch_size = batch_size,
         .m = m,
         .k = k,
         .mode = models::qwen::QwenGemmMode::kHipPrefill});
    if (!resolution.accepted()) {
      std::abort();
    }
    switch (resolution.route) {
      case models::qwen::QwenGemmRoute::kHipPrefillBf16Fp32:
        // Preserve FP32 activation precision and a fixed reduction order.
        LaunchExactBf16GEMMFp32SmallBatch(w.data, fp32_input, output,
                                          batch_size, m, k, arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillF32Blas:
        LaunchHipblasGEMM(arena_.hipblas_handle, w.data, false, fp32_input,
                          output, batch_size, m, k, arena_.d_scratch_bf16,
                          arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillQuantDirect: {
        if (w.type == core::GgmlType::kQ8_0 ||
            detail::IsNativeWmmaQuant(w.type)) {
          // Route Q8_0 and every K-quant/IQ format the UD-Q4_K_XL shard uses
          // through the native W-quant x A8 WMMA matrix-core kernel with zero
          // scratch dequantization. Without the second half of this condition
          // the K-quants fell into the branch below, which dequantizes the
          // whole weight matrix to a BF16 scratch buffer and then runs a BF16
          // hipBLASLt GEMM -- paying the dequant AND giving up the 2x matrix
          // -core throughput of the int8 path.
          if (q8_act != nullptr) {
            LaunchBatchedQuantGEMMPreQuantized(w.type, w.data, q8_act, output,
                                               batch_size, m, k, arena_.stream);
          } else {
            LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output,
                                   batch_size, m, k, arena_.stream);
          }
        } else if (batch_size > 1) {
          LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                                 arena_.stream);
          if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
              arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                             output, batch_size, m, k,
                                             arena_.stream)) {
            // hipBLASLt executed successfully
          } else {
            LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                  bf16_input, output, batch_size, m, k,
                                  arena_.stream);
          }
        } else {
          LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
        }
        return;
      }
      default:
        std::abort();
    }
  };

  const auto half_output = [&](std::uint32_t site,
                               const models::QwenTensorRef& weight,
                               const void* input, float* projection,
                               float* hidden, std::size_t rows,
                               std::size_t inputs) {
    if constexpr (Adapted) {
      if (!lora_->sites[site].empty() || lora_->Steers(site)) {
        // Preserve the logical FP32 projection before it joins the residual.
        LaunchBatchedQuantGEMMFp16(weight.type, weight.data, input, projection,
                                   rows, hidden_size, inputs, arena_.stream);
        lora_->AddFp16(site, input, projection, rows, LowRankRegime::Matrix,
                       arena_.stream);
        if (!SteerResidual(lora_.get(), site, hidden, projection, rows,
                           hidden_size, arena_.stream))
          LaunchBatchedResidualAdd(hidden, projection, hidden, rows,
                                   hidden_size, arena_.stream);
        return;
      }
    }
    LaunchBatchedQuantGEMMResidualFp16(weight.type, weight.data, input, hidden,
                                       rows, hidden_size, inputs,
                                       arena_.stream);
  };

  // 3. Layer stack. One recurrent pass per chunk.
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  PhaseClock clock;
  clock.SetStream(arena_.stream);
  clock.Mark();
  NumericAudit audit;
  static const bool audit_layers =
      std::getenv("GUFO_NUMERIC_AUDIT_LAYERS") != nullptr;
  static const bool audit_rows =
      std::getenv("GUFO_NUMERIC_AUDIT_ROWS") != nullptr;
  // One layer can be watched step by step: GUFO_NUMERIC_AUDIT_LAYER names its
  // index, and the mixer sub-steps of that layer are recorded before the
  // residual add reports the layer as a whole.
  static const std::int32_t audit_layer = [] {
    const char* value = std::getenv("GUFO_NUMERIC_AUDIT_LAYER");
    return value == nullptr ? std::int32_t{-1}
                            : static_cast<std::int32_t>(std::atoi(value));
  }();
  const std::uint32_t last_position =
      start_pos + static_cast<std::uint32_t>(batch_size) - 1;
  SubStageClock mixer_clock("GUFO_PROFILE_SSM");
  mixer_clock.SetStream(arena_.stream);
  mixer_clock.AddStage("qkv-gemm");
  mixer_clock.AddStage("gate-gemm");
  mixer_clock.AddStage("alpha-gemm");
  mixer_clock.AddStage("beta-gemm");
  mixer_clock.AddStage("recurrence");
  mixer_clock.AddStage("act-prep");
  mixer_clock.AddStage("out-gemm");
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    clock.LayerKind(weights_.layers[l].is_full_attention);
    clock.Mark();
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    // Cache updates retain every row. The final layer's query/FFN outputs
    // only feed the last token unless this layer is explicitly captured.
    // Keep its original 256-token GEMM tile, including the original tail mask
    // and FP16 rounding boundaries.
    const bool final_output_tile =
        half_prefill && l + 1 == config.num_layers &&
        (!capture_prompt_hidden_ ||
         (target_layer_count != 0 &&
          !arena_.GetTargetLayerCaptureIndex(l).has_value()));
    const std::size_t output_first_row =
        final_output_tile ? ((batch_size - 1) / 256) * 256 : 0;
    const std::size_t output_rows = batch_size - output_first_row;
    float* const output_hidden =
        arena_.d_hidden + output_first_row * hidden_size;
    const auto route_resolution = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, layer.is_full_attention);
    const auto& route_plan = route_resolution.plan;
    detail::EmitQwenRouteResolution(
        "prefill", l, layer.is_full_attention ? "attention" : "ssm",
        route_plan.Fingerprint(),
        static_cast<std::uint32_t>(route_resolution.rejected));

    // First and last row of one mixer stage of the watched layer.
    const auto audit_mixer = [&](std::string_view phase, const float* base,
                                 std::size_t row_elements) {
      if (!audit || static_cast<std::int32_t>(l) != audit_layer ||
          base == nullptr || row_elements == 0 || batch_size == 0) {
        return;
      }
      audit.Record(phase, base, row_elements, start_pos,
                   static_cast<std::int32_t>(l), arena_.stream);
      if (batch_size > 1) {
        audit.Record(
            phase,
            base + static_cast<std::size_t>(batch_size - 1) * row_elements,
            row_elements,
            start_pos + static_cast<std::uint32_t>(batch_size - 1),
            static_cast<std::int32_t>(l), arena_.stream);
      }
    };

    // opt-q4kxl: "reads the tiled Q8_1 activation" is the property every gate
    // below actually cares about, and it is no longer synonymous with Q8_0.
    // The K-quant/IQ formats in the UD-Q4_K_XL shard take the same
    // pre-quantized WMMA route, so they must drive the same fusion decisions --
    // a gate left at `== kQ8_0` would leave the activation buffer unwritten
    // under a route that reads it.
    const auto reads_q8_act = [&](const models::QwenTensorRef& w) {
      return !half_prefill && (w.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(w.type));
    };
    const auto is_q8 = reads_q8_act;
    bool adapted_inputs = false;
    if constexpr (Adapted)
      adapted_inputs = std::ranges::any_of(
          layer.is_full_attention ? std::span<const LoraSlot>(kAttentionInputs)
                                  : std::span<const LoraSlot>(kRecurrentInputs),
          [&](LoraSlot slot) {
            return !lora_->sites[LoraSite(l, slot)].empty();
          });
    // An input update reads the normed rows the projection read, as FP32 or,
    // on the FP16 route, as halves.
    const auto add_input = [&](LoraSlot slot, float* projection,
                               std::size_t rows) {
      if (!Adapted)
        return;
      if (half_prefill)
        lora_->AddFp16(LoraSite(l, slot), arena_.d_scratch_bf16, projection,
                       rows, LowRankRegime::Matrix, arena_.stream);
      else
        lora_->Add(LoraSite(l, slot), arena_.d_normed, projection, rows,
                   LowRankRegime::Matrix, arena_.stream);
    };
    // opt-c173-norm-quant: when every projection reading a norm is Q8_0 the
    // FP32 normed row and the BF16 staging copy are both dead, so the norm can
    // write the tiled Q8_1 activation directly and skip two round trips.
    const bool norm_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        (layer.is_full_attention
             ? (is_q8(layer.attn_q) && is_q8(layer.attn_k) &&
                is_q8(layer.attn_v))
             : (is_q8(layer.attn_qkv) && is_q8(layer.attn_gate) &&
                is_q8(layer.ssm_alpha) && is_q8(layer.ssm_beta)));
    const bool ffn_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        is_q8(layer.ffn_gate) && is_q8(layer.ffn_up);

    // Pre-layer RMSNorm (generates BF16 into d_scratch_bf16 directly)
    if (half_prefill) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, arena_.d_scratch_bf16, batch_size,
                               hidden_size, eps, arena_.stream);
    } else if (norm_feeds_q8_only && adapted_inputs) {
      // An input update reads the FP32 rows. Quantizing them directly gives
      // the projections the fused norm's codes.
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, nullptr, batch_size, hidden_size,
                           eps, arena_.stream);
      LaunchQuantizeActivationQ8_1FromFp32(arena_.d_normed,
                                           arena_.d_scratch_q8_act, batch_size,
                                           hidden_size, arena_.stream);
    } else if (norm_feeds_q8_only) {
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, /*residual=*/nullptr,
          static_cast<const float*>(layer.attn_norm.data), /*sum_out=*/nullptr,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
    }

    clock.Mark();
    if (layer.is_full_attention) {
      // The quantized activation is read only by Q8_0 projections; when q/k/v
      // are all BF16 (as in the Q8_K_XL artifact) nothing consumes it, and when
      // they are all Q8_0 the fused norm already wrote it.
      if (!norm_feeds_q8_only &&
          (reads_q8_act(layer.attn_q) || reads_q8_act(layer.attn_k) ||
           reads_q8_act(layer.attn_v))) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, q_projection_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_k, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_k, kv_size, hidden_size, arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_v, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_v, kv_size, hidden_size, arena_.d_scratch_q8_act);
      audit_mixer("attn_normed", arena_.d_normed, hidden_size);
      audit_mixer("attn_qkv_out", arena_.d_ssm_qkv, q_projection_size);
      add_input(kLoraAttnQ, arena_.d_ssm_qkv, batch_size);
      add_input(kLoraAttnK, arena_.d_k, batch_size);
      add_input(kLoraAttnV, arena_.d_v, batch_size);

      LaunchBatchedUnpackQG(arena_.d_ssm_qkv, arena_.d_q, arena_.d_ssm_gate,
                            batch_size, config.num_attention_heads,
                            config.head_dim, arena_.stream);
      audit_mixer("attn_q", arena_.d_q, attention_size);
      audit_mixer("attn_k", arena_.d_k, kv_size);
      audit_mixer("attn_v", arena_.d_v, kv_size);

      const std::size_t total_k = arena_.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the policy
      // toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (fused_qknorm_rope_kv) {
        LaunchBatchedFusedQKNormRoPEKvWrite(
            arena_.d_q, arena_.d_k, arena_.d_v,
            static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data), arena_.d_q,
            arena_.d_k, arena_.d_kv_cache,
            OffsetIfPresent(arena_.d_kv_cache, total_k), arena_.CompactKv(),
            attn_layer_idx, start_pos, batch_size, arena_.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.rotary_dim, config.rope_theta, eps,
            arena_.stream, vision_input_.rope());
      } else {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
              arena_.d_q, batch_size, config.num_attention_heads,
              config.head_dim, eps, arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
              arena_.d_k, batch_size, config.num_key_value_heads,
              config.head_dim, eps, arena_.stream);
        }

        LaunchBatchedRoPE(
            arena_.d_q, arena_.d_k, batch_size, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, config.rotary_dim,
            start_pos, config.rope_theta, arena_.stream, vision_input_.rope());
      }

      const std::size_t visible_context =
          static_cast<std::size_t>(start_pos) + batch_size;
      // One masked WMMA pass covers the visible prefix and causal diagonal.
      // Unsupported shapes use the tiled or scalar fallback below.
      // opt-c180-kv-resync: the fused QK-norm/RoPE kernel above already wrote
      // this chunk's K and V into the selected canonical cache plane. Earlier
      // chunks and all three decode paths maintain that same plane. The
      // attention launcher's own pack pass would therefore rewrite identical
      // bytes, and an FP16 prefix sync would reconvert a prefix that already
      // matches -- work that grows linearly with depth. The unfused fallback
      // below only applies RoPE in place and never touches the cache, so it
      // still needs the pack.
      const bool kv_already_written = fused_qknorm_rope_kv;
      const bool wmma_attention = LaunchQwenWmmaAttention(
          arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
          arena_.d_kv_cache, OffsetIfPresent(arena_.d_kv_cache, total_k),
          arena_.CompactKv(), arena_.d_ssm_out, attn_layer_idx, start_pos,
          batch_size, arena_.GetMaxContext(), config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, arena_.stream,
          /*lse_out=*/nullptr, /*key_begin=*/0,
          /*skip_kv_write=*/kv_already_written, attention_workspace.gate,
          attention_workspace.up, output_first_row, total_k);
      if (wmma_attention) {
        detail::EmitAttentionDispatch("prefill_wmma", "");
      }

      if (!wmma_attention) {
        bool tiled_attention = false;
        detail::DispatchPrefillAttention(
            visible_context,
            [&] {
              tiled_attention = LaunchBatchedAttentionTile(
                  arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                  arena_.d_kv_cache,
                  OffsetIfPresent(arena_.d_kv_cache, total_k),
                  arena_.CompactKv(), arena_.d_ssm_out, attn_layer_idx,
                  start_pos, batch_size, arena_.GetMaxContext(),
                  config.num_attention_heads, config.num_key_value_heads,
                  config.head_dim, arena_.stream);
              return tiled_attention;
            },
            [&] {
              LaunchBatchedAttention(
                  arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                  arena_.d_kv_cache,
                  OffsetIfPresent(arena_.d_kv_cache, total_k),
                  arena_.CompactKv(), arena_.d_ssm_out, attn_layer_idx,
                  start_pos, batch_size, arena_.GetMaxContext(),
                  config.num_attention_heads, config.num_key_value_heads,
                  config.head_dim, arena_.stream, fused_qknorm_rope_kv);
            });
        if (tiled_attention) {
          detail::EmitAttentionDispatch("prefill_tiled", "");
        } else if (!detail::BatchedAttentionScoresFitLds(visible_context)) {
          detail::EmitAttentionDispatch(
              arena_.d_kv_cache != nullptr ? "prefill_online_fp32"
                                           : "prefill_online_fp16",
              "prefill_baseline: score_rows_exceed_lds");
        } else {
          detail::EmitAttentionDispatch(
              "prefill_baseline",
              detail::ShouldAttemptOptimizedAttention(visible_context)
                  ? "prefill_tiled: rejected"
                  : "prefill_tiled: below_threshold");
        }
      }

      audit_mixer("attn_out", arena_.d_ssm_out, attention_size);

      // opt-c172-fp32-quant: the Q8_0 route reads only the quantized
      // activation, so the BF16 staging buffer is dead. Quantizing straight
      // from FP32 drops one launch and one round trip (about 75 MB per layer
      // at batch 2048) and keeps the activation's full precision going into the
      // Q8_1 codes instead of rounding to BF16 first.
      if (half_prefill) {
        LaunchFloatToFp16(arena_.d_ssm_out + output_first_row * attention_size,
                          arena_.d_scratch_bf16, output_rows * attention_size,
                          arena_.stream);
      } else if (reads_q8_act(layer.attn_output)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            attention_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * attention_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     attention_size, arena_.stream);
      }
      if (half_prefill) {
        half_output(LoraSite(l, kLoraMixerOut), layer.attn_output,
                    arena_.d_scratch_bf16, arena_.d_attn_out, output_hidden,
                    output_rows, attention_size);
      } else {
        gemm_weight(layer.attn_output, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, attention_size,
                    arena_.d_scratch_q8_act);
        if constexpr (Adapted) {
          lora_->Add(LoraSite(l, kLoraMixerOut), arena_.d_ssm_out,
                     arena_.d_attn_out, batch_size, LowRankRegime::Matrix,
                     arena_.stream);
          SteerRows(*lora_, LoraSite(l, kLoraMixerOut), arena_.d_attn_out,
                    batch_size, hidden_size, arena_.stream);
        }
      }
      audit_mixer("attn_proj_out", arena_.d_attn_out, hidden_size);
    } else {
      mixer_clock.Mark();
      if (!half_prefill && !norm_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_qkv, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, ssm_qkv_size, hidden_size,
                  arena_.d_scratch_q8_act);
      mixer_clock.Mark();
      gemm_weight(layer.attn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_gate, ssm_inner_size, hidden_size,
                  arena_.d_scratch_q8_act);
      mixer_clock.Mark();
      gemm_weight(layer.ssm_alpha, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_alpha_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      mixer_clock.Mark();
      gemm_weight(layer.ssm_beta, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_beta_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      mixer_clock.Mark();
      audit_mixer("ssm_qkv", arena_.d_ssm_qkv, ssm_qkv_size);
      audit_mixer("ssm_gate", arena_.d_ssm_gate, ssm_inner_size);
      audit_mixer("ssm_alpha", arena_.d_alpha_buf, time_step_rank);
      audit_mixer("ssm_beta", arena_.d_beta_buf, time_step_rank);
      // Before the replay capture, so a replayed state is the adapted one.
      add_input(kLoraSsmQkv, arena_.d_ssm_qkv, batch_size);
      add_input(kLoraSsmGate, arena_.d_ssm_gate, batch_size);
      add_input(kLoraSsmAlpha, arena_.d_alpha_buf, batch_size);
      add_input(kLoraSsmBeta, arena_.d_beta_buf, batch_size);
      if (arena_.IsSsmReplayCaptureActive()) {
        LaunchCaptureBatchedSsmReplay(
            arena_.d_ssm_qkv, arena_.d_alpha_buf, arena_.d_beta_buf,
            arena_.GetSsmReplayCapture(), config.SsmLayerIndex(l), start_pos,
            batch_size, ssm_qkv_size, time_step_rank, arena_.stream);
      }

      // The row-split recurrence parallelizes independent state rows. Its
      // epilogue emits the activation consumed by ssm_out directly.
      // A side-path update reads the FP32 activation, so a patched layer
      // keeps the FP32 epilogue and quantizes from it.
      const bool ssm_epilogue_q8 =
          reads_q8_act(layer.ssm_out) &&
          (!Adapted || lora_->sites[LoraSite(l, kLoraMixerOut)].empty()) &&
          IsFusedSSMEpilogueQuantizeQ8_1Supported(config.SsmValueSize(),
                                                  ssm_inner_size);
      const bool ssm_row_split = detail::ShouldUseSsmRowSplitRecurrence(
          IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                      config.SsmValueSize()),
          arena_.d_ssm_kq_scales != nullptr &&
              arena_.d_ssm_alpha_beta != nullptr);
      if (ssm_row_split) {
        LaunchBatchedSSMConvRecurrenceRowSplit(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out,
            ssm_epilogue_q8 ? arena_.d_scratch_q8_act : nullptr,
            arena_.d_ssm_kq_scales, arena_.d_ssm_alpha_beta,
            config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage(),
            half_prefill ? arena_.d_scratch_bf16 : nullptr);
      } else {
        LaunchBatchedSSMConvRecurrence(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out, config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage());
      }

      mixer_clock.Mark();
      audit_mixer("ssm_conv_out", arena_.d_conv_out, ssm_qkv_size);
      audit_mixer("ssm_recur_out", arena_.d_ssm_out, ssm_inner_size);
      if (half_prefill) {
        if (!ssm_row_split) {
          LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                            batch_size * ssm_inner_size, arena_.stream);
        }
      } else if (ssm_row_split && ssm_epilogue_q8) {
        // The recurrence epilogue already wrote the quantized activation.
      } else if (reads_q8_act(layer.ssm_out)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            ssm_inner_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * ssm_inner_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     ssm_inner_size, arena_.stream);
      }
      mixer_clock.Mark();
      if (half_prefill) {
        half_output(LoraSite(l, kLoraMixerOut), layer.ssm_out,
                    arena_.d_scratch_bf16, arena_.d_attn_out, arena_.d_hidden,
                    batch_size, ssm_inner_size);
      } else {
        gemm_weight(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, ssm_inner_size,
                    arena_.d_scratch_q8_act);
        if constexpr (Adapted) {
          lora_->Add(LoraSite(l, kLoraMixerOut), arena_.d_ssm_out,
                     arena_.d_attn_out, batch_size, LowRankRegime::Matrix,
                     arena_.stream);
          SteerRows(*lora_, LoraSite(l, kLoraMixerOut), arena_.d_attn_out,
                    batch_size, hidden_size, arena_.stream);
        }
      }
      mixer_clock.Mark();
      audit_mixer("ssm_proj_out", arena_.d_attn_out, hidden_size);
    }

    clock.Mark();
    const bool adapted_ffn_inputs = Adapted && HasFfnInputs(*lora_, l);
    if (half_prefill) {
      LaunchBatchedRMSNormFp16(output_hidden, nullptr,
                               static_cast<const float*>(layer.ffn_norm.data),
                               nullptr, arena_.d_scratch_bf16, output_rows,
                               hidden_size, eps, arena_.stream);
    } else if (ffn_feeds_q8_only && !adapted_ffn_inputs) {
      // The post-attention residual add folds into the norm: one pass reads the
      // hidden state and the attention output, writes the updated hidden state
      // for the next residual link, and emits the Q8_1 activation.
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, arena_.d_attn_out,
          static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);

      LaunchBatchedRMSNorm(
          arena_.d_hidden, static_cast<const float*>(layer.ffn_norm.data),
          arena_.d_normed, ffn_feeds_q8_only ? nullptr : arena_.d_scratch_bf16,
          batch_size, hidden_size, eps, arena_.stream);
      // Match the fused norm's codes even when LoRA needs the FP32 rows.
      if (ffn_feeds_q8_only)
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_normed, arena_.d_scratch_q8_act, batch_size, hidden_size,
            arena_.stream);
    }

    // Which buffer holds the Q8_1 form of the SwiGLU output ffn_down consumes.
    // The fused epilogue below moves it out of the shared activation scratch.
    const void* ffn_down_q8_act = arena_.d_scratch_q8_act;
    const void* ffn_down_input = arena_.d_scratch_bf16;

    if (config.IsMoe()) {
      // A routed feed-forward across the whole chunk. The router, the shared
      // expert and the combine each run once for the chunk, and the routed
      // projections run once per tile, so an expert's weight row is read once
      // for every token in the tile that selected it instead of once per
      // token.
      const auto moe_scratch = arena_.MoeScratchView();
      MoeFfnBatch(layer, config, moe_scratch, batch_size, arena_.d_normed,
                  arena_.d_ffn_out, arena_.stream, arena_.hipblas_handle);
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
    } else {
      {
        if (!half_prefill && !ffn_feeds_q8_only) {
          LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                       arena_.d_scratch_q8_act, batch_size,
                                       hidden_size, arena_.stream);
        }
        // opt-c192-swiglu-epilogue: when ffn_down also reads the Q8_1
        // activation, the whole gate -> up -> SwiGLU -> quantize chain
        // collapses into the two projections, because the up projection can
        // apply SwiGLU against the already-written gate and emit the quantized
        // activation from its own accumulator. The FP32 up intermediate is then
        // dead, so its allocation is where the Q8_1 result goes -- reusing it
        // keeps resident memory flat and avoids writing the [batch, k]
        // activation the same kernel is reading. A side-path update on ffn_down
        // reads the FP32 SwiGLU output, which the fused epilogue never writes.
        const bool ffn_down_side_path =
            Adapted && !lora_->sites[LoraSite(l, kLoraFfnDown)].empty();
        const bool fused_dual_swiglu =
            !adapted_ffn_inputs && !ffn_down_side_path &&
            reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
            layer.ffn_gate.type == layer.ffn_up.type &&
            reads_q8_act(layer.ffn_down) &&
            IsFusedSwiGluGemmEpilogueSupported(
                layer.ffn_gate.type, batch_size, intermediate_size,
                batch_size * intermediate_size * sizeof(float));
        if (half_prefill && adapted_ffn_inputs) {
          LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                     arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                     output_rows, intermediate_size,
                                     hidden_size, arena_.stream);
          LaunchBatchedQuantGEMMFp16(layer.ffn_up.type, layer.ffn_up.data,
                                     arena_.d_scratch_bf16, arena_.d_ffn_up,
                                     output_rows, intermediate_size,
                                     hidden_size, arena_.stream);
        } else if (half_prefill) {
          const bool paired = TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
              layer.ffn_gate.type, layer.ffn_up.type, layer.ffn_gate.data,
              layer.ffn_up.data, arena_.d_scratch_bf16, arena_.d_ffn_up,
              output_rows, intermediate_size, hidden_size, arena_.stream);
          if (!paired) {
            LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                       arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                       output_rows, intermediate_size,
                                       hidden_size, arena_.stream);
            LaunchBatchedQuantGEMMSwiGLUFp16(
                layer.ffn_up.type, layer.ffn_up.data, arena_.d_scratch_bf16,
                arena_.d_ffn_gate, arena_.d_ffn_up, output_rows,
                intermediate_size, hidden_size, arena_.stream);
          }
          ffn_down_input = arena_.d_ffn_up;
        } else if (fused_dual_swiglu) {
          LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
              layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
              arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
              batch_size, intermediate_size, hidden_size, arena_.stream);
          ffn_down_q8_act = arena_.d_ffn_up;
        } else if (reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
                   layer.ffn_gate.type == layer.ffn_up.type) {
          LaunchBatchedDualQuantGEMMPreQuantized(
              layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
              arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
              batch_size, intermediate_size, hidden_size, arena_.stream);
        } else {
          gemm_weight(layer.ffn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                      arena_.d_ffn_gate, intermediate_size, hidden_size,
                      arena_.d_scratch_q8_act);

          gemm_weight(layer.ffn_up, arena_.d_scratch_bf16, arena_.d_normed,
                      arena_.d_ffn_up, intermediate_size, hidden_size,
                      arena_.d_scratch_q8_act);
        }

        if (adapted_ffn_inputs) {
          add_input(kLoraFfnGate, arena_.d_ffn_gate, output_rows);
          add_input(kLoraFfnUp, arena_.d_ffn_up, output_rows);
        }

        // opt-c164-swiglu-quant: when ffn_down reads Q8_0 the only consumer of
        // the activation is the quantized buffer, so SwiGLU can write it
        // directly. That drops the FP32 activation and BF16 scratch round trips
        // (about 500 MB per layer at batch 2048) and one kernel launch. Other
        // ffn_down formats still need the FP32/BF16 forms, so they keep the
        // unfused chain.
        if (half_prefill && adapted_ffn_inputs) {
          const auto count = output_rows * intermediate_size;
          LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                        arena_.d_ffn_act, nullptr, count,
                                        arena_.stream);
          LaunchFloatToFp16(arena_.d_ffn_act, arena_.d_scratch_bf16, count,
                            arena_.stream);
        } else if (half_prefill || fused_dual_swiglu) {
          // The up projection's epilogue already wrote the activation.
        } else if (reads_q8_act(layer.ffn_down)) {
          // The side path reads the FP32 activation the quantizer stores.
          if (ffn_down_side_path)
            LaunchSwiGLUQuantizeQ8_1WithPrimal(
                arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
                arena_.d_ffn_act, batch_size, intermediate_size, arena_.stream);
          else
            LaunchBatchedFusedSwiGLUQuantizeQ8_1(
                arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
                batch_size, intermediate_size, arena_.stream);
        } else {
          LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                        arena_.d_ffn_act, arena_.d_scratch_bf16,
                                        batch_size * intermediate_size,
                                        arena_.stream);
          LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                       arena_.d_scratch_q8_act, batch_size,
                                       intermediate_size, arena_.stream);
        }
      }

      if (half_prefill) {
        half_output(LoraSite(l, kLoraFfnDown), layer.ffn_down, ffn_down_input,
                    arena_.d_ffn_out, output_hidden, output_rows,
                    intermediate_size);
      } else {
        gemm_weight(layer.ffn_down, ffn_down_input, arena_.d_ffn_act,
                    arena_.d_ffn_out, hidden_size, intermediate_size,
                    ffn_down_q8_act);
        if constexpr (Adapted) {
          lora_->Add(LoraSite(l, kLoraFfnDown), arena_.d_ffn_act,
                     arena_.d_ffn_out, batch_size, LowRankRegime::Matrix,
                     arena_.stream);
        }
        if (!SteerResidual(Adapted ? lora_.get() : nullptr,
                           LoraSite(l, kLoraFfnDown), arena_.d_hidden,
                           arena_.d_ffn_out, batch_size, hidden_size,
                           arena_.stream))
          LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                                   arena_.d_hidden, batch_size, hidden_size,
                                   arena_.stream);
      }
    }  // the dense feed-forward

    if (capture_prompt_hidden_) {
      if (const auto tap_index = arena_.GetTargetLayerCaptureIndex(l);
          tap_index.has_value()) {
        float* destination = h_prompt_hidden_.Data() + prompt_capture_offset +
                             (*tap_index * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(
            destination, target_layer_count * hidden_size * sizeof(float),
            scratch.decode.hidden.data(), hidden_size * sizeof(float),
            hidden_size * sizeof(float), batch_size, hipMemcpyDeviceToHost,
            arena_.stream));
        // Bound the work queued past a tap, as the blocking pageable copy
        // did, so cancelling a prefill stays prompt.
        if (cancellation_check_) {
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
        }
      }
    }
    if (audit && audit_layers) {
      audit.Record("prefill_layer",
                   arena_.d_hidden +
                       static_cast<std::size_t>(batch_size - 1) * hidden_size,
                   hidden_size, last_position, static_cast<std::int32_t>(l),
                   arena_.stream);
      audit.Record("prefill_layer_first", arena_.d_hidden, hidden_size,
                   start_pos, static_cast<std::int32_t>(l), arena_.stream);
      if (compute_logits && audit_rows) {
        audit.ReportRows("prefill_layer_rows", arena_.d_hidden, batch_size,
                         hidden_size, start_pos, static_cast<std::int32_t>(l),
                         arena_.stream);
      }
    }
  }

  if (audit && audit_layers)
    audit.Flush(arena_.stream);

  if (capture_prompt_hidden_) {
    if (target_layer_count == 0) {
      const std::size_t old_size = h_prompt_hidden_.Size();
      const std::size_t chunk_elements = batch_size * hidden_size;
      h_prompt_hidden_.Resize(old_size + chunk_elements);
      HIP_CHECK(hipMemcpyAsync(h_prompt_hidden_.Data() + old_size,
                               scratch.decode.hidden.data(),
                               chunk_elements * sizeof(float),
                               hipMemcpyDeviceToHost, arena_.stream));
    }
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  }
  clock.Mark();
  clock.Report(config.num_layers);
  mixer_clock.Report("mixer");
  FlushFfnProfile();
  last_hidden_offset_ = (batch_size - 1) * hidden_size;

  if (audit) {
    audit.Report(
        "prefill_tail",
        arena_.d_hidden + static_cast<std::size_t>(last_hidden_offset_),
        hidden_size, last_position, -1, arena_.stream);
    audit.ReportRows("prefill_chunk", arena_.d_hidden, batch_size, hidden_size,
                     start_pos, -1, arena_.stream);
  }

  if (!compute_logits) {
    write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), false);
    return 0;
  }

  // 4. Output Norm for final token
  const float* final_hidden =
      scratch.decode.hidden.data() + ((batch_size - 1) * hidden_size);
  LaunchRMSNorm(final_hidden,
                static_cast<const float*>(weights_.output_norm.data),
                scratch.decode.normed.data(), hidden_size, eps, arena_.stream);

  // 5. LM Head Logits GEMV on final token
  LaunchGEMV(weights_.output.data, weights_.output.type,
             scratch.decode.normed.data(), scratch.decode.logits.data(),
             vocab_size, hidden_size, arena_.stream);

  if (audit) {
    audit.Report("prefill_hidden", final_hidden, hidden_size, last_position, -2,
                 arena_.stream);
    audit.Report("prefill_logits", scratch.decode.logits.data(), vocab_size,
                 last_position, -3, arena_.stream);
  }

  // 6. GPU Argmax. The sampled-token view enters its documented alias epoch
  // only after all SSM layer uses of alpha have completed.
  auto* d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUArgmax(scratch.decode.logits.data(), d_out_token, vocab_size,
                  arena_.stream);
  if constexpr (Adapted)
    CheckLoraLogits(scratch.decode.logits.data(), d_out_token, 1, vocab_size,
                    arena_.stream);

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));

  const auto result = CheckedSampleToken(next_token_id, config.vocab_size);
  write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), true);
  return result;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  return ForwardDecodeEquivalentVerificationChunk(candidate_tokens, start_pos,
                                                  capture_logits);
}

void QwenGpuExecutor::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (committed_tokens.empty()) {
    return;
  }
  CheckReset();
  if (start_pos > arena_.GetMaxContext() ||
      committed_tokens.size() > arena_.GetMaxContext() - start_pos)
    throw std::length_error("committed Qwen chunk exceeds context");
  arena_.EnsureKvRows(start_pos +
                      static_cast<std::uint32_t>(committed_tokens.size()));
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(committed_tokens.size()));
  std::size_t replayed = 0;
  if (replaying_ssm_state_) {
    while (replayed < committed_tokens.size() &&
           arena_.CanReplaySsmPosition(start_pos +
                                       static_cast<std::uint32_t>(replayed)))
      ++replayed;
    if (replayed != 0)
      ReplaySsmState(start_pos, static_cast<std::uint32_t>(replayed));
  }
  replaying_ssm_state_ = false;
  if (replayed == committed_tokens.size()) {
    write.Commit(
        start_pos + static_cast<std::uint32_t>(committed_tokens.size()), false);
    return;
  }
  arena_.DisableSsmReplayCapture();

  const bool capture_hidden = capture_prompt_hidden_;
  capture_prompt_hidden_ = false;
  try {
    // Unrecorded rows must use the original decode arithmetic. Prefill
    // projections can round differently and leave a different recurrent state.
    for (std::size_t row = replayed; row < committed_tokens.size(); ++row)
      (void)ForwardToken(committed_tokens[row],
                         start_pos + static_cast<std::uint32_t>(row), false);
  } catch (...) {
    capture_prompt_hidden_ = capture_hidden;
    throw;
  }
  capture_prompt_hidden_ = capture_hidden;
  write.Commit(start_pos + static_cast<std::uint32_t>(committed_tokens.size()),
               false);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
