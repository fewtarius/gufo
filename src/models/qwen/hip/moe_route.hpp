#ifndef GUFO_MODELS_QWEN_HIP_MOE_ROUTE_HPP_
#define GUFO_MODELS_QWEN_HIP_MOE_ROUTE_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string>

#include "src/families/qwen/qwen4exp_mmq/mmvq_limits.hpp"

namespace gufo::hip {

/// Rows one gated routed projection takes per launch, by weight format.
///
/// Q4_K and Q5_K share each weight row across a group of rows; Q8_0 groups a
/// narrower run and Q6_K and IQ4_XS only the narrow row limit. Zero means the
/// format has no gated kernel, which is also the per-token path: a layer whose
/// gate or up weights are such a format cannot run at all. The limits are the
/// kernel's own, from mmvq_limits.hpp: the two must not drift apart.
[[nodiscard]] constexpr std::size_t GatedRouteRows(
    core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
      return static_cast<std::size_t>(MMVQ_MAX_ROUTED_BATCH);
    case core::GgmlType::kQ8_0:
      return static_cast<std::size_t>(MMVQ_MAX_Q8_0_GATED_BATCH);
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kIQ4_XS:
      return static_cast<std::size_t>(MMVQ_MAX_BATCH_SIZE);
    default:
      return 0;
  }
}

/// The gate and up projections have a kernel for this format.
[[nodiscard]] constexpr bool GatedRouteSupported(core::GgmlType type) noexcept {
  return GatedRouteRows(type) > 0;
}

/// Formats the down projection's vector route takes. It walks the slot rows
/// one tile at a time with one expert per row and carries no row limit of its
/// own.
[[nodiscard]] constexpr bool DownVectorSupported(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kQ5_1 || type == core::GgmlType::kQ6_K ||
         type == core::GgmlType::kIQ4_XS || type == core::GgmlType::kQ8_0;
}

/// The down projection's grouped matrix route, which shares one gather and
/// one tiled activation quantization across all of an expert's slot rows.
[[nodiscard]] constexpr bool DownMatrixSupported(core::GgmlType type) noexcept {
  return DownVectorSupported(type);
}

/// Below this many tokens the grouped matrix route cannot fill the device and
/// the vector route's per-expert grouping wins. It is a floor on work, not a
/// correctness bound: both routes compute the same projection.
inline constexpr std::size_t kMatrixRouteRows = 16;

/// True when the gate and up projections share a format and a shape, which is
/// what lets one gathered activation feed both. The formats are held to Q4_K
/// because that is what this geometry is measured for; the dispatch itself
/// would take the others.
[[nodiscard]] constexpr bool PairMatrixSupported(
    core::GgmlType gate, core::GgmlType up, std::size_t gate_elements,
    std::size_t up_elements) noexcept {
  return gate == core::GgmlType::kQ4_K && up == core::GgmlType::kQ4_K &&
         gate_elements == up_elements;
}

/// The expert weight formats of one layer.
struct MoeRouteFormats {
  core::GgmlType gate{core::GgmlType::kF32};
  core::GgmlType up{core::GgmlType::kF32};
  core::GgmlType down{core::GgmlType::kF32};
  std::size_t gate_elements{0};
  std::size_t up_elements{0};
};

/// The down projection has a route for this format, on one chain or the
/// other. The gate and up weights are held to the smaller gated set, because
/// their kernel computes both projections in one pass.
[[nodiscard]] constexpr bool RoutedDownSupported(core::GgmlType type) noexcept {
  return DownMatrixSupported(type) || DownVectorSupported(type);
}

/// Empty when every routed projection of the layer has a kernel, otherwise
/// the reason one does not.
///
/// A layer the routed kernels cannot take fails on its first prefill today.
/// The loader asks this instead, so such a model is refused when it is opened.
[[nodiscard]] inline std::string MoeRouteProblem(const MoeRouteFormats& w) {
  const char* const accepted =
      "; the routed gate/up projections take Q4_K, Q5_K, Q6_K, IQ4_XS and "
      "Q8_0";
  if (!GatedRouteSupported(w.gate)) {
    return "the routed gate weights are " +
           std::string(core::ToString(w.gate)) + accepted;
  }
  if (!GatedRouteSupported(w.up)) {
    return "the routed up weights are " + std::string(core::ToString(w.up)) +
           accepted;
  }
  if (!RoutedDownSupported(w.down)) {
    return "the routed down weights are " +
           std::string(core::ToString(w.down)) +
           "; the routed down projection takes Q4_K, Q5_K, Q5_1, Q6_K, "
           "IQ4_XS and Q8_0";
  }
  return {};
}

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_MOE_ROUTE_HPP_
