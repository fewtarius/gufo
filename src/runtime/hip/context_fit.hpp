#ifndef GUFO_CORE_HIP_CONTEXT_FIT_HPP_
#define GUFO_CORE_HIP_CONTEXT_FIT_HPP_

#include <cstdint>

namespace gufo::hip {

/// A context is served in whole multiples of this many tokens, so a clamp
/// lands on a size an operator recognizes instead of an arbitrary one.
inline constexpr std::uint32_t kContextBoundary = 4096;

/// The smallest context a clamp will pick. A session below it has no working
/// room for a prompt and a reply.
inline constexpr std::uint32_t kMinClampContext = 1024;

struct ContextFit {
  /// The chosen context: `native` when the whole window fits, a smaller
  /// boundary when it does not, and 0 when not even kMinClampContext fits.
  std::uint32_t context{0};
  /// True when `context` is below the requested window (0 included: the
  /// window does not fit at any size the clamp would pick).
  bool clamped{false};
};

/// The largest context at or below `native` whose footprint fits `budget`.
///
/// `footprint(context)` returns the bytes the family declares for that
/// context: the per-session state times the sessions, plus whatever scratch
/// the family keeps. It must not be decreasing in the context, which is true
/// of every per-token state a family declares, so the search is a binary
/// search over the window rather than a walk.
///
/// A family that fits the whole window returns it unchanged: the clamp is a
/// fallback, not a policy. When nothing fits the result is context 0, and the
/// caller decides whether to refuse the load or serve its floor.
template<typename Footprint>
[[nodiscard]] ContextFit FitContext(std::uint32_t native, std::uint64_t budget,
                                    Footprint&& footprint) {
  if (native == 0) {
    return ContextFit{};
  }
  if (footprint(native) <= budget) {
    return ContextFit{native, false};
  }
  std::uint32_t low = kMinClampContext;
  std::uint32_t high = native - 1;
  std::uint32_t best = 0;
  while (low <= high) {
    const std::uint32_t middle = low + (high - low) / 2;
    if (footprint(middle) <= budget) {
      best = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  if (best == 0) {
    // Nothing at or above the floor fits. The caller refuses or serves its
    // floor; either way the window was reduced.
    return ContextFit{0, true};
  }
  const std::uint32_t boundary = (best / kContextBoundary) * kContextBoundary;
  return ContextFit{boundary >= kMinClampContext ? boundary : best, true};
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_CONTEXT_FIT_HPP_
