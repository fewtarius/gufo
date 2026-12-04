#include "src/runtime/hip/context_fit.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

}  // namespace

int main() {
  using gufo::hip::ContextFit;
  using gufo::hip::FitContext;
  using gufo::hip::kContextBoundary;
  using gufo::hip::kMinClampContext;
  constexpr std::uint64_t kGiB = 1ull << 30;

  Expect(kContextBoundary == 4096, "contexts are served in 4096-token bounds");
  Expect(kMinClampContext == 1024, "the clamp floor is 1024 tokens");

  // A window that fits is returned unchanged and never rounded down: the
  // clamp is a fallback, not a policy.
  const auto whole = FitContext(1048576, 128 * kGiB,
                                [](std::uint32_t) { return std::size_t{1}; });
  Expect(!whole.clamped, "a window that fits is not clamped");
  Expect(whole.context == 1048576, "a window that fits is kept whole");

  // A footprint linear in the context, as every per-token state is: 2048
  // bytes per token plus 1 MiB of fixed state. 4 GiB of budget leaves room
  // for 2,097,152 tokens but the window is 1,048,576, so it fits whole.
  const auto linear = [](std::uint32_t context) {
    return std::size_t{1024 * 1024} + std::size_t{2048} * context;
  };
  Expect(!FitContext(1048576, 4 * kGiB, linear).clamped,
         "a linear footprint that fits the window is kept");

  // Half the window's footprint does not fit: the clamp lands on the largest
  // 4096 boundary under what the budget carries.
  // (2 GiB - 1 MiB) / 2048 = 1,047,552 tokens -> 255 * 4096 = 1,044,480.
  const auto half = FitContext(1048576, 2 * kGiB, linear);
  Expect(half.clamped, "a footprint above the budget is clamped");
  Expect(half.context == 1044480, "the clamp lands on a 4096 boundary");
  Expect(linear(half.context) <= 2 * kGiB, "the chosen context fits");
  Expect(linear(half.context + 4096) > 2 * kGiB,
         "the next boundary does not fit");

  // Below one boundary the clamp keeps the exact context: rounding to 0
  // would throw away the only size that fits.
  // A budget of 6 MiB carries (6 - 1) MiB / 2048 = 2560 tokens.
  const auto tiny = FitContext(1048576, 6 * 1024 * 1024, linear);
  Expect(tiny.clamped, "a tiny budget is clamped");
  Expect(tiny.context == 2560, "a sub-boundary fit keeps its exact size");

  // Nothing fits: report 0 and let the caller pick its refusal.
  const auto none = FitContext(1048576, 1024, linear);
  Expect(none.clamped, "an impossible budget is a clamp");
  Expect(none.context == 0, "an impossible budget reports 0");

  // A window smaller than the floor cannot be clamped to it.
  Expect(FitContext(0, kGiB, linear).context == 0, "an empty window stays 0");
  Expect(FitContext(64, 0, linear).context == 0,
         "a window under the floor does not fit an empty budget");

  // The footprint is the family's to build: two sessions halve the context a
  // budget carries, which is what a --sessions 2 load must do.
  const auto one = FitContext(1048576, 2 * kGiB, [&](std::uint32_t context) {
    return linear(context);
  });
  const auto two = FitContext(1048576, 2 * kGiB, [&](std::uint32_t context) {
    return 2 * linear(context);
  });
  Expect(two.clamped && one.clamped, "both session counts clamp");
  Expect(two.context < one.context, "two sessions carry less context");

  // The reported deck case: one Inkling 2 session at the native 1,048,576
  // window needs 17.4 GiB, and 4.1 GiB of heap is free once the weights are
  // resident. The context is the honest 17837 bytes a token of q8_0 K/V
  // costs, and the clamp must stay under the budget rather than fall to the
  // floor.
  constexpr std::uint64_t kPerToken = 17837;
  constexpr std::uint64_t kSessionBytesAtNative = 18703891432ull;
  const auto inkling = [](std::uint32_t context) {
    return std::size_t{18703891432ull - 17837ull * 1048576ull} +
           std::size_t{17837ull} * context;
  };
  Expect(inkling(1048576) == kSessionBytesAtNative,
         "the inkling footprint matches the reported session");
  const auto deck = FitContext(1048576, 4401868800ull, inkling);
  Expect(deck.clamped, "the deck's window is clamped");
  Expect(deck.context == 245760, "the deck's clamp is 60 boundaries, 245,760");
  Expect(inkling(deck.context) <= 4401868800ull,
         "the deck's clamp fits the free heap");
  Expect(kPerToken * 1048576ull < kSessionBytesAtNative,
         "the per-token cost leaves fixed state behind");

  std::cout << "Context fit checks passed.\n";
  return 0;
}
