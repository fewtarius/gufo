#ifndef GUFO_MODELS_LAGUNA_DFLASH_GATE_HPP_
#define GUFO_MODELS_LAGUNA_DFLASH_GATE_HPP_

#include <algorithm>
#include <cstdint>

namespace gufo::models::laguna {

// DFlash2 drafting only pays when enough drafts stick. Measured on gfx1151
// (docs/internal/models/laguna/KV-Q8.md, BENCHMARKS.md), break-even sits near
// 45-50% acceptance at depth: 57% acceptance decodes 24.5 tok/s against 18-21
// plain, 40% decodes 16.1 against 18.1.
inline constexpr std::uint32_t kGatePercent = 45;

// A decision needs enough draws to be a decision.
//
// A draft round proposes `draft_length` tokens and publishes at least one, so
// filling a window of `N` proposals costs about `N / (1 + draft_length * p)`
// tokens. At a draft length of 7 that is ~53 tokens at 11% acceptance, ~124 at
// 45% and ~150 at 57%, so the window completes precisely when acceptance is
// low enough for the rounds themselves to be cheap. 210 is 30 rounds.
//
// The old minimum of 24 (28 proposals, four rounds) was dominated by noise: a
// drafter running at the documented F16 rate of 57% is suspended by chance
// alone in 9.4% of requests, and one sitting on the 45% threshold in 48.7%.
// At 210 proposals those become 0.0% and 50.1%.
inline constexpr std::uint32_t kGateWindowProposals = 210;

// Plain-decode rounds to wait after a suspension before probing again, doubled
// on each failed probe. A suspended drafter makes no proposals, so a latching
// gate can never observe an improvement: the ratio it reads stays frozen below
// the threshold for the rest of the request. Probing keeps the decision
// reversible; the backoff keeps a genuinely poor drafter from spending a
// measurement every few rounds.
inline constexpr std::uint32_t kGateProbeBaseRounds = 32;
inline constexpr std::uint32_t kGateProbeMaxRounds = 512;

struct GateState {
  /// Proposals counted in the window under measurement.
  std::uint32_t proposed = 0;
  std::uint32_t accepted = 0;
  /// Suspended: drafting is skipped except on a probe round.
  bool suspended = false;
  /// Plain-decode rounds left before the next probe.
  std::uint32_t skip_rounds = 0;
  /// Rounds to skip after the next failed probe.
  std::uint32_t backoff = 0;
};

enum class GateTransition {
  kNone,
  /// The window failed and drafting stops until the probe delay elapses.
  kSuspended,
  /// A probe window passed and drafting resumes.
  kResumed,
  /// A probe window failed; drafting stops again with a longer delay.
  kProbeFailed,
};

/// What one recorded round decided, with the window it decided on so the
/// caller can report the ratio it measured rather than the counters it has
/// already reset.
struct GateOutcome {
  GateTransition transition = GateTransition::kNone;
  std::uint32_t window_proposed = 0;
  std::uint32_t window_accepted = 0;
};

/// Whether this decode round may draft.
[[nodiscard]] inline bool GateAllowsDrafting(const GateState& state,
                                             bool enabled) noexcept {
  if (!enabled || !state.suspended)
    return true;
  return state.skip_rounds == 0;
}

/// Account for a round that drafted `proposed` tokens and kept `accepted`.
[[nodiscard]] inline GateOutcome GateRecord(GateState& state, bool enabled,
                                            std::uint32_t proposed,
                                            std::uint32_t accepted,
                                            std::uint32_t window,
                                            std::uint32_t percent) noexcept {
  state.proposed += proposed;
  state.accepted += accepted;
  if (!enabled || window == 0 || state.proposed < window)
    return {};

  GateOutcome outcome;
  outcome.window_proposed = state.proposed;
  outcome.window_accepted = state.accepted;
  const bool passing = state.accepted * 100U >= percent * state.proposed;
  const bool was_suspended = state.suspended;
  state.proposed = 0;
  state.accepted = 0;

  if (passing) {
    state.suspended = false;
    state.skip_rounds = 0;
    state.backoff = 0;
    outcome.transition =
        was_suspended ? GateTransition::kResumed : GateTransition::kNone;
    return outcome;
  }

  state.suspended = true;
  state.backoff = state.backoff == 0
                      ? kGateProbeBaseRounds
                      : std::min(state.backoff * 2, kGateProbeMaxRounds);
  state.skip_rounds = state.backoff;
  outcome.transition =
      was_suspended ? GateTransition::kProbeFailed : GateTransition::kSuspended;
  return outcome;
}

/// Account for a round that decoded plainly instead of drafting.
inline void GateObserveSkip(GateState& state) noexcept {
  if (state.suspended && state.skip_rounds > 0)
    --state.skip_rounds;
}

}  // namespace gufo::models::laguna

#endif  // GUFO_MODELS_LAGUNA_DFLASH_GATE_HPP_
