// Pins the DFlash2 acceptance gate.
//
// The gate suspends speculative decoding when draft acceptance stops covering
// the verify rows. Two properties of it were wrong:
//
//   * The sample was too small to decide from. At the old 24-proposal minimum
//     (28 proposals, four rounds at a draft length of 7) a drafter running at
//     the documented F16 rate of 57% was suspended by chance alone in 9.4% of
//     requests. At 210 proposals that is 0.0%.
//
//   * The suspension was a latch. A suspended drafter makes no proposals, so
//     the ratio the gate reads freezes below the threshold and can never
//     recover within the request. Serving logs showed every request spending
//     exactly four rounds drafting and then decoding plainly for the rest of
//     the turn, which re-paid the measurement on every request.
//
// The policy is arithmetic, so it is checkable without a device.
#include "src/models/laguna/dflash_gate.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace gufo::models::laguna;

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "Assertion failed: %s\n", message);
    std::exit(1);
  }
}

// Feed rounds of `draft_length` proposals keeping `keep` of them, and return
// the number of rounds until the first transition. Returns 0 if the rounds ran
// out without deciding.
std::uint32_t Fill(GateState& state, std::uint32_t rounds,
                   std::uint32_t draft_length, std::uint32_t keep,
                   std::uint32_t window, GateOutcome* last) {
  for (std::uint32_t round = 1; round <= rounds; ++round) {
    const auto outcome =
        GateRecord(state, true, draft_length, keep, window, kGatePercent);
    if (last != nullptr)
      *last = outcome;
    if (outcome.transition != GateTransition::kNone)
      return round;
  }
  return 0;
}

void TestFreshStateDrafts() {
  const GateState state;
  Expect(GateAllowsDrafting(state, true), "a fresh gate allows drafting");
  Expect(GateAllowsDrafting(state, false), "a disabled gate allows drafting");
}

void TestNoDecisionBeforeTheWindowFills() {
  GateState state;
  const std::uint32_t rounds =
      Fill(state, 29, 7, 0, kGateWindowProposals, nullptr);
  Expect(rounds == 0, "29 rounds of a 30-round window do not decide");
  Expect(state.proposed == 29 * 7, "the window counts every proposal");
  Expect(!state.suspended, "an incomplete window does not suspend");
  Expect(GateAllowsDrafting(state, true), "drafting continues while measuring");
}

void TestWindowBelowThresholdSuspends() {
  GateState state;
  GateOutcome last;
  // 30 rounds of 7 keeping 2 is 60/210 = 28.6%.
  const std::uint32_t rounds =
      Fill(state, 30, 7, 2, kGateWindowProposals, &last);
  Expect(rounds == 30, "the full window is needed to decide");
  Expect(last.transition == GateTransition::kSuspended,
         "a window below the threshold suspends");
  Expect(last.window_proposed == 210, "the outcome reports the window size");
  Expect(last.window_accepted == 60, "the outcome reports what it measured");
  Expect(state.suspended, "the state records the suspension");
  Expect(state.proposed == 0, "the counters reset after a decision");
  Expect(state.skip_rounds == kGateProbeBaseRounds,
         "the first probe waits the base delay");
}

void TestWindowAboveThresholdKeepsDrafting() {
  GateState state;
  GateOutcome last;
  // 30 rounds keeping 4 is 120/210 = 57.1%, the documented F16 rate.
  const std::uint32_t rounds =
      Fill(state, 30, 7, 4, kGateWindowProposals, &last);
  Expect(last.transition == GateTransition::kNone,
         "a window above the threshold does not suspend");
  Expect(rounds == 0, "no transition at the documented F16 rate");
  Expect(!state.suspended, "the documented F16 rate keeps drafting");
  Expect(GateAllowsDrafting(state, true), "a passing window keeps drafting");
}

// The reason the window grew: the same true rate that the old minimum
// suspended on noise, the current one reads correctly.
void TestTheOldMinimumWasNoise() {
  // A drafter at 57% whose first 28 proposals happen to keep only 12 is
  // 42.9%, which is on the wrong side of a 45% threshold.
  GateState small;
  GateOutcome small_last;
  Fill(small, 4, 7, 3, 28, &small_last);
  Expect(small.suspended, "28 proposals at 42.9% suspend under the old size");

  // The same rate over the current window keeps 119 of 210 (56.7%).
  GateState large;
  GateOutcome large_last;
  Fill(large, 30, 7, 4, kGateWindowProposals, &large_last);
  Expect(!large.suspended,
         "210 proposals at 56.7% do not suspend, so a 57% drafter survives");
}

void TestSuspensionIsProbedAndRecovers() {
  GateState state;
  Fill(state, 30, 7, 1, kGateWindowProposals, nullptr);
  Expect(state.suspended, "the first window suspends");

  for (std::uint32_t i = 0; i < kGateProbeBaseRounds; ++i) {
    Expect(!GateAllowsDrafting(state, true), "rounds before the probe skip");
    GateObserveSkip(state);
  }
  Expect(GateAllowsDrafting(state, true),
         "the probe round after the delay may draft");

  // The probe measures a healthy drafter.
  GateOutcome probe;
  const std::uint32_t rounds =
      Fill(state, 30, 7, 4, kGateWindowProposals, &probe);
  Expect(rounds == 30, "the probe fills a full window");
  Expect(probe.transition == GateTransition::kResumed,
         "a passing probe resumes drafting");
  Expect(!state.suspended, "the state clears the suspension");
  Expect(state.backoff == 0, "a resumed drafter clears its backoff");
  Expect(GateAllowsDrafting(state, true), "drafting continues after resuming");
}

void TestFailedProbesBackOff() {
  GateState state;
  Fill(state, 30, 7, 1, kGateWindowProposals, nullptr);

  std::uint32_t expected = kGateProbeBaseRounds;
  for (int attempt = 1; attempt <= 6; ++attempt) {
    Expect(state.skip_rounds == expected, "the delay is the current backoff");
    for (std::uint32_t i = 0; i < state.skip_rounds; ++i)
      GateObserveSkip(state);
    GateOutcome probe;
    Fill(state, 30, 7, 1, kGateWindowProposals, &probe);
    Expect(probe.transition == GateTransition::kProbeFailed,
           "a failing probe reports the failure");
    expected =
        expected * 2 > kGateProbeMaxRounds ? kGateProbeMaxRounds : expected * 2;
    Expect(state.backoff == expected, "each failure doubles the delay");
  }
  Expect(state.backoff == kGateProbeMaxRounds, "the delay is capped");
  Expect(state.suspended, "a drafter that keeps failing stays suspended");
}

void TestDisabledGateNeverSuspends() {
  GateState state;
  for (int round = 0; round < 40; ++round) {
    const auto outcome =
        GateRecord(state, false, 7, 0, kGateWindowProposals, kGatePercent);
    Expect(outcome.transition == GateTransition::kNone,
           "a disabled gate records no transition");
  }
  Expect(!state.suspended, "a disabled gate never suspends");
  Expect(GateAllowsDrafting(state, false), "a disabled gate always drafts");
}

void TestZeroWindowNeverDecides() {
  GateState state;
  const auto outcome = GateRecord(state, true, 7, 0, 0, kGatePercent);
  Expect(outcome.transition == GateTransition::kNone,
         "a zero window cannot decide");
  Expect(!state.suspended, "a zero window leaves the drafter alone");
}

}  // namespace

int main() {
  TestFreshStateDrafts();
  TestNoDecisionBeforeTheWindowFills();
  TestWindowBelowThresholdSuspends();
  TestWindowAboveThresholdKeepsDrafting();
  TestTheOldMinimumWasNoise();
  TestSuspensionIsProbedAndRecovers();
  TestFailedProbesBackOff();
  TestDisabledGateNeverSuspends();
  TestZeroWindowNeverDecides();

  std::printf(
      "dflash gate: window %u proposals, threshold %u%%, probe %u..%u rounds\n",
      kGateWindowProposals, kGatePercent, kGateProbeBaseRounds,
      kGateProbeMaxRounds);
  return 0;
}
