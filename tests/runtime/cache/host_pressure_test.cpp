#include "src/runtime/cache/host_pressure.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "src/runtime/cache/retention.hpp"
#include "tests/runtime/cache/prefix_index_fixture.hpp"

using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace {

constexpr std::size_t kGiB = std::size_t{1} << 30;
constexpr std::size_t kMiB = std::size_t{1} << 20;

void UnreadableHostLeavesTheBudgetAlone() {
  // A failed read is evidence about the reader. Trimming a cache because
  // /proc could not be opened is the failure mode this path must avoid.
  const auto verdict = HostPressure(8 * kGiB, std::nullopt, 4 * kGiB, 0);
  assert(verdict.ram_ceiling_bytes == 8 * kGiB);
  assert(!verdict.should_trim);
}

void ComfortableHostKeepsTheConfiguredCeiling() {
  const auto verdict =
      HostPressure(8 * kGiB, std::uint64_t{64} * kGiB, 4 * kGiB, 0);
  assert(verdict.ram_ceiling_bytes == 8 * kGiB);
  assert(!verdict.should_trim);
}

void TightHostTightensTheCeiling() {
  const auto verdict =
      HostPressure(8 * kGiB, std::uint64_t{10} * kGiB, 4 * kGiB, 0);
  assert(verdict.ram_ceiling_bytes == 6 * kGiB);
  assert(!verdict.should_trim);
}

void ShortHostHalvesItselfInsteadOfZeroing() {
  // The floor is capped at half of what the host has, so a reserve the host
  // cannot pay never takes the whole available figure. A flat 4 GiB floor read
  // 3.19 GiB available as zero and the cache retained nothing on a host that
  // still had 1.5 GiB to lend it.
  assert(HostPressure(8 * kGiB, std::uint64_t{4} * kGiB, 4 * kGiB, 0)
             .ram_ceiling_bytes == 2 * kGiB);
  assert(HostPressure(8 * kGiB, std::uint64_t{3} * kGiB, 4 * kGiB, 0)
             .ram_ceiling_bytes == std::uint64_t{3} * kGiB / 2);
  assert(HostPressure(8 * kGiB, std::uint64_t{1} * kMiB, 4 * kGiB, 0)
             .ram_ceiling_bytes == kMiB / 2);
  // Only the overshoot test asks for a trim, and a cache holding nothing is
  // not trimming however short the host is.
  assert(!HostPressure(8 * kGiB, std::uint64_t{1} * kMiB, 4 * kGiB, 0)
              .should_trim);
}

void PressureNeverZeroesAGrantTheHostCanAfford() {
  // The regression: the constructor sized a 4 MiB cache with min(4 GiB,
  // available/2) left to the host, then this reading reserved a flat 4 GiB
  // from the same 3.19 GiB and reported zero, so every capture was refused.
  // The two readings answer one question and must not disagree.
  constexpr std::size_t configured = 4 * kMiB;
  const auto verdict =
      HostPressure(configured, std::uint64_t{3195} * kMiB, 4 * kGiB, 0);
  assert(verdict.ram_ceiling_bytes == configured);
  assert(!verdict.should_trim);
}

void CeilingNeverRisesAboveTheConfiguredBudget() {
  const auto verdict =
      HostPressure(1 * kGiB, std::uint64_t{64} * kGiB, 4 * kGiB, 0);
  assert(verdict.ram_ceiling_bytes == 1 * kGiB);
}

void TrimNeedsAWholeMarginOfOvershoot() {
  // 12 GiB available with a 4 GiB floor affords exactly the configured 8 GiB.
  const auto sample = std::uint64_t{12} * kGiB;
  assert(HostPressure(8 * kGiB, sample, 4 * kGiB, 0).ram_ceiling_bytes ==
         8 * kGiB);
  // One byte short of the margin is noise, and reacting to it would evict a
  // checkpoint the next turn wants back.
  assert(!HostPressure(8 * kGiB, sample, 4 * kGiB,
                       8 * kGiB + kHostPressureMarginBytes - 1)
              .should_trim);
  assert(HostPressure(8 * kGiB, sample, 4 * kGiB,
                      8 * kGiB + kHostPressureMarginBytes)
             .should_trim);
  assert(HostPressure(8 * kGiB, sample, 4 * kGiB, 16 * kGiB).should_trim);
  assert(!HostPressure(8 * kGiB, sample, 4 * kGiB, 8 * kGiB).should_trim);
}

void OvershootTestDoesNotWrap() {
  // Comparing down from held rather than up from the ceiling keeps a held
  // value near SIZE_MAX from flipping the margin test. Adding held back to
  // the sample saturates instead of wrapping, so a huge holding cannot turn
  // into a small availability.
  const auto verdict = HostPressure(8 * kGiB, std::uint64_t{4} * kGiB, 4 * kGiB,
                                    std::numeric_limits<std::size_t>::max());
  assert(verdict.ram_ceiling_bytes == 8 * kGiB);
  assert(verdict.should_trim);
}

void CacheDoesNotChaseItsOwnPins() {
  // The regression: MemAvailable already leaves out the cache's pinned pages,
  // so with the ceiling read against the live figure alone every capture
  // lowered the ceiling too and held settled at half the headroom above the
  // floor. The held bytes are added back, so the ceiling is what the host
  // affords beside the cache.
  // 9 GiB held and 9 GiB still available: 18 GiB beside the cache affords 14
  // and the 13 GiB budget binds.
  const auto roomy =
      HostPressure(13 * kGiB, std::uint64_t{9} * kGiB, 4 * kGiB, 9 * kGiB);
  assert(roomy.ram_ceiling_bytes == 13 * kGiB);
  assert(!roomy.should_trim);
  // Another owner takes 8 GiB: 1 GiB still available holds a ceiling of 6, so
  // the cache gives the overshoot back.
  const auto squeezed =
      HostPressure(13 * kGiB, std::uint64_t{1} * kGiB, 4 * kGiB, 9 * kGiB);
  assert(squeezed.ram_ceiling_bytes == 6 * kGiB);
  assert(squeezed.should_trim);
  // A cache at its budget on a host with room to spare is left alone, which
  // is the case the old reading halved.
  assert(!HostPressure(13 * kGiB, std::uint64_t{12} * kGiB, 4 * kGiB,
                       13 * kGiB)
              .should_trim);
}

void ZeroFloorAffordsAllAvailability() {
  const auto verdict = HostPressure(8 * kGiB, std::uint64_t{2} * kGiB, 0, 0);
  assert(verdict.ram_ceiling_bytes == 2 * kGiB);
}

void TrimKeepsTheLastRecord() {
  // The regression this guards: one checkpoint larger than the ceiling was
  // evicted and re-captured every request, 48 GiB of pinned host backing in
  // thirteen minutes. One record is the floor because it still serves reuse.
  assert(!ShouldTrimRecord(1, 5 * kGiB, 3 * kGiB));
  assert(!ShouldTrimRecord(0, 5 * kGiB, 3 * kGiB));
  // With more than one, trimming can bring the cache under the ceiling.
  assert(ShouldTrimRecord(2, 5 * kGiB, 3 * kGiB));
  // Over-by-one-byte still trims; the margin belongs to HostPressure, which
  // decides whether an overshoot is worth acting on at all.
  assert(ShouldTrimRecord(2, 3 * kGiB + 1, 3 * kGiB));
  // At or under the ceiling there is nothing to do however many records exist.
  assert(!ShouldTrimRecord(4, 3 * kGiB, 3 * kGiB));
  assert(!ShouldTrimRecord(4, 1 * kGiB, 3 * kGiB));
}

struct PressureFixture {
  ResourceLedger ledger{kIndexLimits};
  PrefixIndex index{ledger};
  RetentionPolicy policy;
  PressureFixture() : policy(ledger, index) {
    index.Register({1}, kIndexComponents);
  }
  bool Offer(const std::vector<Token>& tokens, std::size_t payload) {
    RetentionRequest request;
    request.tokens = tokens;
    request.compatibility = {1};
    request.new_payload_bytes = payload;
    return policy.Admit(request,
                        [&] { return IndexCheckpoint(ledger, tokens, {1}); });
  }
};

void RamBudgetTakesTheMinimum() {
  PressureFixture fixture;
  assert(fixture.policy.RamBudget() == kIndexLimits.ram_bytes);
  fixture.policy.SetHostRamCeiling(1024);
  assert(fixture.policy.RamBudget() == 1024);
  // Clearing restores the ledger's own limit rather than leaving the last
  // sample in force, which is what an unreadable host must do.
  fixture.policy.SetHostRamCeiling(std::nullopt);
  assert(fixture.policy.RamBudget() == kIndexLimits.ram_bytes);
  // A ceiling above the ledger limit is not a relaxation.
  fixture.policy.SetHostRamCeiling(kIndexLimits.ram_bytes * 2);
  assert(fixture.policy.RamBudget() == kIndexLimits.ram_bytes);
}

void CeilingGatesAdmission() {
  PressureFixture fixture;
  // The ledger allows 4 GiB per category here, so this payload is admitted
  // freely until a host ceiling says otherwise.
  assert(fixture.Offer({1, 2, 3, 4}, 64));
  fixture.policy.SetHostRamCeiling(16);
  assert(!fixture.Offer({5, 6, 7, 8}, 64));
  fixture.policy.SetHostRamCeiling(std::nullopt);
  assert(fixture.Offer({9, 10, 11, 12}, 64));
}

void CeilingGatesReclaim() {
  PressureFixture fixture;
  RetentionRequest request;
  request.compatibility = {1};
  request.new_payload_bytes = 64;
  fixture.policy.SetHostRamCeiling(16);
  // The host cannot afford the payload, so reclaiming a victim for it would
  // evict a checkpoint for nothing.
  assert(!fixture.policy.Reclaim(request));
}

void DiskOnlyBackingFollowsTheLiveHost() {
  // The plan reads zero on a host whose model fills RAM, and the live host
  // still has room to write a checkpoint through, so the backing takes the
  // larger of the two rather than the plan's zero.
  assert(DiskOnlyBackingBytes(0, 275 * kMiB, 512 * kMiB) == 275 * kMiB / 2);
  // Half the room, not all of it: the backing shares its pool with the
  // prefill arena.
  assert(DiskOnlyBackingBytes(512 * kMiB, 0, 512 * kMiB) == 256 * kMiB);
  // The cap holds on a host with room to spare.
  assert(DiskOnlyBackingBytes(4 * kGiB, 0, 512 * kMiB) == 512 * kMiB);
  assert(DiskOnlyBackingBytes(8 * kGiB, 8 * kGiB, 512 * kMiB) == 512 * kMiB);
  // A host with nothing to lend sizes nothing, and the caller serves without
  // a disk cache instead of building a zero-byte queue.
  assert(DiskOnlyBackingBytes(0, 0, 512 * kMiB) == 0);
}

}  // namespace

int main() {
  UnreadableHostLeavesTheBudgetAlone();
  ComfortableHostKeepsTheConfiguredCeiling();
  TightHostTightensTheCeiling();
  ShortHostHalvesItselfInsteadOfZeroing();
  PressureNeverZeroesAGrantTheHostCanAfford();
  CeilingNeverRisesAboveTheConfiguredBudget();
  TrimNeedsAWholeMarginOfOvershoot();
  OvershootTestDoesNotWrap();
  CacheDoesNotChaseItsOwnPins();
  ZeroFloorAffordsAllAvailability();
  TrimKeepsTheLastRecord();
  RamBudgetTakesTheMinimum();
  CeilingGatesAdmission();
  CeilingGatesReclaim();
  DiskOnlyBackingFollowsTheLiveHost();
  return 0;
}
