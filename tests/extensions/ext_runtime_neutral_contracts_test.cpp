// Neutral contracts the extension runtime owns after Card 09 (RFC step 6).
//
// This executable links only `gufo_ext_runtime` among Gufo libraries: if the
// continuation bases, host budgets, reasoning tags or the default device probe
// needed a serving or HTTP object, this link would fail.
//
// The capture/backing contract is cache-owned
// (`src/runtime/cache/component_resources.hpp` and
// `cache::Adapter::BackingPlan`); its coverage lives in cache_adapter_test,
// because gufo_ext_runtime does not link the cache tier.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/cancellable_gate.hpp>
#include <gufo/ext/continuation.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/device_probe.hpp>
#include <gufo/ext/draft_backend.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/model_config.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/platform/library.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include <gufo/ext/platform/pages.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <gufo/ext/platform/process.hpp>
#include <gufo/ext/platform/publish.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/reasoning.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/session_mode.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <gufo/ext/text_contracts.hpp>
#include <gufo/ext/tts.hpp>
#include <gufo/ext/types.hpp>
#include <gufo/ext/utf8.hpp>
#include <gufo/ext/version.hpp>
#include <gufo/ext/video.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void Expect(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what);
  }
}

// The cache only ever sees these bases: it cannot inspect model bytes.
class FakeState final : public gufo::ext::ContinuationState {
public:
  [[nodiscard]] bool invalidated() const noexcept { return invalidated_; }
  void Invalidate() noexcept override { invalidated_ = true; }

private:
  bool invalidated_{false};
};

void CheckContinuationBases() {
  FakeState state;
  gufo::ext::ContinuationState& base = state;
  base.Invalidate();
  Expect(state.invalidated(), "Invalidate reaches the model implementation");

  const gufo::ext::ContinuationInputPrefix prefixes[] = {{4, {1, 2}},
                                                         {8, {3, 4}}};
  const std::vector<std::uint8_t> complete{9, 9};
  const auto inside = gufo::ext::PrefixInputIdentity(
      complete, std::span<const gufo::ext::ContinuationInputPrefix>(prefixes),
      3);
  Expect(inside.size() == 2 && inside[0] == 1, "prefix identity inside");
  const auto after = gufo::ext::PrefixInputIdentity(
      complete, std::span<const gufo::ext::ContinuationInputPrefix>(prefixes),
      9);
  Expect(after.size() == 2 && after[0] == 9, "complete identity after bounds");
  static_assert(sizeof(gufo::ext::ContinuationToken) == sizeof(std::uint32_t),
                "token id stays a 32-bit id");
}

// The reserve is a cap on the ceiling, not a demand: a unified-memory host
// whose model owns most of RAM has less available than a flat reserve, and a
// flat reserve there saturates the ceiling to zero and turns the checkpoint
// cache off. The profiles below are the two hosts this rule must serve: a
// small APU whose weights are most of RAM, and a large APU where the reserve
// does apply in full. Both go through the same function, so a large host is
// unchanged byte for byte and a small one degrades instead of refusing.
void CheckHostReserveProfiles() {
  using gufo::ext::HostMemorySample;
  constexpr auto gib = std::uint64_t{1} << 30;
  constexpr auto mib = std::uint64_t{1} << 20;

  // A 25 GiB APU carrying a 20 GiB model: what is left after the load is far
  // below the flat reserve.
  const HostMemorySample small_apu{.available = 2543 * mib,
                                   .outstanding = 1020 * mib};
  const auto small_reserve = gufo::ext::HostReserveBytes(small_apu);
  Expect(small_reserve == small_apu.available / 2,
         "a small host reserves half its available memory");
  Expect(small_reserve < gufo::ext::kHostSnapshotHeadroomBytes,
         "the small host caps the flat reserve");
  Expect(gufo::ext::SnapshotCeilingBytes(small_apu) ==
             small_apu.available / 2 - small_apu.outstanding,
         "a small host keeps a ceiling the flat reserve would zero");
  Expect(gufo::ext::SnapshotCeilingBytes(small_apu) > 0,
         "a host with memory free is never refused outright");

  // A 128 GiB APU: available exceeds twice the reserve, so the cap does not
  // bind and the ceiling is what the flat reserve always produced.
  const HostMemorySample large_apu{.available = 90 * gib,
                                   .outstanding = 1 * gib};
  Expect(gufo::ext::HostReserveBytes(large_apu) ==
             gufo::ext::kHostSnapshotHeadroomBytes,
         "a large host reserves the full constant");
  Expect(gufo::ext::SnapshotCeilingBytes(large_apu) ==
             90 * gib - gufo::ext::kHostSnapshotHeadroomBytes - 1 * gib,
         "a large host ceiling is unchanged by the cap");
  Expect(
      gufo::ext::HostReserveBytes(large_apu) ==
          gufo::ext::HostReserveBytes(HostMemorySample{.available = 512 * gib}),
      "the cap saturates at the constant once available is twice it");

  // Monotone in available memory: more free memory never yields less ceiling.
  std::uint64_t previous = 0;
  for (auto available = std::uint64_t{1} * gib; available <= 16 * gib;
       available += 1 * gib) {
    const auto ceiling = gufo::ext::SnapshotCeilingBytes(
        HostMemorySample{.available = available});
    Expect(ceiling >= previous, "the ceiling never falls as memory is freed");
    previous = ceiling;
  }
  // Below the point where the cap binds, every doubling of available memory
  // still raises the ceiling: the reserve cannot outgrow what exists.
  Expect(gufo::ext::SnapshotCeilingBytes(
             HostMemorySample{.available = 2 * gib}) > 0,
         "2 GiB available still admits a cache");
  Expect(gufo::ext::HostReserveBytes(HostMemorySample{.available = 0}) == 0,
         "no available memory reserves nothing");
  Expect(gufo::ext::SnapshotCeilingBytes(HostMemorySample{
             .available = 1 * gib, .outstanding = 1 * gib}) == 0,
         "outstanding state still consumes the whole ceiling");
}

void CheckHostBudgets() {
  const auto meminfo = gufo::ext::MeminfoAvailableBytes(
      "MemTotal:       131072000 kB\n"
      "MemFree:          102400 kB\n"
      "MemAvailable:    8000000 kB\n");
  Expect(meminfo.has_value() && *meminfo == 8000000ULL * 1024,
         "MemAvailable parses in bytes");
  Expect(!gufo::ext::MeminfoAvailableBytes("MemTotal: 4000 kB\n"),
         "missing MemAvailable stays nullopt");
  // The two budget functions each sample live RAM, so they are checked against
  // the relation their formulas imply -- budget = pinnable / 2 and ceiling =
  // pinnable + CmaFree - max(CmaFree, reserve), between pinnable - reserve and
  // pinnable -- rather than a ratio between independent samples. A zero
  // ceiling now means outstanding state took more than the reserve left, not
  // that the host is small, so it is no longer a legitimate answer merely for
  // one; the allowance covers the drift between the two reads.
  const auto budget =
      static_cast<std::uint64_t>(gufo::ext::HostSnapshotBudgetBytes());
  const auto ceiling =
      static_cast<std::uint64_t>(gufo::ext::HostSnapshotCeilingBytes());
  constexpr std::uint64_t kDriftBytes = std::uint64_t{256} << 20;
  Expect(ceiling <= budget * 2 + 2 * kDriftBytes,
         "the ceiling never exceeds pinnable memory");
  if (ceiling == 0) {
    const auto live = gufo::ext::SampleHostMemory();
    const auto reserve = gufo::ext::HostReserveBytes(live);
    Expect(live.cma_free >= live.available ||
               live.outstanding >=
                   live.available - std::max(live.cma_free, reserve),
           "a zero ceiling means the reserve was already spent");
  } else {
    Expect(ceiling + gufo::ext::kHostSnapshotHeadroomBytes + 2 * kDriftBytes >=
               budget * 2,
           "both budgets come from the same host measurement");
  }
  const gufo::ext::HostMemorySample sample{.available = 40ULL << 30,
                                           .cma_free = 8ULL << 30};
  Expect(gufo::ext::SnapshotCeilingBytes(sample) == 32ULL << 30,
         "free CMA pages and the headroom overlap");
  Expect(gufo::ext::kHostSnapshotHeadroomBytes == (std::uint64_t{4} << 30),
         "headroom stays 4 GiB");
  CheckHostReserveProfiles();
}

void CheckReasoningTags() {
  const gufo::ext::ReasoningTags tags{"<think>", "</think>", {"</think>"}};
  Expect(tags.start == "<think>" && tags.forced_end == "</think>",
         "reasoning tags carry their literals");
  Expect(tags.ends.size() == 1 && tags.ends[0] == "</think>",
         "reasoning ends list");
}

void CheckDeviceProbe() {
  // The header exposes no device types, so this compiles with or without HIP.
  gufo::ext::DeviceProbe probe;
  const auto status = probe.Poll();
  Expect(status == gufo::ext::DeviceProbeStatus::kUsable ||
             status == gufo::ext::DeviceProbeStatus::kPending ||
             status == gufo::ext::DeviceProbeStatus::kLost,
         "probe reports a defined status");
  // A probe still pending at its bound reports the device usable, so a slow
  // queue never cancels a request that has not failed.
  Expect(probe.WaitUsable(std::chrono::seconds(0), "test"),
         "pending work still counts as usable at the bound");
}

void CheckExtensionApiVersion() {
  const auto version = std::to_string(gufo::ext::kApiMajor) + "." +
                       std::to_string(gufo::ext::kApiMinor) + "." +
                       std::to_string(gufo::ext::kApiRevision);
  Expect(gufo::ext::kApiVersion == version,
         "API version agrees with its numeric constants");
  Expect(gufo::ext::RuntimeApiVersion() == version,
         "linked runtime agrees with the public API version");
}

void CheckPlatformLeaves() {
  Expect(gufo::platform::PageSizeBytes() > 0,
         "platform os_info page size is positive");
  Expect(gufo::platform::AvailableMemoryBytes() > 0,
         "platform os_info available memory query is positive");
#if defined(_WIN32)
  Expect(gufo::platform::AvailableCommitBytes().value_or(0) > 0,
         "platform os_info available commit query is positive on Windows");
#else
  Expect(!gufo::platform::AvailableCommitBytes(),
         "platform os_info reports no commit limit on Linux");
#endif
}

void CheckModalProviders() {
  gufo::ext::RegisterTextProvider({.id = "test-text"});
  Expect(gufo::ext::FindTextProvider("test-text") != nullptr,
         "registered text provider is discoverable by id");
  gufo::ext::RegisterAsrProvider({.id = "test-asr"});
  Expect(gufo::ext::FindAsrProvider("test-asr") != nullptr,
         "find asr provider");
  gufo::ext::RegisterTtsProvider({.id = "test-tts"});
  Expect(gufo::ext::FindTtsProvider("test-tts") != nullptr,
         "find tts provider");
  gufo::ext::RegisterImageProvider({.id = "test-image"});
  Expect(gufo::ext::FindImageProvider("test-image") != nullptr,
         "find image provider");
  gufo::ext::RegisterVideoProvider({.id = "test-video"});
  Expect(gufo::ext::FindVideoProvider("test-video") != nullptr,
         "find video provider");
}

}  // namespace

int main() {
  CheckContinuationBases();
  CheckHostBudgets();
  CheckReasoningTags();
  CheckDeviceProbe();
  CheckExtensionApiVersion();
  CheckPlatformLeaves();
  CheckModalProviders();
  return failures == 0 ? 0 : 1;
}
