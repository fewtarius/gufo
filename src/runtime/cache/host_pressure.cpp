#include "src/runtime/cache/host_pressure.hpp"

#include <algorithm>
#include <limits>

namespace gufo::cache {

HostPressureVerdict HostPressure(std::size_t configured_ram_bytes,
                                 std::optional<std::uint64_t> available_bytes,
                                 std::uint64_t floor_bytes,
                                 std::size_t held_bytes) noexcept {
  if (!available_bytes)
    return {configured_ram_bytes, false};
  // MemAvailable leaves out the pages the cache itself holds, so the sample is
  // what the host has beside the cache. Adding held back gives the
  // availability the ceiling is judged against. Without it the ceiling
  // followed the cache's own pins down: every capture lowered the reading and
  // the ceiling with it, and held settled at half the headroom above the
  // floor. Measured 2026-12-27: 13.48 GB granted, held 8.2 GiB on a host with
  // 20.4 GiB free outside the cache.
  const std::uint64_t beside_cache =
      held_bytes > std::numeric_limits<std::uint64_t>::max() - *available_bytes
          ? std::numeric_limits<std::uint64_t>::max()
          : *available_bytes + held_bytes;
  // The floor is a reserve for the host's other users, so it is capped at half
  // of what the host still has. A flat reserve larger than the host saturates
  // the affordable figure to zero and refuses a cache the host can pay for:
  // ext::HostReserveBytes answers the same question for the constructor, and
  // the two must agree, or a grant sized there is zeroed here on the first
  // turn. Measured on a 25.2 GiB host whose model fills most of RAM, 3.19 GiB
  // available against a flat 4 GiB floor read zero and the cache retained
  // nothing while its own log said it was on.
  const std::uint64_t reserve =
      std::min<std::uint64_t>(floor_bytes, beside_cache / 2);
  // Subtraction rather than comparison against available: the difference can
  // never overflow because it is only taken when positive.
  const std::size_t affordable =
      beside_cache > reserve ? static_cast<std::size_t>(beside_cache - reserve)
                             : 0;
  const std::size_t ceiling = std::min(configured_ram_bytes, affordable);
  // Compare down from held instead of up from ceiling so a ceiling near
  // SIZE_MAX cannot wrap the margin test into a false trim.
  const bool trim =
      held_bytes > ceiling && held_bytes - ceiling >= kHostPressureMarginBytes;
  return {ceiling, trim};
}

bool ShouldTrimRecord(std::size_t records, std::size_t held_bytes,
                      std::size_t ceiling_bytes) noexcept {
  return records > 1 && held_bytes > ceiling_bytes;
}

std::size_t DiskOnlyBackingBytes(std::size_t plan_bytes, std::size_t host_bytes,
                                 std::size_t cap_bytes) noexcept {
  return std::min(cap_bytes, std::max(plan_bytes, host_bytes) / 2);
}

}  // namespace gufo::cache
