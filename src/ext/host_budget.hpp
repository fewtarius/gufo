#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace gufo::ext {

/// MemAvailable from /proc/meminfo text minus CmaFree, in bytes. Free CMA
/// pages count as available but only hold movable pages, not GPU
/// allocations; the kernel's KHO scratch area can make that several GiB.
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoAvailableBytes(
    std::string_view meminfo);
/// `host_available` bounded by every cgroup v2 memory limit from the process's
/// cgroup (named in `membership_text`, the /proc/self/cgroup contents) up to
/// `root`. Inactive file pages in memory.stat are reclaimable page cache and
/// are not counted as used; without that line, memory.current is used as is.
[[nodiscard]] std::uint64_t CgroupAvailableBytes(
    const std::filesystem::path& root, std::string_view membership_text,
    std::uint64_t host_available);
/// Automatic snapshot budget: half the host RAM available after loading
/// (excluding free CMA pages), after cgroup limits. Read once, where the cache
/// is constructed; it is not re-measured as the session consumes RAM.
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Host RAM still available (MemAvailable minus free CMA, or the
/// platform's figure), after cgroup limits and less the state the host has
/// promised to sessions but not committed: PinnableBytes(SampleHostMemory()).
/// Unified-memory device allocations draw from the same RAM, so HIP's device
/// capacity is not used.
[[nodiscard]] std::uint64_t HostAvailableBytes();
/// Host RAM available right now, after cgroup limits, or nullopt when the
/// host cannot say. Reads the same sources as the load-time budget through the
/// pure parsers, so the two agree on what "available" means.
///
/// Nullopt matters: the load-time path falls back to a coarser figure when
/// /proc/meminfo is unreadable, which is right once at startup and wrong as a
/// pressure signal, because it would trim a cache on a read failure. A host
/// with no /proc (Windows builds) reports nullopt and pressure stays inert.
[[nodiscard]] std::optional<std::uint64_t> SampleAvailableRamBytes();
/// RAM an explicit --cache-ram-bytes leaves to the host's other users: the
/// kernel, the desktop and every other process's resident memory.
///
/// Not a device reservation, and no device path needs one. A firmware carveout
/// is absent from MemTotal, so it never competes for the pool this protects.
/// GTT pages are charged against MemAvailable as the driver faults them in, so
/// an availability figure already nets out what the device holds at the moment
/// it is read. What remains at risk is growth after the read: on a unified
/// memory host the window and this budget are caps on overlapping bytes, and
/// neither is sized from the other. The default is mem::HostReserveBytes();
/// --cache-ram-reserve-bytes replaces it.
inline constexpr std::uint64_t kHostSnapshotHeadroomBytes = std::uint64_t{4}
                                                            << 30;

/// The host memory figures the snapshot budgets derive from, in bytes.
struct HostMemorySample {
  /// MemAvailable, or the platform's available figure without /proc/meminfo.
  std::uint64_t available{};
  /// CmaFree: free CMA pages, KHO scratch included. MemAvailable counts them,
  /// but they hold only movable pages (page cache, anonymous memory), never
  /// pinned or GPU memory.
  std::uint64_t cma_free{};
  /// Room left under the process's cgroup v2 limits; the maximum without one.
  std::uint64_t cgroup_available{std::numeric_limits<std::uint64_t>::max()};
  /// State promised to sessions but not yet committed (mem::LessOutstanding).
  std::uint64_t outstanding{};
  /// State the engine holds and could give back: the mapped and pooled pages
  /// of mem::StateLedger::Process().
  std::uint64_t state_resident{};
};

/// MemAvailable and CmaFree from /proc/meminfo text; nullopt when MemAvailable
/// is missing. The cgroup and outstanding fields keep their defaults.
[[nodiscard]] std::optional<HostMemorySample> MeminfoSample(
    std::string_view meminfo);
/// This host's sample now: /proc/meminfo, /proc/self/cgroup and the state
/// ledger's outstanding promises.
[[nodiscard]] HostMemorySample SampleHostMemory();
/// RAM that pinned and GPU memory may still take: available less free CMA
/// pages, within the cgroup limit, less outstanding state.
[[nodiscard]] std::uint64_t PinnableBytes(const HostMemorySample& sample);
/// Automatic snapshot budget: half of PinnableBytes(), or
/// SnapshotCeilingBytes() when --cache-ram-reserve-bytes set the reserve.
[[nodiscard]] std::uint64_t SnapshotBudgetBytes(const HostMemorySample& sample);
/// The RAM the ceiling leaves for the host's other users: the fixed
/// kHostSnapshotHeadroomBytes, and never more than half the memory the sample
/// has available.
///
/// A flat reserve is sized for a host whose model is a fraction of RAM. A
/// unified-memory host that gives most of its memory to the model leaves less
/// than the reserve available, and a reserve subtracted there saturates to a
/// zero ceiling: the checkpoint cache is then refused outright on a host that
/// does have memory free, and the refusal reads like a property of the model
/// rather than of the formula. Half of what is available is memory the host is
/// not using at the moment it is read, so the cache may hold the other half.
///
/// A host with more than twice the reserve available is unaffected: the cap
/// does not apply and the reserve is the full constant.
[[nodiscard]] std::uint64_t HostReserveBytes(const HostMemorySample& sample);
/// Most an explicit cache limit may pin: available less the larger of free
/// CMA pages and HostReserveBytes(), within the cgroup limit less the
/// reserve, less outstanding state. The reserve and free CMA pages overlap:
/// the OS and other processes keep their headroom in pages pins cannot use,
/// so it is not subtracted twice (#1198). Pins still never count CMA pages.
[[nodiscard]] std::uint64_t SnapshotCeilingBytes(
    const HostMemorySample& sample);
/// How far the host's available memory is below its reserve:
/// max(CmaFree, HostReserveBytes()) minus MemAvailable, or 0. Memory
/// actually in use, not state promised to sessions: a page the RAM cache
/// borrowed from that promise and gives back raises the promise as much as
/// MemAvailable, so only real memory measures what a release achieves. Gufo's
/// own growth stops well above it (mem::HostFreeFloorBytes), so a shortfall
/// means memory another process took (#932). The cgroup limit is not used:
/// state pages are not charged to it.
[[nodiscard]] std::uint64_t HostReserveShortfallBytes(
    const HostMemorySample& sample);
/// The fixed headroom as far as the sample left it: kHostSnapshotHeadroomBytes,
/// and never more than the sample has available.
///
/// A unified-memory host charges the model's device weights to MemAvailable as
/// the driver faults them in, so a load that fills the host leaves less than
/// the headroom free and no host setting can raise MemAvailable above what the
/// model, its context and the OS hold. Read once, after the load committed its
/// allocations: that is the headroom the server keeps, and memory another
/// process takes from it is what the shortfall measures (#932).
[[nodiscard]] std::uint64_t HostHeadroomBytes(const HostMemorySample& sample);
/// The sample and the ceiling it implies, as space-separated key=value pairs
/// for refusal logs. `reserve` names the reserve the caller measured against
/// when it is not HostReserveBytes().
[[nodiscard]] std::string DescribeHostMemory(
    const HostMemorySample& sample,
    std::optional<std::uint64_t> reserve = std::nullopt);

/// Automatic snapshot budget for this host: SnapshotBudgetBytes() of a fresh
/// sample.
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Most an explicit --cache-ram-bytes may claim on this host:
/// SnapshotCeilingBytes() of a fresh sample.
[[nodiscard]] std::size_t HostSnapshotCeilingBytes();

}  // namespace gufo::ext
