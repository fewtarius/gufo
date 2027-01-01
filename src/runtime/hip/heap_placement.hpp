#ifndef GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
#define GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace gufo::hip {

/// Keep this much free in the device heap for driver command submission.
inline constexpr std::uint64_t kDispatchReserve = 4ull << 30;

/// The dispatch reserve a heap with `free_bytes` free keeps back.
///
/// The reserve is the flat kDispatchReserve while the heap has room for it,
/// and a quarter of what is free when it does not. A flat reserve the heap
/// cannot satisfy rejects every size: on a 26 GiB APU whose model already
/// holds 21 GiB, every fit test failed and the context clamp collapsed to
/// its floor.
[[nodiscard]] inline std::uint64_t DispatchReserve(std::uint64_t free_bytes) {
  return std::min(kDispatchReserve, free_bytes / 4);
}

/// The bytes one allocation may take from a heap with `free_bytes` free.
[[nodiscard]] inline std::uint64_t HeapBudget(std::uint64_t free_bytes) {
  return free_bytes - DispatchReserve(free_bytes);
}

/// True when `bytes` can be taken from `free_bytes` and still leave the
/// dispatch reserve.
[[nodiscard]] inline bool HeapFitsAboveReserve(std::uint64_t free_bytes,
                                               std::uint64_t bytes) {
  return bytes <= HeapBudget(free_bytes);
}

/// GPU memory a device allocation of `bytes` takes from the kernel. The
/// runtime rounds one above 1 MiB up to whole 2 MiB blocks and packs smaller
/// ones together. Measured with ROCm 10.1 on gfx1151.
[[nodiscard]] constexpr std::uint64_t DeviceHeapBytes(std::uint64_t bytes) {
  constexpr std::uint64_t kBlock = 2ull << 20;
  return bytes <= kBlock / 2 ? bytes : (bytes + kBlock - 1) / kBlock * kBlock;
}

/// Memory a managed allocation of `bytes` takes: whole pages.
[[nodiscard]] constexpr std::uint64_t ManagedMemoryBytes(std::uint64_t bytes) {
  constexpr std::uint64_t kPage = 4096;
  return (bytes + kPage - 1) / kPage * kPage;
}

inline std::atomic<std::uint64_t> managed_bytes{0};

/// Notes a managed allocation of `bytes` for the memory need. The kernel does
/// not count it as GPU memory of the process.
inline void CountManaged(std::uint64_t bytes) noexcept {
  managed_bytes.fetch_add(ManagedMemoryBytes(bytes), std::memory_order_relaxed);
}

/// Takes one off again. Only a load's temporary buffers do so; memory that is
/// freed later stays counted.
inline void UncountManaged(std::uint64_t bytes) noexcept {
  managed_bytes.fetch_sub(ManagedMemoryBytes(bytes), std::memory_order_relaxed);
}

/// The managed memory this process has taken for its memory need. A cache is
/// not in it: mem::ReleasableMemory tells that.
[[nodiscard]] inline std::uint64_t ManagedBytes() noexcept {
  return managed_bytes.load(std::memory_order_relaxed);
}

enum class Placement { kMalloc, kManaged };

/// What the weights leave behind, where the flat reserve does not apply.
///
/// The weights are the whole pool on an APU: 21.8 GiB against a 24 GiB GTT
/// heap on a 26 GiB deck leaves 2.2 GiB for KV, scratch and submission. The
/// flat reserve is sized for a heap that is still being filled, so applied to
/// the weight set it rejects a plan that fits - and the rejected plan falls
/// back to a registered anonymous copy, which the kernel reclaims under host
/// pressure. The GPU then reads the reclaimed pages as garbage and the logits
/// go non-finite. Command submission needs 74-275 MiB once the weights are in,
/// so a gigabyte is the reserve the weight set keeps.
inline constexpr std::uint64_t kWeightReserve = 1ull << 30;

/// The reserve the weight set leaves in a heap with `free_bytes` free.
[[nodiscard]] inline std::uint64_t WeightReserve(std::uint64_t free_bytes) {
  return std::min(kWeightReserve, DispatchReserve(free_bytes));
}

/// True when the whole weight set can be device-resident, leaving the weight
/// reserve free. Decide this once for the set: a per-region test compares one
/// shard against the reserve and picks a different placement for the regions
/// that follow it.
[[nodiscard]] inline bool WeightsFitAboveReserve(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes) {
  const std::uint64_t reserve = WeightReserve(free_bytes);
  return free_bytes > reserve && total_weight_bytes <= free_bytes - reserve;
}

[[nodiscard]] inline Placement ChooseWeightPlacement(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes) {
  return WeightsFitAboveReserve(free_bytes, total_weight_bytes)
             ? Placement::kMalloc
             : Placement::kManaged;
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
