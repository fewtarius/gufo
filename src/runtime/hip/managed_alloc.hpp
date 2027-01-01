#ifndef GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
#define GUFO_CORE_HIP_MANAGED_ALLOC_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/hip/state_memory.hpp"

namespace gufo::hip {

/// Managed memory that no memory need counts, such as the cache of streamed
/// experts: ManagedBytes() leaves it out. Managed memory is fine-grain by
/// default, so the GPU keeps it coherent with the CPU during a kernel. Weights,
/// state and cached experts are filled with hipMemcpy or by kernels, so
/// coarse-grain is enough and lets the GPU cache the pages the way hipMalloc
/// memory is cached.
[[nodiscard]] inline hipError_t AllocateUncountedManaged(void** pointer,
                                                         std::size_t bytes) {
  const hipError_t status =
      hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  if (status != hipSuccess || pointer == nullptr || *pointer == nullptr ||
      bytes == 0) {
    return status;
  }
  if (hipMemAdvise(*pointer, bytes, hipMemAdviseSetCoarseGrain, 0) !=
      hipSuccess) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
  }
  return hipSuccess;
}

/// Managed memory for a part of the memory need, counted in ManagedBytes().
[[nodiscard]] inline hipError_t AllocateManaged(void** pointer,
                                                std::size_t bytes) {
  const hipError_t status = AllocateUncountedManaged(pointer, bytes);
  if (status == hipSuccess && pointer != nullptr && *pointer != nullptr)
    CountManaged(bytes);
  return status;
}

[[nodiscard]] inline hipError_t AllocateDeviceOrManaged(void** pointer,
                                                        std::size_t bytes) {
  hipError_t status = hipMalloc(pointer, bytes);
  if (status == hipErrorOutOfMemory) {
    // Clear the error as it remains sticky
    (void)hipGetLastError();
    status = AllocateManaged(pointer, bytes);
  }
  return status;
}

/// Session state and scratch. On the gfx1151 APU the device heap is a cap
/// below physical unified memory (ttm.pages_limit, half of RAM by default)
/// while managed allocations draw on the whole system pool. Both are the
/// same DRAM, so kernels see identical memory either way.
///
/// Managed memory comes in the heap's whole 2 MiB blocks here, because
/// sessions free it while others run. Two buffers in one huge page would make
/// freeing either split that page, and the driver then takes every GPU queue
/// of the process off the GPU to map the other one again. After 2 of 15,914
/// forced evictions a kernel's end was counted twice, and the queue that
/// waited for it stopped for good (#2721). Linux aligns mappings of whole
/// blocks to them.
[[nodiscard]] inline hipError_t AllocateDevice(void** pointer,
                                               std::size_t bytes) {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) == hipSuccess &&
      HeapFitsAboveReserve(free_bytes, bytes)) {
    const hipError_t status = hipMalloc(pointer, bytes);
    if (status != hipErrorOutOfMemory)
      return status;
    // Clear the error as it remains sticky
    (void)hipGetLastError();
  }
  return AllocateManaged(pointer, DeviceHeapBytes(bytes));
}

/// Typed-pointer overloads; hipMalloc itself accepts T**, so match it.
template<typename T>
[[nodiscard]] inline hipError_t AllocateDevice(T** pointer, std::size_t bytes) {
  return AllocateDevice(reinterpret_cast<void**>(pointer), bytes);
}

/// Allocates the weights of one model load with a placement decided once,
/// from the bytes about to be uploaded and the heap free at construction.
class WeightAllocator {
public:
  /// `pack` makes the load a single block handed out as packed slices. The
  /// device heap rounds every allocation up to 2 MiB, so a load that makes
  /// one allocation per tensor spends that rounding once per tensor: a few
  /// hundred norms, scalars and re-encoded copies hold more waste than data.
  /// The caller that packs takes ownership of the block through DetachArena.
  explicit WeightAllocator(std::uint64_t total_weight_bytes,
                           bool pack = false) {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
      return;
    }
    reserve_ = WeightReserve(free_bytes);
    placement_ = ChooseWeightPlacement(free_bytes, total_weight_bytes);
    if (!pack)
      return;
    // Each request already carries its own kTailMargin, so a slice is the
    // request rounded to the alignment the kernels load at. The slack covers
    // that rounding; a slice that still will not fit is allocated on its own.
    const auto want =
        static_cast<std::size_t>(total_weight_bytes) + kArenaSlack;
    void* base = nullptr;
    const hipError_t status = placement_ == Placement::kMalloc
                                  ? AllocateDeviceOrManaged(&base, want)
                                  : AllocateManaged(&base, want);
    if (status != hipSuccess) {
      // Sticky: clear it so the per-tensor path below sees a clean heap.
      (void)hipGetLastError();
      return;
    }
    arena_ = static_cast<std::uint8_t*>(base);
    arena_size_ = want;
  }

  ~WeightAllocator() {
    if (arena_ != nullptr)
      (void)hipFree(arena_);
  }

  WeightAllocator(const WeightAllocator&) = delete;
  WeightAllocator& operator=(const WeightAllocator&) = delete;

  [[nodiscard]] Placement placement() const noexcept { return placement_; }

  /// The reserve the placement decision held back for the rest of the load.
  [[nodiscard]] std::uint64_t reserve_bytes() const noexcept {
    return reserve_;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t bytes) const {
    if (arena_ != nullptr) {
      const std::size_t start = AlignUp(arena_used_, kArenaAlign);
      if (start <= arena_size_ && bytes <= arena_size_ - start) {
        arena_used_ = start + bytes;
        *pointer = arena_ + start;
        return hipSuccess;
      }
    }
    if (placement_ == Placement::kMalloc)
      return AllocateDeviceOrManaged(pointer, bytes);
    return AllocateManaged(pointer, bytes);
  }

  template<typename T>
  [[nodiscard]] hipError_t Allocate(T** pointer, std::size_t bytes) const {
    return Allocate(reinterpret_cast<void**>(pointer), bytes);
  }

  /// True for a slice of the packed block, which the block frees as a whole
  /// and the caller must not free on its own.
  [[nodiscard]] bool Owns(const void* pointer) const noexcept {
    if (arena_ == nullptr || pointer == nullptr)
      return false;
    const auto* begin = arena_;
    const auto* at = static_cast<const std::uint8_t*>(pointer);
    return at >= begin && at < begin + arena_size_;
  }

  /// Hands the packed block to the object that outlives this allocator.
  [[nodiscard]] void* DetachArena() const noexcept {
    void* base = arena_;
    arena_ = nullptr;
    arena_size_ = 0;
    return base;
  }

private:
  static constexpr std::size_t kArenaAlign = 256;
  static constexpr std::size_t kArenaSlack = std::size_t{1} << 20;

  static std::size_t AlignUp(std::size_t bytes, std::size_t alignment) {
    return (bytes + alignment - 1) / alignment * alignment;
  }

  static Placement Decide(std::uint64_t total_weight_bytes) {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return Placement::kManaged;
    return ChooseWeightPlacement(free_bytes, total_weight_bytes);
  }

  Placement placement_{Placement::kManaged};
  std::uint64_t reserve_{0};
  mutable std::uint8_t* arena_{nullptr};
  mutable std::size_t arena_size_{0};
  mutable std::size_t arena_used_{0};
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
