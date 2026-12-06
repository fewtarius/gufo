#ifndef GUFO_SERVER_BYTE_BUDGET_HPP_
#define GUFO_SERVER_BYTE_BUDGET_HPP_

#include <algorithm>
#include <atomic>
#include <cstddef>

namespace gufo::server {

/// Buffered output bytes for one request. A reservation succeeds while the
/// running total stays within `limit`, and the high-water mark keeps the
/// largest total reached so a later teardown can report it.
struct OutputBudget {
  explicit OutputBudget(std::size_t byte_limit) : limit(byte_limit) {}

  [[nodiscard]] bool TryReserve(std::size_t bytes) noexcept {
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= limit && bytes <= limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        std::size_t high_water =
            max_buffered_bytes.load(std::memory_order_relaxed);
        while (high_water < updated &&
               !max_buffered_bytes.compare_exchange_weak(
                   high_water, updated, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
        return true;
      }
    }
    return false;
  }

  void Release(std::size_t bytes) noexcept {
    if (bytes > 0) {
      buffered_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    }
  }

  const std::size_t limit;
  std::atomic<std::size_t> buffered_bytes{0};
  std::atomic<std::size_t> max_buffered_bytes{0};
};

/// Prompt KV bytes reserved by requests that have not finished. The budget is
/// sampled from the runner's host claim, so queued work cannot overcommit it
/// before the prefill that actually commits those pages runs.
struct PromptBudget {
  void Release(std::size_t bytes) noexcept {
    if (bytes > 0)
      reserved_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
  }

  /// Reserves `bytes` against `budget`, charging at least `minimum_reserved`
  /// so a floor already promised stays spent even when nothing has committed
  /// it yet. `remaining` reports what the budget holds after the charge.
  [[nodiscard]] bool TryReserve(std::size_t bytes, std::size_t budget,
                                std::size_t& remaining,
                                std::size_t minimum_reserved = 0) noexcept {
    std::size_t current = reserved_bytes.load(std::memory_order_relaxed);
    while (true) {
      const auto charged = std::max(current, minimum_reserved);
      remaining = charged < budget ? budget - charged : 0;
      if (bytes > remaining)
        return false;
      const std::size_t updated = current + bytes;
      if (reserved_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed))
        return true;
    }
  }

  std::atomic<std::size_t> reserved_bytes{0};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_BYTE_BUDGET_HPP_
