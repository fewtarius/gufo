#ifndef GUFO_CORE_HIP_ADMISSION_QUERY_HPP_
#define GUFO_CORE_HIP_ADMISSION_QUERY_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

#include "src/platform/os/gpu_budget.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/hip/admission_memory.hpp"
#include "src/runtime/hip/state_memory.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::hip {

/// The readings behind one state-capacity check, kept for LogStateCapacity().
struct AdmissionMemory {
  /// Free bytes of the device heap, as hipMemGetInfo reports them, less
  /// state promised to sessions but not mapped yet (mem::MemGetInfo).
  std::uint64_t hip_free_bytes{0};
  /// Free bytes of the device heap without the outstanding-state deduction,
  /// so a log can tell a heap that is full from a heap that is promised.
  std::uint64_t hip_free_raw_bytes{0};
  /// State reserved but not mapped when the reading was taken.
  std::uint64_t outstanding_bytes{0};
  /// Total bytes of the device heap, as hipMemGetInfo reports them.
  std::uint64_t hip_total_bytes{0};
  /// True when the device's memory is system RAM. The OS budget below is
  /// readable only on that kind of device, but this flag is: it is an
  /// attribute, and a caller needs it whether or not the budget is readable.
  bool integrated{false};
  /// The OS video-memory budget of this process. Set only on an integrated
  /// GPU whose budget could be read.
  std::optional<platform::GpuLocalBudget> local;
  /// Host RAM available; read only when `local` is set.
  std::optional<std::uint64_t> host_available_bytes;
  /// What the check may count on: AdmissionFreeBytes() of the fields above,
  /// with kAdmissionHostMarginBytes.
  std::uint64_t free_bytes{0};
};

namespace detail {

/// True when `status` is hipSuccess. A failure clears the sticky error so
/// later calls do not see it.
[[nodiscard]] inline bool HipSucceeded(hipError_t status) {
  if (status == hipSuccess)
    return true;
  (void)hipGetLastError();
  return false;
}

}  // namespace detail

/// The OS video-memory budget of the current device, read only on an integrated
/// GPU, whose memory is system RAM. Any failure reads as no budget.
[[nodiscard]] inline std::optional<platform::GpuLocalBudget>
QueryDeviceLocalBudget() {
  using detail::HipSucceeded;
  int device = 0;
  int integrated = 0;
  hipDeviceProp_t properties{};
  if (!HipSucceeded(hipGetDevice(&device)) ||
      !HipSucceeded(hipDeviceGetAttribute(
          &integrated, hipDeviceAttributeIntegrated, device)) ||
      integrated != 1 ||
      !HipSucceeded(hipGetDeviceProperties(&properties, device))) {
    return std::nullopt;
  }
  const std::string_view gcn_arch_name(
      properties.gcnArchName,
      strnlen(properties.gcnArchName, sizeof(properties.gcnArchName)));
  const auto node =
      DxgiNodeFromMask(properties.luidDeviceNodeMask, gcn_arch_name);
  if (!node.has_value())
    return std::nullopt;
  std::array<std::uint8_t, 8> luid{};
  static_assert(sizeof(luid) == sizeof(properties.luid));
  std::memcpy(luid.data(), properties.luid, luid.size());
  return platform::QueryGpuLocalBudget(luid, *node);
}

/// The current integrated GPU's dedicated memory, where it exceeds
/// `host_available` (PrefersDedicatedMemory): there a cache grows into it
/// alone, not into the rest of the device heap, which is host RAM. Nullopt
/// elsewhere, and where DXGI does not answer.
[[nodiscard]] inline std::optional<std::uint64_t> QueryDedicatedMemory(
    std::uint64_t host_available) {
  const auto local = QueryDeviceLocalBudget();
  if (!local || !PrefersDedicatedMemory(local->dedicated_bytes, host_available))
    return std::nullopt;
  return local->dedicated_bytes;
}

/// Reads the memory a state-capacity check admits against, on the current
/// device. Returns nullopt only when hipMemGetInfo fails, as the check did
/// before; a later failure leaves HIP's own figure in `free_bytes`.
[[nodiscard]] inline std::optional<AdmissionMemory> QueryAdmissionMemory() {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
    return std::nullopt;
  AdmissionMemory memory;
  memory.hip_free_bytes = free_bytes;
  memory.hip_total_bytes = total_bytes;
  {
    std::size_t raw_free = 0;
    std::size_t raw_total = 0;
    if (detail::HipSucceeded(hipMemGetInfo(&raw_free, &raw_total)))
      memory.hip_free_raw_bytes = raw_free;
  }
  memory.outstanding_bytes = mem::StateLedger::Process().OutstandingBytes();
  {
    int device = 0;
    int integrated = 0;
    memory.integrated =
        detail::HipSucceeded(hipGetDevice(&device)) &&
        detail::HipSucceeded(hipDeviceGetAttribute(
            &integrated, hipDeviceAttributeIntegrated, device)) &&
        integrated == 1;
  }
  memory.local = QueryDeviceLocalBudget();
  if (memory.local.has_value()) {
    if (const auto host = platform::QueryHostMemory())
      memory.host_available_bytes = mem::LessOutstanding(host->available_bytes);
  }
  memory.free_bytes = AdmissionFreeBytes(memory.hip_free_bytes, memory.local,
                                         memory.host_available_bytes,
                                         kAdmissionHostMarginBytes);
  return memory;
}

/// Writes event=state_capacity for one state-capacity check, since a refusal
/// names device memory even when host RAM set the limit. The DXGI budget is a
/// Windows reading, so those fields log as 0 elsewhere.
inline void LogStateCapacity(const AdmissionMemory& memory,
                             std::uint64_t capacity, std::uint64_t per_request,
                             std::uint64_t deferred_scratch,
                             std::uint64_t resident_weights = 0) {
  server::Logger::Info(
      "loader",
      "event=state_capacity hip_total_bytes=" +
          std::to_string(memory.hip_total_bytes) +
          " hip_free_bytes=" + std::to_string(memory.hip_free_bytes) +
          " hip_free_raw_bytes=" + std::to_string(memory.hip_free_raw_bytes) +
          " outstanding_bytes=" + std::to_string(memory.outstanding_bytes) +
          " integrated=" + (memory.integrated ? "1" : "0") +
          " dxgi_budget_bytes=" +
          (memory.local.has_value() ? std::to_string(memory.local->budget_bytes)
                                    : std::string("0")) +
          " dxgi_usage_bytes=" +
          (memory.local.has_value() ? std::to_string(memory.local->usage_bytes)
                                    : std::string("0")) +
          " host_available_bytes=" +
          (memory.host_available_bytes.has_value()
               ? std::to_string(*memory.host_available_bytes)
               : std::string("unknown")) +
          " host_margin_bytes=" + std::to_string(kAdmissionHostMarginBytes) +
          " admission_free_bytes=" + std::to_string(memory.free_bytes) +
          " resident_weights_bytes=" + std::to_string(resident_weights) +
          " capacity_bytes=" + std::to_string(capacity) +
          " per_request_bytes=" + std::to_string(per_request) +
          " deferred_scratch_bytes=" + std::to_string(deferred_scratch));
}

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_ADMISSION_QUERY_HPP_
