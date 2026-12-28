#include "src/runtime/hip/memory_fault.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <string>

#include "src/platform/os/library.hpp"
#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/scratch_arena.hpp"
#include "src/runtime/hip/state_lendable_range.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/logging/logging.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <unistd.h>
#endif

namespace gufo::hip {
namespace {

using gufo::mem::HexValue;

constexpr const char* kSchema = "schema=gpu-fault-v1";

#if !defined(_WIN32)

/// The /proc/self/maps line that covers `address`, as key=value terms.
std::string DescribeProcMaps(std::uint64_t address) {
  const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return {};
  std::string line;
  std::string found;
  char buffer[4096];
  for (bool done = false; !done;) {
    const ssize_t got = ::read(fd, buffer, sizeof(buffer));
    if (got <= 0)
      break;
    for (ssize_t i = 0; i < got; ++i) {
      if (buffer[i] != '\n') {
        line.push_back(buffer[i]);
        continue;
      }
      unsigned long long start = 0;
      unsigned long long end = 0;
      char perms[8] = {0};
      if (std::sscanf(line.c_str(), "%llx-%llx %7s", &start, &end, perms) ==
              3 &&
          address >= start && address < end) {
        found = line;
        done = true;
        break;
      }
      line.clear();
    }
  }
  ::close(fd);
  if (found.empty())
    return {};
  unsigned long long start = 0;
  unsigned long long end = 0;
  char perms[8] = {0};
  unsigned long long offset = 0;
  unsigned dev_major = 0;
  unsigned dev_minor = 0;
  unsigned long long inode = 0;
  char path[512] = {0};
  if (std::sscanf(found.c_str(), "%llx-%llx %7s %llx %x:%x %llu %511[^\n]",
                  &start, &end, perms, &offset, &dev_major, &dev_minor, &inode,
                  path) < 7)
    return {};
  std::string text = "vma_start=" + HexValue(start) +
                     " vma_end=" + HexValue(end) + " vma_perms=" + perms +
                     " vma_offset=" + HexValue(offset);
  if (path[0] != '\0')
    text += " vma_path=" + std::string(path);
  return text;
}

/// Comma-joined names of the fault reason bits.
std::string FaultReasons(std::uint32_t mask) {
  struct Bit {
    std::uint32_t bit;
    const char* name;
  };
  static constexpr Bit kBits[] = {
      {HSA_AMD_MEMORY_FAULT_PAGE_NOT_PRESENT, "page_not_present"},
      {HSA_AMD_MEMORY_FAULT_READ_ONLY, "read_only"},
      {HSA_AMD_MEMORY_FAULT_NX, "nx"},
      {HSA_AMD_MEMORY_FAULT_HOST_ONLY, "host_only"},
      {HSA_AMD_MEMORY_FAULT_DRAMECC, "dramecc"},
      {HSA_AMD_MEMORY_FAULT_IMPRECISE, "imprecise"},
      {HSA_AMD_MEMORY_FAULT_SRAMECC, "sramecc"},
      {HSA_AMD_MEMORY_FAULT_HANG, "hang"},
  };
  std::string names;
  for (const auto& bit : kBits) {
    if ((mask & bit.bit) == 0)
      continue;
    if (!names.empty())
      names += ',';
    names += bit.name;
  }
  if (names.empty())
    names = "unknown";
  return names;
}

/// The gufo owner of `address`, empty when none of the registries holds it.
std::string DescribeOwner(std::uint64_t address) {
  const void* const pointer =
      reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address));
  std::string text;
  if (const auto region = mem::Region::FindForFault(pointer))
    text = region->DescribeFaultAddress(pointer);
  if (text.empty())
    text = mem::PagePark::DescribeFaultAddress(pointer);
  if (text.empty())
    text = mem::ScratchArena::DescribeFaultAddress(pointer);
  if (text.empty())
    text = mem::PagePool::DescribeFaultAddress(pointer);
  if (text.empty())
    text = mem::DescribeLendableFaultAddress(pointer);
  return text;
}

void ReportMemoryFault(const hsa_amd_gpu_memory_fault_info_t& fault) {
  std::string message = std::string(kSchema) + " event=memory_fault address=" +
                        HexValue(fault.virtual_address) +
                        " reason_mask=" + HexValue(fault.fault_reason_mask) +
                        " reason=" + FaultReasons(fault.fault_reason_mask) +
                        " agent=" + HexValue(fault.agent.handle);
  const std::string owner = DescribeOwner(fault.virtual_address);
  message += owner.empty() ? " owner=none" : " " + owner;
  if (const std::string vma = DescribeProcMaps(fault.virtual_address);
      !vma.empty())
    message += " " + vma;
  message += " " + server::Logger::MemoryStatus();
  server::Logger::Warn("gpu", message);
}

hsa_status_t OnSystemEvent(const hsa_amd_event_t* event, void*) {
  if (event == nullptr)
    return HSA_STATUS_ERROR;
  try {
    if (event->event_type == HSA_AMD_GPU_MEMORY_FAULT_EVENT) {
      ReportMemoryFault(event->memory_fault);
    } else if (event->event_type == HSA_AMD_GPU_HW_EXCEPTION_EVENT) {
      const auto& exception = event->hw_exception;
      server::Logger::Warn(
          "gpu",
          std::string(kSchema) + " event=hw_exception agent=" +
              HexValue(exception.agent.handle) + " reset_type=" +
              HexValue(static_cast<std::uint64_t>(exception.reset_type)) +
              " reset_cause=" +
              HexValue(static_cast<std::uint64_t>(exception.reset_cause)));
    }
  } catch (...) {
  }
  // An error keeps ROCr's own fault message and queue abort.
  return HSA_STATUS_ERROR;
}

#endif  // !defined(_WIN32)

}  // namespace

void InstallGpuFaultReporter() noexcept {
#if !defined(_WIN32)
  static std::atomic<bool> installed{false};
  if (installed.load(std::memory_order_acquire))
    return;
  static std::mutex once;
  const std::lock_guard lock(once);
  if (installed.load(std::memory_order_relaxed))
    return;
  try {
    // Kept loaded for the process: the callback address stays valid only
    // while the library is (as CopyEngine does for its resolved symbols).
    static platform::Library* const library =
        new platform::Library("libhsa-runtime64.so.1");
    using RegisterFn = hsa_status_t (*)(hsa_amd_system_event_callback_t, void*);
    const auto register_event = reinterpret_cast<RegisterFn>(
        library->Symbol("hsa_amd_register_system_event_handler"));
    if (register_event == nullptr ||
        register_event(&OnSystemEvent, nullptr) != HSA_STATUS_SUCCESS)
      return;
    installed.store(true, std::memory_order_release);
    server::Logger::Debug(
        "gpu", std::string(kSchema) + " event=fault_reporter status=installed");
  } catch (const std::exception&) {
  }
#endif
}

}  // namespace gufo::hip