#ifndef GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_
#define GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "src/runtime/diagnostics/linux_sysfs.hpp"

namespace gufo::diagnostics {

struct CpuInventory {
  std::string model_name;
  std::string vendor;
  std::string architecture{"x86_64"};
  std::uint32_t logical_cores{0};
  std::uint32_t physical_cores{0};
  std::uint32_t numa_nodes{1};
  std::string source{"/proc/cpuinfo"};
};

struct MemoryInventory {
  std::uint64_t total_bytes{0};
  std::uint64_t available_bytes{0};
  std::uint64_t free_bytes{0};
  std::string memory_type{"unknown"};
  bool is_unified{false};
  std::string source{"/proc/meminfo"};
};

struct GpuInventory {
  // Nothing here names a machine. A default that did made an inventory which
  // detected no GPU describe the reference box, and the artifact it produced
  // was rejected by its own validator.
  std::string name;
  std::string architecture;
  std::string raw_arch_name;
  std::uint32_t compute_units{0};
  std::uint64_t total_memory_bytes{0};
  std::string driver_name;
  std::string pci_id;
  std::string pci_slot;
  std::string power_mode{"auto"};
  /// The amdgpu GTT pool; absent without DRM sysfs (Windows).
  std::optional<GttInfo> gtt;
  std::string clock_state{"unavailable (sysfs unreadable or power-managed)"};
  std::map<std::string, std::string> temperatures;
  std::string availability{"unknown"};
  std::string source{"HIP + /sys/class/drm"};
};

struct DriverToolchainInventory {
  // The OS Gufo runs on ("Linux", "Windows") and the target it matches.
  std::string os_name{"Linux"};
  std::string target_platform{"x86_64-linux"};
  std::string kernel_release;
  std::string amdgpu_status{"loaded"};
  std::string rocm_version{"7.2.3"};
  std::string cxx_compiler{"GCC 15.3.0"};
  std::string cpp_standard{"C++20"};
  std::string source{"Nix Toolchain Pins + Linux UAPI"};
};

struct SystemInventory {
  CpuInventory cpu;
  MemoryInventory memory;
  GpuInventory gpu;
  DriverToolchainInventory toolchain;

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

[[nodiscard]] SystemInventory CollectSystemInventory(
    const LinuxSysfs& sysfs = LinuxSysfs());

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_
