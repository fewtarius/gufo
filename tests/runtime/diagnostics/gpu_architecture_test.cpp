#include "src/runtime/diagnostics/gpu_architecture.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

void TestPciLookupIgnoresCase() {
  // The kernel writes the device id in uppercase hex in a device's uevent.
  // Ids without a hex letter hid the mismatch, because every Strix Halo id is
  // digits only.
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("1002:15BF") == "gfx1103",
         "an uppercase PCI id resolves to its architecture");
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("1002:15bf") == "gfx1103",
         "a lowercase PCI id resolves to its architecture");
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("1002:1586") == "gfx1151",
         "a digits-only PCI id resolves to its architecture");
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("1002:15C0") == "gfx1103",
         "the case of a trailing hex letter does not matter");
}

void TestUnknownPciId() {
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("10de:2684").empty(),
         "an unknown PCI id resolves to nothing");
  Expect(gufo::diagnostics::GpuArchitectureFromPciId("").empty(),
         "an empty PCI id resolves to nothing");
}

void TestNormalize() {
  Expect(gufo::diagnostics::NormalizeGpuArchitecture("gfx1151:xnack-") ==
             "gfx1151",
         "the target-feature suffix is stripped");
  Expect(gufo::diagnostics::NormalizeGpuArchitecture("gfx1103") == "gfx1103",
         "a bare architecture is unchanged");
}

void TestSupportedSet() {
  // Both hosts this tree runs on: the reference Strix Halo and a Phoenix APU.
  Expect(gufo::diagnostics::IsSupportedGpuArchitecture("gfx1151"),
         "gfx1151 is supported");
  Expect(gufo::diagnostics::IsSupportedGpuArchitecture("gfx1103"),
         "gfx1103 is supported");
  Expect(gufo::diagnostics::IsSupportedGpuArchitecture("gfx1151:xnack-"),
         "a suffixed architecture is supported");
  Expect(!gufo::diagnostics::IsSupportedGpuArchitecture(""),
         "an unknown architecture is not supported");
  Expect(!gufo::diagnostics::IsSupportedGpuArchitecture("1002:15bf"),
         "a PCI id is not an architecture");
}

}  // namespace

int main() {
  TestPciLookupIgnoresCase();
  TestUnknownPciId();
  TestNormalize();
  TestSupportedSet();
  std::cout << "GPU architecture tests passed.\n";
  return 0;
}
