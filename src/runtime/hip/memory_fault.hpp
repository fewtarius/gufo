#ifndef GUFO_CORE_HIP_MEMORY_FAULT_HPP_
#define GUFO_CORE_HIP_MEMORY_FAULT_HPP_

namespace gufo::hip {

/// Installs the process's GPU memory fault reporter with ROCr once.
///
/// On a GPU memory fault it logs the faulting address, the reason bits, the
/// gufo buffer that owns the address (a state region, parked page, scratch
/// arena, pool scratch or lendable range) with its geometry and mapped state,
/// and the /proc/self/maps line the address falls in. The callback returns an
/// error, so ROCr's own "Memory access fault" line and queue abort still
/// follow as before. No-op on Windows or where ROCr's handler is unavailable
/// (a handler is registered once per process). Never throws.
void InstallGpuFaultReporter() noexcept;

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_MEMORY_FAULT_HPP_