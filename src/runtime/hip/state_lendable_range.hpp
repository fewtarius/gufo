#ifndef GUFO_CORE_HIP_STATE_LENDABLE_RANGE_HPP_
#define GUFO_CORE_HIP_STATE_LENDABLE_RANGE_HPP_

#include <cstddef>
#include <memory>
#include <string>

#include "src/runtime/mem/lendable.hpp"

namespace gufo::mem {

/// The VMM backend of LendableRange (see src/runtime/mem/lendable.hpp): a
/// reserved device address range whose pages come from the state pool. Each
/// page is mapped for the GPU, exported as a dma-buf and mapped for the CPU at
/// the same address, so one pointer serves memcpy, kernels and copies. Measured
/// on gfx1151: CPU reads 28 GB/s and writes 26 GB/s (as malloc memory), GPU
/// copies 107 GB/s (registered host pages: about 51). Lending a page maps it
/// into a session as well; the cache keeps its own mapping, unused, until
/// the page comes back. Null when the pool's pages cannot be exported or the
/// runtime did not reserve the CPU range.
[[nodiscard]] std::shared_ptr<LendableRange> CreateVmmLendableRange(
    std::size_t bytes);

/// One-line key=value description of `address` inside the process's lendable
/// range (the RAM cache's state pages) for a GPU memory fault report: its
/// page and whether that page is committed, lent, absent or retired. Empty
/// when no range holds the address.
[[nodiscard]] std::string DescribeLendableFaultAddress(const void* address);

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_STATE_LENDABLE_RANGE_HPP_
