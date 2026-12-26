// The routed expert projections pick a route per weight format. The selection
// lives in moe_route.hpp so the loader, the dispatch and this check read one
// table. A predicate that names a route the kernel does not have throws in a
// prefill; a predicate that hides a route the kernel does have silently costs
// the batched path. Both directions are checked here, for every storage type a
// GGUF can name, through the same launchers a prefill calls.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_mmq/mmvq_limits.hpp"
#include "src/models/qwen/hip/moe_ffn.hpp"
#include "src/models/qwen/hip/moe_route.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::ToString;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "hipMemcpy");
  return static_cast<T*>(device);
}

void Free(const void* device) {
  CheckHip(hipFree(const_cast<void*>(device)), "hipFree");
}

/// Bytes one weight block takes, or zero for a format with no routed kernel.
std::size_t BlockBytes(GgmlType type) {
  switch (type) {
    case GgmlType::kQ4_0:
      return 18;
    case GgmlType::kQ4_1:
      return 20;
    case GgmlType::kQ5_0:
      return 22;
    case GgmlType::kQ5_1:
      return 24;
    case GgmlType::kQ8_0:
      return 34;
    case GgmlType::kQ4_K:
      return 144;
    case GgmlType::kQ5_K:
      return 176;
    case GgmlType::kQ6_K:
      return 210;
    case GgmlType::kIQ4_XS:
      return 136;
    default:
      return 0;
  }
}

std::size_t BlockSize(GgmlType type) {
  switch (type) {
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kIQ4_XS:
      return 256;
    default:
      return 32;
  }
}

/// A weight buffer of the right byte count. The values are never read: a
/// kernel refuses a format before it touches the weights, and a launch that
/// accepts one is the answer this check is after.
std::vector<std::uint8_t> MakeWeights(GgmlType type, int rows, int k) {
  const std::size_t block_bytes = BlockBytes(type);
  const std::size_t block = BlockSize(type);
  if (block_bytes == 0 || block == 0) {
    return std::vector<std::uint8_t>(std::size_t(rows) * 2, 0);
  }
  return std::vector<std::uint8_t>(
      std::size_t(rows) * (k / block) * block_bytes, 0);
}

/// The probe shapes: one expert, one slot per token, and a row width that is
/// a whole number of blocks for every routed format.
constexpr int kProbeRows = 64;
constexpr int kProbeK = 512;
constexpr int kProbeExperts = 1;
constexpr int kProbeUsed = 1;

/// Everything the probes share, allocated once.
struct ProbeBuffers {
  ProbeBuffers()
      : x(std::size_t(MMVQ_MAX_ROUTED_BATCH + 1) * kProbeK, 0.5F),
        ids(std::size_t(MMVQ_MAX_ROUTED_BATCH + 1), 0),
        out(std::size_t(MMVQ_MAX_ROUTED_BATCH + 1) * kProbeK, 0.0F),
        d_x(Upload(x)),
        d_ids(Upload(ids)),
        d_out(Upload(out)) {}
  ~ProbeBuffers() {
    // A destructor cannot report, and it must not throw while unwinding.
    (void)hipFree(const_cast<float*>(d_x));
    (void)hipFree(const_cast<std::int32_t*>(d_ids));
    (void)hipFree(d_out);
  }
  ProbeBuffers(const ProbeBuffers&) = delete;
  ProbeBuffers& operator=(const ProbeBuffers&) = delete;

  std::vector<float> x;
  std::vector<std::int32_t> ids;
  std::vector<float> out;
  const float* d_x;
  const std::int32_t* d_ids;
  float* d_out;
};

bool CheckGatedRoutes(const ProbeBuffers& buffers) {
  bool ok = true;
  for (const auto type : gufo::core::kGgmlTypes) {
    const int rows = static_cast<int>(gufo::hip::GatedRouteRows(type));
    const auto weights = MakeWeights(type, kProbeRows, kProbeK);
    const void* d_gate = Upload(weights);
    const void* d_up = Upload(weights);
    const bool supported = gufo::hip::GatedRouteSupported(type);
    // One token: the per-token path every layer falls back to.
    const bool accepts_one =
        gufo::hip::LaunchGatedMoe(
            type, d_gate, d_up, buffers.d_x, buffers.d_ids, buffers.d_out,
            kProbeRows, kProbeK, 1, kProbeExperts, kProbeUsed, nullptr) == 0;
    // The widest run the predicate states, and one row more.
    const bool accepts_widest =
        rows > 0 &&
        gufo::hip::LaunchGatedMoe(
            type, d_gate, d_up, buffers.d_x, buffers.d_ids, buffers.d_out,
            kProbeRows, kProbeK, rows, kProbeExperts, kProbeUsed, nullptr) == 0;
    const bool refuses_wider =
        rows > 0 && gufo::hip::LaunchGatedMoe(
                        type, d_gate, d_up, buffers.d_x, buffers.d_ids,
                        buffers.d_out, kProbeRows, kProbeK, rows + 1,
                        kProbeExperts, kProbeUsed, nullptr) != 0;
    std::cout << "  gate/up " << ToString(type) << ": rows " << rows << ", "
              << (accepts_one ? "vector" : "none") << ", "
              << (accepts_widest ? "tiled" : "no tile") << ", "
              << (refuses_wider ? "bounded" : "unbounded") << '\n';
    if (supported != accepts_one) {
      std::cout << "  gate/up " << ToString(type)
                << ": the predicate and the kernel disagree on the per-token "
                   "route\n";
      ok = false;
    }
    if (supported && (!accepts_widest || !refuses_wider)) {
      std::cout << "  gate/up " << ToString(type)
                << ": the row limit the predicate states is not the kernel's\n";
      ok = false;
    }
    Free(d_gate);
    Free(d_up);
  }
  return ok;
}

bool CheckDownRoutes(const ProbeBuffers& buffers) {
  bool ok = true;
  for (const auto type : gufo::core::kGgmlTypes) {
    const auto weights = MakeWeights(type, kProbeRows, kProbeK);
    const void* d_weights = Upload(weights);
    // The prefill's down view is one expert per slot row.
    const bool vector_one =
        gufo::hip::LaunchDownVectorMoe(
            type, d_weights, buffers.d_x, buffers.d_ids, buffers.d_out,
            kProbeRows, kProbeK, 1, kProbeExperts, kProbeUsed, nullptr) == 0;
    const bool vector_rows = gufo::hip::LaunchDownVectorMoe(
                                 type, d_weights, buffers.d_x, buffers.d_ids,
                                 buffers.d_out, kProbeRows, kProbeK, kProbeRows,
                                 kProbeExperts, kProbeUsed, nullptr) == 0;
    const bool matrix = gufo::hip::LaunchMatrixMoe(
                            type, d_weights, buffers.d_x, buffers.d_ids,
                            buffers.d_out, kProbeRows, kProbeK, kProbeRows,
                            kProbeExperts, kProbeUsed, nullptr) == 0;
    const bool vector_supported = gufo::hip::DownVectorSupported(type);
    const bool matrix_supported = gufo::hip::DownMatrixSupported(type);
    const bool routable = gufo::hip::RoutedDownSupported(type);
    std::cout << "  down    " << ToString(type) << ": vector "
              << (vector_one ? "yes" : "no") << "/"
              << (vector_rows ? "yes" : "no") << ", matrix "
              << (matrix ? "yes" : "no") << '\n';
    if (vector_supported != vector_one || vector_supported != vector_rows) {
      std::cout << "  down " << ToString(type)
                << ": the predicate and the vector route disagree\n";
      ok = false;
    }
    if (matrix_supported != matrix) {
      std::cout << "  down " << ToString(type)
                << ": the predicate and the matrix route disagree\n";
      ok = false;
    }
    if (routable != (vector_supported || matrix_supported)) {
      std::cout << "  down " << ToString(type)
                << ": the route chain is not the union of its routes\n";
      ok = false;
    }
    Free(d_weights);
  }
  return ok;
}

/// A layer is refused when its gate or up weights have no gated kernel, and
/// when its down weights have no projection at all.
bool CheckLoaderRefusal() {
  bool ok = true;
  const auto problem = [](GgmlType gate, GgmlType up, GgmlType down) {
    return gufo::hip::MoeRouteProblem(
        gufo::hip::MoeRouteFormats{gate, up, down, 256, 256});
  };
  // A layer whose weights all have routes is accepted.
  if (!problem(GgmlType::kQ4_K, GgmlType::kQ4_K, GgmlType::kQ6_K).empty() ||
      !problem(GgmlType::kQ4_K, GgmlType::kQ4_K, GgmlType::kQ8_0).empty() ||
      !problem(GgmlType::kQ8_0, GgmlType::kQ8_0, GgmlType::kQ5_1).empty() ||
      !problem(GgmlType::kQ6_K, GgmlType::kQ6_K, GgmlType::kQ6_K).empty() ||
      !problem(GgmlType::kIQ4_XS, GgmlType::kIQ4_XS, GgmlType::kIQ4_XS)
           .empty()) {
    std::cout << "  a layer with a routed projection was refused\n";
    ok = false;
  }
  // A format the down projection takes is still refused for gate and up,
  // because their kernel computes both in one pass.
  if (problem(GgmlType::kQ5_1, GgmlType::kQ5_1, GgmlType::kQ5_1).empty()) {
    std::cout << "  a layer with no gated projection was accepted\n";
    ok = false;
  }
  if (problem(GgmlType::kF16, GgmlType::kF16, GgmlType::kF16).empty()) {
    std::cout << "  a layer with no routed projection was accepted\n";
    ok = false;
  }
  return ok;
}

/// The row limit the dispatch states has to be the kernel's own constant, or
/// a prefill would pick a tile the kernel refuses.
bool CheckRowLimits() {
  bool ok = true;
  if (gufo::hip::GatedRouteRows(GgmlType::kQ4_K) !=
      std::size_t(MMVQ_MAX_ROUTED_BATCH)) {
    std::cout << "  the Q4_K gated route is not the kernel's wide row limit\n";
    ok = false;
  }
  if (gufo::hip::GatedRouteRows(GgmlType::kQ5_K) !=
      std::size_t(MMVQ_MAX_ROUTED_BATCH)) {
    std::cout << "  the Q5_K gated route is not the kernel's wide row limit\n";
    ok = false;
  }
  if (gufo::hip::GatedRouteRows(GgmlType::kQ8_0) !=
      std::size_t(MMVQ_MAX_Q8_0_GATED_BATCH)) {
    std::cout << "  the Q8_0 gated route is not the kernel's grouped row "
                 "limit\n";
    ok = false;
  }
  if (gufo::hip::GatedRouteRows(GgmlType::kQ6_K) !=
      std::size_t(MMVQ_MAX_BATCH_SIZE)) {
    std::cout << "  a narrow gated route is not the kernel's row limit\n";
    ok = false;
  }
  if (gufo::hip::GatedRouteRows(GgmlType::kIQ4_XS) !=
      std::size_t(MMVQ_MAX_BATCH_SIZE)) {
    std::cout << "  the IQ4_XS gated route is not the kernel's row limit\n";
    ok = false;
  }
  return ok;
}

}  // namespace

int main() {
  try {
    ProbeBuffers buffers;
    bool ok = true;
    std::cout << "gated routes\n";
    ok = CheckGatedRoutes(buffers) && ok;
    std::cout << "down routes\n";
    ok = CheckDownRoutes(buffers) && ok;
    ok = CheckRowLimits() && ok;
    ok = CheckLoaderRefusal() && ok;
    if (!ok) {
      std::cerr << "a routed route and its kernel disagree\n";
      return 1;
    }
    std::cout << "every routed predicate matches its kernel\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
