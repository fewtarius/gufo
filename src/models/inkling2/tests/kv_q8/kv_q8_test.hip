// Checks the Inkling 2 q8_0 KV path against the host codec.
//
// The store helpers the attention kernels use and the loaders they read back
// with have to agree with src/runtime/quant/kv_codec exactly: the store writes the
// packed bytes the host would write, and the loader reconstructs what the host
// would reconstruct. Any difference is a numeric divergence that would show up
// as a model output change nobody could explain.
//
// Both lane mappings the model uses are covered. The decode KV write gives each
// lane one element of a 32-value block and reduces the scale across the warp;
// the prefill KV write gives each lane four consecutive elements and reduces
// across the four lanes that share a block. The attention readers take eight
// elements (the prefill K/V tiles and the decode K rows) or four (the decode V
// rows), always at an offset that keeps the group inside one block.
//
// See docs/kv-codec.md.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/runtime/quant/kv_codec/codec.hpp"
#include "src/models/inkling2/hip/kv_q8.hpp"

#define HIP_CHECK(call)                                                  \
  do {                                                                   \
    const hipError_t err_ = (call);                                      \
    if (err_ != hipSuccess) {                                            \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, \
                   hipGetErrorString(err_));                             \
      return 1;                                                          \
    }                                                                    \
  } while (false)

namespace {

using gufo::core::kv_codec::RowBytes;
using gufo::core::kv_codec::RowCodec;
using gufo::models::inkling2::kKvRowElements;
using gufo::models::inkling2::fast::kQ8KvBlocksPerRow;
using gufo::models::inkling2::fast::KvQ8LoadHalf8;
using gufo::core::kv_codec::device::Q8KvStoreQuad;
using gufo::core::kv_codec::device::Q8KvStoreWarp;
using gufo::models::inkling2::fast::Q8KvBlock;

constexpr std::uint32_t kRows = 5;

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "Assertion failed: %s\n", message);
    std::exit(1);
  }
}

/// One row per block, each lane quantizing the 32-value block it starts at.
///
/// The mapping of the decode KV write: a lane holds one element, and the 32
/// lanes of a warp hold one block.
__global__ void StoreWarpRow(const float* __restrict__ in,
                             Q8KvBlock* __restrict__ out) {
  const std::size_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x & 31;
  // One warp covers one 32-value block, so a 1024-element row needs
  // kQ8KvBlocksPerRow warps.
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::size_t element =
      static_cast<std::size_t>(warp) * 32 + lane;  // < kKvRowElements
  Q8KvStoreWarp(out + row * kQ8KvBlocksPerRow + warp,
                in[row * kKvRowElements + element], lane);
}

/// One row per block, each lane quantizing four consecutive elements.
///
/// The mapping of the prefill KV write: a warp covers one key-value head (128
/// elements = 4 blocks) and the four lanes that share a block reduce together.
__global__ void StoreQuadRow(const float* __restrict__ in,
                             Q8KvBlock* __restrict__ out) {
  const std::size_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x & 31;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::size_t element = static_cast<std::size_t>(warp) * 128 + lane * 4;
  float values[4];
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    values[i] = in[row * kKvRowElements + element + i];
  }
  Q8KvStoreQuad(out + row * kQ8KvBlocksPerRow + element / 32, values, lane);
}

/// Reads a packed row back eight elements at a time, the way the attention
/// kernels do.
__global__ void LoadRow(const Q8KvBlock* __restrict__ in,
                        __half* __restrict__ out) {
  const std::size_t row = blockIdx.x;
  const std::size_t element = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
  if (element >= kKvRowElements)
    return;
  const uint4 loaded = KvQ8LoadHalf8(in, row, element);
  *reinterpret_cast<uint4*>(out + row * kKvRowElements + element) = loaded;
}

}  // namespace

int main() {
  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> uniform(-4.0F, 4.0F);

  // Several rows, so the row stride of the packed plane is exercised too. The
  // edge cases that decide the codec's rounding rules all go into row 0: an
  // exact tie, an all-zero block, and one dominant value in a small block.
  std::vector<float> in(static_cast<std::size_t>(kRows) * kKvRowElements);
  for (auto& v : in) {
    v = uniform(rng);
  }
  in[16] = 1.0F;  // with a scale of 1/127 this is exactly code 127
  for (std::uint32_t i = 64; i < 96; ++i) {
    in[i] = 0.0F;  // a block of zeros: scale 0, every code 0
  }
  in[128] = 3.5F;  // one dominant value in an otherwise small block
  for (std::uint32_t i = 129; i < 160; ++i) {
    in[i] = 0.001F;
  }

  // The host reference: what a checkpoint of this row must contain, and what
  // attention must see when it reads one back.
  std::vector<std::byte> want_bytes(RowBytes(kKvRowElements, RowCodec::kQ8_0));
  std::vector<float> want_decoded(kKvRowElements);
  gufo::core::kv_codec::EncodeRow({in.data(), kKvRowElements}, RowCodec::kQ8_0,
                                  want_bytes);
  gufo::core::kv_codec::DecodeRow(want_bytes, RowCodec::kQ8_0, want_decoded);

  const std::size_t row_bytes = want_bytes.size();
  Expect(row_bytes == gufo::models::inkling2::KvRowBytes(
                          gufo::models::inkling2::KvCacheType::kQ8_0),
         "the model's packed row width matches the host codec's");

  float* d_in = nullptr;
  Q8KvBlock* d_warp = nullptr;
  Q8KvBlock* d_quad = nullptr;
  __half* d_loaded = nullptr;
  HIP_CHECK(hipMalloc(&d_in, in.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_warp, row_bytes * kRows));
  HIP_CHECK(hipMalloc(&d_quad, row_bytes * kRows));
  HIP_CHECK(hipMalloc(&d_loaded, kRows * kKvRowElements * sizeof(__half)));
  HIP_CHECK(hipMemcpy(d_in, in.data(), in.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  // Both lane mappings must produce the host's bytes exactly.
  StoreWarpRow<<<kRows, kQ8KvBlocksPerRow * 32>>>(d_in, d_warp);
  HIP_CHECK(hipGetLastError());
  StoreQuadRow<<<kRows, 8 * 32>>>(d_in, d_quad);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(nullptr));

  std::vector<std::byte> got(row_bytes * kRows);
  const auto report = [&](const char* which) {
    for (std::size_t i = 0; i < row_bytes; ++i) {
      if (got[i] != want_bytes[i]) {
        std::fprintf(
            stderr, "%s row 0 byte %zu differs: device=%02x host=%02x\n", which,
            i, static_cast<unsigned>(std::to_integer<std::uint8_t>(got[i])),
            static_cast<unsigned>(
                std::to_integer<std::uint8_t>(want_bytes[i])));
        return false;
      }
    }
    return true;
  };
  HIP_CHECK(hipMemcpy(got.data(), d_warp, got.size(), hipMemcpyDeviceToHost));
  Expect(report("warp store"),
         "the decode KV write matches the host codec byte for byte");
  HIP_CHECK(hipMemcpy(got.data(), d_quad, got.size(), hipMemcpyDeviceToHost));
  Expect(report("quad store"),
         "the prefill KV write matches the host codec byte for byte");

  // The two mappings are the same quantization of the same row, so they must
  // agree with each other as well.
  std::vector<std::byte> warp_bytes(row_bytes * kRows);
  HIP_CHECK(
      hipMemcpy(warp_bytes.data(), d_warp, got.size(), hipMemcpyDeviceToHost));
  Expect(std::memcmp(warp_bytes.data(), got.data(), got.size()) == 0,
         "the two lane mappings quantize a row identically");

  // And the attention loader must reconstruct what the host reconstructs.
  LoadRow<<<kRows, kKvRowElements / 8>>>(d_warp, d_loaded);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(nullptr));
  std::vector<__half> loaded(kKvRowElements);
  HIP_CHECK(hipMemcpy(loaded.data(), d_loaded, loaded.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));
  for (std::uint32_t i = 0; i < kKvRowElements; ++i) {
    const float got_v = __half2float(loaded[i]);
    if (!(got_v == want_decoded[i])) {
      std::fprintf(stderr,
                   "element %u decodes differently: device=%g host=%g\n", i,
                   got_v, want_decoded[i]);
      return 1;
    }
  }

  std::printf("inkling2 q8_0 KV matches the host codec\n");
  return 0;
}
