#include "src/models/laguna/gpu/kernels/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "src/models/laguna/gpu/kernels/kv_q8.hpp"

namespace gufo::models::laguna::gpu::rocm {
namespace {

constexpr int kBlock = 256;
constexpr int kAttnBlock = 128;
constexpr int kQ8Block = 32;
constexpr int kQ8Bytes = 34;
constexpr float kNegInf = -3.0e38F;
constexpr float kSwigluLimit = 1024.0F;
constexpr unsigned kMaxTopK = 16;

unsigned Blocks(std::size_t count, int block = kBlock) {
  return static_cast<unsigned>((count + block - 1) / block);
}

__device__ float Q8Value(const unsigned char* row, std::uint32_t i) {
  const unsigned char* b = row + (i / kQ8Block) * kQ8Bytes;
  const float d = __half2float(*reinterpret_cast<const __half*>(b));
  return d * static_cast<float>(static_cast<signed char>(b[2 + i % kQ8Block]));
}

__device__ float WaveSum(float v) {
  for (int off = warpSize / 2; off > 0; off >>= 1)
    v += __shfl_xor(v, off);
  return v;
}

__device__ float BlockSum(float v, float* scratch) {
  scratch[threadIdx.x] = v;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      scratch[threadIdx.x] += scratch[threadIdx.x + s];
    __syncthreads();
  }
  const float total = scratch[0];
  __syncthreads();
  return total;
}

__global__ void EmbedQ8Kernel(const unsigned char* table,
                              const std::int32_t* tokens, float* out,
                              std::uint32_t hidden) {
  const unsigned char* row =
      table + static_cast<std::size_t>(tokens[blockIdx.x]) *
                  (hidden / kQ8Block) * kQ8Bytes;
  float* dst = out + static_cast<std::size_t>(blockIdx.x) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = Q8Value(row, i);
  }
}

__global__ void RmsNormKernel(const float* x, const float* gamma, float* out,
                              std::uint32_t dim, std::uint32_t groups,
                              float eps) {
  __shared__ float scratch[kBlock];
  const std::uint32_t width = dim / groups;
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * dim +
                           static_cast<std::size_t>(blockIdx.y) * width;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    sum += x[base + i] * x[base + i];
  }
  const float total = BlockSum(sum, scratch);
  const float inv = 1.0F / sqrtf(total / static_cast<float>(width) + eps);
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    out[base + i] = x[base + i] * inv * (gamma != nullptr ? gamma[i] : 1.0F);
  }
}

// Per-head RMSNorm (q/k norms, `groups` = head count). The grid-per-(row,
// group) kernel above launches one 256-thread block for a 128-wide row, so
// q_norm alone was ~147k blocks per layer and ~170 ms per 2048-token prefill.
// Here one block owns a full token row and each warp reduces one head with
// warp shuffles only (no block syncs), cutting the launch count by `groups`
// and the reduction to a single warp.
__global__ __launch_bounds__(256) void RmsNormGroupsKernel(
    const float* __restrict__ x, const float* __restrict__ gamma,
    float* __restrict__ out, std::uint32_t dim, std::uint32_t groups,
    float eps) {
  const std::uint32_t warp = threadIdx.x / warpSize;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t nwarps = blockDim.x / warpSize;
  const std::uint32_t width = dim / groups;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * dim;
  const float* xrow = x + row;
  float* orow = out + row;
  for (std::uint32_t g = warp; g < groups; g += nwarps) {
    const float* src = xrow + static_cast<std::size_t>(g) * width;
    float* dst = orow + static_cast<std::size_t>(g) * width;
    float sum = 0.0F;
    for (std::uint32_t i = lane; i < width; i += warpSize)
      sum += src[i] * src[i];
    sum = WaveSum(sum);
    const float inv = 1.0F / sqrtf(sum / static_cast<float>(width) + eps);
    for (std::uint32_t i = lane; i < width; i += warpSize)
      dst[i] = src[i] * inv * (gamma != nullptr ? gamma[i] : 1.0F);
  }
}

__global__ void Q8RowsKernel(const unsigned char* w, const float* x, float* out,
                             std::uint32_t rows, std::uint32_t cols) {
  __shared__ float scratch[kBlock];
  const std::uint32_t r = blockIdx.x;
  const std::size_t t = blockIdx.y;
  const unsigned char* row =
      w + static_cast<std::size_t>(r) * (cols / kQ8Block) * kQ8Bytes;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    sum += Q8Value(row, i) * x[t * cols + i];
  }
  const float total = BlockSum(sum, scratch);
  if (threadIdx.x == 0)
    out[t * rows + r] = total;
}

__global__ void RopeTableKernel(float* x, std::uint32_t heads, std::uint32_t d,
                                std::uint32_t n_dims, const float* inv_freq,
                                float mscale, const std::uint32_t* start_pos) {
  const std::uint32_t half = n_dims / 2;
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= heads * half)
    return;
  const std::uint32_t head = idx / half;
  const std::uint32_t pair = idx % half;
  const float pos = static_cast<float>(*start_pos + blockIdx.y);
  const float theta = pos * inv_freq[pair];
  float s = 0.0F;
  float c = 0.0F;
  sincosf(theta, &s, &c);
  c *= mscale;
  s *= mscale;
  float* p = x + (static_cast<std::size_t>(blockIdx.y) * heads + head) * d;
  const float x0 = p[pair];
  const float x1 = p[pair + half];
  p[pair] = x0 * c - x1 * s;
  p[pair + half] = x0 * s + x1 * c;
}

__global__ void StoreKvKernel(const float* k, const float* v, __half* k_cache,
                              __half* v_cache, std::uint32_t row_dim,
                              const std::uint32_t* start_pos,
                              std::uint32_t ring) {
  std::uint32_t row = *start_pos + blockIdx.y;
  if (ring != 0)
    row %= ring;
  const std::size_t dst = static_cast<std::size_t>(row) * row_dim;
  const std::size_t src = static_cast<std::size_t>(blockIdx.y) * row_dim;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < row_dim;
       i += gridDim.x * blockDim.x) {
    k_cache[dst + i] = __float2half(k[src + i]);
    v_cache[dst + i] = __float2half(v[src + i]);
  }
}

// One block per (query head, token); thread d owns output dimension d.
template<bool kQ8>
__global__ void AttentionKernel(const float* q, const void* k_cache,
                                const void* v_cache, const float* gate,
                                float* out, const std::uint32_t* start_pos,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t d, std::uint32_t window,
                                std::uint32_t ring) {
  __shared__ float q_s[kAttnBlock];
  __shared__ float p_s[kAttnBlock];
  __shared__ float red[kAttnBlock];
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t pos = *start_pos + blockIdx.y;
  const std::uint32_t kv_head = head / (heads / kv_heads);
  const std::size_t row = static_cast<std::size_t>(kv_heads) * d;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t first =
      (window > 0 && pos >= window) ? pos - window + 1 : 0;

  q_s[tid] = q[(static_cast<std::size_t>(blockIdx.y) * heads + head) * d + tid];
  float m = kNegInf;
  float l = 0.0F;
  float acc = 0.0F;
  __syncthreads();

  for (std::uint32_t tile = first; tile <= pos; tile += kAttnBlock) {
    const std::uint32_t key = tile + tid;
    float s = kNegInf;
    if (key <= pos) {
      const std::uint32_t kr_row = ring != 0 ? key % ring : key;
      float dot = 0.0F;
      if (kQ8) {
        // Reconstruct the key row's elements from the packed blocks. The
        // element at channel i sits in block i/32 of the row at offset i%32.
        const auto* blocks =
            reinterpret_cast<const detail::Q8KvBlock*>(k_cache);
        const std::size_t blocks_per_row = row / 32;
        const std::size_t base = kr_row * blocks_per_row + kv_head * d / 32;
        for (std::uint32_t i = 0; i < d; i += 2) {
          const auto& b0 = blocks[base + (i / 32)];
          const auto& b1 = blocks[base + ((i + 1) / 32)];
          const float s0 = __half2float(b0.scale);
          const float s1 = __half2float(b1.scale);
          const float f0 = static_cast<float>(b0.values[i % 32]) * s0;
          const float f1 = static_cast<float>(b1.values[(i + 1) % 32]) * s1;
          dot = fmaf(q_s[i], f0, dot);
          dot = fmaf(q_s[i + 1], f1, dot);
        }
      } else {
        const __half* kr = reinterpret_cast<const __half*>(k_cache) +
                           kr_row * row + kv_head * d;
        for (std::uint32_t i = 0; i < d; i += 2) {
          const __half2 h = *reinterpret_cast<const __half2*>(kr + i);
          const float2 f = __half22float2(h);
          dot = fmaf(q_s[i], f.x, dot);
          dot = fmaf(q_s[i + 1], f.y, dot);
        }
      }
      s = dot * scale;
    }
    red[tid] = s;
    __syncthreads();
    for (unsigned stride = kAttnBlock / 2; stride > 0; stride >>= 1) {
      if (tid < stride)
        red[tid] = fmaxf(red[tid], red[tid + stride]);
      __syncthreads();
    }
    const float m_new = fmaxf(m, red[0]);
    __syncthreads();
    const float p = key <= pos ? expf(s - m_new) : 0.0F;
    p_s[tid] = p;
    red[tid] = p;
    __syncthreads();
    for (unsigned stride = kAttnBlock / 2; stride > 0; stride >>= 1) {
      if (tid < stride)
        red[tid] += red[tid + stride];
      __syncthreads();
    }
    const float alpha = expf(m - m_new);
    l = l * alpha + red[0];
    acc *= alpha;
    const std::uint32_t count =
        min(static_cast<std::uint32_t>(kAttnBlock), pos + 1 - tile);
    for (std::uint32_t j = 0; j < count; ++j) {
      const std::uint32_t key_j = tile + j;
      const std::uint32_t vr_row = ring != 0 ? key_j % ring : key_j;
      float value = 0.0F;
      if (kQ8) {
        const auto* blocks =
            reinterpret_cast<const detail::Q8KvBlock*>(v_cache);
        const std::size_t blocks_per_row = row / 32;
        const std::size_t element = kv_head * d + tid;
        const auto& block = blocks[vr_row * blocks_per_row + element / 32];
        value = static_cast<float>(block.values[element % 32]) *
                __half2float(block.scale);
      } else {
        value = __half2float(reinterpret_cast<const __half*>(
            v_cache)[vr_row * row + kv_head * d + tid]);
      }
      acc += p_s[j] * value;
    }
    m = m_new;
    __syncthreads();
  }
  const float g = gate[static_cast<std::size_t>(blockIdx.y) * heads + head];
  const float softplus = g > 20.0F ? g : log1pf(expf(g));
  out[(static_cast<std::size_t>(blockIdx.y) * heads + head) * d + tid] =
      acc / l * softplus;
}

// Merge the `splits` partial online-softmax states written by the split-K
// WMMA attention path. The WMMA kernel keeps scores/maxima in log2 units
// (`exp2f`), so the merge must reweight with exp2 as well. One block per
// (head, token), thread d owns output dimension d.
__global__ void AttentionMergeKernel(const float* partial, const float* gate,
                                     float* out, std::uint32_t heads,
                                     std::uint32_t d, std::uint32_t splits) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src =
      partial +
      (static_cast<std::size_t>(blockIdx.y) * heads + head) * splits * (d + 2);
  float m_final = -3.0e38F;
  for (std::uint32_t s = 0; s < splits; ++s)
    m_final = fmaxf(m_final, src[s * (d + 2) + d]);
  float l_final = 0.0F;
  float acc_final = 0.0F;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float w = __builtin_amdgcn_exp2f(src[s * (d + 2) + d] - m_final);
    l_final += src[s * (d + 2) + d + 1] * w;
    acc_final += src[s * (d + 2) + tid] * w;
  }
  const float g = gate[static_cast<std::size_t>(blockIdx.y) * heads + head];
  const float softplus = g > 20.0F ? g : log1pf(expf(g));
  out[(static_cast<std::size_t>(blockIdx.y) * heads + head) * d + tid] =
      acc_final / l_final * softplus;
}

// One wave per (token, expert); 8 experts per block.
__global__ void RouterF32Kernel(const float* w, const float* x, float* out,
                                std::uint32_t n_experts, std::uint32_t k) {
  const std::uint32_t wave = threadIdx.x / warpSize;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t e = blockIdx.x * (kBlock / warpSize) + wave;
  if (e >= n_experts)
    return;
  const std::size_t t = blockIdx.y;
  float sum = 0.0F;
  for (std::uint32_t i = lane; i < k; i += warpSize) {
    sum += w[static_cast<std::size_t>(e) * k + i] * x[t * k + i];
  }
  sum = WaveSum(sum);
  if (lane == 0)
    out[t * n_experts + e] = sum;
}

// One block per (token, expert): a single warp per row leaves the 3 MiB
// matrix with 256 warps in flight and a scalar latency chain, so the row
// streamed at 63 GB/s of the 237 GB/s the part reads. Here the whole block
// owns the row, reads it and the activation as float4, and reduces through
// one shared round.
__global__ __launch_bounds__(kBlock) void RouterF32BlockKernel(
    const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t n_experts, std::uint32_t k) {
  __shared__ float scratch[kBlock / 32];
  const std::uint32_t e = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const float4* row =
      reinterpret_cast<const float4*>(w + static_cast<std::size_t>(e) * k);
  const float4* act =
      reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * k);
  const std::uint32_t n4 = k / 4;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < n4; i += kBlock) {
    const float4 a = row[i];
    const float4 b = act[i];
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  sum = WaveSum(sum);
  if ((threadIdx.x & (warpSize - 1)) == 0)
    scratch[threadIdx.x / warpSize] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
#pragma unroll
    for (int i = 0; i < kBlock / 32; ++i)
      total += scratch[i];
    out[t * n_experts + e] = total;
  }
}

// Tiled F32 router GEMV/GEMM: out[n][m] = x[n][k] * w[m][k]^T. The warp-per-
// (token, expert) kernel above re-reads the whole expert matrix for every
// token and the whole token row for every expert, leaving it instruction and
// memory bound. Here each block stages both operands through shared memory
// once per K tile and each thread accumulates a 4 token x 4 expert patch.
// 128-expert tiles keep the 3 MB expert matrix resident while the activation
// row is read only ceil(256/128) = 2 times; this is traffic-bound, not
// FLOP-bound (1.6 G-MAC total).
constexpr int kRouteTokTile = 64;
constexpr int kRouteExpTile = 128;
constexpr int kRouteKTile = 16;
constexpr int kRouteThreads = 512;

__global__ __launch_bounds__(kRouteThreads) void RouterGemmKernel(
    const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t n_experts, std::uint32_t k,
    std::uint32_t n_tokens) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tx = tid & 31U;
  const std::uint32_t ty = tid >> 5U;
  const std::uint32_t tok_block = blockIdx.y * kRouteTokTile;
  const std::uint32_t exp_block = blockIdx.x * kRouteExpTile;
  __shared__ float xs[kRouteKTile][kRouteTokTile + 4];
  __shared__ float ws[kRouteKTile][kRouteExpTile + 4];
  float acc[4][4] = {};
  const std::uint32_t tok0 = tok_block + ty * 4U;
  const std::uint32_t exp0 = exp_block + tx * 4U;
  for (std::uint32_t k0 = 0; k0 < k; k0 += kRouteKTile) {
    for (std::uint32_t i = tid; i < kRouteKTile * kRouteTokTile;
         i += kRouteThreads) {
      const std::uint32_t kk = i / kRouteTokTile;
      const std::uint32_t t = i % kRouteTokTile;
      const std::uint32_t gk = k0 + kk;
      const std::uint32_t gt = tok_block + t;
      xs[kk][t] =
          (gk < k && gt < n_tokens) ? x[std::size_t{gt} * k + gk] : 0.0F;
    }
    for (std::uint32_t i = tid; i < kRouteKTile * kRouteExpTile;
         i += kRouteThreads) {
      const std::uint32_t kk = i / kRouteExpTile;
      const std::uint32_t e = i % kRouteExpTile;
      const std::uint32_t gk = k0 + kk;
      const std::uint32_t ge = exp_block + e;
      ws[kk][e] =
          (gk < k && ge < n_experts) ? w[std::size_t{ge} * k + gk] : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kRouteKTile; ++kk) {
      const float* xr = &xs[kk][ty * 4];
      const float* wr = &ws[kk][tx * 4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float xv = xr[t];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[t][j] += xv * wr[j];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (std::uint32_t t = 0; t < 4; ++t) {
    const std::uint32_t gt = tok0 + t;
    if (gt >= n_tokens)
      continue;
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const std::uint32_t ge = exp0 + j;
      if (ge < n_experts)
        out[std::size_t{gt} * n_experts + ge] = acc[t][j];
    }
  }
}

// Tiled Q8_0 gate projection: out[n][r] = sum_k dequant(w[r][k]) * x[n][k].
// Same tiling as RouterGemmKernel; the gate weight rows (72 or 48 per token
// in the old grid-per-(row, token) kernel) were re-read for every token.
__global__ __launch_bounds__(kRouteThreads) void GateGemmKernel(
    const unsigned char* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t n_tokens) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tx = tid & 31U;
  const std::uint32_t ty = tid >> 5U;
  const std::uint32_t tok_block = blockIdx.y * kRouteTokTile;
  const std::uint32_t row_block = blockIdx.x * kRouteExpTile;
  __shared__ float xs[kRouteKTile][kRouteTokTile + 4];
  __shared__ float ws[kRouteKTile][kRouteExpTile + 4];
  float acc[4][4] = {};
  const std::uint32_t tok0 = tok_block + ty * 4U;
  const std::uint32_t row0 = row_block + tx * 4U;
  const std::uint32_t blocks_per_row = cols / kQ8Block;
  for (std::uint32_t k0 = 0; k0 < cols; k0 += kRouteKTile) {
    for (std::uint32_t i = tid; i < kRouteKTile * kRouteTokTile;
         i += kRouteThreads) {
      const std::uint32_t kk = i / kRouteTokTile;
      const std::uint32_t t = i % kRouteTokTile;
      const std::uint32_t gk = k0 + kk;
      const std::uint32_t gt = tok_block + t;
      xs[kk][t] =
          (gk < cols && gt < n_tokens) ? x[std::size_t{gt} * cols + gk] : 0.0F;
    }
    for (std::uint32_t i = tid; i < kRouteKTile * kRouteExpTile;
         i += kRouteThreads) {
      const std::uint32_t kk = i / kRouteExpTile;
      const std::uint32_t e = i % kRouteExpTile;
      const std::uint32_t gk = k0 + kk;
      const std::uint32_t gr = row_block + e;
      float value = 0.0F;
      if (gk < cols && gr < rows) {
        const unsigned char* row =
            w + std::size_t{gr} * blocks_per_row * kQ8Bytes;
        const unsigned char* b = row + (gk / kQ8Block) * kQ8Bytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        value = d * static_cast<float>(
                        static_cast<signed char>(b[2 + gk % kQ8Block]));
      }
      ws[kk][e] = value;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kRouteKTile; ++kk) {
      const float* xr = &xs[kk][ty * 4];
      const float* wr = &ws[kk][tx * 4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float xv = xr[t];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[t][j] += xv * wr[j];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (std::uint32_t t = 0; t < 4; ++t) {
    const std::uint32_t gt = tok0 + t;
    if (gt >= n_tokens)
      continue;
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const std::uint32_t gr = row0 + j;
      if (gr < rows)
        out[std::size_t{gt} * rows + gr] = acc[t][j];
    }
  }
}

// One block of n_experts threads (<= 256) per token; k rounds of arg-max.
__global__ void SigmoidBiasTopKKernel(const float* logits, const float* bias,
                                      std::int32_t* ids, float* weights,
                                      std::uint32_t n_experts, std::uint32_t k,
                                      bool normalize, float scale) {
  __shared__ float best_val[kBlock / 32];
  __shared__ int best_idx[kBlock / 32];
  __shared__ float chosen_p[kMaxTopK];
  __shared__ int chosen_i[kMaxTopK];
  const std::size_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / warpSize;
  const std::uint32_t lane = tid % warpSize;
  float p = 0.0F;
  float sel = kNegInf;
  if (tid < n_experts) {
    p = 1.0F / (1.0F + expf(-logits[t * n_experts + tid]));
    sel = p + bias[tid];
  }
  for (std::uint32_t round = 0; round < k; ++round) {
    float v = sel;
    int idx = static_cast<int>(tid);
    for (int off = warpSize / 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor(v, off);
      const int oi = __shfl_xor(idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      best_val[wave] = v;
      best_idx[wave] = idx;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = best_val[0];
      int bi = best_idx[0];
      for (unsigned w = 1; w < blockDim.x / warpSize; ++w) {
        if (best_val[w] > bv || (best_val[w] == bv && best_idx[w] < bi)) {
          bv = best_val[w];
          bi = best_idx[w];
        }
      }
      chosen_i[round] = bi;
    }
    __syncthreads();
    if (static_cast<int>(tid) == chosen_i[round]) {
      chosen_p[round] = p;
      sel = kNegInf;
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.0F;
    for (std::uint32_t i = 0; i < k; ++i)
      sum += chosen_p[i];
    const float denom = normalize ? fmaxf(sum, 6.103515625e-5F) : 1.0F;
    for (std::uint32_t i = 0; i < k; ++i) {
      ids[t * k + i] = chosen_i[i];
      weights[t * k + i] = chosen_p[i] / denom * scale;
    }
  }
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float g = gate[i];
  gate[i] = g / (1.0F + expf(-g)) * up[i];
}

// One block of cols / 4 threads per row, one float4 each.
__global__ void SwigluScaledKernel(float* gate, const float* up, float* scale,
                                   std::uint32_t cols) {
  __shared__ float red[kBlock / 32];
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * cols + threadIdx.x * 4;
  const float4 g = *reinterpret_cast<const float4*>(gate + base);
  const float4 u = *reinterpret_cast<const float4*>(up + base);
  float v[4] = {
      g.x / (1.0F + expf(-g.x)) * u.x, g.y / (1.0F + expf(-g.y)) * u.y,
      g.z / (1.0F + expf(-g.z)) * u.z, g.w / (1.0F + expf(-g.w)) * u.w};
  float amax =
      fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  for (int off = warpSize / 2; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off));
  }
  if (threadIdx.x % warpSize == 0)
    red[threadIdx.x / warpSize] = amax;
  __syncthreads();
  float row_max = 0.0F;
  for (unsigned w = 0; w < blockDim.x / warpSize; ++w) {
    row_max = fmaxf(row_max, red[w]);
  }
  const float s = row_max > kSwigluLimit
                      ? exp2f(ceilf(log2f(row_max / kSwigluLimit)))
                      : 1.0F;
  *reinterpret_cast<float4*>(gate + base) =
      make_float4(v[0] / s, v[1] / s, v[2] / s, v[3] / s);
  if (threadIdx.x == 0)
    scale[blockIdx.x] = s;
}

// The routed down projection stores its rows in F16 (both the 48/64-row and
// the 128-row tile kernels), so the combine reads half the bytes of the
// largest routed intermediate; the small-batch vector path still leaves F32
// rows. Four elements per thread keeps the F16 row a full 8-byte vector per
// lane.
template<typename T>
__device__ __forceinline__ float4 MoeLoad4(const T* p);
template<>
__device__ __forceinline__ float4 MoeLoad4<float>(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
template<>
__device__ __forceinline__ float4 MoeLoad4<__half>(const __half* p) {
  const __half2* h = reinterpret_cast<const __half2*>(p);
  const float2 a = __half22float2(h[0]);
  const float2 b = __half22float2(h[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

template<typename T>
__global__ void MoeCombineKernel(float* __restrict__ x,
                                 const T* __restrict__ expert_out,
                                 const float* __restrict__ weights,
                                 const float* __restrict__ expert_scale,
                                 const float* __restrict__ shared,
                                 const float* __restrict__ shared_scale,
                                 std::uint32_t k, std::uint32_t dim) {
  const std::size_t t = blockIdx.y;
  const float sh_scale = shared_scale != nullptr ? shared_scale[t] : 1.0F;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  if (dim % 4 == 0) {
    const std::uint32_t n4 = dim / 4;
    for (std::uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4;
         i4 += stride) {
      const std::uint32_t i = i4 * 4;
      const float4 sh =
          shared != nullptr
              ? *reinterpret_cast<const float4*>(shared + t * dim + i)
              : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      float4 acc = make_float4(sh_scale * sh.x, sh_scale * sh.y,
                               sh_scale * sh.z, sh_scale * sh.w);
      for (std::uint32_t s = 0; s < k; ++s) {
        const float es =
            expert_scale != nullptr ? expert_scale[t * k + s] : 1.0F;
        const float ws = weights[t * k + s] * es;
        const float4 v = MoeLoad4(expert_out + (t * k + s) * dim + i);
        acc.x += ws * v.x;
        acc.y += ws * v.y;
        acc.z += ws * v.z;
        acc.w += ws * v.w;
      }
      float4* xp = reinterpret_cast<float4*>(x + t * dim + i);
      const float4 xv = *xp;
      *xp = make_float4(xv.x + acc.x, xv.y + acc.y, xv.z + acc.z, xv.w + acc.w);
    }
    return;
  }
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < dim;
       i += stride) {
    float acc = shared != nullptr ? sh_scale * shared[t * dim + i] : 0.0F;
    for (std::uint32_t s = 0; s < k; ++s) {
      const float es = expert_scale != nullptr ? expert_scale[t * k + s] : 1.0F;
      acc += weights[t * k + s] * es *
             static_cast<float>(expert_out[(t * k + s) * dim + i]);
    }
    x[t * dim + i] += acc;
  }
}

__global__ void NarrowRowsKernel(const float* in, __half* out, std::uint32_t k,
                                 std::uint32_t ldx) {
  const std::size_t row = blockIdx.y;
  for (std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < k;
       i += gridDim.x * blockDim.x * 4) {
    const float4 v = *reinterpret_cast<const float4*>(in + row * k + i);
    __half2* dst = reinterpret_cast<__half2*>(out + row * ldx + i);
    dst[0] = __floats2half2_rn(v.x, v.y);
    dst[1] = __floats2half2_rn(v.z, v.w);
  }
}

__global__ void AddKernel(float* x, const float* y, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    x[i] += y[i];
}

}  // namespace

void EmbedQ8(const void* table, const std::int32_t* tokens, float* out,
             std::uint32_t n_tokens, std::uint32_t hidden, hipStream_t stream) {
  EmbedQ8Kernel<<<n_tokens, kBlock, 0, stream>>>(
      static_cast<const unsigned char*>(table), tokens, out, hidden);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream) {
  if (groups > 1 && dim % groups == 0 && (dim / groups) <= 256) {
    RmsNormGroupsKernel<<<n_rows, 256, 0, stream>>>(x, gamma, out, dim, groups,
                                                    eps);
    return;
  }
  RmsNormKernel<<<dim3(n_rows, groups), kBlock, 0, stream>>>(x, gamma, out, dim,
                                                             groups, eps);
}

void Q8Rows(const void* w, const float* x, float* out, std::uint32_t n_tokens,
            std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  if (n_tokens < 8) {
    Q8RowsKernel<<<dim3(rows, n_tokens), kBlock, 0, stream>>>(
        static_cast<const unsigned char*>(w), x, out, rows, cols);
    return;
  }
  GateGemmKernel<<<dim3(Blocks(rows, kRouteExpTile),
                        Blocks(n_tokens, kRouteTokTile)),
                   kRouteThreads, 0, stream>>>(
      static_cast<const unsigned char*>(w), x, out, rows, cols, n_tokens);
}

void RopeTable(float* x, std::uint32_t n_tokens, std::uint32_t heads,
               std::uint32_t head_dim, std::uint32_t n_dims,
               const float* inv_freq, float mscale,
               const std::uint32_t* start_pos, hipStream_t stream) {
  RopeTableKernel<<<dim3(Blocks(std::size_t{heads} * n_dims / 2), n_tokens),
                    kBlock, 0, stream>>>(x, heads, head_dim, n_dims, inv_freq,
                                         mscale, start_pos);
}

void StoreKv(const float* k, const float* v, __half* k_cache, __half* v_cache,
             std::uint32_t n_tokens, std::uint32_t row_dim,
             const std::uint32_t* start_pos, std::uint32_t ring,
             hipStream_t stream) {
  StoreKvKernel<<<dim3(Blocks(row_dim), n_tokens), kBlock, 0, stream>>>(
      k, v, k_cache, v_cache, row_dim, start_pos, ring);
}

// One warp per q8_0 block: lane i owns element i of the block, so the
// block's absmax is a warp reduction and every lane writes its own code.
// K and V are separate rows and get separate scales.
__global__ void StoreKvQ8Kernel(const float* k, const float* v,
                                std::byte* k_cache, std::byte* v_cache,
                                std::uint32_t blocks_per_row,
                                const std::uint32_t* start_pos,
                                std::uint32_t ring) {
  const std::uint32_t row = *start_pos + blockIdx.y;
  const std::uint32_t physical = ring != 0 ? row % ring : row;
  const std::uint32_t block = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  const std::size_t src =
      (static_cast<std::size_t>(blockIdx.y) * blocks_per_row + block) * 32;
  const float kv = k[src + lane];
  const float vv = v[src + lane];
  const float k_scale = detail::Q8KvScale(detail::WarpMaxAbs(fabsf(kv)));
  const float v_scale = detail::Q8KvScale(detail::WarpMaxAbs(fabsf(vv)));
  auto* k_block = reinterpret_cast<detail::Q8KvBlock*>(
      k_cache + (static_cast<std::size_t>(physical) * blocks_per_row + block) *
                    sizeof(detail::Q8KvBlock));
  auto* v_block = reinterpret_cast<detail::Q8KvBlock*>(
      v_cache + (static_cast<std::size_t>(physical) * blocks_per_row + block) *
                    sizeof(detail::Q8KvBlock));
  if (lane == 0) {
    k_block->scale = __float2half(k_scale);
    v_block->scale = __float2half(v_scale);
  }
  k_block->values[lane] = detail::Q8KvClamp(detail::Q8KvCode(kv, k_scale));
  v_block->values[lane] = detail::Q8KvClamp(detail::Q8KvCode(vv, v_scale));
}

void StoreKvQ8(const float* k, const float* v, std::byte* k_cache,
               std::byte* v_cache, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t ring, hipStream_t stream) {
  const std::uint32_t blocks_per_row = row_dim / 32;
  StoreKvQ8Kernel<<<dim3(blocks_per_row, n_tokens), 32, 0, stream>>>(
      k, v, k_cache, v_cache, blocks_per_row, start_pos, ring);
}

void Attention(const float* q, const void* k_cache, const void* v_cache,
               const float* gate, float* out, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t head_dim,
               std::uint32_t window, std::uint32_t ring, hipStream_t stream,
               KvCacheType kv_type) {
  if (kv_type == KvCacheType::kQ8_0) {
    AttentionKernel<true><<<dim3(heads, n_tokens), kAttnBlock, 0, stream>>>(
        q, k_cache, v_cache, gate, out, start_pos, heads, kv_heads, head_dim,
        window, ring);
    return;
  }
  AttentionKernel<false><<<dim3(heads, n_tokens), kAttnBlock, 0, stream>>>(
      q, k_cache, v_cache, gate, out, start_pos, heads, kv_heads, head_dim,
      window, ring);
}

void RouterF32(const float* w, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t n_experts, std::uint32_t k,
               hipStream_t stream) {
  // Tried lowering this to n_tokens<2 on the theory that the tiled kernel's
  // single weight-matrix read would beat this kernel's redundant per-token
  // re-read for small DFlash verify batches (n=2..7) - measured WORSE
  // (36.9 -> 28.8 tok/s at -d 2): the tiled kernel's shared-memory staging
  // for a 64-token tile dominates at this scale, outweighing the read
  // savings. Confirmed by reverting back to <8 and re-measuring - do not
  // retry this without a genuinely different (not just lower) threshold.
  if (n_tokens < 8) {
    // The float4 row reads need 16-byte alignment, which every hidden size
    // this model ships satisfies; anything else keeps the scalar kernel.
    if (k % 4 == 0) {
      RouterF32BlockKernel<<<dim3(n_experts, n_tokens), kBlock, 0, stream>>>(
          w, x, out, n_experts, k);
      return;
    }
    RouterF32Kernel<<<dim3(Blocks(n_experts, kBlock / 32), n_tokens), kBlock, 0,
                      stream>>>(w, x, out, n_experts, k);
    return;
  }
  RouterGemmKernel<<<dim3(Blocks(n_experts, kRouteExpTile),
                          Blocks(n_tokens, kRouteTokTile)),
                     kRouteThreads, 0, stream>>>(w, x, out, n_experts, k,
                                                 n_tokens);
}

void SigmoidBiasTopK(const float* logits, const float* bias, std::int32_t* ids,
                     float* weights, std::uint32_t n_tokens,
                     std::uint32_t n_experts, std::uint32_t k, bool normalize,
                     float scale, hipStream_t stream) {
  SigmoidBiasTopKKernel<<<n_tokens, kBlock, 0, stream>>>(
      logits, bias, ids, weights, n_experts, k, normalize, scale);
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  SwigluKernel<<<Blocks(count), kBlock, 0, stream>>>(gate, up, count);
}

void SwigluScaled(float* gate, const float* up, float* scale,
                  std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  SwigluScaledKernel<<<rows, cols / 4, 0, stream>>>(gate, up, scale, cols);
}

void MoeCombine(float* x, const float* expert_out, const float* weights,
                const float* expert_scale, const float* shared,
                const float* shared_scale, std::uint32_t n_tokens,
                std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  const std::uint32_t groups = dim % 4 == 0 ? Blocks(dim / 4) : Blocks(dim);
  MoeCombineKernel<float><<<dim3(groups, n_tokens), kBlock, 0, stream>>>(
      x, expert_out, weights, expert_scale, shared, shared_scale, k, dim);
}

void MoeCombineHalf(float* x, const __half* expert_out, const float* weights,
                    const float* expert_scale, const float* shared,
                    const float* shared_scale, std::uint32_t n_tokens,
                    std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  const std::uint32_t groups = dim % 4 == 0 ? Blocks(dim / 4) : Blocks(dim);
  MoeCombineKernel<__half><<<dim3(groups, n_tokens), kBlock, 0, stream>>>(
      x, expert_out, weights, expert_scale, shared, shared_scale, k, dim);
}

void NarrowRows(const float* in, __half* out, std::uint32_t n_rows,
                std::uint32_t k, std::uint32_t ldx, hipStream_t stream) {
  NarrowRowsKernel<<<dim3(Blocks(k / 4), n_rows), kBlock, 0, stream>>>(in, out,
                                                                       k, ldx);
}

void AddInPlace(float* x, const float* y, std::size_t count,
                hipStream_t stream) {
  AddKernel<<<Blocks(count), kBlock, 0, stream>>>(x, y, count);
}

__global__ void ToHalfKernel(const float* src, __half* dst, std::size_t count) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    dst[i] = __float2half(src[i]);
}

void ToHalf(const float* src, __half* dst, std::size_t count,
            hipStream_t stream) {
  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  ToHalfKernel<<<blocks, threads, 0, stream>>>(src, dst, count);
}

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  const uint4 lo = *reinterpret_cast<const uint4*>(p);
  const uint4 hi = *(reinterpret_cast<const uint4*>(p) + 1);
  v16h r;
  __builtin_memcpy(&r, &lo, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&r) + 16, &hi, 16);
  return r;
}

__device__ __forceinline__ v16h LoadFragGlobal(const __half* p) {
  const uint4 lo = *reinterpret_cast<const uint4*>(p);
  const uint4 hi = *(reinterpret_cast<const uint4*>(p) + 1);
  v16h r;
  __builtin_memcpy(&r, &lo, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&r) + 16, &hi, 16);
  return r;
}

constexpr int kWmmaKeys = 32;
constexpr int kNb = kWmmaKeys / 16;
constexpr int kWmmaHeadDim = 128;
constexpr int kWmmaColumns = 16;
constexpr int kWmmaWaves = 8;
constexpr int kWmmaThreads = kWmmaWaves * 32;
constexpr int kWmmaKStride = 136;
constexpr int kWmmaVtStride = kWmmaKeys + 8;
constexpr std::uint32_t kSparseBlock = 64;
constexpr std::uint32_t kSparseSink = 2;
constexpr std::uint32_t kSparseLocal = 32;
constexpr std::uint32_t kSparseList = 512;

// kHeadsPerKv is heads/kv_heads for this layer group (6 for Laguna's
// group-6 layers, 9 for group-9). The 16 WMMA output columns hold
// kTokensPerWave tokens x kHeadsPerKv heads, so a group with a higher
// ratio simply fits fewer tokens per wave (9 has to drop to one).
template<int kHeadsPerKv, bool kQ8, bool kHeadMajor = false>
__global__ __launch_bounds__(kWmmaThreads) void AttentionWmmaKernelLaguna(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t n_tokens,
    const std::uint32_t* __restrict__ start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t window, std::uint32_t ring,
    const __half* __restrict__ kmm, std::uint32_t nblk,
    std::uint32_t top_blocks, float* __restrict__ partials,
    std::uint32_t splits) {
  // K tile and V^T tile; the block scores of the sparse prologue reuse them.
  constexpr int kKBytes = kWmmaKeys * kWmmaKStride * 2;
  constexpr int kVBytes = kWmmaHeadDim * kWmmaVtStride * 2;
  __shared__ __align__(16) char smem[kKBytes + kVBytes];
  auto* k_s = reinterpret_cast<__half*>(smem);
  auto* v_t = reinterpret_cast<__half*>(smem + kKBytes);
  __shared__ std::uint32_t blist[kSparseList];
  __shared__ std::uint32_t scan_tmp[kWmmaWaves + 2];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  // kWmmaColumns (16) output columns per wave are filled with
  // kTokensPerWave tokens x kHeadsPerKv heads. Group-6 fits 2 tokens per
  // wave; group-9 fits only 1 (9 * 2 = 18 > 16), so a block covers 8
  // tokens instead of 16.
  //
  // kHeadMajor trades that packing for one more: the 16 columns are 16
  // tokens of a SINGLE query head, so the tile is always full whatever the
  // group size, and every wave in the block shares one head - which means
  // the K/V tile loaded into shared memory serves 128 tokens instead of 8.
  // That is the K/V traffic divisor at depth, where the window read is what
  // bounds the SWA layers.
  constexpr std::uint32_t kTokensPerWave =
      kHeadMajor ? kWmmaColumns : kWmmaColumns / kHeadsPerKv;
  constexpr std::uint32_t kBlockTokens = kWmmaWaves * kTokensPerWave;
  const std::uint32_t kv_head =
      kHeadMajor ? (blockIdx.x / kHeadsPerKv) : blockIdx.x;
  const std::uint32_t t0 = blockIdx.y * kBlockTokens;
  // Round-robin key tiles across grid.z blocks (split-K decode): each split
  // produces a partial (m, l, acc[d]) merged by AttentionMergeKernel.
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t start = *start_pos;
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * kWmmaHeadDim;
  // The F16 cache is a row-major [position][kv_head][head_dim] array of
  // halves. The q8_0 cache is the same rows packed into 32-element blocks,
  // so a row holds kv_row/32 blocks of 34 bytes.
  const __half* k_cache_f16 = reinterpret_cast<const __half*>(k_cache);
  const __half* v_cache_f16 = reinterpret_cast<const __half*>(v_cache);
  const auto* k_cache_q8 = reinterpret_cast<const detail::Q8KvBlock*>(k_cache);
  const auto* v_cache_q8 = reinterpret_cast<const detail::Q8KvBlock*>(v_cache);
  const std::size_t blocks_per_row = kv_row / 32;
  constexpr float kLog2e = 1.4426950408889634F;
  // Scores and the running maximum are kept in log2 units.
  const float scale = 0.08838834764831845F * kLog2e;  // log2(e) / sqrt(128)

  // Column `sub` of this wave is (token offset, head offset) within the kv
  // group. `token` must stride by kTokensPerWave per wave, not 1, so every
  // token of the block is covered exactly once without gaps or overlap.
  // The per-kv_head Q/output stride is kHeadsPerKv, NOT the WMMA tile
  // width (kWmmaGroup=8); using the tile width silently read/wrote the
  // wrong global head slot for every kv_head>=1.
  const std::uint32_t token =
      t0 + wave * kTokensPerWave + (kHeadMajor ? sub : sub / kHeadsPerKv);
  const std::uint32_t head =
      kHeadMajor ? blockIdx.x : (kv_head * kHeadsPerKv + sub % kHeadsPerKv);
  const bool live = token < n_tokens;
  const bool head_live = kHeadMajor || sub < kHeadsPerKv * kTokensPerWave;
  const std::uint32_t qpos = start + token;

  v16h q_frag[8];
  {
    const __half* qr =
        q + (static_cast<std::size_t>(live && head_live ? token : 0) * heads +
             (head_live ? head : 0)) *
                kWmmaHeadDim;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint4 lo = make_uint4(0, 0, 0, 0);
      uint4 hi = lo;
      if (live && head_live) {
        lo = *reinterpret_cast<const uint4*>(qr + ks * 16);
        hi = *reinterpret_cast<const uint4*>(qr + ks * 16 + 8);
      }
      __builtin_memcpy(&q_frag[ks], &lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&q_frag[ks]) + 16, &hi, 16);
    }
  }
  // v_perm selectors: low half-word from this lane's keys and high from the
  // partner's (lower lane half), or the reverse (upper lane half), for the
  // low (X = 0) and high (X = 1) half-word of a packed pair.
  std::uint32_t perm_sel[2];
#pragma unroll
  for (int x = 0; x < 2; ++x) {
    const std::uint32_t own_pair = (2 * x) | ((2 * x + 1) << 8);
    const std::uint32_t partner_pair = (4 + 2 * x) | ((5 + 2 * x) << 8);
    perm_sel[x] = half_id == 0 ? (own_pair | (partner_pair << 16))
                               : (partner_pair | (own_pair << 16));
  }

  float run_max = kNegInf;
  // The sink counts once; the two lane halves each sum their own keys.
  float run_sum = 0.0F;
  v8f o_acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    o_acc[t] = v8f{};

  const std::uint32_t last_token = min(t0 + kBlockTokens, n_tokens) - 1;
  const std::uint32_t pos_max = start + last_token;
  const std::uint32_t pos_min = start + t0;
  const std::uint32_t first_key =
      (window > 0 && pos_min >= window) ? pos_min - window + 1 : 0;

  // Key tiles to visit: a contiguous run, or (sparse) the sink blocks, the
  // best-scoring older blocks and the local window, each 64 keys.
  std::uint32_t n_tiles = (pos_max - first_key) / kWmmaKeys + 1;
  std::uint32_t list_count = 0;
  // blist holds 2 sink + up to top_blocks selected + up to kSparseLocal+1
  // local entries; cap top_blocks so that sum can never exceed kSparseList,
  // regardless of what LAGUNA_SPARSE_TOPK was set to on the host.
  const std::uint32_t capped_top_blocks =
      min(top_blocks, kSparseList - kSparseSink - (kSparseLocal + 1));
  const bool sparse = kmm != nullptr && window == 0;
  // Set only once selection actually prunes something (the cand_count <=
  // top_blocks case below is dense attention in every way that matters -
  // it must NOT go through blist, which was never sized for the full
  // candidate range and silently corrupted scan_tmp/the K/V tile smem
  // whenever it was asked to).
  bool use_list = false;
  if (sparse) {
    const std::uint32_t local_last = pos_max / kSparseBlock;
    const std::uint32_t pmin_block = pos_min / kSparseBlock;
    const std::uint32_t local_first =
        pmin_block >= kSparseLocal ? pmin_block - kSparseLocal : 0;
    // `scores` below reuses the K/V tile's shared memory (nothing else
    // needs it until the tile-loading loop starts, after selection is
    // done) as scratch for one std::uint32_t per candidate block. Below
    // kSparseMaxCandidates candidates (about 305k tokens of context with
    // the current kSparseSink/kSparseLocal/kKBytes+kVBytes sizes) every
    // candidate fits; past that, writing scores[b] for b beyond the
    // buffer's capacity would silently corrupt `blist`/`scan_tmp` (also
    // __shared__, laid out right after `smem`), not just degrade the
    // approximation - so cand_first is pulled forward to keep only the
    // most recent kSparseMaxCandidates candidates instead, which can
    // never overflow regardless of context length. Past that depth, the
    // dropped oldest candidates (between the sink and the new cand_first)
    // are simply not attended at all - a wider approximation gap than
    // normal, but safe, and still far beyond the ~256k context this
    // model has actually been run at.
    constexpr std::uint32_t kSparseMaxCandidates =
        (kKBytes + kVBytes) / sizeof(std::uint32_t);
    const std::uint32_t cand_end = local_first;
    const std::uint32_t cand_first =
        cand_end > kSparseSink + kSparseMaxCandidates
            ? cand_end - kSparseMaxCandidates
            : kSparseSink;
    const std::uint32_t cand_count =
        cand_end > cand_first ? cand_end - cand_first : 0;
    auto* scores = reinterpret_cast<std::uint32_t*>(smem);
    if (cand_count > capped_top_blocks) {
      use_list = true;
      for (std::uint32_t b = tid; b < cand_count; b += kWmmaThreads)
        scores[b] = 0;
      __syncthreads();
      // Quest bound per block and query: q+ . kmax + q- . kmin, as two WMMA
      // chains with the pooled rows as the A operand. Every wave scores
      // EVERY candidate tile (not strided by wave) and atomicMax-combines
      // into one shared score per block: a block's score must be the max
      // Quest bound over every live (token, head) column in this CUDA
      // block, not just the one column the striding happened to assign to
      // a given wave - the original `t = wave; t += kWmmaWaves` striding
      // let each wave score a DIFFERENT, disjoint subset of candidates
      // using only its own (2 tokens x 6 heads) query, so a block's final
      // "score" came from whichever one wave happened to touch it, not a
      // real comparison across the whole tile - for decode (n=1, only wave
      // 0's tokens live) this left 7 of 8 waves' candidate tiles scored
      // from an all-zero query, at a near-guaranteed tie, essentially
      // random eviction. This is ~kWmmaWaves(8)x more scoring work; get it
      // correct before trying to claw that back.
      const v16h zero16 = v16h{};
      for (std::uint32_t t = 0; t * 16 < cand_count; ++t) {
        std::uint32_t row = cand_first + t * 16 + sub;
        if (row >= cand_end)
          row = cand_end - 1;
        const __half* base = kmm + (std::size_t{kv_head} * nblk + row) * 256;
        v8f acc = v8f{};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const v16h a_max = LoadFragGlobal(base + ks * 16);
          const v16h a_min = LoadFragGlobal(base + 128 + ks * 16);
          // The AMDGPU elementwise builtins are deprecated but still the
          // only spelling that maps to the v_mov_b32_dpp sequence the
          // matrix core needs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-builtins"
          acc = Wmma(a_max, __builtin_elementwise_max(q_frag[ks], zero16), acc);
          acc = Wmma(a_min, __builtin_elementwise_min(q_frag[ks], zero16), acc);
#pragma clang diagnostic pop
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const std::uint32_t blk = cand_first + t * 16 + 2 * i + half_id;
          // head_live excludes the zero-padded lanes (sub >= kHeadsPerKv *
          // kTokensPerWave) that would otherwise floor every block's score
          // at +0.0 from a zero query, producing mass ties.
          if (live && head_live && blk < cand_end) {
            const std::uint32_t bits = __float_as_uint(acc[i]);
            const std::uint32_t key =
                bits ^ ((bits >> 31) != 0 ? 0xFFFFFFFFU : 0x80000000U);
            atomicMax(scores + (blk - cand_first), key);
          }
        }
      }
      __syncthreads();
      // Largest threshold with at least capped_top_blocks scores at or
      // above it.
      std::uint32_t thr = 0;
      for (int bit = 31; bit >= 0; --bit) {
        const std::uint32_t trial = thr | (1U << bit);
        std::uint32_t cnt = 0;
        for (std::uint32_t b = tid; b < cand_count; b += kWmmaThreads)
          cnt += scores[b] >= trial ? 1U : 0U;
        for (int off = 16; off > 0; off >>= 1)
          cnt += __shfl_xor(cnt, off);
        if (lane == 0)
          scan_tmp[wave] = cnt;
        __syncthreads();
        std::uint32_t total = 0;
        for (int w = 0; w < kWmmaWaves; ++w)
          total += scan_tmp[w];
        __syncthreads();
        if (total >= capped_top_blocks)
          thr = trial;
      }
      // Ordered compaction: scores above the threshold, then ties by index.
      const std::uint32_t per = (cand_count + kWmmaThreads - 1) / kWmmaThreads;
      const std::uint32_t b0 = tid * per;
      const std::uint32_t b1 = min(b0 + per, cand_count);
      std::uint32_t gt = 0;
      std::uint32_t eq = 0;
      for (std::uint32_t b = b0; b < b1; ++b) {
        gt += scores[b] > thr ? 1U : 0U;
        eq += scores[b] == thr ? 1U : 0U;
      }
      auto block_scan = [&](std::uint32_t value, std::uint32_t* total) {
        std::uint32_t inc = value;
        for (int off = 1; off < 32; off <<= 1) {
          const std::uint32_t up = __shfl_up(inc, off);
          if (lane >= static_cast<std::uint32_t>(off))
            inc += up;
        }
        if (lane == 31)
          scan_tmp[wave] = inc;
        __syncthreads();
        std::uint32_t wave_off = 0;
        std::uint32_t sum = 0;
        for (int w = 0; w < kWmmaWaves; ++w) {
          if (w < static_cast<int>(wave))
            wave_off += scan_tmp[w];
          sum += scan_tmp[w];
        }
        __syncthreads();
        *total = sum;
        return wave_off + inc - value;
      };
      std::uint32_t total_gt = 0;
      std::uint32_t total_eq = 0;
      [[maybe_unused]] const std::uint32_t gt_off = block_scan(gt, &total_gt);
      const std::uint32_t eq_off = block_scan(eq, &total_eq);
      const std::uint32_t eq_take =
          capped_top_blocks > total_gt ? capped_top_blocks - total_gt : 0;
      const std::uint32_t my_eq =
          eq_off < eq_take ? min(eq, eq_take - eq_off) : 0;
      std::uint32_t sel_total = 0;
      const std::uint32_t sel_off = block_scan(gt + my_eq, &sel_total);
      // Sinks, selected blocks in ascending order, then the local window.
      for (std::uint32_t b = tid; b < kSparseSink; b += kWmmaThreads)
        blist[b] = b;
      std::uint32_t out_at = kSparseSink + sel_off;
      std::uint32_t eq_seen = 0;
      for (std::uint32_t b = b0; b < b1; ++b) {
        const std::uint32_t sc = scores[b];
        bool take = sc > thr;
        if (!take && sc == thr && eq_seen < my_eq) {
          take = true;
          ++eq_seen;
        }
        if (take)
          blist[out_at++] = cand_first + b;
      }
      const std::uint32_t local_base = kSparseSink + sel_total;
      for (std::uint32_t b = local_first + tid; b <= local_last;
           b += kWmmaThreads)
        blist[local_base + (b - local_first)] = b;
      list_count = local_base + (local_last - local_first + 1);
      n_tiles = list_count * (kSparseBlock / kWmmaKeys);
    }
    __syncthreads();
  }
  const auto tile_key = [&](std::uint32_t j) {
    if (use_list) {
      return blist[j / (kSparseBlock / kWmmaKeys)] * kSparseBlock +
             (j % (kSparseBlock / kWmmaKeys)) * kWmmaKeys;
    } else {
      return first_key + j * kWmmaKeys;
    }
  };

  constexpr int kLoads = kWmmaKeys * 16 / kWmmaThreads;
  uint4 kpre[kLoads];
  uint4 vpre[kLoads];
  // Lanes run along keys: the V^T stores of a wave then hit consecutive words.
  const auto fetch = [&](std::uint32_t kt) {
#pragma unroll
    for (int u = 0; u < kLoads; ++u) {
      const std::uint32_t idx = tid + u * kWmmaThreads;
      const std::uint32_t key = idx % kWmmaKeys;
      const std::uint32_t c = idx / kWmmaKeys;
      kpre[u] = make_uint4(0, 0, 0, 0);
      vpre[u] = make_uint4(0, 0, 0, 0);
      if (kt + key <= pos_max) {
        // k_cache/v_cache are ring buffers for SWA layers (ring != 0):
        // StoreKvKernel writes row = absolute_position % ring, so reads
        // must map the same absolute position back to that physical row -
        // using the absolute position directly reads far past the
        // buffer's actual allocated extent once position exceeds ring,
        // which only happens beyond the sliding window's own capacity
        // (unexercised below ~ring tokens of context, hence invisible
        // until deep-context testing).
        const std::uint32_t abs_row = kt + key;
        const std::uint32_t row = ring != 0 ? abs_row % ring : abs_row;
        if (kQ8) {
          // Reconstruct the eight codes into halves on the way in. The LDS
          // tile and the WMMA path below are unchanged: only the global
          // read differs.
          const std::size_t element = kv_head * kWmmaHeadDim + c * 8;
          const std::size_t block = row * blocks_per_row + element / 32;
          const std::uint32_t offset = static_cast<std::uint32_t>(element % 32);
          kpre[u] = detail::DequantizeQ8Group(k_cache_q8 + block, offset);
          vpre[u] = detail::DequantizeQ8Group(v_cache_q8 + block, offset);
        } else {
          const std::size_t src = static_cast<std::size_t>(row) * kv_row +
                                  kv_head * kWmmaHeadDim + c * 8;
          kpre[u] = *reinterpret_cast<const uint4*>(k_cache_f16 + src);
          vpre[u] = *reinterpret_cast<const uint4*>(v_cache_f16 + src);
        }
      }
    }
  };
  const auto stage = [&]() {
    const bool odd = (lane & 1U) != 0;
#pragma unroll
    for (int u = 0; u < kLoads; ++u) {
      const std::uint32_t idx = tid + u * kWmmaThreads;
      const std::uint32_t key = idx % kWmmaKeys;
      const std::uint32_t c = idx / kWmmaKeys;
      *reinterpret_cast<uint4*>(k_s + key * kWmmaKStride + c * 8) = kpre[u];
      const std::uint32_t words[4] = {vpre[u].x, vpre[u].y, vpre[u].z,
                                      vpre[u].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // Dims 2j and 2j + 1 of this key; the lane pair swaps halves so each
        // lane stores one 32-bit word holding two neighbouring keys.
        const std::uint32_t mine = words[j];
        const std::uint32_t other = __shfl_xor(mine, 1);
        const std::uint32_t lo_dim = odd ? (mine >> 16) : (mine & 0xffffU);
        const std::uint32_t lo_other = odd ? (other >> 16) : (other & 0xffffU);
        const std::uint32_t dim = c * 8 + 2 * j + (odd ? 1U : 0U);
        const std::uint32_t pair =
            odd ? (lo_other | (lo_dim << 16)) : (lo_dim | (lo_other << 16));
        *reinterpret_cast<std::uint32_t*>(v_t + dim * kWmmaVtStride +
                                          (key & ~1U)) = pair;
      }
    }
  };
  if (split < n_tiles)
    fetch(tile_key(split));
  for (std::uint32_t j = split; j < n_tiles; j += splits) {
    const std::uint32_t kt = tile_key(j);
    stage();
    __syncthreads();
    const std::uint32_t jn = j + splits;
    if (jn < n_tiles)
      fetch(tile_key(jn));

    // S^T blocks: rows are keys, columns are this wave's queries.
    v8f s_acc[kNb];
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      s_acc[nb] = v8f{};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const v16h k_frag =
            LoadFrag(k_s + (nb * 16 + sub) * kWmmaKStride + ks * 16);
        s_acc[nb] = Wmma(k_frag, q_frag[ks], s_acc[nb]);
      }
    }

    float val[kNb][8];
    float tile_max = kNegInf;
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t key = kt + nb * 16 + 2 * i + half_id;
        const bool in_window =
            window == 0 || qpos < window || key + window > qpos;
        const bool valid = live && key <= qpos && in_window;
        val[nb][i] = valid ? s_acc[nb][i] * scale : kNegInf;
        tile_max = fmaxf(tile_max, val[nb][i]);
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
    const float m_new = fmaxf(run_max, tile_max);
    // A tile whose keys all fall outside the window or past the query leaves
    // every val at kNegInf. run_max is the same sentinel until the first real
    // key, and exp2(kNegInf - kNegInf) is exp2(0) = 1, so that tile would
    // enter the sum with weight one and a full row of V. It is a phantom
    // contribution of up to one key per block, and it only stays invisible
    // because the real weights are large. Guard both the rescale and each
    // key weight on having a finite score.
    const float alpha =
        run_max > kNegInf ? __builtin_amdgcn_exp2f(run_max - m_new) : 1.0F;
    float psum = 0.0F;
    v16h p_frag[kNb];
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      std::uint32_t own[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float p0 = val[nb][2 * m] > kNegInf
                             ? __builtin_amdgcn_exp2f(val[nb][2 * m] - m_new)
                             : 0.0F;
        const float p1 =
            val[nb][2 * m + 1] > kNegInf
                ? __builtin_amdgcn_exp2f(val[nb][2 * m + 1] - m_new)
                : 0.0F;
        psum += p0 + p1;
        const __half2 h2 = __floats2half2_rn(p0, p1);
        own[m] = *reinterpret_cast<const std::uint32_t*>(&h2);
      }
      std::uint32_t partner[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        partner[m] = static_cast<std::uint32_t>(
            __shfl_xor(static_cast<int>(own[m]), 16));
      }
      // Keys 2i come from the lower lane half, 2i + 1 from the upper one.
      std::uint32_t dw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dw[i] =
            __builtin_amdgcn_perm(partner[i / 2], own[i / 2], perm_sel[i & 1]);
      }
      __builtin_memcpy(&p_frag[nb], dw, 32);
    }
    run_sum = run_sum * alpha + psum;
    run_max = m_new;
    // The running maximum rarely moves once a few tiles are in: skip the
    // rescale when no lane of the wave changed it.
    if (__builtin_amdgcn_ballot_w32(alpha != 1.0F) != 0) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
        o_acc[t] *= alpha;
    }

#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const v16h v_frag =
            LoadFrag(v_t + (t * 16 + sub) * kWmmaVtStride + nb * 16);
        o_acc[t] = Wmma(v_frag, p_frag[nb], o_acc[t]);
      }
    }
    __syncthreads();
  }

  if (!live)
    return;
  const float total = run_sum + __shfl_xor(run_sum, 16);
  if (partials != nullptr) {
    // Split path: store the unnormalized partial state, merged (and gated)
    // by AttentionMergeKernel. run_max is in log2 units.
    if (!head_live)
      return;
    float* dst =
        partials +
        ((static_cast<std::size_t>(token) * heads + head) * splits + split) *
            (kWmmaHeadDim + 2);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dst[t * 16 + 2 * i + half_id] = o_acc[t][i];
    }
    const float m_final = fmaxf(run_max, __shfl_xor(run_max, 16));
    if (half_id == 0) {
      dst[kWmmaHeadDim] = m_final;
      dst[kWmmaHeadDim + 1] = total;
    }
    return;
  }
  // Scalar's AttentionKernel multiplies by softplus(gate[token][head]) at
  // the very end (log1pf(expf(g)), guarded for large g) -- `sinks` here is
  // that same per-token-per-head gate buffer (passed as `gate.get()` by the
  // caller), not an actual attention sink; this kernel used to ignore it
  // entirely, which was the real cause of every WMMA-vs-scalar mismatch.
  const float g =
      head_live ? sinks[static_cast<std::size_t>(token) * heads + head] : 0.0F;
  const float softplus = g > 20.0F ? g : log1pf(expf(g));
  const float inv = softplus / total;
  float* dst =
      out + (static_cast<std::size_t>(token) * heads + head) * kWmmaHeadDim;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (live && head_live)
        dst[t * 16 + 2 * i + half_id] = o_acc[t][i] * inv;
  }
}

namespace {

// One block per (new 64-key block, kv_head); one thread per channel. k_cache
// is the full-attention layer's contiguous (ring=0) cache, row-major
// [position][kv_head][head_dim]. Writes pooled[(kv_head*nblk+block)*256]:
// 128 half-words of per-channel max, then 128 of per-channel min - the exact
// layout AttentionWmmaKernelLaguna's sparse Quest bound reads.
__global__ void UpdatePooledKeysLagunaKernel(
    const __half* __restrict__ k_cache, __half* __restrict__ pooled,
    std::uint32_t from_block, std::uint32_t end_pos, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t nblk) {
  const std::uint32_t block = from_block + blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c = threadIdx.x;
  const std::uint32_t row0 = block * kSparseBlock;
  const std::uint32_t row1 = min(row0 + kSparseBlock, end_pos);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * head_dim;
  float v_max = -3.0e38F;
  float v_min = 3.0e38F;
  for (std::uint32_t r = row0; r < row1; ++r) {
    const float v = __half2float(k_cache[r * kv_row + kv_head * head_dim + c]);
    v_max = fmaxf(v_max, v);
    v_min = fminf(v_min, v);
  }
  __half* dst = pooled + (std::size_t{kv_head} * nblk + block) * 256;
  dst[c] = __float2half(v_max);
  dst[128 + c] = __float2half(v_min);
}

}  // namespace

// The q8_0 twin of the pooled-key kernel above. The pooled bound has to
// match what the attention kernel reads, and the attention kernel reads
// reconstructed values, so each element is dequantized here too.
__global__ void UpdatePooledKeysQ8LagunaKernel(
    const detail::Q8KvBlock* __restrict__ k_cache, __half* __restrict__ pooled,
    std::uint32_t from_block, std::uint32_t end_pos, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t nblk) {
  const std::uint32_t block = from_block + blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c = threadIdx.x;
  const std::uint32_t row0 = block * kSparseBlock;
  const std::uint32_t row1 = min(row0 + kSparseBlock, end_pos);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::size_t blocks_per_row = kv_row / 32;
  const std::size_t element = kv_head * head_dim + c;
  const std::size_t block_in_row = element / 32;
  const std::uint32_t offset = static_cast<std::uint32_t>(element % 32);
  float v_max = -3.0e38F;
  float v_min = 3.0e38F;
  for (std::uint32_t r = row0; r < row1; ++r) {
    const auto& block_data =
        k_cache[static_cast<std::size_t>(r) * blocks_per_row + block_in_row];
    const float scale = __half2float(block_data.scale);
    const float v = static_cast<float>(block_data.values[offset]) * scale;
    v_max = fmaxf(v_max, v);
    v_min = fminf(v_min, v);
  }
  __half* dst = pooled + (std::size_t{kv_head} * nblk + block) * 256;
  dst[c] = __float2half(v_max);
  dst[128 + c] = __float2half(v_min);
}

void UpdatePooledKeysLaguna(const void* k_cache, __half* pooled_keys,
                            std::uint32_t from_pos, std::uint32_t end_pos,
                            std::uint32_t kv_heads, std::uint32_t head_dim,
                            std::uint32_t nblk, hipStream_t stream,
                            KvCacheType kv_type) {
  if (end_pos == 0)
    return;
  const std::uint32_t from_block = from_pos / kSparseBlock;
  const std::uint32_t to_block = (end_pos - 1) / kSparseBlock;
  if (to_block < from_block)
    return;
  const std::uint32_t n_blocks = to_block - from_block + 1;
  if (kv_type == KvCacheType::kQ8_0) {
    UpdatePooledKeysQ8LagunaKernel<<<dim3(n_blocks, kv_heads), head_dim, 0,
                                     stream>>>(
        reinterpret_cast<const detail::Q8KvBlock*>(k_cache), pooled_keys,
        from_block, end_pos, kv_heads, head_dim, nblk);
    return;
  }
  UpdatePooledKeysLagunaKernel<<<dim3(n_blocks, kv_heads), head_dim, 0,
                                 stream>>>(
      reinterpret_cast<const __half*>(k_cache), pooled_keys, from_block,
      end_pos, kv_heads, head_dim, nblk);
}

// Head-major attention tiling: 16 query tokens of one head per wave instead of
// kTokensPerWave tokens x kHeadsPerKv heads per wave. Off by default until it
// is verified against the packed layout; set LAGUNA_ATTN_HEADMAJOR=1 to select
// it, so one build measures both arms.
static bool HeadMajorAttentionEnabled() {
  static const bool value = [] {
    const char* const v = std::getenv("LAGUNA_ATTN_HEADMAJOR");
    return v != nullptr && *v != '0';
  }();
  return value;
}

bool AttentionWmma(const __half* q, const void* k_cache, const void* v_cache,
                   const float* gate, float* out,
                   const std::uint32_t* start_pos, std::uint32_t heads,
                   std::uint32_t kv_heads, std::uint32_t head_dim,
                   std::uint32_t window, std::uint32_t ring,
                   std::uint32_t n_tokens, float* partials,
                   std::uint32_t splits, hipStream_t stream,
                   const __half* pooled_keys, std::uint32_t nblk,
                   std::uint32_t top_blocks, KvCacheType kv_type) {
  if (head_dim != kWmmaHeadDim)
    return false;
  // The kernel's `head_live` mask already handles any ratio up to
  // kWmmaGroup (e.g. Laguna's 48/8=6 heads-per-kv); the old `!=` here
  // rejected every real call (6 != 8) and silently left `out` untouched,
  // so callers that ignore the return value got stale data from whatever
  // the previous layer wrote into the same scratch buffer. That was the
  // actual cause of the "WMMA multi-token mismatch" seen across several
  // sessions, not a stride/layout bug in the kernel itself.
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0)
    return false;
  const std::uint32_t heads_per_kv = heads / kv_heads;
  if (heads_per_kv < 1 || heads_per_kv > kWmmaColumns)
    return false;
  const std::uint32_t split_count = partials != nullptr ? splits : 1;
  // Head-major only pays for a wide prefill: with one live column per block at
  // n=1 it would do `heads` times the work of the packed layout, and decode is
  // where that would show. Narrow batches keep the packed packing.
  const bool head_major = HeadMajorAttentionEnabled() && n_tokens >= 256;
  const auto launch = [&](auto tag, auto major, bool q8) {
    constexpr int kHeadsPerKv = decltype(tag)::value;
    constexpr bool kMajor = decltype(major)::value;
    constexpr int kTokensPerWave =
        kMajor ? kWmmaColumns : kWmmaColumns / kHeadsPerKv;
    constexpr int kBlockTokens = kWmmaWaves * kTokensPerWave;
    const dim3 grid(kMajor ? heads : kv_heads,
                    (n_tokens + kBlockTokens - 1) / kBlockTokens, split_count);
    if (q8) {
      AttentionWmmaKernelLaguna<kHeadsPerKv, true, kMajor>
          <<<grid, kWmmaThreads, 0, stream>>>(
              q, k_cache, v_cache, gate, out, n_tokens, start_pos, heads,
              kv_heads, window, ring, pooled_keys, nblk, top_blocks, partials,
              split_count);
    } else {
      AttentionWmmaKernelLaguna<kHeadsPerKv, false, kMajor>
          <<<grid, kWmmaThreads, 0, stream>>>(
              q, k_cache, v_cache, gate, out, n_tokens, start_pos, heads,
              kv_heads, window, ring, pooled_keys, nblk, top_blocks, partials,
              split_count);
    }
  };
  using std::integral_constant;
  const bool q8 = kv_type == KvCacheType::kQ8_0;
  const auto packed = integral_constant<bool, false>{};
  const auto major = integral_constant<bool, true>{};
  switch (heads_per_kv) {
    case 6:
      if (head_major) {
        launch(integral_constant<int, 6>{}, major, q8);
      } else {
        launch(integral_constant<int, 6>{}, packed, q8);
      }
      break;
    case 9:
      if (head_major) {
        launch(integral_constant<int, 9>{}, major, q8);
      } else {
        launch(integral_constant<int, 9>{}, packed, q8);
      }
      break;
    default:
      return false;
  }
  if (partials != nullptr && split_count > 1)
    AttentionMergeKernel<<<dim3(heads, n_tokens), kAttnBlock, 0, stream>>>(
        partials, gate, out, heads, head_dim, split_count);
  return true;
}

__global__ void CaptureTapKernel(float* dst, const float* x,
                                 std::uint32_t /*rows*/, std::uint32_t hidden,
                                 std::size_t stride, std::size_t tap_offset) {
  const std::uint32_t r = blockIdx.y;
  const float* src = x + static_cast<std::size_t>(r) * hidden;
  float* out = dst + r * stride + tap_offset;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
    out[i] = src[i];
}

void CaptureTap(float* dst, const float* x, std::uint32_t n_rows,
                std::uint32_t hidden, std::size_t stride,
                std::size_t tap_offset, hipStream_t stream) {
  if (n_rows == 0)
    return;
  // `hidden` (3072 for Laguna) exceeds the 1024-thread-per-block hardware
  // limit; the kernel body already strides by blockDim.x, so any bounded
  // block size works.
  constexpr std::uint32_t kThreads = 256;
  CaptureTapKernel<<<dim3(1, n_rows), kThreads, 0, stream>>>(
      dst, x, n_rows, hidden, stride, tap_offset);
}

}  // namespace gufo::models::laguna::gpu::rocm
