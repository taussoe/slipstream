#pragma once
// Small fused elementwise / reduction kernels for the Qwen3.8-Flash-Next decode step (research/08 §3).
// Shapes: R token rows (1..16), hidden D = 2560, streams S = 4, W = S*D = 10240.
// Residual stream h is fp32 [R][W] (HF keeps bf16; fp32 is strictly more accurate).
// GEMM inputs are f16 rows; GEMM outputs are fp32.
#include "kernels/mega.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>

#include "kernels/pdl.cuh"
#include "kernels/row_sample.h"

namespace ve::ops {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// block-wide sum, deterministic (fixed tree), blockDim multiple of 32, <= 1024
__device__ __forceinline__ float block_sum(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < nw; i++) r += sh[i];
  return r;
}
// block_sum for a 128-thread body (a whole 128-thread block, or one half of a 256-thread megakernel block): same
// summation order as block_sum with blockDim.x == 128
__device__ __forceinline__ float block_sum128(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = (threadIdx.x & 127) >> 5;
  v = warp_sum(v);
  mega::sync128();
  if (lane == 0) sh[w] = v;
  mega::sync128();
  float r = 0.f;
  for (int i = 0; i < 4; i++) r += sh[i];
  return r;
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + __expf(-x)); }

// ---- embedding: h[r][s*D + d] = embed[tok[r]][d] for all 4 streams ----
static __device__ __forceinline__ void embed_rows_body(const uint3 blockIdx, const dim3 gridDim, const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, float* __restrict__ h,
                           int D, int S) {
  const int r = blockIdx.x;
  const __nv_bfloat16* row = E + (size_t)tok[r] * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __bfloat162float(row[d]);
    for (int s = 0; s < S; s++) h[(size_t)r * D * S + s * D + d] = v;
  }
}
static __global__ void embed_rows(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, float* __restrict__ h,
                           int D, int S) {
  embed_rows_body(blockIdx, gridDim, E, tok, h, D, S);
}

// ---- grouped RMSNorm with (1+w): out16[r][c] = f16(x * rsqrt(mean_group(x^2)+eps) * (1+w[c])) ----
// grid (R, groups), block 256
static __global__ void group_rmsnorm_f16(const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ out,
                                  int W, int G, float eps) {
  pdl_trigger();
  __shared__ float sh[32];
  const int r = blockIdx.x, g = blockIdx.y;
  const float* xr = x + (size_t)r * W + g * G;
  float ss = 0.f;
  for (int i = threadIdx.x; i < G; i += blockDim.x) ss += xr[i] * xr[i];
  const float inv = rsqrtf(block_sum(ss, sh) / G + eps);
  for (int i = threadIdx.x; i < G; i += blockDim.x)
    out[(size_t)r * W + g * G + i] = __float2half(xr[i] * inv * (1.f + w[g * G + i]));
}

// ---- GR (split-K): m16[r][j] = f16(silu(sum_kb partial[kb][r][j] / 4)), j < Nd; partial rows have stride ld ----
// gate (optional, the gate half of gr_mix): gate[r][s] = 2*sigmoid(sum_kb partial[kb][r][Nd + s] / 4), s < S
static __global__ void gr_down_act(const float* __restrict__ partial, int kblocks, int R, int ld, int Nd, __half* __restrict__ out,
                            float* __restrict__ gate = nullptr, int S = 0) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Nd * R) return;
  const int r = i / Nd, j = i % Nd;
  float acc = 0.f;
  for (int kb = 0; kb < kblocks; kb++) acc += partial[((size_t)kb * R + r) * ld + j];
  out[i] = __float2half(siluf(acc * 0.25f));
  if (gate && j < S) {
    float v = 0.f;
    for (int kb = 0; kb < kblocks; kb++) v += partial[((size_t)kb * R + r) * ld + Nd + j];
    gate[r * S + j] = 2.f * sigmoidf(v * 0.25f);
  }
}

// ---- GR: m16 = f16(silu(down/4)) ; down is fp32 [R][N] with row stride ld ----
static __global__ void silu_div4_f16(const float* __restrict__ in, __half* __restrict__ out, int N, int R) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N * R) out[i] = __float2half(siluf(in[i] * 0.25f));
}

// ---- GR read: x16[r][d] = f16(1/4 sum_s sigmoid(G[r][s*D+d]) * hn[r][s*D+d]);
//      gate[r][s] = 2*sigmoid(inj[r][s]/4)  (inj rows have stride inj_ld, first S entries used) ----
// inject logits: sum over kblocks of partial[kb][r][inj_off + s] (rows of stride inj_ld)
static __global__ void gr_mix(const float* __restrict__ G, const __half* __restrict__ hn, const float* __restrict__ inj,
                       int inj_ld, int inj_off, int kblocks, int R, __half* __restrict__ x16, float* __restrict__ gate,
                       int D, int S) {
  pdl_trigger();
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < D) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) {
      const size_t c = (size_t)r * D * S + s * D + d;
      acc += sigmoidf(G[c]) * __half2float(hn[c]);
    }
    x16[(size_t)r * D + d] = __float2half(acc * 0.25f);
  }
  if (gate && blockIdx.x == 0 && threadIdx.x < S) {
    float v = 0.f;
    for (int kb = 0; kb < kblocks; kb++) v += inj[((size_t)kb * R + r) * inj_ld + inj_off + threadIdx.x];
    gate[r * S + threadIdx.x] = 2.f * sigmoidf(v * 0.25f);
  }
}

// ---- GR write: h[r][s*D+d] += gate[r][s] * y[r][d] ----
static __global__ void gr_write(float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ y, int D, int S) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const float v = y[(size_t)r * D + d];
  for (int s = 0; s < S; s++) h[(size_t)r * D * S + s * D + d] += gate[r * S + s] * v;
}

// ---- bf16 GEMV for small R (router, PLE projections): y[r][n] = sum_k W[n][k] x[r][k] (x f16) ----
// one warp per output row n, all R rows at once. grid ceil(N/8), block 256
template <int R>
static __global__ void bf16_gemv(const __nv_bfloat16* __restrict__ Wt, const __half* __restrict__ x, float* __restrict__ y,
                          int N, int K) {
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (n >= N) return;
  float acc[R] = {};
  const __nv_bfloat16* wr = Wt + (size_t)n * K;
  // the weight loads of 4 iterations issued together (one load latency per 4 instead of per iteration; the same
  // per-lane order of the sums)
  int k = lane * 8;
  for (; k + 768 < K; k += 1024) {
    uint4 wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wq[j] = __ldcs(reinterpret_cast<const uint4*>(wr + k + 256 * j));
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wq[j]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k + 256 * j);
        const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(w2[q]), b = __half22float2(x2[q]);
          acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
        }
      }
    }
  }
  for (; k < K; k += 256) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k);
      const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(w2[q]), b = __half22float2(x2[q]);
        acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) y[(size_t)r * N + n] = v;
  }
}

// ---- MoE router (decode): bf16_gemv<R> over the N expert rows plus one extra block computing the f32 shared-expert
// gate dot product per row with exactly dot_f32w's arithmetic (prefill keeps dot_f32w -> identical values).
// grid N/8 + 1, block 256
template <int R>
static __global__ void router_gemv(const __nv_bfloat16* __restrict__ Wt, const __half* __restrict__ x, float* __restrict__ y,
                            int N, int K, const float* __restrict__ sg_w, float* __restrict__ sg) {
  if (blockIdx.x == gridDim.x - 1) {
    __shared__ float sh[32];
    for (int r = 0; r < R; r++) {
      float acc = 0.f;
      for (int k = threadIdx.x; k < K; k += blockDim.x) acc += sg_w[k] * __half2float(x[(size_t)r * K + k]);
      const float v = block_sum(acc, sh);
      if (threadIdx.x == 0) sg[r] = v;
    }
    return;
  }
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (n >= N) return;
  float acc[R] = {};
  const __nv_bfloat16* wr = Wt + (size_t)n * K;
  // the weight loads of 4 iterations issued together (one load latency per 4 instead of per iteration; the same
  // per-lane order of the sums)
  int k = lane * 8;
  for (; k + 768 < K; k += 1024) {
    uint4 wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wq[j] = __ldcs(reinterpret_cast<const uint4*>(wr + k + 256 * j));
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wq[j]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k + 256 * j);
        const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(w2[q]), b = __half22float2(x2[q]);
          acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
        }
      }
    }
  }
  for (; k < K; k += 256) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k);
      const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float2 a = __bfloat1622float2(w2[h]), b = __half22float2(x2[h]);
        acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) y[(size_t)r * N + n] = v;
  }
}

// ---- bf16 GEMV for many rows: same per-row arithmetic as bf16_gemv<R> (lane k-mapping, fp32 FMA order, warp
// tree), but the 8 warps of a block (8 output rows n) share each activation chunk through shared memory, so
// activations are read once per 8 outputs instead of once per output. K % 256 == 0. grid ceil(N/8), block 256.
template <int R>
static __global__ void bf16_gemv_shared(const __nv_bfloat16* __restrict__ Wt, const __half* __restrict__ x, float* __restrict__ y,
                                 int N, int K) {
  __shared__ __align__(16) __half xs[R][256];
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  float acc[R] = {};
  const __nv_bfloat16* wr = Wt + (size_t)min(n, N - 1) * K;
  for (int k0 = 0; k0 < K; k0 += 256) {
    __syncthreads();
    for (int i = threadIdx.x; i < R * 32; i += blockDim.x) {   // R rows x 256 halves, 16 B per thread-iteration
      const int r = i / 32, c = (i % 32) * 8;
      *reinterpret_cast<uint4*>(&xs[r][c]) = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k0 + c);
    }
    __syncthreads();
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0 + lane * 8);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint4 xv = *reinterpret_cast<const uint4*>(&xs[r][lane * 8]);
      const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(w2[q]), b = __half22float2(x2[q]);
        acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
      }
    }
  }
  if (n >= N) return;
#pragma unroll
  for (int r = 0; r < R; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) y[(size_t)r * N + n] = v;
  }
}

// ---- f32 dot for tiny gates: y[r] = w . x16[r]  (shared_expert_gate) ; grid R, block 256 ----
static __global__ void dot_f32w(const float* __restrict__ w, const __half* __restrict__ x, float* __restrict__ y, int K) {
  __shared__ float sh[32];
  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) acc += w[k] * __half2float(x[(size_t)blockIdx.x * K + k]);
  const float v = block_sum(acc, sh);
  if (threadIdx.x == 0) y[blockIdx.x] = v;
}

// ---- router: softmax over E logits, top-K, renormalise; then build the expert union over R rows.
// Output: n_slots, slot_expert[slot], slot_w[slot][R] (0 where a row didn't pick the expert).
// The shared expert is appended as the last slot (index n_routed_slots) with weight sigmoid(sg[r]).
// Single block of 512 threads (E <= 512, R <= 16). Ties broken by lower expert id (stable). ----
// Also writes row_slot[r][k] (k = 0..K-1 in the row's own top-k rank order, k = K the shared slot), so the
// per-row reduction can sum in an order that does not depend on the other rows (batch invariance).
template <int R>
static __global__ void route_topk_union(const float* __restrict__ logits, const float* __restrict__ shared_gate_logit, int E,
                                 int K, int shared_expert_index, int* __restrict__ n_slots, int* __restrict__ slot_expert,
                                 float* __restrict__ slot_w, int* __restrict__ row_slot) {
  __shared__ float p[512];
  __shared__ int picked[R][16];
  __shared__ float pw[R][16];
  __shared__ float red[32];
  __shared__ int union_ids[R * 16 + 1];
  __shared__ int n_union;
  const int tid = threadIdx.x;
  for (int r = 0; r < R; r++) {
    const float v = tid < E ? logits[(size_t)r * E + tid] : -INFINITY;
    // max
    float m = warp_max(v);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, red[i]);
    const float e = tid < E ? __expf(v - m) : 0.f;
    const float z = block_sum(e, red);
    p[tid] = tid < E ? e / z : -1.f;
    __syncthreads();
    // top-K by K rounds of argmax (E=512, K=10: cheap)
    for (int k = 0; k < K; k++) {
      float best = p[tid]; int bi = tid;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
      }
      __shared__ float wb[16]; __shared__ int wi[16];
      if ((tid & 31) == 0) { wb[tid >> 5] = best; wi[tid >> 5] = bi; }
      __syncthreads();
      if (tid == 0) {
        float b = wb[0]; int bidx = wi[0];
        for (int i = 1; i < (int)(blockDim.x >> 5); i++)
          if (wb[i] > b || (wb[i] == b && wi[i] < bidx)) { b = wb[i]; bidx = wi[i]; }
        picked[r][k] = bidx; pw[r][k] = b; p[bidx] = -1.f;
      }
      __syncthreads();
    }
    if (tid == 0) {
      float s = 0.f;
      for (int k = 0; k < K; k++) s += pw[r][k];
      for (int k = 0; k < K; k++) pw[r][k] /= s;
    }
    __syncthreads();
  }
  if (tid == 0) {  // union in first-seen order (deterministic)
    int n = 0;
    for (int r = 0; r < R; r++)
      for (int k = 0; k < K; k++) {
        const int e = picked[r][k];
        bool seen = false;
        for (int i = 0; i < n; i++) seen |= union_ids[i] == e;
        if (!seen) union_ids[n++] = e;
      }
    union_ids[n] = shared_expert_index;
    n_union = n;
    *n_slots = n + 1;
  }
  __syncthreads();
  for (int i = tid; i <= n_union; i += blockDim.x) slot_expert[i] = union_ids[i];
  for (int i = tid; i < R * (K + 1); i += blockDim.x) {
    const int r = i / (K + 1), k = i % (K + 1);
    int slot = n_union;
    if (k < K)
      for (int u = 0; u < n_union; u++) if (union_ids[u] == picked[r][k]) slot = u;
    row_slot[i] = slot;
  }
  for (int i = tid; i < (n_union + 1) * R; i += blockDim.x) {
    const int slot = i / R, r = i % R;
    float w = 0.f;
    if (slot == n_union) w = sigmoidf(shared_gate_logit[r]);
    else
      for (int k = 0; k < K; k++) if (picked[r][k] == union_ids[slot]) w = pw[r][k];
    slot_w[i] = w;
  }
}

// ---- batch-invariant MoE reduction: y[r][d] = sum over the row's own K+1 slots in rank order ----
static __device__ __forceinline__ void reduce_row_slots_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ partial, const int* __restrict__ row_slot, float* __restrict__ y,
                                 int R, int Dm, int K1) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= Dm) return;
  float acc = 0.f;
  for (int k = 0; k < K1; k++) {
    const int s = row_slot[r * K1 + k];
    if (s >= 0) acc += partial[((size_t)s * R + r) * Dm + d];
  }
  y[(size_t)r * Dm + d] = acc;
}
static __global__ void reduce_row_slots(const float* __restrict__ partial, const int* __restrict__ row_slot, float* __restrict__ y,
                                 int R, int Dm, int K1) {
  reduce_row_slots_body(blockIdx, gridDim, partial, row_slot, y, R, Dm, K1);
}

// ---- deterministic slot reduction: y[i] = sum_s partial[s][i] in slot order (n_slots read on device) ----
static __global__ void reduce_slots(const float* __restrict__ partial, const int* __restrict__ n_slots, float* __restrict__ y,
                             int RN) {
  const int S = *n_slots;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < RN; i += gridDim.x * blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) acc += partial[(size_t)s * RN + i];
    y[i] = acc;
  }
}

// ---- f32 -> f16 rows ----
static __global__ void to_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}

// ---- greedy argmax over vocab per row (deterministic: lowest index on ties). grid R, block 1024 ----
static __global__ void argmax_rows(const float* __restrict__ logits, int V, int* __restrict__ out) {
  __shared__ float bv[32]; __shared__ int bi[32];
  const float* l = logits + (size_t)blockIdx.x * V;
  float best = -INFINITY; int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += blockDim.x)
    if (l[i] > best) { best = l[i]; idx = i; }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o); const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < (int)(blockDim.x >> 5); w++)
      if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
    out[blockIdx.x] = idx;
  }
}

// ---- seeded sampling: temperature -> top-k (k <= SAMPLE_K) -> top-p -> inverse CDF with
// u = Philox(seed, subsequence = absolute position). Every row depends only on its own logits and
// position, so a row sampled inside a speculative verify window gets exactly the token the serial
// decoder would sample; a draft token is accepted iff it equals that token. grid R, block 128.
constexpr int SAMPLE_K = 32;
static __global__ void sample_rows(const float* __restrict__ logits, int V, float temperature, int top_k, float top_p,
                            unsigned long long seed, const int* __restrict__ pos, int* __restrict__ out,
                            const RowSample* __restrict__ rs = nullptr, float min_p = 0.f) {
  constexpr int T = 128;
  if (rs) {
    const RowSample q = rs[blockIdx.x];
    temperature = q.temp; top_k = q.top_k; top_p = q.top_p; min_p = q.min_p; seed = q.seed;
    if (temperature <= 0.f) top_k = 1;   // greedy row: the top-1 candidate (ties -> lower id, as argmax_rows)
  }
  __shared__ float cv[T * SAMPLE_K];
  __shared__ int ci[T * SAMPLE_K];
  __shared__ int wi[T / 32];
  __shared__ float topv[SAMPLE_K];
  __shared__ int topi[SAMPLE_K];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int K = (top_k <= 0 || top_k > SAMPLE_K) ? SAMPLE_K : top_k;
  const float* l = logits + (size_t)r * V;
  // 1) per-thread top-K by insertion (strided scan; most elements fail the first comparison)
  float lv[SAMPLE_K]; int li[SAMPLE_K];
  for (int j = 0; j < SAMPLE_K; j++) { lv[j] = -INFINITY; li[j] = 0x7fffffff; }
  float thr = -INFINITY;   // == lv[K-1], kept in a register so the common case costs one compare
  for (int i = tid; i < V; i += T) {
    const float v = l[i];
    if (v > thr) {   // strict: on equal logits keep the lower index (seen first)
      int j = K - 1;
      while (j > 0 && v > lv[j - 1]) { lv[j] = lv[j - 1]; li[j] = li[j - 1]; j--; }
      lv[j] = v; li[j] = i;
      thr = lv[K - 1];
    }
  }
  for (int j = 0; j < SAMPLE_K; j++) { cv[tid * SAMPLE_K + j] = j < K ? lv[j] : -INFINITY; ci[tid * SAMPLE_K + j] = li[j]; }
  __syncthreads();
  // 2) block top-K by K rounds of argmax over the candidates (ties -> lower token id)
  for (int k = 0; k < K; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff, bslot = -1;
    for (int c = tid; c < T * SAMPLE_K; c += T)
      if (cv[c] > bv || (cv[c] == bv && ci[c] < bi)) { bv = cv[c]; bi = ci[c]; bslot = c; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int os = __shfl_xor_sync(0xffffffffu, bslot, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bslot = os; }
    }
    if ((tid & 31) == 0) wi[tid >> 5] = bslot;
    __syncthreads();
    if (tid == 0) {
      int best = 0;
      for (int w = 1; w < T / 32; w++) {
        const int a = wi[w], b = wi[best];
        if (a >= 0 && (b < 0 || cv[a] > cv[b] || (cv[a] == cv[b] && ci[a] < ci[b]))) best = w;
      }
      const int slot = wi[best];   // -1: no candidate left (masked logits)
      topv[k] = slot >= 0 ? cv[slot] : -INFINITY; topi[k] = slot >= 0 ? ci[slot] : 0x7fffffff;
      if (slot >= 0) cv[slot] = -INFINITY;
    }
    __syncthreads();
  }
  // 3) softmax over the K candidates at temperature, min-p + top-p cut, 4) inverse CDF
  if (tid == 0 && temperature <= 0.f) { out[r] = topi[0]; return; }
  if (tid == 0) {
    float p[SAMPLE_K];
    for (int k = 0; k < K; k++) p[k] = __expf((topv[k] - topv[0]) / temperature);
    int n_keep = K;
    if (min_p > 0.f) {
      for (int k = 1; k < K; k++) { if (p[k] < min_p) { n_keep = k; break; } }
    }
    float z = 0.f;
    for (int k = 0; k < n_keep; k++) z += p[k];
    int keep = n_keep; float cum = 0.f;
    for (int k = 0; k < n_keep; k++) { if (cum >= top_p * z) { keep = k; break; } cum += p[k]; }
    if (keep < 1) keep = 1;
    float zk = 0.f;
    for (int k = 0; k < keep; k++) zk += p[k];
    curandStatePhilox4_32_10_t st;
    curand_init(seed, (unsigned long long)pos[r], 0, &st);
    const float u = curand_uniform(&st) * zk;   // (0, zk]
    while (keep > 1 && p[keep - 1] == 0.f) keep--;   // masked (-inf) candidates have zero probability
    float acc = 0.f; int tok = topi[keep - 1];
    for (int k = 0; k < keep; k++) { acc += p[k]; if (u <= acc) { tok = topi[k]; break; } }
    out[r] = tok;
  }
}

// ---- perplexity: nll[r] = -log softmax(logits[r])[target[r]], top1[r] = argmax (lowest id on ties). grid R, block 1024
static __global__ void row_nll(const float* __restrict__ logits, int V, const int* __restrict__ target, float* __restrict__ nll,
                        int* __restrict__ top1) {
  __shared__ float red[32];
  __shared__ int redi[32];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const float* l = logits + (size_t)r * V;
  float m = -INFINITY; int mi = 0x7fffffff;
  for (int i = tid; i < V; i += blockDim.x) if (l[i] > m) { m = l[i]; mi = i; }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o); const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
  }
  if (lane == 0) { red[w] = m; redi[w] = mi; }
  __syncthreads();
  if (tid == 0) {
    for (int i = 1; i < (int)(blockDim.x >> 5); i++) if (red[i] > red[0] || (red[i] == red[0] && redi[i] < redi[0])) { red[0] = red[i]; redi[0] = redi[i]; }
  }
  __syncthreads();
  const float mx = red[0]; const int am = redi[0];
  __syncthreads();
  float z = 0.f;
  for (int i = tid; i < V; i += blockDim.x) z += expf(l[i] - mx);
  z = block_sum(z, red);
  if (tid == 0) { nll[r] = -(l[target[r]] - mx - logf(z)); top1[r] = am; }
}

// ---- tensor-parallel vocabulary: each rank holds a vocab slice of the logits. Every rank extracts its local
// top-K (value, global id) per row, the candidates are exchanged, and both ranks merge the same 2K list in rank
// order, so greedy and sampled picks are identical on both ranks.
// cand layout per row: K x {value, id-as-float-bits}. grid R, block 128
static __global__ void local_topk(const float* __restrict__ logits, int V, int vocab_off, int K, float* __restrict__ cand) {
  constexpr int T = 128;
  __shared__ float cv[T * SAMPLE_K];
  __shared__ int ci[T * SAMPLE_K];
  __shared__ int wi[T / 32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* l = logits + (size_t)r * V;
  float lv[SAMPLE_K]; int li[SAMPLE_K];
  for (int j = 0; j < SAMPLE_K; j++) { lv[j] = -INFINITY; li[j] = 0x7fffffff; }
  float thr = -INFINITY;
  for (int i = tid; i < V; i += T) {
    const float v = l[i];
    if (v > thr) {
      int j = K - 1;
      while (j > 0 && v > lv[j - 1]) { lv[j] = lv[j - 1]; li[j] = li[j - 1]; j--; }
      lv[j] = v; li[j] = i + vocab_off;
      thr = lv[K - 1];
    }
  }
  for (int j = 0; j < SAMPLE_K; j++) { cv[tid * SAMPLE_K + j] = j < K ? lv[j] : -INFINITY; ci[tid * SAMPLE_K + j] = li[j]; }
  __syncthreads();
  for (int k = 0; k < K; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff, bslot = -1;
    for (int c = tid; c < T * SAMPLE_K; c += T)
      if (cv[c] > bv || (cv[c] == bv && ci[c] < bi)) { bv = cv[c]; bi = ci[c]; bslot = c; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int os = __shfl_xor_sync(0xffffffffu, bslot, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bslot = os; }
    }
    if ((tid & 31) == 0) wi[tid >> 5] = bslot;
    __syncthreads();
    if (tid == 0) {
      int best = 0;
      for (int w = 1; w < T / 32; w++) {
        const int a = wi[w], b = wi[best];
        if (a >= 0 && (b < 0 || cv[a] > cv[b] || (cv[a] == cv[b] && ci[a] < ci[b]))) best = w;
      }
      const int slot = wi[best];   // -1: no candidate left (every logit of the slice is -inf, e.g. a grammar mask)
      cand[((size_t)r * K + k) * 2] = slot >= 0 ? cv[slot] : -INFINITY;
      cand[((size_t)r * K + k) * 2 + 1] = __int_as_float(slot >= 0 ? ci[slot] : 0x7fffffff);
      if (slot >= 0) cv[slot] = -INFINITY;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ unsigned topk_key(float f) {   // monotone: larger float -> larger key
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// ---- top-K candidates of logits rows by radix select (sampling / speculative sampling): cand[r][k] = (value, id as
// float bits), descending, ties -> lower id. Same output as ops::local_topk, ~50x faster for K = 32. grid R, block 1024
static __global__ void __launch_bounds__(1024) topk_rows(const float* __restrict__ logits, int V, int vocab_off, int K,
                                                  float* __restrict__ cand) {
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_k;
  __shared__ float cv[96];
  __shared__ int ci[96];
  __shared__ int n_gt, n_eq;
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* l = logits + (size_t)r * V;
  unsigned prefix = 0, mask = 0, k = K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) {
      const unsigned key = topk_key(l[i]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned cum = 0;
      int bin = 255;
      for (; bin > 0; bin--) {
        if (cum + hist[bin] >= k) break;
        cum += hist[bin];
      }
      s_prefix = prefix | ((unsigned)bin << shift);
      s_k = k - cum;
      n_gt = 0; n_eq = 0;
    }
    __syncthreads();
    prefix = s_prefix; k = s_k;
    mask |= 255u << shift;
  }
  // prefix = key of the K-th largest; keys > prefix: K - k of them; keys == prefix: take the k lowest ids
  for (int i = tid; i < V; i += 1024) {
    const float v = l[i];
    const unsigned key = topk_key(v);
    if (key > prefix) { const int s2 = atomicAdd(&n_gt, 1); if (s2 < 64) { cv[s2] = v; ci[s2] = i + vocab_off; } }
    else if (key == prefix) { const int s2 = atomicAdd(&n_eq, 1); if (s2 < 32) { cv[64 + s2] = v; ci[64 + s2] = i + vocab_off; } }
  }
  __syncthreads();
  if (tid == 0) {   // sort the (<= K) greater ones, then append the lowest-id equal ones
    const int ng = min(n_gt, 64), ne = min(n_eq, 32);
    for (int a = 1; a < ng; a++) {
      const float x = cv[a]; const int xi = ci[a]; int b = a;
      while (b > 0 && (cv[b - 1] < x || (cv[b - 1] == x && ci[b - 1] > xi))) { cv[b] = cv[b - 1]; ci[b] = ci[b - 1]; b--; }
      cv[b] = x; ci[b] = xi;
    }
    for (int a = 65; a < 64 + ne; a++) {
      const int xi = ci[a]; int b = a;
      while (b > 64 && ci[b - 1] > xi) { ci[b] = ci[b - 1]; b--; }
      ci[b] = xi;
    }
    float* o = cand + (size_t)r * K * 2;
    int w = 0;
    for (int a = 0; a < ng && w < K; a++, w++) { o[2 * w] = cv[a]; o[2 * w + 1] = __int_as_float(ci[a]); }
    for (int a = 0; a < ne && w < K; a++, w++) { o[2 * w] = cv[64]; o[2 * w + 1] = __int_as_float(ci[64 + a]); }
    for (; w < K; w++) { o[2 * w] = -INFINITY; o[2 * w + 1] = __int_as_float(0x7fffffff); }
  }
}


// draft vocabulary (a row subset of lm_head): candidate ids are subset indices -> token ids through map. grid 1+, block 256
static __global__ void map_cand_ids(float* __restrict__ cand, int n, const int* __restrict__ map) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int id = __float_as_int(cand[2 * i + 1]);
    if (id != 0x7fffffff) cand[2 * i + 1] = __int_as_float(map[id]);
  }
}
static __global__ void map_ids(int* __restrict__ ids, int n, const int* __restrict__ map) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) ids[i] = map[ids[i]];
}

// grammar-constrained decoding: logits[r][v] = -inf where token vocab_off + v is not allowed in row r's mask
// (bit (t & 31) of word t >> 5; rows with on[r] == 0 are unconstrained). grid R, block 256
static __global__ void mask_logits_rows(float* __restrict__ logits, int V, int vocab_off, const uint32_t* __restrict__ bits,
                                        int words, const char* __restrict__ on) {
  const int r = blockIdx.x;
  if (!on[r]) return;
  float* l = logits + (size_t)r * V;
  const uint32_t* b = bits + (size_t)r * words;
  for (int v = threadIdx.x; v < V; v += blockDim.x) {
    const int t = vocab_off + v;
    if (!((b[t >> 5] >> (t & 31)) & 1u)) l[v] = -INFINITY;
  }
}

// presence / frequency / repetition penalties (OpenAI presence / frequency; multiplicative repetition) on this rank's vocab slice: row r's history tokens
// tok[off[r] .. off[r + 1]) with their output counts cnt (0: a prompt-only token, for the repetition penalty);
// l = l > 0 ? l / rep : l * rep, then l -= freq * count + pres * (count > 0). prm[3 r ..]: pres, freq, rep. grid R
static __global__ void penalize_rows(float* __restrict__ logits, int V, int vocab_off, const int* __restrict__ tok,
                                     const float* __restrict__ cnt, const int* __restrict__ off, const float* __restrict__ prm) {
  const int r = blockIdx.x;
  const float pres = prm[3 * r], freq = prm[3 * r + 1], rep = prm[3 * r + 2];
  float* l = logits + (size_t)r * V;
  for (int i = off[r] + threadIdx.x; i < off[r + 1]; i += blockDim.x) {
    const int v = tok[i] - vocab_off;
    if (v < 0 || v >= V) continue;
    float x = l[v];
    const float c = cnt[i];
    if (rep != 1.f) x = x > 0.f ? x / rep : x * rep;
    x -= freq * c + (c > 0.f ? pres : 0.f);
    l[v] = x;
  }
}

// logprobs: out[r] = the logit of row r's picked token when this rank holds it (vocab slice), else -inf. grid 1
static __global__ void picked_logits(const float* __restrict__ logits, int V, int vocab_off, const int* __restrict__ picks,
                                     int R, float* __restrict__ out) {
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    const int v = picks[r] - vocab_off;
    out[r] = v >= 0 && v < V ? logits[(size_t)r * V + v] : -INFINITY;
  }
}

// top-K candidates of logits rows: the per-thread insertion kernel for K == 1 (argmax, ~20 us), radix select above
inline void launch_topk(const float* logits, int R, int V, int vocab_off, int K, float* cand, cudaStream_t st) {
  if (K == 1) local_topk<<<R, 128, 0, st>>>(logits, V, vocab_off, K, cand);
  else topk_rows<<<R, 1024, 0, st>>>(logits, V, vocab_off, K, cand);
}

// Fast 1024-thread radix-select FP32 sampler (drop-in replacement for ops::sample_rows, ~10-15x faster on large V).
static __global__ void __launch_bounds__(1024) sample_rows_radix(
    const float* __restrict__ logits, int V, float temperature, int top_k, float top_p,
    unsigned long long seed, const int* __restrict__ pos, int* __restrict__ out,
    const RowSample* __restrict__ rs = nullptr, float min_p = 0.f) {
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_k;
  __shared__ float cv[96];
  __shared__ int ci[96];
  __shared__ int n_gt, n_eq;
  const int r = blockIdx.x, tid = threadIdx.x;
  if (rs) {
    const RowSample q = rs[r];
    temperature = q.temp; top_k = q.top_k; top_p = q.top_p; min_p = q.min_p; seed = q.seed;
  }
  const float* l = logits + (size_t)r * V;
  if (temperature <= 0.f) {
    __shared__ float bv_s[32];
    __shared__ int bi_s[32];
    const int lane = tid & 31, warp = tid >> 5;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < V; i += 1024) {
      const float v = l[i];
      if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { bv_s[warp] = bv; bi_s[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
      bv = bv_s[lane]; bi = bi_s[lane];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) out[r] = bi;
    }
    return;
  }
  const int K = (top_k <= 0 || top_k > SAMPLE_K) ? SAMPLE_K : top_k;
  unsigned prefix = 0, mask = 0, k = (unsigned)K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) {
      const unsigned key = topk_key(l[i]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned cum = 0;
      int bin = 255;
      for (; bin > 0; bin--) {
        if (cum + hist[bin] >= k) break;
        cum += hist[bin];
      }
      s_prefix = prefix | ((unsigned)bin << shift);
      s_k = k - cum;
      n_gt = 0; n_eq = 0;
    }
    __syncthreads();
    prefix = s_prefix; k = s_k;
    mask |= 255u << shift;
  }
  for (int i = tid; i < V; i += 1024) {
    const float v = l[i];
    const unsigned key = topk_key(v);
    if (key > prefix) { const int s2 = atomicAdd(&n_gt, 1); if (s2 < 64) { cv[s2] = v; ci[s2] = i; } }
    else if (key == prefix) { const int s2 = atomicAdd(&n_eq, 1); if (s2 < 32) { cv[64 + s2] = v; ci[64 + s2] = i; } }
  }
  __syncthreads();
  if (tid == 0) {
    const int ng = min(n_gt, 64), ne = min(n_eq, 32);
    for (int a = 1; a < ng; a++) {
      const float x = cv[a]; const int xi = ci[a]; int b = a;
      while (b > 0 && (cv[b - 1] < x || (cv[b - 1] == x && ci[b - 1] > xi))) { cv[b] = cv[b - 1]; ci[b] = ci[b - 1]; b--; }
      cv[b] = x; ci[b] = xi;
    }
    for (int a = 65; a < 64 + ne; a++) {
      const int xi = ci[a]; int b = a;
      while (b > 64 && ci[b - 1] > xi) { ci[b] = ci[b - 1]; b--; }
      ci[b] = xi;
    }
    float topv[SAMPLE_K]; int topi[SAMPLE_K];
    int w = 0;
    for (int a = 0; a < ng && w < K; a++, w++) { topv[w] = cv[a]; topi[w] = ci[a]; }
    for (int a = 0; a < ne && w < K; a++, w++) { topv[w] = cv[64]; topi[w] = ci[64 + a]; }
    for (; w < K; w++) { topv[w] = -INFINITY; topi[w] = 0x7fffffff; }
    float p[SAMPLE_K];
    for (int j = 0; j < K; j++) p[j] = __expf((topv[j] - topv[0]) / temperature);
    int n_keep = K;
    if (min_p > 0.f) {
      for (int j = 1; j < K; j++) { if (p[j] < min_p) { n_keep = j; break; } }
    }
    float z = 0.f;
    for (int j = 0; j < n_keep; j++) z += p[j];
    int keep = n_keep; float cum = 0.f;
    for (int j = 0; j < n_keep; j++) { if (cum >= top_p * z) { keep = j; break; } cum += p[j]; }
    if (keep < 1) keep = 1;
    float zk = 0.f;
    for (int j = 0; j < keep; j++) zk += p[j];
    curandStatePhilox4_32_10_t st;
    curand_init(seed, (unsigned long long)pos[r], 0, &st);
    const float u = curand_uniform(&st) * zk;
    while (keep > 1 && p[keep - 1] == 0.f) keep--;
    float acc = 0.f; int tok = topi[keep - 1];
    for (int j = 0; j < keep; j++) { acc += p[j]; if (u <= acc) { tok = topi[j]; break; } }
    out[r] = tok;
  }
}

inline void launch_sample(const float* logits, int R, int V, float temperature, int top_k, float top_p,
                          unsigned long long seed, const int* pos, int* out, const RowSample* rs, cudaStream_t st) {
  if (R >= 4 && V >= 32768)
    sample_rows_radix<<<R, 1024, 0, st>>>(logits, V, temperature, top_k, top_p, seed, pos, out, rs);
  else
    sample_rows<<<R, 128, 0, st>>>(logits, V, temperature, top_k, top_p, seed, pos, out, rs);
}

// merge the two ranks' candidate lists (rank 0's first) and pick: temperature <= 0 -> greedy, else the same
// top-k / top-p / Philox(seed, pos) inverse-CDF rule as sample_rows. grid R, block 32
// softmax statistics of logits row r = blockIdx.x: out[2r] = max, out[2r+1] = sum exp(x - max). grid rows, block 1024
static __global__ void softmax_stats(const float* __restrict__ l, int V, float* __restrict__ out) {
  __shared__ float sh[32];
  __shared__ float smax;
  l += (size_t)blockIdx.x * V;
  out += 2 * blockIdx.x;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) { float x = sh[0]; for (int w = 1; w < (int)(blockDim.x >> 5); w++) x = fmaxf(x, sh[w]); smax = x; }
  __syncthreads();
  const float M = smax;
  float s = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) s += __expf(l[i] - M);
  s = block_sum(s, sh);
  if (threadIdx.x == 0) { out[0] = M; out[1] = s; }
}

// probability of the top-1 token of row r = blockIdx.x from the per-rank softmax statistics (a: this rank, b: peer
// or nullptr; 2 floats per row) into out[r]. grid rows, block 32
static __global__ void top1_prob(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out) {
  if (threadIdx.x) return;
  a += 2 * blockIdx.x;
  if (b) b += 2 * blockIdx.x;
  out += blockIdx.x;
  float M = a[0], s = a[1];
  if (b) {
    const float m2 = fmaxf(M, b[0]);
    s = s * __expf(M - m2) + b[1] * __expf(b[0] - m2);
    M = m2;
  }
  *out = 1.f / s;
}

static __global__ void merge_pick(const float* __restrict__ c0, const float* __restrict__ c1, int K, float temperature, int top_k,
                           float top_p, unsigned long long seed, const int* __restrict__ pos, int* __restrict__ out,
                           const RowSample* __restrict__ rs = nullptr, float min_p = 0.f) {
  if (threadIdx.x != 0) return;
  const int r = blockIdx.x;
  if (rs) { temperature = rs[r].temp; top_k = rs[r].top_k; top_p = rs[r].top_p; min_p = rs[r].min_p; seed = rs[r].seed; }
  float v[2 * SAMPLE_K]; int id[2 * SAMPLE_K];
  int n = 0;
  for (int src = 0; src < 2; src++) {
    const float* c = (src == 0 ? c0 : c1) + (size_t)r * K * 2;
    for (int k = 0; k < K; k++) { v[n] = c[2 * k]; id[n] = __float_as_int(c[2 * k + 1]); n++; }
  }
  for (int i = 1; i < n; i++) {   // insertion sort: value desc, id asc (deterministic)
    const float x = v[i]; const int xi = id[i]; int j = i;
    while (j > 0 && (v[j - 1] < x || (v[j - 1] == x && id[j - 1] > xi))) { v[j] = v[j - 1]; id[j] = id[j - 1]; j--; }
    v[j] = x; id[j] = xi;
  }
  if (temperature <= 0.f) { out[r] = id[0]; return; }
  const int Kk = (top_k <= 0 || top_k > SAMPLE_K) ? SAMPLE_K : top_k;
  float p[SAMPLE_K];
  for (int k = 0; k < Kk; k++) p[k] = __expf((v[k] - v[0]) / temperature);
  int n_keep = Kk;
  if (min_p > 0.f) {
    for (int k = 1; k < Kk; k++) { if (p[k] < min_p) { n_keep = k; break; } }
  }
  float z = 0.f;
  for (int k = 0; k < n_keep; k++) z += p[k];
  int keep = n_keep; float cum = 0.f;
  for (int k = 0; k < n_keep; k++) { if (cum >= top_p * z) { keep = k; break; } cum += p[k]; }
  if (keep < 1) keep = 1;
  float zk = 0.f;
  for (int k = 0; k < keep; k++) zk += p[k];
  curandStatePhilox4_32_10_t st;
  curand_init(seed, (unsigned long long)pos[r], 0, &st);
  const float u = curand_uniform(&st) * zk;
  while (keep > 1 && p[keep - 1] == 0.f) keep--;   // masked (-inf) candidates have zero probability
  float acc = 0.f; int tok = id[keep - 1];
  for (int k = 0; k < keep; k++) { acc += p[k]; if (u <= acc) { tok = id[k]; break; } }
  out[r] = tok;
}

}  // namespace ve::ops
