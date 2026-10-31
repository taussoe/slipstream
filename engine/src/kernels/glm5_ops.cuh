#pragma once
// GLM-5.3-Flash (glm5_next) kernels: mHC, KDA prep/output, absorbed NoPE-MLA, sigmoid router (research/10).
// Residual streams h are fp32 [R][S][D] (stream-major per row, = HF's flat order s*D + d); GEMM inputs are f16 rows.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "comm/comm_dev.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/mega.cuh"
#include "kernels/moe_grouped.cuh"
#include "kernels/ops.cuh"
#include "kernels/seq.cuh"

namespace ve::glm {

constexpr int D = 4096, S = 4, W = D * S;
constexpr int HC_KS = 32;          // k-split blocks of the mHC mix GEMV (128 hidden dims x 4 streams each)
constexpr int HC_PART = 34;        // 24 mix dots + 10 entries of the streams' Gram matrix
constexpr int KD = 128;            // KDA head dim
constexpr int LAT = 512, QKD = 256;   // MLA latent, NoPE head dim (= v dim)
constexpr int IH = 32, ID = 128;   // indexer heads, head dim

// Paged MLA caches (one pool shared by every slot): page = KV_PG positions of every MLA layer; a slot's page table maps
// position p to its page. Latent [layer][page][KV_PG][LAT] bf16, pooled indexer keys [layer][page][KV_PG/4][ID] bf16;
// kernels get layer bases and this map (device memory).
constexpr int KV_PG_SHIFT = 9, KV_PG = 1 << KV_PG_SHIFT;   // 512 positions = 128 pooled keys = one idx_scores block
struct KvMap {
  const int* pt;          // [slots][maxpg] page ids
  int maxpg;
  size_t lat_ps, kp_ps;   // page strides (elements)
};
__device__ __forceinline__ size_t kv_lat(const KvMap* kv, int slot, int p) {
  return (size_t)kv->pt[slot * kv->maxpg + (p >> KV_PG_SHIFT)] * kv->lat_ps + (size_t)(p & (KV_PG - 1)) * LAT;
}
__device__ __forceinline__ size_t kv_kp(const KvMap* kv, int slot, int b) {   // b: pooled key index (position / 4)
  return (size_t)kv->pt[slot * kv->maxpg + (b >> (KV_PG_SHIFT - 2))] * kv->kp_ps + (size_t)(b & (KV_PG / 4 - 1)) * ID;
}
constexpr int X_QA = 0, X_KV = 1536, X_WK = 2048, X_WP = 2176, X_PG = 2208, X_ALL = 2336;   // MLA x_all columns
constexpr int CONV_RING = 32;      // KDA conv: pre-conv rows by position (>= 3 + decode rows; glm5.cu asserts)
constexpr int ATT_CH = 64;         // MLA attention: tokens per block

using ops::block_sum;
__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
using ops::sigmoidf;
using ops::warp_sum;

// ---- mHC (§4.1): partial dots of the 24 mix rows with the raw streams, and the upper triangle of the 4x4 Gram matrix
// G[s][t] = <h_s, h_t> (its trace is the flat sum of squares; pre^T G pre is the collapsed row's). Block kb covers hidden
// dims kb*128 .. +127 of all 4 streams (one per thread). part[r][kb][34]. grid (HC_KS, R), block 128
template <typename T>
__device__ __forceinline__ void hc_mix_partial_body(int kb, int r, const T* __restrict__ h, const __nv_bfloat16* __restrict__ fn,
                                                    float* __restrict__ part, unsigned char* sm) {
  const int tid = mega::t128(), lane = tid & 31, wp = tid >> 5;
  const int d = kb * (D / HC_KS) + tid;
  const T* hr = h + (size_t)r * W;
  float hv[S];
#pragma unroll
  for (int s2 = 0; s2 < S; s2++) hv[s2] = ldf(hr + s2 * D + d);
  float (*red)[HC_PART] = reinterpret_cast<float (*)[HC_PART]>(sm);   // [4][HC_PART]
  float v[HC_PART];
#pragma unroll
  for (int j = 0; j < 24; j++) {
    float acc = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < S; s2++) acc = fmaf(__bfloat162float(fn[(size_t)j * W + s2 * D + d]), hv[s2], acc);
    v[j] = acc;
  }
  int g = 24;
#pragma unroll
  for (int a = 0; a < S; a++)
#pragma unroll
    for (int b = a; b < S; b++) v[g++] = hv[a] * hv[b];
#pragma unroll
  for (int j = 0; j < HC_PART; j++) {
    const float x = warp_sum(v[j]);
    if (lane == 0) red[wp][j] = x;
  }
  mega::sync128();
  if (tid < HC_PART) part[((size_t)r * HC_KS + kb) * HC_PART + tid] = ((red[0][tid] + red[1][tid]) + red[2][tid]) + red[3][tid];
}
constexpr size_t HC_MIX_SMEM = 4 * HC_PART * 4;

template <typename T>
__global__ void hc_mix_partial(const T* __restrict__ h, const __nv_bfloat16* __restrict__ fn, float* __restrict__ part) {
  pdl_trigger(); pdl_wait();
  __shared__ __align__(16) unsigned char sm[HC_MIX_SMEM];
  hc_mix_partial_body<T>(blockIdx.x, blockIdx.y, h, fn, part, sm);
}

// ---- mHC coefficients + collapse + the sub-block's RMSNorm (§4.1-4.2, §3.1). Every block recomputes the (tiny)
// coefficients in its first warp: Sinkhorn on 16 lanes (lane = 4 i + j), row sums over lane bits 0-1, column sums
// over bits 2-3. coef[r] = post[4] | comb[16] (row-major [r_in][s_out], written by block 0); x16[r] =
// f16(rmsnorm(sum_s pre_s h_s) * w), the norm from pre^T G pre. grid (D / 256, R), block 256
template <typename T>
__device__ __forceinline__ void hc_pre_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ part, const float* __restrict__ base, const float* __restrict__ scale,
                       const T* __restrict__ h, const float* __restrict__ norm_w, float eps, float hc_eps, int iters,
                       float* __restrict__ coef, __half* __restrict__ x16, float* __restrict__ xdbg) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, tid = threadIdx.x;
  __shared__ float mix[HC_PART + 2], pre[S], rsx;
  if (tid < 64) {   // two warps: sum the k-split partials
    const int j = tid;
    if (j < HC_PART) {
      float v = 0.f;
      for (int k = 0; k < HC_KS; k++) v += part[((size_t)r * HC_KS + k) * HC_PART + j];
      mix[j] = v;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int l = tid & 15;
    const float tr = mix[24] + mix[28] + mix[31] + mix[33];   // G00 + G11 + G22 + G33 = flat sum of squares
    const float rs = rsqrtf(tr / W + eps);
    float c = mix[8 + l] * rs * scale[2] + base[8 + l];
    float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    c = __expf(c - m);
    float z = c + __shfl_xor_sync(0xffffffffu, c, 1);
    z += __shfl_xor_sync(0xffffffffu, z, 2);
    c = c / z + hc_eps;
    for (int it = 0; it < iters; it++) {
      if (it > 0) {
        float zr = c + __shfl_xor_sync(0xffffffffu, c, 1);
        zr += __shfl_xor_sync(0xffffffffu, zr, 2);
        c /= zr + hc_eps;
      }
      float zc = c + __shfl_xor_sync(0xffffffffu, c, 4);
      zc += __shfl_xor_sync(0xffffffffu, zc, 8);
      c /= zc + hc_eps;
    }
    if (blockIdx.x == 0 && tid < 16) coef[r * 20 + 4 + tid] = c;
    float pv = 0.f;
    if (tid < S) {
      pv = sigmoidf(mix[tid] * rs * scale[0] + base[tid]) + hc_eps;
      pre[tid] = pv;
      if (blockIdx.x == 0) coef[r * 20 + tid] = 2.f * sigmoidf(mix[4 + tid] * rs * scale[1] + base[4 + tid]);
    }
    __syncwarp();
    if (tid == 0) {   // pre^T G pre (G upper triangle: 24 + index of (a, b))
      const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
      const float ss = p0 * p0 * mix[24] + p1 * p1 * mix[28] + p2 * p2 * mix[31] + p3 * p3 * mix[33] +
                       2.f * (p0 * p1 * mix[25] + p0 * p2 * mix[26] + p0 * p3 * mix[27] + p1 * p2 * mix[29] +
                              p1 * p3 * mix[30] + p2 * p3 * mix[32]);
      rsx = rsqrtf(fmaxf(ss, 0.f) / D + eps);
    }
  }
  __syncthreads();
  const int d = blockIdx.x * 256 + tid;
  const T* hr = h + (size_t)r * W;
  const float x = pre[0] * ldf(hr + d) + pre[1] * ldf(hr + D + d) + pre[2] * ldf(hr + 2 * D + d) + pre[3] * ldf(hr + 3 * D + d);
  const float o = x * rsx * norm_w[d];
  x16[(size_t)r * D + d] = __float2half(o);
  if (xdbg) xdbg[(size_t)r * D + d] = o;
}
template <typename T>
__global__ void hc_pre(const float* __restrict__ part, const float* __restrict__ base, const float* __restrict__ scale,
                       const T* __restrict__ h, const float* __restrict__ norm_w, float eps, float hc_eps, int iters,
                       float* __restrict__ coef, __half* __restrict__ x16, float* __restrict__ xdbg) {
  hc_pre_body<T>(blockIdx, gridDim, part, base, scale, h, norm_w, eps, hc_eps, iters, coef, x16, xdbg);
}


// ---- prefill split of hc_pre: coefficients once per row (one warp per row), then the collapse + norm over the row's
// hidden dims. cf[r] (stride HC_CF): post[4] | comb[16] (as coef) | pre[4] | rsx. grid ceil(R / 8), block 256
constexpr int HC_CF = 32;
__global__ void hc_coef(const float* __restrict__ part, const float* __restrict__ base, const float* __restrict__ scale,
                        int R, float eps, float hc_eps, int iters, float* __restrict__ cf) {
  pdl_trigger(); pdl_wait();
  const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= R) return;
  // partial sums: lane j < 32 -> mix[j], lanes 0, 1 also mix[32], mix[33]
  float m0 = 0.f, m1 = 0.f;
  for (int k = 0; k < HC_KS; k++) {
    const float* pp = part + ((size_t)r * HC_KS + k) * HC_PART;
    m0 += pp[lane];
    if (lane < HC_PART - 32) m1 += pp[32 + lane];
  }
  auto mixv = [&](int j) { return j < 32 ? __shfl_sync(0xffffffffu, m0, j) : __shfl_sync(0xffffffffu, m1, j - 32); };
  const float tr = mixv(24) + mixv(28) + mixv(31) + mixv(33);
  const float rs = rsqrtf(tr / W + eps);
  const int l = lane & 15;
  float c = mixv(8 + l) * rs * scale[2] + base[8 + l];
  float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  c = __expf(c - m);
  float z = c + __shfl_xor_sync(0xffffffffu, c, 1);
  z += __shfl_xor_sync(0xffffffffu, z, 2);
  c = c / z + hc_eps;
  for (int it = 0; it < iters; it++) {
    if (it > 0) {
      float zr = c + __shfl_xor_sync(0xffffffffu, c, 1);
      zr += __shfl_xor_sync(0xffffffffu, zr, 2);
      c /= zr + hc_eps;
    }
    float zc = c + __shfl_xor_sync(0xffffffffu, c, 4);
    zc += __shfl_xor_sync(0xffffffffu, zc, 8);
    c /= zc + hc_eps;
  }
  float* o = cf + (size_t)r * HC_CF;
  if (lane < 16) o[4 + lane] = c;
  const float mx = mixv(lane & 3), mp = mixv(4 + (lane & 3));
  const float pv = sigmoidf(mx * rs * scale[0] + base[lane & 3]) + hc_eps;
  if (lane < 4) { o[lane] = 2.f * sigmoidf(mp * rs * scale[1] + base[4 + lane]); o[20 + lane] = pv; }
  const float p0 = __shfl_sync(0xffffffffu, pv, 0), p1 = __shfl_sync(0xffffffffu, pv, 1);
  const float p2 = __shfl_sync(0xffffffffu, pv, 2), p3 = __shfl_sync(0xffffffffu, pv, 3);
  const float ss = p0 * p0 * mixv(24) + p1 * p1 * mixv(28) + p2 * p2 * mixv(31) + p3 * p3 * mixv(33) +
                   2.f * (p0 * p1 * mixv(25) + p0 * p2 * mixv(26) + p0 * p3 * mixv(27) + p1 * p2 * mixv(29) +
                          p1 * p3 * mixv(30) + p2 * p3 * mixv(32));
  if (lane == 0) o[24] = rsqrtf(fmaxf(ss, 0.f) / D + eps);
}

// collapse + RMSNorm with the row's coefficients (hc_coef): x16 = f16(sum_s pre_s h_s * rsx * w). grid (D / 256, R), 256
template <typename T>
__global__ void hc_collapse(const float* __restrict__ cf, const T* __restrict__ h, const float* __restrict__ norm_w,
                            __half* __restrict__ x16, float* __restrict__ xdbg) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const float* o = cf + (size_t)r * HC_CF;
  const T* hr = h + (size_t)r * W;
  const float x = o[20] * ldf(hr + d) + o[21] * ldf(hr + D + d) + o[22] * ldf(hr + 2 * D + d) + o[23] * ldf(hr + 3 * D + d);
  const float v = x * o[24] * norm_w[d];
  x16[(size_t)r * D + d] = __float2half(v);
  if (xdbg) xdbg[(size_t)r * D + d] = v;
}

// ---- mHC write (§4.3): h[s] = post[s] * y + sum_r comb[r][s] h[r]; y = block output (+ the peer's partial when cf has
// a collective; fixed rank order). grid (D/256, R), block 256
__global__ void hc_post(float* __restrict__ h, const float* __restrict__ coef, const float* __restrict__ y, CommFinish cf,
                        float* __restrict__ ysum) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float v = y[(size_t)r * D + d];
  if (rem) v = comm_sum(cf, v, rem[(size_t)r * D + d]);
  if (cf.ctrl) comm_finish_end(cf, seq);
  if (ysum) ysum[(size_t)r * D + d] = v;
  const float* c = coef + r * 20;
  float* hr = h + (size_t)r * W;
  const float h0 = hr[d], h1 = hr[D + d], h2 = hr[2 * D + d], h3 = hr[3 * D + d];
#pragma unroll
  for (int s = 0; s < S; s++)
    hr[s * D + d] = c[s] * v + c[4 + s] * h0 + c[8 + s] * h1 + c[12 + s] * h2 + c[16 + s] * h3;
}

// ---- mHC write fused with the next mHC's mix partials (same block layout as hc_mix_partial): the block owns hidden
// dims kb*128 .. +127 of all 4 streams. fn_next == nullptr: write only. grid (HC_KS, R), block 128
template <typename T>
__device__ __forceinline__ void hc_post_mix_body(const uint3 blockIdx, const dim3 gridDim, T* __restrict__ h,
                                                 const float* __restrict__ coef, const float* __restrict__ y,
                                                 const float* __restrict__ rem, int rank, float* __restrict__ ysum,
                                                 const __nv_bfloat16* __restrict__ fn_next, float* __restrict__ part,
                                                 int cstride) {
  // 128-thread body. rem: the peer's partial (nullptr: single rank or already reduced); rank: fixed-order sum
  const int kb = blockIdx.x, r = blockIdx.y, tid = mega::t128(), lane = tid & 31, wp = tid >> 5;
  const int d = kb * (D / HC_KS) + tid;
  float v = y[(size_t)r * D + d];
  if (rem) {   // the peer's slot: not through L1 (a persistent kernel reuses slots without a kernel boundary)
    const float rv = __ldcg(rem + (size_t)r * D + d);
    v = rank == 0 ? v + rv : rv + v;
  }
  if (ysum) ysum[(size_t)r * D + d] = v;
  const float* c = coef + (size_t)r * cstride;
  T* hr = h + (size_t)r * W;
  const float h0 = ldf(hr + d), h1 = ldf(hr + D + d), h2 = ldf(hr + 2 * D + d), h3 = ldf(hr + 3 * D + d);
  float hv[S];
#pragma unroll
  for (int s2 = 0; s2 < S; s2++) {
    hv[s2] = c[s2] * v + c[4 + s2] * h0 + c[8 + s2] * h1 + c[12 + s2] * h2 + c[16 + s2] * h3;
    stf(hr + s2 * D + d, hv[s2]);
    hv[s2] = ldf(hr + s2 * D + d);   // the mix partials see the stored (rounded) streams, as the next sub-block does
  }
  if (!fn_next) return;
  __shared__ float red2[2][4][HC_PART];
  float (*red)[HC_PART] = red2[(threadIdx.x >> 7) & 1];
  float vv[HC_PART];
#pragma unroll
  for (int j = 0; j < 24; j++) {
    float acc = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < S; s2++) acc = fmaf(__bfloat162float(fn_next[(size_t)j * W + s2 * D + d]), hv[s2], acc);
    vv[j] = acc;
  }
  int g = 24;
#pragma unroll
  for (int a = 0; a < S; a++)
#pragma unroll
    for (int b = a; b < S; b++) vv[g++] = hv[a] * hv[b];
#pragma unroll
  for (int j = 0; j < HC_PART; j++) {
    const float x = warp_sum(vv[j]);
    if (lane == 0) red[wp][j] = x;
  }
  mega::sync128();
  if (tid < HC_PART) part[((size_t)r * HC_KS + kb) * HC_PART + tid] = ((red[0][tid] + red[1][tid]) + red[2][tid]) + red[3][tid];
}
template <typename T>
__global__ void hc_post_mix(T* __restrict__ h, const float* __restrict__ coef, const float* __restrict__ y, CommFinish cf,
                            float* __restrict__ ysum, const __nv_bfloat16* __restrict__ fn_next, float* __restrict__ part,
                            int cstride = 20) {
  pdl_trigger(); pdl_wait();
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  hc_post_mix_body<T>(blockIdx, gridDim, h, coef, y, rem, cf.rank, ysum, fn_next, part, cstride);
  if (cf.ctrl) comm_finish_end(cf, seq);   // after the body read the peer's slot (the last block advances seq)
}

// image rows: h[rows[i]][s][:] = img[i] for all streams (the vision tower's embeddings replace the image tokens').
// grid n, block 256
template <typename T>
__global__ void inject_rows(const __nv_bfloat16* __restrict__ img, const int* __restrict__ rows, T* __restrict__ h) {
  const int r = rows[blockIdx.x];
  for (int d = threadIdx.x; d < D; d += 256) {
    const __nv_bfloat16 v = img[(size_t)blockIdx.x * D + d];
#pragma unroll
    for (int s2 = 0; s2 < S; s2++) h[(size_t)r * W + s2 * D + d] = (T)v;
  }
}

// embedding into bf16 streams (prefill). grid R, block 256
__global__ void embed_streams16(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, __nv_bfloat16* __restrict__ h) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += 256) {
    const __nv_bfloat16 v = E[(size_t)tok[r] * D + d];
#pragma unroll
    for (int s2 = 0; s2 < S; s2++) h[(size_t)r * W + s2 * D + d] = v;
  }
}


// warp reduce-scatter of 32 values per lane: afterwards lane l holds the warp sum of value l (31 shuffles)
__device__ __forceinline__ float warp_reduce_scatter32(float (&v)[32]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const bool upper = lane & off;
#pragma unroll
    for (int k = 0; k < off; k++) {
      const float send = upper ? v[k] : v[k + off];
      const float keep = upper ? v[k + off] : v[k];
      v[k] = keep + __shfl_xor_sync(0xffffffffu, send, off);
    }
  }
  return v[0];
}

// prefill variant of hc_post_mix (same results up to summation order): 2 hidden dims per thread (paired loads),
// reduce-scatter of the 34 partials. Block kb covers dims kb*128 .. +127 of all 4 streams. grid (HC_KS, R), block 64
// cf.ctrl: y is this rank's fp32 partial; the peer's f16 partial (rows from 0) is in the slot of cf.ctrl->seq (a preceding
// Comm::wait_next), summed as comm_finish_f16 does: f16(local) + remote in rank order
template <typename T>
__global__ void __launch_bounds__(64) hc_post_mix2(T* __restrict__ h, const float* __restrict__ coef, const float* __restrict__ y,
                                                   float* __restrict__ ysum, const __nv_bfloat16* __restrict__ fn_next,
                                                   float* __restrict__ part, int cstride, CommFinish cf = CommFinish{}) {
  const int kb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int d = kb * (D / HC_KS) + tid * 2;
  float2 yv = *reinterpret_cast<const float2*>(y + (size_t)r * D + d);
  if (cf.ctrl) {
    const __half2 rv = *reinterpret_cast<const __half2*>(
        reinterpret_cast<const __half*>(cf.recv + (size_t)(cf.ctrl->seq % COMM_SLOTS) * cf.slot_bytes) + (size_t)r * D + d);
    const float2 rf = __half22float2(rv);
    yv.x = comm_sum(cf, __half2float(__float2half_rn(yv.x)), rf.x);
    yv.y = comm_sum(cf, __half2float(__float2half_rn(yv.y)), rf.y);
  }
  if (ysum) *reinterpret_cast<float2*>(ysum + (size_t)r * D + d) = yv;
  const float* c = coef + (size_t)r * cstride;
  T* hr = h + (size_t)r * W;
  float h0[S], h1[S];
#pragma unroll
  for (int s2 = 0; s2 < S; s2++) { h0[s2] = ldf(hr + s2 * D + d); h1[s2] = ldf(hr + s2 * D + d + 1); }
  float n0[S], n1[S];
#pragma unroll
  for (int s2 = 0; s2 < S; s2++) {
    n0[s2] = c[s2] * yv.x + c[4 + s2] * h0[0] + c[8 + s2] * h0[1] + c[12 + s2] * h0[2] + c[16 + s2] * h0[3];
    n1[s2] = c[s2] * yv.y + c[4 + s2] * h1[0] + c[8 + s2] * h1[1] + c[12 + s2] * h1[2] + c[16 + s2] * h1[3];
    stf(hr + s2 * D + d, n0[s2]); stf(hr + s2 * D + d + 1, n1[s2]);
    n0[s2] = ldf(hr + s2 * D + d); n1[s2] = ldf(hr + s2 * D + d + 1);   // the stored (rounded) streams
  }
  if (!fn_next) return;
  float v[32];
  float g32 = 0.f, g33 = 0.f;
#pragma unroll
  for (int j = 0; j < 24; j++) {
    float acc = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < S; s2++) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(fn_next + (size_t)j * W + s2 * D + d));
      acc = fmaf(f.x, n0[s2], fmaf(f.y, n1[s2], acc));
    }
    v[j] = acc;
  }
  int gi = 24;
#pragma unroll
  for (int a = 0; a < S; a++)
#pragma unroll
    for (int b = a; b < S; b++) {
      const float gv = n0[a] * n0[b] + n1[a] * n1[b];
      if (gi < 32) v[gi] = gv; else if (gi == 32) g32 = gv; else g33 = gv;
      gi++;
    }
  const float mine = warp_reduce_scatter32(v);   // lane l: warp sum of partial l
  g32 = warp_sum(g32); g33 = warp_sum(g33);
  __shared__ float red[2][HC_PART];
  red[wp][lane] = mine;
  if (lane == 0) { red[wp][32] = g32; red[wp][33] = g33; }
  __syncthreads();
  if (tid < HC_PART) part[((size_t)r * HC_KS + kb) * HC_PART + tid] = red[0][tid] + red[1][tid];
}

// ---- final contraction (§2): mean of the streams, RMSNorm -> f16 (lm_head input) and fp32 (MTP hidden). grid R, 256
template <typename T>
__device__ __forceinline__ void final_norm_body(const uint3 blockIdx, const dim3 gridDim, const T* __restrict__ h, const float* __restrict__ w, float eps, __half* __restrict__ x16,
                           float* __restrict__ hid, float* __restrict__ hidn) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[32];
  constexpr int PER = D / 256;
  float xv[PER], ss = 0.f;
  const T* hr = h + (size_t)r * W;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int d = tid + j * 256;
    const float v = 0.25f * (ldf(hr + d) + ldf(hr + D + d) + ldf(hr + 2 * D + d) + ldf(hr + 3 * D + d));
    xv[j] = v; ss = fmaf(v, v, ss);
    if (hid) hid[(size_t)r * D + d] = v;
  }
  const float rs = rsqrtf(block_sum(ss, sh) / D + eps);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int d = tid + j * 256;
    const float o = xv[j] * rs * w[d];
    x16[(size_t)r * D + d] = __float2half(o);
    if (hidn) hidn[(size_t)r * D + d] = o;
  }
}
template <typename T>
__global__ void final_norm(const T* __restrict__ h, const float* __restrict__ w, float eps, __half* __restrict__ x16,
                           float* __restrict__ hid, float* __restrict__ hidn) {
  final_norm_body<T>(blockIdx, gridDim, h, w, eps, x16, hid, hidn);
}

// ---- MTP (§9) helpers ----
// RMSNorm of fp32 rows -> f16 (and fp32 if outf). grid R, block 256
__global__ void rms_rows(const float* __restrict__ x, const float* __restrict__ w, float eps, __half* __restrict__ out16,
                         float* __restrict__ outf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[32];
  constexpr int PER = D / 256;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) { v[j] = x[(size_t)r * D + tid + 256 * j]; ss = fmaf(v[j], v[j], ss); }
  const float rs = rsqrtf(block_sum(ss, sh) / D + eps);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const float o = v[j] * rs * w[tid + 256 * j];
    out16[(size_t)r * D + tid + 256 * j] = __float2half(o);
    if (outf) outf[(size_t)r * D + tid + 256 * j] = o;
  }
}

// MTP input half of this rank: the eh_proj columns [col0, col0 + D) of concat(norm(e), norm(h)) (order eh or he).
// e = embed[tok], h = hidden rows (fp32). grid R, block 256
__global__ void mtp_in(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, const float* __restrict__ hid,
                       const float* __restrict__ enorm, const float* __restrict__ hnorm, float eps, bool emb_first, int col0,
                       __half* __restrict__ out16, int ld) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[32];
  const bool want_e = (col0 == 0) == emb_first;   // this rank's half holds the embedding part
  constexpr int PER = D / 256;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int d = tid + 256 * j;
    v[j] = want_e ? __bfloat162float(E[(size_t)tok[r] * D + d]) : hid[(size_t)r * D + d];
    ss = fmaf(v[j], v[j], ss);
  }
  const float rs = rsqrtf(block_sum(ss, sh) / D + eps);
  const float* w = want_e ? enorm : hnorm;
#pragma unroll
  for (int j = 0; j < PER; j++) out16[(size_t)r * ld + tid + 256 * j] = __float2half(v[j] * rs * w[tid + 256 * j]);
}

// each segment's last row -> its slot's chain buffer (input of the next chained MTP step). grid >= segments, block 256
__global__ void mtp_chain_store(const float* __restrict__ u, const int* __restrict__ ctl, float* __restrict__ chain) {
  pdl_trigger(); pdl_wait();
  const int sg = blockIdx.x;
  if (sg >= ctl[CTL_NSEG]) return;
  const int row = ctl[CTL_SFIRST + sg] + ctl[CTL_SLEN + sg] - 1, slot = ctl[CTL_SSLOT + sg];
  for (int d = threadIdx.x; d < D; d += 256) chain[(size_t)slot * D + d] = u[(size_t)row * D + d];
}

// residual add with the all-reduce finish: u = (res ? u : 0) + y (+ peer partial). grid (D/256, R), block 256
__global__ void resid_add(float* __restrict__ u, const float* __restrict__ y, CommFinish cf, bool res) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float v = y[(size_t)r * D + d];
  if (rem) v = comm_sum(cf, v, rem[(size_t)r * D + d]);
  if (cf.ctrl) comm_finish_end(cf, seq);
  u[(size_t)r * D + d] = (res ? u[(size_t)r * D + d] : 0.f) + v;
}

// ---- KDA (§5) ----
struct KdaDims {
  int H;                                    // heads on this rank
  __host__ __device__ int qkv() const { return 3 * H * KD; }
  __host__ __device__ int tokf() const { return 4 * H * KD + H; }   // record: q | k | v | g | beta
  __host__ __device__ int ld() const { return 3 * H * KD + H + 256; }   // in_all row: q | k | v | b | f_a | g_a
  __host__ __device__ int fa() const { return 3 * H * KD + H; }
};

// low-rank inputs of the forget / output gates as f16 GEMM rows. grid R, block 256
__device__ __forceinline__ void kda_lr_in_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ fa, KdaDims dm, __half* __restrict__ fa16, __half* __restrict__ ga16) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, t = threadIdx.x;
  const float* row = fa + (size_t)r * dm.ld() + dm.fa();
  if (t < 128) fa16[(size_t)r * 128 + t] = __float2half(row[t]);
  else ga16[(size_t)r * 128 + t - 128] = __float2half(row[t]);
}
__global__ void kda_lr_in(const float* __restrict__ fa, KdaDims dm, __half* __restrict__ fa16, __half* __restrict__ ga16) {
  kda_lr_in_body(blockIdx, gridDim, fa, dm, fa16, ga16);
}

// conv (4 taps, SiLU) of q/k/v, L2 norms, forget gate g and beta; writes the row's KdaToken record. Taps before this
// call's segment come from the ring (pre-conv rows by position). rec: decode -> slot-0 base of [2][max_r][tokf] with
// slot stride rec_sl and the slot's buffer from ctl; prefill (ctl == nullptr) -> rec + r * tokf.
// grid (H, R), block 128 (= channel within the head)
__device__ __forceinline__ void kda_prep_body(const uint3 blockIdx, const dim3 gridDim, KdaDims dm, const float* __restrict__ fa, const float* __restrict__ fb, const float* __restrict__ ring,
                         size_t ring_sl, const int* __restrict__ pos, const float* __restrict__ convw,
                         const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ rec,
                         size_t rec_sl, int max_r, const int* __restrict__ ctl, const int* __restrict__ pend,
                         float* __restrict__ ring_w) {
  pdl_trigger(); pdl_wait();   // decode (R + 3 <= CONV_RING): own rows -> ring here
  const int h = blockIdx.x, r = blockIdx.y, d = mega::t128();
  if (pos[r] >= *pend) return;
  __shared__ float sh2[2][32];   // 128-thread body: one per megakernel block half
  float* sh = sh2[(threadIdx.x >> 7) & 1];
  const int p = pos[r], slot = row_slot(pos, r), ld = dm.ld(), C = dm.qkv();
  const float* rg = ring + slot * ring_sl;
  float u[3];
#pragma unroll
  for (int which = 0; which < 3; which++) {
    const int c = which * dm.H * KD + h * KD + d;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int pp = p - 3 + i;
      if (pp < 0) continue;
      const int tr = tap_row(pos, r, pp);
      const float v = tr >= 0 ? fa[(size_t)tr * ld + c] : rg[(size_t)(pp % CONV_RING) * C + c];
      acc = fmaf(convw[c * 4 + i], v, acc);
    }
    u[which] = ops::siluf(acc);
    if (ring_w) ring_w[slot * ring_sl + (size_t)(p % CONV_RING) * C + c] = fa[(size_t)r * ld + c];
  }
  const float qn = rsqrtf(ops::block_sum128(u[0] * u[0], sh) + 1e-6f);
  const float kn = rsqrtf(ops::block_sum128(u[1] * u[1], sh) + 1e-6f);
  const float gp = fb[(size_t)r * dm.H * KD + h * KD + d] + dt_bias[h * KD + d];
  const float g = -5.f * sigmoidf(__expf(A_log[h]) * gp);
  float* o;
  if (ctl) {
    const int buf = ctl[CTL_SLOTBUF + slot], i = p - row_spos(pos, r);
    o = rec + slot * rec_sl + (size_t)(buf * max_r + i) * dm.tokf();
  } else {
    o = rec + (size_t)r * dm.tokf();
  }
  const int HK = dm.H * KD;
  o[h * KD + d] = u[0] * qn * 0.08838834764831845f;   // 128^-0.5
  o[HK + h * KD + d] = u[1] * kn;
  o[2 * HK + h * KD + d] = u[2];
  o[3 * HK + h * KD + d] = g;
  if (d == 0) o[4 * HK + h] = sigmoidf(fa[(size_t)r * ld + 3 * HK + h]);
}
__global__ void kda_prep(KdaDims dm, const float* __restrict__ fa, const float* __restrict__ fb, const float* __restrict__ ring,
                         size_t ring_sl, const int* __restrict__ pos, const float* __restrict__ convw,
                         const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ rec,
                         size_t rec_sl, int max_r, const int* __restrict__ ctl, const int* __restrict__ pend,
                         float* __restrict__ ring_w) {
  kda_prep_body(blockIdx, gridDim, dm, fa, fb, ring, ring_sl, pos, convw, A_log, dt_bias, rec, rec_sl, max_r, ctl, pend, ring_w);
}

// pre-conv rows of this call into the ring (after kda_prep read its taps): the last CONV_RING real rows. grid (C/128, R)
__global__ void kda_ring_store(KdaDims dm, const float* __restrict__ fa, float* __restrict__ ring, size_t ring_sl,
                               const int* __restrict__ pos, int R, const int* __restrict__ pend) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x;
  if (r < R - CONV_RING || pos[r] >= *pend) return;
  const int C = dm.qkv();
  ring[row_slot(pos, r) * ring_sl + (size_t)(pos[r] % CONV_RING) * C + c] = fa[(size_t)r * dm.ld() + c];
}

// gated RMSNorm per head (plain weight, sigmoid gate, eps) -> f16 o_proj input. o: [R][H][128]. grid (H, R), block 128
__device__ __forceinline__ void kda_out_body(const uint3 blockIdx, const dim3 gridDim, KdaDims dm, const float* __restrict__ o, const float* __restrict__ gb, const float* __restrict__ w,
                        float eps, __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, d = mega::t128();
  __shared__ float sh2[2][32];   // 128-thread body: one per megakernel block half
  float* sh = sh2[(threadIdx.x >> 7) & 1];
  const size_t i = ((size_t)r * dm.H + h) * KD + d;
  const float v = o[i];
  const float rs = rsqrtf(ops::block_sum128(v * v, sh) / KD + eps);
  out[i] = __float2half(v * rs * w[d] * sigmoidf(gb[i]));
}
__global__ void kda_out(KdaDims dm, const float* __restrict__ o, const float* __restrict__ gb, const float* __restrict__ w,
                        float eps, __half* __restrict__ out) {
  kda_out_body(blockIdx, gridDim, dm, o, gb, w, eps, out);
}

// ---- MLA (§6) ----
// norms of the x_all projection: q_resid -> f16 (q_all GEMM input); latent c -> cache (bf16); indexer key LayerNorm and
// pooling logits -> caches (fp32); indexer head weights * 32^-0.5 -> wgt. Caches: layer bases + the page map (KvMap).
// grid R, block 256
__device__ __forceinline__ void mla_prep_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ xa, const float* __restrict__ qa_w, const float* __restrict__ kv_w,
                         const float* __restrict__ kn_w, const float* __restrict__ kn_b, float eps, const int* __restrict__ pos,
                         const int* __restrict__ pend, __half* __restrict__ q16, __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                         float* __restrict__ ik, float* __restrict__ gate, float* __restrict__ wgt,
                         float* __restrict__ latdbg) {
  // 256 threads: 6 q_a dims, 2 latent dims per thread
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ float sh[32];
  const float* row = xa + (size_t)r * X_ALL;
  float qv[6], qs = 0.f;
#pragma unroll
  for (int j = 0; j < 6; j++) { qv[j] = row[X_QA + tid + 256 * j]; qs = fmaf(qv[j], qv[j], qs); }
  const float cv0 = row[X_KV + tid], cv1 = row[X_KV + tid + 256];
  const float qr = rsqrtf(block_sum(qs, sh) / 1536 + eps);
  const float cr = rsqrtf(block_sum(fmaf(cv0, cv0, cv1 * cv1), sh) / LAT + eps);
#pragma unroll
  for (int j = 0; j < 6; j++) q16[(size_t)r * 1536 + tid + 256 * j] = __float2half(qv[j] * qr * qa_w[tid + 256 * j]);
  const float kv = tid < ID ? row[X_WK + tid] : 0.f;
  const float mu = block_sum(kv, sh) / ID;
  const float dv = tid < ID ? kv - mu : 0.f;
  const float var = block_sum(dv * dv, sh) / ID;
  if (tid < IH) wgt[r * IH + tid] = row[X_WP + tid] * 0.17677669529663687f;   // 32^-0.5
  if (pos[r] >= *pend) return;
  const int p = pos[r], slot = row_slot(pos, r);
  const float c0 = cv0 * cr * kv_w[tid], c1 = cv1 * cr * kv_w[tid + 256];
  __nv_bfloat16* lp = lat + kv_lat(kvm, slot, p);
  lp[tid] = __float2bfloat16(c0);
  lp[tid + 256] = __float2bfloat16(c1);
  if (latdbg) { latdbg[(size_t)r * LAT + tid] = c0; latdbg[(size_t)r * LAT + tid + 256] = c1; }
  if (tid < ID) {
    ik[(size_t)r * ID + tid] = dv * rsqrtf(var + 1e-6f) * kn_w[tid] + kn_b[tid];   // this call's rows (scratch)
    gate[(size_t)r * ID + tid] = row[X_PG + tid];
  }
}
__global__ void mla_prep(const float* __restrict__ xa, const float* __restrict__ qa_w, const float* __restrict__ kv_w,
                         const float* __restrict__ kn_w, const float* __restrict__ kn_b, float eps, const int* __restrict__ pos,
                         const int* __restrict__ pend, __half* __restrict__ q16, __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                         float* __restrict__ ik, float* __restrict__ gate, float* __restrict__ wgt,
                         float* __restrict__ latdbg) {
  mla_prep_body(blockIdx, gridDim, xa, qa_w, kv_w, kn_w, kn_b, eps, pos, pend, q16, lat, kvm, ik, gate, wgt, latdbg);
}

// pooled indexer key of the pool a row completes (pos % 4 == 3): per-channel softmax over the 4 tokens of
// (gate + ape), weighted sum of their keys. Keys / logits of positions in this call come from its rows (ik, gate:
// [R][128]), older ones from the slot's ring (IK_RING positions). grid R, block 128
constexpr int IK_RING = 32;   // >= 3 + rows of a decode step (glm5.cu asserts)
__device__ __forceinline__ void mla_pool_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ ik, const float* __restrict__ gate, const float* __restrict__ ring,
                         size_t ring_sl, const float* __restrict__ ape, const int* __restrict__ pos,
                         const int* __restrict__ pend, __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, c = mega::t128(), p = pos[r];
  if (p >= *pend || (p & 3) != 3) return;
  const int slot = row_slot(pos, r);
  const float* rg = ring + slot * ring_sl;   // [IK_RING][2][128]: key, logit
  float l[4], kv[4], m = -INFINITY;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int pp = p - 3 + j, tr = tap_row(pos, r, pp);
    const float gv = tr >= 0 ? gate[(size_t)tr * ID + c] : rg[((pp % IK_RING) * 2 + 1) * ID + c];
    kv[j] = tr >= 0 ? ik[(size_t)tr * ID + c] : rg[((pp % IK_RING) * 2) * ID + c];
    l[j] = gv + ape[j * ID + c];
    m = fmaxf(m, l[j]);
  }
  float z = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) { l[j] = __expf(l[j] - m); z += l[j]; }
  float k = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) k = fmaf(l[j] / z, kv[j], k);
  kpool[kv_kp(kvm, slot, p >> 2) + c] = __float2bfloat16(k);
}
__global__ void mla_pool(const float* __restrict__ ik, const float* __restrict__ gate, const float* __restrict__ ring,
                         size_t ring_sl, const float* __restrict__ ape, const int* __restrict__ pos,
                         const int* __restrict__ pend, __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm) {
  mla_pool_body(blockIdx, gridDim, ik, gate, ring, ring_sl, ape, pos, pend, kpool, kvm);
}

// this call's last IK_RING real rows -> the ring (after mla_pool read the call's rows). grid R, block 128
__device__ __forceinline__ void mla_ring_store_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ ik, const float* __restrict__ gate, float* __restrict__ ring,
                               size_t ring_sl, const int* __restrict__ pos, int R, const int* __restrict__ pend) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, c = mega::t128();
  if (r < R - IK_RING || pos[r] >= *pend) return;
  float* rg = ring + row_slot(pos, r) * ring_sl + (size_t)(pos[r] % IK_RING) * 2 * ID;
  rg[c] = ik[(size_t)r * ID + c];
  rg[ID + c] = gate[(size_t)r * ID + c];
}
__global__ void mla_ring_store(const float* __restrict__ ik, const float* __restrict__ gate, float* __restrict__ ring,
                               size_t ring_sl, const int* __restrict__ pos, int R, const int* __restrict__ pend) {
  mla_ring_store_body(blockIdx, gridDim, ik, gate, ring, ring_sl, pos, R, pend);
}

// absorbed query: qt[r][h][j] = (1/16) sum_d WkT[h][j][d] q[r][h*256 + d] (bf16 out, attention mma input).
// q: rows of the q_all GEMM output (row stride ldq). Each warp: 4 consecutive j (4 weight rows of 512 B in flight).
// grid (H, LAT / 32), block 256
__device__ __forceinline__ void mla_absorb_q_body(const uint3 blockIdx, const dim3 gridDim, const __nv_bfloat16* __restrict__ wkT, const float* __restrict__ q, int ldq, int R, int H,
                             __nv_bfloat16* __restrict__ qt) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, j0 = blockIdx.y * 32 + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
  float w[4][8];
  uint4 wv[4];
#pragma unroll
  for (int u = 0; u < 4; u++) wv[u] = __ldcs(reinterpret_cast<const uint4*>(wkT + ((size_t)h * LAT + j0 + u) * QKD + lane * 8));
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(w2[i]); w[u][2 * i] = f.x; w[u][2 * i + 1] = f.y; }
  }
  for (int r = 0; r < R; r++) {
    const float* qr = q + (size_t)r * ldq + h * QKD + lane * 8;
    const float4 a = *reinterpret_cast<const float4*>(qr), b = *reinterpret_cast<const float4*>(qr + 4);
#pragma unroll
    for (int u = 0; u < 4; u++) {
      float acc = w[u][0] * a.x + w[u][1] * a.y + w[u][2] * a.z + w[u][3] * a.w + w[u][4] * b.x + w[u][5] * b.y +
                  w[u][6] * b.z + w[u][7] * b.w;
      acc = warp_sum(acc);
      if (lane == 0) qt[((size_t)r * H + h) * LAT + j0 + u] = __float2bfloat16(acc * 0.0625f);
    }
  }
}
__global__ void mla_absorb_q(const __nv_bfloat16* __restrict__ wkT, const float* __restrict__ q, int ldq, int R, int H,
                             __nv_bfloat16* __restrict__ qt) {
  mla_absorb_q_body(blockIdx, gridDim, wkT, q, ldq, R, H, qt);
}

// attention over the latent cache (MQA: every head reads the same c_t), one block per (token chunk, row): online
// softmax per head, partial O [H][512] + (max, sum) per head. Tokens: 0..pos (dense) or the row's list.
// Block z covers heads z*8*NH .. +8*NH: warp w handles heads z*8*NH + w + 8 i (i < NH); lane owns dims lane*16 .. +15.
// grid (ceil(max_tokens / ATT_CH), R, H / (8 NH)), block 256
template <int NH>
__device__ __forceinline__ void mla_attn_part_body(const uint3 blockIdx, const dim3 gridDim, const __nv_bfloat16* __restrict__ qt, int H,
                                                     const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                     const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                     const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ part,
                                                     float* __restrict__ ml, int nch, int chl) {   // chl: tokens per block
  pdl_trigger(); pdl_wait();
  const int ch = blockIdx.x, r = blockIdx.y, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  const int n = tok_cnt ? tok_cnt[r] : pos[r] + 1;
  const int t0 = ch * chl, t1 = min(n, t0 + chl);
  const int rs = row_slot(pos, r);
  const int h0 = blockIdx.z * 8 * NH;
  float q[NH][16], o[NH][16], m[NH], l[NH];
#pragma unroll
  for (int i = 0; i < NH; i++) {
    const __nv_bfloat16* qp = qt + ((size_t)r * H + h0 + wp + 8 * i) * LAT + lane * 16;
#pragma unroll
    for (int e = 0; e < 16; e++) { q[i][e] = __bfloat162float(qp[e]); o[i][e] = 0.f; }
    m[i] = -INFINITY; l[i] = 0.f;
  }
  for (int t = t0; t < t1; t++) {
    const int tok = tok_cnt ? tok_idx[(size_t)r * tok_ld + t] : t;
    const __nv_bfloat16* cp = lat + kv_lat(kvm, rs, tok) + lane * 16;
    float c[16];
    const uint4 c0 = *reinterpret_cast<const uint4*>(cp), c1 = *reinterpret_cast<const uint4*>(cp + 8);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&c0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&c1);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 f = __bfloat1622float2(a2[e]); c[2 * e] = f.x; c[2 * e + 1] = f.y;
      f = __bfloat1622float2(b2[e]); c[8 + 2 * e] = f.x; c[8 + 2 * e + 1] = f.y;
    }
#pragma unroll
    for (int i = 0; i < NH; i++) {
      float s = 0.f;
#pragma unroll
      for (int e = 0; e < 16; e++) s = fmaf(q[i][e], c[e], s);
      s = warp_sum(s);
      const float mn = fmaxf(m[i], s), al = __expf(m[i] - mn), pe = __expf(s - mn);
      l[i] = l[i] * al + pe;
#pragma unroll
      for (int e = 0; e < 16; e++) o[i][e] = fmaf(o[i][e], al, pe * c[e]);
      m[i] = mn;
    }
  }
#pragma unroll
  for (int i = 0; i < NH; i++) {
    const int hh = h0 + wp + 8 * i;
    float* op = part + (((size_t)r * nch + ch) * H + hh) * LAT + lane * 16;
#pragma unroll
    for (int e = 0; e < 16; e++) op[e] = o[i][e];
    if (lane == 0) { ml[(((size_t)r * nch + ch) * H + hh) * 2] = m[i]; ml[(((size_t)r * nch + ch) * H + hh) * 2 + 1] = l[i]; }
  }
}
template <int NH>
__global__ void __launch_bounds__(256) mla_attn_part(const __nv_bfloat16* __restrict__ qt, int H,
                                                     const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                     const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                     const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ part,
                                                     float* __restrict__ ml, int nch, int chl) {
  mla_attn_part_body<NH>(blockIdx, gridDim, qt, H, lat, kvm, pos, tok_cnt, tok_idx, tok_ld, part, ml, nch, chl);
}


// ---- MLA attention on tensor cores (prefill): one CTA per (row, 32 heads) walking the row's whole token list with an
// online softmax. MQA over the latent: S = qt C^T (qt already carries the 1/16 scale), P = exp(S - m) as bf16,
// O += P C (C = the 512-d latents, both the keys and the values of the absorbed form). bf16 mma, fp32 accumulate.
// Warps: S tile (m-tile w >> 1, tokens 8 (w & 1) ..) over K = 512; O columns 128 w .. 128 w + 127 for both m-tiles.
constexpr int TC_CH = 16;                    // tokens per chunk
constexpr int TC_LD = LAT + 8;               // bf16 row stride of the Q / C tiles (conflict-free ldmatrix)
constexpr int TC_PLD = TC_CH + 8;            // bf16 row stride of P
constexpr size_t TC_SMEM = (size_t)(32 * TC_LD + 2 * TC_CH * TC_LD + 32 * TC_PLD) * 2 + (32 * TC_CH + 3 * 32) * 4;

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}

// grid (R, H / 32), block 128, dynamic smem TC_SMEM. olat [R][H][512] fp32
__global__ void __launch_bounds__(128) mla_attn_tc(const __nv_bfloat16* __restrict__ qt, int H,
                                                   const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                   const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                   const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ olat) {
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) unsigned char smraw[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smraw);    // [32][TC_LD]
  __nv_bfloat16* cs = qs + 32 * TC_LD;                            // [2][TC_CH][TC_LD]
  __nv_bfloat16* ps = cs + 2 * TC_CH * TC_LD;                     // [32][TC_PLD]
  float* ss = reinterpret_cast<float*>(ps + 32 * TC_PLD);         // [32][TC_CH]
  float* mrow = ss + 32 * TC_CH;
  float* lrow = mrow + 32;
  float* alpha = lrow + 32;
  const int r = blockIdx.x, h0 = blockIdx.y * 32;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7;
  const int n = tok_cnt ? tok_cnt[r] : pos[r] + 1, nch = (n + TC_CH - 1) / TC_CH;
  const int rs = row_slot(pos, r);
  const int* tl = tok_idx + (size_t)r * tok_ld;
  auto stage = [&](int c) {
    __nv_bfloat16* cd = cs + (c & 1) * TC_CH * TC_LD;
    {   // 8 threads per token: one page lookup per thread, 8 x 16 B pieces each (128 B coalesced per step)
      static_assert(128 == TC_CH * 8, "8 threads per token");
      const int j = tid >> 3, jj = c * TC_CH + j;
      const bool ok = jj < n;
      const __nv_bfloat16* src = lat + kv_lat(kvm, rs, ok ? (tok_cnt ? tl[jj] : jj) : 0);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int pc = (tid & 7) + 8 * k;
        fp4::cp_async16(cd + j * TC_LD + pc * 8, src + pc * 8, ok ? 16 : 0);
      }
    }
    fp4::cp_async_commit();
  };
  if (nch > 0) stage(0);
  for (int i = tid; i < 32 * (LAT / 8); i += 128) {
    const int row = i / (LAT / 8), pc = i % (LAT / 8);
    *reinterpret_cast<uint4*>(qs + row * TC_LD + pc * 8) =
        *reinterpret_cast<const uint4*>(qt + ((size_t)r * H + h0 + row) * LAT + pc * 8);
  }
  if (tid < 32) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[2][16][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][i][e] = 0.f;
  const uint32_t qb = (uint32_t)__cvta_generic_to_shared(qs);
  const int mt_s = w >> 1, nt_s = w & 1;
  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __nv_bfloat16* ct = cs + (c & 1) * TC_CH * TC_LD;
    const uint32_t cb = (uint32_t)__cvta_generic_to_shared(ct);
    {   // S tile: rows mt_s*16.., tokens nt_s*8.. over the 512 latent dims
      float s4[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t kb = cb + (uint32_t)(((nt_s * 8 + rr) * TC_LD + (mi & 1) * 8) * 2);
      const uint32_t ab = qb + (uint32_t)(((mt_s * 16 + (mi & 1) * 8 + rr) * TC_LD + (mi >> 1) * 8) * 2);
#pragma unroll 4
      for (int k = 0; k < LAT / 16; k += 2) {
        uint32_t b0, b1, b2, b3, a0[4], a1[4];
        ldsm4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
        ldsm4(ab + (uint32_t)(k * 16 * 2), a0[0], a0[1], a0[2], a0[3]);
        ldsm4(ab + (uint32_t)((k + 1) * 16 * 2), a1[0], a1[1], a1[2], a1[3]);
        mma_bf16(s4, a0, b0, b1);
        mma_bf16(s4, a1, b2, b3);
      }
      const int row = mt_s * 16 + g, col = nt_s * 8 + 2 * t;
      ss[row * TC_CH + col] = s4[0]; ss[row * TC_CH + col + 1] = s4[1];
      ss[(row + 8) * TC_CH + col] = s4[2]; ss[(row + 8) * TC_CH + col + 1] = s4[3];
    }
    __syncthreads();
    {   // online softmax: warp w -> rows 8w .. 8w+7, two rows per pass (half-warps), lane & 15 = token
      const int cnt = min(TC_CH, n - c * TC_CH), tk = lane & 15;
#pragma unroll
      for (int it = 0; it < 4; it++) {
        const int row = w * 8 + it * 2 + (lane >> 4);
        const float sv = tk < cnt ? ss[row * TC_CH + tk] : -INFINITY;
        float mx = sv;
#pragma unroll
        for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mo = mrow[row], mn = fmaxf(mo, mx);
        const __nv_bfloat16 pb = __float2bfloat16(tk < cnt ? __expf(sv - mn) : 0.f);
        float sm = __bfloat162float(pb);
#pragma unroll
        for (int o = 8; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        ps[row * TC_PLD + tk] = pb;
        __syncwarp();
        if (tk == 0) {
          const float a = __expf(mo - mn);   // mo = -inf on the first chunk -> 0
          alpha[row] = a;
          lrow[row] = lrow[row] * a + sm;
          mrow[row] = mn;
        }
      }
    }
    __syncthreads();
    {   // O = alpha O + P C: warp w -> latent dims 128 w .. +127
      const uint32_t pbase = (uint32_t)__cvta_generic_to_shared(ps);
      uint32_t a[2][4];
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const float alo = alpha[m * 16 + g], ahi = alpha[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < 16; i++) { acc[m][i][0] *= alo; acc[m][i][1] *= alo; acc[m][i][2] *= ahi; acc[m][i][3] *= ahi; }
        ldsm4(pbase + (uint32_t)(((m * 16 + (mi & 1) * 8 + rr) * TC_PLD + (mi >> 1) * 8) * 2), a[m][0], a[m][1], a[m][2], a[m][3]);
      }
#pragma unroll
      for (int p = 0; p < 8; p++) {
        const int d0 = w * 128 + p * 16;
        uint32_t b0, b1, b2, b3;
        ldsm4t(cb + (uint32_t)((((mi & 1) * 8 + rr) * TC_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
#pragma unroll
        for (int m = 0; m < 2; m++) {
          mma_bf16(acc[m][2 * p], a[m], b0, b1);
          mma_bf16(acc[m][2 * p + 1], a[m], b2, b3);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 2; m++) {
    const float il_lo = 1.f / lrow[m * 16 + g], il_hi = 1.f / lrow[m * 16 + g + 8];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int d = w * 128 + i * 8 + 2 * t;
      float* o0 = olat + ((size_t)r * H + h0 + m * 16 + g) * LAT + d;
      float* o1 = olat + ((size_t)r * H + h0 + m * 16 + g + 8) * LAT + d;
      *reinterpret_cast<float2*>(o0) = make_float2(acc[m][i][0] * il_lo, acc[m][i][1] * il_lo);
      *reinterpret_cast<float2*>(o1) = make_float2(acc[m][i][2] * il_hi, acc[m][i][3] * il_hi);
    }
  }
}


// ---- v2: 8 warps, 32-token chunks. Q fragments in registers (each warp: one m-tile, all 512 dims), C double-buffered.
// S: warp w -> m-tile w >> 2, tokens 8 (w & 3) ..; softmax from per-warp partial row max / sums; O: warp w -> latent dims
// 64 w .. 64 w + 63 for both m-tiles. grid (R, H / 32), block 256, smem TC2_SMEM
constexpr int TC2_CH = 32;
constexpr int TC2_PLD = TC2_CH + 8;
constexpr size_t TC2_SMEM = (size_t)(2 * TC2_CH * TC_LD + 32 * TC2_PLD) * 2 + (2 * 4 * 32 + 3 * 32) * 4;

// SPLIT (decode / verify steps): block z covers tokens z * chl .. of the row's list (chl a multiple of TC2_CH) and writes
// the unnormalised partial O + (max, sum) per head like mla_attn_part (mla_attn_combine merges them); grid (R, H / 32, nch)
template <bool SPLIT>
__device__ __forceinline__ void mla_attn_tc2_body(const __nv_bfloat16* __restrict__ qt, int H,
                                                  const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                  const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                  const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ olat,
                                                  float* __restrict__ part, float* __restrict__ ml, int nchs, int chl) {
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) unsigned char smraw[];
  __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(smraw);    // [2][TC2_CH][TC_LD]
  __nv_bfloat16* ps = cs + 2 * TC2_CH * TC_LD;                    // [32][TC2_PLD]
  float* pmax = reinterpret_cast<float*>(ps + 32 * TC2_PLD);      // [4][32] per-column-warp partial row max
  float* psum = pmax + 4 * 32;                                    // [4][32] partial row sums
  float* mrow = psum + 4 * 32;
  float* lrow = mrow + 32;
  float* alpha = lrow + 32;
  const int r = blockIdx.x, h0 = blockIdx.y * 32;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7;
  const int ms = w >> 2, ns = w & 3;
  const int nrow = tok_cnt ? tok_cnt[r] : pos[r] + 1;
  const int tb = SPLIT ? blockIdx.z * chl : 0;
  if (SPLIT && tb >= nrow) return;   // mla_attn_combine reads only the chunks below the row's count
  const int n = SPLIT ? min(nrow - tb, chl) : nrow, nch = (n + TC2_CH - 1) / TC2_CH;
  const int rs = row_slot(pos, r);
  const int* tl = tok_idx + (size_t)r * tok_ld + tb;
  // Q fragments of this warp's m-tile (rows = heads ms*16 ..), staged through the C buffer once
  uint32_t qa[LAT / 16][4];
  {
    __nv_bfloat16* qs = cs;   // [32][TC_LD] (fits in buffer 0)
    for (int i = tid; i < 32 * (LAT / 8); i += 256) {
      const int row = i / (LAT / 8), pc = i % (LAT / 8);
      *reinterpret_cast<uint4*>(qs + row * TC_LD + pc * 8) =
          *reinterpret_cast<const uint4*>(qt + ((size_t)r * H + h0 + row) * LAT + pc * 8);
    }
    __syncthreads();
    const uint32_t ab = (uint32_t)__cvta_generic_to_shared(qs) + (uint32_t)(((ms * 16 + (mi & 1) * 8 + rr) * TC_LD + (mi >> 1) * 8) * 2);
#pragma unroll
    for (int k = 0; k < LAT / 16; k++) ldsm4(ab + (uint32_t)(k * 16 * 2), qa[k][0], qa[k][1], qa[k][2], qa[k][3]);
    __syncthreads();
  }
  auto stage = [&](int c) {
    __nv_bfloat16* cd = cs + (c & 1) * TC2_CH * TC_LD;
    {   // 8 threads per token: one page lookup per thread, 8 x 16 B pieces each (128 B coalesced per step)
      static_assert(256 == TC2_CH * 8, "8 threads per token");
      const int j = tid >> 3, jj = c * TC2_CH + j;
      const bool ok = jj < n;
      const __nv_bfloat16* src = lat + kv_lat(kvm, rs, ok ? (tok_cnt ? tl[jj] : tb + jj) : 0);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int pc = (tid & 7) + 8 * k;
        fp4::cp_async16(cd + j * TC_LD + pc * 8, src + pc * 8, ok ? 16 : 0);
      }
    }
    fp4::cp_async_commit();
  };
  if (nch > 0) stage(0);
  if (tid < 32) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][i][e] = 0.f;
  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __nv_bfloat16* ct = cs + (c & 1) * TC2_CH * TC_LD;
    const uint32_t cb = (uint32_t)__cvta_generic_to_shared(ct);
    const int cnt = min(TC2_CH, n - c * TC2_CH);
    // S tile (rows ms*16 + g / + 8, tokens ns*8 + 2t / + 1)
    float s4[4] = {0.f, 0.f, 0.f, 0.f};
    {
      const uint32_t kb = cb + (uint32_t)(((ns * 8 + rr) * TC_LD + (mi & 1) * 8) * 2);
#pragma unroll
      for (int k = 0; k < LAT / 16; k += 2) {
        uint32_t b0, b1, b2, b3;
        ldsm4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
        mma_bf16(s4, qa[k], b0, b1);
        mma_bf16(s4, qa[k + 1], b2, b3);
      }
    }
    const int c0 = ns * 8 + 2 * t;
    if (c0 >= cnt) { s4[0] = -INFINITY; s4[2] = -INFINITY; }
    if (c0 + 1 >= cnt) { s4[1] = -INFINITY; s4[3] = -INFINITY; }
    // partial row max over this warp's 8 tokens (the 4 lanes t of a row)
    float mlo = fmaxf(s4[0], s4[1]), mhi = fmaxf(s4[2], s4[3]);
    mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));
    const int rlo = ms * 16 + g, rhi = rlo + 8;
    if (t == 0) { pmax[ns * 32 + rlo] = mlo; pmax[ns * 32 + rhi] = mhi; }
    __syncthreads();
    const float mo_lo = mrow[rlo], mo_hi = mrow[rhi];
    const float mn_lo = fmaxf(mo_lo, fmaxf(fmaxf(pmax[rlo], pmax[32 + rlo]), fmaxf(pmax[64 + rlo], pmax[96 + rlo])));
    const float mn_hi = fmaxf(mo_hi, fmaxf(fmaxf(pmax[rhi], pmax[32 + rhi]), fmaxf(pmax[64 + rhi], pmax[96 + rhi])));
    const __nv_bfloat16 p0 = __float2bfloat16(__expf(s4[0] - mn_lo)), p1 = __float2bfloat16(__expf(s4[1] - mn_lo));
    const __nv_bfloat16 p2 = __float2bfloat16(__expf(s4[2] - mn_hi)), p3 = __float2bfloat16(__expf(s4[3] - mn_hi));
    *reinterpret_cast<__nv_bfloat162*>(ps + rlo * TC2_PLD + c0) = __halves2bfloat162(p0, p1);
    *reinterpret_cast<__nv_bfloat162*>(ps + rhi * TC2_PLD + c0) = __halves2bfloat162(p2, p3);
    float slo = __bfloat162float(p0) + __bfloat162float(p1), shi = __bfloat162float(p2) + __bfloat162float(p3);
    slo += __shfl_xor_sync(0xffffffffu, slo, 1); slo += __shfl_xor_sync(0xffffffffu, slo, 2);
    shi += __shfl_xor_sync(0xffffffffu, shi, 1); shi += __shfl_xor_sync(0xffffffffu, shi, 2);
    if (t == 0) { psum[ns * 32 + rlo] = slo; psum[ns * 32 + rhi] = shi; }
    __syncthreads();
    if (tid < 32) {   // running stats (mo = -inf on the first chunk -> alpha 0)
      const float mo = mrow[tid];
      const float mn = fmaxf(mo, fmaxf(fmaxf(pmax[tid], pmax[32 + tid]), fmaxf(pmax[64 + tid], pmax[96 + tid])));
      const float a = __expf(mo - mn);
      alpha[tid] = a;
      lrow[tid] = lrow[tid] * a + ((psum[tid] + psum[32 + tid]) + (psum[64 + tid] + psum[96 + tid]));
      mrow[tid] = mn;
    }
    __syncthreads();
    // O = alpha O + P C over this warp's 64 latent dims
    {
      const uint32_t pbase = (uint32_t)__cvta_generic_to_shared(ps);
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const float alo = alpha[m * 16 + g], ahi = alpha[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[m][i][0] *= alo; acc[m][i][1] *= alo; acc[m][i][2] *= ahi; acc[m][i][3] *= ahi; }
      }
#pragma unroll
      for (int k = 0; k < TC2_CH / 16; k++) {
        uint32_t a[2][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
          ldsm4(pbase + (uint32_t)(((m * 16 + (mi & 1) * 8 + rr) * TC2_PLD + k * 16 + (mi >> 1) * 8) * 2), a[m][0], a[m][1],
                a[m][2], a[m][3]);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int d0 = w * 64 + p * 16;
          uint32_t b0, b1, b2, b3;
          ldsm4t(cb + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * TC_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
#pragma unroll
          for (int m = 0; m < 2; m++) {
            mma_bf16(acc[m][2 * p], a[m], b0, b1);
            mma_bf16(acc[m][2 * p + 1], a[m], b2, b3);
          }
        }
      }
    }
    __syncthreads();
  }
  if constexpr (SPLIT) {
    const size_t base = ((size_t)r * nchs + blockIdx.z) * H + h0;
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int d = w * 64 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(part + (base + m * 16 + g) * LAT + d) = make_float2(acc[m][i][0], acc[m][i][1]);
        *reinterpret_cast<float2*>(part + (base + m * 16 + g + 8) * LAT + d) = make_float2(acc[m][i][2], acc[m][i][3]);
      }
    if (tid < 32) { ml[(base + tid) * 2] = mrow[tid]; ml[(base + tid) * 2 + 1] = lrow[tid]; }
    return;
  }
#pragma unroll
  for (int m = 0; m < 2; m++) {
    const float il_lo = 1.f / lrow[m * 16 + g], il_hi = 1.f / lrow[m * 16 + g + 8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int d = w * 64 + i * 8 + 2 * t;
      float* o0 = olat + ((size_t)r * H + h0 + m * 16 + g) * LAT + d;
      float* o1 = olat + ((size_t)r * H + h0 + m * 16 + g + 8) * LAT + d;
      *reinterpret_cast<float2*>(o0) = make_float2(acc[m][i][0] * il_lo, acc[m][i][1] * il_lo);
      *reinterpret_cast<float2*>(o1) = make_float2(acc[m][i][2] * il_hi, acc[m][i][3] * il_hi);
    }
  }
}

__global__ void __launch_bounds__(256, 1) mla_attn_tc2(const __nv_bfloat16* __restrict__ qt, int H,
                                                      const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                      const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                      const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ olat) {
  mla_attn_tc2_body<false>(qt, H, lat, kvm, pos, tok_cnt, tok_idx, tok_ld, olat, nullptr, nullptr, 0, 0);
}
__global__ void __launch_bounds__(256, 1) mla_attn_tc2s(const __nv_bfloat16* __restrict__ qt, int H,
                                                       const __nv_bfloat16* __restrict__ lat, const KvMap* __restrict__ kvm,
                                                       const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                       const int* __restrict__ tok_idx, int tok_ld, float* __restrict__ part,
                                                       float* __restrict__ ml, int nch, int chl) {
  mla_attn_tc2_body<true>(qt, H, lat, kvm, pos, tok_cnt, tok_idx, tok_ld, nullptr, part, ml, nch, chl);
}

// combine the chunks of a row: o_lat[r][h] = sum_c O_c e^(m_c - M) / sum_c l_c e^(m_c - M). grid (H, R), block 128
__device__ __forceinline__ void mla_attn_combine_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ part, const float* __restrict__ ml, int H, int nch,
                                 const int* __restrict__ pos, const int* __restrict__ tok_cnt, float* __restrict__ olat,
                                 int chl) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, t = mega::t128();
  const int n = tok_cnt ? tok_cnt[r] : pos[r] + 1;
  const int nc = min(nch, (n + chl - 1) / chl);
  float M = -INFINITY;
  for (int c = 0; c < nc; c++) M = fmaxf(M, ml[(((size_t)r * nch + c) * H + h) * 2]);
  float L = 0.f, acc[4] = {};
  for (int c = 0; c < nc; c++) {
    const size_t b = ((size_t)r * nch + c) * H + h;
    const float e = __expf(ml[b * 2] - M);
    L = fmaf(ml[b * 2 + 1], e, L);
#pragma unroll
    for (int k = 0; k < 4; k++) acc[k] = fmaf(part[b * LAT + t + 128 * k], e, acc[k]);
  }
#pragma unroll
  for (int k = 0; k < 4; k++) olat[((size_t)r * H + h) * LAT + t + 128 * k] = acc[k] / L;
}
__global__ void mla_attn_combine(const float* __restrict__ part, const float* __restrict__ ml, int H, int nch,
                                 const int* __restrict__ pos, const int* __restrict__ tok_cnt, float* __restrict__ olat,
                                 int chl) {
  mla_attn_combine_body(blockIdx, gridDim, part, ml, H, nch, pos, tok_cnt, olat, chl);
}

// absorbed value: out[r][h*256 + d] = sum_j Wv[h][d][j] olat[r][h][j] -> f16 (o_proj input). Each warp: 4 consecutive d
// (4 weight rows of 1 KB in flight). grid (H, QKD / 32), block 256
__device__ __forceinline__ void mla_absorb_v_body(const uint3 blockIdx, const dim3 gridDim, const __nv_bfloat16* __restrict__ wv, const float* __restrict__ olat, int R, int H,
                             __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, d0 = blockIdx.y * 32 + (threadIdx.x >> 5) * 4, lane = threadIdx.x & 31;
  uint4 a[4], b[4];
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const __nv_bfloat16* wr = wv + ((size_t)h * QKD + d0 + u) * LAT + lane * 16;
    a[u] = __ldcs(reinterpret_cast<const uint4*>(wr)); b[u] = __ldcs(reinterpret_cast<const uint4*>(wr + 8));
  }
  float w[4][16];
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a[u]);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b[u]);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 f = __bfloat1622float2(a2[e]); w[u][2 * e] = f.x; w[u][2 * e + 1] = f.y;
      f = __bfloat1622float2(b2[e]); w[u][8 + 2 * e] = f.x; w[u][8 + 2 * e + 1] = f.y;
    }
  }
  for (int r = 0; r < R; r++) {
    const float* orow = olat + ((size_t)r * H + h) * LAT + lane * 16;
    float o[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) { const float4 v = *reinterpret_cast<const float4*>(orow + e); o[e] = v.x; o[e + 1] = v.y; o[e + 2] = v.z; o[e + 3] = v.w; }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      float acc = 0.f;
#pragma unroll
      for (int e = 0; e < 16; e++) acc = fmaf(w[u][e], o[e], acc);
      acc = warp_sum(acc);
      if (lane == 0) out[(size_t)r * H * QKD + h * QKD + d0 + u] = __float2half(acc);
    }
  }
}
__global__ void mla_absorb_v(const __nv_bfloat16* __restrict__ wv, const float* __restrict__ olat, int R, int H,
                             __half* __restrict__ out) {
  mla_absorb_v_body(blockIdx, gridDim, wv, olat, R, H, out);
}

// ---- DSA indexer (§6.4), sparse regime (nb = (pos+1)/4 > 512 complete pools) ----
constexpr int IDX_TOPK = 512;      // pools (= 2048 tokens)
constexpr int TOK_LD = 2056;       // >= 4 * IDX_TOPK + 3
constexpr int IDX_T = 256;         // idx_select threads (the tail pool needs <= 4)
constexpr size_t IDX_SCORES_SMEM = (size_t)(IH * ID + IH) * 4;   // iq, w (idx_scores_body)

// I[b] = sum_h wgt[h] * relu((iq_h . K_b) / sqrt(128)) for the row's complete pools b < nb. iq: indexer queries
// (q_all columns qoff .. qoff + 32*128). grid (ceil(max nb / 128), R), block 128 (one pool per thread)
__device__ __forceinline__ void idx_scores_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ q, int ldq, int qoff, const float* __restrict__ wgt,
                                                  const __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm, const int* __restrict__ pos,
                                                  float* __restrict__ sc, int sc_ld, unsigned char* smem) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, tid = mega::t128(), p = pos[r], nb = (p + 1) >> 2;
  if (nb <= IDX_TOPK || blockIdx.x * 128 >= nb) return;
  float (*iq)[ID] = reinterpret_cast<float (*)[ID]>(smem);   // smem: IDX_SCORES_SMEM bytes (this body's own, per half)
  float* w = reinterpret_cast<float*>(smem + IH * ID * 4);
  for (int i = tid; i < IH * ID; i += 128) iq[i / ID][i % ID] = q[(size_t)r * ldq + qoff + i];
  if (tid < IH) w[tid] = wgt[r * IH + tid];
  mega::sync128();
  const int b = blockIdx.x * 128 + tid;
  if (b >= nb) return;
  const __nv_bfloat16* K = kpool + kv_kp(kvm, row_slot(pos, r), b);
  float acc[IH];
#pragma unroll
  for (int h = 0; h < IH; h++) acc[h] = 0.f;
  for (int d = 0; d < ID; d += 4) {
    const uint2 kr = *reinterpret_cast<const uint2*>(K + d);
    const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x)),
                 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
    const float4 k4 = make_float4(ka.x, ka.y, kb2.x, kb2.y);
#pragma unroll
    for (int h = 0; h < IH; h++)
      acc[h] = fmaf(iq[h][d], k4.x, fmaf(iq[h][d + 1], k4.y, fmaf(iq[h][d + 2], k4.z, fmaf(iq[h][d + 3], k4.w, acc[h]))));
  }
  float I = 0.f;
#pragma unroll
  for (int h = 0; h < IH; h++) I = fmaf(w[h], fmaxf(acc[h] * 0.08838834764831845f, 0.f), I);
  sc[(size_t)r * sc_ld + b] = I;
}
__global__ void __launch_bounds__(128) idx_scores(const float* __restrict__ q, int ldq, int qoff, const float* __restrict__ wgt,
                                                  const __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm, const int* __restrict__ pos,
                                                  float* __restrict__ sc, int sc_ld) {
  __shared__ __align__(16) unsigned char sm[IDX_SCORES_SMEM];
  idx_scores_body(blockIdx, gridDim, q, ldq, qoff, wgt, kpool, kvm, pos, sc, sc_ld, sm);
}

// Indexer scores on the tensor cores (prefill): sc[r][b] = sum_h w[r][h] relu(q[r][h] . K[b] / sqrt(128)) for 4 rows x one
// page of 128 pooled keys per block, q and K as bf16 (fp32 accumulation). Warp w: heads 16 (w & 1) .. of row w >> 1 against
// the page's 128 keys (16 n8 tiles, 8 k16 steps); the head sum in registers + shuffles, the two warps of a row through
// shared memory. Rows of one sequence (one slot). grid (pooled keys / 128, rows / 4), block 256, smem IDX_TC_SMEM
constexpr int IDX_TC_LD = ID + 8;
constexpr size_t IDX_TC_SMEM = (size_t)2 * 128 * IDX_TC_LD * 2 + 4 * 128 * 4 + 4 * IH * 4;
__global__ void __launch_bounds__(256) idx_scores_tc(const float* __restrict__ q, int ldq, int qoff, const float* __restrict__ wgt,
                                                     const __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm,
                                                     const int* __restrict__ pos, int R, float* __restrict__ sc, int sc_ld) {
  extern __shared__ __align__(16) unsigned char smraw[];
  __nv_bfloat16* Qs = reinterpret_cast<__nv_bfloat16*>(smraw);   // [4 rows * 32 heads][IDX_TC_LD]
  __nv_bfloat16* Ks = Qs + 128 * IDX_TC_LD;                      // [128 keys][IDX_TC_LD]
  float* red = reinterpret_cast<float*>(Ks + 128 * IDX_TC_LD);   // [4][128]
  float* ws = red + 4 * 128;                                     // [4][IH]
  const int b0 = blockIdx.x * 128, r0 = blockIdx.y * 4, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int nb_max = 0;
  for (int i = 0; i < 4; i++)
    if (r0 + i < R) { const int nb = (pos[r0 + i] + 1) >> 2; if (nb > IDX_TOPK) nb_max = max(nb_max, nb); }
  if (b0 >= nb_max) return;
  const __nv_bfloat16* K = kpool + kv_kp(kvm, row_slot(pos, r0), b0);   // one page: 128 keys x ID contiguous
  for (int i = tid; i < 128 * ID / 4; i += 256) {
    const int key = i / (ID / 4), d = (i % (ID / 4)) * 4;
    *reinterpret_cast<uint2*>(Ks + key * IDX_TC_LD + d) = *reinterpret_cast<const uint2*>(K + (size_t)key * ID + d);
    const int rr = key >> 5, h = key & 31;   // the same index range covers the 128 q rows (4 rows x 32 heads)
    const int r = min(r0 + rr, R - 1);
    const float4 q4 = *reinterpret_cast<const float4*>(q + (size_t)r * ldq + qoff + h * ID + d);
    *reinterpret_cast<__nv_bfloat162*>(Qs + key * IDX_TC_LD + d) = __floats2bfloat162_rn(q4.x, q4.y);
    *reinterpret_cast<__nv_bfloat162*>(Qs + key * IDX_TC_LD + d + 2) = __floats2bfloat162_rn(q4.z, q4.w);
  }
  for (int i = tid; i < 4 * 128; i += 256) red[i] = 0.f;
  if (tid < 4 * IH) ws[tid] = r0 + tid / IH < R ? wgt[(size_t)(r0 + tid / IH) * IH + tid % IH] : 0.f;
  __syncthreads();
  const int mi = lane >> 3, rr8 = lane & 7, g = lane >> 2, t = lane & 3, row = w >> 1, hb = (w & 1) * 16;
  uint32_t a[ID / 16][4];
  {
    const uint32_t ab = (uint32_t)__cvta_generic_to_shared(Qs) +
                        (uint32_t)(((w * 16 + (mi & 1) * 8 + rr8) * IDX_TC_LD + (mi >> 1) * 8) * 2);
#pragma unroll
    for (int k = 0; k < ID / 16; k++) ldsm4(ab + (uint32_t)(k * 16 * 2), a[k][0], a[k][1], a[k][2], a[k][3]);
  }
  const float wl = ws[row * IH + hb + g], wh = ws[row * IH + hb + g + 8];
  const uint32_t kb = (uint32_t)__cvta_generic_to_shared(Ks) + (uint32_t)((((mi >> 1) * 8 + rr8) * IDX_TC_LD + (mi & 1) * 8) * 2);
#pragma unroll 2
  for (int p = 0; p < 8; p++) {   // pairs of n8 tiles: keys 16 p .. 16 p + 15
    float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < ID / 16; k++) {
      uint32_t b0r, b1r, b2r, b3r;
      ldsm4(kb + (uint32_t)((p * 16 * IDX_TC_LD + k * 16) * 2), b0r, b1r, b2r, b3r);
      mma_bf16(c0, a[k], b0r, b1r);
      mma_bf16(c1, a[k], b2r, b3r);
    }
    const float sc8 = 0.08838834764831845f;
    float v[4];   // keys 16p + 2t, +1 (tile 0) and 16p + 8 + 2t, +1 (tile 1): this lane's two heads summed
    v[0] = wl * fmaxf(c0[0] * sc8, 0.f) + wh * fmaxf(c0[2] * sc8, 0.f);
    v[1] = wl * fmaxf(c0[1] * sc8, 0.f) + wh * fmaxf(c0[3] * sc8, 0.f);
    v[2] = wl * fmaxf(c1[0] * sc8, 0.f) + wh * fmaxf(c1[2] * sc8, 0.f);
    v[3] = wl * fmaxf(c1[1] * sc8, 0.f) + wh * fmaxf(c1[3] * sc8, 0.f);
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
    if (g == 0) {   // two warps per row: commutative two-term sums (deterministic)
      atomicAdd(&red[row * 128 + p * 16 + 2 * t], v[0]);
      atomicAdd(&red[row * 128 + p * 16 + 2 * t + 1], v[1]);
      atomicAdd(&red[row * 128 + p * 16 + 8 + 2 * t], v[2]);
      atomicAdd(&red[row * 128 + p * 16 + 8 + 2 * t + 1], v[3]);
    }
  }
  __syncthreads();
  for (int i = tid; i < 4 * 128; i += 256) {
    const int rr = i >> 7, j = i & 127, r = r0 + rr;
    if (r >= R) continue;
    const int nb = (pos[r] + 1) >> 2;
    if (nb > IDX_TOPK && b0 + j < nb) sc[(size_t)r * sc_ld + b0 + j] = red[i];
  }
}

// Indexer queries of a row block as bf16 for idx_scores_tc2: q16[r][h * ID + d] = q[r][qoff + h * ID + d].  grid R, 256
__global__ void idx_q16(const float* __restrict__ q, int ldq, int qoff, __nv_bfloat16* __restrict__ q16) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x * 4; i < IH * ID; i += 256 * 4) {
    const float4 v = *reinterpret_cast<const float4*>(q + (size_t)r * ldq + qoff + i);
    *reinterpret_cast<__nv_bfloat162*>(q16 + (size_t)r * IH * ID + i) = __floats2bfloat162_rn(v.x, v.y);
    *reinterpret_cast<__nv_bfloat162*>(q16 + (size_t)r * IH * ID + i + 2) = __floats2bfloat162_rn(v.z, v.w);
  }
}

// Indexer scores, tiled (prefill): block = 8 rows (256 q rows: 8 x 32 heads) x one page of 128 pooled keys; warp w owns
// row w (its 32 heads = 2 m16 tiles) against the 128 keys (16 n8 tiles), so the head sum stays in the warp (registers +
// shuffles). The ID = 128 query / key dims are staged in two halves of 64 (cp.async; q16 rows and the page's bf16 keys).
// grid (pooled keys / 128, rows / 8), block 256, smem IDX_TC2_SMEM
constexpr int IX2_LD = 64 + 8;
constexpr size_t IDX_TC2_SMEM = (size_t)(256 + 128) * IX2_LD * 2;
__global__ void __launch_bounds__(256) idx_scores_tc2(const __nv_bfloat16* __restrict__ q16, const float* __restrict__ wgt,
                                                      const __nv_bfloat16* __restrict__ kpool, const KvMap* __restrict__ kvm,
                                                      const int* __restrict__ pos, int R, float* __restrict__ sc, int sc_ld) {
  extern __shared__ __align__(16) unsigned char smraw[];
  __nv_bfloat16* Qs = reinterpret_cast<__nv_bfloat16*>(smraw);   // [256 q rows][IX2_LD]
  __nv_bfloat16* Ks = Qs + 256 * IX2_LD;                         // [128 keys][IX2_LD]
  const int b0 = blockIdx.x * 128, r0 = blockIdx.y * 8, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int nb_max = 0;
  for (int i = 0; i < 8; i++)
    if (r0 + i < R) { const int nb = (pos[r0 + i] + 1) >> 2; if (nb > IDX_TOPK) nb_max = max(nb_max, nb); }
  if (b0 >= nb_max) return;
  const __nv_bfloat16* K = kpool + kv_kp(kvm, row_slot(pos, r0), b0);
  const int mi = lane >> 3, rr8 = lane & 7, g = lane >> 2, t = lane & 3, r = r0 + w;
  float acc[2][16][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int j = 0; j < 16; j++) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
  for (int half = 0; half < 2; half++) {
    if (half) __syncthreads();   // the first half's tiles are no longer read
    for (int i = tid; i < 256 * 8; i += 256) {   // q: 256 rows x 64 dims = 8 pieces of 16 B per row
      const int qr = i >> 3, pc = i & 7, rq = min(r0 + (qr >> 5), R - 1);
      fp4::cp_async16(Qs + qr * IX2_LD + pc * 8, q16 + (size_t)rq * IH * ID + (qr & 31) * ID + half * 64 + pc * 8, 16);
    }
    for (int i = tid; i < 128 * 8; i += 256) {
      const int key = i >> 3, pc = i & 7;
      fp4::cp_async16(Ks + key * IX2_LD + pc * 8, K + (size_t)key * ID + half * 64 + pc * 8, 16);
    }
    fp4::cp_async_commit();
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    uint32_t a[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const uint32_t ab = (uint32_t)__cvta_generic_to_shared(Qs) +
                          (uint32_t)(((w * 32 + m * 16 + (mi & 1) * 8 + rr8) * IX2_LD + (mi >> 1) * 8) * 2);
#pragma unroll
      for (int k = 0; k < 4; k++) ldsm4(ab + (uint32_t)(k * 16 * 2), a[m][k][0], a[m][k][1], a[m][k][2], a[m][k][3]);
    }
    const uint32_t kb = (uint32_t)__cvta_generic_to_shared(Ks) + (uint32_t)((((mi >> 1) * 8 + rr8) * IX2_LD + (mi & 1) * 8) * 2);
#pragma unroll
    for (int p = 0; p < 8; p++)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint32_t b0r, b1r, b2r, b3r;
        ldsm4(kb + (uint32_t)((p * 16 * IX2_LD + k * 16) * 2), b0r, b1r, b2r, b3r);
#pragma unroll
        for (int m = 0; m < 2; m++) {
          mma_bf16(acc[m][2 * p], a[m][k], b0r, b1r);
          mma_bf16(acc[m][2 * p + 1], a[m][k], b2r, b3r);
        }
      }
  }
  if (r >= R) return;
  const int nb = (pos[r] + 1) >> 2;
  if (nb <= IDX_TOPK) return;
  const float* wr = wgt + (size_t)r * IH;
  const float w0 = wr[g], w1 = wr[g + 8], w2 = wr[16 + g], w3 = wr[24 + g], s8 = 0.08838834764831845f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    float v0 = w0 * fmaxf(acc[0][j][0] * s8, 0.f) + w1 * fmaxf(acc[0][j][2] * s8, 0.f) +
               w2 * fmaxf(acc[1][j][0] * s8, 0.f) + w3 * fmaxf(acc[1][j][2] * s8, 0.f);
    float v1 = w0 * fmaxf(acc[0][j][1] * s8, 0.f) + w1 * fmaxf(acc[0][j][3] * s8, 0.f) +
               w2 * fmaxf(acc[1][j][1] * s8, 0.f) + w3 * fmaxf(acc[1][j][3] * s8, 0.f);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { v0 += __shfl_xor_sync(0xffffffffu, v0, o); v1 += __shfl_xor_sync(0xffffffffu, v1, o); }
    const int b = b0 + j * 8 + 2 * t;
    if (g == 0) {
      if (b < nb) sc[(size_t)r * sc_ld + b] = v0;
      if (b + 1 < nb) sc[(size_t)r * sc_ld + b + 1] = v1;
    }
  }
}

__device__ __forceinline__ unsigned ord_key(float f) {   // monotone: larger float -> larger key
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// token list per row: dense rows (nb <= 512) attend 0..pos; sparse rows the top-512 pools by score (ties -> lower pool
// index), in ascending pool order, then the incomplete tail pool 4*nb .. pos. grid R, block IDX_T (256)
__device__ __forceinline__ void idx_select_body(const uint3 blockIdx, const dim3 gridDim, const float* __restrict__ sc, int sc_ld, const int* __restrict__ pos,
                                                   int* __restrict__ tok_cnt, int* __restrict__ tok_idx) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, p = pos[r], nb = (p + 1) >> 2;
  int* out = tok_idx + (size_t)r * TOK_LD;
  if (nb <= IDX_TOPK) {
    for (int i = tid; i <= p; i += IDX_T) out[i] = i;
    if (tid == 0) tok_cnt[r] = p + 1;
    return;
  }
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_k;
  __shared__ int scan[IDX_T];
  const float* v = sc + (size_t)r * sc_ld;
  unsigned prefix = 0, mask = 0, k = IDX_TOPK;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += IDX_T) hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += IDX_T) {
      const unsigned key = ord_key(v[b]);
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
    }
    __syncthreads();
    prefix = s_prefix; k = s_k;
    mask |= 255u << shift;
  }
  // prefix = key of the 512th largest score; take every key > prefix and the first k (by index) keys == prefix
  const int per = (nb + IDX_T - 1) / IDX_T, b0 = tid * per, b1 = min(nb, b0 + per);
  int eq = 0;
  for (int b = b0; b < b1; b++) eq += ord_key(v[b]) == prefix;
  scan[tid] = eq;
  __syncthreads();
  for (int o = 1; o < IDX_T; o <<= 1) {   // inclusive scan (Hillis-Steele)
    const int a = tid >= o ? scan[tid - o] : 0;
    __syncthreads();
    scan[tid] += a;
    __syncthreads();
  }
  int eq_before = scan[tid] - eq, sel = 0;
  for (int b = b0, e = eq_before; b < b1; b++) {
    const unsigned key = ord_key(v[b]);
    sel += key > prefix || (key == prefix && e++ < (int)k);
  }
  __syncthreads();
  scan[tid] = sel;
  __syncthreads();
  for (int o = 1; o < IDX_T; o <<= 1) {
    const int a = tid >= o ? scan[tid - o] : 0;
    __syncthreads();
    scan[tid] += a;
    __syncthreads();
  }
  int at = scan[tid] - sel;
  for (int b = b0, e = eq_before; b < b1; b++) {
    const unsigned key = ord_key(v[b]);
    if (key > prefix || (key == prefix && e++ < (int)k)) {
#pragma unroll
      for (int j = 0; j < 4; j++) out[4 * at + j] = 4 * b + j;
      at++;
    }
  }
  const int tail = p + 1 - 4 * nb;
  if (tid < tail) out[4 * IDX_TOPK + tid] = 4 * nb + tid;
  if (tid == 0) tok_cnt[r] = 4 * IDX_TOPK + tail;
}
__global__ void __launch_bounds__(IDX_T) idx_select(const float* __restrict__ sc, int sc_ld, const int* __restrict__ pos,
                                                   int* __restrict__ tok_cnt, int* __restrict__ tok_idx) {
  idx_select_body(blockIdx, gridDim, sc, sc_ld, pos, tok_cnt, tok_idx);
}

// pairs of a dense MLP run through the grouped MoE kernels: every row one pair of expert 0 with weight 1. grid ceil(R/256)
__global__ void dense_pairs(int R, int* __restrict__ pair_expert, float* __restrict__ pair_w) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r < R) { pair_expert[r] = 0; pair_w[r] = 1.f; }
}

// ---- dense clamped SwiGLU on [R][gate I | up I] rows -> f16 [R][I]; and y += a. grid (ceil(I/256), R)
__global__ void swiglu_rows(const float* __restrict__ gu, int I, float limit, __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  if (j >= I) return;
  const float g = fminf(gu[(size_t)r * 2 * I + j], limit), u = fminf(fmaxf(gu[(size_t)r * 2 * I + I + j], -limit), limit);
  out[(size_t)r * I + j] = __float2half(ops::siluf(g) * u);
}
__global__ void add_rows(float* __restrict__ y, const float* __restrict__ a, int n) {
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] += a[i];
}

// ---- router GEMV (bf16 weights, f16 rows, fp32 out: one warp per expert, as ops::bf16_gemv) fused with the routing:
// the last block to finish routes every row (warp r = row r, route_row_warp) and builds the expert union.
// grid ceil(E / 8), block 256 (R <= 16: a warp routes rows r, r + 8)
__device__ __forceinline__ void route_row_warp(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K,
                                               float scale, int shared_id, float shared_w, int r, int* __restrict__ pair_expert,
                                               float* __restrict__ pair_w, int ld);
constexpr int ROUTER_EPB = 8;   // router logits: experts per block (one warp each)

// router logits (decode, 256 threads): one warp per expert, weights read along K (measured faster than holding them
// in registers before the PDL wait: 23 vs 35 us). Rows in groups of ROUTER_RG (blockIdx.y): every warp re-reads its
// rows' activations, which at 32 rows (256 KB) no longer stay in L1. grid (ceil(E / ROUTER_EPB), ceil(R / ROUTER_RG))
constexpr int ROUTER_RG = 8;
template <int R>
__device__ __forceinline__ void router_logits_body(const uint3 blockIdx, const __nv_bfloat16* __restrict__ Wt,
                                                   const __half* __restrict__ x, float* __restrict__ logits, int E) {
  pdl_trigger(); pdl_wait();
  constexpr int RG = R < ROUTER_RG ? R : ROUTER_RG;
  const int n = blockIdx.x * ROUTER_EPB + (threadIdx.x >> 5), lane = threadIdx.x & 31, r0 = blockIdx.y * RG;
  if (n >= E) return;
  float acc[RG] = {};
  const __nv_bfloat16* wr = Wt + (size_t)n * D;
  uint4 wall[D / 256];   // the warp's whole weight row in flight at once (16 x 16 B per lane)
#pragma unroll
  for (int i = 0; i < D / 256; i++) wall[i] = __ldcs(reinterpret_cast<const uint4*>(wr + lane * 8 + i * 256));
#pragma unroll
  for (int i = 0; i < D / 256; i++) {
    const int k = lane * 8 + i * 256;
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wall[i]);
#pragma unroll
    for (int r = 0; r < RG; r++) {
      if (R % RG != 0 && r0 + r >= R) break;
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * D + k);
      const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(w2[q]), b = __half22float2(x2[q]);
        acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RG; r++) {
    if (R % RG != 0 && r0 + r >= R) break;
    const float v = warp_sum(acc[r]);
    if (lane == 0) logits[(size_t)(r0 + r) * E + n] = v;
  }
}

// routing of every row (warp r = row r) + the expert union, once all logits are written (256 threads, one block)
template <int R>
__device__ __forceinline__ void router_select_body(const float* __restrict__ logits, const float* __restrict__ bias, int E,
                                                   int K, float scale, int shared_id, float shared_w,
                                                   int* __restrict__ pair_expert, float* __restrict__ pair_w,
                                                   int* __restrict__ n_slots, int* __restrict__ slot_expert,
                                                   float* __restrict__ slot_w, int* __restrict__ row_slot) {
  const int wp = threadIdx.x >> 5;
  for (int r = wp; r < R; r += 8)   // 8 warps; batched steps of up to 32 rows take several rows per warp
    route_row_warp(logits, bias, E, K, scale, shared_id, shared_w, r, pair_expert, pair_w, E);
  __syncthreads();
  {
    // the union in expert-id order from per-expert flags (a serial first-seen dedupe costs ~100 us at 32 rows); the
    // slot order does not enter any row's sums (gemv per (slot, row), post in the row's pair order)
    __shared__ int slot_of[512];   // E <= 512: flag, then slot index
    __shared__ int wsum[8];
    const int tid = threadIdx.x, K1 = K + 1;
    for (int e = tid; e < 512; e += 256) slot_of[e] = 0;
    __syncthreads();
    for (int i = tid; i < R * K; i += 256) slot_of[pair_expert[(i / K) * K1 + i % K]] = 1;
    __syncthreads();
    const int f0 = slot_of[2 * tid], f1 = slot_of[2 * tid + 1];
    int v = f0 + f1, inc = v;   // inclusive scan over the 256 thread pairs
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, inc, o); if ((tid & 31) >= o) inc += u; }
    if ((tid & 31) == 31) wsum[wp] = inc;
    __syncthreads();
    int base = 0, n = 0;
    for (int w = 0; w < 8; w++) { if (w < wp) base += wsum[w]; n += wsum[w]; }
    const int ex = base + inc - v;
    __syncthreads();   // all flags read
    if (f0) { slot_of[2 * tid] = ex; slot_expert[ex] = 2 * tid; }
    if (f1) { slot_of[2 * tid + 1] = ex + f0; slot_expert[ex + f0] = 2 * tid + 1; }
    if (tid == 0) { slot_expert[n] = shared_id; *n_slots = n + 1; }
    for (int i = tid; i < (n + 1) * R; i += 256) slot_w[i] = 0.f;
    __syncthreads();
    for (int i = tid; i < R * K1; i += 256) {
      const int r = i / K1, k = i % K1;
      const int slot = k < K ? slot_of[pair_expert[i]] : n;
      row_slot[i] = slot;
      slot_w[slot * R + r] = pair_w[i];
    }
  }
}

// both in one kernel: the last block to finish its logits routes (cnt: zero-initialized, reset by that block)
template <int R>
__global__ void router_route(const __nv_bfloat16* __restrict__ Wt, const __half* __restrict__ x, float* __restrict__ logits,
                             const float* __restrict__ bias, int E, int K, float scale, int shared_id, float shared_w,
                             int* __restrict__ pair_expert, float* __restrict__ pair_w, unsigned* __restrict__ cnt,
                             int* __restrict__ n_slots, int* __restrict__ slot_expert, float* __restrict__ slot_w,
                             int* __restrict__ row_slot) {
  router_logits_body<R>(blockIdx, Wt, x, logits, E);
  __shared__ bool last;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x == 0) *cnt = 0;
  router_select_body<R>(logits, bias, E, K, scale, shared_id, shared_w, pair_expert, pair_w, n_slots, slot_expert, slot_w,
                        row_slot);
}


// ---- router (§7.2): sigmoid scores, top-K by score + correction bias (ties -> lower id), weights = unbiased scores
// renormalised x scale. Pairs [R][K+1]: the last entry is the shared expert (id shared_id, weight 1). union_cnt (decode):
// the last block builds the expert union (moe::build_union_warp). grid R, block 512 (E <= 512)
__device__ __forceinline__ void route_row_warp(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K,
                                               float scale, int shared_id, float shared_w, int r, int* __restrict__ pair_expert,
                                               float* __restrict__ pair_w, int ld) {   // ld: logits row stride
  const int lane = threadIdx.x & 31;
  constexpr int PER = 16;
  float ch[PER], sc[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int e = lane + 32 * i;
    const float lg = e < E ? __ldcg(logits + (size_t)r * ld + e) : 0.f;
    sc[i] = e < E ? sigmoidf(lg) : 0.f;
    ch[i] = e < E ? sc[i] + bias[e] : -INFINITY;
  }
  float wsum = 0.f, wk[8];
  int pk[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    if (k >= K) break;
    float bv = -INFINITY, bs = 0.f; int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < PER; i++) if (ch[i] > bv) { bv = ch[i]; bi = lane + 32 * i; bs = sc[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const float os = __shfl_xor_sync(0xffffffffu, bs, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
    }
#pragma unroll
    for (int i = 0; i < PER; i++) if (lane + 32 * i == bi) ch[i] = -INFINITY;
    pk[k] = bi; wk[k] = bs; wsum += bs;
  }
  if (lane < K) {
    float wv = 0.f; int pv = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k == lane) { wv = wk[k]; pv = pk[k]; }
    pair_expert[r * (K + 1) + lane] = pv;
    pair_w[r * (K + 1) + lane] = wv / (wsum + 1e-20f) * scale;
  }
  if (lane == 0) { pair_expert[r * (K + 1) + K] = shared_id; pair_w[r * (K + 1) + K] = shared_w; }
  __syncwarp();
}

__global__ void route_sigmoid(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K, float scale,
                              int shared_id, float shared_w, int* __restrict__ pair_expert, float* __restrict__ pair_w, int ld) {
  pdl_trigger(); pdl_wait();
  route_row_warp(logits, bias, E, K, scale, shared_id, shared_w, blockIdx.x, pair_expert, pair_w, ld);
}

// ---- absorbed-MLA projections on tensor cores (prefill): per-head layouts for f16w::launch_tile
// q_all rows (fp32, row stride ldq, head h at columns h*256) -> f16 [H][R][256]. grid (H, R), block 64
__global__ void heads_q16(const float* __restrict__ q, int ldq, int R, __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float4 v = *reinterpret_cast<const float4*>(q + (size_t)r * ldq + h * QKD + t * 4);
  __half2* o = reinterpret_cast<__half2*>(out + ((size_t)h * R + r) * QKD + t * 4);
  o[0] = __floats2half2_rn(v.x, v.y); o[1] = __floats2half2_rn(v.z, v.w);
}
// fp32 [H][R][512] -> bf16 qt [R][H][512] * 1/16. grid (H, R), block 128
__global__ void heads_qt(const float* __restrict__ in, int R, int H, __nv_bfloat16* __restrict__ qt) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float4 v = *reinterpret_cast<const float4*>(in + ((size_t)h * R + r) * LAT + t * 4);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(qt + ((size_t)r * H + h) * LAT + t * 4);
  o[0] = __floats2bfloat162_rn(v.x * 0.0625f, v.y * 0.0625f); o[1] = __floats2bfloat162_rn(v.z * 0.0625f, v.w * 0.0625f);
}
// olat fp32 [R][H][512] -> f16 [H][R][512]. grid (H, R), block 128
__global__ void heads_olat16(const float* __restrict__ olat, int R, int H, __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float4 v = *reinterpret_cast<const float4*>(olat + ((size_t)r * H + h) * LAT + t * 4);
  __half2* o = reinterpret_cast<__half2*>(out + ((size_t)h * R + r) * LAT + t * 4);
  o[0] = __floats2half2_rn(v.x, v.y); o[1] = __floats2half2_rn(v.z, v.w);
}
// fp32 [H][R][256] -> f16 [R][H*256] (o_proj input). grid (H, R), block 64
__global__ void heads_out16(const float* __restrict__ in, int R, int H, __half* __restrict__ out) {
  pdl_trigger(); pdl_wait();
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float4 v = *reinterpret_cast<const float4*>(in + ((size_t)h * R + r) * QKD + t * 4);
  __half2* o = reinterpret_cast<__half2*>(out + (size_t)r * H * QKD + h * QKD + t * 4);
  o[0] = __floats2half2_rn(v.x, v.y); o[1] = __floats2half2_rn(v.z, v.w);
}

}  // namespace ve::glm
