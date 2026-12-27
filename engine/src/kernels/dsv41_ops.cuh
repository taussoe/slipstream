#pragma once
// DeepSeek-V4.1-Flash kernels (research/21; reference engine/ref/dsv41/model.py). First version: correct before fast.
// Rounding follows the reference: GEMM outputs, norms, RoPE and stream writes round to bf16 (bfr) where the reference
// returns bf16 tensors; everything in between is fp32. Activations that feed MXFP8 GEMMs are stored as f16 holding
// bf16-rounded values (exact), so the engine's per-32 activation quantizer sees the reference's bf16 inputs.
#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "comm/comm_dev.cuh"
#include "kernels/pdl.cuh"
#include <cuda_fp8.h>

namespace ve::ds {

constexpr int D = 5120, HC = 4, NMIX = 24, LAT = 512, RD = 64, QL = 1280, IH = 32, IHD = 128, NE = 384, TOPK = 6;
constexpr int WIN = 128, ITOPK = 512, CBLK = 8, CTOPK = 2048;
// the window ring keeps RING >= WIN + 16 positions: rows of a draft-verify step that are rejected (up to 16) overwrite
// only positions no later row's window reaches
constexpr int RING = WIN + 16;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }

// RoPE tables (cos, sin) [slots][RD / 2]: a ring of the positions around the current step (Dsv41::rope_fill; rotated
// keys are cached, so no kernel looks far back) whose slot is position & g_rope_mask (default: a full table)
static __constant__ int g_rope_mask = 0x7FFFFFFF;
inline cudaError_t set_rope_mask(int m) { return cudaMemcpyToSymbol(g_rope_mask, &m, sizeof(int)); }
__device__ __forceinline__ size_t rope_row(int p) { return (size_t)(p & g_rope_mask) * (RD / 2); }

// sum over a 256-thread block (sh: >= 8 floats); every thread gets the result
__device__ __forceinline__ float block_sum256(float v, float* sh) {
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += sh[i];
  return s;
}
__device__ __forceinline__ float block_max256(float v, float* sh) {
  for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = sh[0];
#pragma unroll
  for (int i = 1; i < 8; i++) s = fmaxf(s, sh[i]);
  return s;
}

// 2^ceil(log2(v)), v > 0 normal (the reference's fast_round_scale)
__device__ __forceinline__ float pow2ceil(float v) {
  int e;
  const float m = frexpf(v, &e);
  return ldexpf(1.f, m == 0.5f ? e - 1 : e);
}
__device__ __forceinline__ float e4m3_rt(float x) { return float(__nv_fp8_e4m3(x)); }   // RNE, satfinite
// RNE onto the e2m1 grid (|x| <= 6), ties to the even code
__device__ __forceinline__ float e2m1_rt(float x) {
  const float a = fabsf(x);
  float r;
  if (a <= 0.25f) r = 0.f;          // tie 0.25 -> 0 (even)
  else if (a < 0.75f) r = 0.5f;
  else if (a <= 1.25f) r = 1.f;     // tie 0.75 -> 1, 1.25 -> 1
  else if (a < 1.75f) r = 1.5f;
  else if (a <= 2.5f) r = 2.f;      // tie 1.75 -> 2, 2.5 -> 2
  else if (a < 3.5f) r = 3.f;
  else if (a <= 5.f) r = 4.f;       // tie 3.5 -> 4, 5 -> 4
  else r = 6.f;
  return copysignf(r, x);
}

// ---------------------------------------------------------------- mHC

// h[r][k][:] = embed[tok[r]][:] for the 4 streams. grid R, block 256
// image-span rows: h[rows[i]][k][:] = img[i] for all hc streams (the vision tower's span replaces the image tokens'
// embeddings); flag[rows[i]] = 1 (the VL routing bias, the Engram gate). grid n, block 256
static __global__ void inject_rows(const bf16* __restrict__ img, const int* __restrict__ rows, bf16* __restrict__ h,
                                   uint8_t* __restrict__ flag) {
  const int r = rows[blockIdx.x];
  if (threadIdx.x == 0) flag[r] = 1;
  for (int d = threadIdx.x; d < D; d += 256) {
    const bf16 v = img[(size_t)blockIdx.x * D + d];
#pragma unroll
    for (int k = 0; k < HC; k++) h[((size_t)r * HC + k) * D + d] = v;
  }
}

static __global__ void embed4(const bf16* __restrict__ emb, const int* __restrict__ tok, bf16* __restrict__ h) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x;
  const bf16* e = emb + (size_t)tok[r] * D;
  for (int d = threadIdx.x; d < D; d += 256) {
    const bf16 v = e[d];
#pragma unroll
    for (int k = 0; k < HC; k++) h[((size_t)r * HC + k) * D + d] = v;
  }
}

// mHC mixes, split over K (one block per row read the 2 MB fn alone: 137 us a decode step): part[r][ks][25] =
// the 24 dots flat(h[r]) . fn[m] and the square sum over the ks-th 512 elements of flat(h[r]); hc_coef sums the
// MIX_KS parts. fn fp32 [24][4D]. grid (MIX_KS, R), block 128
constexpr int MIX_KS = HC * D / 512;
static __global__ void __launch_bounds__(128) hc_mix(const bf16* __restrict__ h, const float* __restrict__ fn,
                                              float* __restrict__ part) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float red[4][NMIX + 1];
  const int ks = blockIdx.x, r = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int i = ks * 512 + threadIdx.x * 4;
  const uint2 xv = *reinterpret_cast<const uint2*>(h + (size_t)r * HC * D + i);
  const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
  const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
  float acc[NMIX + 1];
  acc[NMIX] = x01.x * x01.x + x01.y * x01.y + x23.x * x23.x + x23.y * x23.y;
#pragma unroll
  for (int m = 0; m < NMIX; m++) {
    const float4 f = __ldg(reinterpret_cast<const float4*>(fn + (size_t)m * HC * D + i));
    acc[m] = x01.x * f.x + x01.y * f.y + x23.x * f.z + x23.y * f.w;
  }
#pragma unroll
  for (int m = 0; m <= NMIX; m++) {
    float v = acc[m];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[w][m] = v;
  }
  __syncthreads();
  if (threadIdx.x <= NMIX)
    part[((size_t)r * MIX_KS + ks) * (NMIX + 1) + threadIdx.x] =
        red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
}

// pre / post [R][4], comb [R][4][4] (comb[j][k]: from stream j into stream k) from hc_mix's parts: mix = dot *
// rsqrt(mean(flat(h)^2) + eps_n), then hc_split_sinkhorn with lane j * 4 + k holding c[j][k] (rows: lanes xor 1, 2;
// columns: xor 4, 8). grid R, block 32
__device__ __forceinline__ void hc_coef_body(int r, int lane, const float* __restrict__ part, const float* __restrict__ scale,
                                             const float* __restrict__ base, float eps_n, float eps, int iters,
                                             float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb) {
  float s = 0.f;
  if (lane <= NMIX)
    for (int ks = 0; ks < MIX_KS; ks++) s += part[((size_t)r * MIX_KS + ks) * (NMIX + 1) + lane];
  const float ssq = __shfl_sync(0xffffffffu, s, NMIX);
  const float mix = s * rsqrtf(ssq / (HC * D) + eps_n);
  if (lane < HC) pre[r * HC + lane] = 1.f / (1.f + expf(-(mix * scale[0] + base[lane]))) + eps;
  else if (lane < 2 * HC) post[r * HC + lane - HC] = 2.f / (1.f + expf(-(mix * scale[1] + base[lane])));
  const int L = lane & 15;   // c[j][k], j = L / 4, k = L % 4 (lanes 16..31 mirror 0..15)
  float c = __shfl_sync(0xffffffffu, mix, 2 * HC + L) * scale[2] + base[2 * HC + L];
  float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  c = expf(c - mx);
  float t = c + __shfl_xor_sync(0xffffffffu, c, 1);
  t += __shfl_xor_sync(0xffffffffu, t, 2);
  c = c / t + eps;
  for (int it = 0; it < iters; it++) {
    if (it > 0) {
      t = c + __shfl_xor_sync(0xffffffffu, c, 1);
      t += __shfl_xor_sync(0xffffffffu, t, 2);
      c /= t + eps;
    }
    t = c + __shfl_xor_sync(0xffffffffu, c, 4);
    t += __shfl_xor_sync(0xffffffffu, t, 8);
    c /= t + eps;
  }
  if (lane < HC * HC) comb[(size_t)r * HC * HC + lane] = c;
}
static __global__ void __launch_bounds__(32) hc_coef(const float* __restrict__ part, const float* __restrict__ scale,
                                              const float* __restrict__ base, float eps_n, float eps, int iters,
                                              float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  hc_coef_body(blockIdx.x, threadIdx.x, part, scale, base, eps_n, eps, iters, pre, post, comb);
}

// x = bf16(sum_k pre[k] h[k]); out = bf16(w * x * rsqrt(mean(x^2) + eps)) as f16 (and as bf16 if outb). w == null:
// no norm (the collapse only). Thread t: elements 8 t .. 8 t + 7 (16 B loads). grid R, block CN_T
constexpr int CN_T = D / 8;
__device__ __forceinline__ void collapse_body(int r, const bf16* __restrict__ h, const float* __restrict__ pre,
                                              const float* __restrict__ w, float eps, __half* __restrict__ out,
                                              bf16* __restrict__ outb, float* sh) {
  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
  float p[HC];
#pragma unroll
  for (int k = 0; k < HC; k++) p[k] = pre[r * HC + k];
  const bf16* x = h + (size_t)r * HC * D + 8 * t;
  float v[8] = {};
#pragma unroll
  for (int k = 0; k < HC; k++) {
    const uint4 u = *reinterpret_cast<const uint4*>(x + (size_t)k * D);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 f = __bfloat1622float2(b2[j]);
      v[2 * j] += p[k] * f.x;
      v[2 * j + 1] += p[k] * f.y;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) { v[j] = bfr(v[j]); ss += v[j] * v[j]; }
  float rs = 1.f;
  if (w) {
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) sh[wp] = ss;
    __syncthreads();
    if (wp == 0) {
      float a = lane < CN_T / 32 ? sh[lane] : 0.f;
      for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) sh[CN_T / 32] = a;
    }
    __syncthreads();
    rs = rsqrtf(sh[CN_T / 32] / D + eps);
    const float4 w0 = *reinterpret_cast<const float4*>(w + 8 * t), w1 = *reinterpret_cast<const float4*>(w + 8 * t + 4);
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = bfr(wv[j] * (v[j] * rs));
  }
  uint4 o16;
  __half2* h2 = reinterpret_cast<__half2*>(&o16);
#pragma unroll
  for (int j = 0; j < 4; j++) h2[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
  *reinterpret_cast<uint4*>(out + (size_t)r * D + 8 * t) = o16;
  if (outb) {
    uint4 ob;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
    for (int j = 0; j < 4; j++) b2[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
    *reinterpret_cast<uint4*>(outb + (size_t)r * D + 8 * t) = ob;
  }
}
static __global__ void __launch_bounds__(CN_T) hc_collapse_norm(const bf16* __restrict__ h, const float* __restrict__ pre,
                                                         const float* __restrict__ w, float eps, __half* __restrict__ out,
                                                         bf16* __restrict__ outb) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float sh[CN_T / 32 + 1];
  collapse_body(blockIdx.x, h, pre, w, eps, out, outb, sh);
}
// hc_coef (from hc_mix's parts: pre_out, post, comb) and hc_collapse_norm with the previous sub-block's pre_in (the
// lagged pre-mix: independent of this coef) in one launch. grid R, block CN_T
static __global__ void __launch_bounds__(CN_T) hc_coef_collapse(const float* __restrict__ part, const float* __restrict__ scale,
                                                         const float* __restrict__ base, float eps_n, float hc_eps, int iters,
                                                         float* __restrict__ pre_out, float* __restrict__ post,
                                                         float* __restrict__ comb, const bf16* __restrict__ h,
                                                         const float* __restrict__ pre_in, const float* __restrict__ w,
                                                         float eps, __half* __restrict__ out) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float sh[CN_T / 32 + 1];
  collapse_body(blockIdx.x, h, pre_in, w, eps, out, nullptr, sh);
  if (threadIdx.x < 32) hc_coef_body(blockIdx.x, threadIdx.x, part, scale, base, eps_n, hc_eps, iters, pre_out, post, comb);
}

// h[r][k] = bf16(post[k] * bf16(y[r]) + sum_j comb[j][k] h[r][j]), in place. grid (D / 256, R), block 256
static __global__ void hc_post(const float* __restrict__ y, const float* __restrict__ post, const float* __restrict__ comb,
                        bf16* __restrict__ h) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const float yv = bfr(y[(size_t)r * D + d]);
  bf16* x = h + (size_t)r * HC * D + d;
  float hv[HC];
#pragma unroll
  for (int j = 0; j < HC; j++) hv[j] = __bfloat162float(x[(size_t)j * D]);
  const float* c = comb + (size_t)r * HC * HC;
#pragma unroll
  for (int k = 0; k < HC; k++) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < HC; j++) s += c[j * HC + k] * hv[j];
    x[(size_t)k * D] = __float2bfloat16(post[r * HC + k] * yv + s);
  }
}

// hc_post and the next sub-block's hc_mix in one pass: the block writes h[r][:, d0 .. d0 + 128) and the mix parts of
// those 512 elements (part[r][blk]: MIX_KS = D / 128 parts, as hc_mix's 512-element chunks; hc_coef sums them).
// grid (D / 128, R), block 128
// cf.ctrl != nullptr: y is this rank's partial of an all-reduce posted before (Comm::allreduce_post); the kernel
// finishes it (rank-order sum with the peer's partial, as comm_finish) instead of a separate finish kernel. The fn
// columns (constant) load before the PDL wait and the peer's message, so their 2 MB read overlaps both
static __global__ void __launch_bounds__(128) hc_post_mix(const float* __restrict__ y, const float* __restrict__ post,
                                                   const float* __restrict__ comb, bf16* __restrict__ h,
                                                   const float* __restrict__ fn, float* __restrict__ part,
                                                   CommFinish cf = {}) {
  static_assert(D / 128 == MIX_KS, "hc_post_mix: one part per 128 columns");
  __shared__ float red[4][NMIX + 1];
  const int blk = blockIdx.x, r = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, d = blk * 128 + t;
  float fv[NMIX][HC];
#pragma unroll
  for (int m = 0; m < NMIX; m++)
#pragma unroll
    for (int j = 0; j < HC; j++) fv[m][j] = __ldg(fn + (size_t)m * HC * D + (size_t)j * D + d);
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  float yv;
  uint32_t seq = 0;
  if (cf.ctrl) {
    const float* rem = comm_finish_begin(cf, seq);
    yv = bfr(comm_sum(cf, y[(size_t)r * D + d], rem[(size_t)r * D + d]));
  } else {
    yv = bfr(y[(size_t)r * D + d]);
  }
  bf16* x = h + (size_t)r * HC * D + d;
  float hv[HC], nv[HC];
#pragma unroll
  for (int j = 0; j < HC; j++) hv[j] = __bfloat162float(x[(size_t)j * D]);
  const float* c = comb + (size_t)r * HC * HC;
#pragma unroll
  for (int k = 0; k < HC; k++) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < HC; j++) s += c[j * HC + k] * hv[j];
    nv[k] = bfr(post[r * HC + k] * yv + s);
    x[(size_t)k * D] = __float2bfloat16(nv[k]);
  }
  float acc[NMIX + 1];
  acc[NMIX] = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2] + nv[3] * nv[3];
#pragma unroll
  for (int m = 0; m < NMIX; m++) acc[m] = nv[0] * fv[m][0] + nv[1] * fv[m][1] + nv[2] * fv[m][2] + nv[3] * fv[m][3];
#pragma unroll
  for (int m = 0; m <= NMIX; m++) {
    float v = acc[m];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[w][m] = v;
  }
  __syncthreads();
  if (t <= NMIX) part[((size_t)r * MIX_KS + blk) * (NMIX + 1) + t] = red[0][t] + red[1][t] + red[2][t] + red[3][t];
  if (cf.ctrl) comm_finish_end(cf, seq);
}

// hc_post_mix for long steps: RB rows per block, the block's fn columns in registers once (per row the same sums in
// the same order). grid (D / 128, ceil(R / RB)), block 128
template <int RB>
// cf.ctrl != nullptr (decode): y is this rank's partial of an all-reduce posted before (Comm::allreduce_post); the kernel
// finishes it (the rank-order sum with the peer's partial, as comm_finish) instead of a finish kernel. The fn columns
// (constant) load before the PDL wait, so their read overlaps the predecessor and the peer's message
static __global__ void __launch_bounds__(128) hc_post_mix_rb(const float* __restrict__ y, const float* __restrict__ post,
                                                      const float* __restrict__ comb, bf16* __restrict__ h,
                                                      const float* __restrict__ fn, float* __restrict__ part, int R,
                                                      CommFinish cf = {}) {
  __shared__ float red[RB][4][NMIX + 1];
  const int blk = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, d = blk * 128 + t;
  float f[NMIX][HC];
#pragma unroll
  for (int m = 0; m < NMIX; m++)
#pragma unroll
    for (int k = 0; k < HC; k++) f[m][k] = __ldg(fn + (size_t)m * HC * D + (size_t)k * D + d);
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  const int r0 = blockIdx.y * RB, nr = min(RB, R - r0);
  float yr[RB];   // the rows' sub-block outputs, loaded together (the peer's partial lies in pinned host memory)
#pragma unroll
  for (int i = 0; i < RB; i++) {
    const size_t yi = (size_t)(r0 + i) * D + d;
    if (i < nr) yr[i] = rem ? comm_sum(cf, y[yi], rem[yi]) : y[yi];
  }
  for (int i = 0; i < nr; i++) {
    const int r = r0 + i;
    const float yv = bfr(yr[i]);
    bf16* x = h + (size_t)r * HC * D + d;
    float hv[HC], nv[HC];
#pragma unroll
    for (int j = 0; j < HC; j++) hv[j] = __bfloat162float(x[(size_t)j * D]);
    const float* c = comb + (size_t)r * HC * HC;
#pragma unroll
    for (int k = 0; k < HC; k++) {
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < HC; j++) s += c[j * HC + k] * hv[j];
      nv[k] = bfr(post[r * HC + k] * yv + s);
      x[(size_t)k * D] = __float2bfloat16(nv[k]);
    }
    float acc[NMIX + 1];
    acc[NMIX] = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2] + nv[3] * nv[3];
#pragma unroll
    for (int m = 0; m < NMIX; m++) acc[m] = nv[0] * f[m][0] + nv[1] * f[m][1] + nv[2] * f[m][2] + nv[3] * f[m][3];
#pragma unroll
    for (int m = 0; m <= NMIX; m++) {
      float v = acc[m];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[i][w][m] = v;
    }
  }
  __syncthreads();
  for (int q = t; q < nr * (NMIX + 1); q += 128) {
    const int i = q / (NMIX + 1), m = q % (NMIX + 1);
    part[((size_t)(r0 + i) * MIX_KS + blk) * (NMIX + 1) + m] = red[i][0][m] + red[i][1][m] + red[i][2][m] + red[i][3][m];
  }
  if (cf.ctrl) comm_finish_end(cf, seq);
}

// ---------------------------------------------------------------- small row ops

// out[r][i] = bf16(w[i] * xb * rsqrt(mean(xb^2) + eps)), xb = bf16(x[r][i]) (a GEMM's bf16 output). grid R, block 256
template <typename TO>
static __global__ void __launch_bounds__(256) rms_rows(const float* __restrict__ x, int n, int ldx, const float* __restrict__ w,
                                                float eps, TO* __restrict__ out, int ldo) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float sh[8];
  const int r = blockIdx.x;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += 256) { const float v = bfr(x[(size_t)r * ldx + i]); ss += v * v; }
  ss = block_sum256(ss, sh);
  const float rs = rsqrtf(ss / n + eps);
  for (int i = threadIdx.x; i < n; i += 256) {
    const float v = bfr(w[i] * (bfr(x[(size_t)r * ldx + i]) * rs));
    if constexpr (std::is_same<TO, __half>::value) out[(size_t)r * ldo + i] = __float2half(v);
    else if constexpr (std::is_same<TO, bf16>::value) out[(size_t)r * ldo + i] = __float2bfloat16(v);
    else out[(size_t)r * ldo + i] = v;
  }
}

// f16 copy of bf16-rounded fp32 values (GEMM output -> next GEMM input). grid ceil(n / 256), block 256
static __global__ void to_bf16_half(const float* __restrict__ x, size_t n, __half* __restrict__ out) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) out[i] = __float2half(bfr(x[i]));
}

// rotate the pair (a, b) by (c, s): interleaved RoPE (the reference's complex multiply)
__device__ __forceinline__ void rot(float& a, float& b, float c, float s) {
  const float x = a * c - b * s, y = a * s + b * c;
  a = x; b = y;
}

// q heads: out[r][h][:] = bf16(q[r][h][:]) with the last 64 dims rotated (rope table [pos][32] float2 (cos, sin)) and
// rounded again. grid (R, nh), block 128 (dims 4 per thread: dim % ... ), dim = 512 or 128
static __global__ void rope_heads(const float* __restrict__ x, int nh, int dim, const int* __restrict__ pos,
                           const float2* __restrict__ tab, bf16* __restrict__ out) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, hh = blockIdx.y;
  const float* xr = x + ((size_t)r * nh + hh) * dim;
  bf16* o = out + ((size_t)r * nh + hh) * dim;
  for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
    float a = bfr(xr[2 * i]), b = bfr(xr[2 * i + 1]);
    const int pi = 2 * i - (dim - RD);
    if (pi >= 0) {
      const float2 cs = tab[rope_row(pos[r]) + pi / 2];
      rot(a, b, cs.x, cs.y);
      a = bfr(a); b = bfr(b);
    }
    o[2 * i] = __float2bfloat16(a);
    o[2 * i + 1] = __float2bfloat16(b);
  }
}

// Multi-sequence rope_heads for graph-captured dspark_draft_multi: each sequence seq = r / B uses tabs[seq].
static __global__ void rope_heads_multi(const float* __restrict__ x, int nh, int dim, int B, const int* __restrict__ pos,
                                        const float2* const* __restrict__ tabs, bf16* __restrict__ out) {
  pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y;
  const float2* tab = tabs[r / B];
  const float* xr = x + ((size_t)r * nh + hh) * dim;
  bf16* o = out + ((size_t)r * nh + hh) * dim;
  for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
    float a = bfr(xr[2 * i]), b = bfr(xr[2 * i + 1]);
    const int pi = 2 * i - (dim - RD);
    if (pi >= 0) {
      const float2 cs = tab[rope_row(pos[r]) + pi / 2];
      rot(a, b, cs.x, cs.y);
      a = bfr(a); b = bfr(b);
    }
    o[2 * i] = __float2bfloat16(a);
    o[2 * i + 1] = __float2bfloat16(b);
  }
}

// rope_heads on bf16 inputs in place (a GEMM's bf16 output: rope_heads' first rounding already done): RoPE on the
// last RD dims of each head. grid (R, nh), block RD / 2
static __global__ void rope_tail(bf16* __restrict__ q, int nh, int dim, const int* __restrict__ pos,
                                 const float2* __restrict__ tab) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, t = threadIdx.x;
  bf16* o = q + ((size_t)r * nh + blockIdx.y) * dim + dim - RD + 2 * t;
  float a = __bfloat162float(o[0]), b = __bfloat162float(o[1]);
  const float2 cs = tab[rope_row(pos[r]) + t];
  rot(a, b, cs.x, cs.y);
  o[0] = __float2bfloat16(a);
  o[1] = __float2bfloat16(b);
}

// FP4 (e2m1) quant-dequant of n values per thread group: scales e4m3 per 16 (kv) or UE8M0 per 32 (indexer)
// applied to the bf16 values of a row v[dim] in shared memory; one thread per block of `blk` values
__device__ __forceinline__ void fp4_qdq_block(float* v, int blk, bool e4m3_scale) {
  float amax = 0.f;
  for (int i = 0; i < blk; i++) amax = fmaxf(amax, fabsf(v[i]));
  float s;
  if (e4m3_scale) s = e4m3_rt(fmaxf(amax, 6.f * 0.001953125f) / 6.f);
  else s = pow2ceil(fmaxf(amax, 6.f * 1.1754943508222875e-38f) / 6.f);
  for (int i = 0; i < blk; i++) v[i] = bfr(e2m1_rt(fminf(fmaxf(v[i] / s, -6.f), 6.f)) * s);
}
// the same quantization stored packed (cache rows): codes nibble 2i low / 2i + 1 high (bit 3 the sign, bits 0-2 the
// magnitude index of 0 .. 6), one scale byte per block (e4m3, or the UE8M0 exponent). v is left as fp4_qdq_block leaves
// it; the decoded values (e2m1_val(code) * scale) are those bf16 values exactly (at most 6 significant bits)
__device__ __forceinline__ uint32_t e2m1_code(float q) {   // q on the e2m1 grid
  const float a = fabsf(q);
  const uint32_t m = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u : a < 2.5f ? 4u : a < 3.5f ? 5u : a < 5.f ? 6u : 7u;
  return m | (signbit(q) ? 8u : 0u);
}
__device__ __forceinline__ float e2m1_val(uint32_t c) {
  const uint32_t m = c & 7u;
  const float a = m < 4u ? 0.5f * (float)m : m == 7u ? 6.f : (float)(m - 2u);
  return c & 8u ? -a : a;
}
__device__ __forceinline__ float e4m3_val(uint32_t b) {
  __nv_fp8_e4m3 f;
  f.__x = (__nv_fp8_storage_t)b;
  return float(f);
}
__device__ __forceinline__ float ue8m0_val(uint32_t b) { return __uint_as_float(b << 23); }
__device__ __forceinline__ void fp4_pack_block(float* v, int blk, bool e4m3_scale, uint8_t* codes, uint8_t* sbyte) {
  float amax = 0.f;
  for (int i = 0; i < blk; i++) amax = fmaxf(amax, fabsf(v[i]));
  float s;
  if (e4m3_scale) s = e4m3_rt(fmaxf(amax, 6.f * 0.001953125f) / 6.f);
  else s = pow2ceil(fmaxf(amax, 6.f * 1.1754943508222875e-38f) / 6.f);
  for (int i = 0; i < blk; i += 2) {
    const float q0 = e2m1_rt(fminf(fmaxf(v[i] / s, -6.f), 6.f)), q1 = e2m1_rt(fminf(fmaxf(v[i + 1] / s, -6.f), 6.f));
    v[i] = bfr(q0 * s); v[i + 1] = bfr(q1 * s);
    codes[i / 2] = (uint8_t)(e2m1_code(q0) | e2m1_code(q1) << 4);
  }
  *sbyte = e4m3_scale ? (uint8_t)__nv_fp8_e4m3(s).__x : (uint8_t)(__float_as_uint(s) >> 23);
}
// packed rows: compressed KV entry CKV_B bytes (LAT / 2 codes, then LAT / 16 e4m3 scales; 16-byte multiple), index key
// IKQ_B code bytes + IHD / 32 UE8M0 bytes in a separate array
constexpr int CKV_B = LAT / 2 + LAT / 16, IKQ_B = IHD / 2, IKS_B = IHD / 32;
static_assert(CKV_B % 16 == 0, "CKV_B: 16-byte rows");
__device__ __forceinline__ float ckv_elem(const uint8_t* e, int i) {   // element i of a packed compressed-KV entry
  return e2m1_val(e[i >> 1] >> ((i & 1) * 4)) * e4m3_val(e[LAT / 2 + i / 16]);
}
// 16 elements 16 g .. 16 g + 15 of a packed compressed-KV entry -> bf16 at d (16-byte aligned)
__device__ __forceinline__ void ckv_group16(const uint8_t* e, int g, bf16* d) {
  const uint2 c = *reinterpret_cast<const uint2*>(e + 8 * g);
  const float s = e4m3_val(e[LAT / 2 + g]);
  __align__(16) __nv_bfloat162 o[8];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    o[k] = __floats2bfloat162_rn(e2m1_val(c.x >> (8 * k)) * s, e2m1_val(c.x >> (8 * k + 4)) * s);
    o[4 + k] = __floats2bfloat162_rn(e2m1_val(c.y >> (8 * k)) * s, e2m1_val(c.y >> (8 * k + 4)) * s);
  }
  reinterpret_cast<uint4*>(d)[0] = reinterpret_cast<const uint4*>(o)[0];
  reinterpret_cast<uint4*>(d)[1] = reinterpret_cast<const uint4*>(o)[1];
}
__device__ __forceinline__ void fp8_qdq_block(float* v, int blk) {   // e4m3, UE8M0 per block (the reference's act_quant)
  float amax = 0.f;
  for (int i = 0; i < blk; i++) amax = fmaxf(amax, fabsf(v[i]));
  const float s = pow2ceil(fmaxf(amax, 1e-4f) / 448.f);
  for (int i = 0; i < blk; i++) v[i] = bfr(e4m3_rt(fminf(fmaxf(v[i] / s, -448.f), 448.f)) * s);
}

// window KV: out[r] = fp8qdq(rope(bf16(kv_norm(bf16(x[r]))))), x = wkv output fp32 [R][512]. grid R, block 128
static __global__ void __launch_bounds__(128) kv_window(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                 const int* __restrict__ pos, const float2* __restrict__ tab,
                                                 bf16* __restrict__ out) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float v[LAT];
  __shared__ float sh[4];
  const int r = blockIdx.x, t = threadIdx.x;
  float ss = 0.f;
  for (int i = t; i < LAT; i += 128) { v[i] = bfr(x[(size_t)r * LAT + i]); ss += v[i] * v[i]; }
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / LAT + eps);
  for (int i = t; i < LAT; i += 128) v[i] = bfr(w[i] * (v[i] * rs));
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = v[LAT - RD + 2 * t], b = v[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  if (t < LAT / 32) fp8_qdq_block(v + 32 * t, 32);
  __syncthreads();
  for (int i = t; i < LAT; i += 128) out[(size_t)r * LAT + i] = __float2bfloat16(v[i]);
}

static __global__ void __launch_bounds__(128) kv_window_multi(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                              int B, const int* __restrict__ pos,
                                                              const float2* const* __restrict__ tabs, bf16* __restrict__ out) {
  pdl_wait();
  __shared__ float v[LAT];
  __shared__ float sh[4];
  const int r = blockIdx.x, t = threadIdx.x;
  const float2* tab = tabs[r / B];
  float ss = 0.f;
  for (int i = t; i < LAT; i += 128) { v[i] = bfr(x[(size_t)r * LAT + i]); ss += v[i] * v[i]; }
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / LAT + eps);
  for (int i = t; i < LAT; i += 128) v[i] = bfr(w[i] * (v[i] * rs));
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = v[LAT - RD + 2 * t], b = v[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  if (t < LAT / 32) fp8_qdq_block(v + 32 * t, 32);
  __syncthreads();
  for (int i = t; i < LAT; i += 128) out[(size_t)r * LAT + i] = __float2bfloat16(v[i]);
}

// ---------------------------------------------------------------- compressor / indexer keys

// compressed KV of ratio 2: groups (2j, 2j+1) completed by this step's rows (positions pos0 ..): pooled per channel
// with a softmax over the 2 gate logits, bf16, cmp_norm, -> latent (pre-RoPE, for index keys) and kv cache entry
// (RoPE at 2j, fp4 e4m3/16). state: the pending even position's kv / gate [512] each (fp32). pos0 = pos[0] (device:
// one launch serves every position). grid >= (pos0 + R) / 2 - pos0 / 2 groups (blocks beyond return), block 128
static __global__ void __launch_bounds__(128) compress2(const float* __restrict__ kv, const float* __restrict__ gt,
                                                 const int* __restrict__ pos, int R, const float* __restrict__ st_kv, const float* __restrict__ st_g,
                                                 const float* __restrict__ w, float eps, const float2* __restrict__ tab,
                                                 bf16* __restrict__ latent, uint8_t* __restrict__ cache) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float v[LAT];
  __shared__ float sh[4];
  const int t = threadIdx.x, pos0 = pos[0];
  if ((int)blockIdx.x >= (pos0 + R) / 2 - pos0 / 2) return;
  const int j = pos0 / 2 + blockIdx.x;    // first completed group: the one ending at the first odd position >= pos0
  const int p0 = 2 * j, p1 = 2 * j + 1;
  float ss = 0.f;
  for (int i = t; i < LAT; i += 128) {
    const float k0 = p0 >= pos0 ? kv[(size_t)(p0 - pos0) * LAT + i] : st_kv[i];
    const float g0 = p0 >= pos0 ? gt[(size_t)(p0 - pos0) * LAT + i] : st_g[i];
    const float k1 = kv[(size_t)(p1 - pos0) * LAT + i], g1 = gt[(size_t)(p1 - pos0) * LAT + i];
    const float m = fmaxf(g0, g1), e0 = expf(g0 - m), e1 = expf(g1 - m), s = e0 + e1;
    v[i] = bfr(k0 * (e0 / s) + k1 * (e1 / s));
    ss += v[i] * v[i];
  }
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / LAT + eps);
  for (int i = t; i < LAT; i += 128) {
    v[i] = bfr(w[i] * (v[i] * rs));
    latent[(size_t)blockIdx.x * LAT + i] = __float2bfloat16(v[i]);
  }
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row(p0) + t];
    float a = v[LAT - RD + 2 * t], b = v[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  if (t < LAT / 16) fp4_pack_block(v + 16 * t, 16, true, cache + (size_t)j * CKV_B + 8 * t, cache + (size_t)j * CKV_B + LAT / 2 + t);
}

// ratio-2 compressor state after the step: when its last row (position pos[0] + R - 1) is even it starts a group,
// whose kv / gate rows wait in the state. grid 1, block 256
static __global__ void keep_pending(const float* __restrict__ kv, const float* __restrict__ gt, const int* __restrict__ pos,
                             int R, float* __restrict__ st_kv, float* __restrict__ st_g) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  if ((pos[0] + R) % 2 == 0) return;
  for (int i = threadIdx.x; i < LAT; i += 256) {
    st_kv[i] = kv[(size_t)(R - 1) * LAT + i];
    st_g[i] = gt[(size_t)(R - 1) * LAT + i];
  }
}

// ratio 1: latent = bf16(cmp_norm(bf16(x[r]))), cache entry at the row's position (RoPE, fp4 e4m3/16). grid R, block 128
static __global__ void __launch_bounds__(128) compress1(const float* __restrict__ x, const int* __restrict__ pos,
                                                 const float* __restrict__ w, float eps, const float2* __restrict__ tab,
                                                 bf16* __restrict__ latent, uint8_t* __restrict__ cache) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float v[LAT];
  __shared__ float sh[4];
  const int r = blockIdx.x, t = threadIdx.x, p = pos[r];
  float ss = 0.f;
  for (int i = t; i < LAT; i += 128) { v[i] = bfr(x[(size_t)r * LAT + i]); ss += v[i] * v[i]; }
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / LAT + eps);
  for (int i = t; i < LAT; i += 128) {
    v[i] = bfr(w[i] * (v[i] * rs));
    latent[(size_t)r * LAT + i] = __float2bfloat16(v[i]);
  }
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row(p) + t];
    float a = v[LAT - RD + 2 * t], b = v[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  if (t < LAT / 16) fp4_pack_block(v + 16 * t, 16, true, cache + (size_t)p * CKV_B + 8 * t, cache + (size_t)p * CKV_B + LAT / 2 + t);
}

// index keys of the step's n new compressed positions j0 .. j0 + n - 1 (ratio 2: the groups compress2 completed;
// ratio 1: one per row): k = fp4q32(rope(bf16(k_norm(bf16(wk . latent))))) at position j * ratio. wk bf16 [128][512].
// grid >= n (blocks beyond return), block 128
static __global__ void __launch_bounds__(128) index_keys(const bf16* __restrict__ latent, const bf16* __restrict__ wk,
                                                  const float* __restrict__ w, float eps, const int* __restrict__ pos,
                                                  int R, int ratio, const float2* __restrict__ tab,
                                                  uint8_t* __restrict__ kq, uint8_t* __restrict__ ks) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float lat[LAT], k[IHD];
  __shared__ float sh[4];
  const int g = blockIdx.x, t = threadIdx.x, pos0 = pos[0];
  const int j0 = ratio == 2 ? pos0 / 2 : pos0, n = ratio == 2 ? (pos0 + R) / 2 - pos0 / 2 : R;
  if (g >= n) return;
  for (int i = t; i < LAT; i += 128) lat[i] = __bfloat162float(latent[(size_t)g * LAT + i]);
  __syncthreads();
  float acc = 0.f;
  for (int i = 0; i < LAT; i++) acc += __bfloat162float(wk[(size_t)t * LAT + i]) * lat[i];
  const float kv = bfr(acc);
  float ss = kv * kv;
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  k[t] = bfr(w[t] * (kv * rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / IHD + eps)));
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row((j0 + g) * ratio) + t];
    float a = k[IHD - RD + 2 * t], b = k[IHD - RD + 2 * t + 1];
    rot(a, b, cs.x, cs.y);
    k[IHD - RD + 2 * t] = bfr(a); k[IHD - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  if (t < IHD / 32) fp4_pack_block(k + 32 * t, 32, false, kq + (size_t)(j0 + g) * IKQ_B + 16 * t, ks + (size_t)(j0 + g) * IKS_B + t);
}

// e2m1 code -> the e4m3 byte of the same value
__device__ __forceinline__ uint32_t e2m1_e4m3(uint32_t c) {
  const uint32_t m = c & 7u;
  const uint32_t b = m == 0u ? 0u : m == 1u ? 0x30u : m == 2u ? 0x38u : m == 3u ? 0x3Cu : m == 4u ? 0x40u : m == 5u ? 0x44u : m == 6u ? 0x48u : 0x4Cu;
  return b | (c & 8u) << 4;
}
__device__ __forceinline__ uint32_t e2m1x4_e4m3(uint32_t x) {   // 4 codes (low nibbles first) -> 4 e4m3 bytes
  return e2m1_e4m3(x) | e2m1_e4m3(x >> 4) << 8 | e2m1_e4m3(x >> 8) << 16 | e2m1_e4m3(x >> 12) << 24;
}
// 4 code bytes (8 codes) -> 8 e4m3 bytes, bytewise: magnitude m -> 0x30 + 4 m (m >= 2), 0x30 (m = 1), 0 (m = 0)
__device__ __forceinline__ uint32_t e2m1b4_e4m3(uint32_t v) {   // 4 codes, one per byte (low nibble)
  const uint32_t m = v & 0x07070707u;
  return ((__vcmpne4(m, 0u) & 0x30303030u) + (m << 2) - (__vcmpeq4(m, 0x01010101u) & 0x04040404u)) | (v & 0x08080808u) << 4;
}
__device__ __forceinline__ uint2 e2m1x8_e4m3(uint32_t x) {
  const uint32_t lo = e2m1b4_e4m3(x & 0x0F0F0F0Fu), hi = e2m1b4_e4m3((x >> 4) & 0x0F0F0F0Fu);
  return make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}

// indexer queries in place: q [R][32][128] bf16 (already RoPE'd) -> fp4 e2m1 with UE8M0 per 32; also as e4m3 codes
// qc [R][32][128] (the e2m1 values unscaled) and the scales' exponent bytes qe [R][32][4] (index_scores_tc).
// grid R * 32, block 4
static __global__ void fp4q32_rows(bf16* __restrict__ q, uint8_t* __restrict__ qc, uint8_t* __restrict__ qe) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  float v[32];
  uint8_t codes[16];
  const size_t b = (size_t)blockIdx.x * 4 + threadIdx.x;
  bf16* p = q + b * 32;
  for (int i = 0; i < 32; i++) v[i] = __bfloat162float(p[i]);
  fp4_pack_block(v, 32, false, codes, qe + b);
  for (int i = 0; i < 32; i++) p[i] = __float2bfloat16(v[i]);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = e2m1x4_e4m3((uint32_t)codes[2 * i] | (uint32_t)codes[2 * i + 1] << 8);
  uint4* d = reinterpret_cast<uint4*>(qc + b * 32);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// index scores: sc[r][t] = bf16(sum_h bf16(relu(bf16(q[r][h] . k[t])) * wh[r][h])) for t < (pos(r) + 1) / ratio,
// -inf beyond. wh: weights_proj output (fp32 GEMM), bf16(bf16(wh) * wscale). T = *Tp (step_scalars: the positions
// visible to the step's last row), rows of sc ld apart. keep != null (the layers after the candidate source): t is a
// slot of the row's candidate blocks keep[r][CTOPK] (ascending, -1: none), entry keep[r][t / CBLK] * CBLK + t % CBLK,
// T = CTOPK * CBLK (cand_map turns the picked slots into entries). grid (R, >= ceil(T / 128)), block 128
static __global__ void __launch_bounds__(128) index_scores(const bf16* __restrict__ q, const uint8_t* __restrict__ kq,
                                                    const uint8_t* __restrict__ ks,
                                                    const float* __restrict__ wh, float wscale, const int* __restrict__ pos,
                                                    int ratio, const int* __restrict__ Tp, int ld,
                                                    const int* __restrict__ keep, float* __restrict__ sc) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float qs[IH][IHD + 1];
  __shared__ float ws[IH];
  const int r = blockIdx.x, t = blockIdx.y * 128 + threadIdx.x, T = keep ? CTOPK * CBLK : *Tp;
  if ((int)blockIdx.y * 128 >= T) return;
  for (int i = threadIdx.x; i < IH * IHD; i += 128) qs[i / IHD][i % IHD] = __bfloat162float(q[(size_t)r * IH * IHD + i]);
  if (threadIdx.x < IH) ws[threadIdx.x] = bfr(bfr(wh[(size_t)r * IH + threadIdx.x]) * wscale);
  __syncthreads();
  if (t >= T) return;
  const int vis = (pos[r] + 1) / ratio;
  int e = t;
  if (keep) {
    const int b = keep[(size_t)r * CTOPK + t / CBLK];
    e = b < 0 ? vis : b * CBLK + t % CBLK;
  }
  float out = -INFINITY;
  if (e < vis) {
    float k[IHD];
    const uint4* kr = reinterpret_cast<const uint4*>(kq + (size_t)e * IKQ_B);
    const uint32_t sb = *reinterpret_cast<const uint32_t*>(ks + (size_t)e * IKS_B);
#pragma unroll
    for (int b = 0; b < IHD / 32; b++) {   // 16 code bytes per UE8M0 block of 32
      const uint4 u = kr[b];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
      const float sc = ue8m0_val((sb >> (8 * b)) & 255u);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const uint32_t c = wd[i / 4] >> (8 * (i % 4));
        k[32 * b + 2 * i] = e2m1_val(c) * sc;
        k[32 * b + 2 * i + 1] = e2m1_val(c >> 4) * sc;
      }
    }
    float acc = 0.f;
    for (int hh = 0; hh < IH; hh++) {
      float d = 0.f;
      for (int i = 0; i < IHD; i++) d += qs[hh][i] * k[i];
      acc += bfr(fmaxf(bfr(d), 0.f) * ws[hh]);
    }
    out = bfr(acc);
  }
  sc[(size_t)r * ld + t] = out;
}
// the picked candidate slots (index_scores with keep, then topk_rows) -> entries. grid R, block ITOPK
static __global__ void cand_map(const int* __restrict__ keep, int* __restrict__ idx) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  int* p = idx + (size_t)blockIdx.x * ITOPK + threadIdx.x;
  const int v = *p;
  if (v >= 0) *p = keep[(size_t)blockIdx.x * CTOPK + v / CBLK] * CBLK + v % CBLK;
}

// index scores on tensor cores (the index sources that score every position): sc as index_scores, from the queries' e4m3
// codes qc / exponents qe (fp4q32_rows) and the packed keys. Per 32-wide k block one m16n8k32 e4m3 MMA gives the exact
// sum of the code products, scaled by the two blocks' powers of 2 (exact) and summed over the 4 blocks in order (as
// index_scores' sequential fp32 sum: equal while the partial sums are exact, i.e. the 4 blocks' scales within ~2^11 of
// each other); the heads' sum runs in another order (ulp-level fp32 differences before the bf16 rounding). Warp w: row
// blockIdx.x * IXT_R + w (32 heads as 2 m16 tiles); key tiles of IXT_N entries staged once for the block's rows.
// grid (ceil(R / IXT_R), any), block 256: block y does tiles y, y + gridDim.y, .. below T = *Tp
constexpr int IXT_R = 8, IXT_N = 64, IXT_LD = IHD + 16;   // padded key rows: conflict-free fragment loads
__device__ __forceinline__ void ix_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct IxRow {   // a warp's row of index_scores_tc: its 32 heads' e4m3 fragments, block scales and head weights
  uint32_t a[2][4][4];
  float sq[2][2][4], wsv[2][2];
};
__device__ __forceinline__ void ix_load_row(IxRow& x, const uint8_t* qc, const uint8_t* qe, const float* wh, float wscale,
                                            int r, int g, int t) {
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const int h0 = mt * 16 + g, h1 = h0 + 8;
    const uint8_t* q0 = qc + ((size_t)r * IH + h0) * IHD;
    const uint8_t* q1 = qc + ((size_t)r * IH + h1) * IHD;
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
      x.a[mt][kb][0] = *reinterpret_cast<const uint32_t*>(q0 + kb * 32 + 4 * t);
      x.a[mt][kb][1] = *reinterpret_cast<const uint32_t*>(q1 + kb * 32 + 4 * t);
      x.a[mt][kb][2] = *reinterpret_cast<const uint32_t*>(q0 + kb * 32 + 16 + 4 * t);
      x.a[mt][kb][3] = *reinterpret_cast<const uint32_t*>(q1 + kb * 32 + 16 + 4 * t);
      x.sq[mt][0][kb] = ue8m0_val(qe[((size_t)r * IH + h0) * 4 + kb]);
      x.sq[mt][1][kb] = ue8m0_val(qe[((size_t)r * IH + h1) * 4 + kb]);
    }
    x.wsv[mt][0] = bfr(bfr(wh[(size_t)r * IH + h0]) * wscale);
    x.wsv[mt][1] = bfr(bfr(wh[(size_t)r * IH + h1]) * wscale);
  }
}
// 16 code bytes -> 32 e4m3 bytes at d (16-byte aligned)
__device__ __forceinline__ void ix_put(const uint4& u, uint8_t* d) {
  const uint2 a = e2m1x8_e4m3(u.x), b = e2m1x8_e4m3(u.y), c = e2m1x8_e4m3(u.z), e = e2m1x8_e4m3(u.w);
  uint4* o = reinterpret_cast<uint4*>(d);
  o[0] = make_uint4(a.x, a.y, b.x, b.y);
  o[1] = make_uint4(c.x, c.y, e.x, e.y);
}
// the scores of a staged tile of IXT_N keys (kt rows IXT_LD apart, kst their block scales) for the warp's row: lanes
// with g == 0 get entries 8 j + 2 t (v[j][0]) and + 1 (v[j][1]), before the final bf16 rounding
__device__ __forceinline__ void ix_tile(const IxRow& x, const uint8_t* kt, const float (*kst)[IHD / 32], int g, int t,
                                        float (&v)[8][2]) {
  float acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[mt][j][i] = 0.f;
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint8_t* kr = kt + (j * 8 + g) * IXT_LD + kb * 32 + 4 * t;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr), b1 = *reinterpret_cast<const uint32_t*>(kr + 16);
      const float k0 = kst[j * 8 + 2 * t][kb], k1 = kst[j * 8 + 2 * t + 1][kb];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        ix_mma(c, x.a[mt][kb], b0, b1);
        acc[mt][j][0] += c[0] * (x.sq[mt][0][kb] * k0);
        acc[mt][j][1] += c[1] * (x.sq[mt][0][kb] * k1);
        acc[mt][j][2] += c[2] * (x.sq[mt][1][kb] * k0);
        acc[mt][j][3] += c[3] * (x.sq[mt][1][kb] * k1);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {   // per entry: the heads' weighted relu sum (4 heads here, the 8 lane groups' by shuffles)
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      v0 += bfr(fmaxf(bfr(acc[mt][j][0]), 0.f) * x.wsv[mt][0]) + bfr(fmaxf(bfr(acc[mt][j][2]), 0.f) * x.wsv[mt][1]);
      v1 += bfr(fmaxf(bfr(acc[mt][j][1]), 0.f) * x.wsv[mt][0]) + bfr(fmaxf(bfr(acc[mt][j][3]), 0.f) * x.wsv[mt][1]);
    }
#pragma unroll
    for (int m = 4; m < 32; m <<= 1) {
      v0 += __shfl_xor_sync(0xffffffffu, v0, m);
      v1 += __shfl_xor_sync(0xffffffffu, v1, m);
    }
    v[j][0] = v0;
    v[j][1] = v1;
  }
}
static __global__ void __launch_bounds__(256) index_scores_tc(const uint8_t* __restrict__ qc, const uint8_t* __restrict__ qe,
                                                             const uint8_t* __restrict__ kq, const uint8_t* __restrict__ ks,
                                                             const float* __restrict__ wh, float wscale,
                                                             const int* __restrict__ pos, int R, int ratio,
                                                             const int* __restrict__ Tp, int ld, float* __restrict__ sc) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ __align__(16) uint8_t kt[IXT_N * IXT_LD];   // the tile's keys as e4m3 codes
  __shared__ float kst[IXT_N][IHD / 32];                  // their block scales
  const int T = *Tp, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = blockIdx.x * IXT_R + w;
  const bool live = r < R;
  const int vis = live ? (pos[r] + 1) / ratio : 0;
  IxRow x;
  if (live) ix_load_row(x, qc, qe, wh, wscale, r, g, t);
  const int ntile = (T + IXT_N - 1) / IXT_N;
  // thread -> entry tid / 4 of a tile, its k block tid % 4; the next tile's bytes wait in registers during the MMAs
  const int se = tid >> 2, qd = tid & 3;
  uint4 pu = make_uint4(0u, 0u, 0u, 0u);
  float ps = 0.f;
  auto fetch = [&](int tile) {
    const int ent = tile * IXT_N + se;
    pu = make_uint4(0u, 0u, 0u, 0u);
    ps = 0.f;
    if (tile < ntile && ent < T) {
      pu = *reinterpret_cast<const uint4*>(kq + (size_t)ent * IKQ_B + 16 * qd);
      ps = ue8m0_val(ks[(size_t)ent * IKS_B + qd]);
    }
  };
  fetch(blockIdx.y);
  for (int tile = blockIdx.y; tile < ntile; tile += gridDim.y) {
    const int e0 = tile * IXT_N;
    __syncthreads();   // the previous tile's reads are done
    ix_put(pu, kt + se * IXT_LD + 32 * qd);
    kst[se][qd] = ps;
    __syncthreads();
    fetch(tile + gridDim.y);
    if (!live) continue;
    float* out = sc + (size_t)r * ld;
    if (e0 >= vis) {   // the whole tile is after the row's position
      for (int i = lane; i < IXT_N && e0 + i < T; i += 32) out[e0 + i] = -INFINITY;
      continue;
    }
    float v[8][2];
    ix_tile(x, kt, kst, g, t, v);
    if (g == 0)
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int en = e0 + j * 8 + 2 * t + k;
          if (en < T) out[en] = en < vis ? bfr(v[j][k]) : -INFINITY;
        }
  }
}

// index_scores with keep on tensor cores: each warp its own row's candidate slots (no keys shared between rows), IXT_N
// slots (8 candidate blocks) per tile staged into the warp's shared memory. sc rows ld (>= CTOPK * CBLK) apart.
// grid (ceil(R / IXT_R), any), block 256, dynamic smem IXC_SMEM
constexpr size_t IXC_SMEM = (size_t)IXT_R * (IXT_N * IXT_LD + IXT_N * (IHD / 32) * 4);
static __global__ void __launch_bounds__(256) index_scores_tcc(const uint8_t* __restrict__ qc, const uint8_t* __restrict__ qe,
                                                              const uint8_t* __restrict__ kq, const uint8_t* __restrict__ ks,
                                                              const float* __restrict__ wh, float wscale,
                                                              const int* __restrict__ pos, int R, int ratio,
                                                              const int* __restrict__ keep, int ld, float* __restrict__ sc) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  extern __shared__ __align__(16) unsigned char ixc_sm[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = blockIdx.x * IXT_R + w;
  if (r >= R) return;   // no block-wide barriers below
  uint8_t* kt = ixc_sm + (size_t)w * IXT_N * IXT_LD;
  float (*kst)[IHD / 32] = reinterpret_cast<float (*)[IHD / 32]>(ixc_sm + (size_t)IXT_R * IXT_N * IXT_LD) + w * IXT_N;
  const int vis = (pos[r] + 1) / ratio;
  const int* kr = keep + (size_t)r * CTOPK;
  IxRow x;
  ix_load_row(x, qc, qe, wh, wscale, r, g, t);
  float* out = sc + (size_t)r * ld;
  constexpr int NB = IXT_N / CBLK, NT = CTOPK / NB, NK = IXT_N * 4 / 32;   // blocks per tile, tiles, k blocks per lane
  // the next tile's packed keys wait in registers while this one's MMAs run (the gathers are latency-bound)
  uint4 pu[NK];
  uint32_t pe[NK];
  int pb = -1;
  auto fetch = [&](int tile) {
    pb = lane < NB && tile < NT ? kr[tile * NB + lane] : -1;
#pragma unroll
    for (int k = 0; k < NK; k++) {
      const int i = k * 32 + lane, sl = i >> 2, qd = i & 3;
      const int bb = __shfl_sync(0xffffffffu, pb, sl / CBLK), ent = bb * CBLK + sl % CBLK;
      pu[k] = make_uint4(0u, 0u, 0u, 0u);
      pe[k] = 0u;
      if (bb >= 0 && ent < vis) {
        pu[k] = *reinterpret_cast<const uint4*>(kq + (size_t)ent * IKQ_B + 16 * qd);
        pe[k] = ks[(size_t)ent * IKS_B + qd];
      }
    }
  };
  fetch(blockIdx.y);
  for (int tile = blockIdx.y; tile < NT; tile += gridDim.y) {
    const int b = pb;   // the tile's blocks (lanes 0 .. NB - 1)
    if (__ballot_sync(0xffffffffu, b >= 0) == 0u) {   // padding (fewer kept blocks than CTOPK): so are the later tiles
      for (int tt = tile; tt < NT; tt += gridDim.y)
        for (int i = lane; i < IXT_N; i += 32) out[tt * IXT_N + i] = -INFINITY;
      break;
    }
    __syncwarp();   // the previous tile's reads are done
#pragma unroll
    for (int k = 0; k < NK; k++) {
      const int i = k * 32 + lane, sl = i >> 2, qd = i & 3;
      ix_put(pu[k], kt + sl * IXT_LD + 32 * qd);
      kst[sl][qd] = pe[k] ? ue8m0_val(pe[k]) : 0.f;
    }
    __syncwarp();
    fetch(tile + gridDim.y);
    float v[8][2];
    ix_tile(x, kt, kst, g, t, v);
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int sl = j * 8 + 2 * t + k;
        const int bb = __shfl_sync(0xffffffffu, b, sl / CBLK), ent = bb * CBLK + sl % CBLK;
        if (g == 0) out[tile * IXT_N + sl] = bb >= 0 && ent < vis ? bfr(v[j][k]) : -INFINITY;
      }
  }
}

// ---------------------------------------------------------------- top-k selection

__device__ __forceinline__ uint32_t fkey(float f) {   // order-preserving float -> uint (larger float -> larger key)
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// per row: the indices of the k largest values > -inf of x[r][0 .. n) (+inf allowed), ascending, -1 padded to k (ties:
// lowest index first). n_dev: n read on the device (step_scalars). grid R, block 1024
static __global__ void __launch_bounds__(1024) topk_rows(const float* __restrict__ x, int n, int ldx, int k,
                                                  int* __restrict__ out, const int* __restrict__ n_dev = nullptr) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  if (n_dev) n = *n_dev;
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix_s, need_s, nfin_s;
  __shared__ int base_s, eq_used_s;
  __shared__ int warp_cnt[32], warp_eq[32];
  const int r = blockIdx.x, t = threadIdx.x;
  const float* xr = x + (size_t)r * ldx;
  if (t == 0) nfin_s = 0;
  __syncthreads();
  unsigned nf = 0;
  for (int i = t; i < n; i += 1024) nf += xr[i] > -INFINITY ? 1u : 0u;
  atomicAdd(&nfin_s, nf);
  __syncthreads();
  const int kk = min(k, (int)nfin_s);
  int* o = out + (size_t)r * k;
  if (kk == 0) {
    for (int i = t; i < k; i += 1024) o[i] = -1;
    return;
  }
  // radix select of the kk-th largest key among finite values (4 x 8 bits, MSB first)
  if (t == 0) { prefix_s = 0; need_s = kk; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = t; i < 256; i += 1024) hist[i] = 0;
    __syncthreads();
    const unsigned pre = prefix_s, mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
    for (int i = t; i < n; i += 1024) {
      const float v = xr[i];
      if (!(v > -INFINITY)) continue;
      const uint32_t key = fkey(v);
      if ((key & mask) == (pre & mask)) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (t == 0) {
      unsigned need = need_s, acc = 0;
      int b = 255;
      for (; b > 0; b--) {
        if (acc + hist[b] >= need) break;
        acc += hist[b];
      }
      need_s = need - acc;
      prefix_s = pre | ((unsigned)b << shift);
    }
    __syncthreads();
  }
  const uint32_t thr = prefix_s;   // the kk-th largest key; take every key > thr and the first need_s keys == thr
  if (t == 0) { base_s = 0; eq_used_s = 0; }
  __syncthreads();
  const int lane = t & 31, wp = t >> 5;
  for (int c0 = 0; c0 < n; c0 += 1024) {
    const int i = c0 + t;
    const float v = i < n ? xr[i] : -INFINITY;
    const bool fin = v > -INFINITY;
    const uint32_t key = fin ? fkey(v) : 0u;
    const bool gt = fin && key > thr, eq = fin && key == thr;
    const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) { warp_cnt[wp] = __popc(bg); warp_eq[wp] = __popc(be); }
    __syncthreads();
    int eb = 0;
    for (int w = 0; w < wp; w++) eb += warp_eq[w];
    const int my_eq = eb + __popc(be & ((1u << lane) - 1u));
    const bool take_eq = eq && (eq_used_s + my_eq) < (int)need_s;
    // compaction in index order: selected = gt or take_eq
    const unsigned bs = __ballot_sync(0xffffffffu, gt || take_eq);
    __syncthreads();
    if (lane == 0) warp_cnt[wp] = __popc(bs);
    __syncthreads();
    int sb = 0, tot = 0, teq = 0;
    for (int w = 0; w < 32; w++) { if (w < wp) sb += warp_cnt[w]; tot += warp_cnt[w]; }
    if (gt || take_eq) o[base_s + sb + __popc(bs & ((1u << lane) - 1u))] = i;
    for (int w = 0; w < 32; w++) teq += warp_eq[w];
    __syncthreads();
    if (t == 0) { base_s += tot; eq_used_s = min(eq_used_s + teq, (int)need_s); }
    __syncthreads();
  }
  for (int i = kk + t; i < k; i += 1024) o[i] = -1;
}

// topk_rows for rows whose values are bf16 numbers (the indexer's scores, its block maxima): the same picks (the k
// largest values > -inf, ascending indices, ties lowest index first) from the keys' upper 16 bits, so two 8-bit radix
// passes, the finite count taken from the first one's histogram, and per-warp histograms (the scores bunch in a few
// bins: one shared histogram serialized its atomics). grid R, block 1024
static __global__ void __launch_bounds__(1024) topk_rows16(const float* __restrict__ x, int n, int ldx, int k,
                                                    int* __restrict__ out, const int* __restrict__ n_dev = nullptr) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  if (n_dev) n = *n_dev;
  __shared__ unsigned wh[32][256];
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix_s, need_s, nfin_s;
  __shared__ int warp_cnt[32], warp_eq[32];
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5;
  const float* xr = x + (size_t)r * ldx;
  int* o = out + (size_t)r * k;
  if (t == 0) { prefix_s = 0; nfin_s = 0; }
  for (int pass = 0; pass < 2; pass++) {
    const int shift = pass ? 16 : 24;
    for (int i = t; i < 32 * 256; i += 1024) (&wh[0][0])[i] = 0;
    __syncthreads();
    const unsigned top = prefix_s >> 24;
    for (int i = t; i < n; i += 1024) {
      const float v = xr[i];
      if (!(v > -INFINITY)) continue;
      const uint32_t key = fkey(v);
      if (pass == 0 || (key >> 24) == top) atomicAdd(&wh[wp][(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (t < 256) {
      unsigned c = 0;
      for (int w = 0; w < 32; w++) c += wh[w][t];
      hist[t] = c;
    }
    __syncthreads();
    if (t == 0) {
      if (pass == 0) {
        unsigned c = 0;
        for (int b = 0; b < 256; b++) c += hist[b];
        nfin_s = c;
        need_s = min((unsigned)k, c);
      }
      const unsigned need = need_s;
      if (need > 0) {
        unsigned acc = 0;
        int b = 255;
        for (; b > 0; b--) {
          if (acc + hist[b] >= need) break;
          acc += hist[b];
        }
        need_s = need - acc;
        prefix_s |= (unsigned)b << shift;
      }
    }
    __syncthreads();
    if (nfin_s == 0) break;
  }
  const int kk = min(k, (int)nfin_s);
  if (kk == 0) {
    for (int i = t; i < k; i += 1024) o[i] = -1;
    return;
  }
  const uint32_t thr = prefix_s >> 16;   // the kk-th largest key's upper half; every key above it, need_s equal ones
  // compaction in index order without a block barrier per 1024 entries: warp w takes the contiguous segment
  // [w seg, (w + 1) seg); it counts its keys above and equal to thr, a scan over the 32 warps gives each its first
  // output slot and how many equal keys come before it, then each warp writes its picks with in-warp ballots
  const int seg = (n + 1023) / 1024 * 32, s0 = wp * seg, s1 = min(n, s0 + seg);
  int cg = 0, ce = 0;
  for (int i = s0 + lane; i < s1; i += 32) {
    const float v = xr[i];
    if (!(v > -INFINITY)) continue;
    const uint32_t key = fkey(v) >> 16;
    cg += key > thr;
    ce += key == thr;
  }
  for (int m = 16; m; m >>= 1) { cg += __shfl_xor_sync(0xffffffffu, cg, m); ce += __shfl_xor_sync(0xffffffffu, ce, m); }
  if (lane == 0) { warp_cnt[wp] = cg; warp_eq[wp] = ce; }
  __syncthreads();
  int out0 = 0, eq0 = 0;   // picks and equal keys of the warps before this one
  for (int w = 0; w < wp; w++) {
    const int te = min(warp_eq[w], max(0, (int)need_s - eq0));
    out0 += warp_cnt[w] + te;
    eq0 += warp_eq[w];
  }
  for (int c = s0; c < s1; c += 32) {
    const int i = c + lane;
    const float v = i < s1 ? xr[i] : -INFINITY;
    const bool fin = v > -INFINITY;
    const uint32_t key = fin ? fkey(v) >> 16 : 0u;
    const bool gt = fin && key > thr, eq = fin && key == thr;
    const unsigned be = __ballot_sync(0xffffffffu, eq);
    const bool take = gt || (eq && eq0 + __popc(be & ((1u << lane) - 1u)) < (int)need_s);
    const unsigned bs = __ballot_sync(0xffffffffu, take);
    if (take) o[out0 + __popc(bs & ((1u << lane) - 1u))] = i;
    out0 += __popc(bs);
    eq0 += __popc(be);
  }
  __syncthreads();
  for (int i = kk + t; i < k; i += 1024) o[i] = -1;
}

// waits until the host's flag (mapped pinned memory) reaches this wait's sequence number: the host reads a step's
// Engram rows while the GPU runs the layers before them. seq: the device's count of these waits. grid 1, block 32
static __global__ void host_wait(const volatile int* __restrict__ flag, int* __restrict__ seq) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  if (threadIdx.x) return;
  const int want = ++*seq;
  while (*flag - want < 0) __nanosleep(256);
  __threadfence_system();
}

// per-step scalars from the rows' positions (one launch serves every position): v[ratio] = T, the compressed positions
// visible to the last row (ratio 1, 2); v[2 + ratio] = its 8-position candidate blocks. grid 1, block 32
static __global__ void step_scalars(const int* __restrict__ pos, int R, int* __restrict__ v) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int t = threadIdx.x, last = pos[R - 1];
  if (t == 1 || t == 2) {
    const int T = (last + 1) / t;
    v[t] = T;
    v[2 + t] = (T + CBLK - 1) / CBLK;
  }
}

// candidate blocks (layer 20): block score = max over 8 positions of the row's scores; keep the CTOPK best blocks and the
// newest (partly filled) one. sc rows ld apart, T = *Tp; bs: block scores [R][nb = *nbp] (rows ldb apart, fp32 scratch).
// grid R, block 256
static __global__ void cand_block_scores(const float* __restrict__ sc, int ld, const int* __restrict__ Tp,
                                  const int* __restrict__ pos, int ratio, float* __restrict__ bs, int ldb,
                                  const int* __restrict__ nbp) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, T = *Tp, nb = *nbp;
  const int last = ((pos[r] + 1) / ratio - 1) / CBLK;
  for (int b = threadIdx.x; b < nb; b += 256) {
    float m = -INFINITY;
    for (int i = 0; i < CBLK; i++) {
      const int t = b * CBLK + i;
      if (t < T) m = fmaxf(m, sc[(size_t)r * ld + t]);
    }
    bs[(size_t)r * ldb + b] = b == last ? INFINITY : m;
  }
}

// ---------------------------------------------------------------- sparse attention with sink

// o[r][h] = sum_c bf16(p_c) kv_c / (sum_c p_c + exp(sink_h - m)), p_c = exp(s_c - m), s_c = q . kv_c / sqrt(512) over
// the row's window (positions max(0, p-127) .. p: this step's rows from win (row p - pos0, pos0 = pos[0]), older ones
// from the ring [RING] (position % RING)) and its compressed positions idx[r][0 .. 512) (-1: none) of cache. Then
// inverse RoPE on the last 64 dims and bf16. grid (R, nh), block 128
static __global__ void __launch_bounds__(128) sparse_attn(const bf16* __restrict__ q, int nh, const bf16* __restrict__ win,
                                                   const bf16* __restrict__ ring, const int* __restrict__ pos,
                                                   const int* __restrict__ idx, const uint8_t* __restrict__ cache,
                                                   const float* __restrict__ sink, const float2* __restrict__ tab,
                                                   bf16* __restrict__ o) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float qs[LAT];
  __shared__ float s[WIN + ITOPK];
  __shared__ const void* src[WIN + ITOPK];   // window rows bf16, then packed compressed entries (c >= nw_s)
  __shared__ int nw_s;
  __shared__ float red[4];
  __shared__ int n_s;
  const int r = blockIdx.x, hh = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const int p = pos[r], pos0 = pos[0];
  for (int i = t; i < LAT; i += 128) qs[i] = __bfloat162float(q[((size_t)r * nh + hh) * LAT + i]);
  if (t == 0) {
    int n = 0;
    for (int pp = max(0, p - WIN + 1); pp <= p; pp++)
      src[n++] = pp >= pos0 ? win + (size_t)(pp - pos0) * LAT : ring + (size_t)(pp % RING) * LAT;
    nw_s = n;
    if (idx)
      for (int i = 0; i < ITOPK; i++) {
        const int j = idx[(size_t)r * ITOPK + i];
        if (j >= 0) src[n++] = cache + (size_t)j * CKV_B;
      }
    n_s = n;
  }
  __syncthreads();
  const int n = n_s, nw = nw_s;
  auto kvv = [&](int c, int i) {
    return c < nw ? __bfloat162float(static_cast<const bf16*>(src[c])[i]) : ckv_elem(static_cast<const uint8_t*>(src[c]), i);
  };
  const float scale = 0.044194173824159216f;   // 512^-0.5
  for (int c = w; c < n; c += 4) {
    float d = 0.f;
    for (int i = lane; i < LAT; i += 32) d += qs[i] * kvv(c, i);
    for (int m = 16; m; m >>= 1) d += __shfl_xor_sync(0xffffffffu, d, m);
    if (lane == 0) s[c] = d * scale;
  }
  __syncthreads();
  float mx = -1e30f;
  for (int c = t; c < n; c += 128) mx = fmaxf(mx, s[c]);
  for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if (lane == 0) red[w] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  float den = 0.f;
  for (int c = t; c < n; c += 128) { const float e = expf(s[c] - mx); s[c] = e; den += e; }
  for (int m = 16; m; m >>= 1) den += __shfl_xor_sync(0xffffffffu, den, m);
  if (lane == 0) red[w] = den;
  __syncthreads();
  den = red[0] + red[1] + red[2] + red[3] + expf(sink[hh] - mx);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c = 0; c < n; c++) {
    const float pc = bfr(s[c]);
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += pc * kvv(c, t + 128 * j);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; j++) qs[t + 128 * j] = bfr(acc[j] / den);
  __syncthreads();
  if (t < RD / 2) {   // inverse RoPE (conjugate rotation)
    const float2 cs = tab[rope_row(p) + t];
    float a = qs[LAT - RD + 2 * t], b = qs[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, -cs.y);
    qs[LAT - RD + 2 * t] = bfr(a); qs[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  for (int i = t; i < LAT; i += 128) o[((size_t)r * nh + hh) * LAT + i] = __float2bfloat16(qs[i]);
}

// sparse_attn for long steps on tensor cores (bf16 mma, fp32 accumulation): one block per row with all 32 heads of the
// rank as two m16 tiles (MQA: every head reads the same entries, so each KV row is staged once per row instead of once
// per (row, head)). The row's entries (window, then compressed; a missing one masked) stream through shared memory
// SAT_CH at a time (cp.async, double-buffered) with an online softmax; Q fragments stay in registers. Warps: S tile
// (m-tile w >> 2, entries 8 (w & 3) ..) over K = 512; O dims 64 w .. 64 w + 63 for both m-tiles. The softmax sums are
// fp32, P rounds to bf16 for the PV product (as sparse_attn). grid R, block 256, dynamic smem SAT_SMEM
constexpr int SAT_CH = 32, SAT_LD = LAT + 8, SAT_PLD = SAT_CH + 8;   // padded rows: conflict-free ldmatrix
constexpr size_t SAT_SMEM = (size_t)(2 * SAT_CH * SAT_LD + 32 * SAT_PLD) * 2 + (2 * 4 * 32 + 3 * 32 + 2 * SAT_CH) * 4 +
                            (size_t)2 * SAT_CH * CKV_B + 256 * 4;   // + packed compressed entries (decoded into the
                                                                    // entry rows through a byte -> bf16 pair table)
__device__ __forceinline__ void sat_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sat_ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void sat_ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void sat_cp16(void* smem, const void* gmem, int src_bytes) {   // src_bytes 0 -> zeros
  const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(src_bytes) : "memory");
}
static __global__ void __launch_bounds__(256, 1) sparse_attn_tc(const bf16* __restrict__ q, const bf16* __restrict__ win,
                                                               const bf16* __restrict__ ring, const int* __restrict__ pos,
                                                               const int* __restrict__ idx, const uint8_t* __restrict__ cache,
                                                               const float* __restrict__ sink, const float2* __restrict__ tab,
                                                               bf16* __restrict__ o, __half* __restrict__ og = nullptr,
                                                               float* __restrict__ part = nullptr, float2* __restrict__ ml = nullptr) {
  // part != nullptr (decode): split over the entries, gridDim.y blocks per row, block (r, s) taking its share of the
  // chunks and writing the unnormalized O and (m, l) per head as sa_part does (sa_combine / sa_combine_x3 finish)
  constexpr int NH = 32;
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  extern __shared__ __align__(16) unsigned char sat_sm[];
  bf16* cs = reinterpret_cast<bf16*>(sat_sm);                 // [2][SAT_CH][SAT_LD] entries
  bf16* ps = cs + 2 * SAT_CH * SAT_LD;                        // [32][SAT_PLD] P
  float* pmax = reinterpret_cast<float*>(ps + 32 * SAT_PLD);  // [4][32] per-column-warp partial row max
  float* psum = pmax + 4 * 32;                                // [4][32] partial row sums
  float* mrow = psum + 4 * 32;
  float* lrow = mrow + 32;
  float* alpha = lrow + 32;
  int* vld = reinterpret_cast<int*>(alpha + 32);              // [2][SAT_CH] entry: 0 missing, 1 bf16, 2 packed
  uint8_t* raw = reinterpret_cast<uint8_t*>(vld + 2 * SAT_CH); // [2][SAT_CH][CKV_B] packed entries
  __nv_bfloat162* lut = reinterpret_cast<__nv_bfloat162*>(raw + 2 * SAT_CH * CKV_B);   // code byte -> its 2 values
  lut[threadIdx.x] = __floats2bfloat162_rn(e2m1_val(threadIdx.x), e2m1_val(threadIdx.x >> 4));
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, ms = w >> 2, ns = w & 3;
  const int p = pos[r], pos0 = pos[0], plo = max(0, p - WIN + 1), nw = p - plo + 1;
  const int n = nw + (idx ? ITOPK : 0), nch = (n + SAT_CH - 1) / SAT_CH;
  const int ns_ = gridDim.y, cb0 = nch * blockIdx.y / ns_, cb1 = nch * (blockIdx.y + 1) / ns_;   // this block's chunks
  uint32_t qa[LAT / 16][4];   // this warp's m-tile (heads ms * 16 ..), all 512 dims, staged through buffer 0 once
  {
    for (int i = tid; i < NH * (LAT / 8); i += 256) {
      const int row = i / (LAT / 8), pc = i % (LAT / 8);
      *reinterpret_cast<uint4*>(cs + row * SAT_LD + pc * 8) =
          *reinterpret_cast<const uint4*>(q + ((size_t)r * NH + row) * LAT + pc * 8);
    }
    __syncthreads();
    const uint32_t ab = (uint32_t)__cvta_generic_to_shared(cs) + (uint32_t)(((ms * 16 + (mi & 1) * 8 + rr) * SAT_LD + (mi >> 1) * 8) * 2);
#pragma unroll
    for (int k = 0; k < LAT / 16; k++) sat_ldsm4(ab + (uint32_t)(k * 16 * 2), qa[k][0], qa[k][1], qa[k][2], qa[k][3]);
    __syncthreads();
  }
  auto stage = [&](int c) {   // 8 threads per entry, 8 x 16 B each (128 B coalesced per step); packed: 18 x 16 B
    bf16* cd = cs + (c & 1) * SAT_CH * SAT_LD;
    const int j = tid >> 3, jj = c * SAT_CH + j;
    const bf16* src = nullptr;
    const uint8_t* pk = nullptr;
    if (jj < nw) {
      const int pp = plo + jj;
      src = pp >= pos0 ? win + (size_t)(pp - pos0) * LAT : ring + (size_t)(pp % RING) * LAT;
    } else if (jj < n) {
      const int e = idx[(size_t)r * ITOPK + jj - nw];
      if (e >= 0) pk = cache + (size_t)e * CKV_B;
    }
    if (pk) {
      uint8_t* rd = raw + ((c & 1) * SAT_CH + j) * CKV_B;
      for (int k = tid & 7; k < CKV_B / 16; k += 8) sat_cp16(rd + 16 * k, pk + 16 * k, 16);
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int pc = (tid & 7) + 8 * k;
        sat_cp16(cd + j * SAT_LD + pc * 8, src ? src + pc * 8 : win, src ? 16 : 0);
      }
    }
    if ((tid & 7) == 0) vld[(c & 1) * SAT_CH + j] = pk ? 2 : src != nullptr;
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  if (cb0 < cb1) stage(cb0);
  if (tid < 32) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][i][e] = 0.f;
  const float scale = 0.044194173824159216f;   // 512^-0.5
  for (int c = cb0; c < cb1; c++) {
    if (c + 1 < cb1) stage(c + 1); else asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    {   // packed entries -> bf16 rows (8 threads per entry, 4 groups of 16 each)
      const int j = tid >> 3;
      if (vld[(c & 1) * SAT_CH + j] == 2) {
        const uint8_t* e = raw + ((c & 1) * SAT_CH + j) * CKV_B;
        bf16* d = cs + ((c & 1) * SAT_CH + j) * SAT_LD;
#pragma unroll
        for (int k = 0; k < 4; k++) {   // values x scale exact in bf16 (<= 6 significant bits)
          const int gi = (tid & 7) + 8 * k;
          const uint2 cw = *reinterpret_cast<const uint2*>(e + 8 * gi);
          const __nv_bfloat162 s2 = __float2bfloat162_rn(e4m3_val(e[LAT / 2 + gi]));
          __align__(16) __nv_bfloat162 ov[8];
#pragma unroll
          for (int b = 0; b < 4; b++) {
            ov[b] = __hmul2(lut[(cw.x >> (8 * b)) & 255u], s2);
            ov[4 + b] = __hmul2(lut[(cw.y >> (8 * b)) & 255u], s2);
          }
          reinterpret_cast<uint4*>(d + 16 * gi)[0] = reinterpret_cast<const uint4*>(ov)[0];
          reinterpret_cast<uint4*>(d + 16 * gi)[1] = reinterpret_cast<const uint4*>(ov)[1];
        }
      }
      __syncthreads();
    }
    const bf16* ct = cs + (c & 1) * SAT_CH * SAT_LD;
    const uint32_t cb = (uint32_t)__cvta_generic_to_shared(ct);
    float s4[4] = {0.f, 0.f, 0.f, 0.f};   // rows ms*16 + g / + 8, entries ns*8 + 2t / + 1
    {
      const uint32_t kb = cb + (uint32_t)(((ns * 8 + rr) * SAT_LD + (mi & 1) * 8) * 2);
#pragma unroll
      for (int k = 0; k < LAT / 16; k += 2) {
        uint32_t b0, b1, b2, b3;
        sat_ldsm4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
        sat_mma(s4, qa[k], b0, b1);
        sat_mma(s4, qa[k + 1], b2, b3);
      }
    }
    const int c0 = ns * 8 + 2 * t;
    const int* vb = vld + (c & 1) * SAT_CH;
    const bool v0 = vb[c0], v1 = vb[c0 + 1];
    s4[0] = v0 ? s4[0] * scale : -INFINITY; s4[2] = v0 ? s4[2] * scale : -INFINITY;
    s4[1] = v1 ? s4[1] * scale : -INFINITY; s4[3] = v1 ? s4[3] * scale : -INFINITY;
    float mlo = fmaxf(s4[0], s4[1]), mhi = fmaxf(s4[2], s4[3]);
    mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));
    const int rlo = ms * 16 + g, rhi = rlo + 8;
    if (t == 0) { pmax[ns * 32 + rlo] = mlo; pmax[ns * 32 + rhi] = mhi; }
    __syncthreads();
    const float mn_lo = fmaxf(mrow[rlo], fmaxf(fmaxf(pmax[rlo], pmax[32 + rlo]), fmaxf(pmax[64 + rlo], pmax[96 + rlo])));
    const float mn_hi = fmaxf(mrow[rhi], fmaxf(fmaxf(pmax[rhi], pmax[32 + rhi]), fmaxf(pmax[64 + rhi], pmax[96 + rhi])));
    // (a split may see no valid entry: mn = -inf, every e 0)
    const float e0 = s4[0] == -INFINITY ? 0.f : __expf(s4[0] - mn_lo), e1 = s4[1] == -INFINITY ? 0.f : __expf(s4[1] - mn_lo);
    const float e2 = s4[2] == -INFINITY ? 0.f : __expf(s4[2] - mn_hi), e3 = s4[3] == -INFINITY ? 0.f : __expf(s4[3] - mn_hi);
    *reinterpret_cast<__nv_bfloat162*>(ps + rlo * SAT_PLD + c0) = __floats2bfloat162_rn(e0, e1);
    *reinterpret_cast<__nv_bfloat162*>(ps + rhi * SAT_PLD + c0) = __floats2bfloat162_rn(e2, e3);
    float slo = e0 + e1, shi = e2 + e3;
    slo += __shfl_xor_sync(0xffffffffu, slo, 1); slo += __shfl_xor_sync(0xffffffffu, slo, 2);
    shi += __shfl_xor_sync(0xffffffffu, shi, 1); shi += __shfl_xor_sync(0xffffffffu, shi, 2);
    if (t == 0) { psum[ns * 32 + rlo] = slo; psum[ns * 32 + rhi] = shi; }
    __syncthreads();
    if (tid < 32) {   // running stats (mo = -inf on the first chunk -> alpha 0; entry 0, the row itself, is always there)
      const float mo = mrow[tid];
      const float mn = fmaxf(mo, fmaxf(fmaxf(pmax[tid], pmax[32 + tid]), fmaxf(pmax[64 + tid], pmax[96 + tid])));
      const float a = mn == -INFINITY ? 0.f : __expf(mo - mn);
      alpha[tid] = a;
      lrow[tid] = lrow[tid] * a + ((psum[tid] + psum[32 + tid]) + (psum[64 + tid] + psum[96 + tid]));
      mrow[tid] = mn;
    }
    __syncthreads();
    {   // O = alpha O + P C over this warp's 64 dims
      const uint32_t pbase = (uint32_t)__cvta_generic_to_shared(ps);
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const float alo = alpha[m * 16 + g], ahi = alpha[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[m][i][0] *= alo; acc[m][i][1] *= alo; acc[m][i][2] *= ahi; acc[m][i][3] *= ahi; }
      }
#pragma unroll
      for (int k = 0; k < SAT_CH / 16; k++) {
        uint32_t a[2][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
          sat_ldsm4(pbase + (uint32_t)(((m * 16 + (mi & 1) * 8 + rr) * SAT_PLD + k * 16 + (mi >> 1) * 8) * 2), a[m][0],
                    a[m][1], a[m][2], a[m][3]);
#pragma unroll
        for (int pq = 0; pq < 4; pq++) {
          const int d0 = w * 64 + pq * 16;
          uint32_t b0, b1, b2, b3;
          sat_ldsm4t(cb + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * SAT_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
#pragma unroll
          for (int m = 0; m < 2; m++) {
            sat_mma(acc[m][2 * pq], a[m], b0, b1);
            sat_mma(acc[m][2 * pq + 1], a[m], b2, b3);
          }
        }
      }
    }
    __syncthreads();
  }
  if (part) {   // split: the unnormalized partials, [(r * NH + h) * splits + s][LAT] and (m, l) per (r, h, s)
    const size_t rs = (size_t)r * NH;
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const int hlo = m * 16 + g, hhi = hlo + 8;
      float* plo = part + ((rs + hlo) * ns_ + blockIdx.y) * LAT;
      float* phi = part + ((rs + hhi) * ns_ + blockIdx.y) * LAT;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int d = w * 64 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(plo + d) = make_float2(acc[m][i][0], acc[m][i][1]);
        *reinterpret_cast<float2*>(phi + d) = make_float2(acc[m][i][2], acc[m][i][3]);
      }
    }
    if (tid < 32) ml[(rs + tid) * ns_ + blockIdx.y] = make_float2(mrow[tid], lrow[tid]);
    return;
  }
  // o = bf16(O / (l + e^(sink - m))), then the inverse RoPE on dims 448 .. 511 (warp 7: pairs (2t, 2t + 1) in-thread)
#pragma unroll
  for (int m = 0; m < 2; m++) {
    const int hlo = m * 16 + g, hhi = hlo + 8;
    const float il_lo = 1.f / (lrow[hlo] + __expf(sink[hlo] - mrow[hlo]));
    const float il_hi = 1.f / (lrow[hhi] + __expf(sink[hhi] - mrow[hhi]));
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int d = w * 64 + i * 8 + 2 * t;
      float a0 = bfr(acc[m][i][0] * il_lo), a1 = bfr(acc[m][i][1] * il_lo);
      float b0 = bfr(acc[m][i][2] * il_hi), b1 = bfr(acc[m][i][3] * il_hi);
      if (d >= LAT - RD) {
        const float2 cs2 = tab[rope_row(p) + (d - (LAT - RD)) / 2];
        rot(a0, a1, cs2.x, -cs2.y);
        rot(b0, b1, cs2.x, -cs2.y);
      }
      const __nv_bfloat162 vlo = __floats2bfloat162_rn(a0, a1), vhi = __floats2bfloat162_rn(b0, b1);
      if (og) {   // wo_a's grouped f16 input [NH / 8][rows][8 * LAT] (as group_rows makes it)
        *reinterpret_cast<__half2*>(og + (((size_t)(hlo >> 3) * gridDim.x + r) * 8 + (hlo & 7)) * LAT + d) = __float22half2_rn(__bfloat1622float2(vlo));
        *reinterpret_cast<__half2*>(og + (((size_t)(hhi >> 3) * gridDim.x + r) * 8 + (hhi & 7)) * LAT + d) = __float22half2_rn(__bfloat1622float2(vhi));
      } else {
        *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)r * NH + hlo) * LAT + d) = vlo;
        *reinterpret_cast<__nv_bfloat162*>(o + ((size_t)r * NH + hhi) * LAT + d) = vhi;
      }
    }
  }
}

// y[r][n] = sum_k W[n][k] x[r][k] for long steps on tensor cores (bf16 W [N][K], f16 x holding bf16 values, so the
// conversion is exact; fp32 accumulation in k order): the router gate, the compressor and the indexer's weights_proj
// (N 32 .. 512, K = D), which bf16_gemv_shared read once per 32 rows. Block tile BG_M rows x BG_N outputs, 8 warps of
// 32 x 32 (2 x 4 m16n8k16), k slabs of BG_K staged through registers (double-buffered shared memory).
// grid ((N + BG_N - 1) / BG_N, (R + BG_M - 1) / BG_M), block 256. K % BG_K == 0
constexpr int BG_M = 128, BG_N = 64, BG_K = 32, BG_LD = BG_K + 8;
static __global__ void __launch_bounds__(256) bf16_gemm_tc(const bf16* __restrict__ W, const __half* __restrict__ x,
                                                          float* __restrict__ y, int R, int N, int K) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ __align__(16) bf16 as[2][BG_M * BG_LD];
  __shared__ __align__(16) bf16 bs[2][BG_N * BG_LD];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * BG_N, m0 = blockIdx.y * BG_M, wm = (w & 3) * 32, wn = (w >> 2) * 32;
  // staging: A 128 x 32 halves = 512 x 16 B (2 per thread), B 64 x 32 = 256 x 16 B (1 per thread)
  uint4 ra[2], rb;
  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int e = tid + 256 * i, row = e >> 2, c = (e & 3) * 8;
      ra[i] = m0 + row < R ? *reinterpret_cast<const uint4*>(x + (size_t)(m0 + row) * K + k0 + c) : make_uint4(0u, 0u, 0u, 0u);
    }
    const int row = tid >> 2, c = (tid & 3) * 8;
    rb = n0 + row < N ? *reinterpret_cast<const uint4*>(W + (size_t)(n0 + row) * K + k0 + c) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto store = [&](int b) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int e = tid + 256 * i, row = e >> 2, c = (e & 3) * 8;
      const __half2* h = reinterpret_cast<const __half2*>(&ra[i]);
      uint4 v;
      __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; j++) o[j] = __float22bfloat162_rn(__half22float2(h[j]));
      *reinterpret_cast<uint4*>(&as[b][row * BG_LD + c]) = v;
    }
    *reinterpret_cast<uint4*>(&bs[b][(tid >> 2) * BG_LD + (tid & 3) * 8]) = rb;
  };
  float acc[2][4][4] = {};
  const int nk = K / BG_K;
  load(0);
  store(0);
  __syncthreads();
  for (int kt = 0; kt < nk; kt++) {
    const int b = kt & 1;
    if (kt + 1 < nk) load((kt + 1) * BG_K);
    const uint32_t ab = (uint32_t)__cvta_generic_to_shared(&as[b][0]), bb = (uint32_t)__cvta_generic_to_shared(&bs[b][0]);
#pragma unroll
    for (int kk = 0; kk < BG_K; kk += 16) {
      uint32_t a[2][4], bf[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
        sat_ldsm4(ab + (uint32_t)(((wm + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * BG_LD + kk + (lane >> 4) * 8) * 2),
                  a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
#pragma unroll
      for (int nj = 0; nj < 2; nj++)   // n-tiles 2 nj, 2 nj + 1: (b0, b1) and (b2, b3)
        sat_ldsm4(bb + (uint32_t)(((wn + nj * 16 + (lane & 7) + (lane >> 4) * 8) * BG_LD + kk + ((lane >> 3) & 1) * 8) * 2),
                  bf[nj][0], bf[nj][1], bf[nj][2], bf[nj][3]);
#pragma unroll
      for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int nj = 0; nj < 2; nj++) {
          sat_mma(acc[mi][2 * nj], a[mi], bf[nj][0], bf[nj][1]);
          sat_mma(acc[mi][2 * nj + 1], a[mi], bf[nj][2], bf[nj][3]);
        }
    }
    if (kt + 1 < nk) store(b ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < 2; mi++)
#pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      const int r = m0 + wm + mi * 16 + g, n = n0 + wn + ni * 8 + 2 * t;
      if (n >= N) continue;   // N is even
      if (r < R) *reinterpret_cast<float2*>(y + (size_t)r * N + n) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      if (r + 8 < R) *reinterpret_cast<float2*>(y + (size_t)(r + 8) * N + n) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
    }
}

// sparse_attn for decode steps, split over the row's entries (MQA: one KV row serves every head): sa_part does chunk c
// of SA_CH entries (entry e < WIN: window position p - WIN + 1 + e, else compressed idx[e - WIN]; missing ones masked)
// for SA_HG heads: its KV rows loaded once, scores, the chunk's max m and sum l of exp(s - m), and the partial
// sum_e bf16(exp(s_e - m)) kv_e -> part[r][h][c][LAT], ml[r][h][c]. grid (R, nc, nh / SA_HG), block 256
constexpr int SA_CH = 32, SA_HG = 8;   // entries per chunk (<= 32: a lane each in the softmax), heads per block
static __global__ void __launch_bounds__(256) sa_part(const bf16* __restrict__ q, int nh, const bf16* __restrict__ win,
                                                     const bf16* __restrict__ ring, const int* __restrict__ pos,
                                                     const int* __restrict__ idx, const uint8_t* __restrict__ cache, int nc,
                                                     float* __restrict__ part, float2* __restrict__ ml) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ __align__(16) bf16 kv[SA_CH][LAT];
  __shared__ __align__(16) bf16 qs[SA_HG][LAT];
  __shared__ float pr[SA_HG][SA_CH];
  __shared__ int valid[SA_CH];
  const int r = blockIdx.x, c = blockIdx.y, g = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const int p = pos[r], pos0 = pos[0];
  {
    const uint4* s = reinterpret_cast<const uint4*>(q + ((size_t)r * nh + g * SA_HG) * LAT);
    uint4* d = reinterpret_cast<uint4*>(&qs[0][0]);
    for (int i = t; i < SA_HG * LAT / 8; i += 256) d[i] = s[i];
  }
  for (int j = w; j < SA_CH; j += 8) {   // a warp per KV row: 512 bf16 = 64 x 16 B
    const int e = c * SA_CH + j;
    const bf16* src = nullptr;
    const uint8_t* pk = nullptr;   // a packed compressed entry: lane l decodes elements 16 l ..
    if (e < WIN) {
      const int pp = p - (WIN - 1) + e;
      if (pp >= 0) src = pp >= pos0 ? win + (size_t)(pp - pos0) * LAT : ring + (size_t)(pp % RING) * LAT;
    } else {
      const int jj = idx[(size_t)r * ITOPK + e - WIN];
      if (jj >= 0) pk = cache + (size_t)jj * CKV_B;
    }
    uint4* d = reinterpret_cast<uint4*>(&kv[j][0]);
    if (src) {
      const uint4* s = reinterpret_cast<const uint4*>(src);
      d[lane] = s[lane];
      d[lane + 32] = s[lane + 32];
    } else if (pk) {
      ckv_group16(pk, lane, &kv[j][16 * lane]);
    } else {
      d[lane] = d[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane == 0) valid[j] = src || pk;
  }
  __syncthreads();
  {   // scores of head w: lane holds dims 64 k + 2 lane (+1), k < 8; lane j keeps entry j's score
    const float scale = 0.044194173824159216f;   // 512^-0.5
    float qf[16];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qs[w][k * 64 + 2 * lane]));
      qf[2 * k] = v.x; qf[2 * k + 1] = v.y;
    }
    float mys = -INFINITY, m = -INFINITY;
    for (int j = 0; j < SA_CH; j++) {
      float d = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv[j][k * 64 + 2 * lane]));
        d += qf[2 * k] * v.x + qf[2 * k + 1] * v.y;
      }
      for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      d = valid[j] ? d * scale : -INFINITY;
      m = fmaxf(m, d);
      if (lane == j) mys = d;
    }
    const float e = m == -INFINITY ? 0.f : expf(mys - m);
    float l = e;
    for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane < SA_CH) pr[w][lane] = bfr(e);   // (lanes >= SA_CH: e = 0)
    if (lane == 0) ml[((size_t)r * nh + g * SA_HG + w) * nc + c] = make_float2(m, l);
  }
  __syncthreads();
  // partial PV: thread -> dims 4 dq .. 4 dq + 3 of heads 4 hh .. 4 hh + 3
  const int dq = t & 127, hh = t >> 7;
  float acc[4][4] = {};
  for (int j = 0; j < SA_CH; j++) {
    const uint2 u = *reinterpret_cast<const uint2*>(&kv[j][dq * 4]);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float pj = pr[hh * 4 + i][j];
      acc[i][0] += pj * a.x; acc[i][1] += pj * a.y; acc[i][2] += pj * b.x; acc[i][3] += pj * b.y;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
    *reinterpret_cast<float4*>(part + (((size_t)r * nh + g * SA_HG + hh * 4 + i) * nc + c) * LAT + dq * 4) =
        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
}
// sa_part for 32 heads per block (grid (R, nc, nh / 32)): each KV row loaded once for all of them (sa_part loads it
// once per 8 heads). Warp w scores heads w, w + 8, .., its q from global into registers; the same sums in the same
// order per head as sa_part
static __global__ void __launch_bounds__(256) sa_part32(const bf16* __restrict__ q, int nh, const bf16* __restrict__ win,
                                                       const bf16* __restrict__ ring, const int* __restrict__ pos,
                                                       const int* __restrict__ idx, const uint8_t* __restrict__ cache, int nc,
                                                       float* __restrict__ part, float2* __restrict__ ml) {
  constexpr int HG = 32;
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ __align__(16) bf16 kv[SA_CH][LAT];
  __shared__ float pr[HG][SA_CH];
  __shared__ int valid[SA_CH];
  const int r = blockIdx.x, c = blockIdx.y, g = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const int p = pos[r], pos0 = pos[0];
  for (int j = w; j < SA_CH; j += 8) {   // a warp per KV row: 512 bf16 = 64 x 16 B
    const int e = c * SA_CH + j;
    const bf16* src = nullptr;
    const uint8_t* pk = nullptr;   // a packed compressed entry: lane l decodes elements 16 l ..
    if (e < WIN) {
      const int pp = p - (WIN - 1) + e;
      if (pp >= 0) src = pp >= pos0 ? win + (size_t)(pp - pos0) * LAT : ring + (size_t)(pp % RING) * LAT;
    } else {
      const int jj = idx[(size_t)r * ITOPK + e - WIN];
      if (jj >= 0) pk = cache + (size_t)jj * CKV_B;
    }
    uint4* d = reinterpret_cast<uint4*>(&kv[j][0]);
    if (src) {
      const uint4* s = reinterpret_cast<const uint4*>(src);
      d[lane] = s[lane];
      d[lane + 32] = s[lane + 32];
    } else if (pk) {
      ckv_group16(pk, lane, &kv[j][16 * lane]);
    } else {
      d[lane] = d[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane == 0) valid[j] = src || pk;
  }
  __syncthreads();
  const float scale = 0.044194173824159216f;   // 512^-0.5
  for (int hi = 0; hi < HG / 8; hi++) {   // head w + 8 hi: lane holds dims 64 k + 2 lane (+1); lane j keeps entry j's score
    const int hl = w + 8 * hi;
    const bf16* qr = q + ((size_t)r * nh + g * HG + hl) * LAT;
    float qf[16];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qr + k * 64 + 2 * lane));
      qf[2 * k] = v.x; qf[2 * k + 1] = v.y;
    }
    float mys = -INFINITY, m = -INFINITY;
    for (int j = 0; j < SA_CH; j++) {
      float d = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv[j][k * 64 + 2 * lane]));
        d += qf[2 * k] * v.x + qf[2 * k + 1] * v.y;
      }
      for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      d = valid[j] ? d * scale : -INFINITY;
      m = fmaxf(m, d);
      if (lane == j) mys = d;
    }
    const float e = m == -INFINITY ? 0.f : expf(mys - m);
    float l = e;
    for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane < SA_CH) pr[hl][lane] = bfr(e);   // (lanes >= SA_CH: e = 0)
    if (lane == 0) ml[((size_t)r * nh + g * HG + hl) * nc + c] = make_float2(m, l);
  }
  __syncthreads();
  // partial PV: thread -> dims 4 dq .. 4 dq + 3 of heads 16 hh .. 16 hh + 15
  const int dq = t & 127, hh = t >> 7;
  float acc[HG / 2][4] = {};
  for (int j = 0; j < SA_CH; j++) {
    const uint2 u = *reinterpret_cast<const uint2*>(&kv[j][dq * 4]);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
#pragma unroll
    for (int i = 0; i < HG / 2; i++) {
      const float pj = pr[hh * (HG / 2) + i][j];
      acc[i][0] += pj * a.x; acc[i][1] += pj * a.y; acc[i][2] += pj * b.x; acc[i][3] += pj * b.y;
    }
  }
#pragma unroll
  for (int i = 0; i < HG / 2; i++)
    *reinterpret_cast<float4*>(part + (((size_t)r * nh + g * HG + hh * (HG / 2) + i) * nc + c) * LAT + dq * 4) =
        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
}
// sa_part's chunks of (r, h) combined: o = bf16(sum_c e^(m_c - M) part_c / (sum_c e^(m_c - M) l_c + e^(sink_h - M))),
// inverse RoPE on the last 64 dims. grid (R, nh), block 128
static __global__ void __launch_bounds__(128) sa_combine(const float* __restrict__ part, const float2* __restrict__ ml,
                                                        int nh, int nc, const float* __restrict__ sink,
                                                        const int* __restrict__ pos, const float2* __restrict__ tab,
                                                        bf16* __restrict__ o) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float v[LAT];
  __shared__ float wc[(WIN + ITOPK) / SA_CH];
  const int r = blockIdx.x, hh = blockIdx.y, t = threadIdx.x;
  const size_t b = (size_t)r * nh + hh;
  float M = -INFINITY;
  for (int c = 0; c < nc; c++) M = fmaxf(M, ml[b * nc + c].x);
  float den = expf(sink[hh] - M);
  for (int c = 0; c < nc; c++) {
    const float2 x = ml[b * nc + c];
    const float f = x.x == -INFINITY ? 0.f : expf(x.x - M);
    den += f * x.y;
    if (t == 0) wc[c] = f;
  }
  __syncthreads();
  const float inv = 1.f / den;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = t + 128 * j;
    float a = 0.f;
    for (int c = 0; c < nc; c++) a += wc[c] * part[(b * nc + c) * LAT + i];
    v[i] = bfr(a * inv);
  }
  __syncthreads();
  if (t < RD / 2) {   // inverse RoPE (conjugate rotation)
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = v[LAT - RD + 2 * t], bb = v[LAT - RD + 2 * t + 1];
    rot(a, bb, cs.x, -cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(bb);
  }
  __syncthreads();
  for (int i = t; i < LAT; i += 128) o[b * LAT + i] = __float2bfloat16(v[i]);
}

// the step's window KV rows into the layer's ring (the last RING rows of a longer step). grid R, block 64
static __global__ void ring_write(const bf16* __restrict__ kvw, const int* __restrict__ pos, int R, bf16* __restrict__ ring) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x;
  if (r < R - RING) return;
  const uint4* s = reinterpret_cast<const uint4*>(kvw + (size_t)r * LAT);
  uint4* d = reinterpret_cast<uint4*>(ring + (size_t)(pos[r] % RING) * LAT);
  d[threadIdx.x] = s[threadIdx.x];   // 512 bf16 = 64 x 16 B
}

// prefix one-hot pre-mix: block 0 collapses with stream 0. grid ceil(R * 4 / 256), block 256
static __global__ void one_hot_pre(float* __restrict__ pre, int R) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < R * HC) pre[i] = i % HC == 0 ? 1.f : 0.f;
}

// wo_a input: o [R][nh][512] bf16 -> per group g of 8 heads x[g][r][4096] f16. grid (R, ng), block 256
static __global__ void group_rows(const bf16* __restrict__ o, int R, int ng, __half* __restrict__ x) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, g = blockIdx.y;
  const bf16* src = o + ((size_t)r * ng + g) * 8 * LAT;
  __half* dst = x + ((size_t)g * R + r) * 8 * LAT;
  for (int i = threadIdx.x; i < 8 * LAT; i += 256) dst[i] = __float2half(__bfloat162float(src[i]));
}
// wo_b input: y[g][r][1024] fp32 -> x[r][g * 1024 + i] f16 of bf16(y). grid (R, ng), block 256
static __global__ void ungroup_rows(const float* __restrict__ y, int R, int ng, __half* __restrict__ x) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, g = blockIdx.y;
  for (int i = threadIdx.x; i < 1024; i += 256)
    x[((size_t)r * ng + g) * 1024 + i] = __float2half(bfr(y[((size_t)g * R + r) * 1024 + i]));
}

// ---------------------------------------------------------------- MoE

// router: s = sqrt(softplus(l)), experts = top-TK of s + bias, w = s / (sum + 1e-20) * route_scale. one warp per row.
// NEX experts (384; the DSpark drafter's 128, top-3). pair_e / pair_w [R][TK]. grid ceil(R / 8), block 256
template <int NEX = NE, int TK = TOPK>
static __global__ void route(const float* __restrict__ logits, const float* __restrict__ bias, int R, float scale,
                      int* __restrict__ pair_e, float* __restrict__ pair_w, const float* __restrict__ bias_vl = nullptr,
                      const uint8_t* __restrict__ img = nullptr, float topk_thresh = 0.f) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= R) return;
  if (img && bias_vl && img[r]) bias = bias_vl;   // an image-span row: the VL routing bias (model.py's Gate)
  float sv[NEX / 32], sb[NEX / 32];
  for (int i = 0; i < NEX / 32; i++) {
    const float l = logits[(size_t)r * NEX + lane + 32 * i];
    const float sp = l > 20.f ? l : log1pf(expf(l));
    sv[i] = sqrtf(sp);
    sb[i] = sv[i] + bias[lane + 32 * i];
  }
  float wsel[TK];
  int esel[TK];
  float sum = 0.f;
  for (int k = 0; k < TK; k++) {
    float best = -INFINITY;
    int be = 1 << 30;
    for (int i = 0; i < NEX / 32; i++)
      if (sb[i] > best || (sb[i] == best && lane + 32 * i < be)) { best = sb[i]; be = lane + 32 * i; }
    for (int m = 16; m; m >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, m);
      const int oe = __shfl_xor_sync(0xffffffffu, be, m);
      if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
    }
    esel[k] = be;
    const float sw = __shfl_sync(0xffffffffu, sv[be / 32], be % 32);
    wsel[k] = sw;
    sum += sw;
    if (lane == be % 32) sb[be / 32] = -INFINITY;
  }
  if (topk_thresh > 0.f) {
    const float cut = topk_thresh * wsel[0];
    sum = wsel[0];
    for (int k = 1; k < TK; k++) {
      if (wsel[k] < cut) { esel[k] = -1; wsel[k] = 0.f; }
      else sum += wsel[k];
    }
  }
  if (lane < TK) {
    pair_e[r * TK + lane] = esel[lane];
    pair_w[r * TK + lane] = wsel[lane] / (sum + 1e-20f) * scale;
  }
}

// decode MoE slots in exl3::gemv's layout from the step's pairs [R][K1]: the union of the rows' experts in first-seen
// order (slot_expert, n_slots), each pair's slot (row_slot [R][KS]) and its weight (slot_w [slot][R]; 0 where the row
// does not use the slot). shared_e >= 0: slot 0 is that expert for every row (weight 1, row_slot's last entry; KS =
// K1 + 1), else KS = K1. A thread per pair (R * K1 <= 128): first occurrences numbered by a block scan. grid 1, block 128
static __global__ void __launch_bounds__(128) pairs_slots(const int* __restrict__ pair_e, const float* __restrict__ pair_w,
                                                   int R, int K1, int shared_e, int* __restrict__ n_slots,
                                                   int* __restrict__ slot_expert, float* __restrict__ slot_w,
                                                   int* __restrict__ row_slot) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ int es[128], ss[128], wsum[4];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5, P = R * K1, off = shared_e >= 0, KS = K1 + off;
  if (t < P) es[t] = pair_e[t];
  __syncthreads();
  int f = -1;   // the pair's first occurrence of its expert (-1 if pruned)
  const bool valid = t < P && es[t] >= 0;
  if (valid) {
    f = t;
    for (int q = 0; q < t; q++)
      if (es[q] == es[t]) { f = q; break; }
  }
  const bool first = valid && f == t;
  const unsigned b = __ballot_sync(0xffffffffu, first);
  if (lane == 0) wsum[w] = __popc(b);
  __syncthreads();
  int base = off;
  for (int i = 0; i < w; i++) base += wsum[i];
  if (first) ss[t] = base + __popc(b & ((1u << lane) - 1));
  const int ns = off + wsum[0] + wsum[1] + wsum[2] + wsum[3];
  for (int i = t; i < ns * R; i += 128) slot_w[i] = off && i < R ? 1.f : 0.f;
  __syncthreads();
  if (first) slot_expert[ss[t]] = es[t];
  if (t < P) {
    const int r = t / K1;
    if (valid) {
      const int s = ss[f];
      row_slot[r * KS + t % K1] = s;
      slot_w[s * R + r] = pair_w[t];
    } else {
      row_slot[r * KS + t % K1] = -1;
    }
  }
  if (off && t < R) row_slot[t * KS + K1] = 0;
  if (t == 0) {
    if (off) slot_expert[0] = shared_e;
    *n_slots = ns;
  }
}

// Fused pairs_slots + exl3::slot_rows in ONE 128-thread block (100% bit-identical to running both sequentially):
// eliminates 40 extra kernel launches + 40 global DRAM round-trips of row_slot/n_slots per decode step!
static __global__ void __launch_bounds__(128) pairs_slots_and_rows(const int* __restrict__ pair_e,
                                                                   const float* __restrict__ pair_w,
                                                                   int R, int K1, int shared_e,
                                                                   int* __restrict__ n_slots,
                                                                   int* __restrict__ slot_expert,
                                                                   float* __restrict__ slot_w,
                                                                   int* __restrict__ row_slot,
                                                                   int* __restrict__ cnt,
                                                                   int* __restrict__ rows,
                                                                   int* __restrict__ jpos) {
  pdl_wait();
  __shared__ int es[128], ss[128], wsum[4], rs_sh[128];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5, P = R * K1, off = shared_e >= 0, KS = K1 + off;
  if (t < P) es[t] = pair_e[t];
  __syncthreads();
  int f = -1;
  const bool valid = t < P && es[t] >= 0;
  if (valid) {
    f = t;
    for (int q = 0; q < t; q++)
      if (es[q] == es[t]) { f = q; break; }
  }
  const bool first = valid && f == t;
  const unsigned b = __ballot_sync(0xffffffffu, first);
  if (lane == 0) wsum[w] = __popc(b);
  __syncthreads();
  int base = off;
  for (int i = 0; i < w; i++) base += wsum[i];
  if (first) ss[t] = base + __popc(b & ((1u << lane) - 1));
  const int ns = off + wsum[0] + wsum[1] + wsum[2] + wsum[3];
  for (int i = t; i < ns * R; i += 128) slot_w[i] = off && i < R ? 1.f : 0.f;
  __syncthreads();
  if (first) slot_expert[ss[t]] = es[t];
  if (t < P) {
    const int r = t / K1;
    const int s = valid ? ss[f] : -1;
    rs_sh[r * KS + t % K1] = s;
    row_slot[r * KS + t % K1] = s;
    if (valid) slot_w[s * R + r] = pair_w[t];
  }
  if (off && t < R) {
    rs_sh[t * KS + K1] = 0;
    row_slot[t * KS + K1] = 0;
  }
  if (t == 0) {
    if (off) slot_expert[0] = shared_e;
    *n_slots = ns;
  }
  __syncthreads();
  // Phase 2 (fused exl3::slot_rows directly from shared-memory rs_sh -> zero global round-trip!)
  for (int s = t; s < ns; s += 128) {
    int c = 0;
    for (int r = 0; r < R; r++) {
      int hit = -1;
      for (int k = 0; k < KS; k++)
        if (rs_sh[r * KS + k] == s) hit = k;
      if (hit < 0) continue;
      for (int k = 0; k < KS; k++)
        if (rs_sh[r * KS + k] == s) jpos[r * KS + k] = c;
      rows[s * R + c++] = r;
    }
    cnt[s] = c;
  }
}

// shared expert middle: g = bf16(z[r][i]), u = bf16(z[r][I + i]); h = bf16(silu(min(g, L)) * clamp(u, +-L)) -> f16.
// grid R, block 256
static __global__ void swiglu_rows(const float* __restrict__ z, int I, float limit, __half* __restrict__ hout) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < I; i += 256) {
    const float g = fminf(bfr(z[(size_t)r * 2 * I + i]), limit);
    const float u = fminf(fmaxf(bfr(z[(size_t)r * 2 * I + I + i]), -limit), limit);
    hout[(size_t)r * I + i] = __float2half(bfr(g / (1.f + expf(-g)) * u));
  }
}

static __global__ void add_rows(float* __restrict__ y, const float* __restrict__ x, size_t n) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] += x[i];
}

// ---------------------------------------------------------------- DSpark drafter

// target hiddens for the drafter: out[r][slot] = bf16(mean over the 4 hc streams of h[r]) (rows ld apart, 3 slots of
// D: layers 37, 38, 39). grid (D / 256, R), block 256
static __global__ void hc_mean(const bf16* __restrict__ h, int slot, bf16* __restrict__ out) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const bf16* x = h + (size_t)r * HC * D;
  const float v = (__bfloat162float(x[d]) + __bfloat162float(x[D + d]) + __bfloat162float(x[2 * D + d]) +
                   __bfloat162float(x[3 * D + d])) * 0.25f;
  out[((size_t)r * 3 + slot) * D + d] = __float2bfloat16(v);
}

// MXFP8 activations from bf16 (fp8::quant_mx8's rules; the drafter's main_proj input can exceed f16). one thread per 32
static __global__ void quant_mx8_bf(const bf16* __restrict__ x, size_t n, uint8_t* __restrict__ q, uint8_t* __restrict__ sc) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (b * 32 >= n) return;
  float v[32], amax = 0.f;
  for (int i = 0; i < 32; i++) { v[i] = __bfloat162float(x[b * 32 + i]); amax = fmaxf(amax, fabsf(v[i])); }
  int e = amax > 0.f ? (int)ceilf(log2f(amax / 448.f)) : 0;
  if (amax > 0.f && amax / exp2f((float)e) > 448.f) e++;
  const float s = exp2f((float)e);
  for (int i = 0; i < 32; i++) q[b * 32 + i] = __nv_cvt_float_to_fp8(__fdiv_rn(v[i], s), __NV_SATFINITE, __NV_E4M3);
  sc[b] = (uint8_t)(e + 127);
}

// drafter attention (DSparkAttention): block row r (position pos[r]) attends to the main window KV of positions
// max(0, P - 127) .. P (ring [RING], position % RING) and to every row of its block (win [B]: no mask inside the block),
// with sink; inverse RoPE on the output. grid (B, nh), block 128
static __global__ void __launch_bounds__(128) dspark_attn(const bf16* __restrict__ q, int nh, const bf16* __restrict__ win,
                                                   int B, const bf16* __restrict__ ring, const int* __restrict__ pos,
                                                   const float* __restrict__ sink, const float2* __restrict__ tab,
                                                   bf16* __restrict__ o) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float qs[LAT];
  __shared__ float s[WIN + 16];
  __shared__ const bf16* src[WIN + 16];
  __shared__ float red[4];
  __shared__ int n_s;
  const int r = blockIdx.x, hh = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
  for (int i = t; i < LAT; i += 128) qs[i] = __bfloat162float(q[((size_t)r * nh + hh) * LAT + i]);
  if (t == 0) {
    const int P = pos[0] - 1;   // the window holds positions up to the block's first - 1 (on the device: graphs)
    int n = 0;
    for (int pp = max(0, P - WIN + 1); pp <= P; pp++) src[n++] = ring + (size_t)(pp % RING) * LAT;
    for (int j = 0; j < B; j++) src[n++] = win + (size_t)j * LAT;
    n_s = n;
  }
  __syncthreads();
  const int n = n_s;
  const float scale = 0.044194173824159216f;   // 512^-0.5
  for (int c = w; c < n; c += 4) {
    const bf16* kv = src[c];
    float d = 0.f;
    for (int i = lane; i < LAT; i += 32) d += qs[i] * __bfloat162float(kv[i]);
    for (int m = 16; m; m >>= 1) d += __shfl_xor_sync(0xffffffffu, d, m);
    if (lane == 0) s[c] = d * scale;
  }
  __syncthreads();
  float mx = -1e30f;
  for (int c = t; c < n; c += 128) mx = fmaxf(mx, s[c]);
  for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if (lane == 0) red[w] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  float den = 0.f;
  for (int c = t; c < n; c += 128) { const float e = expf(s[c] - mx); s[c] = e; den += e; }
  for (int m = 16; m; m >>= 1) den += __shfl_xor_sync(0xffffffffu, den, m);
  if (lane == 0) red[w] = den;
  __syncthreads();
  den = red[0] + red[1] + red[2] + red[3] + expf(sink[hh] - mx);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c = 0; c < n; c++) {
    const float pc = bfr(s[c]);
    const bf16* kv = src[c];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += pc * __bfloat162float(kv[t + 128 * j]);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; j++) qs[t + 128 * j] = bfr(acc[j] / den);
  __syncthreads();
  if (t < RD / 2) {   // inverse RoPE
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = qs[LAT - RD + 2 * t], b = qs[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, -cs.y);
    qs[LAT - RD + 2 * t] = bfr(a); qs[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  for (int i = t; i < LAT; i += 128) o[((size_t)r * nh + hh) * LAT + i] = __float2bfloat16(qs[i]);
}

// Multi-sequence dspark_attn for graph-captured dspark_draft_multi: grid (k * B, nh), block 128.
// Each sequence seq = r / B reads its own ring pointer rings[seq] + stage_off and RoPE ring tabs[seq].
static __global__ void __launch_bounds__(128) dspark_attn_multi(const bf16* __restrict__ q, int nh,
                                                                const bf16* __restrict__ win, int B, size_t stage_off,
                                                                const bf16* const* __restrict__ rings,
                                                                const int* __restrict__ pos, const float* __restrict__ sink,
                                                                const float2* const* __restrict__ tabs,
                                                                bf16* __restrict__ o) {
  pdl_wait();
  __shared__ float qs[LAT];
  __shared__ float s[WIN + 16];
  __shared__ const bf16* src[WIN + 16];
  __shared__ float red[4];
  __shared__ int n_s;
  const int r = blockIdx.x, seq = r / B, hh = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const bf16* ring = rings[seq] + stage_off;
  const bf16* wseq = win + (size_t)(seq * B) * LAT;
  const float2* tab = tabs[seq];
  for (int i = t; i < LAT; i += 128) qs[i] = __bfloat162float(q[((size_t)r * nh + hh) * LAT + i]);
  if (t == 0) {
    const int P = pos[seq * B] - 1;
    int n = 0;
    for (int pp = max(0, P - WIN + 1); pp <= P; pp++) src[n++] = ring + (size_t)(pp % RING) * LAT;
    for (int j = 0; j < B; j++) src[n++] = wseq + (size_t)j * LAT;
    n_s = n;
  }
  __syncthreads();
  const int n = n_s;
  const float scale = 0.044194173824159216f;
  for (int c = w; c < n; c += 4) {
    const bf16* kv = src[c];
    float d = 0.f;
    for (int i = lane; i < LAT; i += 32) d += qs[i] * __bfloat162float(kv[i]);
    for (int m = 16; m; m >>= 1) d += __shfl_xor_sync(0xffffffffu, d, m);
    if (lane == 0) s[c] = d * scale;
  }
  __syncthreads();
  float mx = -1e30f;
  for (int c = t; c < n; c += 128) mx = fmaxf(mx, s[c]);
  for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if (lane == 0) red[w] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  float den = 0.f;
  for (int c = t; c < n; c += 128) { const float e = expf(s[c] - mx); s[c] = e; den += e; }
  for (int m = 16; m; m >>= 1) den += __shfl_xor_sync(0xffffffffu, den, m);
  if (lane == 0) red[w] = den;
  __syncthreads();
  den = red[0] + red[1] + red[2] + red[3] + expf(sink[hh] - mx);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c = 0; c < n; c++) {
    const float pc = bfr(s[c]);
    const bf16* kv = src[c];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += pc * __bfloat162float(kv[t + 128 * j]);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; j++) qs[t + 128 * j] = bfr(acc[j] / den);
  __syncthreads();
  if (t < RD / 2) {
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = qs[LAT - RD + 2 * t], b = qs[LAT - RD + 2 * t + 1];
    rot(a, b, cs.x, -cs.y);
    qs[LAT - RD + 2 * t] = bfr(a); qs[LAT - RD + 2 * t + 1] = bfr(b);
  }
  __syncthreads();
  for (int i = t; i < LAT; i += 128) o[((size_t)r * nh + hh) * LAT + i] = __float2bfloat16(qs[i]);
}

// one bf16 row -> f16 (the Markov embedding of a token, the bias head's input). grid 1, block 256
static __global__ void row_bf_to_h(const bf16* __restrict__ x, int n, __half* __restrict__ y) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  for (int i = threadIdx.x; i < n; i += 256) y[i] = __float2half(__bfloat162float(x[i]));
}

// y = f16(table[*id]) (row n wide: the Markov embedding of a token picked on the device). grid 1, block 256
static __global__ void row_bf_to_h_id(const bf16* __restrict__ table, const int* __restrict__ id, int n, __half* __restrict__ y) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const bf16* x = table + (size_t)*id * n;
  for (int i = threadIdx.x; i < n; i += 256) y[i] = __float2half(__bfloat162float(x[i]));
}

// y[i] += b[i]. grid ceil(n / 256), block 256
static __global__ void add_vec(float* __restrict__ y, const float* __restrict__ b, int n) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] += b[i];
}

// draft confidences: c[r] = sigmoid(w . [x[r] (bf16, D), memb[r] (bf16, 256)]) in fp32 (DSparkConfidenceHead).
// grid B, block 256
static __global__ void dspark_conf(const bf16* __restrict__ x, const bf16* __restrict__ memb, const int* __restrict__ tok,
                            int mrank, const float* __restrict__ w, float* __restrict__ c) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float sh[8];
  const int r = blockIdx.x;
  float a = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) a += __bfloat162float(x[(size_t)r * D + d]) * w[d];
  const bf16* m = memb + (size_t)tok[r] * mrank;
  for (int d = threadIdx.x; d < mrank; d += 256) a += __bfloat162float(m[d]) * w[D + d];
  a = block_sum256(a, sh);
  if (threadIdx.x == 0) c[r] = 1.f / (1.f + expf(-a));
}

// ---------------------------------------------------------------- Engram

// gated add: kv [R][(4 + 1) * D] (all-reduced wkv output), qk [4][D]; per stream k: key = bf16(kv[k]), value =
// bf16(kv[4]); dot = sum h qk key * rsqrt(mean h^2 + eps) rsqrt(mean key^2 + eps) / sqrt(D);
// h += sigmoid(signed sqrt(max(|dot|, 1e-6))) * value. grid (R, 4), block 256
static __global__ void __launch_bounds__(256) engram_gate(const float* __restrict__ kv, const float* __restrict__ qk, float eps,
                                                   bf16* __restrict__ h, const uint8_t* __restrict__ img = nullptr) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  __shared__ float sh[8];
  const int r = blockIdx.x, k = blockIdx.y;
  if (img && img[r]) return;   // an image-span row: the gate is shut (model.py's Engram token_mask)
  bf16* x = h + ((size_t)r * HC + k) * D;
  const float* key = kv + ((size_t)r * (HC + 1) + k) * D;
  const float* val = kv + ((size_t)r * (HC + 1) + HC) * D;
  float hh = 0.f, kk = 0.f, dd = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float a = __bfloat162float(x[d]), b = bfr(key[d]);
    hh += a * a; kk += b * b; dd += a * qk[(size_t)k * D + d] * b;
  }
  hh = block_sum256(hh, sh);
  kk = block_sum256(kk, sh);
  dd = block_sum256(dd, sh);
  const float dot = dd * rsqrtf(hh / D + eps) * rsqrtf(kk / D + eps) * 0.013975424859373685f;   // D^-0.5
  const float gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
  for (int d = threadIdx.x; d < D; d += 256) x[d] = __float2bfloat16(__bfloat162float(x[d]) + gate * bfr(val[d]));
}

// ---------------------------------------------------------------- Recurrent-depth loop (WorkspaceEntry, LoopCD, Stem LoRA)

// WorkspaceEntry RMS scalars per (token, hc_stream) row m in [0, M): rms_out[m*3 + {0: 1/rms_af, 1: 1/rms_sf, 2: rms_af/rms_ns}].
// Matches vllm_loop/dsv41_loop/math_ops.py (eps = 1e-6, fp32). grid M, block 256
static __global__ void __launch_bounds__(256) loop_entry_rms(const bf16* __restrict__ anchor, const bf16* __restrict__ s,
                                                             int M, float* __restrict__ rms_out) {
  pdl_wait();
  __shared__ float sh[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  const bf16* ap = anchor + (size_t)m * D;
  const bf16* sp = s + (size_t)m * D;
  float ss_a = 0.f, ss_s = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float a = __bfloat162float(ap[d]), b = __bfloat162float(sp[d]);
    ss_a += a * a;
    ss_s += b * b;
  }
  ss_a = block_sum256(ss_a, sh);
  ss_s = block_sum256(ss_s, sh);
  if (threadIdx.x == 0) {
    const float rms_a = sqrtf(ss_a / D + 1e-6f);
    const float rms_s = sqrtf(ss_s / D + 1e-6f);
    const float inv_a = 1.f / rms_a;
    const float inv_s = 1.f / rms_s;
    const float rms_ns = sqrtf((ss_s * inv_s * inv_s) / D + 1e-6f);
    rms_out[m * 3 + 0] = inv_a;
    rms_out[m * 3 + 1] = inv_s;
    rms_out[m * 3 + 2] = rms_a / rms_ns;
  }
}

// WorkspaceEntry first matmul: mid[m][j] = concat(ns[m], na[m]) . a_t[j], a_t [er, 2*D] fp32.
// Tiles 8 rows per block so a_t[j] is read once per 8 rows. grid (er, ceil(M / 8)), block 256
static __global__ void __launch_bounds__(256) loop_entry_proj_a(const bf16* __restrict__ anchor, const bf16* __restrict__ s,
                                                                const float* __restrict__ rms_in, const float* __restrict__ a_t,
                                                                int M, int er, float* __restrict__ mid) {
  pdl_wait();
  __shared__ float sh[8][8];
  const int j = blockIdx.x, m0 = blockIdx.y * 8, nm = min(8, M - m0);
  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
  float inv_a[8], inv_s[8], acc[8] = {};
  for (int m = 0; m < nm; m++) {
    inv_a[m] = rms_in[(m0 + m) * 3 + 0];
    inv_s[m] = rms_in[(m0 + m) * 3 + 1];
  }
  const float* as_row = a_t + (size_t)j * (2 * D);
  const float* aa_row = as_row + D;
  for (int d = t; d < D; d += 256) {
    const float ws = as_row[d], wa = aa_row[d];
#pragma unroll
    for (int m = 0; m < 8; m++) {
      if (m < nm) {
        const size_t idx = (size_t)(m0 + m) * D + d;
        acc[m] += __bfloat162float(s[idx]) * inv_s[m] * ws + __bfloat162float(anchor[idx]) * inv_a[m] * wa;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; m++) {
    if (m < nm) {
      float v = acc[m];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) sh[m][wp] = v;
    }
  }
  __syncthreads();
  if (t < nm) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) sum += sh[t][w];
    mid[(size_t)(m0 + t) * er + j] = sum;
  }
}

// WorkspaceEntry second matmul + gated residual: out = bf16(af + tanh(gs) * (s_hat - af) + gm * (mid @ B)).
// In-place out == s is safe: each thread reads and writes only its own (m, d). er <= 128.
// grid (D / 128, ceil(M / 8)), block 128
static __global__ void __launch_bounds__(128) loop_entry_apply(const bf16* __restrict__ anchor, const bf16* __restrict__ s,
                                                               const float* __restrict__ rms_in, const float* __restrict__ mid,
                                                               const float* __restrict__ b, const float* __restrict__ gs,
                                                               const float* __restrict__ gm, int M, int er,
                                                               bf16* __restrict__ out) {
  pdl_wait();
  __shared__ float smid[8][128];
  const int d = blockIdx.x * 128 + threadIdx.x;
  const int m0 = blockIdx.y * 8, nm = min(8, M - m0);
  if (threadIdx.x < er)
    for (int m = 0; m < nm; m++) smid[m][threadIdx.x] = mid[(size_t)(m0 + m) * er + threadIdx.x];
  __syncthreads();
  float delta[8] = {};
  for (int j = 0; j < er; j++) {
    const float bv = b[(size_t)j * D + d];
#pragma unroll
    for (int m = 0; m < 8; m++)
      if (m < nm) delta[m] += smid[m][j] * bv;
  }
  for (int m = 0; m < nm; m++) {
    const int mi = m0 + m, k = mi & 3;
    const size_t idx = (size_t)mi * D + d;
    const float af = __bfloat162float(anchor[idx]);
    const float sf = __bfloat162float(s[idx]);
    const float s_hat = (sf * rms_in[mi * 3 + 1]) * rms_in[mi * 3 + 2];
    const float gsv = tanhf(gs[(size_t)k * D + d]);
    const float gmv = gm[(size_t)k * D + d];
    out[idx] = __float2bfloat16(af + gsv * (s_hat - af) + gmv * delta[m]);
  }
}

// LoopCD-Hidden (arXiv:2610.02185): pushed = final + omega * (final - ref), RMS-matched back to final per (token, stream).
// D = 5120 = 256 * 20: every thread holds its 20 elements in registers. grid M, block 256
static __global__ void __launch_bounds__(256) loop_cd_apply(bf16* __restrict__ final_h, const bf16* __restrict__ ref_h,
                                                            int M, float omega) {
  pdl_wait();
  __shared__ float sh[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  bf16* fp = final_h + (size_t)m * D;
  const bf16* rp = ref_h + (size_t)m * D;
  float pv[D / 256];
  float ss_m = 0.f, ss_p = 0.f;
#pragma unroll
  for (int i = 0; i < D / 256; i++) {
    const int d = threadIdx.x + i * 256;
    const float mf = __bfloat162float(fp[d]), rf = __bfloat162float(rp[d]);
    const float p = mf + omega * (mf - rf);
    pv[i] = p;
    ss_m += mf * mf;
    ss_p += p * p;
  }
  ss_m = block_sum256(ss_m, sh);
  ss_p = block_sum256(ss_p, sh);
  const float sc = sqrtf(ss_m / D + 1e-6f) / sqrtf(ss_p / D + 1e-6f);
#pragma unroll
  for (int i = 0; i < D / 256; i++) {
    const int d = threadIdx.x + i * 256;
    fp[d] = __float2bfloat16(pv[i] * sc);
  }
}

// Stem LoRA part 1: mid[r][j] = x[r] . a_t[j], x [R, K] f16, a_t [rank, K] fp32. grid (rank, ceil(R / 8)), block 256
static __global__ void __launch_bounds__(256) lora_proj_a(const __half* __restrict__ x, const float* __restrict__ a_t,
                                                          int R, int K, int rank, float* __restrict__ mid) {
  pdl_wait();
  __shared__ float sh[8][8];
  const int j = blockIdx.x, r0 = blockIdx.y * 8, nr = min(8, R - r0);
  const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
  float acc[8] = {};
  const float* ar = a_t + (size_t)j * K;
  for (int k = t; k < K; k += 256) {
    const float av = ar[k];
#pragma unroll
    for (int m = 0; m < 8; m++)
      if (m < nr) acc[m] += __half2float(x[(size_t)(r0 + m) * K + k]) * av;
  }
#pragma unroll
  for (int m = 0; m < 8; m++) {
    if (m < nr) {
      float v = acc[m];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) sh[m][wp] = v;
    }
  }
  __syncthreads();
  if (t < nr) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) sum += sh[t][w];
    mid[(size_t)(r0 + t) * rank + j] = sum;
  }
}

// Stem LoRA part 2: y[r * ldy + n] += scale * (mid[r] . b[:, n]), b [rank, N] fp32, rank <= 64.
// grid (ceil(N / 128), ceil(R / 8)), block 128
template <class OutT>
static __global__ void __launch_bounds__(128) lora_proj_b(const float* __restrict__ mid, const float* __restrict__ b,
                                                          int R, int N, int ldy, int rank, float scale,
                                                          OutT* __restrict__ y) {
  pdl_wait();
  __shared__ float smid[8][64];
  const int r0 = blockIdx.y * 8, nr = min(8, R - r0);
  for (int idx = threadIdx.x; idx < nr * rank; idx += 128)
    smid[idx / rank][idx % rank] = mid[(size_t)(r0 + idx / rank) * rank + (idx % rank)];
  __syncthreads();
  const int n = blockIdx.x * 128 + threadIdx.x;
  if (n >= N) return;
  float acc[8] = {};
  for (int j = 0; j < rank; j++) {
    const float bv = b[(size_t)j * N + n];
#pragma unroll
    for (int m = 0; m < 8; m++)
      if (m < nr) acc[m] += smid[m][j] * bv;
  }
  for (int m = 0; m < nr; m++) {
    const float d = scale * acc[m];
    if constexpr (std::is_same_v<OutT, float>) {
      y[(size_t)(r0 + m) * ldy + n] += d;
    } else {
      const size_t idx = (size_t)(r0 + m) * ldy + n;
      y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + bfr(d));
    }
  }
}

}  // namespace ve::ds
