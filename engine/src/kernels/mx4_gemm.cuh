#pragma once
// Native OCP MXFP4 (E2M1 + UE8M0 scale per 32 k) weight-streaming GEMM & MoE kernels for GB10 (sm_121a).
//
// Tile layout (engine/tools/convert_nemochonk.py mx4_tiles):
//   tile (mt, kt) covers 16 rows x 64 k, ordered [mt][kt] (row-tile major).
//   w: 512 B per tile, identical A-fragment nibble order to fp4_gemm.cuh (low nibble = even k, high = odd k).
//   s: 32 B per tile: [16 rows][2 UE8M0 bytes] (byte 0 = k0..31 -> steps j=0,1; byte 1 = k32..63 -> steps j=2,3).
//
// UE8M0 scale conversion to BF16 is BIT-EXACT for all e in [1..254] (2^-126 .. 2^127):
//   uint16_t bf_bits = (uint16_t)e << 7;
// E2M1x2 bytes are decoded via hardware __nv_cvt_fp4x2_to_halfraw2, converted to bf16x2, scaled by the exact
// UE8M0 bf16x2 power-of-two, and fed into mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (fp32 accum).
//
// Supports both:
//   - Decode / verify (R <= 16): union-deduplicated expert GEMM (w1 + fused clamped ReLU^2, w2 + weighted accum)
//   - Prefill (R > 16): grouped expert GEMM (up to 64 rows per group, identical rank-order reduction)
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

#include "kernels/pdl.cuh"

namespace ve::mx4 {

struct Mx4Matrix {
  const uint8_t* w = nullptr;  // [n/16][k/64] tiles of 512 B
  const uint8_t* s = nullptr;  // [n/16][k/64] tiles of 32 B (UE8M0)
  int n = 0, k = 0;
};

constexpr int KT = 64;
constexpr int KSPLIT = 4;
constexpr int THREADS = KSPLIT * 32;  // 128 threads = 4 warps splitting K

__device__ __forceinline__ void mma16816_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact UE8M0 byte -> __nv_bfloat162 (both lanes = 2^(e - 127), exact for all e in [1..254]; e==0 -> 0).
__device__ __forceinline__ __nv_bfloat162 ue8m0_to_bf162(uint32_t e) {
  const uint16_t b = (e > 0u && e < 255u) ? (uint16_t)(e << 7) : (uint16_t)0;
  const uint32_t u = (uint32_t)b | ((uint32_t)b << 16);
  return *reinterpret_cast<const __nv_bfloat162*>(&u);
}

// Decode 2 E2M1 nibbles (packed in low byte) and scale by exact BF16 power-of-two scale.
__device__ __forceinline__ uint32_t pair_scaled_bf16(uint32_t byte, __nv_bfloat162 sc) {
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 b2 = __hmul2(__float22bfloat162_rn(f), sc);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp) {
  const float c = clamp_scale * tanhf(x * inv_clamp);
  const float r = c > 0.f ? c : 0.f;
  return r * r;
}

template <int RMAX>
struct Cfg {
  static constexpr int NT = (RMAX + 7) / 8;
  static constexpr int KC = RMAX <= 16 ? 1024 : 512;
  static constexpr int LD = KC + 8;  // conflict-free bf16 row stride
  static constexpr size_t xs_bytes() { return (size_t)NT * 8 * LD * sizeof(__nv_bfloat16); }
  static constexpr size_t smem_bytes() { return xs_bytes() + (size_t)(KSPLIT - 1) * NT * 4 * 32 * sizeof(float); }
};

// Split-K reduction across KSPLIT warps in fixed warp order (deterministic).
template <int RMAX>
__device__ __forceinline__ void reduce_splitk(float (&acc)[Cfg<RMAX>::NT][4], float* red) {
  constexpr int NT = Cfg<RMAX>::NT;
  const int wk = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (wk > 0) {
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[(((wk - 1) * NT + n) * 4 + e) * 32 + lane] = acc[n][e];
  }
  __syncthreads();
  if (wk > 0) return;
#pragma unroll
  for (int w = 0; w < KSPLIT - 1; w++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[n][e] += red[((w * NT + n) * 4 + e) * 32 + lane];
}

// Accumulate one m16 tile over R contiguous activation rows x[0..R-1][0..K-1] (bf16).
template <int RMAX>
__device__ __forceinline__ void accumulate_dense(const Mx4Matrix& W, const __nv_bfloat16* __restrict__ x, int R,
                                                 int mt, int wk, __nv_bfloat16* xs, float (&acc)[Cfg<RMAX>::NT][4]) {
  using C = Cfg<RMAX>;
  constexpr int TPW = (C::KC / KT + KSPLIT - 1) / KSPLIT;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  const int nt_active = (R + 7) / 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  // Zero padding rows once
  if (R < nt_active * 8) {
    for (int i = threadIdx.x; i < (nt_active * 8 - R) * (C::KC / 8); i += blockDim.x) {
      const int r = R + i / (C::KC / 8), c = (i % (C::KC / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = make_uint4(0, 0, 0, 0);
    }
  }
  for (int kc = 0; kc < W.k; kc += C::KC) {
    const int klen = min(C::KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    uint4 wv[TPW];
    uint16_t sg[TPW], sg8[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * ktiles + kt0 + tt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W.s + tile * 32);
        sg[i] = __ldcs(sp + g);
        sg8[i] = __ldcs(sp + g + 8);
      }
    }
    if (kc == 0) pdl_wait();
    __syncthreads();
    for (int i = threadIdx.x; i < R * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) =
          *reinterpret_cast<const uint4*>(x + (size_t)r * W.k + kc + c);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt >= ntiles) break;
      const int kl = tt * KT;
      const __nv_bfloat162 s0_lo = ue8m0_to_bf162(sg[i] & 0xffu);
      const __nv_bfloat162 s0_hi = ue8m0_to_bf162((sg[i] >> 8) & 0xffu);
      const __nv_bfloat162 s1_lo = ue8m0_to_bf162(sg8[i] & 0xffu);
      const __nv_bfloat162 s1_hi = ue8m0_to_bf162((sg8[i] >> 8) & 0xffu);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t bf[C::NT][2];
#pragma unroll
        for (int n = 0; n < C::NT; n++) {
          if (n < nt_active) {
            const __nv_bfloat16* bp = xs + (n * 8 + g) * C::LD + kl + j * 16 + 2 * t;
            bf[n][0] = *reinterpret_cast<const uint32_t*>(bp);
            bf[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
          }
        }
        const uint32_t word = (&wv[i].x)[j];
        const __nv_bfloat162 s0 = (j < 2) ? s0_lo : s0_hi;
        const __nv_bfloat162 s1 = (j < 2) ? s1_lo : s1_hi;
        uint32_t a[4];
        a[0] = pair_scaled_bf16(word & 0xffu, s0);
        a[1] = pair_scaled_bf16((word >> 8) & 0xffu, s1);
        a[2] = pair_scaled_bf16((word >> 16) & 0xffu, s0);
        a[3] = pair_scaled_bf16((word >> 24) & 0xffu, s1);
#pragma unroll
        for (int n = 0; n < C::NT; n++)
          if (n < nt_active) mma16816_bf16(acc[n], a, bf[n][0], bf[n][1]);
      }
    }
  }
}

// Accumulate one m16 tile over `nrows` gathered rows: row i reads x + row_idx[i] * ldx (bf16).
template <int RMAX>
__device__ __forceinline__ void accumulate_gather(const Mx4Matrix& W, const __nv_bfloat16* __restrict__ x, int ldx,
                                                  const int* __restrict__ row_idx, int nrows, int mt, int wk,
                                                  __nv_bfloat16* xs, float (&acc)[Cfg<RMAX>::NT][4]) {
  using C = Cfg<RMAX>;
  constexpr int TPW = (C::KC / KT + KSPLIT - 1) / KSPLIT;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  const int nt_active = (nrows + 7) / 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  if (nrows < nt_active * 8) {
    for (int i = threadIdx.x; i < (nt_active * 8 - nrows) * (C::KC / 8); i += blockDim.x) {
      const int r = nrows + i / (C::KC / 8), c = (i % (C::KC / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = make_uint4(0, 0, 0, 0);
    }
  }
  for (int kc = 0; kc < W.k; kc += C::KC) {
    const int klen = min(C::KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    uint4 wv[TPW];
    uint16_t sg[TPW], sg8[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * ktiles + kt0 + tt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W.s + tile * 32);
        sg[i] = __ldcs(sp + g);
        sg8[i] = __ldcs(sp + g + 8);
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nrows * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) =
          *reinterpret_cast<const uint4*>(x + (size_t)row_idx[r] * ldx + kc + c);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt >= ntiles) break;
      const int kl = tt * KT;
      const __nv_bfloat162 s0_lo = ue8m0_to_bf162(sg[i] & 0xffu);
      const __nv_bfloat162 s0_hi = ue8m0_to_bf162((sg[i] >> 8) & 0xffu);
      const __nv_bfloat162 s1_lo = ue8m0_to_bf162(sg8[i] & 0xffu);
      const __nv_bfloat162 s1_hi = ue8m0_to_bf162((sg8[i] >> 8) & 0xffu);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t bf[C::NT][2];
#pragma unroll
        for (int n = 0; n < C::NT; n++) {
          if (n < nt_active) {
            const __nv_bfloat16* bp = xs + (n * 8 + g) * C::LD + kl + j * 16 + 2 * t;
            bf[n][0] = *reinterpret_cast<const uint32_t*>(bp);
            bf[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
          }
        }
        const uint32_t word = (&wv[i].x)[j];
        const __nv_bfloat162 s0 = (j < 2) ? s0_lo : s0_hi;
        const __nv_bfloat162 s1 = (j < 2) ? s1_lo : s1_hi;
        uint32_t a[4];
        a[0] = pair_scaled_bf16(word & 0xffu, s0);
        a[1] = pair_scaled_bf16((word >> 8) & 0xffu, s1);
        a[2] = pair_scaled_bf16((word >> 16) & 0xffu, s0);
        a[3] = pair_scaled_bf16((word >> 24) & 0xffu, s1);
#pragma unroll
        for (int n = 0; n < C::NT; n++)
          if (n < nt_active) mma16816_bf16(acc[n], a, bf[n][0], bf[n][1]);
      }
    }
  }
}

// ---- Multi-M-Tile Zero-Split-K MoE Kernels (16x less activation DRAM traffic in prefill, 4x fewer blocks in decode!) ----
// Decode (R <= 16):  4 warps (128 threads), 1 m16/warp -> BM = 64 output rows/block, KC = 256, smem = 8.4 KiB!
// Prefill (R > 16):  8 warps (256 threads), 2 m16/warp -> BM = 256 output rows/block, KC = 256, smem = 16.9 KiB!
// Every warp loops strictly sequentially over kc = 0, 256, 512, ... -> 100% deterministic & bit-invariant across R!
template <int RMAX, int M_PER_WARP, int NWARPS>
__device__ __forceinline__ void accumulate_gather_multi(const Mx4Matrix& W, const __nv_bfloat16* __restrict__ x, int ldx,
                                                        const int* __restrict__ row_idx, int nrows, int mt_base,
                                                        __nv_bfloat16* xs, float (&acc)[M_PER_WARP][(RMAX + 7) / 8][4]) {
  constexpr int NT = (RMAX + 7) / 8;
  constexpr int KC = 256;
  constexpr int LD = KC + 8;
  constexpr int BTHREADS = NWARPS * 32;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  const int nt_active = (nrows + 7) / 8;
#pragma unroll
  for (int m = 0; m < M_PER_WARP; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;

  if (nrows < nt_active * 8) {
    for (int i = threadIdx.x; i < (nt_active * 8 - nrows) * (KC / 8); i += BTHREADS) {
      const int r = nrows + i / (KC / 8), c = (i % (KC / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * LD + c) = make_uint4(0, 0, 0, 0);
    }
  }
  for (int kc = 0; kc < W.k; kc += KC) {
    const int klen = min(KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    __syncthreads();
    for (int i = threadIdx.x; i < nrows * (klen / 8); i += BTHREADS) {
      const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * LD + c) =
          *reinterpret_cast<const uint4*>(x + (size_t)row_idx[r] * ldx + kc + c);
    }
    __syncthreads();
    for (int tt = 0; tt < ntiles; tt++) {
      const int kl = tt * KT;
      uint4 wv[M_PER_WARP];
      __nv_bfloat162 s0_lo[M_PER_WARP], s0_hi[M_PER_WARP], s1_lo[M_PER_WARP], s1_hi[M_PER_WARP];
#pragma unroll
      for (int m = 0; m < M_PER_WARP; m++) {
        const size_t tile = (size_t)(mt_base + m) * ktiles + kt0 + tt;
        wv[m] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W.s + tile * 32);
        const uint16_t sg = __ldcs(sp + g);
        const uint16_t sg8 = __ldcs(sp + g + 8);
        s0_lo[m] = ue8m0_to_bf162(sg & 0xffu);
        s0_hi[m] = ue8m0_to_bf162((sg >> 8) & 0xffu);
        s1_lo[m] = ue8m0_to_bf162(sg8 & 0xffu);
        s1_hi[m] = ue8m0_to_bf162((sg8 >> 8) & 0xffu);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t bf[NT][2];
#pragma unroll
        for (int n = 0; n < NT; n++) {
          if (n < nt_active) {
            const __nv_bfloat16* bp = xs + (n * 8 + g) * LD + kl + j * 16 + 2 * t;
            bf[n][0] = *reinterpret_cast<const uint32_t*>(bp);
            bf[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
          }
        }
#pragma unroll
        for (int m = 0; m < M_PER_WARP; m++) {
          const uint32_t word = (&wv[m].x)[j];
          const __nv_bfloat162 s0 = (j < 2) ? s0_lo[m] : s0_hi[m];
          const __nv_bfloat162 s1 = (j < 2) ? s1_lo[m] : s1_hi[m];
          uint32_t a[4];
          a[0] = pair_scaled_bf16(word & 0xffu, s0);
          a[1] = pair_scaled_bf16((word >> 8) & 0xffu, s1);
          a[2] = pair_scaled_bf16((word >> 16) & 0xffu, s0);
          a[3] = pair_scaled_bf16((word >> 24) & 0xffu, s1);
#pragma unroll
          for (int n = 0; n < NT; n++)
            if (n < nt_active) mma16816_bf16(acc[m][n], a, bf[n][0], bf[n][1]);
        }
      }
    }
  }
}

// Grouped MX4 W1 + Clamped Squared-ReLU: grid (inter / (16 * NWARPS * M_PER_WARP), max_groups), block (NWARPS * 32)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4>
static __global__ void __launch_bounds__(NWARPS * 32)
grouped_w1_relu2(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                 int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                 const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                 const int* __restrict__ pair_list, int topk, const __nv_bfloat16* __restrict__ x,
                 __nv_bfloat16* __restrict__ hpair, float clamp_scale) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  constexpr int NT = (RMAX + 7) / 8;
  constexpr int LD = 256 + 8;
  __shared__ __align__(16) __nv_bfloat16 xs[NT * 8 * LD];
  __shared__ int rows[RMAX], pairs[RMAX];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += NWARPS * 32) {
    pairs[i] = pair_list[off + i];
    rows[i] = pairs[i] / topk;
  }
  __syncthreads();
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt_base = (blockIdx.x * NWARPS + warp) * M_PER_WARP;
  Mx4Matrix W{w1_c + (size_t)e * w1_cs, w1_s + (size_t)e * w1_ss, inter, lat};
  float acc[M_PER_WARP][NT][4];
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS>(W, x, lat, rows, cnt, mt_base, xs, acc);
  const float inv_clamp = 1.f / clamp_scale;
  const int nt_active = (cnt + 7) / 8;
#pragma unroll
  for (int m = 0; m < M_PER_WARP; m++) {
    const int row0 = (mt_base + m) * 16 + g, row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      if (n >= nt_active) break;
      const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < cnt) {
        hpair[(size_t)pairs[c0] * inter + row0] = __float2bfloat16(clamped_relu2(acc[m][n][0], clamp_scale, inv_clamp));
        hpair[(size_t)pairs[c0] * inter + row1] = __float2bfloat16(clamped_relu2(acc[m][n][2], clamp_scale, inv_clamp));
      }
      if (c1 < cnt) {
        hpair[(size_t)pairs[c1] * inter + row0] = __float2bfloat16(clamped_relu2(acc[m][n][1], clamp_scale, inv_clamp));
        hpair[(size_t)pairs[c1] * inter + row1] = __float2bfloat16(clamped_relu2(acc[m][n][3], clamp_scale, inv_clamp));
      }
    }
  }
}

// Grouped MX4 W2 (weighted by pair_w): grid (lat / (16 * NWARPS * M_PER_WARP), max_groups), block (NWARPS * 32)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4>
static __global__ void __launch_bounds__(NWARPS * 32)
grouped_w2(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
           int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
           const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
           const float* __restrict__ pair_w, const __nv_bfloat16* __restrict__ hpair, float* __restrict__ ypair) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  constexpr int NT = (RMAX + 7) / 8;
  constexpr int LD = 256 + 8;
  __shared__ __align__(16) __nv_bfloat16 xs[NT * 8 * LD];
  __shared__ int pairs[RMAX];
  __shared__ float pw[RMAX];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += NWARPS * 32) {
    const int p = pair_list[off + i];
    pairs[i] = p;
    pw[i] = pair_w[p];
  }
  __syncthreads();
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt_base = (blockIdx.x * NWARPS + warp) * M_PER_WARP;
  Mx4Matrix W{w2_c + (size_t)e * w2_cs, w2_s + (size_t)e * w2_ss, lat, inter};
  float acc[M_PER_WARP][NT][4];
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS>(W, hpair, inter, pairs, cnt, mt_base, xs, acc);
  const int nt_active = (cnt + 7) / 8;
#pragma unroll
  for (int m = 0; m < M_PER_WARP; m++) {
    const int row0 = (mt_base + m) * 16 + g, row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      if (n >= nt_active) break;
      const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < cnt) {
        const float w0 = pw[c0];
        ypair[(size_t)pairs[c0] * lat + row0] = acc[m][n][0] * w0;
        ypair[(size_t)pairs[c0] * lat + row1] = acc[m][n][2] * w0;
      }
      if (c1 < cnt) {
        const float w1 = pw[c1];
        ypair[(size_t)pairs[c1] * lat + row0] = acc[m][n][1] * w1;
        ypair[(size_t)pairs[c1] * lat + row1] = acc[m][n][3] * w1;
      }
    }
  }
}

// ---- Deterministic per-row reduction of topk pair outputs: out[r][d] = sum_{k=0..topk-1} ypair[r*topk + k][d].
// grid (ceil(lat/256), R), block 256
static __global__ void reduce_pairs(const float* __restrict__ ypair, int lat, int topk, float* __restrict__ out) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= lat) return;
  float s = 0.f;
  const float* base = ypair + (size_t)r * topk * lat + d;
  for (int k = 0; k < topk; k++) s += base[(size_t)k * lat];
  out[(size_t)r * lat + d] = s;
}

}  // namespace ve::mx4
