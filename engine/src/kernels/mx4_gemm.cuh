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
#include <cuda_fp8.h>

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
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp));
  const float r = t > 0.f ? (clamp_scale * t) : 0.f;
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

// Exact inverse of frag_to_native_reg (bijection on 512B tile) for bit-exact decode from in-place native mx4 weights.
__device__ __forceinline__ uint4 native_to_frag_reg(const uint4& a, int lane) {
  const int g = lane >> 2, t = lane & 3, sh = t * 8;
  const uint32_t ax0 = __shfl_sync(0xffffffffu, a.x, g * 4 + 0);
  const uint32_t ay0 = __shfl_sync(0xffffffffu, a.y, g * 4 + 0);
  const uint32_t ax1 = __shfl_sync(0xffffffffu, a.x, g * 4 + 1);
  const uint32_t ay1 = __shfl_sync(0xffffffffu, a.y, g * 4 + 1);
  const uint32_t ax2 = __shfl_sync(0xffffffffu, a.x, g * 4 + 2);
  const uint32_t ay2 = __shfl_sync(0xffffffffu, a.y, g * 4 + 2);
  const uint32_t ax3 = __shfl_sync(0xffffffffu, a.x, g * 4 + 3);
  const uint32_t ay3 = __shfl_sync(0xffffffffu, a.y, g * 4 + 3);
  const uint32_t az0 = __shfl_sync(0xffffffffu, a.z, g * 4 + 0);
  const uint32_t aw0 = __shfl_sync(0xffffffffu, a.w, g * 4 + 0);
  const uint32_t az1 = __shfl_sync(0xffffffffu, a.z, g * 4 + 1);
  const uint32_t aw1 = __shfl_sync(0xffffffffu, a.w, g * 4 + 1);
  const uint32_t az2 = __shfl_sync(0xffffffffu, a.z, g * 4 + 2);
  const uint32_t aw2 = __shfl_sync(0xffffffffu, a.w, g * 4 + 2);
  const uint32_t az3 = __shfl_sync(0xffffffffu, a.z, g * 4 + 3);
  const uint32_t aw3 = __shfl_sync(0xffffffffu, a.w, g * 4 + 3);
  auto pack4 = [sh](uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) -> uint32_t {
    return ((b0 >> sh) & 0xffu) | (((b1 >> sh) & 0xffu) << 8) | (((b2 >> sh) & 0xffu) << 16) | (((b3 >> sh) & 0xffu) << 24);
  };
  return make_uint4(pack4(ax0, ay0, ax1, ay1), pack4(ax2, ay2, ax3, ay3),
                    pack4(az0, aw0, az1, aw1), pack4(az2, aw2, az3, aw3));
}

// ---- Multi-M-Tile Zero-Split-K MoE Kernels (16x less activation DRAM traffic in prefill, 4x fewer blocks in decode!) ----
// Decode (R <= 16):  4 warps (128 threads), 1 m16/warp -> BM = 64 output rows/block, KC = 256, smem = 8.4 KiB!
// Prefill (R > 16):  8 warps (256 threads), 2 m16/warp -> BM = 256 output rows/block, KC = 256, smem = 16.9 KiB!
// Every warp loops strictly sequentially over kc = 0, 256, 512, ... -> 100% deterministic & bit-invariant across R!
template <int RMAX, int M_PER_WARP, int NWARPS, bool NATIVE = false>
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
    if (ntiles == 4 && M_PER_WARP == 1) {
      uint4 wv[4];
      uint16_t sg[4], sg8[4];
#pragma unroll
      for (int tt = 0; tt < 4; tt++) {
        const size_t tile = (size_t)mt_base * ktiles + kt0 + tt;
        const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        wv[tt] = NATIVE ? native_to_frag_reg(raw, lane) : raw;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(W.s + tile * 32);
        sg[tt] = __ldcs(sp + g);
        sg8[tt] = __ldcs(sp + g + 8);
      }
#pragma unroll
      for (int tt = 0; tt < 4; tt++) {
        const int kl = tt * KT;
        const __nv_bfloat162 s0_lo = ue8m0_to_bf162(sg[tt] & 0xffu);
        const __nv_bfloat162 s0_hi = ue8m0_to_bf162((sg[tt] >> 8) & 0xffu);
        const __nv_bfloat162 s1_lo = ue8m0_to_bf162(sg8[tt] & 0xffu);
        const __nv_bfloat162 s1_hi = ue8m0_to_bf162((sg8[tt] >> 8) & 0xffu);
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
          const uint32_t word = (&wv[tt].x)[j];
          const __nv_bfloat162 s0 = (j < 2) ? s0_lo : s0_hi;
          const __nv_bfloat162 s1 = (j < 2) ? s1_lo : s1_hi;
          uint32_t a[4];
          a[0] = pair_scaled_bf16(word & 0xffu, s0);
          a[1] = pair_scaled_bf16((word >> 8) & 0xffu, s1);
          a[2] = pair_scaled_bf16((word >> 16) & 0xffu, s0);
          a[3] = pair_scaled_bf16((word >> 24) & 0xffu, s1);
#pragma unroll
          for (int n = 0; n < NT; n++)
            if (n < nt_active) mma16816_bf16(acc[0][n], a, bf[n][0], bf[n][1]);
        }
      }
    } else {
      for (int tt = 0; tt < ntiles; tt++) {
        const int kl = tt * KT;
        uint4 wv[M_PER_WARP];
        __nv_bfloat162 s0_lo[M_PER_WARP], s0_hi[M_PER_WARP], s1_lo[M_PER_WARP], s1_hi[M_PER_WARP];
#pragma unroll
        for (int m = 0; m < M_PER_WARP; m++) {
          const size_t tile = (size_t)(mt_base + m) * ktiles + kt0 + tt;
          const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
          wv[m] = NATIVE ? native_to_frag_reg(raw, lane) : raw;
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
}

// Grouped MX4 W1 + Clamped Squared-ReLU: grid (inter / (16 * NWARPS * M_PER_WARP), max_groups), block (NWARPS * 32)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4, bool NATIVE = false>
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
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS, NATIVE>(W, x, lat, rows, cnt, mt_base, xs, acc);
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
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4, bool NATIVE = false>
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
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS, NATIVE>(W, hpair, inter, pairs, cnt, mt_base, xs, acc);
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

// ---- Blackwell Native Block-Scaled FP8-MMA (248 TFLOPS) Grouped Prefill Kernels (RMAX=64, BM=128) ----
// Converts checkpoint MXFP4 (E2M1 + UE8M0/32) -> exact E4M3 via a 512-byte smem LUT (zero scale multiply; UE8M0 handled
// directly by Blackwell hardware mma.kind::mxf8f6f4.m16n8k32!) and quantizes each 64-row activation chunk ONCE to
// permuted MXFP8 in shared memory. 2x Tensor Core throughput + 2x larger expert groups (64 vs 32) -> ~3-4x faster MoE prefill!
__device__ __forceinline__ void mma_mx8_pf(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ void init_e2m1_e4m3_lut(uint16_t lut[256]) {
  constexpr uint8_t E2M1_TO_E4M3[8] = {0x00u, 0x30u, 0x38u, 0x3cu, 0x40u, 0x44u, 0x48u, 0x4cu};
  const int b = threadIdx.x;  // 256 threads -> 1 entry per thread!
  const uint8_t lo = E2M1_TO_E4M3[b & 7] | (uint8_t)((b & 8) << 4);
  const uint8_t hi = E2M1_TO_E4M3[(b >> 4) & 7] | (uint8_t)((b & 0x80) );
  lut[b] = (uint16_t)lo | ((uint16_t)hi << 8);
}

// Quantize 32 bf16 values -> permuted E4M3 matching mx4_tiles k-slots + UE8M0 scale.
__device__ __forceinline__ void quant_bf16_32_perm(const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_q,
                                                   uint8_t* __restrict__ dst_s) {
  float v[32], amax = 0.f;
  const uint4* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 u = p[j];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(b2[i]);
      v[8 * j + 2 * i] = f.x;
      v[8 * j + 2 * i + 1] = f.y;
    }
  }
#pragma unroll
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
  const float s = __fdiv_rn(amax, 448.f);
  int eb = 127;
  float inv = 1.f;
  if (s > 0.f) {
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    eb = (int)(bits >> 23);
    if (eb < 1) eb = 1;
    else if (eb > 254) eb = 254;
    inv = (eb < 254) ? __uint_as_float((uint32_t)(254 - eb) << 23) : __uint_as_float(0x00400000u);
  }
  uint8_t q[32];
#pragma unroll
  for (int i = 0; i < 32; i++)
    q[i] = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(v[i], inv), __NV_SATFINITE, __NV_E4M3);
  uint32_t* qo = reinterpret_cast<uint32_t*>(dst_q);
#pragma unroll
  for (int tt = 0; tt < 4; tt++) {
    qo[tt] = (uint32_t)q[2 * tt] | ((uint32_t)q[2 * tt + 1] << 8) |
             ((uint32_t)q[8 + 2 * tt] << 16) | ((uint32_t)q[8 + 2 * tt + 1] << 24);
    qo[4 + tt] = (uint32_t)q[16 + 2 * tt] | ((uint32_t)q[16 + 2 * tt + 1] << 8) |
                 ((uint32_t)q[24 + 2 * tt] << 16) | ((uint32_t)q[24 + 2 * tt + 1] << 24);
  }
  *dst_s = (uint8_t)eb;
}

// Pre-quantize BF16 activation matrix x [R, K] -> permuted MXFP8 xq [R, K] + xs [R, K/32] ONCE per layer!
// grid R, block 256 (8 warps, each warp quantizes 32-element blocks with coalesced uint32 stores!)
static __global__ void __launch_bounds__(256)
quant_bf16_perm_mat(const __nv_bfloat16* __restrict__ x, int R, int K,
                    uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
  __shared__ uint8_t q_tmp[8][32];
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (r >= R) return;
  const int nblk = K >> 5;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq + (size_t)r * K;
  uint8_t* sr = xs + (size_t)r * nblk;
  const int po = (lane & 16) | (((lane & 7) >> 1) << 2) | (((lane & 8) >> 3) << 1) | (lane & 1);
  for (int blk = warp; blk < nblk; blk += 8) {
    const float v = __bfloat162float(xr[blk * 32 + lane]);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = __fdiv_rn(am, 448.f);
    int eb = 127;
    float inv = 1.f;
    if (s > 0.f) {
      uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
      eb = (int)(bits >> 23);
      if (eb < 1) eb = 1;
      else if (eb > 254) eb = 254;
      inv = (eb < 254) ? __uint_as_float((uint32_t)(254 - eb) << 23) : __uint_as_float(0x00400000u);
    }
    q_tmp[warp][po] = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(v, inv), __NV_SATFINITE, __NV_E4M3);
    __syncwarp();
    if (lane < 8) reinterpret_cast<uint32_t*>(qr + blk * 32)[lane] = reinterpret_cast<const uint32_t*>(q_tmp[warp])[lane];
    if (lane == 0) sr[blk] = (uint8_t)eb;
    __syncwarp();
  }
}

// 8 warps (256 threads) = 8 distinct m-tiles (BM=128, 1 m-tile per warp -> ZERO duplicate DRAM weight loads!)
// Reads pre-quantized permuted MXFP8 activations directly (ZERO redundant quantization across grid.x blocks!).
// When CONTIG_ROWS=true, reads contiguous rows [row_off .. row_off + nrows - 1] (zero indirect gather!).
template <int RMAX, typename ShUnion, bool CONTIG_ROWS = false>
__device__ __forceinline__ void accumulate_gather_pf_q(const Mx4Matrix& W, const uint8_t* __restrict__ xq,
                                                       const uint8_t* __restrict__ xs, int ldx,
                                                       const int* __restrict__ row_idx, int nrows, int mt0,
                                                       ShUnion& sh, float (&acc)[RMAX / 8][4], int row_off = 0) {
  constexpr int N_TILES = RMAX / 8;
  constexpr int KC = (RMAX > 64) ? 128 : 256;
  constexpr int KS = KC / 32;
  __shared__ uint16_t lut[256];
  init_e2m1_e4m3_lut(lut);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt = mt0 + warp;
  const int nt_active = (nrows + 7) / 8;
  const int ktiles = W.k / KT;
  const int lds = ldx >> 5;
  const int mi = lane >> 3, rr = lane & 7;

#pragma unroll
  for (int n = 0; n < N_TILES; n++) {
    acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f;
  }

  const int pad_rows = nt_active * 8 - nrows;
  if (pad_rows > 0) {
    for (int i = threadIdx.x; i < pad_rows * (KC / 16); i += 256) {
      const int r = nrows + i / (KC / 16), pc = i % (KC / 16);
      *reinterpret_cast<uint4*>(&sh.q.xs_q[r][pc * 16]) = make_uint4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < pad_rows * KS; i += 256) {
      sh.q.xs_s[nrows + i / KS][i % KS] = 0x7fu;
    }
  }

  for (int kc = 0; kc < W.k; kc += KC) {
    const int klen = min(KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT, ks_n = klen >> 5, n16 = klen >> 4;
    __syncthreads();
    const int total_16 = nrows * n16;
    for (int i = threadIdx.x; i < total_16; i += 256) {
      const int r = i / n16, pc = i % n16;
      const int gr = CONTIG_ROWS ? (row_off + r) : row_idx[r];
      *reinterpret_cast<uint4*>(&sh.q.xs_q[r][pc * 16]) =
          __ldg(reinterpret_cast<const uint4*>(xq + (size_t)gr * ldx + kc + pc * 16));
    }
    const int total_s = nrows * ks_n;
    for (int i = threadIdx.x; i < total_s; i += 256) {
      const int r = i / ks_n, ks = i % ks_n;
      const int gr = CONTIG_ROWS ? (row_off + r) : row_idx[r];
      sh.q.xs_s[r][ks] = __ldg(xs + (size_t)gr * lds + (kc >> 5) + ks);
    }
    __syncthreads();

    for (int tt = 0; tt < ntiles; tt++) {
      const size_t tile = (size_t)mt * ktiles + kt0 + tt;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
      const uint16_t sg = __ldg(reinterpret_cast<const uint16_t*>(W.s + tile * 32) + (t == 0 ? g : g + 8));
      const uint32_t a0[4] = {
          (uint32_t)lut[wv.x & 0xffu] | ((uint32_t)lut[(wv.x >> 16) & 0xffu] << 16),
          (uint32_t)lut[(wv.x >> 8) & 0xffu] | ((uint32_t)lut[wv.x >> 24] << 16),
          (uint32_t)lut[wv.y & 0xffu] | ((uint32_t)lut[(wv.y >> 16) & 0xffu] << 16),
          (uint32_t)lut[(wv.y >> 8) & 0xffu] | ((uint32_t)lut[wv.y >> 24] << 16),
      };
      const uint32_t a1[4] = {
          (uint32_t)lut[wv.z & 0xffu] | ((uint32_t)lut[(wv.z >> 16) & 0xffu] << 16),
          (uint32_t)lut[(wv.z >> 8) & 0xffu] | ((uint32_t)lut[wv.z >> 24] << 16),
          (uint32_t)lut[wv.w & 0xffu] | ((uint32_t)lut[(wv.w >> 16) & 0xffu] << 16),
          (uint32_t)lut[(wv.w >> 8) & 0xffu] | ((uint32_t)lut[wv.w >> 24] << 16),
      };
      const uint32_t sa0 = (uint32_t)(sg & 0xffu);
      const uint32_t sa1 = (uint32_t)((sg >> 8) & 0xffu);
      const int ks0 = tt * 2, ks1 = tt * 2 + 1;
#pragma unroll
      for (int nt = 0; nt < N_TILES; nt += 2) {
        if (nt >= nt_active) break;
        const uint8_t* ap0 = &sh.q.xs_q[(nt + (mi >> 1)) * 8 + rr][ks0 * 32 + (mi & 1) * 16];
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap0)));
        const uint32_t sb00 = sh.q.xs_s[nt * 8 + g][ks0];
        const uint32_t sb01 = (nt + 1 < nt_active) ? sh.q.xs_s[(nt + 1) * 8 + g][ks0] : 0x7fu;
        mma_mx8_pf(acc[nt], a0, b00, b01, sa0, sb00);
        if (nt + 1 < nt_active) mma_mx8_pf(acc[nt + 1], a0, b10, b11, sa0, sb01);

        const uint8_t* ap1 = &sh.q.xs_q[(nt + (mi >> 1)) * 8 + rr][ks1 * 32 + (mi & 1) * 16];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap1)));
        const uint32_t sb10 = sh.q.xs_s[nt * 8 + g][ks1];
        const uint32_t sb11 = (nt + 1 < nt_active) ? sh.q.xs_s[(nt + 1) * 8 + g][ks1] : 0x7fu;
        mma_mx8_pf(acc[nt], a1, b00, b01, sa1, sb10);
        if (nt + 1 < nt_active) mma_mx8_pf(acc[nt + 1], a1, b10, b11, sa1, sb11);
      }
    }
  }
}

// Clean direct-write MX4 W1 + Clamped ReLU^2 -> BF16 hpair (RMAX=64, BM=128, NO ep[32][129] -> low registers & 3 blocks/SM!).
template <int RMAX>
static __global__ void __launch_bounds__(256)
grouped_w1_relu2_pf_bf(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                       int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                       const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                       const int* __restrict__ pair_list, int topk,
                       const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                       __nv_bfloat16* __restrict__ hpair_bf, float clamp_scale) {
  constexpr int KC = (RMAX > 64) ? 128 : 256;
  struct ShBuf {
    struct {
      __align__(16) uint8_t xs_q[RMAX][KC + 16];
      uint8_t xs_s[RMAX][KC / 32];
    } q;
  };
  __shared__ ShBuf sh;
  __shared__ int rows[RMAX], pairs[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += 256) {
    pairs[i] = pair_list[off + i];
    rows[i] = pairs[i] / topk;
  }
  __syncthreads();
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w1_c + (size_t)e * w1_cs, w1_s + (size_t)e * w1_ss, inter, lat};
  float acc[RMAX / 8][4];
  accumulate_gather_pf_q<RMAX>(W, xq, xs, lat, rows, cnt, mt0, sh, acc);

  const float inv_clamp = 1.f / clamp_scale;
  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int nt = 0; nt < RMAX / 8; nt++) {
    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      const size_t base = (size_t)pairs[c0] * inter;
      hpair_bf[base + row0] = __float2bfloat16(clamped_relu2(acc[nt][0], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(clamped_relu2(acc[nt][2], clamp_scale, inv_clamp));
    }
    if (c1 < cnt) {
      const size_t base = (size_t)pairs[c1] * inter;
      hpair_bf[base + row0] = __float2bfloat16(clamped_relu2(acc[nt][1], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(clamped_relu2(acc[nt][3], clamp_scale, inv_clamp));
    }
  }
}

// Grouped MX4 W1 + Clamped Squared-ReLU + Fused Permuted MXFP8 Epilogue (RMAX=64 or 128, BM=128, 248 TFLOPS FP8-MMA).
// Writes pre-quantized hpair_q / hpair_s directly -> eliminates BF16 hpair roundtrip & 6x redundant quant in W2!
// grid (inter / 128, max_groups), block 256
template <int RMAX>
static __global__ void __launch_bounds__(256, 3)
grouped_w1_relu2_pf(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                    int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                    const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                    const int* __restrict__ pair_list, int topk,
                    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                    uint8_t* __restrict__ hpair_q, uint8_t* __restrict__ hpair_s, float clamp_scale) {
  constexpr int KC = (RMAX > 64) ? 128 : 256;
  union ShBuf {
    struct {
      __align__(16) uint8_t xs_q[RMAX][KC + 16];
      uint8_t xs_s[RMAX][KC / 32];
    } q;
    struct {
      float ep[32][129];
      uint8_t q_tmp[8][32];
    } e;
  };
  __shared__ ShBuf sh;
  __shared__ int rows[RMAX], pairs[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int total_cnt = group_cnt[grp], base_off = group_off[grp];
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w1_c + (size_t)e * w1_cs, w1_s + (size_t)e * w1_ss, inter, lat};
  const float inv_clamp = 1.f / clamp_scale;
  const int ml0 = warp * 16 + g, ml1 = ml0 + 8;
  const int po = (lane & 16) | (((lane & 7) >> 1) << 2) | (((lane & 8) >> 3) << 1) | (lane & 1);
  const int inter_s = inter >> 5;

  // L2-persistent expert loop: processes ALL pairs for expert `e` in RMAX-pair tiles inside the SAME block!
  // Weight tile (52 KB for W1) stays 100% hot in GB10's 24 MB L2 cache across chunks -> 1.0x DRAM weight reads!
  for (int c_off = 0; c_off < total_cnt; c_off += RMAX) {
    const int cnt = min(RMAX, total_cnt - c_off);
    const int off = base_off + c_off;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) {
      pairs[i] = pair_list[off + i];
      rows[i] = pairs[i] / topk;
    }
    __syncthreads();
    float acc[RMAX / 8][4];
    accumulate_gather_pf_q<RMAX>(W, xq, xs, lat, rows, cnt, mt0, sh, acc);

    // Fused epilogue: clamped ReLU^2 -> permuted MXFP8 quantization -> coalesced uint4 writes to hpair_q/hpair_s!
    // Single-copy pass loop with compile-time acc[0..3] / acc[4..7] keeps acc in registers AND keeps REG<=80 (3 blocks/SM!).
    for (int pass = 0; pass < 2; pass++) {
      const int r0 = pass * 32;
      if (r0 >= cnt) break;
      const int rn = min(32, cnt - r0);
      __syncthreads();
      if (pass == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int c0 = k * 8 + 2 * t, c1 = c0 + 1;
          if (c0 < rn) {
            sh.e.ep[c0][ml0] = clamped_relu2(acc[k][0], clamp_scale, inv_clamp);
            sh.e.ep[c0][ml1] = clamped_relu2(acc[k][2], clamp_scale, inv_clamp);
          }
          if (c1 < rn) {
            sh.e.ep[c1][ml0] = clamped_relu2(acc[k][1], clamp_scale, inv_clamp);
            sh.e.ep[c1][ml1] = clamped_relu2(acc[k][3], clamp_scale, inv_clamp);
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int c0 = k * 8 + 2 * t, c1 = c0 + 1;
          if (c0 < rn) {
            sh.e.ep[c0][ml0] = clamped_relu2(acc[4 + k][0], clamp_scale, inv_clamp);
            sh.e.ep[c0][ml1] = clamped_relu2(acc[4 + k][2], clamp_scale, inv_clamp);
          }
          if (c1 < rn) {
            sh.e.ep[c1][ml0] = clamped_relu2(acc[4 + k][1], clamp_scale, inv_clamp);
            sh.e.ep[c1][ml1] = clamped_relu2(acc[4 + k][3], clamp_scale, inv_clamp);
          }
        }
      }
      __syncthreads();
      for (int rr = warp; rr < rn; rr += 8) {
        // Contiguous group-order output [off + r0 + rr] -> eliminates 4.7 GB of scattered writes in W1 AND reads in W2!
        const int gidx = off + r0 + rr;
        uint8_t* dst_q = hpair_q + (size_t)gidx * inter + mt0 * 16;
        uint8_t* dst_s = hpair_s + (size_t)gidx * inter_s + (mt0 >> 1);
        uint32_t s_pack = 0u;
#pragma unroll
        for (int blk = 0; blk < 4; blk++) {
          const float v = sh.e.ep[rr][blk * 32 + lane];
          float am = fabsf(v);
#pragma unroll
          for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
          const float s = __fdiv_rn(am, 448.f);
          int eb = 127;
          float inv = 1.f;
          if (s > 0.f) {
            uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
            eb = (int)(bits >> 23);
            if (eb < 1) eb = 1;
            else if (eb > 254) eb = 254;
            inv = (eb < 254) ? __uint_as_float((uint32_t)(254 - eb) << 23) : __uint_as_float(0x00400000u);
          }
          sh.e.q_tmp[warp][po] = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(v, inv), __NV_SATFINITE, __NV_E4M3);
          __syncwarp();
          if (lane < 2)
            reinterpret_cast<uint4*>(dst_q + blk * 32)[lane] = reinterpret_cast<const uint4*>(sh.e.q_tmp[warp])[lane];
          if (lane == 0) s_pack |= ((uint32_t)(uint8_t)eb << (blk * 8));
          __syncwarp();
        }
        if (lane == 0) *reinterpret_cast<uint32_t*>(dst_s) = s_pack;
      }
    }
  }
}

// Grouped MX4 W2 Prefill (RMAX=64 or 128, BM=128, 248 TFLOPS FP8-MMA, pre-quantized hpair_q/hpair_s).
// Supports YT = float or __nv_bfloat16 (halves ypair DRAM traffic: 62.9 MB vs 125.8 MB per layer!).
// grid (lat / 128, max_groups), block 256
template <int RMAX, typename YT = float>
static __global__ void __launch_bounds__(256)
grouped_w2_pf(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
              int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
              const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
              const float* __restrict__ pair_w, const uint8_t* __restrict__ hpair_q,
              const uint8_t* __restrict__ hpair_s, YT* __restrict__ ypair) {
  constexpr int KC = (RMAX > 64) ? 128 : 256;
  struct ShBuf {
    struct {
      __align__(16) uint8_t xs_q[RMAX][KC + 16];
      uint8_t xs_s[RMAX][KC / 32];
    } q;
  };
  __shared__ ShBuf sh;
  __shared__ int pairs[RMAX];
  __shared__ float pw[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int total_cnt = group_cnt[grp], base_off = group_off[grp];
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w2_c + (size_t)e * w2_cs, w2_s + (size_t)e * w2_ss, lat, inter};
  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;

  for (int c_off = 0; c_off < total_cnt; c_off += RMAX) {
    const int cnt = min(RMAX, total_cnt - c_off);
    const int off = base_off + c_off;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) {
      const int p = pair_list[off + i];
      pairs[i] = p;
      pw[i] = pair_w[p];
    }
    __syncthreads();
    float acc[RMAX / 8][4];
    accumulate_gather_pf_q<RMAX, ShBuf, true>(W, hpair_q, hpair_s, inter, nullptr, cnt, mt0, sh, acc, off);
#pragma unroll
    for (int nt = 0; nt < RMAX / 8; nt++) {
      const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < cnt) {
        const float w0 = pw[c0];
        if constexpr (sizeof(YT) == 2) {
          ypair[(size_t)pairs[c0] * lat + row0] = __float2bfloat16(acc[nt][0] * w0);
          ypair[(size_t)pairs[c0] * lat + row1] = __float2bfloat16(acc[nt][2] * w0);
        } else {
          ypair[(size_t)pairs[c0] * lat + row0] = acc[nt][0] * w0;
          ypair[(size_t)pairs[c0] * lat + row1] = acc[nt][2] * w0;
        }
      }
      if (c1 < cnt) {
        const float w1 = pw[c1];
        if constexpr (sizeof(YT) == 2) {
          ypair[(size_t)pairs[c1] * lat + row0] = __float2bfloat16(acc[nt][1] * w1);
          ypair[(size_t)pairs[c1] * lat + row1] = __float2bfloat16(acc[nt][3] * w1);
        } else {
          ypair[(size_t)pairs[c1] * lat + row0] = acc[nt][1] * w1;
          ypair[(size_t)pairs[c1] * lat + row1] = acc[nt][3] * w1;
        }
      }
    }
  }
}

// ---- Deterministic per-row reduction of topk pair outputs: out[r][d] = sum_{k=0..topk-1} ypair[r*topk + k][d].
// grid (ceil(lat/256), R), block 256
template <typename YT = float>
static __global__ void reduce_pairs(const YT* __restrict__ ypair, int lat, int topk, float* __restrict__ out) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= lat) return;
  float s = 0.f;
  const YT* base = ypair + (size_t)r * topk * lat + d;
  for (int k = 0; k < topk; k++) {
    if constexpr (sizeof(YT) == 2) s += __bfloat162float(base[(size_t)k * lat]);
    else s += base[(size_t)k * lat];
  }
  out[(size_t)r * lat + d] = s;
}

// ---- Native 497 TFLOPS Blackwell MXFP4 x MXFP4 (kind::mxf4, scale_vec::2X, m16n8k64) MoE Prefill ----
// Converts existing pack_fragment Mx4Matrix weights to native mxf4 A-fragment in registers (0 extra RAM, 0 LUT!).
__device__ __forceinline__ void mma_mxf4(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1),
        "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ uint4 frag_to_native_reg(const uint4& f, int lane) {
  const int g = lane >> 2, tn = lane & 3;
  const uint32_t x0 = __shfl_sync(0xffffffffu, f.x, g * 4 + 0);
  const uint32_t x1 = __shfl_sync(0xffffffffu, f.x, g * 4 + 1);
  const uint32_t x2 = __shfl_sync(0xffffffffu, f.x, g * 4 + 2);
  const uint32_t x3 = __shfl_sync(0xffffffffu, f.x, g * 4 + 3);
  const uint32_t y0 = __shfl_sync(0xffffffffu, f.y, g * 4 + 0);
  const uint32_t y1 = __shfl_sync(0xffffffffu, f.y, g * 4 + 1);
  const uint32_t y2 = __shfl_sync(0xffffffffu, f.y, g * 4 + 2);
  const uint32_t y3 = __shfl_sync(0xffffffffu, f.y, g * 4 + 3);
  const uint32_t z0 = __shfl_sync(0xffffffffu, f.z, g * 4 + 0);
  const uint32_t z1 = __shfl_sync(0xffffffffu, f.z, g * 4 + 1);
  const uint32_t z2 = __shfl_sync(0xffffffffu, f.z, g * 4 + 2);
  const uint32_t z3 = __shfl_sync(0xffffffffu, f.z, g * 4 + 3);
  const uint32_t w0 = __shfl_sync(0xffffffffu, f.w, g * 4 + 0);
  const uint32_t w1 = __shfl_sync(0xffffffffu, f.w, g * 4 + 1);
  const uint32_t w2 = __shfl_sync(0xffffffffu, f.w, g * 4 + 2);
  const uint32_t w3 = __shfl_sync(0xffffffffu, f.w, g * 4 + 3);
  auto pack = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, int sh) -> uint32_t {
    return ((a >> sh) & 0xffu) | (((b >> sh) & 0xffu) << 8) | (((c >> sh) & 0xffu) << 16) | (((d >> sh) & 0xffu) << 24);
  };
  const uint32_t p0 = (tn < 2) ? x0 : y0, p1 = (tn < 2) ? x1 : y1, p2 = (tn < 2) ? x2 : y2, p3 = (tn < 2) ? x3 : y3;
  const uint32_t q0 = (tn < 2) ? z0 : w0, q1 = (tn < 2) ? z1 : w1, q2 = (tn < 2) ? z2 : w2, q3 = (tn < 2) ? z3 : w3;
  const int hi8_sh = (tn & 1) * 16;
  return make_uint4(
      pack(p0, p1, p2, p3, hi8_sh + 0),
      pack(p0, p1, p2, p3, hi8_sh + 8),
      pack(q0, q1, q2, q3, hi8_sh + 0),
      pack(q0, q1, q2, q3, hi8_sh + 8));
}

__device__ __forceinline__ uint32_t e2m1_rne(float q) {
  const float a = fabsf(q);
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;
  return (uint32_t)(idx < 7 ? idx : 7) | (q < 0.f ? 8u : 0u);
}

// Quantize BF16 matrix x [R, K] -> MXFP4 packed codes xq [R, K/2] + UE8M0 scales xs [R, K/32] (1 block per row).
// grid R, block 256 (8 warps, each warp handles 32-element blocks in parallel!)
static __global__ void __launch_bounds__(256)
quant_bf16_mxf4_mat(const __nv_bfloat16* __restrict__ x, int R, int K,
                    uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (r >= R) return;
  const int nblk = K >> 5;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq + (size_t)r * (K >> 1);
  uint8_t* sr = xs + (size_t)r * nblk;
  for (int blk = warp; blk < nblk; blk += 8) {
    const float v = __bfloat162float(xr[blk * 32 + lane]);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = __fdiv_rn(am, 6.f);
    int eb = 127;
    float inv = 1.f;
    if (s > 0.f) {
      uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
      eb = (int)(bits >> 23);
      if (eb < 1) eb = 1;
      else if (eb > 254) eb = 254;
      inv = (eb < 254) ? __uint_as_float((uint32_t)(254 - eb) << 23) : __uint_as_float(0x00400000u);
    }
    const uint32_t c = e2m1_rne(__fmul_rn(v, inv));
    const uint32_t c_hi = __shfl_down_sync(0xffffffffu, c, 1);
    const uint32_t byte = (c & 0xfu) | ((c_hi & 0xfu) << 4);
    if ((lane & 1) == 0) qr[blk * 16 + (lane >> 1)] = (uint8_t)byte;
    if (lane == 0) sr[blk] = (uint8_t)eb;
  }
}

// In-place GPU repack of mx4 tiles (pack_fragment -> native mxf4 A-fragment): 0 extra RAM, ~0.35s for 50 GB!
// grid ceil(ntiles / 8), block 256 (8 warps = 8 tiles/block)
static __global__ void __launch_bounds__(256)
repack_frag_to_native_inplace(uint8_t* __restrict__ w, size_t ntiles) {
  const size_t tile = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (tile >= ntiles) return;
  const int lane = threadIdx.x & 31;
  uint4* p = reinterpret_cast<uint4*>(w + tile * 512) + lane;
  *p = frag_to_native_reg(*p, lane);
}

// 8 warps = 8 m16 tiles (BM=128) x up to 64 pairs (RMAX=64), KC=256 (4 k64 tiles), 497 TFLOPS native mxf4!
template <int RMAX = 64, bool PREPACKED = false, bool CONTIG_ROWS = false>
__device__ __forceinline__ void accumulate_gather_mxf4(const Mx4Matrix& W, const uint8_t* __restrict__ xq,
                                                       const uint8_t* __restrict__ xs, int ldx,
                                                       const int* __restrict__ row_idx, int nrows, int mt0,
                                                       uint8_t (&xs_q)[RMAX][256 / 2 + 16],
                                                       uint8_t (&xs_s)[RMAX][256 / 32],
                                                       float (&acc)[RMAX / 8][4], int row_off = 0) {
  constexpr int N_TILES = RMAX / 8;
  constexpr int KC = 256;
  constexpr int KS = KC / 32;       // 8 B per row per chunk
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt = mt0 + warp;
  const int nt_active = (nrows + 7) / 8;
  const int ktiles = W.k / KT;
  const int ldx_b = ldx >> 1;
  const int lds = ldx >> 5;
  const int mi = lane >> 3, rr = lane & 7;

#pragma unroll
  for (int n = 0; n < N_TILES; n++) {
    acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f;
  }

  const int pad_rows = nt_active * 8 - nrows;
  if (pad_rows > 0) {
    for (int i = threadIdx.x; i < pad_rows * (KC / 32); i += 256) {
      const int r = nrows + i / (KC / 32), pc = i % (KC / 32);
      *reinterpret_cast<uint4*>(&xs_q[r][pc * 16]) = make_uint4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < pad_rows * KS; i += 256) {
      xs_s[nrows + i / KS][i % KS] = 0x7fu;
    }
  }

  for (int kc = 0; kc < W.k; kc += KC) {
    const int klen = min(KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    const int n16 = klen >> 5;  // 16-byte pieces of packed e2m1 codes (klen / 32)
    const int ks_n = klen >> 5;
    __syncthreads();
    const int total_16 = nrows * n16;
    for (int i = threadIdx.x; i < total_16; i += 256) {
      const int r = i / n16, pc = i % n16;
      const int gr = CONTIG_ROWS ? (row_off + r) : row_idx[r];
      *reinterpret_cast<uint4*>(&xs_q[r][pc * 16]) =
          __ldg(reinterpret_cast<const uint4*>(xq + (size_t)gr * ldx_b + (kc >> 1) + pc * 16));
    }
    const int total_s = nrows * ks_n;
    for (int i = threadIdx.x; i < total_s; i += 256) {
      const int r = i / ks_n, s = i % ks_n;
      const int gr = CONTIG_ROWS ? (row_off + r) : row_idx[r];
      xs_s[r][s] = __ldg(xs + (size_t)gr * lds + (kc >> 5) + s);
    }
    __syncthreads();

    if (mt * 16 >= W.n) continue;
#pragma unroll
    for (int tt = 0; tt < 4; tt++) {
      if (tt >= ntiles) break;
      const size_t tile = (size_t)mt * ktiles + kt0 + tt;
      const uint4 wf = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
      const uint4 a = PREPACKED ? wf : frag_to_native_reg(wf, lane);
      const uint32_t sa = __ldcs(reinterpret_cast<const uint16_t*>(W.s + tile * 32) + (t == 1 ? g + 8 : g));
#pragma unroll
      for (int nt = 0; nt < N_TILES; nt += 2) {
        if (nt >= nt_active) break;
        const uint8_t* ap = &xs_q[(nt + (mi >> 1)) * 8 + rr][tt * 32 + (mi & 1) * 16];
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = *reinterpret_cast<const uint16_t*>(&xs_s[nt * 8 + g][tt * 2]);
        const uint32_t sb1 = (nt + 1 < nt_active) ? *reinterpret_cast<const uint16_t*>(&xs_s[(nt + 1) * 8 + g][tt * 2]) : 0x7f7fu;
        mma_mxf4(acc[nt], a, b00, b01, sa, sb0);
        if (nt + 1 < nt_active) mma_mxf4(acc[nt + 1], a, b10, b11, sa, sb1);
      }
    }
  }
}

// Native 497 TFLOPS MXFP4 W1 + Clamped ReLU^2 + Fused Contiguous MXFP4 Epilogue (writes 84 MB/layer vs 168 MB FP8!).
template <int RMAX = 64, bool PREPACKED = true>
static __global__ void __launch_bounds__(256, 3)
grouped_w1_relu2_mxf4_fused(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                            int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                            const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                            const int* __restrict__ pair_list, int topk,
                            const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                            uint8_t* __restrict__ hpair_q, uint8_t* __restrict__ hpair_s, float clamp_scale) {
  union ShBuf {
    struct {
      __align__(16) uint8_t xs_q[RMAX][256 / 2 + 16];
      uint8_t xs_s[RMAX][256 / 32];
    } q;
    struct {
      float ep[32][129];
      uint8_t q_tmp[8][16];
    } e;
  };
  __shared__ ShBuf sh;
  __shared__ int rows[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int total_cnt = group_cnt[grp], base_off = group_off[grp];
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w1_c + (size_t)e * w1_cs, w1_s + (size_t)e * w1_ss, inter, lat};
  const float inv_clamp = 1.f / clamp_scale;
  const int ml0 = warp * 16 + g, ml1 = ml0 + 8;
  const int inter_b = inter >> 1, inter_s = inter >> 5;

  for (int c_off = 0; c_off < total_cnt; c_off += RMAX) {
    const int cnt = min(RMAX, total_cnt - c_off);
    const int off = base_off + c_off;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) rows[i] = pair_list[off + i] / topk;
    __syncthreads();
    float acc[RMAX / 8][4];
    accumulate_gather_mxf4<RMAX, PREPACKED, false>(W, xq, xs, lat, rows, cnt, mt0, sh.q.xs_q, sh.q.xs_s, acc);

    for (int pass = 0; pass < 2; pass++) {
      const int r0 = pass * 32;
      if (r0 >= cnt) break;
      const int rn = min(32, cnt - r0);
      __syncthreads();
      if (pass == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int c0 = k * 8 + 2 * t, c1 = c0 + 1;
          if (c0 < rn) {
            sh.e.ep[c0][ml0] = clamped_relu2(acc[k][0], clamp_scale, inv_clamp);
            sh.e.ep[c0][ml1] = clamped_relu2(acc[k][2], clamp_scale, inv_clamp);
          }
          if (c1 < rn) {
            sh.e.ep[c1][ml0] = clamped_relu2(acc[k][1], clamp_scale, inv_clamp);
            sh.e.ep[c1][ml1] = clamped_relu2(acc[k][3], clamp_scale, inv_clamp);
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int c0 = k * 8 + 2 * t, c1 = c0 + 1;
          if (c0 < rn) {
            sh.e.ep[c0][ml0] = clamped_relu2(acc[4 + k][0], clamp_scale, inv_clamp);
            sh.e.ep[c0][ml1] = clamped_relu2(acc[4 + k][2], clamp_scale, inv_clamp);
          }
          if (c1 < rn) {
            sh.e.ep[c1][ml0] = clamped_relu2(acc[4 + k][1], clamp_scale, inv_clamp);
            sh.e.ep[c1][ml1] = clamped_relu2(acc[4 + k][3], clamp_scale, inv_clamp);
          }
        }
      }
      __syncthreads();
      for (int rr = warp; rr < rn; rr += 8) {
        const int gidx = off + r0 + rr;
        uint8_t* dst_q = hpair_q + (size_t)gidx * inter_b + mt0 * 8;
        uint8_t* dst_s = hpair_s + (size_t)gidx * inter_s + (mt0 >> 1);
        uint32_t s_pack = 0u;
#pragma unroll
        for (int blk = 0; blk < 4; blk++) {
          const float v = sh.e.ep[rr][blk * 32 + lane];
          float am = fabsf(v);
#pragma unroll
          for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
          const float s = __fdiv_rn(am, 6.f);
          int eb = 127;
          float inv = 1.f;
          if (s > 0.f) {
            uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
            eb = (int)(bits >> 23);
            if (eb < 1) eb = 1;
            else if (eb > 254) eb = 254;
            inv = (eb < 254) ? __uint_as_float((uint32_t)(254 - eb) << 23) : __uint_as_float(0x00400000u);
          }
          const uint32_t c = e2m1_rne(__fmul_rn(v, inv));
          const uint32_t c_hi = __shfl_down_sync(0xffffffffu, c, 1);
          if ((lane & 1) == 0) sh.e.q_tmp[warp][lane >> 1] = (uint8_t)((c & 0xfu) | ((c_hi & 0xfu) << 4));
          __syncwarp();
          if (lane == 0) {
            *reinterpret_cast<uint4*>(dst_q + blk * 16) = *reinterpret_cast<const uint4*>(sh.e.q_tmp[warp]);
            s_pack |= ((uint32_t)(uint8_t)eb << (blk * 8));
          }
          __syncwarp();
        }
        if (lane == 0) *reinterpret_cast<uint32_t*>(dst_s) = s_pack;
      }
    }
  }
}

template <int RMAX = 64, bool PREPACKED = true, typename YT = __nv_bfloat16>
static __global__ void __launch_bounds__(256, 3)
grouped_w2_mxf4_contig(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
                       int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                       const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
                       const float* __restrict__ pair_w, const uint8_t* __restrict__ hpair_q,
                       const uint8_t* __restrict__ hpair_s, YT* __restrict__ ypair) {
  __shared__ __align__(16) uint8_t xs_q[RMAX][256 / 2 + 16];
  __shared__ uint8_t xs_s[RMAX][256 / 32];
  __shared__ int pairs[RMAX];
  __shared__ float pw[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int total_cnt = group_cnt[grp], base_off = group_off[grp];
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w2_c + (size_t)e * w2_cs, w2_s + (size_t)e * w2_ss, lat, inter};
  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;

  for (int c_off = 0; c_off < total_cnt; c_off += RMAX) {
    const int cnt = min(RMAX, total_cnt - c_off);
    const int off = base_off + c_off;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) {
      const int p = pair_list[off + i];
      pairs[i] = p;
      pw[i] = pair_w[p];
    }
    __syncthreads();
    float acc[RMAX / 8][4];
    accumulate_gather_mxf4<RMAX, PREPACKED, true>(W, hpair_q, hpair_s, inter, nullptr, cnt, mt0, xs_q, xs_s, acc, off);

#pragma unroll
    for (int nt = 0; nt < RMAX / 8; nt++) {
      const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < cnt) {
        const float w0 = pw[c0];
        if constexpr (sizeof(YT) == 2) {
          ypair[(size_t)pairs[c0] * lat + row0] = __float2bfloat16(acc[nt][0] * w0);
          ypair[(size_t)pairs[c0] * lat + row1] = __float2bfloat16(acc[nt][2] * w0);
        } else {
          ypair[(size_t)pairs[c0] * lat + row0] = acc[nt][0] * w0;
          ypair[(size_t)pairs[c0] * lat + row1] = acc[nt][2] * w0;
        }
      }
      if (c1 < cnt) {
        const float w1 = pw[c1];
        if constexpr (sizeof(YT) == 2) {
          ypair[(size_t)pairs[c1] * lat + row0] = __float2bfloat16(acc[nt][1] * w1);
          ypair[(size_t)pairs[c1] * lat + row1] = __float2bfloat16(acc[nt][3] * w1);
        } else {
          ypair[(size_t)pairs[c1] * lat + row0] = acc[nt][1] * w1;
          ypair[(size_t)pairs[c1] * lat + row1] = acc[nt][3] * w1;
        }
      }
    }
  }
}

template <int RMAX = 64, bool PREPACKED = false>
static __global__ void __launch_bounds__(256, 2)
grouped_w1_relu2_mxf4(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                      int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                      const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                      const int* __restrict__ pair_list, int topk,
                      const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                      __nv_bfloat16* __restrict__ hpair_bf, float clamp_scale) {
  __shared__ __align__(16) uint8_t xs_q[RMAX][256 / 2 + 16];
  __shared__ uint8_t xs_s[RMAX][256 / 32];
  __shared__ int rows[RMAX], pairs[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += 256) {
    pairs[i] = pair_list[off + i];
    rows[i] = pairs[i] / topk;
  }
  __syncthreads();
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w1_c + (size_t)e * w1_cs, w1_s + (size_t)e * w1_ss, inter, lat};
  float acc[RMAX / 8][4];
  accumulate_gather_mxf4<RMAX, PREPACKED>(W, xq, xs, lat, rows, cnt, mt0, xs_q, xs_s, acc);

  const float inv_clamp = 1.f / clamp_scale;
  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int nt = 0; nt < RMAX / 8; nt++) {
    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      const size_t base = (size_t)pairs[c0] * inter;
      hpair_bf[base + row0] = __float2bfloat16(clamped_relu2(acc[nt][0], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(clamped_relu2(acc[nt][2], clamp_scale, inv_clamp));
    }
    if (c1 < cnt) {
      const size_t base = (size_t)pairs[c1] * inter;
      hpair_bf[base + row0] = __float2bfloat16(clamped_relu2(acc[nt][1], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(clamped_relu2(acc[nt][3], clamp_scale, inv_clamp));
    }
  }
}

template <int RMAX = 64, bool PREPACKED = false>
static __global__ void __launch_bounds__(256, 2)
grouped_w2_mxf4(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
                int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
                const float* __restrict__ pair_w, const uint8_t* __restrict__ hpair_q,
                const uint8_t* __restrict__ hpair_s, float* __restrict__ ypair) {
  __shared__ __align__(16) uint8_t xs_q[RMAX][256 / 2 + 16];
  __shared__ uint8_t xs_s[RMAX][256 / 32];
  __shared__ int pairs[RMAX];
  __shared__ float pw[RMAX];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += 256) {
    const int p = pair_list[off + i];
    pairs[i] = p;
    pw[i] = pair_w[p];
  }
  __syncthreads();
  const int e = group_expert[grp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = blockIdx.x * 8;
  Mx4Matrix W{w2_c + (size_t)e * w2_cs, w2_s + (size_t)e * w2_ss, lat, inter};
  float acc[RMAX / 8][4];
  accumulate_gather_mxf4<RMAX, PREPACKED>(W, hpair_q, hpair_s, inter, pairs, cnt, mt0, xs_q, xs_s, acc);

  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int nt = 0; nt < RMAX / 8; nt++) {
    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      const float w0 = pw[c0];
      ypair[(size_t)pairs[c0] * lat + row0] = acc[nt][0] * w0;
      ypair[(size_t)pairs[c0] * lat + row1] = acc[nt][2] * w0;
    }
    if (c1 < cnt) {
      const float w1 = pw[c1];
      ypair[(size_t)pairs[c1] * lat + row0] = acc[nt][1] * w1;
      ypair[(size_t)pairs[c1] * lat + row1] = acc[nt][3] * w1;
    }
  }
}

}  // namespace ve::mx4
