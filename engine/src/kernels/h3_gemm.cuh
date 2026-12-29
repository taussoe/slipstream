#pragma once
// Hadamard-64 3.25-bpw Optimal Lloyd-Max Gaussian MoE GEMM kernels for GB10 (sm_121a).
//
// Each 16x64 tile (mt, kt) holds:
//   - w: 384 bytes = 32 lanes x 3 uint32_t (96 bits/lane = 32 x 3-bit codes in exact mma.m16n8k16 A-fragment order)
//   - s:  32 bytes = 16 fp16 scales (one optimal least-squares scale per row per 64-block)
//   Total = 416 B / 1024 weights = 3.2500 bpw exact (15.0 dB SNR on NemoChonk experts!).
//
// Orthogonality: W x = (W H_64^T) (H_64 x). Weights are Hadamard-rotated once at conversion time;
// activations are rotated in-place by fwht64_bf16 (< 2 us) right before the GEMM.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kernels/mx4_gemm.cuh"

namespace ve::h3 {

struct H3Matrix {
  const uint32_t* w = nullptr;  // [n/16][k/64][96] uint32_t (384 B/tile)
  const __half* s = nullptr;    // [n/16][k/64][16] __half   ( 32 B/tile)
  int n = 0, k = 0;
};

constexpr int KT = 64;
constexpr int KSPLIT = 4;
constexpr int THREADS = KSPLIT * 32;
constexpr float HS64 = 0.125f;  // 1 / sqrt(64)

// Exact 8-level Lloyd-Max optimal Gaussian centroids (antisymmetric: +-0.2450942, +-0.7560053, +-1.3439093, +-2.1519927).
// Precompute the 4 positive BF16 magnitudes scaled by `sc` ONCE per 16x64 tile in registers:
//   - ZERO __constant__ memory lookups (eliminates 8-way warp-serialized constant-cache stalls!)
//   - ZERO inner-loop FP32 multiplies or float->bf16 conversions!
__device__ __forceinline__ void prep_c8_bf16(float sc, uint16_t m[4]) {
  m[0] = __bfloat16_as_ushort(__float2bfloat16_rn(0.2450942f * sc));
  m[1] = __bfloat16_as_ushort(__float2bfloat16_rn(0.7560053f * sc));
  m[2] = __bfloat16_as_ushort(__float2bfloat16_rn(1.3439093f * sc));
  m[3] = __bfloat16_as_ushort(__float2bfloat16_rn(2.1519927f * sc));
}

__device__ __forceinline__ uint16_t dec_c8_u16(uint32_t c, const uint16_t m[4]) {
  const uint32_t pos = c & 4u;
  const uint32_t idx = pos ? (c & 3u) : (3u - (c & 3u));
  const uint16_t lo = (idx & 1u) ? m[1] : m[0];
  const uint16_t hi = (idx & 1u) ? m[3] : m[2];
  const uint16_t v = (idx & 2u) ? hi : lo;
  return pos ? v : (uint16_t)(v ^ 0x8000u);
}

__device__ __forceinline__ uint32_t pair_c8_reg(uint32_t bits, const uint16_t m[4]) {
  const uint16_t lo = dec_c8_u16(bits & 7u, m);
  const uint16_t hi = dec_c8_u16((bits >> 3) & 7u, m);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// In-warp fast Walsh-Hadamard transform of 64 bf16 values per warp (32 lanes x 2 elements each).
// grid (n_blocks_64 / 4, 1) -> 4 warps/block (128 threads), transforms N*K/64 blocks of 64 elements.
static __global__ void __launch_bounds__(128)
fwht64_bf16(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n_blocks64) {
  const size_t blk = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  if (blk >= n_blocks64) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(in + blk * 64);
  const float2 f = __bfloat1622float2(src[lane]);
  float a = f.x + f.y;
  float b = f.x - f.y;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float pa = __shfl_xor_sync(0xffffffffu, a, m);
    const float pb = __shfl_xor_sync(0xffffffffu, b, m);
    a = (lane & m) ? (pa - a) : (pa + a);
    b = (lane & m) ? (pb - b) : (pb + b);
  }
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + blk * 64);
  dst[lane] = __floats2bfloat162_rn(a * HS64, b * HS64);
}

// Multi-M-Tile Zero-Split-K H3 MoE accumulation (16x less activation DRAM traffic in prefill, 4x fewer blocks in decode!).
// Decode (R <= 16):  4 warps (128 threads), 1 m16/warp -> BM = 64 output rows/block, KC = 256, smem = 8.4 KiB.
// Prefill (R > 16):  8 warps (256 threads), 2 m16/warp -> BM = 256 output rows/block, KC = 256, smem = 16.9 KiB.
template <int RMAX, int M_PER_WARP, int NWARPS>
__device__ __forceinline__ void accumulate_gather_multi(const H3Matrix& W, const __nv_bfloat16* __restrict__ x, int ldx,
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
      uint32_t chunks[M_PER_WARP][4];
      uint16_t m0[M_PER_WARP][4], m1[M_PER_WARP][4];
#pragma unroll
      for (int m = 0; m < M_PER_WARP; m++) {
        const size_t tile = (size_t)(mt_base + m) * ktiles + kt0 + tt;
        const uint32_t* wp = W.w + tile * 96 + lane * 3;
        const uint32_t w0 = __ldcs(wp + 0);
        const uint32_t w1 = __ldcs(wp + 1);
        const uint32_t w2 = __ldcs(wp + 2);
        chunks[m][0] = w0;
        chunks[m][1] = __funnelshift_r(w0, w1, 24);
        chunks[m][2] = __funnelshift_r(w1, w2, 16);
        chunks[m][3] = w2 >> 8;
        const __half* sp = W.s + tile * 16;
        prep_c8_bf16(__half2float(__ldcs(sp + g)), m0[m]);
        prep_c8_bf16(__half2float(__ldcs(sp + g + 8)), m1[m]);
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
          const uint32_t b24 = chunks[m][j];
          uint32_t a[4];
          a[0] = pair_c8_reg(b24, m0[m]);
          a[1] = pair_c8_reg(b24 >> 6, m1[m]);
          a[2] = pair_c8_reg(b24 >> 12, m0[m]);
          a[3] = pair_c8_reg(b24 >> 18, m1[m]);
#pragma unroll
          for (int n = 0; n < NT; n++)
            if (n < nt_active) mx4::mma16816_bf16(acc[m][n], a, bf[n][0], bf[n][1]);
        }
      }
    }
  }
}

// Grouped H3 W1 + Clamped Squared-ReLU: grid (inter / (16 * NWARPS * M_PER_WARP), max_groups), block (NWARPS * 32)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4>
static __global__ void __launch_bounds__(NWARPS * 32)
grouped_w1_relu2(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                 int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                 const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                 const int* __restrict__ pair_list, int topk, const __nv_bfloat16* __restrict__ x_rot,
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
  H3Matrix W{reinterpret_cast<const uint32_t*>(w1_c + (size_t)e * w1_cs),
             reinterpret_cast<const __half*>(w1_s + (size_t)e * w1_ss), inter, lat};
  float acc[M_PER_WARP][NT][4];
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS>(W, x_rot, lat, rows, cnt, mt_base, xs, acc);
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
        hpair[(size_t)pairs[c0] * inter + row0] = __float2bfloat16(mx4::clamped_relu2(acc[m][n][0], clamp_scale, inv_clamp));
        hpair[(size_t)pairs[c0] * inter + row1] = __float2bfloat16(mx4::clamped_relu2(acc[m][n][2], clamp_scale, inv_clamp));
      }
      if (c1 < cnt) {
        hpair[(size_t)pairs[c1] * inter + row0] = __float2bfloat16(mx4::clamped_relu2(acc[m][n][1], clamp_scale, inv_clamp));
        hpair[(size_t)pairs[c1] * inter + row1] = __float2bfloat16(mx4::clamped_relu2(acc[m][n][3], clamp_scale, inv_clamp));
      }
    }
  }
}

// Grouped H3 W2: grid (lat / (16 * NWARPS * M_PER_WARP), max_groups), block (NWARPS * 32)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4>
static __global__ void __launch_bounds__(NWARPS * 32)
grouped_w2(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
           int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
           const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
           const float* __restrict__ pair_w, const __nv_bfloat16* __restrict__ hpair_rot, float* __restrict__ ypair) {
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
  H3Matrix W{reinterpret_cast<const uint32_t*>(w2_c + (size_t)e * w2_cs),
             reinterpret_cast<const __half*>(w2_s + (size_t)e * w2_ss), lat, inter};
  float acc[M_PER_WARP][NT][4];
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS>(W, hpair_rot, inter, pairs, cnt, mt_base, xs, acc);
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

}  // namespace ve::h3
