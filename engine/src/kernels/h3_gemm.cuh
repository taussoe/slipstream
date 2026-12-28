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

// Exact 8-level Lloyd-Max optimal Gaussian centroids (mean 0, std 1)
static __device__ __constant__ float C8_LUT[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f,
};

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

// Extract 3-bit code p (0..31) from 96-bit lane payload (w0, w1, w2)
__device__ __forceinline__ uint32_t get3(uint32_t w0, uint32_t w1, uint32_t w2, int p) {
  const int bit = p * 3;
  const int wi = bit >> 5;
  const int sh = bit & 31;
  const uint32_t lo = (wi == 0) ? w0 : ((wi == 1) ? w1 : w2);
  if (sh <= 29) return (lo >> sh) & 7u;
  const uint32_t hi = (wi == 0) ? w1 : w2;
  return ((lo >> sh) | (hi << (32 - sh))) & 7u;
}

__device__ __forceinline__ uint32_t pair_c8_bf16(uint32_t c0, uint32_t c1, float sc) {
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(C8_LUT[c0] * sc, C8_LUT[c1] * sc);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

// Accumulate one m16 tile over `nrows` gathered rows of Hadamard-rotated bf16 activations x.
template <int RMAX>
__device__ __forceinline__ void accumulate_gather(const H3Matrix& W, const __nv_bfloat16* __restrict__ x, int ldx,
                                                  const int* __restrict__ row_idx, int nrows, int mt, int wk,
                                                  __nv_bfloat16* xs, float (&acc)[mx4::Cfg<RMAX>::NT][4]) {
  using C = mx4::Cfg<RMAX>;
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
    uint32_t w0[TPW], w1[TPW], w2[TPW];
    float sg[TPW], sg8[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * ktiles + kt0 + tt;
        const uint32_t* wp = W.w + tile * 96 + lane * 3;
        w0[i] = __ldcs(wp + 0);
        w1[i] = __ldcs(wp + 1);
        w2[i] = __ldcs(wp + 2);
        const __half* sp = W.s + tile * 16;
        sg[i] = __half2float(__ldcs(sp + g));
        sg8[i] = __half2float(__ldcs(sp + g + 8));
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
      const float s0 = sg[i], s1 = sg8[i];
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
        const int p0 = j * 8;
        uint32_t a[4];
        a[0] = pair_c8_bf16(get3(w0[i], w1[i], w2[i], p0 + 0), get3(w0[i], w1[i], w2[i], p0 + 1), s0);
        a[1] = pair_c8_bf16(get3(w0[i], w1[i], w2[i], p0 + 2), get3(w0[i], w1[i], w2[i], p0 + 3), s1);
        a[2] = pair_c8_bf16(get3(w0[i], w1[i], w2[i], p0 + 4), get3(w0[i], w1[i], w2[i], p0 + 5), s0);
        a[3] = pair_c8_bf16(get3(w0[i], w1[i], w2[i], p0 + 6), get3(w0[i], w1[i], w2[i], p0 + 7), s1);
#pragma unroll
        for (int n = 0; n < C::NT; n++)
          if (n < nt_active) mx4::mma16816_bf16(acc[n], a, bf[n][0], bf[n][1]);
      }
    }
  }
}

// Grouped H3 W1 + Clamped Squared-ReLU (reads Hadamard-rotated x [R, lat], writes hpair [npairs, inter])
template <int RMAX = 64>
static __global__ void __launch_bounds__(THREADS)
grouped_w1_relu2(const uint8_t* __restrict__ w1_c, const uint8_t* __restrict__ w1_s, size_t w1_cs, size_t w1_ss,
                 int inter, int lat, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                 const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                 const int* __restrict__ pair_list, int topk, const __nv_bfloat16* __restrict__ x_rot,
                 __nv_bfloat16* __restrict__ hpair, float clamp_scale) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  using C = mx4::Cfg<RMAX>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + C::xs_bytes());
  __shared__ int rows[RMAX], pairs[RMAX];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
    pairs[i] = pair_list[off + i];
    rows[i] = pairs[i] / topk;
  }
  __syncthreads();
  const int e = group_expert[grp];
  H3Matrix W{reinterpret_cast<const uint32_t*>(w1_c + (size_t)e * w1_cs),
             reinterpret_cast<const __half*>(w1_s + (size_t)e * w1_ss), inter, lat};
  float acc[C::NT][4];
  accumulate_gather<RMAX>(W, x_rot, lat, rows, cnt, blockIdx.x, threadIdx.x >> 5, xs, acc);
  mx4::reduce_splitk<RMAX>(acc, red);
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 16 + g, row1 = row0 + 8;
  const float inv_clamp = 1.f / clamp_scale;
  const int nt_active = (cnt + 7) / 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    if (n >= nt_active) break;
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      hpair[(size_t)pairs[c0] * inter + row0] = __float2bfloat16(mx4::clamped_relu2(acc[n][0], clamp_scale, inv_clamp));
      hpair[(size_t)pairs[c0] * inter + row1] = __float2bfloat16(mx4::clamped_relu2(acc[n][2], clamp_scale, inv_clamp));
    }
    if (c1 < cnt) {
      hpair[(size_t)pairs[c1] * inter + row0] = __float2bfloat16(mx4::clamped_relu2(acc[n][1], clamp_scale, inv_clamp));
      hpair[(size_t)pairs[c1] * inter + row1] = __float2bfloat16(mx4::clamped_relu2(acc[n][3], clamp_scale, inv_clamp));
    }
  }
}

// Grouped H3 W2 (reads Hadamard-rotated hpair_rot [npairs, inter], writes weighted ypair [npairs, lat])
template <int RMAX = 64>
static __global__ void __launch_bounds__(THREADS)
grouped_w2(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
           int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
           const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
           const float* __restrict__ pair_w, const __nv_bfloat16* __restrict__ hpair_rot, float* __restrict__ ypair) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  using C = mx4::Cfg<RMAX>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + C::xs_bytes());
  __shared__ int pairs[RMAX];
  __shared__ float pw[RMAX];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
    const int p = pair_list[off + i];
    pairs[i] = p;
    pw[i] = pair_w[p];
  }
  __syncthreads();
  const int e = group_expert[grp];
  H3Matrix W{reinterpret_cast<const uint32_t*>(w2_c + (size_t)e * w2_cs),
             reinterpret_cast<const __half*>(w2_s + (size_t)e * w2_ss), lat, inter};
  float acc[C::NT][4];
  accumulate_gather<RMAX>(W, hpair_rot, inter, pairs, cnt, blockIdx.x, threadIdx.x >> 5, xs, acc);
  mx4::reduce_splitk<RMAX>(acc, red);
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 16 + g, row1 = row0 + 8;
  const int nt_active = (cnt + 7) / 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    if (n >= nt_active) break;
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      const float w0 = pw[c0];
      ypair[(size_t)pairs[c0] * lat + row0] = acc[n][0] * w0;
      ypair[(size_t)pairs[c0] * lat + row1] = acc[n][2] * w0;
    }
    if (c1 < cnt) {
      const float w1 = pw[c1];
      ypair[(size_t)pairs[c1] * lat + row0] = acc[n][1] * w1;
      ypair[(size_t)pairs[c1] * lat + row1] = acc[n][3] * w1;
    }
  }
}

}  // namespace ve::h3
