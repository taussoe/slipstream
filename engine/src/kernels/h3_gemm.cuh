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

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Exact 8-level Lloyd-Max optimal Gaussian centroids (antisymmetric: +-0.2450942, +-0.7560053, +-1.3439093, +-2.1519927).
// Because the row scale `sc` is constant across all 64 k-elements of a 16x64 tile, we pull `sc` OUTSIDE the 4 mma16816
// steps: decode pairs of 3-bit codes directly via a 256-byte shared-memory LUT (64 unscaled bf16x2 pairs -> 1 LDS per 2
// weights instead of 18 ALU instructions!) and apply `fmaf(sc, tacc, acc)` in FP32 once per tile!
__device__ __forceinline__ void init_c8_pair_lut(uint32_t lut[64]) {
  if (threadIdx.x < 64) {
    constexpr float C8[8] = {
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f,
    };
    const int lo = threadIdx.x & 7;
    const int hi = (threadIdx.x >> 3) & 7;
    const __nv_bfloat162 p = __floats2bfloat162_rn(C8[lo], C8[hi]);
    lut[threadIdx.x] = *reinterpret_cast<const uint32_t*>(&p);
  }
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

// Multi-M-Tile Zero-Split-K H3 MoE accumulation with optional fused in-warp FWHT64 activation rotation!
// When FUSE_FWHT=true, activations are rotated directly in registers while staging xs -> ZERO separate fwht64_bf16
// global-memory roundtrip and 100% bit-identical to pre-rotating with fwht64_bf16!
// Decode (R <= 16):  4 warps (128 threads), 1 m16/warp -> BM = 64 output rows/block, KC = 256, smem = 8.4 KiB.
// Prefill (R > 16):  8 warps (256 threads), 2 m16/warp -> BM = 256 output rows/block, KC = 256, smem = 16.9 KiB.
template <int RMAX, int M_PER_WARP, int NWARPS, bool FUSE_FWHT = false>
__device__ __forceinline__ void accumulate_gather_multi(const H3Matrix& W, const __nv_bfloat16* __restrict__ x, int ldx,
                                                        const int* __restrict__ row_idx, int nrows, int mt_base,
                                                        __nv_bfloat16* xs, float (&acc)[M_PER_WARP][(RMAX + 7) / 8][4]) {
  constexpr int NT = (RMAX + 7) / 8;
  constexpr int KC = 256;
  constexpr int LD = KC + 8;
  constexpr int BTHREADS = NWARPS * 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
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
  // 4-stage (decode) / 2-stage (prefill) cp.async.cg.L2::256B weight+scale staging + 256-byte shared pair LUT:
  // Zero extra registers for weight prefetching and 1 LDS per 2 weights (replaces 18 ALU ops/pair)!
  constexpr int WSTAGES = (M_PER_WARP == 1) ? 4 : 2;
  __shared__ __align__(16) uint32_t w_sh[WSTAGES][NWARPS][96];
  __shared__ __align__(16) __half s_sh[WSTAGES][NWARPS][16];
  __shared__ __align__(16) uint32_t pair_lut[64];
  init_c8_pair_lut(pair_lut);

  auto issue_tile = [&](int stg, int mt, int kt) {
    const size_t tile = (size_t)mt * ktiles + kt;
    if (lane < 24) {
      cp_async16_cg(&w_sh[stg][warp][lane * 4], W.w + tile * 96 + lane * 4);
    } else if (lane < 26) {
      cp_async16_cg(&s_sh[stg][warp][(lane - 24) * 8], W.s + tile * 16 + (lane - 24) * 8);
    }
    cp_async_commit();
  };

  for (int kc = 0; kc < W.k; kc += KC) {
    const int klen = min(KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    // Start fetching weights of chunk kc asynchronously BEFORE staging/rotating activations xs!
    if constexpr (M_PER_WARP == 1) {
      __syncwarp();
      for (int tt = 0; tt < ntiles; tt++) issue_tile(tt, mt_base, kt0 + tt);
    }
    __syncthreads();
    if constexpr (FUSE_FWHT) {
      const int n64 = nrows * ntiles;
      for (int b = warp; b < n64; b += NWARPS) {
        const int r = b / ntiles, c64 = (b % ntiles) * 64;
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row_idx[r] * ldx + kc + c64);
        const float2 f = __bfloat1622float2(src[lane]);
        float a = f.x + f.y;
        float bv = f.x - f.y;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
          const float pa = __shfl_xor_sync(0xffffffffu, a, m);
          const float pb = __shfl_xor_sync(0xffffffffu, bv, m);
          a = (lane & m) ? (pa - a) : (pa + a);
          bv = (lane & m) ? (pb - bv) : (pb + bv);
        }
        reinterpret_cast<__nv_bfloat162*>(xs + r * LD + c64)[lane] = __floats2bfloat162_rn(a * HS64, bv * HS64);
      }
    } else {
      for (int i = threadIdx.x; i < nrows * (klen / 8); i += BTHREADS) {
        const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
        *reinterpret_cast<uint4*>(xs + r * LD + c) =
            *reinterpret_cast<const uint4*>(x + (size_t)row_idx[r] * ldx + kc + c);
      }
    }
    __syncthreads();

    if constexpr (M_PER_WARP == 1) {
      for (int tt = 0; tt < ntiles; tt++) {
        const int rem = ntiles - 1 - tt;
        if (rem >= 3) cp_async_wait<3>();
        else if (rem == 2) cp_async_wait<2>();
        else if (rem == 1) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncwarp();
        const int kl = tt * KT;
        const uint32_t w0 = w_sh[tt][warp][lane * 3 + 0];
        const uint32_t w1 = w_sh[tt][warp][lane * 3 + 1];
        const uint32_t w2 = w_sh[tt][warp][lane * 3 + 2];
        const uint32_t chunks[4] = {
            w0, __funnelshift_r(w0, w1, 24), __funnelshift_r(w1, w2, 16), w2 >> 8};
        const float sc0 = __half2float(s_sh[tt][warp][g]);
        const float sc1 = __half2float(s_sh[tt][warp][g + 8]);
        float tacc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) { tacc[n][0] = 0.f; tacc[n][1] = 0.f; tacc[n][2] = 0.f; tacc[n][3] = 0.f; }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t b24 = chunks[j];
          const uint32_t a[4] = {
              pair_lut[b24 & 63u],
              pair_lut[(b24 >> 6) & 63u],
              pair_lut[(b24 >> 12) & 63u],
              pair_lut[(b24 >> 18) & 63u],
          };
#pragma unroll
          for (int n = 0; n < NT; n++) {
            if (n < nt_active) {
              const __nv_bfloat16* bp = xs + (n * 8 + g) * LD + kl + j * 16 + 2 * t;
              mx4::mma16816_bf16(tacc[n], a, *reinterpret_cast<const uint32_t*>(bp), *reinterpret_cast<const uint32_t*>(bp + 8));
            }
          }
        }
#pragma unroll
        for (int n = 0; n < NT; n++) {
          if (n < nt_active) {
            acc[0][n][0] = fmaf(sc0, tacc[n][0], acc[0][n][0]);
            acc[0][n][1] = fmaf(sc0, tacc[n][1], acc[0][n][1]);
            acc[0][n][2] = fmaf(sc1, tacc[n][2], acc[0][n][2]);
            acc[0][n][3] = fmaf(sc1, tacc[n][3], acc[0][n][3]);
          }
        }
      }
    } else {
      // Prefill (M_PER_WARP == 2): double-buffered cp.async over (tt, m) with unscaled pair LUT + FP32 post-scale
      const int total_sub = ntiles * M_PER_WARP;
      __syncwarp();
      if (total_sub > 0) issue_tile(0, mt_base, kt0);
      for (int sub = 0; sub < total_sub; sub++) {
        const int cur = sub & 1;
        const int next = sub + 1;
        if (next < total_sub) {
          issue_tile(next & 1, mt_base + (next % M_PER_WARP), kt0 + (next / M_PER_WARP));
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncwarp();
        const int tt = sub / M_PER_WARP, m = sub % M_PER_WARP, kl = tt * KT;
        const uint32_t w0 = w_sh[cur][warp][lane * 3 + 0];
        const uint32_t w1 = w_sh[cur][warp][lane * 3 + 1];
        const uint32_t w2 = w_sh[cur][warp][lane * 3 + 2];
        const uint32_t chunks[4] = {
            w0, __funnelshift_r(w0, w1, 24), __funnelshift_r(w1, w2, 16), w2 >> 8};
        const float sc0 = __half2float(s_sh[cur][warp][g]);
        const float sc1 = __half2float(s_sh[cur][warp][g + 8]);
        __syncwarp();
        float tacc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) { tacc[n][0] = 0.f; tacc[n][1] = 0.f; tacc[n][2] = 0.f; tacc[n][3] = 0.f; }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t b24 = chunks[j];
          const uint32_t a[4] = {
              pair_lut[b24 & 63u],
              pair_lut[(b24 >> 6) & 63u],
              pair_lut[(b24 >> 12) & 63u],
              pair_lut[(b24 >> 18) & 63u],
          };
#pragma unroll
          for (int n = 0; n < NT; n++) {
            if (n < nt_active) {
              const __nv_bfloat16* bp = xs + (n * 8 + g) * LD + kl + j * 16 + 2 * t;
              mx4::mma16816_bf16(tacc[n], a, *reinterpret_cast<const uint32_t*>(bp), *reinterpret_cast<const uint32_t*>(bp + 8));
            }
          }
        }
#pragma unroll
        for (int n = 0; n < NT; n++) {
          if (n < nt_active) {
            acc[m][n][0] = fmaf(sc0, tacc[n][0], acc[m][n][0]);
            acc[m][n][1] = fmaf(sc0, tacc[n][1], acc[m][n][1]);
            acc[m][n][2] = fmaf(sc1, tacc[n][2], acc[m][n][2]);
            acc[m][n][3] = fmaf(sc1, tacc[n][3], acc[m][n][3]);
          }
        }
      }
    }
  }
}

// Grouped H3 W1 + Clamped Squared-ReLU (fused FWHT64 on x optional): grid (inter / (16 * NWARPS * M_PER_WARP), max_groups)
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4, bool FUSE_FWHT = false>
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
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS, FUSE_FWHT>(W, x_rot, lat, rows, cnt, mt_base, xs, acc);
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

// Grouped H3 W2 (fused FWHT64 on hpair optional -> eliminates 48 global-memory fwht64_bf16 roundtrips!):
template <int RMAX, int M_PER_WARP = 1, int NWARPS = 4, bool FUSE_FWHT = false>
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
  accumulate_gather_multi<RMAX, M_PER_WARP, NWARPS, FUSE_FWHT>(W, hpair_rot, inter, pairs, cnt, mt_base, xs, acc);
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

// ---- Blackwell Native Block-Scaled FP8-MMA (248 TFLOPS) Grouped H3 Prefill Kernels (RMAX=64, BM=128) ----
// Fuses in-warp FWHT64 + permuted MXFP8 quantization of activations directly into shared memory, decodes 3-bit H3 pairs
// via a 128-byte E4M3 pair LUT, runs 2x mma.kind::mxf8f6f4.m16n8k32 per 64-tile, and applies FP32 sc once per 64-tile!
__device__ __forceinline__ void init_c8_e4m3_lut(uint16_t lut[64]) {
  if (threadIdx.x < 64) {
    constexpr float C8[8] = {
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f,
    };
    const uint8_t lo = (uint8_t)__nv_cvt_float_to_fp8(C8[threadIdx.x & 7], __NV_SATFINITE, __NV_E4M3);
    const uint8_t hi = (uint8_t)__nv_cvt_float_to_fp8(C8[(threadIdx.x >> 3) & 7], __NV_SATFINITE, __NV_E4M3);
    lut[threadIdx.x] = (uint16_t)lo | ((uint16_t)hi << 8);
  }
}

// Pre-rotate (FWHT64) + quantize BF16 matrix x [R, K] -> permuted MXFP8 xq [R, K] + xs [R, K/32] ONCE per layer!
// grid R, block 256 (8 warps, each warp handles 64-element blocks!)
static __global__ void __launch_bounds__(256)
fwht64_quant_perm_mat(const __nv_bfloat16* __restrict__ x, int R, int K,
                      uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
  __shared__ uint8_t q_tmp[8][64];
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (r >= R) return;
  const int n64 = K >> 6;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq + (size_t)r * K;
  uint8_t* sr = xs + (size_t)r * (K >> 5);
  const int hl = lane & 15, kh_lane = lane >> 4;
  const int u16_idx = ((hl >> 3) * 8) + ((hl & 3) * 2) + ((hl >> 2) & 1);
  for (int b = warp; b < n64; b += 8) {
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(xr + b * 64);
    const float2 f = __bfloat1622float2(src[lane]);
    float a = f.x + f.y;
    float bv = f.x - f.y;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
      const float pa = __shfl_xor_sync(0xffffffffu, a, m);
      const float pb = __shfl_xor_sync(0xffffffffu, bv, m);
      a = (lane & m) ? (pa - a) : (pa + a);
      bv = (lane & m) ? (pb - bv) : (pb + bv);
    }
    const float va = a * HS64, vb = bv * HS64;
    float am = fmaxf(fabsf(va), fabsf(vb));
#pragma unroll
    for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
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
    const uint8_t qa = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(va, inv), __NV_SATFINITE, __NV_E4M3);
    const uint8_t qb = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(vb, inv), __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<uint16_t*>(q_tmp[warp] + kh_lane * 32)[u16_idx] = (uint16_t)qa | ((uint16_t)qb << 8);
    __syncwarp();
    if (lane < 16) reinterpret_cast<uint32_t*>(qr + b * 64)[lane] = reinterpret_cast<const uint32_t*>(q_tmp[warp])[lane];
    if (hl == 0) sr[b * 2 + kh_lane] = (uint8_t)eb;
    __syncwarp();
  }
}

// 8 warps (256 threads) = 8 distinct m-tiles (BM=128, 1 m-tile per warp -> ZERO duplicate DRAM weight loads!)
// Reads pre-rotated & pre-quantized permuted MXFP8 activations directly (ZERO redundant FWHT64/quant across grid.x!).
template <int RMAX, typename ShUnion>
__device__ __forceinline__ void accumulate_gather_pf_q(const H3Matrix& W, const uint8_t* __restrict__ xq,
                                                       const uint8_t* __restrict__ xs, int ldx,
                                                       const int* __restrict__ row_idx, int nrows, int mt0,
                                                       ShUnion& sh, float (&acc)[RMAX / 8][4]) {
  constexpr int N_TILES = RMAX / 8;
  constexpr int KC = (RMAX > 64) ? 128 : 256;
  constexpr int KS = KC / 32;
  __shared__ __align__(16) uint32_t w_sh[2][8][96];
  __shared__ __align__(16) __half s_sh[2][8][16];
  __shared__ uint16_t lut[64];
  init_c8_e4m3_lut(lut);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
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
    for (int i = threadIdx.x; i < pad_rows * KS; i += 256) sh.q.xs_s[nrows + i / KS][i % KS] = 0x7fu;
  }

  auto issue_tile = [&](int stg, int kt) {
    const size_t tile = (size_t)mt * ktiles + kt;
    if (lane < 24) cp_async16_cg(&w_sh[stg][warp][lane * 4], W.w + tile * 96 + lane * 4);
    else if (lane < 26) cp_async16_cg(&s_sh[stg][warp][(lane - 24) * 8], W.s + tile * 16 + (lane - 24) * 8);
    cp_async_commit();
  };

  for (int kc = 0; kc < W.k; kc += KC) {
    const int klen = min(KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT, ks_n = klen >> 5, n16 = klen >> 4;
    __syncthreads();
    const int total_16 = nrows * n16;
    for (int i = threadIdx.x; i < total_16; i += 256) {
      const int r = i / n16, pc = i % n16;
      *reinterpret_cast<uint4*>(&sh.q.xs_q[r][pc * 16]) =
          __ldg(reinterpret_cast<const uint4*>(xq + (size_t)row_idx[r] * ldx + kc + pc * 16));
    }
    const int total_s = nrows * ks_n;
    for (int i = threadIdx.x; i < total_s; i += 256) {
      const int r = i / ks_n, ks = i % ks_n;
      sh.q.xs_s[r][ks] = __ldg(xs + (size_t)row_idx[r] * lds + (kc >> 5) + ks);
    }
    __syncthreads();

    __syncwarp();
    if (ntiles > 0) issue_tile(0, kt0);
    for (int tt = 0; tt < ntiles; tt++) {
      const int cur = tt & 1, next = tt + 1;
      if (next < ntiles) {
        issue_tile(next & 1, kt0 + next);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const uint32_t w0 = w_sh[cur][warp][lane * 3 + 0];
      const uint32_t w1 = w_sh[cur][warp][lane * 3 + 1];
      const uint32_t w2 = w_sh[cur][warp][lane * 3 + 2];
      const uint32_t c0 = w0;
      const uint32_t c1 = __funnelshift_r(w0, w1, 24);
      const uint32_t c2 = __funnelshift_r(w1, w2, 16);
      const uint32_t c3 = w2 >> 8;
      const float sc0 = __half2float(s_sh[cur][warp][g]);
      const float sc1 = __half2float(s_sh[cur][warp][g + 8]);
      __syncwarp();

      const uint32_t a0[4] = {
          (uint32_t)lut[c0 & 63u] | ((uint32_t)lut[(c0 >> 12) & 63u] << 16),
          (uint32_t)lut[(c0 >> 6) & 63u] | ((uint32_t)lut[(c0 >> 18) & 63u] << 16),
          (uint32_t)lut[c1 & 63u] | ((uint32_t)lut[(c1 >> 12) & 63u] << 16),
          (uint32_t)lut[(c1 >> 6) & 63u] | ((uint32_t)lut[(c1 >> 18) & 63u] << 16),
      };
      const uint32_t a1[4] = {
          (uint32_t)lut[c2 & 63u] | ((uint32_t)lut[(c2 >> 12) & 63u] << 16),
          (uint32_t)lut[(c2 >> 6) & 63u] | ((uint32_t)lut[(c2 >> 18) & 63u] << 16),
          (uint32_t)lut[c3 & 63u] | ((uint32_t)lut[(c3 >> 12) & 63u] << 16),
          (uint32_t)lut[(c3 >> 6) & 63u] | ((uint32_t)lut[(c3 >> 18) & 63u] << 16),
      };
      const int ks0 = tt * 2, ks1 = tt * 2 + 1;
#pragma unroll
      for (int nt = 0; nt < N_TILES; nt += 2) {
        if (nt >= nt_active) break;
        float t0[4] = {0.f, 0.f, 0.f, 0.f};
        float t1[4] = {0.f, 0.f, 0.f, 0.f};

        const uint8_t* ap0 = &sh.q.xs_q[(nt + (mi >> 1)) * 8 + rr][ks0 * 32 + (mi & 1) * 16];
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap0)));
        const uint32_t sb00 = sh.q.xs_s[nt * 8 + g][ks0];
        const uint32_t sb01 = (nt + 1 < nt_active) ? sh.q.xs_s[(nt + 1) * 8 + g][ks0] : 0x7fu;
        mx4::mma_mx8_pf(t0, a0, b00, b01, 127u, sb00);
        if (nt + 1 < nt_active) mx4::mma_mx8_pf(t1, a0, b10, b11, 127u, sb01);

        const uint8_t* ap1 = &sh.q.xs_q[(nt + (mi >> 1)) * 8 + rr][ks1 * 32 + (mi & 1) * 16];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap1)));
        const uint32_t sb10 = sh.q.xs_s[nt * 8 + g][ks1];
        const uint32_t sb11 = (nt + 1 < nt_active) ? sh.q.xs_s[(nt + 1) * 8 + g][ks1] : 0x7fu;
        mx4::mma_mx8_pf(t0, a1, b00, b01, 127u, sb10);
        if (nt + 1 < nt_active) mx4::mma_mx8_pf(t1, a1, b10, b11, 127u, sb11);

        acc[nt][0] = fmaf(sc0, t0[0], acc[nt][0]);
        acc[nt][1] = fmaf(sc0, t0[1], acc[nt][1]);
        acc[nt][2] = fmaf(sc1, t0[2], acc[nt][2]);
        acc[nt][3] = fmaf(sc1, t0[3], acc[nt][3]);
        if (nt + 1 < nt_active) {
          acc[nt + 1][0] = fmaf(sc0, t1[0], acc[nt + 1][0]);
          acc[nt + 1][1] = fmaf(sc0, t1[1], acc[nt + 1][1]);
          acc[nt + 1][2] = fmaf(sc1, t1[2], acc[nt + 1][2]);
          acc[nt + 1][3] = fmaf(sc1, t1[3], acc[nt + 1][3]);
        }
      }
    }
  }
}

// Clean direct-write H3 W1 + Clamped ReLU^2 -> BF16 hpair (RMAX=64, BM=128, NO ep[32][129] -> low registers & 3 blocks/SM!).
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
  H3Matrix W{reinterpret_cast<const uint32_t*>(w1_c + (size_t)e * w1_cs),
             reinterpret_cast<const __half*>(w1_s + (size_t)e * w1_ss), inter, lat};
  float acc[RMAX / 8][4];
  accumulate_gather_pf_q<RMAX>(W, xq, xs, lat, rows, cnt, mt0, sh, acc);

  const float inv_clamp = 1.f / clamp_scale;
  const int row0 = (mt0 + warp) * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int nt = 0; nt < RMAX / 8; nt++) {
    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) {
      const size_t base = (size_t)pairs[c0] * inter;
      hpair_bf[base + row0] = __float2bfloat16(mx4::clamped_relu2(acc[nt][0], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(mx4::clamped_relu2(acc[nt][2], clamp_scale, inv_clamp));
    }
    if (c1 < cnt) {
      const size_t base = (size_t)pairs[c1] * inter;
      hpair_bf[base + row0] = __float2bfloat16(mx4::clamped_relu2(acc[nt][1], clamp_scale, inv_clamp));
      hpair_bf[base + row1] = __float2bfloat16(mx4::clamped_relu2(acc[nt][3], clamp_scale, inv_clamp));
    }
  }
}

// Grouped H3 W1 + Clamped ReLU^2 + Fused FWHT64 + Permuted MXFP8 Epilogue (RMAX=64 or 128, BM=128).
template <int RMAX>
static __global__ void __launch_bounds__(256)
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
      uint8_t q_tmp[8][64];
    } e;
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
  H3Matrix W{reinterpret_cast<const uint32_t*>(w1_c + (size_t)e * w1_cs),
             reinterpret_cast<const __half*>(w1_s + (size_t)e * w1_ss), inter, lat};
  float acc[RMAX / 8][4];
  accumulate_gather_pf_q<RMAX>(W, xq, xs, lat, rows, cnt, mt0, sh, acc);

  // Fused epilogue: clamped ReLU^2 -> 2x FWHT64 -> permuted MXFP8 -> coalesced writes to hpair_q/hpair_s!
  const float inv_clamp = 1.f / clamp_scale;
  const int ml0 = warp * 16 + g, ml1 = ml0 + 8;
  const int hl = lane & 15, kh_lane = lane >> 4;
  const int u16_idx = ((hl >> 3) * 8) + ((hl & 3) * 2) + ((hl >> 2) & 1);
  const int inter_s = inter >> 5;
  for (int r0 = 0; r0 < cnt; r0 += 32) {
    const int rn = min(32, cnt - r0);
    const int nt_lo = r0 >> 3, nt_hi = (r0 + rn + 7) >> 3;
    __syncthreads();
    for (int nt = nt_lo; nt < nt_hi; nt++) {
      const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
      if (c0 >= r0 && c0 < r0 + rn) {
        sh.e.ep[c0 - r0][ml0] = mx4::clamped_relu2(acc[nt][0], clamp_scale, inv_clamp);
        sh.e.ep[c0 - r0][ml1] = mx4::clamped_relu2(acc[nt][2], clamp_scale, inv_clamp);
      }
      if (c1 >= r0 && c1 < r0 + rn) {
        sh.e.ep[c1 - r0][ml0] = mx4::clamped_relu2(acc[nt][1], clamp_scale, inv_clamp);
        sh.e.ep[c1 - r0][ml1] = mx4::clamped_relu2(acc[nt][3], clamp_scale, inv_clamp);
      }
    }
    __syncthreads();
    for (int rr = warp; rr < rn; rr += 8) {
      const int pair = pairs[r0 + rr];
      uint8_t* dst_q = hpair_q + (size_t)pair * inter + mt0 * 16;
      uint8_t* dst_s = hpair_s + (size_t)pair * inter_s + (mt0 >> 1);
#pragma unroll
      for (int hblk = 0; hblk < 2; hblk++) {
        const float f0 = sh.e.ep[rr][hblk * 64 + 2 * lane];
        const float f1 = sh.e.ep[rr][hblk * 64 + 2 * lane + 1];
        float a = f0 + f1;
        float bv = f0 - f1;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
          const float pa = __shfl_xor_sync(0xffffffffu, a, m);
          const float pb = __shfl_xor_sync(0xffffffffu, bv, m);
          a = (lane & m) ? (pa - a) : (pa + a);
          bv = (lane & m) ? (pb - bv) : (pb + bv);
        }
        const float va = a * HS64, vb = bv * HS64;
        float am = fmaxf(fabsf(va), fabsf(vb));
#pragma unroll
        for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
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
        const uint8_t qa = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(va, inv), __NV_SATFINITE, __NV_E4M3);
        const uint8_t qb = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(vb, inv), __NV_SATFINITE, __NV_E4M3);
        reinterpret_cast<uint16_t*>(sh.e.q_tmp[warp] + kh_lane * 32)[u16_idx] = (uint16_t)qa | ((uint16_t)qb << 8);
        __syncwarp();
        if (lane < 16)
          reinterpret_cast<uint32_t*>(dst_q + hblk * 64)[lane] = reinterpret_cast<const uint32_t*>(sh.e.q_tmp[warp])[lane];
        if (hl == 0) dst_s[hblk * 2 + kh_lane] = (uint8_t)eb;
        __syncwarp();
      }
    }
  }
}

template <int RMAX>
static __global__ void __launch_bounds__(256)
grouped_w2_pf(const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, size_t w2_cs, size_t w2_ss,
              int lat, int inter, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
              const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
              const float* __restrict__ pair_w, const uint8_t* __restrict__ hpair_q,
              const uint8_t* __restrict__ hpair_s, float* __restrict__ ypair) {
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
  H3Matrix W{reinterpret_cast<const uint32_t*>(w2_c + (size_t)e * w2_cs),
             reinterpret_cast<const __half*>(w2_s + (size_t)e * w2_ss), lat, inter};
  float acc[RMAX / 8][4];
  accumulate_gather_pf_q<RMAX>(W, hpair_q, hpair_s, inter, pairs, cnt, mt0, sh, acc);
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

}  // namespace ve::h3
