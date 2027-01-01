#pragma once
// Dense W4A4 NVFP4 Tensor-Core GEMM for Blackwell GB10 (sm_121a):
//   y[r][n] = sum_k (w_nvf4[n][k]) * (x_nvf4[r][k])
// using mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (497 TFLOPS peak on GB10:
// 2x MXFP8 W8A8, 4x FP16 W4A16) with dynamic per-row secondary scale s2[r] + dynamic per-16-block E4M3 scales
// (zero clipping, zero extra calibration files required).
//
// Also includes `repack_frag_to_native` to convert standard pack_fragment Fp4Matrix weights into native
// block-scaled MMA layout once at model load (~0.1 s for a 30B model on GB10; scales are identical).
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp4_types.h"
#include "kernels/ops.cuh"

namespace ve::fp4_a4 {

__device__ __forceinline__ float block_max(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = ops::warp_max(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < nw; i++) r = fmaxf(r, sh[i]);
  return r;
}

__host__ __device__ constexpr int qs_ld(int K) { return (K / 16 + 15) / 16 * 16; }

__device__ __forceinline__ uint32_t e2m1_code(float q) {
  const float a = fabsf(q);
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;
  return (uint32_t)(idx < 7 ? idx : 7) | (q < 0.f ? 8u : 0u);
}

__device__ __forceinline__ void mma_nvf4(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Convert pack_fragment weight tiles ([mt, kt, g, t, j, hi8, rhi]) -> pack_native ([mt, kt, g, t_n, khalf, rhi, i]).
// Scales W.s are bit-identical between layouts and reused directly.
// grid: total_tiles = (N/16) * (K/64), block: 256 (each thread handles 2 bytes of the 512-byte tile).
static __global__ void repack_frag_to_native(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t ntiles) {
  __shared__ uint8_t tile[512];
  const size_t tl = blockIdx.x;
  if (tl >= ntiles) return;
  const uint8_t* s = src + tl * 512;
  uint8_t* d = dst + tl * 512;
  // Coalesced 16-bit load into shared memory
  const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
  reinterpret_cast<uint16_t*>(tile)[threadIdx.x] = s16[threadIdx.x];
  __syncthreads();
  // Map each native byte offset o = ((((g * 4 + t_n) * 2 + khalf) * 2 + rhi) * 4 + i) from its exact pack_fragment byte
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int o = pass * 256 + threadIdx.x;
    const int i = o & 3;
    const int rhi = (o >> 2) & 1;
    const int khalf = (o >> 3) & 1;
    const int t_n = (o >> 4) & 3;
    const int g = o >> 6;
    const int k_pair = (khalf << 4) | (t_n << 2) | i;   // 0..31
    const int j = k_pair >> 3;                          // 0..3
    const int hi8 = (k_pair >> 2) & 1;                  // 0..1
    const int t = k_pair & 3;                           // 0..3
    const int f_off = (((g * 4 + t) * 4 + j) * 2 + hi8) * 2 + rhi;
    d[o] = tile[f_off];
  }
}

// Dynamic per-row + per-16-block NVFP4 activation quantization of x [R][K] f16 -> q [R][K/2], qs [R][qs_ld(K)], s2 [R].
// grid R, block 256
static __global__ void quant_rows(const __half* __restrict__ x, int R, int K, uint8_t* __restrict__ q,
                                  uint8_t* __restrict__ qs, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= R) return;
  const __half* xr = x + (size_t)r * K;
  const int nb = K >> 4;   // K / 16 blocks
  float rmax = 0.f;
  for (int b = tid; b < nb; b += 256) {
    const uint4 u0 = reinterpret_cast<const uint4*>(xr + b * 16)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr + b * 16)[1];
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
  }
  const float row_amax = block_max(rmax, sh);
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) s2_out[r] = row_s2;

  uint8_t* qr = q + (size_t)r * (K >> 1);
  uint8_t* qsr = qs + (size_t)r * qs_ld(K);
  for (int b = tid; b < nb; b += 256) {
    const uint4 u0 = reinterpret_cast<const uint4*>(xr + b * 16)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr + b * 16)[1];
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
    float v[16], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
      v[2 * i] = f0.x; v[2 * i + 1] = f0.y;
      v[8 + 2 * i] = f1.x; v[8 + 2 * i + 1] = f1.y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv = __frcp_rn(scf);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0 |= e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1 |= e2m1_code(v[8 + i] * inv) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0, w1);
    qsr[b] = sc8;
  }
}

// Dense W4A4 GEMM: 128 weight rows (M2=8 m16 tiles) x 128 activation rows (N2=16 n8 tiles), 8 warps (256 threads).
// K in chunks of KC=128 (2 k64 steps), double-buffered cp.async -> 40 KB smem (2 blocks/SM!) + coalesced float4 epilogue!
// grid (ceil(R/128), ceil(N/128)), block 256, dynamic smem SMEM_W4A4 (40 KB).
constexpr int M2 = 8, N2 = 16, KC = 128, KTC = KC / 64;
constexpr int QLD = KC / 2 + 16;                           // 80 B (conflict-free ldmatrix)
constexpr int SLD = KC / 16;                               // 8 B per row per chunk
constexpr int XBUF = (N2 * 8) * QLD + (N2 * 8) * SLD;      // 10240 + 1024 = 11264 B
constexpr int WBUF = M2 * KTC * (512 + 64);                // 9216 B
constexpr size_t SMEM_W4A4 = 2 * (size_t)(XBUF + WBUF);    // 40960 B (40 KB -> 2 blocks/SM!)

static __global__ void __launch_bounds__(256, 2) gemm_wide(Fp4Matrix W, const uint8_t* __restrict__ q,
                                                           const uint8_t* __restrict__ qs, const float* __restrict__ s2,
                                                           int R, float* __restrict__ y, __nv_bfloat16* __restrict__ yb = nullptr,
                                                           __half* __restrict__ yh_relu2 = nullptr, float clamp_scale = 0.f) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mp = warp & 3, nh = warp >> 2;                 // m-tiles 2*mp, 2*mp+1; n-tiles 8*nh..8*nh+7
  int bx, by;
  fp4::raster_rows(2048 / 128, bx, by);
  const int mt0 = by * M2, r0 = bx * 128, nrows = min(128, R - r0);
  const int KT = W.k / 64, nchunks = (W.k + KC - 1) / KC;
  const int ntact = (nrows + 7) / 8;
  const int qld_g = qs_ld(W.k);

  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;

  auto stage = [&](int c) {
    uint8_t* xb = sm + (c & 1) * (XBUF + WBUF);
    uint8_t* wb = xb + XBUF;
    const int kc = c * KC;
    // Fast full-chunk path (W.k is always a multiple of 128 on all Slipstream models -> zero runtime int divs!)
    // 128 rows x 4 (16B) = 512 transfers = 2 iterations per thread (256 threads)
#pragma unroll
    for (int it = 0; it < 2; it++) {
      const int i = threadIdx.x + it * 256;
      const int r = i >> 2, pc = i & 3;
      const bool ok = r < nrows;
      fp4::cp_async16(xb + r * QLD + pc * 16, q + (size_t)(r0 + (ok ? r : 0)) * (W.k >> 1) + (kc >> 1) + pc * 16,
                      ok ? 16 : 0);
    }
    // 128 rows x 8B scales -> 100% async cp.async.ca (no synchronous DRAM stall inside stage!)
    if (threadIdx.x < 128) {
      const int r = threadIdx.x;
      const bool ok = r < nrows;
      const uint8_t* src = qs + (size_t)(r0 + (ok ? r : 0)) * qld_g + (kc >> 4);
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(xb + 128 * QLD + r * SLD);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 8 : 0));
    }
    // Weight tiles: M2=8 x KTC=2 x 36 = 576 transfers (compile-time constant division!)
#pragma unroll
    for (int i = threadIdx.x; i < M2 * KTC * 36; i += 256) {
      const int ml = i / (KTC * 36), rem = i - ml * (KTC * 36), tt = rem / 36, pc = rem - tt * 36;
      if ((mt0 + ml) * 16 >= W.n) continue;
      const size_t tile = (size_t)(mt0 + ml) * KT + c * KTC + tt;
      const uint8_t* src = pc < 32 ? (W.w + tile * 512 + pc * 16) : (W.s + tile * 64 + (pc - 32) * 16);
      fp4::cp_async16(wb + (ml * KTC + tt) * 576 + pc * 16, src, 16);
    }
    fp4::cp_async_commit();
  };

  stage(0);
  const int mi = lane >> 3, rr = lane & 7;
  for (int c = 0; c < nchunks; c++) {
    if (c + 1 < nchunks) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint8_t* xb = sm + (c & 1) * (XBUF + WBUF);
    const uint8_t* wb = xb + XBUF;
    const int ntiles = min(KC, W.k - c * KC) >> 6;
#pragma unroll
    for (int tt = 0; tt < KTC; tt++) {
      if (tt >= ntiles) break;
      uint4 a[2];
      uint32_t sa[2];
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const uint8_t* wt = wb + ((2 * mp + m) * KTC + tt) * 576;
        a[m] = *reinterpret_cast<const uint4*>(wt + lane * 16);
        sa[m] = *reinterpret_cast<const uint32_t*>(wt + 512 + (t == 1 ? g + 8 : g) * 4);
      }
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const int nt = nh * 8 + n;
        if (nt >= ntact) break;
        const uint8_t* ap = xb + ((nt + (mi >> 1)) * 8 + rr) * QLD + tt * 32 + (mi & 1) * 16;
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = *reinterpret_cast<const uint32_t*>(xb + 128 * QLD + (nt * 8 + g) * SLD + tt * 4);
        const uint32_t sb1 = *reinterpret_cast<const uint32_t*>(xb + 128 * QLD + ((nt + 1) * 8 + g) * SLD + tt * 4);
#pragma unroll
        for (int m = 0; m < 2; m++) {
          mma_nvf4(acc[m][n], a[m], b00, b01, sa[m], sb0);
          if (nt + 1 < ntact) mma_nvf4(acc[m][n + 1], a[m], b10, b11, sa[m], sb1);
        }
      }
    }
    __syncthreads();
  }

  // Coalesced float4 shared-memory epilogue (2 x 64-row passes inside 33 KB of sm[], eliminates 8x write amplification!)
  constexpr int EPLD = 129;
  float* ep = reinterpret_cast<float*>(sm);
  const int col = lane * 4;
  const int col_glob = mt0 * 16 + col;
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    const int rn = min(64, max(0, nrows - pass * 64));
    if (rn <= 0) break;
    if (nh == pass) {
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const int ml0 = (2 * mp + m) * 16 + g, ml1 = ml0 + 8;
#pragma unroll
        for (int n = 0; n < 8; n++) {
          const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
          ep[c0 * EPLD + ml0] = acc[m][n][0];
          ep[c0 * EPLD + ml1] = acc[m][n][2];
          ep[c1 * EPLD + ml0] = acc[m][n][1];
          ep[c1 * EPLD + ml1] = acc[m][n][3];
        }
      }
    }
    __syncthreads();
    if (col_glob < W.n) {
      const float inv_c = yh_relu2 ? (1.f / clamp_scale) : 0.f;
      auto cr2 = [&](float v) -> float {
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(v * inv_c));
        const float r = t > 0.f ? (clamp_scale * t) : 0.f;
        return r * r;
      };
      for (int rr = warp; rr < rn; rr += 8) {
        const int rg = r0 + pass * 64 + rr;
        const float sc = W.scale2 * __ldg(s2 + rg);
        const float* er = ep + rr * EPLD + col;
        if (yh_relu2) {
          __half2* dst = reinterpret_cast<__half2*>(yh_relu2 + (size_t)rg * W.n + col_glob);
          dst[0] = __floats2half2_rn(cr2(er[0] * sc), cr2(er[1] * sc));
          dst[1] = __floats2half2_rn(cr2(er[2] * sc), cr2(er[3] * sc));
        } else if (yb) {
          __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(yb + (size_t)rg * W.n + col_glob);
          dst[0] = __floats2bfloat162_rn(er[0] * sc, er[1] * sc);
          dst[1] = __floats2bfloat162_rn(er[2] * sc, er[3] * sc);
        } else {
          *reinterpret_cast<float4*>(y + (size_t)rg * W.n + col_glob) =
              make_float4(er[0] * sc, er[1] * sc, er[2] * sc, er[3] * sc);
        }
      }
    }
    __syncthreads();
  }
}

// 128 weight rows x 64 activation rows (8 warps = 8 m-tiles x 8 n-tiles): 100% warp utilization for R = 48..64.
constexpr int XBUF64 = 64 * QLD + 64 * SLD;                    // 9216 + 1024 = 10240 B
constexpr size_t SMEM_W4A4_64 = 2 * (size_t)(XBUF64 + WBUF);   // 57344 B (56 KB)

static __global__ void __launch_bounds__(256, 1) gemm_wide64(Fp4Matrix W, const uint8_t* __restrict__ q,
                                                             const uint8_t* __restrict__ qs, const float* __restrict__ s2,
                                                             int R, float* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt0 = blockIdx.y * M2, r0 = blockIdx.x * 64, nrows = min(64, R - r0);
  const int KT = W.k / 64, nchunks = (W.k + KC - 1) / KC;
  const int ntact = (nrows + 7) / 8;
  const int qld_g = qs_ld(W.k);

  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  auto stage = [&](int c) {
    uint8_t* xb = sm + (c & 1) * (XBUF64 + WBUF);
    uint8_t* wb = xb + XBUF64;
    const int kc = c * KC, klen = min(KC, W.k - kc);
    const int n16 = klen >> 5;
    for (int i = threadIdx.x; i < 64 * n16; i += 256) {
      const int r = i / n16, pc = i % n16;
      const bool ok = r < nrows;
      fp4::cp_async16(xb + r * QLD + pc * 16, q + (size_t)(r0 + (ok ? r : 0)) * (W.k >> 1) + (kc >> 1) + pc * 16,
                      ok ? 16 : 0);
    }
    for (int r = threadIdx.x; r < 64; r += 256) {
      const bool ok = r < nrows;
      const uint8_t* src = qs + (size_t)(r0 + (ok ? r : 0)) * qld_g + (kc >> 4);
      *reinterpret_cast<uint64_t*>(xb + 64 * QLD + r * SLD) = ok ? *reinterpret_cast<const uint64_t*>(src) : 0ull;
    }
    const int ntiles = klen >> 6;
    for (int i = threadIdx.x; i < M2 * ntiles * 36; i += 256) {
      const int ml = i / (ntiles * 36), rem = i % (ntiles * 36), tt = rem / 36, pc = rem % 36;
      if ((mt0 + ml) * 16 >= W.n) continue;
      const size_t tile = (size_t)(mt0 + ml) * KT + c * KTC + tt;
      const uint8_t* src = pc < 32 ? (W.w + tile * 512 + pc * 16) : (W.s + tile * 64 + (pc - 32) * 16);
      fp4::cp_async16(wb + (ml * KTC + tt) * 576 + pc * 16, src, 16);
    }
    fp4::cp_async_commit();
  };

  stage(0);
  const int mi = lane >> 3, rr = lane & 7;
  for (int c = 0; c < nchunks; c++) {
    if (c + 1 < nchunks) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint8_t* xb = sm + (c & 1) * (XBUF64 + WBUF);
    const uint8_t* wb = xb + XBUF64;
    const int ntiles = min(KC, W.k - c * KC) >> 6;
#pragma unroll
    for (int tt = 0; tt < KTC; tt++) {
      if (tt >= ntiles) break;
      const uint8_t* wt = wb + (warp * KTC + tt) * 576;
      const uint4 a = *reinterpret_cast<const uint4*>(wt + lane * 16);
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(wt + 512 + (t == 1 ? g + 8 : g) * 4);
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        if (n >= ntact) break;
        const uint8_t* ap = xb + ((n + (mi >> 1)) * 8 + rr) * QLD + tt * 32 + (mi & 1) * 16;
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = *reinterpret_cast<const uint32_t*>(xb + 64 * QLD + (n * 8 + g) * SLD + tt * 4);
        const uint32_t sb1 = *reinterpret_cast<const uint32_t*>(xb + 64 * QLD + ((n + 1) * 8 + g) * SLD + tt * 4);
        mma_nvf4(acc[n], a, b00, b01, sa, sb0);
        if (n + 1 < ntact) mma_nvf4(acc[n + 1], a, b10, b11, sa, sb1);
      }
    }
    __syncthreads();
  }

  const int mt = mt0 + warp;
  if (mt * 16 >= W.n) return;
  const int row0 = mt * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < nrows) {
      const float sc0 = W.scale2 * s2[r0 + c0];
      float* y0 = y + (size_t)(r0 + c0) * W.n;
      y0[row0] = acc[n][0] * sc0;
      y0[row1] = acc[n][2] * sc0;
    }
    if (c1 < nrows) {
      const float sc1 = W.scale2 * s2[r0 + c1];
      float* y1 = y + (size_t)(r0 + c1) * W.n;
      y1[row0] = acc[n][1] * sc1;
      y1[row1] = acc[n][3] * sc1;
    }
  }
}

inline void set_gemm_attrs() {
  VE_CUDA(cudaFuncSetAttribute(gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_W4A4));
  VE_CUDA(cudaFuncSetAttribute(gemm_wide64, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_W4A4_64));
}

inline void launch_gemm_prequant(cudaStream_t st, const Fp4Matrix& W_nv, int R,
                                 const uint8_t* q, const uint8_t* qs, const float* s2,
                                 float* y, __nv_bfloat16* yb = nullptr,
                                 __half* yh_relu2 = nullptr, float clamp_scale = 0.f) {
  if (R <= 64 && !yb && !yh_relu2) {
    gemm_wide64<<<dim3((R + 63) / 64, (W_nv.n + M2 * 16 - 1) / (M2 * 16)), 256, SMEM_W4A4_64, st>>>(W_nv, q, qs, s2, R, y);
  } else {
    gemm_wide<<<dim3((R + 127) / 128, (W_nv.n + M2 * 16 - 1) / (M2 * 16)), 256, SMEM_W4A4, st>>>(
        W_nv, q, qs, s2, R, y, yb, yh_relu2, clamp_scale);
  }
}

inline void launch_gemm(cudaStream_t st, const Fp4Matrix& W_nv, const __half* x, int R,
                        uint8_t* q, uint8_t* qs, float* s2, float* y, __nv_bfloat16* yb = nullptr,
                        __half* yh_relu2 = nullptr, float clamp_scale = 0.f) {
  quant_rows<<<R, 256, 0, st>>>(x, R, W_nv.k, q, qs, s2);
  launch_gemm_prequant(st, W_nv, R, q, qs, s2, y, yb, yh_relu2, clamp_scale);
}

}  // namespace ve::fp4_a4
