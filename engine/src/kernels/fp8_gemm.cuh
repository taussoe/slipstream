#pragma once
#include <cuda_bf16.h>
// MXFP8 W8A8 prefill GEMM (the checkpoint's own scheme for the attention / GDN projections):
//   y[r][n] = sum_k (w[n][k] * 2^sw[n][k/32]) * (x[r][k] * 2^sx[r][k/32])
// on FP8 tensor cores: mma.sync.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 e4m3 x e4m3, ue8m0 scales,
// fp32 accumulation (GB10: 248 TFLOPS, 2x f16). Weights are the checkpoint's MXFP8 codes repacked once into the
// A-fragment layout; activations are quantized per call with dynamic MX scales (quant_mx8).
//
// Fragment layout (verified on GB10 against a CPU reference): lane l = 4g + t holds A bytes (row g, k 4t..4t+3),
// (row g+8, same k), (row g, k 16+4t..), (row g+8, k 16+4t..); B bytes (col g, k 4t..4t+3), (col g, k 16+4t..);
// A scale of row g from lane t = 0 and of row g+8 from lane t = 1; B scale of column g from lane t = 0.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>

#include "kernels/fp4_gemm.cuh"   // cp_async16 / commit / wait
#include "kernels/fp4_types.h"

namespace ve::fp8 {

// raw row-major codes [n][k] + scales [n][k/32] -> tiles. one thread per (tile, lane)
static __global__ void pack(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int n, int k,
                     uint8_t* __restrict__ w, uint8_t* __restrict__ s) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int KT = k / 32;
  if (i >= (size_t)(n / 16) * KT * 32) return;
  const size_t tile = i / 32;
  const int lane = (int)(i % 32), mt = (int)(tile / KT), kt = (int)(tile % KT), g = lane >> 2, t = lane & 3;
  const int rows[4] = {g, g + 8, g, g + 8}, k0[4] = {4 * t, 4 * t, 16 + 4 * t, 16 + 4 * t};
#pragma unroll
  for (int e = 0; e < 4; e++)
#pragma unroll
    for (int b = 0; b < 4; b++) w[tile * 512 + lane * 16 + e * 4 + b] = codes[(size_t)(mt * 16 + rows[e]) * k + kt * 32 + k0[e] + b];
  if (lane < 16) s[tile * 16 + lane] = scales[(size_t)(mt * 16 + lane) * KT + kt];
}

// dynamic MX quantization of f16 activations: per 32 k an e8m0 scale 2^e (bias 127) with the smallest e such that
// amax / 2^e <= 448, elements e4m3 (RNE). Same rules as actq::fq_mxfp8. one thread per 32-block
static __global__ void quant_mx8(const __half* __restrict__ x, size_t n, uint8_t* __restrict__ q, uint8_t* __restrict__ sc) {
  const size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (b * 32 >= n) return;
  const uint4* p = reinterpret_cast<const uint4*>(x + b * 32);   // 4 x 16 B (n % 32 == 0, 16-byte aligned rows)
  float v[32], amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 u = p[j];
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __half22float2(h2[i]);
      v[8 * j + 2 * i] = f.x; v[8 * j + 2 * i + 1] = f.y;
    }
  }
#pragma unroll
  for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
  // Branchless IEEE pow2-ceil for amax / 448.f: exact power-of-two UE8M0 scale with zero log2f/exp2f/ldexpf!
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
  uint32_t out[8];
#pragma unroll
  for (int w = 0; w < 8; w++) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
      word |= (uint32_t)__nv_cvt_float_to_fp8(__fmul_rn(v[w * 4 + i], inv), __NV_SATFINITE, __NV_E4M3) << (8 * i);
    out[w] = word;
  }
  uint4* qo = reinterpret_cast<uint4*>(q + b * 32);
  qo[0] = make_uint4(out[0], out[1], out[2], out[3]);
  qo[1] = make_uint4(out[4], out[5], out[6], out[7]);
  sc[b] = (uint8_t)eb;
}

__device__ __forceinline__ void mma_mx8(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Every output is summed in 4 split-K sets (k32 step % 4, each in increasing k), combined as ((s0 + s1) + s2) + s3:
// the same arithmetic as the decode kernel gemm_dec (4 warps splitting K), so prefill rows equal decode rows.
// block: 8 m16 tiles (128 weight rows) x 64 activation rows; 16 warps = 8 m-tiles x 2 column halves (4 n8 tiles each).
// K in chunks of 128 (4 k32 steps); weights (codes + scales) and activations (codes + scales) double-buffered via
// cp.async. grid (ceil(R/64), ceil(N/128)), block 512, dynamic smem SMEM
constexpr int MT = 8, CS = 2, NTW = 4, KC = 128, KS = KC / 32;
constexpr int XLD = KC + 16;                       // activation row stride in bytes (conflict-free ldmatrix)
constexpr int XBUF = 64 * XLD + 64 * KS;           // activation codes + scales per buffer
constexpr int WBUF = MT * KS * (512 + 16);         // weight codes + scales per buffer
constexpr size_t SMEM = 2 * (size_t)(XBUF + WBUF);

static __global__ void __launch_bounds__(MT * CS * 32, 1) gemm_wide(Mx8Matrix W, const uint8_t* __restrict__ xq,
                                                             const uint8_t* __restrict__ xs, int R, float* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mloc = warp / CS, nt0 = (warp % CS) * NTW;
  int bx, by;
  fp4::raster_rows(4096 / 64, bx, by);
  const int mt0 = by * MT, mt = mt0 + mloc, r0 = bx * 64, nrows = min(64, R - r0);
  const int KT = W.k / 32, nchunks = W.k / KC;
  const bool active = mt * 16 < W.n;
  const int ntact = (nrows + 7) / 8;
  static_assert(KS == 4, "split-K sets = k32 steps of a chunk");
  float acc[KS][NTW][4];
#pragma unroll
  for (int k = 0; k < KS; k++)
#pragma unroll
    for (int n = 0; n < NTW; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[k][n][e] = 0.f;

  auto stage = [&](int c) {
    uint8_t* xb = sm + (c & 1) * (XBUF + WBUF);
    uint8_t* wb = xb + XBUF;
    for (int i = threadIdx.x; i < 64 * (KC / 16); i += blockDim.x) {   // activation codes: 16 B pieces
      const int r = i / (KC / 16), pc = i % (KC / 16);
      const bool ok = r < nrows;
      fp4::cp_async16(xb + r * XLD + pc * 16, xq + (size_t)(r0 + (ok ? r : 0)) * W.k + c * KC + pc * 16, ok ? 16 : 0);
    }
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {   // activation scales: 4 per row (one 4-byte piece)
      const bool ok = i < nrows;
      const uint8_t* src = xs + (size_t)(r0 + (ok ? i : 0)) * KT + c * KS;
      // 4-byte copies: scales of a row are contiguous, chunk-aligned
      if (ok) *reinterpret_cast<uint32_t*>(xb + 64 * XLD + i * KS) = *reinterpret_cast<const uint32_t*>(src);
      else *reinterpret_cast<uint32_t*>(xb + 64 * XLD + i * KS) = 0x7f7f7f7fu;
    }
    for (int i = threadIdx.x; i < MT * KS * 33; i += blockDim.x) {   // weight tiles: 32 x 16 B codes + 1 x 16 B scales
      const int ml = i / (KS * 33), rem = i % (KS * 33), ks = rem / 33, pc = rem % 33;
      if ((mt0 + ml) * 16 >= W.n) continue;
      const size_t tile = (size_t)(mt0 + ml) * KT + c * KS + ks;
      fp4::cp_async16(wb + (ml * KS + ks) * 528 + pc * 16, pc < 32 ? W.w + tile * 512 + pc * 16 : W.s + tile * 16, 16);
    }
    fp4::cp_async_commit();
  };

  stage(0);
  for (int c = 0; c < nchunks; c++) {
    if (c + 1 < nchunks) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint8_t* xb = sm + (c & 1) * (XBUF + WBUF);
    const uint8_t* wb = xb + XBUF + mloc * KS * 528;
    if (active) {
#pragma unroll
      for (int ks = 0; ks < KS; ks++) {
        const uint4 av = *reinterpret_cast<const uint4*>(wb + ks * 528 + lane * 16);
        const uint32_t a[4] = {av.x, av.y, av.z, av.w};
        const uint32_t sa = t == 0 ? wb[ks * 528 + 512 + g] : wb[ks * 528 + 512 + g + 8];
#pragma unroll
        for (int n = 0; n < NTW; n += 2) {
          if (nt0 + n >= ntact) break;
          // matrices {n, k0-15} {n, k16-31} {n+1, k0-15} {n+1, k16-31}; row = activation row, 16 bytes each
          const int mi = lane >> 3, rr = lane & 7;
          const uint8_t* ap = xb + ((nt0 + n + (mi >> 1)) * 8 + rr) * XLD + ks * 32 + (mi & 1) * 16;
          uint32_t b00, b01, b10, b11;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
          const uint32_t sb0 = xb[64 * XLD + ((nt0 + n) * 8 + g) * KS + ks];
          const uint32_t sb1 = xb[64 * XLD + ((nt0 + n + 1) * 8 + g) * KS + ks];
          mma_mx8(acc[ks][n], a, b00, b01, sa, sb0);
          if (nt0 + n + 1 < ntact) mma_mx8(acc[ks][n + 1], a, b10, b11, sa, sb1);
        }
      }
    }
    __syncthreads();
  }
  if (!active) return;
  const int row0 = mt * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int n = 0; n < NTW; n++) {
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) v[e] = ((acc[0][n][e] + acc[1][n][e]) + acc[2][n][e]) + acc[3][n][e];
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < nrows) { y[(size_t)(r0 + c0) * W.n + row0] = v[0]; y[(size_t)(r0 + c0) * W.n + row1] = v[2]; }
    if (c1 < nrows) { y[(size_t)(r0 + c1) * W.n + row0] = v[1]; y[(size_t)(r0 + c1) * W.n + row1] = v[3]; }
  }
}


// ---- prefill W8A8 GEMM, larger tiles (fast prefill; not bit-identical to gemm_dec): block 128 weight rows x 128
// activation rows, 8 warps = 4 m-tile pairs x 2 column halves (8 n8 tiles each), one accumulator per output, K in
// chunks of 128 double-buffered with cp.async. grid (ceil(R/128), ceil(N/128)) (rastered), block 256, smem SMEM2
constexpr int M2 = 8, N2 = 16;                      // m16 tiles, n8 tiles per block
constexpr int XLD2 = KC + 16;
constexpr int XBUF2 = N2 * 8 * XLD2 + N2 * 8 * KS;  // activation codes + scales per buffer
constexpr int WBUF2 = M2 * KS * (512 + 16);
constexpr size_t SMEM2 = 2 * (size_t)(XBUF2 + WBUF2);

// accum != 0: y += the product (y = y + v in fp32, as an add after the GEMM). gridDim.z > 1: block-diagonal groups,
// group z's weight tiles zw bytes on (its scales zw / 32), activations zx bytes on (scales zx / 32), outputs zy floats
static __global__ void __launch_bounds__(256, 1) gemm_wide2(Mx8Matrix W, const uint8_t* __restrict__ xq,
                                                           const uint8_t* __restrict__ xs, int R, float* __restrict__ y,
                                                           int accum = 0, size_t zw = 0, size_t zx = 0, size_t zy = 0,
                                                           __nv_bfloat16* __restrict__ yb = nullptr) {
  extern __shared__ __align__(16) uint8_t sm[];
  if (gridDim.z > 1) {
    W.w += blockIdx.z * zw;
    W.s += blockIdx.z * zw / 32;
    xq += blockIdx.z * zx;
    xs += blockIdx.z * zx / 32;
    y += blockIdx.z * zy;
  }
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mp = warp & 3, nh = warp >> 2;            // m-tiles 2 mp, 2 mp + 1; n-tiles 8 nh .. 8 nh + 7
  int bx, by;
  fp4::raster_rows(2048 / 128, bx, by);
  const int mt0 = by * M2, r0 = bx * 128, nrows = min(128, R - r0);
  const int KT = W.k / 32, nchunks = W.k / KC;
  const int ntact = (nrows + 7) / 8;
  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
  auto stage = [&](int c) {
    uint8_t* xb = sm + (c & 1) * (XBUF2 + WBUF2);
    uint8_t* wb = xb + XBUF2;
    for (int i = threadIdx.x; i < 128 * (KC / 16); i += blockDim.x) {
      const int r = i / (KC / 16), pc = i % (KC / 16);
      const bool ok = r < nrows;
      fp4::cp_async16(xb + r * XLD2 + pc * 16, xq + (size_t)(r0 + (ok ? r : 0)) * W.k + c * KC + pc * 16, ok ? 16 : 0);
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
      const bool ok = i < nrows;
      const uint8_t* src = xs + (size_t)(r0 + (ok ? i : 0)) * KT + c * KS;
      if (ok) *reinterpret_cast<uint32_t*>(xb + 128 * XLD2 + i * KS) = *reinterpret_cast<const uint32_t*>(src);
      else *reinterpret_cast<uint32_t*>(xb + 128 * XLD2 + i * KS) = 0x7f7f7f7fu;
    }
    for (int i = threadIdx.x; i < M2 * KS * 33; i += blockDim.x) {
      const int ml = i / (KS * 33), rem = i % (KS * 33), ks = rem / 33, pc = rem % 33;
      if ((mt0 + ml) * 16 >= W.n) continue;
      const size_t tile = (size_t)(mt0 + ml) * KT + c * KS + ks;
      fp4::cp_async16(wb + (ml * KS + ks) * 528 + pc * 16, pc < 32 ? W.w + tile * 512 + pc * 16 : W.s + tile * 16, 16);
    }
    fp4::cp_async_commit();
  };
  stage(0);
  const int mi = lane >> 3, rr = lane & 7;
  for (int c = 0; c < nchunks; c++) {
    if (c + 1 < nchunks) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint8_t* xb = sm + (c & 1) * (XBUF2 + WBUF2);
    const uint8_t* wb = xb + XBUF2;
#pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      uint32_t a[2][4], sa[2];
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const uint8_t* wt = wb + ((2 * mp + m) * KS + ks) * 528;
        const uint4 av = *reinterpret_cast<const uint4*>(wt + lane * 16);
        a[m][0] = av.x; a[m][1] = av.y; a[m][2] = av.z; a[m][3] = av.w;
        sa[m] = t == 0 ? wt[512 + g] : wt[512 + g + 8];
      }
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const int nt = nh * 8 + n;
        if (nt >= ntact) break;
        const uint8_t* ap = xb + ((nt + (mi >> 1)) * 8 + rr) * XLD2 + ks * 32 + (mi & 1) * 16;
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = xb[128 * XLD2 + (nt * 8 + g) * KS + ks];
        const uint32_t sb1 = xb[128 * XLD2 + ((nt + 1) * 8 + g) * KS + ks];
#pragma unroll
        for (int m = 0; m < 2; m++) {
          mma_mx8(acc[m][n], a[m], b00, b01, sa[m], sb0);
          mma_mx8(acc[m][n + 1], a[m], b10, b11, sa[m], sb1);
        }
      }
    }
    __syncthreads();
  }
  // Coalesced float4 / bf16x4 shared-memory epilogue (2 x 64-row passes inside 33 KB of sm[], eliminates 8x write amplification!)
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
      for (int rr = warp; rr < rn; rr += 8) {
        const int rg = r0 + pass * 64 + rr;
        const float* er = ep + rr * EPLD + col;
        if (yb) {
          __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(yb + (size_t)rg * W.n + col_glob);
          dst[0] = __floats2bfloat162_rn(er[0], er[1]);
          dst[1] = __floats2bfloat162_rn(er[2], er[3]);
        } else if (accum) {
          float4* dst = reinterpret_cast<float4*>(y + (size_t)rg * W.n + col_glob);
          const float4 prev = *dst;
          *dst = make_float4(prev.x + er[0], prev.y + er[1], prev.z + er[2], prev.w + er[3]);
        } else {
          *reinterpret_cast<float4*>(y + (size_t)rg * W.n + col_glob) = make_float4(er[0], er[1], er[2], er[3]);
        }
      }
    }
    __syncthreads();
  }
}

// Decode (R <= 8 rows, one n8 tile): one block per m16 tile, 4 warps splitting K by k32 step % 4 (the split-K sets
// of gemm_wide), weights straight from global with U tiles in flight, B fragments from the quantized activations in
// global (rows >= R read row 0; discarded). K % 128 == 0. grid N/16, block 128
template <int R, int U = 8, bool ACCUM = false>
static __global__ void __launch_bounds__(128) gemm_dec(Mx8Matrix W, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                float* __restrict__ y) {
  static_assert(R <= 8, "decode: one n8 tile");
  __shared__ float red[3][4][32];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, wk = threadIdx.x >> 5, mt = blockIdx.x;
  const int KT = W.k / 32, row = g < R ? g : 0;
  const uint8_t* xr = xq + (size_t)row * W.k + 4 * t;
  const uint8_t* sr = xs + (size_t)row * KT;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int base = wk; base < KT; base += U * 4) {
    uint4 wv[U];
    uint32_t sa[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt < KT) {
        const size_t tile = (size_t)mt * KT + kt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        sa[i] = __ldcs(W.s + tile * 16 + (t == 0 ? g : g + 8));
      }
    }
    if (base == wk) pdl_wait();
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt >= KT) break;
      const uint32_t a[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
      const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + kt * 32));
      const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + kt * 32 + 16));
      mma_mx8(acc, a, b0, b1, sa[i], (uint32_t)__ldg(sr + kt));
    }
  }
  pdl_wait();   // warps without k steps never reached the in-loop wait
  if (wk > 0)
#pragma unroll
    for (int e = 0; e < 4; e++) red[wk - 1][e][lane] = acc[e];
  __syncthreads();
  if (wk > 0) return;
#pragma unroll
  for (int e = 0; e < 4; e++) acc[e] = ((acc[e] + red[0][e][lane]) + red[1][e][lane]) + red[2][e][lane];
  const int row0 = mt * 16 + g, row1 = row0 + 8, c0 = 2 * t, c1 = c0 + 1;
  if constexpr (ACCUM) {
    if (c0 < R) { y[(size_t)c0 * W.n + row0] += acc[0]; y[(size_t)c0 * W.n + row1] += acc[2]; }
    if (c1 < R) { y[(size_t)c1 * W.n + row0] += acc[1]; y[(size_t)c1 * W.n + row1] += acc[3]; }
  } else {
    if (c0 < R) { y[(size_t)c0 * W.n + row0] = acc[0]; y[(size_t)c0 * W.n + row1] = acc[2]; }
    if (c1 < R) { y[(size_t)c1 * W.n + row0] = acc[1]; y[(size_t)c1 * W.n + row1] = acc[3]; }
  }
}

// Decode (9 <= R <= 16 rows, two n8 tiles): shares every weight tile load across both n8 tiles (16 rows),
// avoiding the 64-row prefill tile waste of gemm_wide during 4-slot batched decode. Bit-identical to gemm_dec<1>.
// K % 128 == 0. grid N/16, block 128
template <int R, int U = 4, bool ACCUM = false>
static __global__ void __launch_bounds__(128) gemm_dec16(Mx8Matrix W, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                  float* __restrict__ y) {
  static_assert(R > 8 && R <= 16, "decode: two n8 tiles");
  __shared__ float red[3][8][32];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, wk = threadIdx.x >> 5, mt = blockIdx.x;
  const int KT = W.k / 32;
  const int row0 = g;
  const int row1 = (8 + g) < R ? (8 + g) : 0;
  const uint8_t* xr0 = xq + (size_t)row0 * W.k + 4 * t;
  const uint8_t* sr0 = xs + (size_t)row0 * KT;
  const uint8_t* xr1 = xq + (size_t)row1 * W.k + 4 * t;
  const uint8_t* sr1 = xs + (size_t)row1 * KT;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  for (int base = wk; base < KT; base += U * 4) {
    uint4 wv[U];
    uint32_t sa[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt < KT) {
        const size_t tile = (size_t)mt * KT + kt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        sa[i] = __ldcs(W.s + tile * 16 + (t == 0 ? g : g + 8));
      }
    }
    if (base == wk) pdl_wait();
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt >= KT) break;
      const uint32_t a[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
      {
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xr0 + kt * 32));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xr0 + kt * 32 + 16));
        mma_mx8(acc0, a, b0, b1, sa[i], (uint32_t)__ldg(sr0 + kt));
      }
      {
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xr1 + kt * 32));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xr1 + kt * 32 + 16));
        mma_mx8(acc1, a, b0, b1, sa[i], (uint32_t)__ldg(sr1 + kt));
      }
    }
  }
  pdl_wait();
  if (wk > 0) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      red[wk - 1][e][lane] = acc0[e];
      red[wk - 1][4 + e][lane] = acc1[e];
    }
  }
  __syncthreads();
  if (wk > 0) return;
#pragma unroll
  for (int e = 0; e < 4; e++) {
    acc0[e] = ((acc0[e] + red[0][e][lane]) + red[1][e][lane]) + red[2][e][lane];
    acc1[e] = ((acc1[e] + red[0][4 + e][lane]) + red[1][4 + e][lane]) + red[2][4 + e][lane];
  }
  const int out_r0 = mt * 16 + g, out_r1 = out_r0 + 8;
  const int c0 = 2 * t, c1 = c0 + 1, c2 = 8 + c0, c3 = 8 + c1;
  if constexpr (ACCUM) {
    y[(size_t)c0 * W.n + out_r0] += acc0[0]; y[(size_t)c0 * W.n + out_r1] += acc0[2];
    y[(size_t)c1 * W.n + out_r0] += acc0[1]; y[(size_t)c1 * W.n + out_r1] += acc0[3];
    if (c2 < R) { y[(size_t)c2 * W.n + out_r0] += acc1[0]; y[(size_t)c2 * W.n + out_r1] += acc1[2]; }
    if (c3 < R) { y[(size_t)c3 * W.n + out_r0] += acc1[1]; y[(size_t)c3 * W.n + out_r1] += acc1[3]; }
  } else {
    y[(size_t)c0 * W.n + out_r0] = acc0[0]; y[(size_t)c0 * W.n + out_r1] = acc0[2];
    y[(size_t)c1 * W.n + out_r0] = acc0[1]; y[(size_t)c1 * W.n + out_r1] = acc0[3];
    if (c2 < R) { y[(size_t)c2 * W.n + out_r0] = acc1[0]; y[(size_t)c2 * W.n + out_r1] = acc1[2]; }
    if (c3 < R) { y[(size_t)c3 * W.n + out_r0] = acc1[1]; y[(size_t)c3 * W.n + out_r1] = acc1[3]; }
  }
}

}  // namespace ve::fp8
