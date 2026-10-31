#pragma once
// slipstream FP4 weight-streaming GEMM: Y[r, n] = sum_k W[n, k] * X[r, k] for R = 1..64 rows.
//
// Weights are in the fragment-native tile layout produced by engine/tools/vpack.py (FP4 E2M1 +
// E4M3 scale per 16 k + fp32 per-tensor scale). Each lane loads the exact A-fragment bytes it feeds to
// mma.sync.m16n8k16, decodes them in registers with the hardware e2m1x2->f16x2 conversion, and the
// activations come from shared memory as f16 B-fragments. Measured on GB10: 88% of DRAM bandwidth at
// R=1, 84% at R=16 (bench/phase0/gemv_mma.cu).
//
// Requirements: N % 16 == 0, K % 64 == 0, rows of X are K f16 values.
#include "kernels/mega.cuh"
#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include "kernels/fp4_types.h"
#include "kernels/pdl.cuh"

namespace ve {

namespace fp4 {

constexpr int KT = 64;  // k per tile

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pair_scaled(uint32_t byte, __half2 s) {
  const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&r), s);
  return *reinterpret_cast<uint32_t*>(&h);
}

// the four e4m3 bytes of w as two half2 pairs (exact): lo = (b0, b1), hi = (b2, b3); two cvt instructions
__device__ __forceinline__ void e4m3x4(uint32_t w, __half2& lo, __half2& hi) {
  const __half2_raw l = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffff), __NV_E4M3);
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
  lo = *reinterpret_cast<const __half2*>(&l); hi = *reinterpret_cast<const __half2*>(&h);
}

__device__ __forceinline__ __half2 e4m3x2(uint32_t byte) {
  __nv_fp8_e4m3 e; e.__x = (__nv_fp8_storage_t)byte;
  return __half2half2(__half(float(e)));
}

template <int R> struct Cfg {
  static constexpr int NT = (R + 7) / 8;           // n8 tiles (token columns)
  static constexpr int KC = R <= 32 ? 1024 : 512;  // activation chunk staged in smem
  static constexpr int LD = KC + 8;                // padded row stride in halves -> conflict-free B loads
  static constexpr size_t xs_bytes() { return (size_t)NT * 8 * LD * sizeof(__half); }
  template <int KSPLIT> static constexpr size_t smem_bytes() { return xs_bytes() + (size_t)(KSPLIT - 1) * NT * 4 * 32 * 4; }
};

// Split-K accumulation for one m16 tile: the KSPLIT warps of a block share the tile, warp wk takes
// k-tiles wk, wk+KSPLIT, ... of every staged chunk and issues all of its loads for the chunk before
// computing (compile-time indices -> registers, several 512 B requests in flight per warp).
// The partial sums are combined by reduce_splitk() in fixed warp order (deterministic).
// [kt_begin, kt_end) restricts K (split-K across blocks); kt_begin must be a multiple of KSPLIT so that
// tile kt is reduced by warp (kt - kt_begin) % KSPLIT in ascending order -- the same assignment as
// accumulate_direct, which makes both paths produce bit-identical per-column sums.
template <int R, int KSPLIT>
__device__ __forceinline__ void accumulate(const Fp4Matrix& W, const __half* __restrict__ x, int mt, int wk,
                                           __half* xs, float (&acc)[Cfg<R>::NT][4], int kt_begin = 0, int kt_end = -1) {
  using C = Cfg<R>;
  constexpr int TPW = (C::KC / KT + KSPLIT - 1) / KSPLIT;  // max tiles per warp per chunk
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
#pragma unroll
  for (int n = 0; n < C::NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  if (kt_end < 0) kt_end = ktiles;
  // padding rows R..NT*8-1 of the activation tile are zero for every chunk: write them once, stage only the
  // R real rows per chunk (R = 1: 1/8 of the smem traffic)
  if constexpr (R % 8 != 0) {
    for (int i = threadIdx.x; i < (C::NT * 8 - R) * (C::KC / 8); i += blockDim.x) {
      const int r = R + i / (C::KC / 8), c = (i % (C::KC / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = make_uint4(0, 0, 0, 0);
    }
  }
  for (int kc = kt_begin * KT; kc < kt_end * KT; kc += C::KC) {
    const int klen = min(C::KC, kt_end * KT - kc), ntiles = klen / KT, kt0 = kc / KT;
    uint4 wv[TPW]; uint32_t sg[TPW], sg8[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {          // weight loads first: they overlap the smem staging below
      const int tt = wk + i * KSPLIT;
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * ktiles + kt0 + tt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
        sg[i] = __ldcs(sp + g); sg8[i] = __ldcs(sp + g + 8);
      }
    }
    if (kc == kt_begin * KT) pdl_wait();   // first weight chunk is in flight; activations come from the predecessor
    __syncthreads();
    for (int i = threadIdx.x; i < R * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = *reinterpret_cast<const uint4*>(x + (size_t)r * W.k + kc + c);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt >= ntiles) break;
      const int kl = tt * KT;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t bf[C::NT][2];
#pragma unroll
        for (int n = 0; n < C::NT; n++) {
          const __half* bp = xs + (n * 8 + g) * C::LD + kl + j * 16 + 2 * t;
          bf[n][0] = *reinterpret_cast<const uint32_t*>(bp);
          bf[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
        }
        const uint32_t word = (&wv[i].x)[j];
        const __half2 s0 = e4m3x2((sg[i] >> (8 * j)) & 0xff), s1 = e4m3x2((sg8[i] >> (8 * j)) & 0xff);
        uint32_t a[4];
        a[0] = pair_scaled(word & 0xff, s0);
        a[1] = pair_scaled((word >> 8) & 0xff, s1);
        a[2] = pair_scaled((word >> 16) & 0xff, s0);
        a[3] = pair_scaled(word >> 24, s1);
#pragma unroll
        for (int n = 0; n < C::NT; n++) mma16816(acc[n], a, bf[n][0], bf[n][1]);
      }
    }
  }
}

// Gathered rows (grouped MoE, prefill): like accumulate() but row i of the activation tile is
// x + row_idx[i] * ldx (i < nrows), zero otherwise, and n8 tiles beyond ceil(nrows/8) are skipped.
// NTMAX n8 tiles are reserved in smem (NTMAX*8 rows max).
template <int NTMAX, int KSPLIT>
__device__ __forceinline__ void accumulate_gather(const Fp4Matrix& W, const __half* __restrict__ x, int ldx,
                                                  const int* __restrict__ row_idx, int nrows, int mt, int wk,
                                                  __half* xs, float (&acc)[NTMAX][4]) {
  constexpr int R = NTMAX * 8;
  using C = Cfg<R>;
  constexpr int TPW = (C::KC / KT + KSPLIT - 1) / KSPLIT;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  const int nt_active = (nrows + 7) / 8;
#pragma unroll
  for (int n = 0; n < NTMAX; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  for (int kc = 0; kc < W.k; kc += C::KC) {
    const int klen = min(C::KC, W.k - kc), ntiles = klen / KT, kt0 = kc / KT;
    uint4 wv[TPW]; uint32_t sg[TPW], sg8[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * ktiles + kt0 + tt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
        sg[i] = __ldcs(sp + g); sg8[i] = __ldcs(sp + g + 8);
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nt_active * 8 * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), c = (i % (klen / 8)) * 8;
      uint4 v = r < nrows ? *reinterpret_cast<const uint4*>(x + (size_t)row_idx[r] * ldx + kc + c) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int tt = wk + i * KSPLIT;
      if (tt >= ntiles) break;
      const int kl = tt * KT;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t word = (&wv[i].x)[j];
        const __half2 s0 = e4m3x2((sg[i] >> (8 * j)) & 0xff), s1 = e4m3x2((sg8[i] >> (8 * j)) & 0xff);
        uint32_t a[4];
        a[0] = pair_scaled(word & 0xff, s0);
        a[1] = pair_scaled((word >> 8) & 0xff, s1);
        a[2] = pair_scaled((word >> 16) & 0xff, s0);
        a[3] = pair_scaled(word >> 24, s1);
#pragma unroll
        for (int n = 0; n < NTMAX; n++) {
          if (n >= nt_active) break;
          const __half* bp = xs + (n * 8 + g) * C::LD + kl + j * 16 + 2 * t;
          mma16816(acc[n], a, *reinterpret_cast<const uint32_t*>(bp), *reinterpret_cast<const uint32_t*>(bp + 8));
        }
      }
    }
  }
}

// ---- wide path (prefill): one block = 8 warps = 8 m16 tiles (128 weight rows) sharing ONE staged activation
// tile of up to 64 rows, so activations are read from L2 once per 128 weight rows instead of once per 16.
// Bit-identical to the split-K paths: each warp keeps KSPLIT accumulator sets and adds k-tile kt into set
// (kt - kt_begin) % KSPLIT in ascending order, then combines set 0 + 1 + 2 + 3 exactly like reduce_splitk.
// row_idx == nullptr: activation row i is x + i*ldx (contiguous); otherwise x + row_idx[i]*ldx (gathered).
constexpr int WIDE_MT = 8;                      // m16 tiles per block
constexpr int WIDE_CSPLIT = 2;                  // warps per m-tile, each owning a slice of the 64 activation rows
constexpr int WIDE_WARPS = WIDE_MT * WIDE_CSPLIT;
constexpr int WIDE_ROWS = WIDE_MT * 16;
constexpr int WIDE_NT = 8;                      // 64 activation rows per block
constexpr int WIDE_NTW = WIDE_NT / WIDE_CSPLIT; // n8 tiles per warp
constexpr int WIDE_KC = 128;                    // k per staged chunk; two chunks in flight (cp.async)
constexpr int WIDE_KT = WIDE_KC / 64;            // k-tiles per chunk
constexpr int WIDE_LD = WIDE_KC + 8;
constexpr int WIDE_BUF = WIDE_NT * 8 * WIDE_LD;  // halves per activation buffer
constexpr int WIDE_WBUF = WIDE_MT * WIDE_KT * 576;   // bytes per weight buffer (codes + scales of the block's tiles)
constexpr int GW_KC = 256;                       // grouped-MoE variant: k per staged activation chunk
constexpr int GW_LD = GW_KC + 8;
constexpr int GW_BUF = WIDE_NT * 8 * GW_LD;
constexpr size_t GW_SMEM = (size_t)2 * GW_BUF * sizeof(__half);
constexpr int WIDE_STAGES = 2;                   // chunks in shared memory (one in flight while one is computed)
constexpr size_t WIDE_SMEM = (size_t)WIDE_STAGES * (WIDE_BUF * sizeof(__half) + WIDE_WBUF);

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {   // src_bytes 0 -> zeros
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem), "r"(src_bytes) : "memory");
}
// Block raster for (row tiles x, weight tiles y) GEMM grids: blocks run in groups of gm row tiles that sweep all
// weight tiles before the next group starts, so a group's activations stay in L2 while the weights stream (plain
// x-fastest order re-reads the whole activation matrix from DRAM per weight tile once it outgrows L2).
__device__ __forceinline__ void raster_rows(int gm, int& bx, int& by) {
  const int nx = gridDim.x, ny = gridDim.y, lin = blockIdx.y * nx + blockIdx.x;
  const int per = gm * ny, fx = lin / per * gm, gs = min(gm, nx - fx), rem = lin % per;
  bx = fx + rem % gs;
  by = rem / gs;
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
constexpr int WIDE_PF = 4;                      // k-tiles of weights in flight per warp

// nt0: first n8 tile of this warp's column slice (WIDE_NTW tiles)
// FULL: every n8 tile of the warp is active (64 rows) and every chunk holds WIDE_KT tiles -> no bounds checks in the
// inner loop (they cost branches and warp syncs between the mma instructions)
template <int KSPLIT, bool FULL = false>
__device__ __forceinline__ void accumulate_wide(const Fp4Matrix& W, const __half* __restrict__ x, int ldx,
                                                const int* __restrict__ row_idx, int nrows, int mt, int nt0, __half* xs,
                                                float (&acc)[WIDE_NTW][4], int kt_begin = 0, int kt_end = -1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, mloc = (threadIdx.x >> 5) / WIDE_CSPLIT;
  const int mt0 = mt - mloc;   // first m16 tile of the block
  const int ktiles = W.k / KT;
  if (kt_end < 0) kt_end = ktiles;
  (void)0;   // inactive m-tiles compute on staged garbage; the caller discards their output
  const int nt_active = (nrows + 7) / 8;
  float a4[KSPLIT][WIDE_NTW][4];
#pragma unroll
  for (int s = 0; s < KSPLIT; s++)
#pragma unroll
    for (int n = 0; n < WIDE_NTW; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) a4[s][n][e] = 0.f;

  // Chunks of WIDE_KC k (WIDE_KT tiles) are double-buffered in shared memory -- the activation rows AND the block's
  // weight tiles (512 B codes + 64 B scales each) -- and fetched with cp.async one chunk ahead, so neither the
  // activation nor the weight load latency is exposed. Each weight tile is fetched once per block.
  uint8_t* wsm = reinterpret_cast<uint8_t*>(xs + WIDE_STAGES * WIDE_BUF);
  const int kb0 = kt_begin * KT, kend = kt_end * KT, nchunks = (kend - kb0 + WIDE_KC - 1) / WIDE_KC;
  auto stage = [&](int c) {
    const int kc = kb0 + c * WIDE_KC, klen = min(WIDE_KC, kend - kc), nt = klen / KT, kt0 = kc / KT;
    __half* dst = xs + (c % WIDE_STAGES) * WIDE_BUF;
    for (int i = threadIdx.x; i < nt_active * 8 * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), cc = (i % (klen / 8)) * 8;
      const bool ok = r < nrows;
      cp_async16(dst + r * WIDE_LD + cc, x + (size_t)(ok ? (row_idx ? row_idx[r] : r) : 0) * ldx + kc + cc, ok ? 16 : 0);
    }
    uint8_t* wdst = wsm + (c % WIDE_STAGES) * WIDE_WBUF;
    for (int i = threadIdx.x; i < WIDE_MT * nt * 36; i += blockDim.x) {   // 36 x 16 B per tile
      const int ml = i / (nt * 36), rem = i % (nt * 36), tt = rem / 36, piece = rem % 36;
      if ((mt0 + ml) * 16 >= W.n) continue;
      const size_t tile = (size_t)(mt0 + ml) * ktiles + kt0 + tt;
      const uint8_t* src = piece < 32 ? W.w + tile * 512 + piece * 16 : W.s + tile * 64 + (piece - 32) * 16;
      cp_async16(wdst + (ml * WIDE_KT + tt) * 576 + piece * 16, src, 16);
    }
    cp_async_commit();
  };
  // chunk c holds tiles kt_begin + 2c, +1 (kt_begin is a multiple of KSPLIT = 4): the split-K set of tile tt of the
  // chunk is (2c + tt) % 4, a compile-time constant once the chunk loop is unrolled by two
  auto run_chunk = [&](int c, auto base_c) {
    constexpr int BASE = decltype(base_c)::value;
    const int kc = kb0 + c * WIDE_KC;
    const int klen = min(WIDE_KC, kend - kc), ntiles = klen / KT;
    if (c + 1 < nchunks) stage(c + 1); else cp_async_commit();   // (empty group: uniform group counting)
    cp_async_wait<1>();                                           // chunk c has landed
    __syncthreads();
    const __half* xb = xs + (c % WIDE_STAGES) * WIDE_BUF;
    const uint8_t* wb = wsm + (c % WIDE_STAGES) * WIDE_WBUF + mloc * WIDE_KT * 576;
    // ldmatrix row addresses of the warp's n8-tile pairs, once per chunk (k offsets are compile-time below).
    // lane L supplies the address of row (L & 7) of matrix (L >> 3): matrices = {n,k0} {n,k8} {n+1,k0} {n+1,k8}
    uint32_t abase[WIDE_NTW / 2];
#pragma unroll
    for (int p = 0; p < WIDE_NTW / 2; p++) {
      const int mi = lane >> 3, rr = lane & 7;
      abase[p] = (uint32_t)__cvta_generic_to_shared(xb + ((nt0 + 2 * p + (mi >> 1)) * 8 + rr) * WIDE_LD + (mi & 1) * 8);
    }
    // no `if (active)`: warps of m-tiles past N compute on whatever is in shared memory and discard the result, so the
    // mma stream stays branch-free (a divergent-looking region makes the compiler insert a warp sync per mma)
    {
#pragma unroll
      for (int tt = 0; tt < WIDE_KT; tt++) {
        if (!FULL && tt >= ntiles) break;
        const uint4 wv = *reinterpret_cast<const uint4*>(wb + tt * 576 + lane * 16);
        const uint32_t sg = *reinterpret_cast<const uint32_t*>(wb + tt * 576 + 512 + g * 4);
        const uint32_t sg8 = *reinterpret_cast<const uint32_t*>(wb + tt * 576 + 512 + (g + 8) * 4);
        __half2 sl, sh, s8l, s8h;   // block scales of rows g / g+8 for the four k16 steps (exact e4m3 -> f16)
        e4m3x4(sg, sl, sh); e4m3x4(sg8, s8l, s8h);
        const int set = (BASE + tt) % KSPLIT;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t word = (&wv.x)[j];
          const __half2 s0 = j == 0 ? __low2half2(sl) : j == 1 ? __high2half2(sl) : j == 2 ? __low2half2(sh) : __high2half2(sh);
          const __half2 s1 = j == 0 ? __low2half2(s8l) : j == 1 ? __high2half2(s8l) : j == 2 ? __low2half2(s8h) : __high2half2(s8h);
          uint32_t a[4];
          a[0] = pair_scaled(word & 0xff, s0);
          a[1] = pair_scaled((word >> 8) & 0xff, s1);
          a[2] = pair_scaled((word >> 16) & 0xff, s0);
          a[3] = pair_scaled(word >> 24, s1);
#pragma unroll
          for (int n = 0; n < WIDE_NTW; n += 2) {
            if (!FULL && nt0 + n >= nt_active) break;
            uint32_t b00, b01, b10, b11;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                         : "r"(abase[n / 2] + (uint32_t)((tt * KT + j * 16) * sizeof(__half))));
            mma16816(a4[set][n], a, b00, b01);
            if (FULL || nt0 + n + 1 < nt_active) mma16816(a4[set][n + 1], a, b10, b11);
          }
        }
      }
    }
    __syncthreads();   // buffer c % 2 is refilled by stage(c + 2)
  };
  static_assert(WIDE_KT == 2 && KSPLIT == 4, "chunk unrolling assumes 2 tiles per chunk and 4 split-K sets");
  stage(0);
  for (int c = 0; c < nchunks; c += 2) {
    run_chunk(c, std::integral_constant<int, 0>{});
    if (c + 1 < nchunks) run_chunk(c + 1, std::integral_constant<int, 2>{});
  }
  // combine exactly like reduce_splitk: set 0, then += set 1, set 2, set 3
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float v = a4[0][n][e];
#pragma unroll
      for (int s2 = 1; s2 < KSPLIT; s2++) v += a4[s2][n][e];
      acc[n][e] = v;
    }
}

// Grouped-MoE variant (rows gathered per expert group, often far fewer than 64): weights straight from L2 with
// WIDE_PF tiles in flight per warp, activations double-buffered in chunks of GW_KC k. Same split-K sets as above.
template <int KSPLIT, bool NV = false>   // NV: native block-scaled-mma weight layout (see accumulate_direct_nv)
__device__ __forceinline__ void accumulate_wide_grouped(const Fp4Matrix& W, const __half* __restrict__ x, int ldx,
                                                const int* __restrict__ row_idx, int nrows, int mt, int nt0, __half* xs,
                                                float (&acc)[WIDE_NTW][4], int kt_begin = 0, int kt_end = -1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  if (kt_end < 0) kt_end = ktiles;
  const bool active = mt * 16 < W.n;
  const int nt_active = (nrows + 7) / 8;
  float a4[KSPLIT][WIDE_NTW][4];
#pragma unroll
  for (int s = 0; s < KSPLIT; s++)
#pragma unroll
    for (int n = 0; n < WIDE_NTW; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) a4[s][n][e] = 0.f;

  // activation chunks are double-buffered: chunk c + 1 is fetched with cp.async while chunk c is computed
  const int kb0 = kt_begin * KT, kend = kt_end * KT, nchunks = (kend - kb0 + GW_KC - 1) / GW_KC;
  auto stage = [&](int c) {
    const int kc = kb0 + c * GW_KC, klen = min(GW_KC, kend - kc);
    __half* dst = xs + (c & 1) * GW_BUF;
    for (int i = threadIdx.x; i < nt_active * 8 * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), cc = (i % (klen / 8)) * 8;
      const bool ok = r < nrows;
      cp_async16(dst + r * GW_LD + cc, x + (size_t)(ok ? (row_idx ? row_idx[r] : r) : 0) * ldx + kc + cc, ok ? 16 : 0);
    }
    cp_async_commit();
  };
  stage(0);
  for (int c = 0; c < nchunks; c++) {
    const int kc = kb0 + c * GW_KC;
    const int klen = min(GW_KC, kend - kc), ntiles = klen / KT, kt0 = kc / KT;
    if (c + 1 < nchunks) { stage(c + 1); cp_async_wait<1>(); } else { cp_async_wait<0>(); }
    __syncthreads();
    const __half* xb = xs + (c & 1) * GW_BUF;
    if (active) {
#pragma unroll
    for (int tb = 0; tb < GW_KC / KT; tb += WIDE_PF) {
      uint4 wv[WIDE_PF]; uint32_t sg[WIDE_PF], sg8[WIDE_PF];
#pragma unroll
      for (int i = 0; i < WIDE_PF; i++) {
        const int tt = tb + i;
        if (tt < ntiles) {
          const size_t tile = (size_t)mt * ktiles + kt0 + tt;
          // cached loads (not __ldcs): every weight tile is reused by all row slices of the call via L2
          wv[i] = __ldg(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
          const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
          sg[i] = __ldg(sp + g); sg8[i] = __ldg(sp + g + 8);
        }
      }
#pragma unroll
      for (int i = 0; i < WIDE_PF; i++) {
        const int tt = tb + i;
        if (tt >= ntiles) break;
        const int set = tt % KSPLIT;   // chunks start at kt_begin + multiples of 8 tiles -> (kt - kt_begin) % KSPLIT
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint32_t a[4];
          if constexpr (NV) {   // step j = u: bytes 2(u%2), 2(u%2)+1 of the (u<2 ? low : high) k half; per-lane block scale
            const uint32_t rg = (&wv[i].x)[j < 2 ? 0 : 2], rg8 = (&wv[i].x)[j < 2 ? 1 : 3];
            const int sh = 16 * (j & 1), sb = 8 * ((j < 2 ? 0 : 2) + (t >> 1));
            const __half2 s0 = e4m3x2((sg[i] >> sb) & 0xff), s1 = e4m3x2((sg8[i] >> sb) & 0xff);
            a[0] = pair_scaled((rg >> sh) & 0xff, s0);
            a[1] = pair_scaled((rg8 >> sh) & 0xff, s1);
            a[2] = pair_scaled((rg >> (sh + 8)) & 0xff, s0);
            a[3] = pair_scaled((rg8 >> (sh + 8)) & 0xff, s1);
          } else {
            const uint32_t word = (&wv[i].x)[j];
            const __half2 s0 = e4m3x2((sg[i] >> (8 * j)) & 0xff), s1 = e4m3x2((sg8[i] >> (8 * j)) & 0xff);
            a[0] = pair_scaled(word & 0xff, s0);
            a[1] = pair_scaled((word >> 8) & 0xff, s1);
            a[2] = pair_scaled((word >> 16) & 0xff, s0);
            a[3] = pair_scaled(word >> 24, s1);
          }
          // B fragments with ldmatrix.x4: one instruction loads (k0-7, k8-15) x (two n8 tiles); identical values to
          // per-lane 32-bit loads, 4x fewer shared-memory instructions
#pragma unroll
          for (int n = 0; n < WIDE_NTW; n += 2) {
            if (nt0 + n >= nt_active) break;
            // lane L supplies the address of row (L & 7) of matrix (L >> 3): matrices = {n,k0} {n,k8} {n+1,k0} {n+1,k8}
            uint32_t b00, b01, b10, b11;
            if constexpr (NV) {   // the lane's 4 permuted k of step j: one 8-byte load per n8 tile
              const int ko = tt * KT + 32 * (j >> 1) + 4 * (j & 1) + 8 * t;
              const uint2 v0 = *reinterpret_cast<const uint2*>(xb + ((nt0 + n) * 8 + g) * GW_LD + ko);
              const uint2 v1 = *reinterpret_cast<const uint2*>(xb + ((nt0 + n + 1) * 8 + g) * GW_LD + ko);
              b00 = v0.x; b01 = v0.y; b10 = v1.x; b11 = v1.y;
            } else {
              const int mi = lane >> 3, rr = lane & 7;
              const __half* ap = xb + ((nt0 + n + (mi >> 1)) * 8 + rr) * GW_LD + tt * KT + j * 16 + (mi & 1) * 8;
              const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ap);
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
            }
#pragma unroll
            for (int s2 = 0; s2 < KSPLIT; s2++)
              if (s2 == set) {
                mma16816(a4[s2][n], a, b00, b01);
                if (nt0 + n + 1 < nt_active) mma16816(a4[s2][n + 1], a, b10, b11);
              }
          }
        }
      }
    }
    }   // active
    __syncthreads();   // buffer (c & 1) is refilled by stage(c + 2)
  }
  // combine exactly like reduce_splitk: set 0, then += set 1, set 2, set 3
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float v = a4[0][n][e];
#pragma unroll
      for (int s2 = 1; s2 < KSPLIT; s2++) v += a4[s2][n][e];
      acc[n][e] = v;
    }
}

// Decode path (R <= 8, one n8 tile): no shared-memory staging and no barriers in the K loop. The few
// activation rows live in L1, so each lane reads its B fragments straight from global memory, and a warp
// issues U weight tiles back to back before computing them. Columns >= R read row 0 (valid memory);
// their outputs are discarded by the epilogue.
// R <= 32 (batched decode steps): NT = ceil(R/8) n8 tiles share every weight tile load; each tile's sums are the
// same chains as for R <= 8 (bit-identical rows).
template <int R, int KSPLIT, int U = (R <= 8 ? 8 : 4)>
__device__ __forceinline__ void accumulate_direct(const Fp4Matrix& W, const __half* __restrict__ x, int mt, int wk,
                                                  float (&acc)[(R + 7) / 8][4], int kt_begin = 0, int kt_end = -1) {
  constexpr int NT = (R + 7) / 8;
  static_assert(NT <= 4, "direct path: up to 4 n8 tiles");
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ktiles = W.k / KT;
  if (kt_end < 0) kt_end = ktiles;
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) xr[n] = x + (size_t)(g + 8 * n < R ? g + 8 * n : 0) * W.k + 2 * t;
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  for (int base = kt_begin + wk; base < kt_end; base += U * KSPLIT) {
    uint4 wv[U]; uint32_t sg[U], sg8[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KSPLIT;
      if (kt < kt_end) {
        const size_t tile = (size_t)mt * ktiles + kt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
        sg[i] = __ldcs(sp + g); sg8[i] = __ldcs(sp + g + 8);
      }
    }
    if (base == kt_begin + wk) pdl_wait();   // first weight batch is in flight; activations come from the predecessor
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KSPLIT;
      if (kt >= kt_end) break;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t word = (&wv[i].x)[j];
        const __half2 s0 = e4m3x2((sg[i] >> (8 * j)) & 0xff), s1 = e4m3x2((sg8[i] >> (8 * j)) & 0xff);
        uint32_t a[4];
        a[0] = pair_scaled(word & 0xff, s0);
        a[1] = pair_scaled((word >> 8) & 0xff, s1);
        a[2] = pair_scaled((word >> 16) & 0xff, s0);
        a[3] = pair_scaled(word >> 24, s1);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const __half* bp = xr[n] + kt * KT + j * 16;
          const uint32_t b0 = __ldg(reinterpret_cast<const unsigned int*>(bp));
          const uint32_t b1 = __ldg(reinterpret_cast<const unsigned int*>(bp + 8));
          mma16816(acc[n], a, b0, b1);
        }
      }
    }
  }
}

// Same as accumulate_direct for weights in the native block-scaled-mma layout (vpack.pack_native): lane l = 4g + t
// holds (row g, k 8t..8t+7), (row g+8, same), (row g, k 32+8t..), (row g+8, same). The f16 mma k slots are
// permuted consistently on both operands: in k16 step u the lane's slots (2t, 2t+1) / (8+2t, 9+2t) carry the real k
// 8t + 4(u%2) + 32(u/2) + {0,1} / {2,3}, so each lane reads its activations with one 8-byte load per step and the
// block scale of a lane is that of 16-block t/2 (u < 2) or 2 + t/2 (u >= 2).
// xr[n]: this lane's activation row of n8 tile n (column g), already offset by 8 t; NT tiles share the weights
template <int KSPLIT, int U = 8, int NT = 1>
__device__ __forceinline__ void accumulate_direct_nv_row(const Fp4Matrix& W, const __half* const (&xr)[NT], int mt, int wk,
                                                         float (&acc)[NT][4], int kt_begin = 0, int kt_end = -1);

// R <= 32 (verify windows, batched steps): NT = ceil(R/8) n8 tiles share every weight tile load; tile n's sums are the same chains
// as a single-tile call over those rows (bit-identical rows)
template <int R, int KSPLIT, int U = (R <= 16 ? 8 : 4)>
__device__ __forceinline__ void accumulate_direct_nv(const Fp4Matrix& W, const __half* __restrict__ x, int mt, int wk,
                                                     float (&acc)[(R + 7) / 8][4], int kt_begin = 0, int kt_end = -1) {
  constexpr int NT = (R + 7) / 8;
  static_assert(NT <= 4, "native direct path: up to 4 n8 tiles");
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) xr[n] = x + (size_t)(g + 8 * n < R ? g + 8 * n : 0) * W.k + 8 * t;
  accumulate_direct_nv_row<KSPLIT, U, NT>(W, xr, mt, wk, acc, kt_begin, kt_end);
}

template <int KSPLIT, int U, int NT>
__device__ __forceinline__ void accumulate_direct_nv_row(const Fp4Matrix& W, const __half* const (&xr)[NT], int mt, int wk,
                                                         float (&acc)[NT][4], int kt_begin, int kt_end) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  (void)g;
  const int ktiles = W.k / KT;
  if (kt_end < 0) kt_end = ktiles;
  const int sb_lo = 8 * (t >> 1), sb_hi = 8 * (2 + (t >> 1));   // bit offsets of the lane's two block scales
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  for (int base = kt_begin + wk; base < kt_end; base += U * KSPLIT) {
    uint4 wv[U]; uint32_t sg[U], sg8[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KSPLIT;
      if (kt < kt_end) {
        const size_t tile = (size_t)mt * ktiles + kt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
        sg[i] = __ldcs(sp + g); sg8[i] = __ldcs(sp + g + 8);
      }
    }
    if (base == kt_begin + wk) pdl_wait();
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KSPLIT;
      if (kt >= kt_end) break;
      const __half2 s0lo = e4m3x2((sg[i] >> sb_lo) & 0xff), s0hi = e4m3x2((sg[i] >> sb_hi) & 0xff);
      const __half2 s1lo = e4m3x2((sg8[i] >> sb_lo) & 0xff), s1hi = e4m3x2((sg8[i] >> sb_hi) & 0xff);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const uint32_t rg = (&wv[i].x)[u < 2 ? 0 : 2], rg8 = (&wv[i].x)[u < 2 ? 1 : 3];
        const int sh = 16 * (u & 1);
        const __half2 s0 = u < 2 ? s0lo : s0hi, s1 = u < 2 ? s1lo : s1hi;
        uint32_t a[4];
        a[0] = pair_scaled((rg >> sh) & 0xff, s0);
        a[1] = pair_scaled((rg8 >> sh) & 0xff, s1);
        a[2] = pair_scaled((rg >> (sh + 8)) & 0xff, s0);
        a[3] = pair_scaled((rg8 >> (sh + 8)) & 0xff, s1);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 bv = __ldg(reinterpret_cast<const uint2*>(xr[n] + kt * KT + 32 * (u >> 1) + 4 * (u & 1)));
          mma16816(acc[n], a, bv.x, bv.y);
        }
      }
    }
  }
}

// Sums the KSPLIT warps' partials in warp order; afterwards warp 0 holds the result in acc.
template <int R, int KSPLIT>
__device__ __forceinline__ void reduce_splitk(float (&acc)[Cfg<R>::NT][4], float* red) {
  constexpr int NV = Cfg<R>::NT * 4;
  const int lane = threadIdx.x & 31, wk = mega::t128() >> 5;   // 128-thread body (half of a megakernel block)
  mega::sync128();
  if (wk > 0)
#pragma unroll
    for (int v = 0; v < NV; v++) red[((wk - 1) * NV + v) * 32 + lane] = acc[v / 4][v % 4];
  mega::sync128();
  if (wk == 0)
#pragma unroll
    for (int w = 1; w < KSPLIT; w++)
#pragma unroll
      for (int v = 0; v < NV; v++) acc[v / 4][v % 4] += red[((w - 1) * NV + v) * 32 + lane];
}

}  // namespace fp4

using fp4::WIDE_NT;
using fp4::WIDE_ROWS;
using fp4::WIDE_SMEM;
using fp4::WIDE_WARPS;
using fp4::WIDE_MT;
using fp4::WIDE_CSPLIT;
using fp4::WIDE_NTW;

// ---------------- kernels ----------------
// One block = one m16 tile (16 output rows) computed by FP4_KSPLIT warps splitting K.
constexpr int FP4_KSPLIT = 4;
constexpr int FP4_THREADS = FP4_KSPLIT * 32;
template <int R> constexpr size_t fp4_smem() { return fp4::Cfg<R>::template smem_bytes<FP4_KSPLIT>(); }
// the R <= 32 bodies (direct paths) only use the split-K reduction buffer (decode megakernel: per block half)
template <int R> constexpr size_t fp4_direct_smem() { return fp4_smem<R>() - fp4::Cfg<R>::xs_bytes(); }

// shared body of the R-row GEMV kernels: SMEM = the block's dynamic shared memory (fp4_smem<R>() bytes), MT = m16 tile;
// warps 1..KSPLIT-1 return after the split-K reduction, warp 0 continues with acc
#define VE_FP4_BODY_X(Wm, X, NVL, SMEM, MT)                                                  \
  using C = fp4::Cfg<R>;                                                                     \
  constexpr bool DIRECT_ = C::NT <= 4;   /* no x staging (native layout: always) */                  \
  __half* xs = reinterpret_cast<__half*>(SMEM); (void)xs;                                    \
  float* red = reinterpret_cast<float*>((SMEM) + (DIRECT_ ? 0 : C::xs_bytes()));             \
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;                            \
  const int mt = (MT);                                                                       \
  float acc[C::NT][4];                                                                       \
  if constexpr (C::NT <= 4 && NVL) fp4::accumulate_direct_nv<R, FP4_KSPLIT>(Wm, X, mt, mega::t128() >> 5, acc); \
  else if constexpr (C::NT <= 4 && !NVL) fp4::accumulate_direct<R, FP4_KSPLIT>(Wm, X, mt, mega::t128() >> 5, acc); \
  else fp4::accumulate<R, FP4_KSPLIT>(Wm, X, mt, mega::t128() >> 5, xs, acc);                \
  pdl_wait();   /* warps without k tiles never reached the in-loop wait */                   \
  fp4::reduce_splitk<R, FP4_KSPLIT>(acc, red);                                               \
  if (mega::t128() >= 32) return;

// Dense: y[r, n] = scale2 * W x_r  (fp32 out). grid = N/16 (the body is shared with the decode megakernel)
template <int R>
__device__ __forceinline__ void fp4_dense_body(const Fp4Matrix& W, const __half* __restrict__ x, float* __restrict__ y,
                                               int mtile, unsigned char* smem) {
  VE_FP4_BODY_X(W, x, false, smem, mtile)
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < R) { y[(size_t)c0 * W.n + r0] = acc[n][0] * W.scale2; y[(size_t)c0 * W.n + r1] = acc[n][2] * W.scale2; }
    if (c1 < R) { y[(size_t)c1 * W.n + r0] = acc[n][1] * W.scale2; y[(size_t)c1 * W.n + r1] = acc[n][3] * W.scale2; }
  }
}

template <int R>
static __global__ void __launch_bounds__(FP4_THREADS) fp4_gemm_dense(Fp4Matrix W, const __half* __restrict__ x,
                                                              float* __restrict__ y) {
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  fp4_dense_body<R>(W, x, y, blockIdx.x, smem_raw);
}

// Batched decode steps (R 17..32): the R x K activations are re-read from L2 for every weight tile by the direct path
// (8x the weight bytes at R = 32), which caps it at ~100 GB/s. Here MT m-tiles share K chunks of the activations staged
// in shared memory (cp.async, double-buffered). Every m-tile keeps the direct path's split-K chains (warp wk of the tile
// takes k-tiles wk, wk + 4, ... in order; partials combined in warp order), so the rows are bit-identical to
// fp4_gemm_dense<R'> for any R'. grid N / (16 MT), block 128 MT, smem fp4_st_smem<R, MT>()
constexpr int ST_KC = 512;   // activation chunk (k)
constexpr int ST_LD = ST_KC + 8;
template <int R, int MT> constexpr size_t fp4_st_smem() {
  return (size_t)2 * ((R + 7) / 8) * 8 * ST_LD * 2 + (size_t)MT * (FP4_KSPLIT - 1) * ((R + 7) / 8) * 4 * 32 * 4;
}
template <int R, int MT>
static __global__ void __launch_bounds__(128 * MT) fp4_gemm_dense_st(Fp4Matrix W, const __half* __restrict__ x,
                                                                   float* __restrict__ y) {
  pdl_trigger();
  constexpr int NT = (R + 7) / 8, KS = FP4_KSPLIT, TPW = ST_KC / fp4::KT / KS;   // k-tiles per warp per chunk
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);                                   // [2][NT*8][ST_LD]
  float* red = reinterpret_cast<float*>(smem_raw + (size_t)2 * NT * 8 * ST_LD * 2);    // [MT][KS-1][NT*4][32]
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mi = warp / KS, wk = warp % KS, mt = blockIdx.x * MT + mi;
  const bool active = mt * 16 < W.n;
  const int ktiles = W.k / fp4::KT, nch = (ktiles + ST_KC / fp4::KT - 1) / (ST_KC / fp4::KT);
  if constexpr (R % 8 != 0)   // padding rows of both buffers: zero once
    for (int i = threadIdx.x; i < 2 * (NT * 8 - R) * (ST_KC / 8); i += blockDim.x) {
      const int b = i / ((NT * 8 - R) * (ST_KC / 8)), j = i % ((NT * 8 - R) * (ST_KC / 8));
      *reinterpret_cast<uint4*>(xs + ((size_t)b * NT * 8 + R + j / (ST_KC / 8)) * ST_LD + (j % (ST_KC / 8)) * 8) = make_uint4(0, 0, 0, 0);
    }
  uint4 wv[2][TPW]; uint32_t sg[2][TPW], sg8[2][TPW];
  auto load_w = [&](int c, int b) {
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int kt = c * (ST_KC / fp4::KT) + wk + i * KS;
      if (active && kt < ktiles) {
        const size_t tile = (size_t)mt * ktiles + kt;
        wv[b][i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(W.s + tile * 64);
        sg[b][i] = __ldcs(sp + g); sg8[b][i] = __ldcs(sp + g + 8);
      }
    }
  };
  auto stage = [&](int c) {
    __half* d = xs + (size_t)(c & 1) * NT * 8 * ST_LD;
    const int k0 = c * ST_KC, klen = min(ST_KC, W.k - k0);
    for (int i = threadIdx.x; i < R * (klen / 8); i += blockDim.x) {
      const int r = i / (klen / 8), cc = (i % (klen / 8)) * 8;
      fp4::cp_async16(d + r * ST_LD + cc, x + (size_t)r * W.k + k0 + cc, 16);
    }
    fp4::cp_async_commit();
  };
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  load_w(0, 0);
  pdl_wait();   // the activations come from the predecessor
  stage(0);
#pragma unroll 1
  for (int c = 0; c < nch; c++) {
    const int b = c & 1;
    if (c + 1 < nch) { stage(c + 1); load_w(c + 1, b ^ 1); fp4::cp_async_wait<1>(); }
    else fp4::cp_async_wait<0>();
    __syncthreads();
    const __half* xb = xs + (size_t)b * NT * 8 * ST_LD;
#pragma unroll
    for (int i = 0; i < TPW; i++) {
      const int kl = (wk + i * KS) * fp4::KT;   // k offset in the chunk
      if (!active || c * ST_KC + kl >= W.k) break;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t word = (&wv[b][i].x)[j];
        const __half2 s0 = fp4::e4m3x2((sg[b][i] >> (8 * j)) & 0xff), s1 = fp4::e4m3x2((sg8[b][i] >> (8 * j)) & 0xff);
        uint32_t a[4];
        a[0] = fp4::pair_scaled(word & 0xff, s0);
        a[1] = fp4::pair_scaled((word >> 8) & 0xff, s1);
        a[2] = fp4::pair_scaled((word >> 16) & 0xff, s0);
        a[3] = fp4::pair_scaled(word >> 24, s1);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const __half* bp = xb + (n * 8 + g) * ST_LD + kl + j * 16 + 2 * t;
          fp4::mma16816(acc[n], a, *reinterpret_cast<const uint32_t*>(bp), *reinterpret_cast<const uint32_t*>(bp + 8));
        }
      }
    }
    __syncthreads();   // buffer b is restaged for chunk c + 2
  }
  constexpr int NV = NT * 4;
  float* rr = red + (size_t)mi * (KS - 1) * NV * 32;
  if (wk > 0)
#pragma unroll
    for (int v = 0; v < NV; v++) rr[((wk - 1) * NV + v) * 32 + lane] = acc[v / 4][v % 4];
  __syncthreads();
  if (wk != 0 || !active) return;
#pragma unroll
  for (int w = 1; w < KS; w++)
#pragma unroll
    for (int v = 0; v < NV; v++) acc[v / 4][v % 4] += rr[((w - 1) * NV + v) * 32 + lane];
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < R) { y[(size_t)c0 * W.n + r0] = acc[n][0] * W.scale2; y[(size_t)c0 * W.n + r1] = acc[n][2] * W.scale2; }
    if (c1 < R) { y[(size_t)c1 * W.n + r0] = acc[n][1] * W.scale2; y[(size_t)c1 * W.n + r1] = acc[n][3] * W.scale2; }
  }
}

// MoE stage 1: H[slot, r, j] = silu(gate_j . x_r) * (up_j . x_r) as f16. gate_up matrices are
// row-interleaved (vpack.interleave_gate_up): tile rows 0..7 = gate, 8..15 = up, so a thread's C rows
// g / g+8 are gate / up of the same output j = mtile*8 + g.  grid = (2*inter/16, slots)
template <int R, bool NV>
__device__ __forceinline__ void fp4_moe_gate_up_body(const Fp4Matrix* __restrict__ experts, const int* __restrict__ slot_expert,
                                                     const int* __restrict__ n_slots, const __half* __restrict__ x,
                                                     __half* __restrict__ h, int inter, float limit, int mtile, int slot,
                                                     unsigned char* smem) {
  if (slot >= *n_slots) return;   // grid is sized for the worst case; the union size lives on the device
  const Fp4Matrix W = experts[slot_expert[slot]];
  static_assert(!NV || R <= 32, "native layout: decode / verify path only");
  VE_FP4_BODY_X(W, x, NV, smem, mtile)
  const int j = mt * 8 + g;
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    const float g0 = fminf(acc[n][0] * W.scale2, limit), u0 = fminf(fmaxf(acc[n][2] * W.scale2, -limit), limit);
    const float g1 = fminf(acc[n][1] * W.scale2, limit), u1 = fminf(fmaxf(acc[n][3] * W.scale2, -limit), limit);
    if (c0 < R) h[((size_t)slot * R + c0) * inter + j] = __float2half(g0 / (1.f + __expf(-g0)) * u0);
    if (c1 < R) h[((size_t)slot * R + c1) * inter + j] = __float2half(g1 / (1.f + __expf(-g1)) * u1);
  }
}

template <int R, bool NV = false>   // NV: experts in the native block-scaled-mma layout (vpack.pack_native)
static __global__ void __launch_bounds__(FP4_THREADS) fp4_moe_gate_up(const Fp4Matrix* __restrict__ experts,
                                                               const int* __restrict__ slot_expert,
                                                               const int* __restrict__ n_slots,
                                                               const __half* __restrict__ x,
                                                               __half* __restrict__ h, int inter,
                                                               float limit = INFINITY) {   // clamped SwiGLU (GLM)
  extern __shared__ __align__(16) unsigned char smem_raw[];
  fp4_moe_gate_up_body<R, NV>(experts, slot_expert, n_slots, x, h, inter, limit, blockIdx.x, blockIdx.y, smem_raw);
}

// MoE stage 2: P[slot, r, n] = route_w[slot, r] * (down_n . H[slot, r]); a fixed-order reduction over
// slots follows (deterministic, no atomics).  grid = (hidden/16, slots)
template <int R, bool NV>
__device__ __forceinline__ void fp4_moe_down_body(const Fp4Matrix* __restrict__ experts, const int* __restrict__ slot_expert,
                                                  const int* __restrict__ n_slots, const __half* __restrict__ h,
                                                  const float* __restrict__ route_w, float* __restrict__ partial, int mtile,
                                                  int slot, unsigned char* smem) {
  if (slot >= *n_slots) return;
  const Fp4Matrix W = experts[slot_expert[slot]];
  static_assert(!NV || R <= 32, "native layout: decode / verify path only");
  VE_FP4_BODY_X(W, h + (size_t)slot * R * W.k, NV, smem, mtile)
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    float* p0 = partial + ((size_t)slot * R + c0) * W.n;
    float* p1 = partial + ((size_t)slot * R + c1) * W.n;
    if (c0 < R) { const float sc = route_w[slot * R + c0] * W.scale2; p0[r0] = acc[n][0] * sc; p0[r1] = acc[n][2] * sc; }
    if (c1 < R) { const float sc = route_w[slot * R + c1] * W.scale2; p1[r0] = acc[n][1] * sc; p1[r1] = acc[n][3] * sc; }
  }
}

template <int R, bool NV = false>
static __global__ void __launch_bounds__(FP4_THREADS) fp4_moe_down(const Fp4Matrix* __restrict__ experts,
                                                            const int* __restrict__ slot_expert,
                                                            const int* __restrict__ n_slots,
                                                            const __half* __restrict__ h,
                                                            const float* __restrict__ route_w,
                                                            float* __restrict__ partial) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  fp4_moe_down_body<R, NV>(experts, slot_expert, n_slots, h, route_w, partial, blockIdx.x, blockIdx.y, smem_raw);
}
// Split-K over blocks for matrices with few rows and a long K (e.g. the gated-residual down/inject
// projection: 336 x 10240 would otherwise occupy only 21 of 48 SMs). Each block reduces its k range;
// consumers sum the kblocks partials in fixed order (deterministic, independent of R).
// grid = (N/16, kblocks); partial: [kblocks][R][N] fp32
template <int R>
static __global__ void __launch_bounds__(FP4_THREADS) fp4_gemm_splitk(Fp4Matrix W, const __half* __restrict__ x,
                                                               float* __restrict__ partial, int rstride = R) {
  pdl_trigger();
  using C = fp4::Cfg<R>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + C::xs_bytes());
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt = blockIdx.x, kb = blockIdx.y, nkb = gridDim.y;
  const int ktiles = W.k / fp4::KT;
  // block boundaries rounded to multiples of FP4_KSPLIT tiles (same split for every R -> identical sums)
  const int k0 = (int)((long)ktiles * kb / nkb) / FP4_KSPLIT * FP4_KSPLIT;
  const int k1 = kb + 1 == nkb ? ktiles : (int)((long)ktiles * (kb + 1) / nkb) / FP4_KSPLIT * FP4_KSPLIT;
  float acc[C::NT][4];
  if constexpr (C::NT <= 4) fp4::accumulate_direct<R, FP4_KSPLIT>(W, x, mt, threadIdx.x >> 5, acc, k0, k1);
  else fp4::accumulate<R, FP4_KSPLIT>(W, x, mt, threadIdx.x >> 5, xs, acc, k0, k1);
  pdl_wait();
  fp4::reduce_splitk<R, FP4_KSPLIT>(acc, red);
  if (threadIdx.x >= 32) return;
  const int r0 = mt * 16 + g, r1 = r0 + 8;
  float* p = partial + (size_t)kb * rstride * W.n;   // [kb][rstride][N]; partial may point at a row slice
#pragma unroll
  for (int n = 0; n < C::NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < R) { p[(size_t)c0 * W.n + r0] = acc[n][0] * W.scale2; p[(size_t)c0 * W.n + r1] = acc[n][2] * W.scale2; }
    if (c1 < R) { p[(size_t)c1 * W.n + r0] = acc[n][1] * W.scale2; p[(size_t)c1 * W.n + r1] = acc[n][3] * W.scale2; }
  }
}

// Wide dense GEMM for prefill: grid (ceil(R/64), ceil(N/128), kblocks). Row slice y = blockIdx.x is the
// fastest-varying index so the slices of one weight block run back to back (weights come from L2 after the
// first slice). kblocks == 1: y[r][n] = scale2 * acc. kblocks > 1: partial[kb][r][n] (split-K, same k
// boundaries as fp4_gemm_splitk, so consumers see identical numbers).
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) fp4_gemm_wide(Fp4Matrix W, const __half* __restrict__ x, int R,
                                                                   float* __restrict__ y) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int r0 = blockIdx.x * 64, nrows = min(64, R - r0);
  const int mt = blockIdx.y * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  const int kb = blockIdx.z, nkb = gridDim.z, ktiles = W.k / fp4::KT;
  const int k0 = (int)((long)ktiles * kb / nkb) / FP4_KSPLIT * FP4_KSPLIT;
  const int k1 = kb + 1 == nkb ? ktiles : (int)((long)ktiles * (kb + 1) / nkb) / FP4_KSPLIT * FP4_KSPLIT;
  float acc[WIDE_NTW][4];
  if (nrows == 64 && ((k1 - k0) * fp4::KT) % fp4::WIDE_KC == 0)   // block-uniform: most blocks take the full path
    fp4::accumulate_wide<FP4_KSPLIT, true>(W, x + (size_t)r0 * W.k, W.k, nullptr, nrows, mt, nt0, xs, acc, k0, k1);
  else
    fp4::accumulate_wide<FP4_KSPLIT>(W, x + (size_t)r0 * W.k, W.k, nullptr, nrows, mt, nt0, xs, acc, k0, k1);
  if (mt * 16 >= W.n) return;
  float* out = y + ((size_t)kb * R + r0) * W.n;
  const int n0 = mt * 16 + g, n1 = n0 + 8;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < nrows) { out[(size_t)c0 * W.n + n0] = acc[n][0] * W.scale2; out[(size_t)c0 * W.n + n1] = acc[n][2] * W.scale2; }
    if (c1 < nrows) { out[(size_t)c1 * W.n + n0] = acc[n][1] * W.scale2; out[(size_t)c1 * W.n + n1] = acc[n][3] * W.scale2; }
  }
}

#undef VE_FP4_BODY

}  // namespace ve
