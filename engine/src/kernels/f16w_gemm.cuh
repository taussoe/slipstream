#pragma once
// Tensor-core GEMM for 16-bit weights (the PLE key/value projections, bf16 in the checkpoint):
//   y[r][n] = sum_k W[n][k] * x[r][k]   (fp32 out, f16 activations)
//
// Weights are converted once to f16 in the mma A-fragment layout (tile = 16 rows x 16 k = 512 B, lane l holds
// its 8 halves contiguously), so a warp fetches a whole fragment with one coalesced 16 B load per lane.
// Weights are multiplied by a power of two `scale` before the conversion (max |w| * scale < 2^15) so that tiny bf16
// values land in f16's normal / exact-subnormal range; the GEMMs multiply by 1/scale (exact). pack() counts any
// value that still does not round-trip.
//
// Batch invariance: every output accumulates its K/16 mma steps in increasing k order in one fp32 chain, in both
// the decode kernel (R <= 8, activations straight from global) and the tiled prefill kernel (128 rows per block,
// activations staged in shared memory), so a row's result does not depend on R or on the chunking.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kernels/fp4_gemm.cuh"   // fp4::mma16816 (f16 x f16 -> f32)

namespace ve::f16w {

// max |w| as float bits (non-negative floats order like unsigned ints)
static __global__ void absmax(const __nv_bfloat16* __restrict__ w, size_t n, unsigned* out) {
  float m = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(__bfloat162float(w[i])));
  atomicMax(out, __float_as_uint(m));
}

// one thread per (tile, lane); bad: values that do not round-trip bf16 * scale -> f16 -> f32 exactly
// perm_s > 0: packed row n holds source row (n % perm_s) * (N / perm_s) + n / perm_s (stream-interleaved GR up rows,
// see gemm_tile2<.., MIX>)
static __global__ void pack(const __nv_bfloat16* __restrict__ w, int N, int K, float scale, __half* __restrict__ out,
                     unsigned* bad, int perm_s = 0) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int KT = K / 16;
  if (i >= (size_t)(N / 16) * KT * 32) return;
  const size_t tile = i / 32;
  const int lane = (int)(i % 32), mt = (int)(tile / KT), kt = (int)(tile % KT), g = lane >> 2, t = lane & 3;
  const int rows[4] = {g, g + 8, g, g + 8}, ks[4] = {2 * t, 2 * t, 2 * t + 8, 2 * t + 8};
  unsigned nb = 0;
#pragma unroll
  for (int e = 0; e < 4; e++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int n = mt * 16 + rows[e], src = perm_s ? (n % perm_s) * (N / perm_s) + n / perm_s : n;
      const float v = __bfloat162float(w[(size_t)src * K + kt * 16 + ks[e] + hh]) * scale;
      const __half hv = __float2half_rn(v);
      nb += __half2float(hv) != v;
      out[tile * 256 + lane * 8 + e * 2 + hh] = hv;
    }
  if (nb) atomicAdd(bad, nb);
}

// R <= 8: one warp per 16 weight rows, B fragments from global (rows >= R read row 0; discarded). grid N/64, block 128
template <int R>
static __global__ void __launch_bounds__(128) gemm_direct(const __half* __restrict__ w, int N, int K, const __half* __restrict__ x,
                                                   float* __restrict__ y, float oscale) {
  static_assert(R <= 8, "direct path: one n8 tile");
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, mt = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (mt * 16 >= N) return;
  const int KT = K / 16;
  const uint4* A = reinterpret_cast<const uint4*>(w) + (size_t)mt * KT * 32 + lane;
  const __half* xr = x + (size_t)(g < R ? g : 0) * K + 2 * t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < KT; k0 += 8) {
    uint4 a[8];
#pragma unroll
    for (int u = 0; u < 8; u++) if (k0 + u < KT) a[u] = __ldcs(A + (size_t)(k0 + u) * 32);
#pragma unroll
    for (int u = 0; u < 8; u++) {
      if (k0 + u >= KT) break;
      const uint32_t b0 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16));
      const uint32_t b1 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16 + 8));
      fp4::mma16816(acc, reinterpret_cast<const uint32_t*>(&a[u]), b0, b1);
    }
  }
  const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = 2 * t, c1 = c0 + 1;
  if (c0 < R) { y[(size_t)c0 * N + r0] = acc[0] * oscale; y[(size_t)c0 * N + r1] = acc[2] * oscale; }
  if (c1 < R) { y[(size_t)c1 * N + r0] = acc[1] * oscale; y[(size_t)c1 * N + r1] = acc[3] * oscale; }
}

// R > 8: block = 64 weight rows (4 warps x m16) x 128 activation rows (16 n8 tiles), K (a multiple of 16) in chunks
// of up to 128 staged in shared memory. grid (ceil(R/128), N/64), block 128, dynamic smem TILE_SMEM
constexpr int TILE_ROWS = 128, TILE_KC = 128, TILE_LD = TILE_KC + 8;
constexpr size_t TILE_SMEM = (size_t)TILE_ROWS * TILE_LD * sizeof(__half);

static __global__ void __launch_bounds__(128) gemm_tile(const __half* __restrict__ w, int N, int K, const __half* __restrict__ x,
                                                 int R, float* __restrict__ y, float oscale) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt = blockIdx.y * 4 + (threadIdx.x >> 5), row0 = blockIdx.x * TILE_ROWS;
  const int KT = K / 16;
  const uint4* A = reinterpret_cast<const uint4*>(w) + (size_t)mt * KT * 32 + lane;
  float acc[TILE_ROWS / 8][4];
#pragma unroll
  for (int n = 0; n < TILE_ROWS / 8; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  for (int kc = 0; kc < K; kc += TILE_KC) {
    const int ku = min(TILE_KC, K - kc) / 16;   // k16 steps in this chunk (K % 16 == 0)
    uint4 a[TILE_KC / 16];
#pragma unroll
    for (int u = 0; u < TILE_KC / 16; u++) if (u < ku) a[u] = __ldcs(A + (size_t)(kc / 16 + u) * 32);
    __syncthreads();
    for (int i = threadIdx.x; i < TILE_ROWS * (ku * 2); i += blockDim.x) {
      const int r = i / (ku * 2), c = (i % (ku * 2)) * 8;
      *reinterpret_cast<uint4*>(xs + r * TILE_LD + c) =
          row0 + r < R ? *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * K + kc + c) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < TILE_KC / 16; u++) {
      if (u >= ku) break;
#pragma unroll
      for (int n = 0; n < TILE_ROWS / 8; n++) {
        const __half* bp = xs + (n * 8 + g) * TILE_LD + u * 16 + 2 * t;
        fp4::mma16816(acc[n], reinterpret_cast<const uint32_t*>(&a[u]), *reinterpret_cast<const uint32_t*>(bp),
                      *reinterpret_cast<const uint32_t*>(bp + 8));
      }
    }
  }
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < TILE_ROWS / 8; n++) {
    const int c0 = row0 + n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < R) { y[(size_t)c0 * N + r0] = acc[n][0] * oscale; y[(size_t)c0 * N + r1] = acc[n][2] * oscale; }
    if (c1 < R) { y[(size_t)c1 * N + r0] = acc[n][1] * oscale; y[(size_t)c1 * N + r1] = acc[n][3] * oscale; }
  }
}

// R > 8, second generation: 8 warps per block; WM = weight rows per block (64: 4 m16 tiles x 2 halves of the 128
// activation rows; 128: 8 m16 tiles x all 128 rows). Activations double-buffered with cp.async in chunks of 64 k,
// B fragments via ldmatrix.x4 (two n8 tiles per instruction), weight fragments prefetched one chunk ahead. Each output
// is still one fp32 chain over k16 steps in increasing k (identical arithmetic to gemm_direct / gemm_tile).
// K % 64 == 0, N % WM == 0. grid (ceil(R/128), N/WM), block 256, dynamic smem T2_SMEM
// MIX (GR read fused into the GR up projection; weights packed with perm_s = 4 so row n = d*4 + s):
//   xo[r][d] = f16(1/4 sum_s sigmoid(y[r][s*D+d]) * hn[r][s*D+d]), y is not written. Same arithmetic as ops::gr_mix.
constexpr int T2_ROWS = 128, T2_KC = 64, T2_LD = T2_KC + 8;
constexpr size_t T2_SMEM = (size_t)2 * T2_ROWS * T2_LD * sizeof(__half);
constexpr int MIX_HLD = 4 * 32 + 8, MIX_OLD = 32 + 8;   // staged hn / output tile row strides (halves)
constexpr size_t MIX_SMEM = (size_t)T2_ROWS * (MIX_HLD + MIX_OLD) * sizeof(__half);
static_assert(MIX_SMEM >= T2_SMEM && MIX_SMEM <= 48 * 1024, "mix smem");

template <int WM, bool MIX = false>
static __global__ void __launch_bounds__(256) gemm_tile2(const __half* __restrict__ w, int N, int K, const __half* __restrict__ x,
                                                  int R, float* __restrict__ y, float oscale,
                                                  const __half* __restrict__ hn = nullptr, __half* __restrict__ xo = nullptr,
                                                  int D = 0) {
  constexpr int MW = WM / 16, NH = 8 / MW, NT = T2_ROWS / 8 / NH;   // m16 warps, n splits, n8 tiles per warp
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  int bx, by;
  fp4::raster_rows(4096 / T2_ROWS, bx, by);
  const int mw = warp % MW, nw = warp / MW, mt = by * MW + mw, row0 = bx * T2_ROWS;
  const int KT = K / 16, nch = K / T2_KC;
  const uint4* A = reinterpret_cast<const uint4*>(w) + (size_t)mt * KT * 32 + lane;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  auto stage = [&](int c) {
    __half* dst = xs + (c & 1) * T2_ROWS * T2_LD;
    for (int i = threadIdx.x; i < T2_ROWS * (T2_KC / 8); i += blockDim.x) {
      const int r = i / (T2_KC / 8), pc = i % (T2_KC / 8);
      const bool ok = row0 + r < R;
      fp4::cp_async16(dst + r * T2_LD + pc * 8, x + (size_t)(row0 + (ok ? r : 0)) * K + c * T2_KC + pc * 8, ok ? 16 : 0);
    }
    fp4::cp_async_commit();
  };
  uint4 a[4];
#pragma unroll
  for (int u = 0; u < 4; u++) a[u] = __ldg(A + (size_t)u * 32);
  stage(0);
  const int mi = lane >> 3, rr = lane & 7;
  for (int c = 0; c < nch; c++) {
    uint4 an[4];
    if (c + 1 < nch) {
#pragma unroll
      for (int u = 0; u < 4; u++) an[u] = __ldg(A + (size_t)((c + 1) * 4 + u) * 32);
      stage(c + 1);
    } else {
      fp4::cp_async_commit();   // empty group: uniform group counting
    }
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs + (c & 1) * T2_ROWS * T2_LD);
#pragma unroll
    for (int u = 0; u < 4; u++) {
#pragma unroll
      for (int p = 0; p < NT / 2; p++) {
        // matrices {n, k0-7} {n, k8-15} {n+1, k0-7} {n+1, k8-15}, n = this warp's n8 tile 2p
        const uint32_t addr = xb + (uint32_t)((((nw * NT + 2 * p + (mi >> 1)) * 8 + rr) * T2_LD + u * 16 + (mi & 1) * 8) * 2);
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
        fp4::mma16816(acc[2 * p], reinterpret_cast<const uint32_t*>(&a[u]), b00, b01);
        fp4::mma16816(acc[2 * p + 1], reinterpret_cast<const uint32_t*>(&a[u]), b10, b11);
      }
    }
    __syncthreads();
    if (c + 1 < nch) {
#pragma unroll
      for (int u = 0; u < 4; u++) a[u] = an[u];
    }
  }
  const int r0 = mt * 16 + g, r1 = r0 + 8;
  if constexpr (MIX) {
    // the block's 128 weight rows are d in [dB, dB + 32) x 4 streams: stage that hn tile and the output tile in
    // shared memory (coalesced global traffic); lanes g = 4j..4j+3 hold streams s = 0..3 of the same d and the
    // s = 0 lane sums them in stream order
    static_assert(WM == 128, "mix: 32 d per block");
    __half* hs = xs;                        // [128 c][MIX_HLD]: s * 32 + dl
    __half* os = xs + T2_ROWS * MIX_HLD;    // [128 c][MIX_OLD]
    const int dB = by * 32;
    for (int i = threadIdx.x; i < T2_ROWS * 16; i += blockDim.x) {   // 16 B pieces: c, s, quarter
      const int cl = i >> 4, sq = (i >> 2) & 3, q = i & 3, c = row0 + cl;
      *reinterpret_cast<uint4*>(hs + cl * MIX_HLD + sq * 32 + q * 8) =
          c < R ? *reinterpret_cast<const uint4*>(hn + (size_t)c * N + sq * D + dB + q * 8) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int s = g & 3, dl0 = (r0 >> 2) - dB;
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int cl = (nw * NT + n) * 8 + 2 * t + (e & 1), dl = dl0 + (e >> 1) * 2;
        const float sg = 1.f / (1.f + __expf(-(acc[n][e] * oscale)));
        const float hv = __half2float(hs[cl * MIX_HLD + s * 32 + dl]);
        const float sg1 = __shfl_down_sync(0xffffffffu, sg, 4), hv1 = __shfl_down_sync(0xffffffffu, hv, 4);
        const float sg2 = __shfl_down_sync(0xffffffffu, sg, 8), hv2 = __shfl_down_sync(0xffffffffu, hv, 8);
        const float sg3 = __shfl_down_sync(0xffffffffu, sg, 12), hv3 = __shfl_down_sync(0xffffffffu, hv, 12);
        if (s == 0) {
          float m = sg * hv;
          m = fmaf(sg1, hv1, m);
          m = fmaf(sg2, hv2, m);
          m = fmaf(sg3, hv3, m);
          os[cl * MIX_OLD + dl] = __float2half(m * 0.25f);
        }
      }
    __syncthreads();
    for (int i = threadIdx.x; i < T2_ROWS * 4; i += blockDim.x) {
      const int cl = i >> 2, q = i & 3, c = row0 + cl;
      if (c < R) *reinterpret_cast<uint4*>(xo + (size_t)c * D + dB + q * 8) = *reinterpret_cast<const uint4*>(os + cl * MIX_OLD + q * 8);
    }
    return;
  }
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int c0 = row0 + (nw * NT + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < R) { y[(size_t)c0 * N + r0] = acc[n][0] * oscale; y[(size_t)c0 * N + r1] = acc[n][2] * oscale; }
    if (c1 < R) { y[(size_t)c1 * N + r0] = acc[n][1] * oscale; y[(size_t)c1 * N + r1] = acc[n][3] * oscale; }
  }
}

// GR up + read fused (weights packed with perm_s = 4, N = 4 * D, D % 32 == 0, K % 64 == 0)
inline void launch_tile_mix(const __half* w, int N, int K, const __half* x, int R, float oscale, const __half* hn,
                            __half* xo, int D, cudaStream_t st) {
  gemm_tile2<128, true><<<dim3((R + T2_ROWS - 1) / T2_ROWS, N / 128), 256, MIX_SMEM, st>>>(w, N, K, x, R, nullptr, oscale,
                                                                                         hn, xo, D);
}

// host helper for the prefill (R > 8) projections; wm (64 / 128) forces a block shape (benches), 0 picks 128 when N allows
inline void launch_tile(const __half* w, int N, int K, const __half* x, int R, float* y, float oscale, cudaStream_t st,
                        int wm = 0) {
  const int rb = (R + T2_ROWS - 1) / T2_ROWS;
  if (K % T2_KC != 0) {
    gemm_tile<<<dim3((R + TILE_ROWS - 1) / TILE_ROWS, N / 64), 128, TILE_SMEM, st>>>(w, N, K, x, R, y, oscale);
  } else if ((wm == 128 || wm == 0) && N % 128 == 0) {
    gemm_tile2<128><<<dim3(rb, N / 128), 256, T2_SMEM, st>>>(w, N, K, x, R, y, oscale);
  } else {
    gemm_tile2<64><<<dim3(rb, N / 64), 256, T2_SMEM, st>>>(w, N, K, x, R, y, oscale);
  }
}

}  // namespace ve::f16w
