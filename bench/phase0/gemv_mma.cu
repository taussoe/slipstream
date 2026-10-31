// Phase 0f + 0g: tensor-core (mma.sync m16n8k16, f16 in / f32 acc) weight-streaming GEMM for
// verify windows and prefill chunks of R = 1..64 rows, with two weight formats:
//
//   FP4     E2M1 + one E4M3 scale per 16 contiguous k (NVFP4 density, 4.5 bits/weight).
//   TRELLIS 3-bit bitshift trellis (EXL3 family): every weight is decoded from a 16-bit
//           window of the bitstream with the "3INST" code (1 IMAD + 1 LOP3 + half add), plus one
//           scale per output row applied in the epilogue (3.0 bits/weight + ~0).
//
// Both formats are packed offline in *fragment-native* order: a warp's loads for one tile are one
// contiguous run, and every lane gets exactly the A-fragment elements it feeds to mma.sync, so
// dequantisation happens in registers with no shared-memory staging of weights.
//
// The question: does GB10 keep streaming at ~90% of bandwidth when R grows (0f), and can it decode
// trellis fast enough that 3 bits are really 1.5x faster than 4.5 bits (0g)?
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

enum Fmt { FP4 = 0, TRELLIS = 1 };
#ifndef TR_NODECODE
#define TR_NODECODE 0  // diagnostic: skip trellis decode, keep loads + mma
#endif

constexpr int WARPS = 8;              // warps per block
constexpr int MTW = 2;                // m16 tiles per warp (B fragments reused across them)
constexpr int ROWS_PER_BLOCK = WARPS * MTW * 16;
constexpr int KT_FP4 = 64;            // k per FP4 tile: one uint4 per lane = 4 k16 steps
constexpr int KT_TR = 256;            // k per trellis tile: 3 uint4 per lane = 128 weights = 16 k16 steps
constexpr uint32_t TR_MUL = 89226354u, TR_ADD = 64248484u;  // 3INST constants

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp4pair_scaled(uint32_t byte, __half2 s) {
  const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&r), s);
  return *reinterpret_cast<uint32_t*>(&h);
}

// 3INST: two states -> two f16 values packed as half2 (value = lo half + hi half of the hash)
// (x & m) ^ c as ONE lop3 with register operands (immediates make the compiler emit two)
__device__ __forceinline__ uint32_t and_xor(uint32_t x, uint32_t m, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(d) : "r"(x), "r"(m), "r"(c));
  return d;
}

__device__ __forceinline__ uint32_t trellis_pair(uint32_t st0, uint32_t st1) {
  uint32_t m = 0x8fff8fffu, c = 0x3b603b60u;
  asm volatile("" : "+r"(m), "+r"(c));  // keep the constants in registers
  const uint32_t x0 = and_xor(st0 * TR_MUL + TR_ADD, m, c);
  const uint32_t x1 = and_xor(st1 * TR_MUL + TR_ADD, m, c);
  const uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
  __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&hi));
  return *reinterpret_cast<uint32_t*>(&v);
}

// state i of a lane's tile: bits [3i-13, 3i+3) of (hist word, w[0..11]); compile-time indices
template <int I>
__device__ __forceinline__ uint32_t tr_state(const uint32_t* w) {
  constexpr int p = 3 * I - 13 + 32, wi = p >> 5, off = p & 31;  // w[-1] lives at index 0
  if constexpr (off <= 16) return (w[wi] >> off) & 0xffffu;      // window inside one word
  else return __funnelshift_r(w[wi], w[wi + 1], off) & 0xffffu;
}

template <int I>
struct TrStep {  // decodes k16 step I/8 of the tile into an A fragment
  static __device__ __forceinline__ void a_frag(const uint32_t* w, uint32_t* a) {
    a[0] = trellis_pair(tr_state<I + 0>(w), tr_state<I + 1>(w));
    a[1] = trellis_pair(tr_state<I + 2>(w), tr_state<I + 3>(w));
    a[2] = trellis_pair(tr_state<I + 4>(w), tr_state<I + 5>(w));
    a[3] = trellis_pair(tr_state<I + 6>(w), tr_state<I + 7>(w));
  }
};

template <int R> struct Cfg {
  static constexpr int NT = (R + 7) / 8;           // n8 tiles
  static constexpr int KC = R <= 32 ? 1024 : 512;  // activation chunk in smem
  static constexpr int LD = KC + 8;                // padded row stride (halves): conflict-free B loads
};

template <int F, int R>
__global__ void __launch_bounds__(WARPS * 32)
gemm_stream(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, const float* __restrict__ rs,
            const __half* __restrict__ x, float* __restrict__ y, int N, int K) {
  using C = Cfg<R>;
  extern __shared__ __half xs[];  // [NT*8][LD]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int mt0 = (blockIdx.x * WARPS + warp) * MTW;  // first m16 tile of this warp
  constexpr int KT = F == FP4 ? KT_FP4 : KT_TR;
  const int ktiles = K / KT;

  float acc[MTW][C::NT][4];
#pragma unroll
  for (int m = 0; m < MTW; m++)
#pragma unroll
    for (int n = 0; n < C::NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;

  uint32_t hist[MTW] = {};  // trellis: last word of the previous tile per m-tile
  uint4 nxt[MTW][3];        // trellis: prefetched words of the next tile

  for (int kc = 0; kc < K; kc += C::KC) {
    __syncthreads();
    for (int i = threadIdx.x; i < C::NT * 8 * (C::KC / 8); i += blockDim.x) {
      const int r = i / (C::KC / 8), c = (i % (C::KC / 8)) * 8;
      uint4 v = r < R ? *reinterpret_cast<const uint4*>(x + (size_t)r * K + kc + c) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(xs + r * C::LD + c) = v;
    }
    __syncthreads();

    for (int kt = kc / KT; kt < (kc + C::KC) / KT; kt++) {
      const int kl = kt * KT - kc;  // tile offset inside the smem chunk
      if constexpr (F == FP4) {
        uint4 wv[MTW]; uint32_t sg[MTW], sg8[MTW];
#pragma unroll
        for (int m = 0; m < MTW; m++) {
          const size_t tile = (size_t)(mt0 + m) * ktiles + kt;
          wv[m] = __ldcs(reinterpret_cast<const uint4*>(w + tile * 512) + lane);
          const uint32_t* sp = reinterpret_cast<const uint32_t*>(s + tile * 64);
          sg[m] = __ldcs(sp + g); sg8[m] = __ldcs(sp + g + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint32_t b[C::NT][2];
#pragma unroll
          for (int n = 0; n < C::NT; n++) {
            const __half* bp = xs + (n * 8 + g) * C::LD + kl + j * 16 + 2 * t;
            b[n][0] = *reinterpret_cast<const uint32_t*>(bp);
            b[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
          }
#pragma unroll
          for (int m = 0; m < MTW; m++) {
            const uint32_t word = (&wv[m].x)[j];
            __nv_fp8_e4m3 e0, e1; e0.__x = (sg[m] >> (8 * j)) & 0xff; e1.__x = (sg8[m] >> (8 * j)) & 0xff;
            const __half2 s0 = __half2half2(__half(float(e0))), s1 = __half2half2(__half(float(e1)));
            uint32_t a[4];
            a[0] = fp4pair_scaled(word & 0xff, s0);
            a[1] = fp4pair_scaled((word >> 8) & 0xff, s1);
            a[2] = fp4pair_scaled((word >> 16) & 0xff, s0);
            a[3] = fp4pair_scaled(word >> 24, s1);
#pragma unroll
            for (int n = 0; n < C::NT; n++) mma16816(acc[m][n], a, b[n][0], b[n][1]);
          }
        }
      } else {
        // software pipelining: the loads for tile kt were issued while tile kt-1 was decoding
        // (nxt), and the loads for kt+1 are issued now, before this tile's long decode burst
        uint32_t wr[MTW][13];
        uint4 cur[MTW][3];
#pragma unroll
        for (int m = 0; m < MTW; m++) {
          const size_t tile = (size_t)(mt0 + m) * ktiles + kt;
          // coalesced: load q of the warp reads 512 contiguous bytes (lane-major), so the lane's
          // three uint4 sit at stride 512 B. (A lane-contiguous 48 B layout wasted ~1/3 of DRAM traffic.)
          const uint4* p = reinterpret_cast<const uint4*>(w + tile * 1536) + lane;
          if (kt == kc / KT) { cur[m][0] = __ldcs(p); cur[m][1] = __ldcs(p + 32); cur[m][2] = __ldcs(p + 64); }
          else { cur[m][0] = nxt[m][0]; cur[m][1] = nxt[m][1]; cur[m][2] = nxt[m][2]; }
          if (kt + 1 < (kc + C::KC) / KT) {
            const uint4* pn = p + 96;  // next tile of the same m-tile row is contiguous
            nxt[m][0] = __ldcs(pn); nxt[m][1] = __ldcs(pn + 32); nxt[m][2] = __ldcs(pn + 64);
          }
        }
#pragma unroll
        for (int m = 0; m < MTW; m++) {
          const uint4 q0 = cur[m][0], q1 = cur[m][1], q2 = cur[m][2];
          wr[m][0] = hist[m];
          wr[m][1] = q0.x; wr[m][2] = q0.y; wr[m][3] = q0.z; wr[m][4] = q0.w;
          wr[m][5] = q1.x; wr[m][6] = q1.y; wr[m][7] = q1.z; wr[m][8] = q1.w;
          wr[m][9] = q2.x; wr[m][10] = q2.y; wr[m][11] = q2.z; wr[m][12] = q2.w;
          hist[m] = q2.w;
        }
#define TR_KSTEP(J)                                                                        \
        {                                                                                  \
          uint32_t b[C::NT][2];                                                            \
          _Pragma("unroll") for (int n = 0; n < C::NT; n++) {                              \
            const __half* bp = xs + (n * 8 + g) * C::LD + kl + (J) * 16 + 2 * t;           \
            b[n][0] = *reinterpret_cast<const uint32_t*>(bp);                              \
            b[n][1] = *reinterpret_cast<const uint32_t*>(bp + 8);                          \
          }                                                                                \
          _Pragma("unroll") for (int m = 0; m < MTW; m++) {                                \
            uint32_t a[4];                                                                 \
            if (TR_NODECODE) { a[0] = wr[m][1 + ((J) % 12)]; a[1] = wr[m][2]; a[2] = wr[m][3]; a[3] = wr[m][12]; } \
            else TrStep<(J) * 8>::a_frag(wr[m], a);                                        \
            _Pragma("unroll") for (int n = 0; n < C::NT; n++) mma16816(acc[m][n], a, b[n][0], b[n][1]); \
          }                                                                                \
        }
        TR_KSTEP(0) TR_KSTEP(1) TR_KSTEP(2) TR_KSTEP(3) TR_KSTEP(4) TR_KSTEP(5) TR_KSTEP(6) TR_KSTEP(7)
        TR_KSTEP(8) TR_KSTEP(9) TR_KSTEP(10) TR_KSTEP(11) TR_KSTEP(12) TR_KSTEP(13) TR_KSTEP(14) TR_KSTEP(15)
#undef TR_KSTEP
      }
    }
  }

  // epilogue: C fragment rows g / g+8, cols (tokens) 2t / 2t+1
#pragma unroll
  for (int m = 0; m < MTW; m++) {
    const int r0 = (mt0 + m) * 16 + g, r1 = r0 + 8;
    const float f0 = F == TRELLIS ? rs[r0] : 1.f, f1 = F == TRELLIS ? rs[r1] : 1.f;
#pragma unroll
    for (int n = 0; n < C::NT; n++) {
      const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < R) { y[(size_t)c0 * N + r0] = acc[m][n][0] * f0; y[(size_t)c0 * N + r1] = acc[m][n][2] * f1; }
      if (c1 < R) { y[(size_t)c1 * N + r0] = acc[m][n][1] * f0; y[(size_t)c1 * N + r1] = acc[m][n][3] * f1; }
    }
  }
}

// ---------------- host: reference decoders for the packed layouts ----------------
static float fp4_host(int c) {
  static const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (c & 8) ? -t[c & 7] : t[c & 7];
}
static float h2f_bits(uint16_t b) { __half_raw r; r.x = b; return __half2float(__half(r)); }
static float trellis_host(uint32_t st) {
  const uint32_t x = ((st * TR_MUL + TR_ADD) & 0x8fff8fffu) ^ 0x3b603b60u;
  return __half2float(__float2half_rn(h2f_bits(x & 0xffff) + h2f_bits(x >> 16)));
}

// weight (row n, k) in FP4 layout
static float w_fp4(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, int K, int n, int k) {
  const int mt = n / 16, rr = n % 16, kt = k / KT_FP4, kk = k % KT_FP4;
  const int j = kk / 16, kin = kk % 16, hi8 = kin >= 8, t = (kin % 8) / 2, odd = kin & 1;
  const int g = rr % 8, rhi = rr >= 8, lane = g * 4 + t, b = rhi + 2 * hi8;
  const size_t tile = (size_t)mt * (K / KT_FP4) + kt;
  const uint8_t byte = w[tile * 512 + lane * 16 + j * 4 + b];
  __nv_fp8_e4m3 e; e.__x = s[tile * 64 + rr * 4 + j];
  const float sc = __half2float(__half(float(e)));
  return __half2float(__float2half_rn(fp4_host(odd ? byte >> 4 : byte & 15) * sc));
}
// whole trellis row-tile stream for one lane: value index -> weight; decode by stream position
static float w_tr(const std::vector<uint8_t>& w, int K, int n, int k) {
  const int mt = n / 16, rr = n % 16, kt = k / KT_TR, kk = k % KT_TR;
  const int j = kk / 16, kin = kk % 16, hi8 = kin >= 8, t = (kin % 8) / 2, odd = kin & 1;
  const int g = rr % 8, rhi = rr >= 8, lane = g * 4 + t, areg = rhi + 2 * hi8;
  const int i = j * 8 + areg * 2 + odd;  // stream index inside the lane's tile
  const size_t tile = (size_t)mt * (K / KT_TR) + kt;
  // lane word idx in the stride-512 coalesced layout; idx -1 = last word of the previous tile (0 at kt = 0)
  auto word = [&](int idx) -> uint32_t {
    if (idx < 0) {
      if (kt == 0) return 0;
      idx = 11;
      return *reinterpret_cast<const uint32_t*>(&w[(tile - 1) * 1536 + (idx / 4) * 512 + lane * 16 + (idx % 4) * 4]);
    }
    return *reinterpret_cast<const uint32_t*>(&w[tile * 1536 + (idx / 4) * 512 + lane * 16 + (idx % 4) * 4]);
  };
  const int p = 3 * i - 13 + 32, wi = p >> 5, off = p & 31;
  const uint64_t both = (uint64_t)word(wi - 1) | (off <= 16 ? 0 : (uint64_t)word(wi) << 32);
  return trellis_host((uint32_t)(both >> off) & 0xffff);
}

template <int F, int R>
static double run(int N, int K, int reps, bool quiet = false) {
  const size_t wbytes = F == FP4 ? (size_t)N * K / 2 : (size_t)N * K * 3 / 8;
  const size_t sbytes = F == FP4 ? (size_t)N * K / 16 : 0;
  std::mt19937 rng(7 + R + 100 * F);
  std::vector<uint8_t> hw(wbytes), hs(sbytes);
  for (auto& b : hw) b = rng() & 0xff;
  for (auto& b : hs) { __nv_fp8_e4m3 f(0.25f + (rng() % 1000) / 1000.f); b = f.__x; }
  std::vector<float> hrs(N); for (auto& v : hrs) v = 0.5f + (rng() % 1000) / 1000.f;
  std::vector<__half> hx((size_t)R * K);
  for (auto& v : hx) v = __float2half((int)(rng() % 2001) / 1000.f - 1.f);

  uint8_t *dw, *ds = nullptr; float *drs, *dy; __half* dx;
  CK(cudaMalloc(&dw, wbytes)); if (sbytes) CK(cudaMalloc(&ds, sbytes));
  CK(cudaMalloc(&drs, N * 4)); CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMalloc(&dy, (size_t)R * N * 4));
  CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
  if (sbytes) CK(cudaMemcpy(ds, hs.data(), sbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(drs, hrs.data(), N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

  using C = Cfg<R>;
  const size_t smem = (size_t)C::NT * 8 * C::LD * 2;
  CK(cudaFuncSetAttribute(gemm_stream<F, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  dim3 grid(N / ROWS_PER_BLOCK), block(WARPS * 32);
  gemm_stream<F, R><<<grid, block, smem>>>(dw, ds, drs, dx, dy, N, K);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());

  std::vector<float> hy((size_t)R * N);
  CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
  double maxrel = 0;
  for (int tcase = 0; tcase < 24; tcase++) {
    const int n = (int)(rng() % N), r = (int)(rng() % R);
    double ref = 0, mag = 0;
    for (int k = 0; k < K; k++) {
      const float wv = F == FP4 ? w_fp4(hw, hs, K, n, k) : w_tr(hw, K, n, k);
      const double p = (double)wv * __half2float(hx[(size_t)r * K + k]);
      ref += p; mag += fabs(p);
    }
    if (F == TRELLIS) { ref *= hrs[n]; mag *= hrs[n]; }
    maxrel = fmax(maxrel, fabs(ref - hy[(size_t)r * N + n]) / (mag + 1e-9));
  }

  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  float best = 1e30f;
  for (int i = 0; i < reps; i++) {
    CK(cudaEventRecord(a));
    gemm_stream<F, R><<<grid, block, smem>>>(dw, ds, drs, dx, dy, N, K);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = fminf(best, ms);
  }
  const double gbs = (wbytes + sbytes) / (best * 1e-3) / 1e9;
  const double gw = (double)N * K / (best * 1e-3) / 1e9;
  if (!quiet)
    printf("%-7s R=%2d N=%6d K=%5d  %7.3f ms  %6.1f GB/s (%3.0f%% of 273)  %6.0f Gweights/s  maxrel=%.1e %s\n",
           F == FP4 ? "FP4" : "TRELL3", R, N, K, best, gbs, 100 * gbs / 273, gw, maxrel,
           maxrel < 2e-3 ? "OK" : "MISMATCH");
  CK(cudaFree(dw)); if (ds) CK(cudaFree(ds)); CK(cudaFree(drs)); CK(cudaFree(dx)); CK(cudaFree(dy));
  return best;
}

int main() {
  // Same logical matrix for both formats: 153,600 x 4,096 = 629M weights (FP4: 300 MiB + scales).
  const int K = 4096, N = 153600, reps = 20;
  static_assert(153600 % ROWS_PER_BLOCK == 0, "N must tile");
  printf("--- 0f: FP4 on tensor cores ---\n");
  double f1 = run<FP4, 1>(N, K, reps), f8 = run<FP4, 8>(N, K, reps), f16 = run<FP4, 16>(N, K, reps);
  double f32 = run<FP4, 32>(N, K, reps), f64 = run<FP4, 64>(N, K, reps);
  printf("--- 0g: 3-bit trellis on tensor cores ---\n");
  double t1 = run<TRELLIS, 1>(N, K, reps), t8 = run<TRELLIS, 8>(N, K, reps), t16 = run<TRELLIS, 16>(N, K, reps);
  double t32 = run<TRELLIS, 32>(N, K, reps), t64 = run<TRELLIS, 64>(N, K, reps);
  printf("--- speedup trellis-3 vs FP4 (same matrix; ideal = 4.5/3.0 = 1.50x) ---\n");
  printf("R=1 %.2fx  R=8 %.2fx  R=16 %.2fx  R=32 %.2fx  R=64 %.2fx\n", f1 / t1, f8 / t8, f16 / t16, f32 / t32, f64 / t64);
  return 0;
}
