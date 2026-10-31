// EXL3 4 bpw decode GEMV prototype (research/15-exl3-spec.md): z[R][N] = xh[R][K] * Q[K][N], Q decoded on the
// fly from the trellis (mcg codebook). One block = one 16-column n-tile, 4 warps split K; per 16x16 k-tile a lane loads
// one uint32 of the tile (128 B per warp), takes its neighbour's word with a shuffle, forms its 8 16-bit states and
// decodes them straight into the B fragments of two mma.m16n8k16 (the tile is stored in that fragment order); the R
// token rows (<= 16) are the A operand. Checks against a CPU reference and reports the trellis bandwidth.
//   test_exl3 [K=4096] [N=4096]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/check.h"

constexpr int KW = 4;     // warps per block (split K)
constexpr int NBUF = 96;  // copies of the trellis cycled through in timing (> L2)

// ---- host reference (spec 4.2 / 4.3 / 4.1) ----
static uint16_t h_state(const uint32_t* w32, int p) {   // 4 bpw: ring of 1024 bits, window ending at (p+1)*4
  uint32_t s = 0;
  for (int g = (p + 1) * 4 - 16; g < (p + 1) * 4; g++) {
    const int gg = (g + 1024) % 1024;
    s = (s << 1) | ((w32[gg >> 5] >> (31 - (gg & 31))) & 1);
  }
  return (uint16_t)s;
}
static float h_mcg(uint16_t st) {
  uint32_t x = (uint32_t)st * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFF)), hi = __ushort_as_half((unsigned short)(x >> 16));
  return __half2float(__float2half(__half2float(lo) + __half2float(hi)));
}

// ---- device decode ----
__device__ __forceinline__ uint32_t mcg2(uint32_t s0, uint32_t s1) {   // two states -> half2 (s0 low, s1 high)
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
  x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
  // value = lo + hi of each: pack the two lows and the two highs into half2 and add once
  const uint32_t lows = __byte_perm(x0, x1, 0x5410), highs = __byte_perm(x0, x1, 0x7632);
  const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&lows), *reinterpret_cast<const __half2*>(&highs));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// trellis: [K/16][N/16][32] uint32 (one tile = 32 words); xh [R][K] f16 (R <= 16; rows >= R read row 0); z [R][N] fp32
template <int R, int U>
__global__ void __launch_bounds__(KW * 32) exl3_gemv(const uint32_t* __restrict__ trellis, const __half* __restrict__ xh,
                                                     float* __restrict__ z, int K, int N) {
  const int nt = blockIdx.x, NT = N / 16, KT = K / 16;
  trellis += (size_t)blockIdx.y * KT * NT * 32;   // expert blockIdx.y (MoE: one launch over the expert union)
  z += (size_t)blockIdx.y * 16 * N;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const __half* xr0 = xh + (size_t)(g < R ? g : 0) * K;          // A rows g and g+8
  const __half* xr1 = xh + (size_t)(g + 8 < R ? g + 8 : 0) * K;
  float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};              // left / right 8 columns of the n-tile
  for (int base = w; base < KT; base += KW * U) {
    uint32_t word[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KW;
      word[i] = kt < KT ? __ldcs(trellis + ((size_t)kt * NT + nt) * 32 + lane) : 0u;
    }
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KW;
      if (kt >= KT) break;
      const uint32_t prev = __shfl_sync(0xffffffffu, word[i], (lane + 31) & 31);
      const unsigned long long v = ((unsigned long long)prev << 32) | word[i];
      uint32_t st[8];
#pragma unroll
      for (int j = 0; j < 8; j++) st[j] = (uint32_t)(v >> (28 - 4 * j)) & 0xFFFFu;
      const uint32_t bl0 = mcg2(st[0], st[1]), bl1 = mcg2(st[2], st[3]);   // left mma: rows 2t,2t+1 / 2t+8,2t+9
      const uint32_t br0 = mcg2(st[4], st[5]), br1 = mcg2(st[6], st[7]);   // right mma
      const int k0 = kt * 16 + 2 * t;
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(xr0 + k0);
      a[1] = *reinterpret_cast<const uint32_t*>(xr1 + k0);
      a[2] = *reinterpret_cast<const uint32_t*>(xr0 + k0 + 8);
      a[3] = *reinterpret_cast<const uint32_t*>(xr1 + k0 + 8);
      mma16816(c0, a, bl0, bl1);
      mma16816(c1, a, br0, br1);
    }
  }
  __shared__ float red[KW - 1][8][32];
  if (w > 0)
    for (int e = 0; e < 4; e++) { red[w - 1][e][lane] = c0[e]; red[w - 1][4 + e][lane] = c1[e]; }
  __syncthreads();
  if (w > 0) return;
  for (int u = 0; u < KW - 1; u++)
    for (int e = 0; e < 4; e++) { c0[e] += red[u][e][lane]; c1[e] += red[u][4 + e][lane]; }
  // C fragment: c[0..1] = (row g, cols 2t, 2t+1), c[2..3] = (row g+8, same cols)
  const int col = nt * 16 + 2 * t;
  if (g < R) { z[(size_t)g * N + col] = c0[0]; z[(size_t)g * N + col + 1] = c0[1]; z[(size_t)g * N + col + 8] = c1[0]; z[(size_t)g * N + col + 9] = c1[1]; }
  if (g + 8 < R) { z[(size_t)(g + 8) * N + col] = c0[2]; z[(size_t)(g + 8) * N + col + 1] = c0[3]; z[(size_t)(g + 8) * N + col + 8] = c1[2]; z[(size_t)(g + 8) * N + col + 9] = c1[3]; }
}

template <int R>
static void run(const uint32_t* d_tr, const __half* d_x, float* d_z, int K, int N, int E, const std::vector<float>& Q,
                const std::vector<__half>& hx) {
  constexpr int U = 8;
  auto launch = [&](int i) {   // E matrices per launch from the NBUF copies (together > L2: DRAM-bound timing)
    exl3_gemv<R, U><<<dim3(N / 16, E), KW * 32>>>(d_tr + (size_t)((i * E) % (NBUF - E + 1)) * K * N / 8, d_x, d_z, K, N);
  };
  launch(0);
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<float> z((size_t)R * N);
  VE_CUDA(cudaMemcpy(z.data(), d_z, z.size() * 4, cudaMemcpyDeviceToHost));
  double maxrel = 0;
  for (int r = 0; r < R; r++)
    for (int n = 0; n < N; n += 37) {
      double ref = 0, mag = 0;
      for (int k = 0; k < K; k++) { const double p = (double)__half2float(hx[(size_t)r * K + k]) * Q[(size_t)k * N + n]; ref += p; mag += fabs(p); }
      maxrel = std::max(maxrel, fabs(z[(size_t)r * N + n] - ref) / (mag + 1e-9));
    }
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  const int reps = 4 * NBUF;
  cudaEventRecord(a);
  for (int i = 0; i < reps; i++) launch(i);
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  const double us = ms * 1e3 / reps, bytes = (double)K * N / 2 * E;
  std::printf("R %2d: %7.1f us  %6.1f GB/s trellis (%5.1f GB/s fp4-equivalent at 4.5 bpw)  max rel err %.2e\n", R, us,
              bytes / us / 1e3, bytes * 4.5 / 4 / us / 1e3, maxrel);
}

int main(int argc, char** argv) {
  const int K = argc > 1 ? std::atoi(argv[1]) : 4096, N = argc > 2 ? std::atoi(argv[2]) : 4096;
  const int E = argc > 3 ? std::atoi(argv[3]) : 1;   // matrices per launch
  const int KT = K / 16, NT = N / 16;
  std::vector<uint32_t> tr((size_t)KT * NT * 32);
  srand(7);
  for (auto& w : tr) w = ((uint32_t)rand() << 16) ^ (uint32_t)rand();
  // host decode -> Q [K][N]
  std::vector<float> Q((size_t)K * N);
  for (int kt = 0; kt < KT; kt++)
    for (int nt = 0; nt < NT; nt++) {
      const uint32_t* w32 = &tr[((size_t)kt * NT + nt) * 32];
      for (int p = 0; p < 256; p++) {
        const int L = p / 8, j = p % 8, r = 2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1), c = L / 4 + 8 * (j >> 2);
        Q[(size_t)(kt * 16 + r) * N + nt * 16 + c] = h_mcg(h_state(w32, p));
      }
    }
  std::vector<__half> hx((size_t)16 * K);
  for (size_t i = 0; i < hx.size(); i++) hx[i] = __float2half(0.05f * (float)((int)(i * 2654435761u % 2001) - 1000) / 1000.f);
  uint32_t* d_tr; __half* d_x; float* d_z;
  VE_CUDA(cudaMalloc(&d_tr, tr.size() * 4 * NBUF));
  VE_CUDA(cudaMalloc(&d_x, hx.size() * 2));
  VE_CUDA(cudaMalloc(&d_z, (size_t)16 * N * 4 * E));
  for (int b = 0; b < NBUF; b++) VE_CUDA(cudaMemcpy(d_tr + tr.size() * b, tr.data(), tr.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  std::printf("EXL3 4bpw mcg GEMV, K %d N %d x %d matrices per launch (%.1f MB trellis each)\n", K, N, E, (double)K * N / 2 / 1e6);
  run<1>(d_tr, d_x, d_z, K, N, E, Q, hx);
  run<4>(d_tr, d_x, d_z, K, N, E, Q, hx);
  run<8>(d_tr, d_x, d_z, K, N, E, Q, hx);
  run<16>(d_tr, d_x, d_z, K, N, E, Q, hx);
  return 0;
}
