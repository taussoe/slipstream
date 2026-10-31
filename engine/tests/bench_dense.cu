// Dense FP4 decode GEMMs in isolation (GLM-5.3 TP2 shapes, K 4096): fp4_gemm_dense<R> per row count, R = 32 as one
// direct pass vs two 16-row passes. Weights rotate over > L2 so every call streams from DRAM. Prints us / call and GB/s.
//   bench_dense [iters=50]
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"

using namespace ve;

constexpr int K = 4096;
static const int NS[] = {12576, 4096, 12288, 6144, 2336};

template <int R>
static void launch(const Fp4Matrix& m, const __half* x, float* y, cudaStream_t st) {
  fp4_gemm_dense<R><<<m.n / 16, FP4_THREADS, fp4_smem<R>(), st>>>(m, x, y);
}
template <int R>
static void launch2(const Fp4Matrix& m, const __half* x, float* y, cudaStream_t st) {   // two 16-row passes
  launch<16>(m, x, y, st);
  launch<R - 16>(m, x + (size_t)16 * m.k, y + (size_t)16 * m.n, st);
}

template <int R, int MT>
static void launch_st(const Fp4Matrix& m, const __half* x, float* y, cudaStream_t st) {
  fp4_gemm_dense_st<R, MT><<<(m.n / 16 + MT - 1) / MT, 128 * MT, fp4_st_smem<R, MT>(), st>>>(m, x, y);
}

// MT > 0: the staged kernel with MT m-tiles per block; TWO: two 16-row passes of the direct kernel
template <int R, bool TWO, int MT = 0>
static void run(const std::vector<std::vector<Fp4Matrix>>& mats, const __half* x, float* y, int iters) {
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<R>()));
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<16>()));
  if constexpr (MT > 0)
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<R, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_st_smem<R, MT>()));
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  if (MT) std::printf("R %2d st%d  :", R, MT); else std::printf("R %2d %s:", R, TWO ? "2x16 " : "1 pass");
  double tot_us = 0, tot_b = 0;
  for (size_t si = 0; si < mats.size(); si++) {
    const auto& v = mats[si];
    for (int w = 0; w < 3; w++)
      for (auto& m : v) { if constexpr (MT > 0) launch_st<R, MT>(m, x, y, 0); else if constexpr (TWO) launch2<R>(m, x, y, 0); else launch<R>(m, x, y, 0); }
    cudaEventRecord(a);
    for (int it = 0; it < iters; it++)
      for (auto& m : v) { if constexpr (MT > 0) launch_st<R, MT>(m, x, y, 0); else if constexpr (TWO) launch2<R>(m, x, y, 0); else launch<R>(m, x, y, 0); }
    cudaEventRecord(b);
    VE_CUDA(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b);
    const double us = ms * 1e3 / (iters * v.size()), bytes = (double)v[0].n * K * (0.5 + 1.0 / 16);
    std::printf("  N%-5d %6.1f us %5.0f GB/s", v[0].n, us, bytes / us * 1e-3);
    tot_us += us; tot_b += bytes;
  }
  std::printf("  | all %.0f GB/s\n", tot_b / tot_us * 1e-3);
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
  std::vector<std::vector<Fp4Matrix>> mats;
  for (int n : NS) {
    const size_t wb = (size_t)n * K / 2, sb = (size_t)n * K / 16;
    const int copies = (int)std::max<size_t>(2, (size_t)256 * 1024 * 1024 / wb + 1);   // > L2 per shape
    std::vector<Fp4Matrix> v;
    for (int c = 0; c < copies; c++) {
      uint8_t* p;
      VE_CUDA(cudaMalloc(&p, wb + sb));
      VE_CUDA(cudaMemset(p, 0x11, wb));
      VE_CUDA(cudaMemset(p + wb, 0x38, sb));
      v.push_back(Fp4Matrix{p, p + wb, 1.f, n, K});
    }
    mats.push_back(v);
  }
  __half* x; float* y;
  VE_CUDA(cudaMalloc(&x, (size_t)32 * K * 2)); VE_CUDA(cudaMemset(x, 0, (size_t)32 * K * 2));
  VE_CUDA(cudaMalloc(&y, (size_t)32 * 16384 * 4));
  // bit-identity: staged kernel vs fp4_gemm_dense<16> (rows 0..15) and <R - 16> (rows 16..) on random data
  {
    const int n = 2336, kk = 4096;
    std::vector<uint8_t> h((size_t)n * kk / 2 + (size_t)n * kk / 16);
    std::vector<__half> hx((size_t)32 * kk);
    unsigned st = 1;
    auto rnd = [&] { st = st * 1664525u + 1013904223u; return st >> 8; };
    for (size_t i = 0; i < (size_t)n * kk / 2; i++) h[i] = (uint8_t)rnd();
    for (size_t i = (size_t)n * kk / 2; i < h.size(); i++) h[i] = (uint8_t)(0x30 + rnd() % 12);   // e4m3 scales ~0.5..2
    for (auto& v : hx) v = __float2half(((int)(rnd() % 2001) - 1000) * 1e-3f);
    uint8_t* d; __half* dx; float *y1, *y2;
    VE_CUDA(cudaMalloc(&d, h.size())); VE_CUDA(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    VE_CUDA(cudaMalloc(&dx, hx.size() * 2)); VE_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMalloc(&y1, (size_t)32 * n * 4)); VE_CUDA(cudaMalloc(&y2, (size_t)32 * n * 4));
    const Fp4Matrix m{d, d + (size_t)n * kk / 2, 0.5f, n, kk};
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<16>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<8>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_st_smem<32, 2>()));
    VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<20, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_st_smem<20, 4>()));
    auto cmp = [&](const char* what, int R) {
      std::vector<float> a((size_t)R * n), b((size_t)R * n);
      VE_CUDA(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < a.size(); i++) bad += a[i] != b[i];
      std::printf("identity %s: %zu of %zu differ\n", what, bad, a.size());
    };
    launch<16>(m, dx, y1, 0); launch<16>(m, dx + 16 * kk, y1 + 16 * n, 0); launch_st<32, 2>(m, dx, y2, 0);
    VE_CUDA(cudaDeviceSynchronize()); cmp("st<32,2> vs 2 x dense<16>", 32);
    launch<16>(m, dx, y1, 0); launch<4>(m, dx + 16 * kk, y1 + 16 * n, 0); launch_st<20, 4>(m, dx, y2, 0);
    VE_CUDA(cudaDeviceSynchronize()); cmp("st<20,4> vs dense<16> + dense<4>", 20);
    launch<8>(m, dx, y1, 0); launch<8>(m, dx + 8 * kk, y1 + 8 * n, 0); launch<8>(m, dx + 16 * kk, y1 + 16 * n, 0); launch<8>(m, dx + 24 * kk, y1 + 24 * n, 0);
    launch_st<32, 2>(m, dx, y2, 0);
    VE_CUDA(cudaDeviceSynchronize()); cmp("st<32,2> vs 4 x dense<8>", 32);
  }
  run<1, false>(mats, x, y, iters);
  run<8, false>(mats, x, y, iters);
  run<16, false>(mats, x, y, iters);
  run<24, true>(mats, x, y, iters);
  run<32, true>(mats, x, y, iters);
  run<16, false, 2>(mats, x, y, iters);
  run<24, false, 2>(mats, x, y, iters);
  run<32, false, 2>(mats, x, y, iters);
  run<16, false, 4>(mats, x, y, iters);
  run<24, false, 4>(mats, x, y, iters);
  run<32, false, 4>(mats, x, y, iters);
  VE_CUDA(cudaDeviceSynchronize());
  return 0;
}
