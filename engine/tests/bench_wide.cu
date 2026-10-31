// Microbenchmark of the wide prefill GEMM (fp4_gemm_wide): random FP4 weights in the fragment layout,
// random f16 activations; reports time, effective TFLOPS and weight bandwidth for a few shapes.
//   bench_wide [R]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"

using namespace ve;

static void run(int N, int K, int R) {
  std::mt19937 rng(N + K);
  std::vector<uint8_t> w((size_t)N * K / 2), s((size_t)N * K / 16);
  for (auto& b : w) b = rng() & 0xff;
  for (auto& b : s) { __nv_fp8_e4m3 f(0.5f + (rng() % 100) / 200.f); b = f.__x; }
  std::vector<__half> x((size_t)R * K);
  for (auto& v : x) v = __float2half(((int)(rng() % 2001) - 1000) / 1000.f);
  uint8_t *dw, *ds; __half* dx; float* dy;
  VE_CUDA(cudaMalloc(&dw, w.size())); VE_CUDA(cudaMalloc(&ds, s.size()));
  VE_CUDA(cudaMalloc(&dx, x.size() * 2)); VE_CUDA(cudaMalloc(&dy, (size_t)R * N * 4));
  VE_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  Fp4Matrix m{dw, ds, 1.f, N, K};
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  dim3 grid((R + 63) / 64, (N + WIDE_ROWS - 1) / WIDE_ROWS, 1);
  for (int i = 0; i < 3; i++) fp4_gemm_wide<<<grid, WIDE_WARPS * 32, WIDE_SMEM>>>(m, dx, R, dy);
  VE_CUDA(cudaDeviceSynchronize());
  cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  float best = 1e30f;
  for (int i = 0; i < 10; i++) {
    VE_CUDA(cudaEventRecord(a));
    fp4_gemm_wide<<<grid, WIDE_WARPS * 32, WIDE_SMEM>>>(m, dx, R, dy);
    VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
    float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b)); best = fminf(best, ms);
  }
  const double flops = 2.0 * N * K * R;
  std::printf("N=%6d K=%5d R=%5d  %8.3f ms  %6.1f TFLOPS  weights %6.1f GB/s\n", N, K, R, best, flops / best / 1e9,
              (w.size() + s.size()) / (best * 1e-3) / 1e9);
  cudaFree(dw); cudaFree(ds); cudaFree(dx); cudaFree(dy);
}

int main(int argc, char** argv) {
  const int R = argc > 1 ? std::atoi(argv[1]) : 2048;
  run(12288, 2560, R);   // q_proj
  run(16480, 2560, R);   // GDN in_proj_all
  run(2560, 6144, R);    // out / o_proj
  run(10240, 320, R);    // GR up
  return 0;
}
