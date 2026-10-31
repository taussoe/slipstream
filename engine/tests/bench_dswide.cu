// fp8::gemm_wide2 (MXFP8 W8A8 prefill GEMM) at DeepSeek-V4.1-Flash TP2 shapes: TFLOPS per (N, K, rows).
//   bench_dswide
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/fp8_gemm.cuh"

using namespace ve;

static void run(const char* name, int N, int K, int R) {
  std::mt19937 rng(N * 7 + K);
  std::vector<uint8_t> w((size_t)N * K), s((size_t)N * K / 32), xq((size_t)R * K), xs((size_t)R * K / 32);
  for (auto& b : w) b = rng() & 0x77;
  for (auto& b : s) b = 120 + rng() % 8;
  for (auto& b : xq) b = rng() & 0x77;
  for (auto& b : xs) b = 120 + rng() % 8;
  uint8_t *dw, *ds, *dx, *dxs; float* y;
  VE_CUDA(cudaMalloc(&dw, w.size())); VE_CUDA(cudaMalloc(&ds, s.size()));
  VE_CUDA(cudaMalloc(&dx, xq.size())); VE_CUDA(cudaMalloc(&dxs, xs.size())); VE_CUDA(cudaMalloc(&y, (size_t)R * N * 4));
  VE_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(dxs, xs.data(), xs.size(), cudaMemcpyHostToDevice));
  Mx8Matrix m{dw, ds, N, K};
  auto f = [&] { fp8::gemm_wide2<<<dim3((R + 127) / 128, (N + fp8::M2 * 16 - 1) / (fp8::M2 * 16)), 256, fp8::SMEM2>>>(m, dx, dxs, R, y); };
  f(); VE_CUDA(cudaDeviceSynchronize());
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  const int it = 20;
  cudaEventRecord(a);
  for (int i = 0; i < it; i++) f();
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b); ms /= it;
  std::printf("%-8s N %5d K %5d R %5d: %7.3f ms %6.1f TFLOPS (%d blocks)\n", name, N, K, R, ms, 2.0 * N * K * R / (ms * 1e-3) / 1e12,
              ((R + 127) / 128) * ((N + 127) / 128));
  cudaFree(dw); cudaFree(ds); cudaFree(dx); cudaFree(dxs); cudaFree(y);
}

int main() {
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM2));
  for (int R : {512, 4096}) {
    run("wq_a", 1280, 5120, R); run("wq_b", 16384, 1280, R); run("wkv", 512, 5120, R); run("idx_q", 4096, 1280, R);
    run("wo_a", 1024, 4096, R); run("wo_b", 5120, 4096, R); run("sh13", 2304, 5120, R); run("sh2", 5120, 1152, R);
  }
  return 0;
}
