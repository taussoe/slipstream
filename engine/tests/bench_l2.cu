// How much faster is a decode GEMM (R = 1) when its weights are already in L2? Measures fp4_gemm_dense<1> with
// cold weights (a 64 MB read in between evicts L2) vs warm weights (the same GEMM just ran), for the per-rank
// TP2 shapes of one layer. Motivates staging the next layer's weights into L2 during latency-bound phases.
//   bench_l2
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"

using namespace ve;

__global__ void flush(const uint4* p, size_t n, uint4* sink) {
  uint4 acc{};
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = p[i]; acc.x ^= v.x; acc.y ^= v.y;
  }
  if (acc.x == 0x12345678u) sink[0] = acc;
}

static void run(const char* name, int N, int K) {
  std::mt19937 rng(N + K);
  std::vector<uint8_t> w((size_t)N * K / 2), s((size_t)N * K / 16);
  for (auto& b : w) b = rng() & 0xff;
  for (auto& b : s) { __nv_fp8_e4m3 f(0.5f + (rng() % 100) / 200.f); b = f.__x; }
  uint8_t *dw, *ds; __half* dx; float* dy; uint4 *fl, *sink;
  const size_t FL = 64ull << 20;
  VE_CUDA(cudaMalloc(&dw, w.size())); VE_CUDA(cudaMalloc(&ds, s.size()));
  VE_CUDA(cudaMalloc(&dx, K * 2)); VE_CUDA(cudaMalloc(&dy, N * 4));
  VE_CUDA(cudaMalloc(&fl, FL)); VE_CUDA(cudaMalloc(&sink, 16)); VE_CUDA(cudaMemset(fl, 1, FL));
  VE_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemset(dx, 0, K * 2));
  Fp4Matrix m{dw, ds, 1.f, N, K};
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4_smem<1>()));
  cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  float cold = 1e9f, warm = 1e9f;
  for (int it = 0; it < 20; it++) {
    flush<<<192, 256>>>(fl, FL / 16, sink);
    VE_CUDA(cudaEventRecord(a));
    fp4_gemm_dense<1><<<N / 16, FP4_THREADS, fp4_smem<1>()>>>(m, dx, dy);
    VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
    float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b)); cold = fminf(cold, ms);
    VE_CUDA(cudaEventRecord(a));
    fp4_gemm_dense<1><<<N / 16, FP4_THREADS, fp4_smem<1>()>>>(m, dx, dy);
    VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
    VE_CUDA(cudaEventElapsedTime(&ms, a, b)); warm = fminf(warm, ms);
  }
  const double mb = (w.size() + s.size()) / 1e6;
  std::printf("%-22s %6.2f MB  cold %7.1f us (%5.0f GB/s)  warm %7.1f us (%5.0f GB/s)\n", name, mb, cold * 1e3,
              mb / cold, warm * 1e3, mb / warm);
  cudaFree(dw); cudaFree(ds); cudaFree(dx); cudaFree(dy); cudaFree(fl); cudaFree(sink);
}

int main() {
  run("GDN in_proj_all (tp2)", 8240, 2560);
  run("GDN out_proj (tp2)", 2560, 3072);
  run("GR down_inject", 336, 10240);
  run("GR up", 10240, 320);
  run("q_proj (tp2)", 6144, 2560);
  return 0;
}
