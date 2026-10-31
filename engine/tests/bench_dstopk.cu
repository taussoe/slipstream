// ds::topk_rows vs ds::topk_rows16 (the indexer's per-row top-k) at DeepSeek-V4.1-Flash shapes: us per launch, and
// whether the two pick the same indices (bf16 values, many ties).   bench_dstopk
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/dsv41_ops.cuh"

using namespace ve;

static void run(int R, int n, int k, int ld, float sd) {
  std::mt19937 rng(n + R);
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> x((size_t)R * ld);
  for (size_t i = 0; i < x.size(); i++) {
    const float v = sd < 0 ? (float)(int)(rng() % 5) - 2.f : __bfloat162float(__float2bfloat16(nd(rng)));   // sd < 0: 5 values
    x[i] = (i % 97 == 5) ? -INFINITY : (i % 1009 == 7) ? INFINITY : v;
  }
  float* dx; int *o1, *o2, *nn;
  VE_CUDA(cudaMalloc(&dx, x.size() * 4)); VE_CUDA(cudaMalloc(&o1, (size_t)R * k * 4)); VE_CUDA(cudaMalloc(&o2, (size_t)R * k * 4));
  VE_CUDA(cudaMalloc(&nn, 4));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(nn, &n, 4, cudaMemcpyHostToDevice));
  auto f1 = [&] { ds::topk_rows<<<R, 1024>>>(dx, 0, ld, k, o1, nn); };
  auto f2 = [&] { ds::topk_rows16<<<R, 1024>>>(dx, 0, ld, k, o2, nn); };
  auto time = [&](auto f) {
    f(); VE_CUDA(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int it = 50;
    cudaEventRecord(a);
    for (int i = 0; i < it; i++) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms * 1000 / it;
  };
  const float t1 = time(f1), t2 = time(f2);
  std::vector<int> h1((size_t)R * k), h2((size_t)R * k);
  VE_CUDA(cudaMemcpy(h1.data(), o1, h1.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(h2.data(), o2, h2.size() * 4, cudaMemcpyDeviceToHost));
  std::printf("R %4d  n %7d  k %4d  sd %5.2f: %8.1f -> %8.1f us  %s\n", R, n, k, sd, t1, t2, h1 == h2 ? "same" : "DIFFERENT");
  cudaFree(dx); cudaFree(o1); cudaFree(o2); cudaFree(nn);
}

int main() {
  for (float sd : {3.f, 0.01f, -1.f})
    for (int R : {1, 6})
      for (int n : {300, 16384, 65536, 145000, 290000}) run(R, n, ds::ITOPK, n, sd);
  for (int R : {1, 6}) run(R, 36250, ds::CTOPK, 36250, 3.f);
  run(256, 145000, ds::ITOPK, 145000, 3.f);
  return 0;
}
