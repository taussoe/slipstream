// Latency of GPU reads of a 16 KB message in pinned host memory (the all-reduce receive slot) right after the CPU
// wrote it, vs device memory: 32 blocks x 128 threads, one float each (hc_post_mix's access pattern).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include "core/check.h"

__global__ void rd(const float* __restrict__ p, float* out, int mode) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  float v = mode ? __ldcg(p + i) : p[i];
  out[i] = v;
}

int main() {
  const size_t n = 4096;
  float *h, *hd, *d, *out;
  VE_CUDA(cudaHostAlloc(&h, n * 4, cudaHostAllocMapped));
  VE_CUDA(cudaHostGetDevicePointer(&hd, h, 0));
  VE_CUDA(cudaMalloc(&d, n * 4));
  VE_CUDA(cudaMalloc(&out, n * 4));
  cudaEvent_t a, b;
  VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  auto run = [&](const float* p, bool cpu_write, int mode, const char* name) {
    float best = 1e9, sum = 0;
    for (int it = 0; it < 200; it++) {
      if (cpu_write) for (size_t i = 0; i < n; i++) h[i] = (float)(i + it);
      VE_CUDA(cudaEventRecord(a));
      rd<<<32, 128>>>(p, out, mode);
      VE_CUDA(cudaEventRecord(b));
      VE_CUDA(cudaEventSynchronize(b));
      float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b));
      best = std::min(best, ms); sum += ms;
    }
    printf("%-36s best %6.2f us  mean %6.2f us\n", name, best * 1e3, sum / 200 * 1e3);
  };
  run(d, false, 0, "device memory");
  run(hd, false, 0, "pinned, not rewritten");
  run(hd, true, 0, "pinned, CPU rewrote (ld)");
  run(hd, true, 1, "pinned, CPU rewrote (ldcg)");
  return 0;
}
