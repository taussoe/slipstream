// Phase 0a: achievable GPU streaming read bandwidth on GB10 (the decode roofline).
// Reads a large cudaMalloc buffer with 128-bit loads, grid-stride, and reports the best of N runs.
// Also reports cudaMallocManaged for comparison (research/04: ~165 GB/s vs ~230 GB/s).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    uint4 v = __ldcs(p + i);  // streaming load, don't pollute L2
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) *out = acc;  // keep the loads alive
}

static double bench(const uint4* p, size_t bytes, unsigned* out, int blocks, int threads, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  size_t n = bytes / sizeof(uint4);
  read_kernel<<<blocks, threads>>>(p, n, out);  // warmup
  CK(cudaDeviceSynchronize());
  float best = 1e30f;
  for (int r = 0; r < reps; r++) {
    CK(cudaEventRecord(a));
    read_kernel<<<blocks, threads>>>(p, n, out);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    if (ms < best) best = ms;
  }
  return bytes / (best * 1e-3) / 1e9;
}

int main(int argc, char** argv) {
  size_t gb = argc > 1 ? atoi(argv[1]) : 8;
  size_t bytes = gb << 30;
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  unsigned* out; CK(cudaMalloc(&out, 4));

  uint4* p; CK(cudaMalloc(&p, bytes));
  CK(cudaMemset(p, 1, bytes));
  printf("device SMs=%d buffer=%zu GiB\n", sms, gb);
  double best = 0; int bb = 0, bt = 0;
  for (int bpsm : {2, 4, 8, 16})
    for (int t : {256, 512, 1024}) {
      double g = bench(p, bytes, out, sms * bpsm, t, 10);
      printf("cudaMalloc   blocks/SM=%2d threads=%4d  %7.1f GB/s\n", bpsm, t, g);
      if (g > best) { best = g; bb = bpsm; bt = t; }
    }
  printf("BEST cudaMalloc read: %.1f GB/s (blocks/SM=%d threads=%d) = %.0f%% of 273 GB/s\n",
         best, bb, bt, 100 * best / 273);
  CK(cudaFree(p));

  uint4* m; CK(cudaMallocManaged(&m, bytes));
  CK(cudaMemset(m, 1, bytes));
  CK(cudaDeviceSynchronize());
  double gm = bench(m, bytes, out, sms * bb, bt, 10);
  printf("cudaMallocManaged read: %.1f GB/s\n", gm);
  CK(cudaFree(m));
  return 0;
}
