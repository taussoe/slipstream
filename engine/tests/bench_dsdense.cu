// DeepSeek-V4.1-Flash decode dense EXL3 GEMVs in isolation (research/21): exl3::gemv on the TP2 dense shapes (4-bit, K
// split over gridDim.z as Dsv41::dgemv), random trellis words, a different copy of the weights per iteration (> L2).
// Prints us and GB/s per (shape, NTB, U, kparts).
//   bench_dsdense [R=4] [iters=200]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/ops.cuh"

using namespace ve;

struct Shape { const char* name; int K, N, ns; };

template <int R, int NTB, int U>
static void bench(const Shape& s, int kparts, int iters, uint32_t* tr, size_t copies, float* su, __half* xh, float* z,
                  int* slots, int* nsd) {
  const size_t words = (size_t)s.ns * (s.K / 16) * (s.N / 16) * 32;
  std::vector<exl3::Mat> hm((size_t)copies * s.ns);
  for (size_t c = 0; c < copies; c++)
    for (int j = 0; j < s.ns; j++) hm[c * s.ns + j] = {tr + c * words + (size_t)j * words / s.ns, su, su, 4};
  exl3::Mat* dm;
  VE_CUDA(cudaMalloc(&dm, hm.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(dm, hm.data(), hm.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(nsd, &s.ns, 4, cudaMemcpyHostToDevice));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  const dim3 grid(s.N / 16 / NTB, s.ns, kparts);
  for (int it = 0; it < 5; it++)
    exl3::gemv<R, NTB, U, false, true><<<grid, exl3::KW * 32>>>(dm + (it % copies) * s.ns, nullptr, slots, nsd, -1, xh, z, s.K, s.N, nullptr);
  cudaEventRecord(e0);
  for (int it = 0; it < iters; it++)
    exl3::gemv<R, NTB, U, false, true><<<grid, exl3::KW * 32>>>(dm + (it % copies) * s.ns, nullptr, slots, nsd, -1, xh, z, s.K, s.N, nullptr);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  VE_CUDA(cudaGetLastError());
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  const double us = 1000.0 * ms / iters, bytes = (double)s.ns * s.K * s.N / 2;
  std::printf("%-6s K %5d N %5d ns %d  NTB %d U %d kp %d: %6.1f us %6.1f GB/s\n", s.name, s.K, s.N, s.ns, NTB, U, kparts, us,
              bytes / us / 1e3);
  cudaFree(dm);
}

int main(int argc, char** argv) {
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  const Shape shapes[] = {{"wq_a", 5120, 1280, 1}, {"wq_b", 1280, 16384, 1}, {"wkv", 5120, 512, 1},
                          {"iwq_b", 1280, 4096, 1}, {"wo_a", 4096, 1024, 4}, {"wo_b", 4096, 5120, 1}};
  size_t maxw = 0;
  for (auto& s : shapes) maxw = std::max(maxw, (size_t)s.ns * (s.K / 16) * (s.N / 16) * 32);
  const size_t copies = 16;
  uint32_t* tr;
  VE_CUDA(cudaMalloc(&tr, copies * maxw * 4));
  {
    std::mt19937 rng(1);
    std::vector<uint32_t> h(1 << 24);
    for (auto& v : h) v = rng();
    for (size_t o = 0; o < copies * maxw; o += h.size())
      VE_CUDA(cudaMemcpy(tr + o, h.data(), std::min(h.size(), copies * maxw - o) * 4, cudaMemcpyHostToDevice));
  }
  float *su, *z;
  __half* xh;
  int *slots, *nsd;
  VE_CUDA(cudaMalloc(&su, 16384 * 4));
  VE_CUDA(cudaMemset(su, 0, 16384 * 4));
  VE_CUDA(cudaMalloc(&xh, (size_t)4 * 16 * 16384 * 2));
  VE_CUDA(cudaMemset(xh, 0, (size_t)4 * 16 * 16384 * 2));
  VE_CUDA(cudaMalloc(&z, (size_t)8 * 4 * 16 * 16384 * 4));
  VE_CUDA(cudaMalloc(&slots, 64)); VE_CUDA(cudaMalloc(&nsd, 4));
  const int hs[16] = {0, 1, 2, 3};
  VE_CUDA(cudaMemcpy(slots, hs, 64, cudaMemcpyHostToDevice));
  {   // the router gate (bf16 [384][5120]), a copy per iteration
    __nv_bfloat16* w = reinterpret_cast<__nv_bfloat16*>(tr);
    const size_t per = (size_t)384 * 5120;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int rr : {1, 4, 6, 16}) {
      for (int it = 0; it < 5; it++) ops::bf16_gemv<4><<<48, 256>>>(w + (it % 16) * per, xh, z, 384, 5120);
      cudaEventRecord(e0);
      for (int it = 0; it < iters; it++) {
        const __nv_bfloat16* wi = w + (it % 16) * per;
        if (rr == 1) ops::bf16_gemv<1><<<48, 256>>>(wi, xh, z, 384, 5120);
        if (rr == 4) ops::bf16_gemv<4><<<48, 256>>>(wi, xh, z, 384, 5120);
        if (rr == 6) ops::bf16_gemv<6><<<48, 256>>>(wi, xh, z, 384, 5120);
        if (rr == 16) ops::bf16_gemv<16><<<48, 256>>>(wi, xh, z, 384, 5120);
      }
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      std::printf("router bf16_gemv R %2d: %.1f us %.1f GB/s\n", rr, 1000 * ms / iters, per * 2 / (1000.0 * ms / iters) / 1e3);
    }
    if (argc > 1 && argv[1][0] == 'g') return 0;
  }
  constexpr int R = 4;
  for (auto& s : shapes) {
    for (int kp : {1, 2, 3, 4, 6, 8}) {
      if ((s.K / 16) / kp < 8) continue;
      if (s.N >= 64) bench<R, 4, 2>(s, kp, iters, tr, copies, su, xh, z, slots, nsd);
      bench<R, 2, 4>(s, kp, iters, tr, copies, su, xh, z, slots, nsd);
      bench<R, 1, 8>(s, kp, iters, tr, copies, su, xh, z, slots, nsd);
    }
  }
  return 0;
}
