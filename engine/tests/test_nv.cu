// Native-layout expert kernels: the grouped prefill accumulation (accumulate_wide_grouped<.., NV>) must equal the
// decode accumulation (accumulate_direct_nv) bit for bit on the same bytes.   usage: test_nv
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/moe_grouped.cuh"

using namespace ve;

template <typename T> T* up(const std::vector<T>& v) {
  T* d; VE_CUDA(cudaMalloc(&d, v.size() * sizeof(T)));
  VE_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

int main() {
  std::mt19937 rng(7);
  bool all = true;
  for (int K : {640, 2560}) {
    const int N = WIDE_ROWS * 2, R = 3;
    std::vector<uint8_t> w((size_t)N * K / 2), s((size_t)N * K / 16);
    for (auto& b : w) b = rng() & 0xff;
    for (auto& b : s) b = 0x30 + rng() % 16;
    std::vector<__half> x((size_t)R * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = __float2half(nd(rng));
    Fp4Matrix W; W.w = up(w); W.s = up(s); W.scale2 = 0.5f; W.n = N; W.k = K;
    Fp4Matrix* dW = up(std::vector<Fp4Matrix>{W});
    __half* dx = up(x);
    // decode: R rows, one slot (expert 0, weight 1)
    int* slot_expert = up(std::vector<int>{0});
    int* n_slots = up(std::vector<int>{1});
    float* rw = up(std::vector<float>(R, 1.f));
    float *p1, *p2;
    VE_CUDA(cudaMalloc(&p1, (size_t)R * N * 4));
    VE_CUDA(cudaMalloc(&p2, (size_t)R * N * 4));
    fp4_moe_down<R, true><<<dim3(N / 16, 1), FP4_THREADS, fp4_smem<R>()>>>(dW, slot_expert, n_slots, dx, rw, p1);
    // grouped: one group with the R rows as pairs 0..R-1
    int* ng = up(std::vector<int>{1});
    int* ge = up(std::vector<int>{0});
    int* goff = up(std::vector<int>{0});
    int* gcnt = up(std::vector<int>{R});
    int* pl = up(std::vector<int>{0, 1, 2});
    VE_CUDA(cudaFuncSetAttribute(moe::grouped_down_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
    moe::grouped_down_wide<true><<<dim3(N / WIDE_ROWS, 1), WIDE_WARPS * 32, fp4::GW_SMEM>>>(dW, ng, ge, goff, gcnt, pl, dx, K, rw,
                                                                                          p2, -1, nullptr);
    VE_CUDA(cudaDeviceSynchronize());
    std::vector<float> a((size_t)R * N), b((size_t)R * N);
    VE_CUDA(cudaMemcpy(a.data(), p1, a.size() * 4, cudaMemcpyDeviceToHost));
    VE_CUDA(cudaMemcpy(b.data(), p2, b.size() * 4, cudaMemcpyDeviceToHost));
    int diff = 0; double md = 0, mx = 0;
    for (size_t i = 0; i < a.size(); i++) { diff += a[i] != b[i]; md = std::max(md, (double)std::fabs(a[i] - b[i])); mx = std::max(mx, (double)std::fabs(a[i])); }
    printf("K=%d: differing %d / %zu (max |d| %.3g, max |y| %.3g)  y0 %.6f %.6f\n", K, diff, a.size(), md, mx, a[0], b[0]);
    all &= diff == 0;
    {   // gate_up (+SwiGLU): N rows interleaved gate/up -> N/2 outputs per row
      const int inter = N / 2;
      __half *h1, *h2;
      VE_CUDA(cudaMalloc(&h1, (size_t)R * inter * 2));
      VE_CUDA(cudaMalloc(&h2, (size_t)R * inter * 2));
      fp4_moe_gate_up<R, true><<<dim3(N / 16, 1), FP4_THREADS, fp4_smem<R>()>>>(dW, slot_expert, n_slots, dx, h1, inter);
      VE_CUDA(cudaFuncSetAttribute(moe::grouped_gate_up_wide<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
      moe::grouped_gate_up_wide<true><<<dim3(N / WIDE_ROWS, 1), WIDE_WARPS * 32, fp4::GW_SMEM>>>(dW, ng, ge, goff, gcnt, pl, 1,
                                                                                              dx, K, h2, inter, -1);
      VE_CUDA(cudaDeviceSynchronize());
      std::vector<__half> c((size_t)R * inter), d((size_t)R * inter);
      VE_CUDA(cudaMemcpy(c.data(), h1, c.size() * 2, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(d.data(), h2, d.size() * 2, cudaMemcpyDeviceToHost));
      int dd = 0;
      for (size_t i = 0; i < c.size(); i++) dd += memcmp(&c[i], &d[i], 2) != 0;
      printf("K=%d gate_up: differing %d / %zu\n", K, dd, c.size());
      all &= dd == 0;
    }
  }
  printf(all ? "PASS\n" : "FAIL\n");
  return all ? 0 : 1;
}
