// EXL3 prefill expert GEMMs in isolation at DeepSeek-V4.1-Flash TP2 shapes (D 5120, inter 1152 per rank, 384 routed
// experts top-6, 3-bit trellis): one matrix per launch (Dsv41::moe), random weights / routing. Built twice: plain and
// with VE_X3_NODECODE (bench_dsx3pf_nd: the trellis decode left out) to split decode from MMA time.
//   bench_dsx3pf [rows=4096] [iters=5]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/moe_grouped.cuh"

using namespace ve;

constexpr int D = 5120, I = 1152, E = 384, TOPK = 6, BITS = 3;

int main(int argc, char** argv) {
  const int R = argc > 1 ? std::atoi(argv[1]) : 4096, iters = argc > 2 ? std::atoi(argv[2]) : 5, np = R * TOPK;
  std::mt19937 rng(9);
  const size_t words = (size_t)I * D / 256 * 8 * BITS;   // one matrix
  uint32_t* tb; VE_CUDA(cudaMalloc(&tb, words * 4 * 2 * E));
  float* sb; VE_CUDA(cudaMalloc(&sb, (size_t)(D + I) * 4));
  {
    std::vector<uint32_t> t(words * 2 * E);
    for (auto& w : t) w = rng();
    VE_CUDA(cudaMemcpy(tb, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> s(D + I, 0.01f);
    VE_CUDA(cudaMemcpy(sb, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  }
  std::vector<exl3::Mat> x(2 * E);
  const bool same = std::getenv("SAME") != nullptr;   // every expert on expert 0's weights (L2-resident): memory check
  for (int e = 0; e < E; e++) {
    x[e] = {tb + words * (2 * (same ? 0 : e)), sb, sb, BITS};
    x[E + e] = {tb + words * (2 * (same ? 0 : e) + 1), sb, sb, BITS};
  }
  exl3::Mat* d_x; VE_CUDA(cudaMalloc(&d_x, x.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(d_x, x.data(), x.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  const exl3::Mat *G = d_x, *Dn = d_x + E;
  // routing with a realistic skew: expert popularity ~ Zipf-like
  std::vector<double> wt(E);
  for (int e = 0; e < E; e++) wt[e] = 1.0 / std::pow(1.0 + e, 0.6);
  std::discrete_distribution<int> de(wt.begin(), wt.end());
  std::vector<int> pe(np);
  for (int r = 0; r < R; r++) {
    std::vector<int> c;
    while ((int)c.size() < TOPK) { const int e = de(rng); if (std::find(c.begin(), c.end(), e) == c.end()) c.push_back(e); }
    for (int k = 0; k < TOPK; k++) pe[r * TOPK + k] = c[k];
  }
  int *d_pe, *d_ng, *d_ge, *d_go, *d_gc, *d_pl; __half *d_xh, *d_z, *d_hd, *d_zd;
  VE_CUDA(cudaMalloc(&d_pe, np * 4));
  VE_CUDA(cudaMemcpy(d_pe, pe.data(), np * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&d_ng, 4)); VE_CUDA(cudaMalloc(&d_ge, (np + E) * 4)); VE_CUDA(cudaMalloc(&d_go, (np + E) * 4));
  VE_CUDA(cudaMalloc(&d_gc, (np + E) * 4)); VE_CUDA(cudaMalloc(&d_pl, np * 4));
  VE_CUDA(cudaMalloc(&d_xh, (size_t)np * D * 2)); VE_CUDA(cudaMemset(d_xh, 0, (size_t)np * D * 2));
  VE_CUDA(cudaMalloc(&d_z, (size_t)np * I * 2)); VE_CUDA(cudaMalloc(&d_hd, (size_t)np * I * 2));
  VE_CUDA(cudaMemset(d_hd, 0, (size_t)np * I * 2));
  VE_CUDA(cudaMalloc(&d_zd, (size_t)np * D * 2));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  auto time = [&](const char* name, double flop, auto&& f) {
    f();
    VE_CUDA(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    ms /= iters;
    std::printf("%-30s %8.3f ms  %6.1f TFLOPS\n", name, ms, flop / (ms * 1e-3) / 1e12);
  };
  const double f1 = 2.0 * np * D * I;
#define G4(RW, NW, NPW, KS, ST)                                                                                        \
  {                                                                                                                    \
    const int mg = std::min(np, E + np / RW);                                                                          \
    moe::build_groups<<<1, 1024>>>(d_pe, np, E, d_ng, d_ge, d_go, d_gc, d_pl, RW, -1);                                 \
    int ng; VE_CUDA(cudaMemcpy(&ng, d_ng, 4, cudaMemcpyDeviceToHost));                                                 \
    const int sm = exl3::g4_smem<RW, NW * NPW, KS, ST>();                                                              \
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<RW, NW, NPW, KS, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); \
    char l[96]; std::snprintf(l, sizeof l, "g4<%d,%d,%d,%d,%d> gate (%d gr)", RW, NW, NPW, KS, ST, ng);              \
    time(l, f1, [&] { exl3::gemm_groups4<RW, NW, NPW, KS, ST><<<dim3(I / 16 / (NW * NPW), mg), NW * 32, sm>>>(       \
        G, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });                                           \
    if ((D / 16) % (NW * NPW) == 0) {                                                                                  \
      std::snprintf(l, sizeof l, "g4<%d,%d,%d,%d,%d> down", RW, NW, NPW, KS, ST);                                    \
      time(l, f1, [&] { exl3::gemm_groups4<RW, NW, NPW, KS, ST><<<dim3(D / 16 / (NW * NPW), mg), NW * 32, sm>>>(     \
          Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); });                                       \
    }                                                                                                                  \
  }
#define G5(RW, NW, NPW, KS, ST)                                                                                        \
  {                                                                                                                    \
    const int mg = std::min(np, E + np / RW);                                                                          \
    moe::build_groups<<<1, 1024>>>(d_pe, np, E, d_ng, d_ge, d_go, d_gc, d_pl, RW, -1);                                 \
    int ng; VE_CUDA(cudaMemcpy(&ng, d_ng, 4, cudaMemcpyDeviceToHost));                                                 \
    const int sm = exl3::g4_smem<RW, NW * NPW, KS, ST>();                                                              \
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups5<RW, NW, NPW, KS, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); \
    char l[96]; std::snprintf(l, sizeof l, "g5<%d,%d,%d,%d,%d> gate (%d gr)", RW, NW, NPW, KS, ST, ng);              \
    time(l, f1, [&] { exl3::gemm_groups5<RW, NW, NPW, KS, ST><<<dim3((I / 16 + NW * NPW - 1) / (NW * NPW), mg), NW * 32, sm>>>(       \
        G, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });                                           \
    {                                                                                  \
      std::snprintf(l, sizeof l, "g5<%d,%d,%d,%d,%d> down", RW, NW, NPW, KS, ST);                                    \
      time(l, f1, [&] { exl3::gemm_groups5<RW, NW, NPW, KS, ST><<<dim3((D / 16 + NW * NPW - 1) / (NW * NPW), mg), NW * 32, sm>>>(     \
          Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); });                                       \
    }                                                                                                                  \
  }
  std::printf("rows %d, pairs %d\n", R, np);
  G5(64, 8, 2, 32, 3) G5(64, 8, 1, 32, 3) G5(64, 8, 1, 32, 2) G5(64, 4, 2, 32, 3) G5(64, 4, 1, 32, 3) G5(128, 8, 1, 32, 3)
  G5(128, 4, 2, 32, 3)
  return 0;
  G4(64, 8, 1, 64, 4) G4(128, 8, 1, 64, 4) G4(128, 8, 2, 64, 3) G4(128, 4, 2, 64, 3) G4(128, 8, 1, 32, 6)
  G4(256, 8, 1, 32, 4) G4(128, 8, 1, 32, 3) G4(128, 8, 1, 64, 2) G4(128, 8, 2, 32, 3) G4(128, 8, 1, 32, 2) G4(128, 8, 2, 32, 2) G4(64, 8, 2, 32, 3)
  return 0;
}
