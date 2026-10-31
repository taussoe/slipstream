// EXL3 prefill MoE kernels in isolation, GLM-5.3 TP2 shapes (D 4096, inter 1024 per rank, 288 routed experts + the
// shared one as expert 288 on every row): random weights / routing (top-8 distinct). Times per kernel.
//   bench_x3pf [rows=2048] [iters=5]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/moe_grouped.cuh"

using namespace ve;

constexpr int D = 4096, I = 1024, E = 289, TOPK = 8, K1 = TOPK + 1;

int main(int argc, char** argv) {
  const int R = argc > 1 ? std::atoi(argv[1]) : 2048, iters = argc > 2 ? std::atoi(argv[2]) : 5, np = R * K1;
  std::mt19937 rng(9);
  uint32_t* tb; VE_CUDA(cudaMalloc(&tb, (size_t)3 * I * D / 2 * E));
  float* sb; VE_CUDA(cudaMalloc(&sb, (size_t)(D + I) * 4));
  {
    std::vector<uint32_t> t((size_t)3 * I * D / 8 * E);
    for (auto& w : t) w = rng();
    VE_CUDA(cudaMemcpy(tb, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> s(D + I, 0.01f);
    VE_CUDA(cudaMemcpy(sb, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  }
  std::vector<exl3::Mat> x(3 * E);
  const bool same = argc > 3 && std::atoi(argv[3]) != 0;   // every expert on expert 0's weights (L2-resident: memory check)
  for (int e = 0; e < E; e++) {
    uint32_t* t = tb + (size_t)3 * I * D / 8 * (same ? 0 : e);
    x[e] = {t, sb, sb};
    x[E + e] = {t + (size_t)I * D / 8, sb, sb};
    x[2 * E + e] = {t + (size_t)2 * I * D / 8, sb, sb};
  }
  exl3::Mat* d_x; VE_CUDA(cudaMalloc(&d_x, x.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(d_x, x.data(), x.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  const exl3::Mat *G = d_x, *U = d_x + E, *Dn = d_x + 2 * E;
  std::vector<int> pe(np);
  std::vector<float> pw(np, 0.1f);
  for (int r = 0; r < R; r++) {
    std::vector<int> p(E - 1);
    for (int e = 0; e < E - 1; e++) p[e] = e;
    std::partial_sort(p.begin(), p.begin() + TOPK, p.end(), [&](int, int) { return rng() & 1; });
    std::shuffle(p.begin(), p.end(), rng);
    for (int k = 0; k < TOPK; k++) pe[r * K1 + k] = p[k];
    pe[r * K1 + TOPK] = E - 1;
  }
  int *d_pe, *d_ng, *d_ge, *d_go, *d_gc, *d_pl; float *d_pw, *d_y; __half *d_x16, *d_xh, *d_z, *d_hd, *d_zd;
  VE_CUDA(cudaMalloc(&d_pe, np * 4)); VE_CUDA(cudaMalloc(&d_pw, np * 4));
  VE_CUDA(cudaMemcpy(d_pe, pe.data(), np * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d_pw, pw.data(), np * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&d_ng, 4)); VE_CUDA(cudaMalloc(&d_ge, np * 4)); VE_CUDA(cudaMalloc(&d_go, np * 4));
  VE_CUDA(cudaMalloc(&d_gc, np * 4)); VE_CUDA(cudaMalloc(&d_pl, np * 4));
  VE_CUDA(cudaMalloc(&d_x16, (size_t)R * D * 2)); VE_CUDA(cudaMemset(d_x16, 0, (size_t)R * D * 2));
  VE_CUDA(cudaMalloc(&d_xh, (size_t)np * 2 * D * 2)); VE_CUDA(cudaMemset(d_xh, 0, (size_t)np * 2 * D * 2));
  VE_CUDA(cudaMalloc(&d_z, (size_t)np * 2 * I * 2)); VE_CUDA(cudaMalloc(&d_hd, (size_t)np * I * 2));
  VE_CUDA(cudaMemset(d_hd, 0, (size_t)np * I * 2));
  VE_CUDA(cudaMalloc(&d_zd, (size_t)np * D * 2)); VE_CUDA(cudaMalloc(&d_y, (size_t)R * D * 4));
  const int grows = argc > 4 ? std::atoi(argv[4]) : 64;
  const int max_groups = std::min(np, E + np / grows);
  moe::build_groups<<<1, 1024>>>(d_pe, np, E, d_ng, d_ge, d_go, d_gc, d_pl, grows, -1);
  int ng; VE_CUDA(cudaMemcpy(&ng, d_ng, 4, cudaMemcpyDeviceToHost));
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
    std::printf("%-34s %8.3f ms  %6.1f TFLOPS\n", name, ms, flop / (ms * 1e-3) / 1e12);
    return ms;
  };
  const double f_gu = 2.0 * np * D * 2 * I, f_dn = 2.0 * np * I * D;
  std::printf("rows %d, pairs %d, groups %d\n", R, np, ng);
  time("had_in_pairs", 0, [&] { exl3::had_in_pairs<<<np, 256>>>(G, U, d_pe, K1, -1, d_x16, d_xh, D); });
  if (grows == 64) time("gemm_groups2<64,8,2> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 2><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g2_smem<64>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,2,128> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 2, 128><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g2_smem<64, 128>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,1,128> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 1, 128><<<dim3(2 * I / 16 / 8, max_groups), 256, exl3::g2_smem<64, 128>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,2,64,3> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 2, 64, 3><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g2_smem<64, 64, 3>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,2,64,4> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 2, 64, 4><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g2_smem<64, 64, 4>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,1,64,4> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 1, 64, 4><<<dim3(2 * I / 16 / 8, max_groups), 256, exl3::g2_smem<64, 64, 4>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,8,2,64,4,FULL> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 2, 64, 4, true><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g2_smem<64, 64, 4>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups2<64,4,4,64,3,FULL> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 4, 4, 64, 3, true><<<dim3(2 * I / 16 / 16, max_groups), 128, exl3::g2_smem<64, 64, 3>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
#define G4(RW, NW, NPW, KS, ST, label)                                                                                  \
  if (grows == RW) { const int sm = exl3::g4_smem<RW, NW * NPW, KS, ST>();                                            \
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<RW, NW, NPW, KS, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); \
    time(label " gate_up", f_gu, [&] { exl3::gemm_groups4<RW, NW, NPW, KS, ST><<<dim3(2 * I / 16 / (NW * NPW), max_groups), NW * 32, sm>>>( \
        G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });                                                  \
    time(label " down", f_dn, [&] { exl3::gemm_groups4<RW, NW, NPW, KS, ST><<<dim3(D / 16 / (NW * NPW), max_groups), NW * 32, sm>>>( \
        Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); }); }
  G4(64, 8, 2, 64, 4, "g4<64,8,2,64,4>") G4(64, 8, 2, 32, 6, "g4<64,8,2,32,6>") G4(64, 8, 2, 32, 4, "g4<64,8,2,32,4>")
  G4(64, 8, 2, 32, 5, "g4<64,8,2,32,5>") G4(64, 8, 2, 64, 2, "g4<64,8,2,64,2>") G4(64, 4, 2, 64, 3, "g4<64,4,2,64,3>")
  G4(128, 8, 1, 64, 3, "g4<128,8,1,64,3>") G4(128, 8, 2, 64, 2, "g4<128,8,2,64,2>") G4(128, 4, 2, 64, 3, "g4<128,4,2,64,3>")
  G4(128, 8, 1, 32, 6, "g4<128,8,1,32,6>")
  {   // FP8 variant vs the f16 kernel on random inputs: relative RMS error, speed
    std::vector<__half> hx((size_t)np * 2 * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : hx) v = __float2half(nd(rng));
    VE_CUDA(cudaMemcpy(d_xh, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    uint8_t* d_q; float* d_s; __half* d_z2;
    VE_CUDA(cudaMalloc(&d_q, (size_t)np * 2 * D)); VE_CUDA(cudaMalloc(&d_s, (size_t)np * 2 * 4));
    VE_CUDA(cudaMalloc(&d_z2, (size_t)np * 2 * I * 2));
    time("quant_rows_f8 (gate_up input)", 0, [&] { exl3::quant_rows_f8<<<np * 2, 256>>>(d_xh, D, d_q, d_s); });
    constexpr int sm4 = exl3::g4_smem<64, 16, 64, 4>();
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<64, 8, 2, 64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm4));
    exl3::gemm_groups4<64, 8, 2, 64, 4><<<dim3(2 * I / 16 / 16, max_groups), 256, sm4>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I);
#define G4F8(RW, NW, NPW, KS, ST, label)                                                                                \
    if (grows == RW) { constexpr int sm = exl3::g4f8_smem<RW, NW * NPW, KS, ST>();                                    \
      VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4_f8<RW, NW, NPW, KS, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm)); \
      time(label " gate_up", f_gu, [&] { exl3::gemm_groups4_f8<RW, NW, NPW, KS, ST><<<dim3(2 * I / 16 / (NW * NPW), max_groups), NW * 32, sm>>>( \
          G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_q, d_s, d_z2, D, I); });                                           \
      VE_CUDA(cudaDeviceSynchronize());                                                                               \
      std::vector<__half> a((size_t)np * 2 * I), b(a.size());                                                         \
      VE_CUDA(cudaMemcpy(a.data(), d_z, a.size() * 2, cudaMemcpyDeviceToHost));                                       \
      VE_CUDA(cudaMemcpy(b.data(), d_z2, b.size() * 2, cudaMemcpyDeviceToHost));                                      \
      double se = 0, ss = 0;                                                                                          \
      for (size_t i = 0; i < a.size(); i++) { const double x = __half2float(a[i]), y = __half2float(b[i]); se += (x - y) * (x - y); ss += x * x; } \
      std::printf("  %s vs f16: relative RMS error %.4f\n", label, std::sqrt(se / ss)); }
    G4F8(64, 8, 2, 64, 3, "g4f8<64,8,2,64,3>") G4F8(64, 8, 2, 32, 6, "g4f8<64,8,2,32,6>") G4F8(64, 8, 2, 64, 2, "g4f8<64,8,2,64,2>")
    G4F8(64, 4, 2, 64, 4, "g4f8<64,4,2,64,4>") G4F8(64, 4, 2, 128, 3, "g4f8<64,4,2,128,3>")
    G4F8(64, 8, 2, 64, 4, "g4f8<64,8,2,64,4>") G4F8(64, 8, 2, 128, 3, "g4f8<64,8,2,128,3>") G4F8(64, 4, 4, 64, 4, "g4f8<64,4,4,64,4>")
    G4F8(128, 8, 2, 64, 3, "g4f8<128,8,2,64,3>") G4F8(128, 8, 1, 64, 4, "g4f8<128,8,1,64,4>") G4F8(64, 8, 1, 64, 4, "g4f8<64,8,1,64,4>")
#undef G4F8
    {   // down: K = I, N = D, one matrix
      std::vector<__half> hh((size_t)np * I);
      for (auto& v : hh) v = __float2half(nd(rng));
      VE_CUDA(cudaMemcpy(d_hd, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
      exl3::quant_rows_f8<<<np, 256>>>(d_hd, I, d_q, d_s);
      constexpr int smd = exl3::g4f8_smem<64, 16, 64, 3>();
      VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4_f8<64, 8, 2, 64, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smd));
      exl3::gemm_groups4<64, 8, 2, 64, 4><<<dim3(D / 16 / 16, max_groups), 256, sm4>>>(Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D);
      __half* d_zd2; VE_CUDA(cudaMalloc(&d_zd2, (size_t)np * D * 2));
      time("g4f8<64,8,2,64,3> down", f_dn, [&] { exl3::gemm_groups4_f8<64, 8, 2, 64, 3><<<dim3(D / 16 / 16, max_groups), 256, smd>>>(
          Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_q, d_s, d_zd2, I, D); });
      VE_CUDA(cudaDeviceSynchronize());
      std::vector<__half> a((size_t)np * D), b(a.size());
      VE_CUDA(cudaMemcpy(a.data(), d_zd, a.size() * 2, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(b.data(), d_zd2, b.size() * 2, cudaMemcpyDeviceToHost));
      double se = 0, ss = 0;
      for (size_t i = 0; i < a.size(); i++) { const double x = __half2float(a[i]), y = __half2float(b[i]); se += (x - y) * (x - y); ss += x * x; }
      std::printf("  down f8 vs f16: relative RMS error %.4f\n", std::sqrt(se / ss));
    }
  }
  if (grows == 64) time("gemm_groups2<64,8,1> gate_up", f_gu, [&] {
    exl3::gemm_groups2<64, 8, 1><<<dim3(2 * I / 16 / 8, max_groups), 256, exl3::g2_smem<64>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_xh, d_z, D, I); });
  if (grows == 64) time("gemm_groups_xin<64,8,2> gate_up", f_gu, [&] {
    exl3::gemm_groups_xin<64, 8, 2><<<dim3(2 * I / 16 / 16, max_groups), 256, exl3::g3_smem<64>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, K1, -1, d_x16, d_z, D, I); });
  if (grows == 64) time("gemm_groups_xin<64,4,2> gate_up", f_gu, [&] {
    exl3::gemm_groups_xin<64, 4, 2><<<dim3(2 * I / 16 / 8, max_groups), 128, exl3::g3_smem<64>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, K1, -1, d_x16, d_z, D, I); });
  if (grows == 64) time("gemm_groups_xin<64,8,1> gate_up", f_gu, [&] {
    exl3::gemm_groups_xin<64, 8, 1><<<dim3(2 * I / 16 / 8, max_groups), 256, exl3::g3_smem<64>()>>>(G, U, d_ng, d_ge, d_go, d_gc, d_pl, K1, -1, d_x16, d_z, D, I); });
  time("mid_pairs", 0, [&] { exl3::mid_pairs<<<np, 32 * I / 128>>>(G, U, Dn, d_pe, -1, d_z, d_hd, I, 10.f); });
  if (grows == 64) time("gemm_groups2<64,8,2> down", f_dn, [&] {
    exl3::gemm_groups2<64, 8, 2><<<dim3(D / 16 / 16, max_groups), 256, exl3::g2_smem<64>()>>>(Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); });
  if (grows == 64) time("gemm_groups2<64,8,2,128> down", f_dn, [&] {
    exl3::gemm_groups2<64, 8, 2, 128><<<dim3(D / 16 / 16, max_groups), 256, exl3::g2_smem<64, 128>()>>>(Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); });
  if (grows == 64) time("gemm_groups2<64,4,4> down", f_dn, [&] {
    exl3::gemm_groups2<64, 4, 4><<<dim3(D / 16 / 16, max_groups), 128, exl3::g2_smem<64>()>>>(Dn, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, -1, d_hd, d_zd, I, D); });
  time("post_pairs", 0, [&] { exl3::post_pairs<<<dim3(D / 1024, R), 256>>>(Dn, d_pe, d_pw, -1, d_zd, d_y, D, K1); });
  return 0;
}
