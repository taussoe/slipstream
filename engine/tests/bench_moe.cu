// Grouped-MoE prefill kernels in isolation (realistic shapes, random weights and routing): W4A4 (a4::gate_up/down)
// and W4A16 native (moe::grouped_*_wide<true>). Rows R (default 4096), top-10 of 512 experts, TP2 expert shapes
// (gate_up 640 x 2560, down 2560 x 320).   bench_moe [R] [inter]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/moe_a4.cuh"
#include "kernels/moe_grouped.cuh"

using namespace ve;

int main(int argc, char** argv) {
  const int R = argc > 1 ? std::atoi(argv[1]) : 4096, INTER = argc > 2 ? std::atoi(argv[2]) : 320;
  const int E = 512, K1 = 11, D = 2560, NP = R * K1;
  std::mt19937 rng(3);
  // weights: one random gate_up / down pair, every expert pointing at its own copy (realistic memory footprint)
  const size_t gu_w = (size_t)2 * INTER * D / 2, gu_s = (size_t)2 * INTER * D / 16, dn_w = (size_t)D * INTER / 2, dn_s = (size_t)D * INTER / 16;
  uint8_t* wbuf; VE_CUDA(cudaMalloc(&wbuf, (gu_w + gu_s + dn_w + dn_s) * (E + 1)));
  { std::vector<uint8_t> h((gu_w + gu_s + dn_w + dn_s) * (E + 1)); for (auto& b : h) b = (rng() & 0x77) | 0x30;
    VE_CUDA(cudaMemcpy(wbuf, h.data(), h.size(), cudaMemcpyHostToDevice)); }
  std::vector<Fp4Matrix> mats(2 * (E + 1));
  for (int e = 0; e <= E; e++) {
    uint8_t* b = wbuf + (gu_w + gu_s + dn_w + dn_s) * e;
    mats[e] = Fp4Matrix{b, b + gu_w, 0.01f, 2 * INTER, D};
    mats[E + 1 + e] = Fp4Matrix{b + gu_w + gu_s, b + gu_w + gu_s + dn_w, 0.01f, D, INTER};
  }
  Fp4Matrix* dm; VE_CUDA(cudaMalloc(&dm, mats.size() * sizeof(Fp4Matrix)));
  VE_CUDA(cudaMemcpy(dm, mats.data(), mats.size() * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
  // routing: 10 distinct experts per row (zipf-ish popularity) + the shared expert
  std::vector<int> pe(NP);
  std::vector<double> popw(E);
  for (int e = 0; e < E; e++) popw[e] = 1.0 / (1 + e * 0.01);
  std::discrete_distribution<int> pop(popw.begin(), popw.end());
  for (int r = 0; r < R; r++) {
    std::vector<int> ex;
    while ((int)ex.size() < 10) { const int e = pop(rng); if (std::find(ex.begin(), ex.end(), e) == ex.end()) ex.push_back(e); }
    for (int k = 0; k < 10; k++) pe[r * K1 + k] = ex[k];
    pe[r * K1 + 10] = E;
  }
  // groups of <= 64 pairs per expert (host build, like moe::build_groups)
  std::vector<std::vector<int>> by(E + 1);
  for (int p = 0; p < NP; p++) by[pe[p]].push_back(p);
  std::vector<int> ge, go, gc, pl;
  for (int e = 0; e <= E; e++)
    for (size_t c = 0; c < by[e].size(); c += 64) {
      ge.push_back(e); go.push_back((int)pl.size()); gc.push_back((int)std::min<size_t>(64, by[e].size() - c));
      for (size_t i = c; i < std::min(by[e].size(), c + 64); i++) pl.push_back(by[e][i]);
    }
  const int ng = (int)ge.size();
  std::printf("R=%d pairs=%d groups=%d\n", R, NP, ng);
  auto up = [](const std::vector<int>& v) { int* d; VE_CUDA(cudaMalloc(&d, v.size() * 4)); VE_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return d; };
  int *dpe = up(pe), *dge = up(ge), *dgo = up(go), *dgc = up(gc), *dpl = up(pl), *dng = up(std::vector<int>{ng});
  std::vector<float> isc(2 * (E + 1), 0.004f); isc[2 * E] = isc[2 * E + 1] = 0.f;
  float* dis; VE_CUDA(cudaMalloc(&dis, isc.size() * 4)); VE_CUDA(cudaMemcpy(dis, isc.data(), isc.size() * 4, cudaMemcpyHostToDevice));
  float *dpw, *dy; __half *dx, *dh; uint8_t *dq, *dqs;
  VE_CUDA(cudaMalloc(&dpw, NP * 4)); VE_CUDA(cudaMemset(dpw, 0, NP * 4));
  VE_CUDA(cudaMalloc(&dx, (size_t)R * D * 2)); VE_CUDA(cudaMemset(dx, 0x3c, (size_t)R * D * 2));
  VE_CUDA(cudaMalloc(&dh, (size_t)NP * INTER * 2)); VE_CUDA(cudaMemset(dh, 0x3c, (size_t)NP * INTER * 2));
  VE_CUDA(cudaMalloc(&dy, (size_t)NP * D * 4));
  VE_CUDA(cudaMalloc(&dq, (size_t)NP * D / 2)); VE_CUDA(cudaMalloc(&dqs, (size_t)NP * a4::qs_ld(D)));
  for (auto f : {moe::grouped_gate_up_wide<true>}) VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  for (auto f : {moe::grouped_down_wide<true>}) VE_CUDA(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp4::GW_SMEM));
  cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  auto time = [&](const char* name, double bytes, auto&& fn) {
    for (int i = 0; i < 2; i++) fn();
    float best = 1e9f;
    for (int i = 0; i < 5; i++) {
      VE_CUDA(cudaEventRecord(a)); fn(); VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
      float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms);
    }
    std::printf("%-24s %8.3f ms   weights %6.1f GB/s\n", name, best, bytes / (best * 1e-3) / 1e9);
  };
  const double guB = (double)(gu_w + gu_s) * E, dnB = (double)(dn_w + dn_s) * E;
  time("quant x (a4)", 0, [&] { a4::quant_pairs<<<NP, D / 16>>>(dx, D, K1, dpe, dis, 0, D, dq, dqs); });
  time("a4 gate_up", guB, [&] {
    a4::gate_up<64><<<dim3(2 * INTER / 128, ng), 512, a4::SMEM>>>(dm, dng, dge, dgo, dgc, dpl, dq, dqs, dis, E, dh, INTER); });
  time("a4 down", dnB, [&] {
    a4::down<64><<<dim3(D / 128, ng), 512, a4::SMEM>>>(dm + E + 1, dng, dge, dgo, dgc, dpl, dq, dqs, dis, E, dpw, dy); });
  time("a4 down_k", dnB, [&] {
    a4::down_k<<<dim3((D + 128 * a4::DMB - 1) / (128 * a4::DMB), ng), 512, a4::DSMEM>>>(dm + E + 1, dng, dge, dgo, dgc, dpl, dq, dqs, dis, E, dpw, dy); });
  time("a4 down (f16 out)", dnB, [&] {
    a4::down<64><<<dim3(D / 128, ng), 512, a4::SMEM>>>(dm + E + 1, dng, dge, dgo, dgc, dpl, dq, dqs, dis, E, dpw, dy, reinterpret_cast<__half*>(dy)); });
  time("w4a16 gate_up (native)", guB, [&] {
    moe::grouped_gate_up_wide<true><<<dim3(2 * INTER / WIDE_ROWS, ng), WIDE_WARPS * 32, fp4::GW_SMEM>>>(dm, dng, dge, dgo, dgc, dpl, K1, dx, D, dh, INTER, -1); });
  time("w4a16 down (native)", dnB, [&] {
    moe::grouped_down_wide<true><<<dim3(D / WIDE_ROWS, ng), WIDE_WARPS * 32, fp4::GW_SMEM>>>(dm + E + 1, dng, dge, dgo, dgc, dpl, dh, INTER, dpw, dy, -1); });
  return 0;
}
