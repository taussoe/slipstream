// route_rows (two-level warp top-K + fused union) vs a CPU reference: softmax, top-K by (value desc, id asc),
// renormalised weights; random logits plus tie-heavy logits (quantised values).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/moe_grouped.cuh"

using namespace ve;

int main() {
  const int E = 512, K = 10, R = 8;
  std::mt19937 rng(7);
  int fails = 0;
  float *dl, *ds, *dw; int* de;
  VE_CUDA(cudaMalloc(&dl, R * E * 4)); VE_CUDA(cudaMalloc(&ds, R * 4));
  VE_CUDA(cudaMalloc(&dw, R * (K + 1) * 4)); VE_CUDA(cudaMalloc(&de, R * (K + 1) * 4));
  for (int trial = 0; trial < 200; trial++) {
    std::vector<float> l(R * E), sg(R);
    for (auto& v : l) { v = std::normal_distribution<float>(0, 2)(rng); if (trial % 2) v = std::round(v * 2) / 2; }
    for (auto& v : sg) v = std::normal_distribution<float>(0, 1)(rng);
    VE_CUDA(cudaMemcpy(dl, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(ds, sg.data(), R * 4, cudaMemcpyHostToDevice));
    moe::route_rows<<<R, 512>>>(dl, ds, E, K, E, de, dw);
    std::vector<int> ge(R * (K + 1)); std::vector<float> gw(R * (K + 1));
    VE_CUDA(cudaMemcpy(ge.data(), de, ge.size() * 4, cudaMemcpyDeviceToHost));
    VE_CUDA(cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; r++) {
      const float* x = &l[r * E];
      const float m = *std::max_element(x, x + E);
      std::vector<float> p(E); float z = 0;
      for (int i = 0; i < E; i++) { p[i] = std::exp(x[i] - m); z += p[i]; }
      std::vector<int> id(E); std::iota(id.begin(), id.end(), 0);
      // order by the logit (monotone in p; the GPU's p ties exactly where the logits tie)
      std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return x[a] > x[b]; });
      for (int k = 0; k < K; k++)
        if (ge[r * (K + 1) + k] != id[k]) { if (fails++ < 5) std::printf("trial %d row %d rank %d: got %d want %d\n", trial, r, k, ge[r * (K + 1) + k], id[k]); }
      float s = 0; for (int k = 0; k < K; k++) s += p[id[k]] / z;
      for (int k = 0; k < K; k++) {
        const float want = p[id[k]] / z / s, got = gw[r * (K + 1) + k];
        if (std::fabs(got - want) > 1e-5f * std::max(1.f, want)) { if (fails++ < 5) std::printf("weight mismatch %g vs %g\n", got, want); }
      }
      if (ge[r * (K + 1) + K] != E) fails++;
    }
  }
  std::printf("route_rows: %s (%d mismatches)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
