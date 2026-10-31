// KDA prefill recurrence (kda_commit_all_ctl) in isolation: GLM-5.3 TP2 shapes (32 heads per rank, 128 x 128 state),
// random q / k / v / g / beta, T tokens in one launch (no pending rows). Prints the kernel time per token and a checksum
// of the outputs (to compare kernel variants bit for bit).
//   bench_kda [T=4096] [iters=3]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/kda.cuh"

using namespace ve;

int main(int argc, char** argv) {
  const int T = argc > 1 ? std::atoi(argv[1]) : 4096, iters = argc > 2 ? std::atoi(argv[2]) : 3, H = 32;
  const float gs = argc > 3 ? std::atof(argv[3]) : 0.05f;   // decay scale (large: tiny states, denormals)
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  const size_t per = (size_t)H * KDA_D;
  std::vector<float> q(per * T), k(per * T), v(per * T), g(per * T), b((size_t)H * T);
  for (size_t i = 0; i < per * T; i++) {
    q[i] = nd(rng) * 0.088f; k[i] = nd(rng) * 0.088f; v[i] = nd(rng); g[i] = -gs * std::abs(nd(rng));
  }
  for (auto& x : b) x = 0.5f + 0.4f * std::tanh(nd(rng));
  float *dq, *dk, *dv, *dg, *db, *dS, *dout;
  VE_CUDA(cudaMalloc(&dq, per * T * 4)); VE_CUDA(cudaMalloc(&dk, per * T * 4)); VE_CUDA(cudaMalloc(&dv, per * T * 4));
  VE_CUDA(cudaMalloc(&dg, per * T * 4)); VE_CUDA(cudaMalloc(&db, (size_t)H * T * 4));
  VE_CUDA(cudaMemcpy(dq, q.data(), per * T * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dk, k.data(), per * T * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dv, v.data(), per * T * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dg, g.data(), per * T * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(db, b.data(), (size_t)H * T * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dS, per * KDA_D * 4)); VE_CUDA(cudaMalloc(&dout, per * T * 4));
  std::vector<KdaToken> tab(T);
  for (int t = 0; t < T; t++) tab[t] = {dq + per * t, dk + per * t, dv + per * t, dg + per * t, db + (size_t)H * t};
  if (argc > 4 && std::atoi(argv[4])) {   // the model's layout: one record per token, q | k | v | g | beta
    const size_t tokf = 4 * per + H;
    float* rec;
    const double big = argc > 5 ? std::atof(argv[5]) : 0;   // GB: the records at the end of one big allocation (an arena)
    if (big > 0) {
      char* a; VE_CUDA(cudaMalloc(&a, (size_t)(big * 1e9)));
      rec = reinterpret_cast<float*>(a + (size_t)(big * 1e9) - tokf * T * 4 - 4096);
    } else VE_CUDA(cudaMalloc(&rec, tokf * T * 4));
    for (int t = 0; t < T; t++) {
      float* r = rec + tokf * t;
      VE_CUDA(cudaMemcpy(r, q.data() + per * t, per * 4, cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(r + per, k.data() + per * t, per * 4, cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(r + 2 * per, v.data() + per * t, per * 4, cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(r + 3 * per, g.data() + per * t, per * 4, cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(r + 4 * per, b.data() + (size_t)H * t, H * 4, cudaMemcpyHostToDevice));
      tab[t] = {r, r + per, r + 2 * per, r + 3 * per, r + 4 * per};
    }
  }
  KdaToken *dtab, *dpend;
  VE_CUDA(cudaMalloc(&dtab, T * sizeof(KdaToken))); VE_CUDA(cudaMalloc(&dpend, 2 * 8 * sizeof(KdaToken)));
  VE_CUDA(cudaMemcpy(dtab, tab.data(), T * sizeof(KdaToken), cudaMemcpyHostToDevice));
  std::vector<int> ctl(CTL_INTS, 0), pos(2 * STEP_MR + 8, 0);
  int *dctl, *dpos, *dpendn;
  VE_CUDA(cudaMalloc(&dctl, ctl.size() * 4)); VE_CUDA(cudaMemcpy(dctl, ctl.data(), ctl.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dpos, pos.size() * 4)); VE_CUDA(cudaMemcpy(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dpendn, 4)); VE_CUDA(cudaMemcpy(dpendn, &T, 4, cudaMemcpyHostToDevice));
  auto run = [&] {
    VE_CUDA(cudaMemset(dS, 0, per * KDA_D * 4));
    kda_commit_all_ctl<<<dim3(H, KDA_SPLIT), KDA_THREADS>>>(dS, 0, dpend, 0, 8, dctl, dtab, T, H, dout, dpendn, dpos);
  };
  run();
  VE_CUDA(cudaDeviceSynchronize());
  cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
  cudaEventRecord(a);
  for (int i = 0; i < iters; i++) run();
  cudaEventRecord(e); cudaEventSynchronize(e);
  float ms; cudaEventElapsedTime(&ms, a, e); ms /= iters;
  std::vector<float> out(per * T), S(per * KDA_D);
  VE_CUDA(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(S.data(), dS, S.size() * 4, cudaMemcpyDeviceToHost));
  double cs = 0, ss = 0;
  for (size_t i = 0; i < out.size(); i++) cs += out[i] * (double)((i % 7) + 1);
  for (size_t i = 0; i < S.size(); i++) ss += S[i] * (double)((i % 5) + 1);
  std::printf("T %d: %.3f ms (%.2f us/token); checksum out %.9e state %.9e\n", T, ms, ms * 1e3 / T, cs, ss);
  return 0;
}
