// Gated DeltaNet lazy-commit test against a plain sequential CPU reference (double precision):
// simulates speculative rounds with random acceptance and checks that (1) every emitted output equals
// the sequential model's output for that token and (2) the committed state equals the sequential state
// after exactly the accepted tokens. Also times one decode step for Qwen3.8-Flash-Next shapes.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/gdn.cuh"

using namespace ve;

constexpr int NQK = 16, NV = 48, D = GDN_D, GROUP = 3;

struct HostTok { std::vector<float> q, k, v, g, b; };

static HostTok make_tok(std::mt19937& rng) {
  std::normal_distribution<float> nd;
  HostTok t;
  t.q.resize(NQK * D); t.k.resize(NQK * D); t.v.resize(NV * D); t.g.resize(NV); t.b.resize(NV);
  for (int h = 0; h < NQK; h++) {  // L2-normalised k, q scaled by D^-0.5 (as the real pipeline feeds it)
    double nk = 0, nq = 0;
    for (int i = 0; i < D; i++) { t.k[h * D + i] = nd(rng); t.q[h * D + i] = nd(rng); nk += t.k[h*D+i]*t.k[h*D+i]; nq += t.q[h*D+i]*t.q[h*D+i]; }
    for (int i = 0; i < D; i++) { t.k[h * D + i] /= sqrt(nk); t.q[h * D + i] /= sqrt(nq) * sqrt((double)D); }
  }
  for (auto& x : t.v) x = nd(rng);
  for (int h = 0; h < NV; h++) { t.g[h] = -0.05f - 0.5f * (rng() % 1000) / 1000.f; t.b[h] = (rng() % 1000) / 1000.f; }
  return t;
}

// sequential reference step: updates S (double) and returns o [NV][D]
static std::vector<double> ref_step(std::vector<double>& S, const HostTok& t) {
  std::vector<double> o(NV * D);
  for (int h = 0; h < NV; h++) {
    const int hk = h / GROUP;
    double* Sh = &S[(size_t)h * D * D];
    const double dec = exp((double)t.g[h]);
    for (int x = 0; x < D * D; x++) Sh[x] *= dec;
    for (int j = 0; j < D; j++) {
      double mem = 0;
      for (int i = 0; i < D; i++) mem += Sh[i * D + j] * t.k[hk * D + i];
      const double d = (t.v[h * D + j] - mem) * t.b[h];
      for (int i = 0; i < D; i++) Sh[i * D + j] += t.k[hk * D + i] * d;
    }
    for (int j = 0; j < D; j++) {
      double acc = 0;
      for (int i = 0; i < D; i++) acc += Sh[i * D + j] * t.q[hk * D + i];
      o[h * D + j] = acc;
    }
  }
  return o;
}

struct DevTok { float* buf; GdnToken t; };
static DevTok upload(const HostTok& h) {
  DevTok d; const size_t n = h.q.size() + h.k.size() + h.v.size() + h.g.size() + h.b.size();
  VE_CUDA(cudaMalloc(&d.buf, n * 4)); float* p = d.buf;
  auto put = [&](const std::vector<float>& v) { VE_CUDA(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); const float* r = p; p += v.size(); return r; };
  d.t.q = put(h.q); d.t.k = put(h.k); d.t.v = put(h.v); d.t.g = put(h.g); d.t.beta = put(h.b);
  return d;
}

int main() {
  std::mt19937 rng(3);
  const size_t SN = (size_t)NV * D * D;
  std::vector<double> Sref(SN, 0.0);
  float* dS; VE_CUDA(cudaMalloc(&dS, SN * 4)); VE_CUDA(cudaMemset(dS, 0, SN * 4));
  float* dout; VE_CUDA(cudaMalloc(&dout, (size_t)16 * NV * D * 4));
  GdnToken* dtoks; VE_CUDA(cudaMalloc(&dtoks, 32 * sizeof(GdnToken)));

  std::vector<HostTok> pending;   // accepted last round, not yet committed on the GPU
  double worst_o = 0, worst_s = 0;
  int total_accepted = 0;
  for (int round = 0; round < 12; round++) {
    const int R = 1 + rng() % 8;                     // verify window
    std::vector<HostTok> fresh; for (int r = 0; r < R; r++) fresh.push_back(make_tok(rng));
    // device: pending + fresh
    std::vector<DevTok> dev; std::vector<GdnToken> ts;
    for (auto& p : pending) { dev.push_back(upload(p)); ts.push_back(dev.back().t); }
    for (auto& f : fresh) { dev.push_back(upload(f)); ts.push_back(dev.back().t); }
    VE_CUDA(cudaMemcpy(dtoks, ts.data(), ts.size() * sizeof(GdnToken), cudaMemcpyHostToDevice));
    gdn_lazy_commit<<<dim3(NV, GDN_SPLIT), GDN_THREADS>>>(dS, dtoks, (int)pending.size(), dtoks + pending.size(), R, NV, GROUP, dout);
    VE_CUDA(cudaGetLastError()); VE_CUDA(cudaDeviceSynchronize());

    // reference: commit pending, then outputs of fresh tokens on a copy
    for (auto& p : pending) ref_step(Sref, p);
    {  // GPU state must now equal the reference committed state
      std::vector<float> s(SN); VE_CUDA(cudaMemcpy(s.data(), dS, SN * 4, cudaMemcpyDeviceToHost));
      double num = 0, den = 1e-30;
      for (size_t x = 0; x < SN; x++) { num += (s[x] - Sref[x]) * (s[x] - Sref[x]); den += Sref[x] * Sref[x]; }
      if (!pending.empty()) worst_s = fmax(worst_s, sqrt(num / den));
    }
    std::vector<double> Stmp = Sref;
    std::vector<float> o((size_t)R * NV * D);
    VE_CUDA(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; r++) {
      auto oref = ref_step(Stmp, fresh[r]);
      double num = 0, den = 1e-30;
      for (int x = 0; x < NV * D; x++) { num += (o[(size_t)r * NV * D + x] - oref[x]) * (o[(size_t)r * NV * D + x] - oref[x]); den += oref[x] * oref[x]; }
      worst_o = fmax(worst_o, sqrt(num / den));
    }
    const int accepted = 1 + rng() % R;               // speculative acceptance (>= 1: the bonus token)
    pending.assign(fresh.begin(), fresh.begin() + accepted);
    total_accepted += accepted;
    for (auto& d : dev) cudaFree(d.buf);
  }
  printf("lazy commit: 12 rounds, %d accepted tokens; worst rel err outputs %.2e, committed state %.2e %s\n",
         total_accepted, worst_o, worst_s, (worst_o < 1e-4 && worst_s < 1e-4) ? "OK" : "MISMATCH");

  // timing: decode step (P=1 pending, R=1) and verify (P=4, R=8), state 3.1 MB per layer
  auto t1 = upload(make_tok(rng));
  std::vector<GdnToken> ts(16, t1.t);
  VE_CUDA(cudaMemcpy(dtoks, ts.data(), 16 * sizeof(GdnToken), cudaMemcpyHostToDevice));
  cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  for (auto [P, R] : {std::pair{1, 1}, std::pair{4, 8}}) {
    float best = 1e30f;
    for (int i = 0; i < 50; i++) {
      VE_CUDA(cudaEventRecord(a));
      gdn_lazy_commit<<<dim3(NV, GDN_SPLIT), GDN_THREADS>>>(dS, dtoks, P, dtoks + P, R, NV, GROUP, dout);
      VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
      float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b)); best = fminf(best, ms);
    }
    const double bytes = 2.0 * SN * 4;
    printf("P=%d R=%d: %.1f us per layer (state r+w %.1f MB -> %.0f GB/s); x36 GDN layers = %.2f ms/round\n",
           P, R, best * 1e3, bytes / 1e6, bytes / (best * 1e-3) / 1e9, 36 * best);
  }
  return 0;
}
