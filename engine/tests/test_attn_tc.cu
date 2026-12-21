// Tensor-core prefill sparse attention vs the fp32 split kernels on random data (relative error per row).
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/qsa_prefill.cuh"

using namespace ve;

#include <fstream>
template <typename T> static std::vector<T> rd(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate); const size_t b = f.tellg(); f.seekg(0);
  std::vector<T> v(b / sizeof(T)); f.read(reinterpret_cast<char*>(v.data()), b); return v;
}
int main(int argc, char** argv) {
  const bool real = argc > 1;   // dir dumped by VE_DUMP_ATT
  int R = 64; const int nh = 24, nkv = 2, HD = qsa::HD, LD = 2056; int P = 6000;
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> q((size_t)R * nh * HD), gate((size_t)R * nh * HD);
  std::vector<__half> kc((size_t)P * nkv * HD), vc((size_t)P * nkv * HD);
  const float qs = getenv("QS") ? atof(getenv("QS")) : 1.f;
  for (auto& v : q) v = nd(rng) * qs;
  for (auto& v : gate) v = nd(rng);
  for (auto& v : kc) v = __float2half(nd(rng));
  for (auto& v : vc) v = __float2half(nd(rng));
  std::vector<int> cnt(R), idx((size_t)R * LD, 0);
  for (int r = 0; r < R; r++) {
    cnt[r] = 1 + (r * 37) % 2051;   // various lengths incl. partial chunks
    int p = 0;
    for (int j = 0; j < cnt[r]; j++) { p += 1 + rng() % 2; idx[(size_t)r * LD + j] = p; }
  }
  if (real) {
    const std::string d = argv[1];
    q = rd<float>(d + "/q.f32"); gate = rd<float>(d + "/gate.f32"); kc = rd<__half>(d + "/kc.f16"); vc = rd<__half>(d + "/vc.f16");
    cnt = rd<int>(d + "/cnt.i32"); idx = rd<int>(d + "/idx.i32"); P = 8192;
    // the fp32 reference handles 64 rows per call: compare rows OFF..OFF+63
    const int off = getenv("OFF") ? atoi(getenv("OFF")) : 0;
    R = 64;
    const size_t qr = (size_t)nh * HD;
    q = std::vector<float>(q.begin() + off * qr, q.begin() + (off + R) * qr);
    gate = std::vector<float>(gate.begin() + off * qr, gate.begin() + (off + R) * qr);
    cnt = std::vector<int>(cnt.begin() + off, cnt.begin() + off + R);
    idx = std::vector<int>(idx.begin() + (size_t)off * LD, idx.begin() + (size_t)(off + R) * LD);
  }
  auto up = [](const void* h, size_t b) { void* d; VE_CUDA(cudaMalloc(&d, b)); VE_CUDA(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); return d; };
  float* dq = (float*)up(q.data(), q.size() * 4);
  float* dg = (float*)up(gate.data(), gate.size() * 4);
  __half* dk = (__half*)up(kc.data(), kc.size() * 2);
  __half* dv = (__half*)up(vc.data(), vc.size() * 2);
  int* dc = (int*)up(cnt.data(), cnt.size() * 4);
  int* di = (int*)up(idx.data(), idx.size() * 4);
  float* part; VE_CUDA(cudaMalloc(&part, qsa::part_floats(R) * 4));
  __half *o1, *o2;
  VE_CUDA(cudaMalloc(&o1, (size_t)R * nh * HD * 2));
  VE_CUDA(cudaMalloc(&o2, (size_t)R * nh * HD * 2));
  VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_tc<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::PF_SMEM));
  int* dpos;   // positions (unused by these kernels) | slot 0 | segment start (kernels/seq.cuh)
  VE_CUDA(cudaMalloc(&dpos, 3 * (size_t)STEP_MR * 4));
  {
    std::vector<int> pz(3 * (size_t)STEP_MR, 0);
    for (int r = 0; r < R; r++) pz[r] = r;
    VE_CUDA(cudaMemcpy(dpos, pz.data(), pz.size() * 4, cudaMemcpyHostToDevice));
  }
  qsa::launch_qsa_sparse_attn(0, R, dq, dg, dk, dv, 0, dpos, dc, di, LD, part, o1, nh);
  qsa::launch_attn_prefill_tc(0, R, dq, dg, dk, dv, 0, dpos, dc, di, LD, o2, nh);
  if (getenv("GRP")) {   // grouped union kernel instead of the per-row one
    std::vector<int> pos(R);
    for (int r = 0; r < R; r++) pos[r] = r;
    const int pend = R;
    int* dp = dpos;
    int* dpe = (int*)up(&pend, 4);
    const int G = (R + qsa::UG - 1) / qsa::UG;
    int *uc, *ui; uint8_t* um;
    VE_CUDA(cudaMalloc(&uc, G * 4)); VE_CUDA(cudaMalloc(&ui, (size_t)G * qsa::UL * 4)); VE_CUDA(cudaMalloc(&um, (size_t)G * qsa::UL));
    VE_CUDA(cudaFuncSetAttribute(qsa::attn_prefill_grp<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)qsa::PG_SMEM));
    qsa::launch_attn_prefill_grp(0, R, dq, dg, dk, dv, 0, dc, di, LD, dp, dpe, uc, ui, um, o2, nh);
  }
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<__half> a((size_t)R * nh * HD), b(a.size());
  VE_CUDA(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < R; r++) {
    double num = 0, den = 0;
    for (int i = 0; i < nh * HD; i++) {
      const double x = __half2float(a[(size_t)r * nh * HD + i]), y = __half2float(b[(size_t)r * nh * HD + i]);
      num += (x - y) * (x - y); den += x * x;
    }
    const double e = std::sqrt(num / den);
    worst = std::max(worst, e);
    if (r < 4 || e > 1e-2) printf("row %2d cnt %4d rel %.2e\n", r, cnt[r], e);
  }
  printf("worst rel err %.2e %s\n", worst, worst < 5e-3 ? "PASS" : "FAIL");
  return worst < 5e-3 ? 0 : 1;
}
