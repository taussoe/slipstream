// Fast-prefill grouped attention (kernels/qsa_prefill.cuh) over the whole position range (up to --max-pos, default
// 262144):
//  (a) union_lists: per group of 4 rows the ascending union of their token lists and the 4-bit membership masks,
//      exactly as a CPU std::map union (padding rows, pos >= *pend, contribute nothing)
//  (b) attn_prefill_grp over those unions vs the fp32 split kernels (qsa::launch_qsa_sparse_attn), relative error
//      per row as tests/test_attn_tc.cu (f16 tensor cores: < 5e-3)
// Lists: spread over [0, pos] (sparse rows of a long prompt), nested lists of neighbouring rows, short and empty.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/qsa_prefill.cuh"

using namespace ve;
using namespace ve::qsa;

static int g_fail = 0;
#define EXPECT(c, ...) do { if (!(c)) { g_fail++; std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

constexpr int LD = TOK_MAX + 1, NHT = NH, NKVT = NKV;

template <typename T> static T* up(const std::vector<T>& h) {
  T* d;
  VE_CUDA(cudaMalloc(&d, h.size() * sizeof(T)));
  VE_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

// one chunk of R rows at positions pos0..pos0+R-1, the last npad of them padding
static void run_case(const char* name, int pos0, int R, int npad, int mode, int max_pos, const __half* dk, const __half* dv,
                     std::mt19937& rng) {
  std::printf("case %s: pos0 %d R %d pad %d\n", name, pos0, R, npad);
  std::vector<int> cnt(R), idx((size_t)R * LD, 0);
  std::vector<int> base;   // nested mode: a shared sparse selection the rows add to
  for (int r = 0; r < R; r++) {
    const int p = pos0 + r;
    std::vector<int> l;
    if (mode == 0) {           // sparse: 512 random blocks of 4 below the dense tail, then the tail
      const int nb = (p + 1) / BLK;
      std::vector<int> bl;
      while ((int)bl.size() < std::min(TOPK, nb)) {
        bl.push_back((int)(rng() % nb));
        std::sort(bl.begin(), bl.end());
        bl.erase(std::unique(bl.begin(), bl.end()), bl.end());
      }
      for (int b : bl) for (int t = 0; t < BLK; t++) l.push_back(b * BLK + t);
      for (int i = nb * BLK; i <= p; i++) l.push_back(i);
    } else if (mode == 1) {    // nested: neighbouring rows share most blocks
      if (base.empty()) {
        const int nb = (p + 1) / BLK;
        for (int i = 0; i < TOPK - 8; i++) base.push_back((int)(rng() % nb));
        std::sort(base.begin(), base.end());
        base.erase(std::unique(base.begin(), base.end()), base.end());
      }
      std::vector<int> bl = base;
      for (int i = 0; i < 8; i++) bl.push_back((int)(rng() % ((p + 1) / BLK)));
      std::sort(bl.begin(), bl.end());
      bl.erase(std::unique(bl.begin(), bl.end()), bl.end());
      bl.resize(std::min<size_t>(bl.size(), TOPK));
      const int nb = (p + 1) / BLK;
      for (int b : bl) for (int t = 0; t < BLK; t++) l.push_back(b * BLK + t);
      for (int i = nb * BLK; i <= p; i++) l.push_back(i);
    } else {                   // short / empty lists at the end of the range
      const int n = (r % 3 == 0) ? 0 : 1 + (int)(rng() % 40);
      for (int i = 0; i < n; i++) l.push_back(p - n + 1 + i);
    }
    cnt[r] = (int)l.size();
    VE_CHECK(cnt[r] <= TOK_MAX && (l.empty() || l.back() < max_pos), "bad test list");
    std::copy(l.begin(), l.end(), idx.begin() + (size_t)r * LD);
  }
  // CPU union per group
  const int G = (R + UG - 1) / UG, pend = pos0 + R - npad;
  std::vector<std::map<int, uint8_t>> want(G);
  for (int r = 0; r < R; r++) {
    if (pos0 + r >= pend) continue;
    for (int j = 0; j < cnt[r]; j++) want[r / UG][idx[(size_t)r * LD + j]] |= (uint8_t)(1u << (r % UG));
  }
  std::vector<int> pz(3 * (size_t)STEP_MR, 0);   // pos | slot 0 | segment start
  for (int r = 0; r < R; r++) pz[r] = pos0 + r;
  int* dpos = up(pz);
  int* dpend = up(std::vector<int>{pend});
  int* dc = up(cnt);
  int* di = up(idx);
  int *uc, *ui;
  uint8_t* um;
  VE_CUDA(cudaMalloc(&uc, G * 4));
  VE_CUDA(cudaMalloc(&ui, (size_t)G * UL * 4));
  VE_CUDA(cudaMalloc(&um, (size_t)G * UL));
  VE_CUDA(cudaMemset(ui, 0xff, (size_t)G * UL * 4));
  // (b) inputs: q, gate per row
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> q((size_t)R * NHT * HD), gate(q.size());
  for (auto& v : q) v = nd(rng);
  for (auto& v : gate) v = nd(rng);
  float* dq = up(q);
  float* dg = up(gate);
  float* part;
  VE_CUDA(cudaMalloc(&part, part_floats(R) * 4));
  __half *o1, *o2;
  VE_CUDA(cudaMalloc(&o1, q.size() * 2));
  VE_CUDA(cudaMalloc(&o2, q.size() * 2));
  launch_attn_prefill_grp(0, R, dq, dg, dk, dv, 0, dc, di, LD, dpos, dpend, uc, ui, um, o2, NHT);
  // reference attention (fp32 split kernels) over each row's own list; R <= MAX_ROWS
  launch_qsa_sparse_attn(0, R, dq, dg, dk, dv, 0, dpos, dc, di, LD, part, o1, NHT);
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<int> gc(G), gi((size_t)G * UL);
  std::vector<uint8_t> gm((size_t)G * UL);
  VE_CUDA(cudaMemcpy(gc.data(), uc, G * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(gi.data(), ui, gi.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(gm.data(), um, gm.size(), cudaMemcpyDeviceToHost));
  int top = 0;
  for (int g = 0; g < G; g++) {
    bool ok = gc[g] == (int)want[g].size();
    int j = 0;
    for (auto& kv : want[g]) {
      if (!ok) break;
      ok = gi[(size_t)g * UL + j] == kv.first && gm[(size_t)g * UL + j] == kv.second;
      j++;
    }
    if (!want[g].empty()) top = std::max(top, want[g].rbegin()->first);
    EXPECT(ok, "group %d: union mismatch (cnt %d want %zu)", g, gc[g], want[g].size());
  }
  std::vector<__half> a(q.size()), b(q.size());
  VE_CUDA(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < R - npad; r++) {
    if (!cnt[r]) continue;   // no tokens: the split kernels leave 0/0
    double num = 0, den = 0;
    for (int i = 0; i < NHT * HD; i++) {
      const double x = __half2float(a[(size_t)r * NHT * HD + i]), y = __half2float(b[(size_t)r * NHT * HD + i]);
      num += (x - y) * (x - y); den += x * x;
    }
    worst = std::max(worst, std::sqrt(num / den));
  }
  std::printf("  union exact over %d groups (highest position %d); grouped attention worst rel err %.2e\n", G, top, worst);
  EXPECT(worst < 5e-3, "grouped attention error %.2e", worst);
  for (void* p : {(void*)dpos, (void*)dpend, (void*)dc, (void*)di, (void*)uc, (void*)ui, (void*)um, (void*)dq, (void*)dg,
                  (void*)part, (void*)o1, (void*)o2})
    VE_CUDA(cudaFree(p));
}

int main(int argc, char** argv) {
  int max_pos = 262144;
  for (int i = 1; i < argc; i++)
    if (!strcmp(argv[i], "--max-pos") && i + 1 < argc) max_pos = std::atoi(argv[++i]);
  std::printf("positions < %d\n", max_pos);
  std::mt19937 rng(7);
  std::vector<__half> kc((size_t)max_pos * NKVT * HD), vc(kc.size());
  {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : kc) v = __float2half(nd(rng));
    for (auto& v : vc) v = __float2half(nd(rng));
  }
  __half* dk = up(kc);
  __half* dv = up(vc);
  kc.clear(); kc.shrink_to_fit(); vc.clear(); vc.shrink_to_fit();
  VE_CUDA(cudaFuncSetAttribute(attn_prefill_grp<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PG_SMEM));
  run_case("sparse below 32k", 20001, 16, 0, 0, max_pos, dk, dv, rng);
  run_case("nested below 32k", 30000, 13, 2, 1, max_pos, dk, dv, rng);
  if (max_pos > 32768) {
    run_case("sparse 32k boundary", 32760, 16, 0, 0, max_pos, dk, dv, rng);
    run_case("sparse 40k", 40000, 22, 3, 0, max_pos, dk, dv, rng);
    run_case("nested 100k", 100000, 64, 5, 1, max_pos, dk, dv, rng);
    run_case("sparse end of range", max_pos - 64, 64, 1, 0, max_pos, dk, dv, rng);
    run_case("short / empty lists", max_pos - 40, 40, 0, 2, max_pos, dk, dv, rng);
  }
  std::printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
  return g_fail ? 1 : 0;
}
