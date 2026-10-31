// EXL3 expert pipeline (kernels/exl3.cuh) against a CPU reference: random trellises / scales for E experts, decode path
// (expert union of R <= 16 rows) and prefill path (pairs grouped per expert). The reference decodes each tile from
// the spec (research/15 4.1-4.3) and uses the explicit Hadamard matrix H[i][j] = (-1)^popcount(i & j) / sqrt(128).
//   test_exl3_moe [D=1024] [I=512] [E=24]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/moe_grouped.cuh"

using namespace ve;

static float h_mcg(uint16_t st) {
  uint32_t x = (uint32_t)st * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFF)), hi = __ushort_as_half((unsigned short)(x >> 16));
  return __half2float(__float2half(__half2float(lo) + __half2float(hi)));
}
static std::vector<float> decode(const std::vector<uint32_t>& tr, int K, int N) {   // Q [K][N]
  std::vector<float> Q((size_t)K * N);
  const int KT = K / 16, NT = N / 16;
  for (int kt = 0; kt < KT; kt++)
    for (int nt = 0; nt < NT; nt++) {
      const uint32_t* w32 = &tr[((size_t)kt * NT + nt) * 32];
      for (int p = 0; p < 256; p++) {
        uint32_t s = 0;
        for (int gb = (p + 1) * 4 - 16; gb < (p + 1) * 4; gb++) {
          const int gg = (gb + 1024) % 1024;
          s = (s << 1) | ((w32[gg >> 5] >> (31 - (gg & 31))) & 1);
        }
        const int L = p / 8, j = p % 8, r = 2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1), c = L / 4 + 8 * (j >> 2);
        Q[(size_t)(kt * 16 + r) * N + nt * 16 + c] = h_mcg((uint16_t)s);
      }
    }
  return Q;
}
static void had(std::vector<double>& v) {   // blockwise 128, explicit matrix
  std::vector<double> o(v.size(), 0.0);
  for (size_t b = 0; b < v.size(); b += 128)
    for (int i = 0; i < 128; i++) {
      double a = 0;
      for (int j = 0; j < 128; j++) a += (__builtin_popcount(i & j) & 1 ? -v[b + j] : v[b + j]);
      o[b + i] = a / std::sqrt(128.0);
    }
  v = o;
}
static float f16r(float x) { return __half2float(__float2half(x)); }

struct HostMat { std::vector<uint32_t> tr; std::vector<float> su, sv, Q; int K, N; };
static HostMat make(std::mt19937& rng, int K, int N) {
  HostMat m{{}, {}, {}, {}, K, N};
  m.tr.resize((size_t)K * N / 8);
  for (auto& w : m.tr) w = rng();
  std::uniform_real_distribution<float> u(0.5f, 1.5f);
  m.su.resize(K); m.sv.resize(N);
  for (auto& x : m.su) x = f16r(u(rng) * (rng() & 1 ? -1.f : 1.f) * 0.05f);
  for (auto& x : m.sv) x = f16r(u(rng) * (rng() & 1 ? -1.f : 1.f) * 0.05f);
  m.Q = decode(m.tr, K, N);
  return m;
}
// y = Had(Had(x * su) . Q) * sv  (x [K] double)
static std::vector<double> apply(const HostMat& m, std::vector<double> x) {
  for (int k = 0; k < m.K; k++) x[k] *= m.su[k];
  had(x);
  std::vector<double> z(m.N, 0.0);
  for (int k = 0; k < m.K; k++) {
    const double xv = f16r((float)x[k]);   // the kernels read xh as f16
    const float* q = &m.Q[(size_t)k * m.N];
    for (int n = 0; n < m.N; n++) z[n] += xv * q[n];
  }
  had(z);
  for (int n = 0; n < m.N; n++) z[n] *= m.sv[n];
  return z;
}
static std::vector<double> expert_ref(const HostMat& G, const HostMat& U, const HostMat& Dn, const std::vector<double>& x,
                                      float limit) {
  const auto g = apply(G, x), u = apply(U, x);
  std::vector<double> h(G.N);
  for (int i = 0; i < G.N; i++) {
    const double gv = std::min(g[i], (double)limit), uv = std::max(std::min(u[i], (double)limit), (double)-limit);
    h[i] = f16r((float)(gv / (1.0 + std::exp(-gv)) * uv));
  }
  return apply(Dn, h);
}

template <class T> static T* up(const std::vector<T>& v) {
  T* d; VE_CUDA(cudaMalloc(&d, v.size() * sizeof(T) + 16));
  VE_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

static double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
  double e = 0, n = 0;
  for (size_t i = 0; i < ref.size(); i++) { e += (got[i] - ref[i]) * (got[i] - ref[i]); n += ref[i] * ref[i]; }
  return std::sqrt(e / (n + 1e-30));
}

int main(int argc, char** argv) {
  const int D = argc > 1 ? std::atoi(argv[1]) : 1024, I = argc > 2 ? std::atoi(argv[2]) : 512;
  const int E = argc > 3 ? std::atoi(argv[3]) : 24, TOPK = 4, K1 = TOPK + 1, SHARED = E;
  const float LIMIT = 7.f;
  std::mt19937 rng(11);
  std::vector<HostMat> G, U, Dn;
  for (int e = 0; e < E; e++) { G.push_back(make(rng, D, I)); U.push_back(make(rng, D, I)); Dn.push_back(make(rng, I, D)); }
  auto table = [&](std::vector<HostMat>& v) {
    std::vector<exl3::Mat> t(E + 1);
    for (int e = 0; e < E; e++) t[e] = {up(v[e].tr), up(v[e].su), up(v[e].sv)};
    return up(t);
  };
  const exl3::Mat *dg = table(G), *du = table(U), *dd = table(Dn);
  bool ok = true;

  // ---- decode: R rows, each routed to TOPK distinct experts + the shared slot (weight 0, skipped) ----
  for (int R : {1, 4, 8, 16, 24, 32}) {
    std::vector<float> xf((size_t)R * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xf) v = f16r(nd(rng));
    std::vector<__half> xh(xf.size());
    for (size_t i = 0; i < xf.size(); i++) xh[i] = __float2half(xf[i]);
    // slots: union of the routed experts in first-seen order, shared slot last
    std::vector<int> slot_expert, row_slot((size_t)R * K1);
    std::vector<std::vector<int>> re(R);
    std::vector<std::vector<float>> rw(R);
    for (int r = 0; r < R; r++) {
      std::vector<int> perm(E);
      for (int e = 0; e < E; e++) perm[e] = e;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int k = 0; k < TOPK; k++) { re[r].push_back(perm[k]); rw[r].push_back(0.1f + 0.2f * (rng() % 1000) / 1000.f); }
    }
    for (int r = 0; r < R; r++)
      for (int e : re[r])
        if (std::find(slot_expert.begin(), slot_expert.end(), e) == slot_expert.end()) slot_expert.push_back(e);
    slot_expert.push_back(SHARED);
    const int S = (int)slot_expert.size(), max_slots = R * TOPK + 1;
    std::vector<float> slot_w((size_t)max_slots * R, 0.f);
    for (int r = 0; r < R; r++) {
      for (int k = 0; k < TOPK; k++) {
        const int s = (int)(std::find(slot_expert.begin(), slot_expert.end(), re[r][k]) - slot_expert.begin());
        row_slot[r * K1 + k] = s; slot_w[s * R + r] = rw[r][k];
      }
      row_slot[r * K1 + TOPK] = S - 1;
    }
    slot_expert.resize(max_slots, 0);
    const int nS[1] = {S};
    int *d_se = up(slot_expert), *d_ns = up(std::vector<int>(nS, nS + 1)), *d_rs = up(row_slot);
    float* d_sw = up(slot_w);
    __half* d_x = up(xh);
    __half *d_xh, *d_hd; float *d_z, *d_zd, *d_y;
    VE_CUDA(cudaMalloc(&d_xh, (size_t)max_slots * 2 * R * D * 2));
    VE_CUDA(cudaMalloc(&d_z, (size_t)max_slots * 2 * R * I * 4));
    VE_CUDA(cudaMalloc(&d_hd, (size_t)max_slots * R * I * 2));
    VE_CUDA(cudaMalloc(&d_zd, (size_t)max_slots * R * D * 4));
    VE_CUDA(cudaMalloc(&d_y, (size_t)R * D * 4));
    int *d_cnt, *d_rows, *d_jpos;
    VE_CUDA(cudaMalloc(&d_cnt, max_slots * 4)); VE_CUDA(cudaMalloc(&d_rows, max_slots * R * 4)); VE_CUDA(cudaMalloc(&d_jpos, R * K1 * 4));
    auto run = [&]() {
      exl3::slot_rows<<<1, 256>>>(d_ns, d_rs, R, K1, d_cnt, d_rows, d_jpos);
      switch (R) {
#define VE_CASE(RR)                                                                                                   \
  case RR:                                                                                                            \
    exl3::had_in<RR><<<dim3(max_slots, RR), 256>>>(dg, du, d_se, d_ns, SHARED, d_x, d_xh, D, d_cnt, d_rows);                                 \
    exl3::gemv<RR><<<dim3(2 * I / 16, max_slots), exl3::KW * 32>>>(dg, du, d_se, d_ns, SHARED, d_xh, d_z, D, I, d_cnt); \
    exl3::mid<RR><<<dim3(max_slots, RR), 32 * I / 128>>>(dg, du, dd, d_se, d_ns, SHARED, d_z, d_hd, I, LIMIT, d_cnt); \
    exl3::gemv<RR><<<dim3(D / 16, max_slots), exl3::KW * 32>>>(dd, nullptr, d_se, d_ns, SHARED, d_hd, d_zd, I, D, d_cnt); \
    exl3::post<RR><<<dim3(D / 1024, RR), 256>>>(dd, d_se, SHARED, d_zd, d_rs, d_sw, d_y, D, K1, d_jpos); \
    break;
        VE_CASE(1) VE_CASE(4) VE_CASE(8) VE_CASE(16) VE_CASE(24) VE_CASE(32)
#undef VE_CASE
      }
    };
    run();
    VE_CUDA(cudaDeviceSynchronize());
    std::vector<float> y((size_t)R * D);
    VE_CUDA(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> ref((size_t)R * D, 0.0);
    for (int r = 0; r < R; r++) {
      std::vector<double> x(xf.begin() + (size_t)r * D, xf.begin() + (size_t)(r + 1) * D);
      for (int k = 0; k < TOPK; k++) {
        const int e = re[r][k];
        const auto o = expert_ref(G[e], U[e], Dn[e], x, LIMIT);
        for (int n = 0; n < D; n++) ref[(size_t)r * D + n] += rw[r][k] * o[n];
      }
    }
    const double err = rel_err(y, ref);
    ok &= err < 2e-3;
    std::printf("decode R %2d: %d slots, rel err %.2e\n", R, S, err);
  }

  // ---- prefill: P rows x (TOPK + shared) pairs, grouped per expert (groups of <= 64 pairs) ----
  {
    const int P = 300, np = P * K1;
    std::vector<float> xf((size_t)P * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xf) v = f16r(nd(rng));
    std::vector<__half> xh(xf.size());
    for (size_t i = 0; i < xf.size(); i++) xh[i] = __float2half(xf[i]);
    std::vector<int> pair_e(np);
    std::vector<float> pair_w(np);
    for (int r = 0; r < P; r++) {
      std::vector<int> perm(E);
      for (int e = 0; e < E; e++) perm[e] = e;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int k = 0; k < TOPK; k++) { pair_e[r * K1 + k] = perm[k] % 3 == 0 ? perm[k] % 6 : perm[k]; pair_w[r * K1 + k] = 0.1f + 0.2f * (rng() % 1000) / 1000.f; }
      pair_e[r * K1 + TOPK] = SHARED; pair_w[r * K1 + TOPK] = 0.f;
    }
    int *d_pe = up(pair_e), *d_ng, *d_ge, *d_go, *d_gc, *d_pl;
    float* d_pw = up(pair_w);
    __half* d_x = up(xh);
    const int max_groups = np;
    VE_CUDA(cudaMalloc(&d_ng, 4)); VE_CUDA(cudaMalloc(&d_ge, max_groups * 4)); VE_CUDA(cudaMalloc(&d_go, max_groups * 4));
    VE_CUDA(cudaMalloc(&d_gc, max_groups * 4)); VE_CUDA(cudaMalloc(&d_pl, np * 4));
    __half *d_xh, *d_z, *d_hd, *d_zd; float* d_y;
    VE_CUDA(cudaMalloc(&d_xh, (size_t)np * 2 * D * 2)); VE_CUDA(cudaMalloc(&d_z, (size_t)np * 2 * I * 2));
    VE_CUDA(cudaMalloc(&d_hd, (size_t)np * I * 2)); VE_CUDA(cudaMalloc(&d_zd, (size_t)np * D * 2));
    VE_CUDA(cudaMalloc(&d_y, (size_t)P * D * 4));
    moe::build_groups<<<1, 1024>>>(d_pe, np, E + 1, d_ng, d_ge, d_go, d_gc, d_pl, exl3::PF_ROWS, -1);
    exl3::had_in_pairs<<<np, 256>>>(dg, du, d_pe, K1, SHARED, d_x, d_xh, D);
    const bool v2 = std::getenv("X3_V1") == nullptr;
    if (std::getenv("X3_XIN")) exl3::gemm_groups_xin<64, 4, 2><<<dim3(2 * I / 16 / 8, max_groups), 128, exl3::g3_smem<64>()>>>(dg, du, d_ng, d_ge, d_go, d_gc, d_pl, K1, SHARED, d_x, d_z, D, I);
    else if (v2) exl3::gemm_groups2<64><<<dim3(2 * I / 16 / 4, max_groups), 128, exl3::g2_smem<64>()>>>(dg, du, d_ng, d_ge, d_go, d_gc, d_pl, SHARED, d_xh, d_z, D, I);
    else exl3::gemm_groups<<<dim3(2 * I / 16, max_groups), exl3::KW * 32>>>(dg, du, d_ng, d_ge, d_go, d_gc, d_pl, SHARED, d_xh, d_z, D, I);
    exl3::mid_pairs<<<np, 32 * I / 128>>>(dg, du, dd, d_pe, SHARED, d_z, d_hd, I, LIMIT);
    if (v2) exl3::gemm_groups2<64><<<dim3(D / 16 / 4, max_groups), 128, exl3::g2_smem<64>()>>>(dd, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, SHARED, d_hd, d_zd, I, D);
    else exl3::gemm_groups<<<dim3(D / 16, max_groups), exl3::KW * 32>>>(dd, nullptr, d_ng, d_ge, d_go, d_gc, d_pl, SHARED, d_hd, d_zd, I, D);
    exl3::post_pairs<<<dim3(D / 1024, P), 256>>>(dd, d_pe, d_pw, SHARED, d_zd, d_y, D, K1);
    VE_CUDA(cudaDeviceSynchronize());
    int ng;
    VE_CUDA(cudaMemcpy(&ng, d_ng, 4, cudaMemcpyDeviceToHost));
    std::vector<float> y((size_t)P * D);
    VE_CUDA(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
    const int PC = 40;   // reference on the first PC rows (CPU cost)
    std::vector<double> ref((size_t)PC * D, 0.0);
    for (int r = 0; r < PC; r++) {
      std::vector<double> x(xf.begin() + (size_t)r * D, xf.begin() + (size_t)(r + 1) * D);
      for (int k = 0; k < TOPK; k++) {
        const int e = pair_e[r * K1 + k];
        const auto o = expert_ref(G[e], U[e], Dn[e], x, LIMIT);
        for (int n = 0; n < D; n++) ref[(size_t)r * D + n] += pair_w[r * K1 + k] * o[n];
      }
    }
    y.resize((size_t)PC * D);
    const double err = rel_err(y, ref);
    ok &= err < 4e-3;   // f16 z / zd intermediates
    std::printf("prefill %d rows, %d pairs, %d groups: rel err %.2e (first %d rows)\n", P, np, ng, err, PC);
  }
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
