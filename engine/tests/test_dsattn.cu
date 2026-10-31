// ds::sparse_attn_tc (tensor cores, prefill) against ds::sparse_attn on random inputs: rows whose window reaches into
// the ring and rows at the start of a sequence, compressed entries with gaps (-1), and no compressed entries at all.
// Prints the largest difference relative to the output's scale, and both kernels' time for a 2048-row step.
// Also ds::bf16_gemm_tc against ops::bf16_gemv_shared (+ bf16_gemv<1> for the tail rows), as Dsv41::mmbf used them,
// the decode kernels (sa_part + sa_combine) against sparse_attn, and the packed FP4 cache rows (fp4_pack_block, decoded)
// against fp4_qdq_block bit for bit.
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels/dsv41_ops.cuh"
#include "kernels/ops.cuh"

using namespace ve;
using bf16 = __nv_bfloat16;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

static std::mt19937 rng(7);
static std::vector<bf16> rnd_bf(size_t n, float s) {
  std::normal_distribution<float> d(0.f, s);
  std::vector<bf16> v(n);
  for (auto& x : v) x = __float2bfloat16(d(rng));
  return v;
}
template <class T> static T* up(const std::vector<T>& v) {
  T* p; cudaMalloc(&p, v.size() * sizeof(T)); cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return p;
}

static std::vector<uint8_t> rnd_packed(int n) {   // compressed-KV entries: random codes, e4m3 scales 0.125 .. 0.47
  std::uniform_int_distribution<int> db(0, 255), de(4 << 3, (6 << 3) - 1);
  std::vector<uint8_t> v((size_t)n * ds::CKV_B);
  for (int e = 0; e < n; e++)
    for (int i = 0; i < ds::CKV_B; i++) v[(size_t)e * ds::CKV_B + i] = (uint8_t)(i < ds::LAT / 2 ? db(rng) : de(rng));
  return v;
}

// fp4_pack_block decoded == fp4_qdq_block, for both scale kinds. grid n blocks of blk values, block 1
static __global__ void pack_check(const float* x, int blk, bool e4m3, float* qdq, float* dec) {
  float a[32], b[32];
  uint8_t codes[16], sb;
  for (int i = 0; i < blk; i++) a[i] = b[i] = x[blockIdx.x * blk + i];
  ds::fp4_qdq_block(a, blk, e4m3);
  ds::fp4_pack_block(b, blk, e4m3, codes, &sb);
  const float s = e4m3 ? ds::e4m3_val(sb) : ds::ue8m0_val(sb);
  for (int i = 0; i < blk; i++) {
    qdq[blockIdx.x * blk + i] = a[i];
    dec[blockIdx.x * blk + i] = __bfloat162float(__float2bfloat16(ds::e2m1_val(codes[i / 2] >> (4 * (i % 2))) * s));
  }
}
static int pack(int blk, bool e4m3) {
  const int n = 1 << 16;
  std::vector<float> x((size_t)n * blk);
  std::normal_distribution<float> d(0.f, 1.f);
  std::uniform_real_distribution<float> du(-30.f, 10.f);
  for (int b = 0; b < n; b++) {   // blocks over a wide range of magnitudes, some with exact zeros and negatives near 0
    const float sc = std::exp2(du(rng));
    for (int i = 0; i < blk; i++) x[(size_t)b * blk + i] = __bfloat162float(__float2bfloat16(i % 7 == 3 ? -1e-30f : d(rng) * sc));
  }
  float *dx = up(x), *q1, *q2;
  CK(cudaMalloc(&q1, x.size() * 4)); CK(cudaMalloc(&q2, x.size() * 4));
  pack_check<<<n, 1>>>(dx, blk, e4m3, q1, q2);
  CK(cudaDeviceSynchronize());
  std::vector<float> h1(x.size()), h2(x.size());
  cudaMemcpy(h1.data(), q1, x.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2.data(), q2, x.size() * 4, cudaMemcpyDeviceToHost);
  size_t bad = 0;
  for (size_t i = 0; i < x.size(); i++) bad += std::memcmp(&h1[i], &h2[i], 4) != 0;
  std::printf("pack %s/%d: %zu of %zu values differ from fp4_qdq_block\n", e4m3 ? "e4m3" : "ue8m0", blk, bad, x.size());
  cudaFree(dx); cudaFree(q1); cudaFree(q2);
  return bad != 0;
}

static int run(int R, int pos0, bool with_idx, int ncache, bool timing) {
  constexpr int NH = 32, LAT = ds::LAT;
  const int maxpos = pos0 + R + 1;
  auto q = rnd_bf((size_t)R * NH * LAT, 2.f), win = rnd_bf((size_t)R * LAT, 1.f), ring = rnd_bf((size_t)ds::RING * LAT, 1.f);
  auto cache = rnd_packed(ncache);
  std::vector<int> pos(R), idx((size_t)R * ds::ITOPK);
  for (int r = 0; r < R; r++) pos[r] = pos0 + r;
  std::uniform_int_distribution<int> di(0, ncache - 1);
  std::uniform_real_distribution<float> du(0.f, 1.f);
  for (auto& x : idx) x = du(rng) < 0.1f ? -1 : di(rng);
  std::vector<float> sink(NH);
  for (auto& x : sink) x = du(rng) * 4.f - 2.f;
  std::vector<float2> tab((size_t)maxpos * (ds::RD / 2));
  for (auto& x : tab) { const float a = du(rng) * 6.283f; x = make_float2(std::cos(a), std::sin(a)); }
  bf16 *dq = up(q), *dw = up(win), *dr = up(ring), *o1, *o2;
  uint8_t* dc = up(cache);
  int *dp = up(pos), *dx = with_idx ? up(idx) : nullptr;
  float* ds_ = up(sink);
  float2* dt = up(tab);
  CK(cudaMalloc(&o1, (size_t)R * NH * LAT * 2)); CK(cudaMalloc(&o2, (size_t)R * NH * LAT * 2));
  CK(cudaFuncSetAttribute(ds::sparse_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ds::SAT_SMEM));
  auto old = [&] { ds::sparse_attn<<<dim3(R, NH), 128>>>(dq, NH, dw, dr, dp, dx, dc, ds_, dt, o1); };
  auto tc = [&] { ds::sparse_attn_tc<<<R, 256, ds::SAT_SMEM>>>(dq, dw, dr, dp, dx, dc, ds_, dt, o2); };
  old(); tc();
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<bf16> h1((size_t)R * NH * LAT), h2(h1.size());
  cudaMemcpy(h1.data(), o1, h1.size() * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2.data(), o2, h2.size() * 2, cudaMemcpyDeviceToHost);
  double mx = 0, md = 0, sd = 0;
  for (size_t i = 0; i < h1.size(); i++) {
    const double a = __bfloat162float(h1[i]), b = __bfloat162float(h2[i]);
    mx = std::max(mx, std::fabs(a)); md = std::max(md, std::fabs(a - b)); sd += (a - b) * (a - b);
  }
  std::printf("R %4d pos0 %5d idx %d: max |o| %.4f, max diff %.5f (%.2e rel), rms diff %.2e\n", R, pos0, (int)with_idx, mx,
              md, md / mx, std::sqrt(sd / h1.size()));
  if (R > 16) {   // the grouped f16 output (wo_a's input) == group_rows of the bf16 output
    __half *g1, *g2;
    CK(cudaMalloc(&g1, (size_t)R * NH * LAT * 2)); CK(cudaMalloc(&g2, (size_t)R * NH * LAT * 2));
    ds::group_rows<<<dim3(R, NH / 8), 256>>>(o2, R, NH / 8, g1);
    ds::sparse_attn_tc<<<R, 256, ds::SAT_SMEM>>>(dq, dw, dr, dp, dx, dc, ds_, dt, o2, g2);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<__half> a((size_t)R * NH * LAT), b(a.size());
    cudaMemcpy(a.data(), g1, a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), g2, b.size() * 2, cudaMemcpyDeviceToHost);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); i++) bad += std::memcmp(&a[i], &b[i], 2) != 0;
    std::printf("  grouped output: %zu of %zu differ from group_rows\n", bad, a.size());
    if (bad) md = mx;
    cudaFree(g1); cudaFree(g2);
  }
  if (R <= 16) {   // the decode kernels
    const int nc = (ds::WIN + (with_idx ? ds::ITOPK : 0)) / ds::SA_CH;
    float* part; float2* ml;
    CK(cudaMalloc(&part, (size_t)R * NH * nc * LAT * 4)); CK(cudaMalloc(&ml, (size_t)R * NH * nc * 8));
    ds::sa_part<<<dim3(R, nc, NH / ds::SA_HG), 256>>>(dq, NH, dw, dr, dp, dx, dc, nc, part, ml);
    ds::sa_combine<<<dim3(R, NH), 128>>>(part, ml, NH, nc, ds_, dp, dt, o2);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaMemcpy(h2.data(), o2, h2.size() * 2, cudaMemcpyDeviceToHost);
    {   // sa_part32 == sa_part bit for bit
      std::vector<bf16> h3(h2.size());
      ds::sa_part32<<<dim3(R, nc, NH / 32), 256>>>(dq, NH, dw, dr, dp, dx, dc, nc, part, ml);
      ds::sa_combine<<<dim3(R, NH), 128>>>(part, ml, NH, nc, ds_, dp, dt, o2);
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      cudaMemcpy(h3.data(), o2, h3.size() * 2, cudaMemcpyDeviceToHost);
      size_t bad = 0;
      for (size_t i = 0; i < h3.size(); i++) bad += std::memcmp(&h2[i], &h3[i], 2) != 0;
      std::printf("  sa_part32: %zu of %zu differ from sa_part\n", bad, h3.size());
      if (bad) md = mx;
    }
    double dd = 0;
    for (size_t i = 0; i < h1.size(); i++) dd = std::max(dd, (double)std::fabs(__bfloat162float(h1[i]) - __bfloat162float(h2[i])));
    std::printf("  decode sa_part + sa_combine: max diff %.5f (%.2e rel)\n", dd, dd / mx);
    {   // the split TC kernel + sa_combine against sa_part32 + sa_combine (values and time)
      float* part2; float2* ml2;
      CK(cudaMalloc(&part2, (size_t)R * NH * 20 * LAT * 4)); CK(cudaMalloc(&ml2, (size_t)R * NH * 20 * 8));
      auto t32 = [&] {
        ds::sa_part32<<<dim3(R, nc, NH / 32), 256>>>(dq, NH, dw, dr, dp, dx, dc, nc, part, ml);
        ds::sa_combine<<<dim3(R, NH), 128>>>(part, ml, NH, nc, ds_, dp, dt, o2);
      };
      for (int S : {1, 2, 4, 5, 8, 10, 20}) {
        auto tcs = [&] {
          ds::sparse_attn_tc<<<dim3(R, S), 256, ds::SAT_SMEM>>>(dq, dw, dr, dp, dx, dc, ds_, dt, o2, nullptr, part2, ml2);
          ds::sa_combine<<<dim3(R, NH), 128>>>(part2, ml2, NH, S, ds_, dp, dt, o2);
        };
        tcs();
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<bf16> h4(h2.size());
        cudaMemcpy(h4.data(), o2, h4.size() * 2, cudaMemcpyDeviceToHost);
        double d4 = 0, s4 = 0;
        for (size_t i = 0; i < h4.size(); i++) {
          const double e = std::fabs(__bfloat162float(h4[i]) - __bfloat162float(h2[i]));
          d4 = std::max(d4, e); s4 += e * e;
        }
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        float ms[2];
        for (int k = 0; k < 2; k++) {
          for (int it = 0; it < 3; it++) { if (k) tcs(); else t32(); }
          cudaEventRecord(a);
          for (int it = 0; it < 50; it++) { if (k) tcs(); else t32(); }
          cudaEventRecord(b); cudaEventSynchronize(b);
          cudaEventElapsedTime(&ms[k], a, b);
        }
        std::printf("  split TC S=%2d: max diff vs sa_part %.5f (%.2e rel, rms %.2e); %.1f us vs sa_part32 %.1f us\n", S, d4,
                    d4 / mx, std::sqrt(s4 / h4.size()), ms[1] * 20, ms[0] * 20);
        if (d4 / mx >= 2e-2) md = mx;
      }
      cudaFree(part2); cudaFree(ml2);
    }
    cudaFree(part); cudaFree(ml);
    if (dd / mx >= 2e-2) md = mx;
  }
  if (timing) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int k = 0; k < 2; k++) {
      cudaEventRecord(a);
      for (int it = 0; it < 5; it++) { if (k) tc(); else old(); }
      cudaEventRecord(b); cudaEventSynchronize(b);
      float ms; cudaEventElapsedTime(&ms, a, b);
      std::printf("  %s: %.3f ms per %d-row step\n", k ? "sparse_attn_tc" : "sparse_attn   ", ms / 5, R);
    }
  }
  cudaFree(dq); cudaFree(dw); cudaFree(dr); cudaFree(dc); cudaFree(o1); cudaFree(o2); cudaFree(dp); cudaFree(dx);
  cudaFree(ds_); cudaFree(dt);
  return md / mx < 2e-2 ? 0 : 1;
}

// index_scores_tc against index_scores (every visible position): T keys of ratio `ratio`, R rows at pos0 ..
static int index(int R, int pos0, int ratio, bool timing) {
  constexpr int IH = ds::IH, IHD = ds::IHD;
  const int T = (pos0 + R) / ratio, ld = T;
  std::uniform_int_distribution<int> db(0, 255), de(120, 126);
  std::vector<uint8_t> kq((size_t)T * ds::IKQ_B), ks((size_t)T * ds::IKS_B);
  for (auto& x : kq) x = (uint8_t)db(rng);
  for (auto& x : ks) x = (uint8_t)de(rng);
  auto q = rnd_bf((size_t)R * IH * IHD, 1.f);
  std::vector<float> wh((size_t)R * IH);
  std::normal_distribution<float> dn(0.f, 1.f);
  for (auto& x : wh) x = dn(rng);
  std::vector<int> pos(R);
  for (int r = 0; r < R; r++) pos[r] = pos0 + r;
  const int Th[1] = {T};
  bf16* dq = up(q);
  uint8_t *dkq = up(kq), *dks = up(ks), *qc, *qe;
  float* dwh = up(wh);
  int *dp = up(pos), *dT = up(std::vector<int>(Th, Th + 1));
  float *s1, *s2;
  CK(cudaMalloc(&qc, (size_t)R * IH * IHD)); CK(cudaMalloc(&qe, (size_t)R * IH * 4));
  CK(cudaMalloc(&s1, (size_t)R * ld * 4)); CK(cudaMalloc(&s2, (size_t)R * ld * 4));
  ds::fp4q32_rows<<<R * IH, 4>>>(dq, qc, qe);
  const float wscale = 1.f / std::sqrt((float)IHD) / std::sqrt((float)IH);
  const int ntile = (ld + ds::IXT_N - 1) / ds::IXT_N, gy = std::max(1, (ntile + 7) / 8);
  auto old = [&] { ds::index_scores<<<dim3(R, (ld + 127) / 128), 128>>>(dq, dkq, dks, dwh, wscale, dp, ratio, dT, ld, nullptr, s1); };
  auto tc = [&] {
    ds::index_scores_tc<<<dim3((R + ds::IXT_R - 1) / ds::IXT_R, gy), 256>>>(qc, qe, dkq, dks, dwh, wscale, dp, R, ratio, dT, ld, s2);
  };
  old(); tc();
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<float> h1((size_t)R * ld), h2(h1.size());
  cudaMemcpy(h1.data(), s1, h1.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2.data(), s2, h2.size() * 4, cudaMemcpyDeviceToHost);
  size_t diff = 0, fin = 0, infbad = 0;
  double md = 0, mx = 0;
  for (size_t i = 0; i < h1.size(); i++) {
    if (std::isinf(h1[i]) || std::isinf(h2[i])) { infbad += h1[i] != h2[i]; continue; }
    fin++;
    mx = std::max(mx, (double)std::fabs(h1[i]));
    if (h1[i] != h2[i]) { diff++; md = std::max(md, (double)std::fabs(h1[i] - h2[i])); }
  }
  std::printf("index R %4d pos0 %6d ratio %d: %zu finite, %zu differ (max %.3g of max |s| %.3g), %zu -inf mismatches\n", R,
              pos0, ratio, fin, diff, md, mx, infbad);
  {   // candidate slots: index_scores with keep against index_scores_tcc (random ascending blocks, a -1 tail)
    constexpr int NS = ds::CTOPK * ds::CBLK;
    std::vector<int> keep((size_t)R * ds::CTOPK);
    const int nbv = (T + ds::CBLK - 1) / ds::CBLK;
    for (int r = 0; r < R; r++) {
      int n = std::min(ds::CTOPK, nbv) - (r % 3) * 37;
      std::vector<int> all(nbv);
      for (int i = 0; i < nbv; i++) all[i] = i;
      std::shuffle(all.begin(), all.end(), rng);
      if (n < 0) n = 0;
      std::sort(all.begin(), all.begin() + n);
      for (int i = 0; i < ds::CTOPK; i++) keep[(size_t)r * ds::CTOPK + i] = i < n ? all[i] : -1;
    }
    int* dk = up(keep);
    float *c1, *c2;
    CK(cudaMalloc(&c1, (size_t)R * NS * 4)); CK(cudaMalloc(&c2, (size_t)R * NS * 4));
    CK(cudaFuncSetAttribute(ds::index_scores_tcc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ds::IXC_SMEM));
    auto co = [&] { ds::index_scores<<<dim3(R, NS / 128), 128>>>(dq, dkq, dks, dwh, wscale, dp, ratio, dT, NS, dk, c1); };
    auto ct = [&] {
      ds::index_scores_tcc<<<dim3((R + ds::IXT_R - 1) / ds::IXT_R, 8), 256, ds::IXC_SMEM>>>(qc, qe, dkq, dks, dwh, wscale, dp, R,
                                                                                         ratio, dk, NS, c2);
    };
    co(); ct();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> g1((size_t)R * NS), g2(g1.size());
    cudaMemcpy(g1.data(), c1, g1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g2.data(), c2, g2.size() * 4, cudaMemcpyDeviceToHost);
    size_t cd = 0, cf = 0, ci = 0;
    for (size_t i = 0; i < g1.size(); i++) {
      if (std::isinf(g1[i]) || std::isinf(g2[i])) { ci += g1[i] != g2[i]; continue; }
      cf++; cd += g1[i] != g2[i];
    }
    std::printf("  candidates: %zu finite, %zu differ, %zu -inf mismatches\n", cf, cd, ci);
    if (ci || cd * 1000 > cf) infbad++;
    if (timing) {
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
      for (int k = 0; k < 2; k++) {
        cudaEventRecord(a);
        for (int it = 0; it < 3; it++) { if (k) ct(); else co(); }
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        std::printf("  %s: %.3f ms\n", k ? "index_scores_tcc   " : "index_scores (keep)", ms / 3);
      }
    }
    cudaFree(dk); cudaFree(c1); cudaFree(c2);
  }
  if (timing) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int k = 0; k < 2; k++) {
      cudaEventRecord(a);
      for (int it = 0; it < 3; it++) { if (k) tc(); else old(); }
      cudaEventRecord(b); cudaEventSynchronize(b);
      float ms; cudaEventElapsedTime(&ms, a, b);
      std::printf("  %s: %.3f ms\n", k ? "index_scores_tc" : "index_scores   ", ms / 3);
    }
  }
  cudaFree(dq); cudaFree(dkq); cudaFree(dks); cudaFree(qc); cudaFree(qe); cudaFree(dwh); cudaFree(dp); cudaFree(dT);
  cudaFree(s1); cudaFree(s2);
  return infbad == 0 && diff * 1000 <= fin ? 0 : 1;   // ulp-level head-sum order differences only
}

static int gemm(int R, int N, int K, bool timing) {
  auto w = rnd_bf((size_t)N * K, 0.05f), xb = rnd_bf((size_t)R * K, 1.f);
  std::vector<__half> x(xb.size());
  for (size_t i = 0; i < x.size(); i++) x[i] = __float2half(__bfloat162float(xb[i]));
  bf16* dw = up(w);
  __half* dx = up(x);
  float *y1, *y2;
  CK(cudaMalloc(&y1, (size_t)R * N * 4)); CK(cudaMalloc(&y2, (size_t)R * N * 4));
  auto old = [&] {
    int r0 = 0;
    for (; r0 + 32 <= R; r0 += 32) ops::bf16_gemv_shared<32><<<(N + 7) / 8, 256>>>(dw, dx + (size_t)r0 * K, y1 + (size_t)r0 * N, N, K);
    for (; r0 < R; r0++) ops::bf16_gemv<1><<<(N + 7) / 8, 256>>>(dw, dx + (size_t)r0 * K, y1 + (size_t)r0 * N, N, K);
  };
  auto tc = [&] { ds::bf16_gemm_tc<<<dim3((N + ds::BG_N - 1) / ds::BG_N, (R + ds::BG_M - 1) / ds::BG_M), 256>>>(dw, dx, y2, R, N, K); };
  old(); tc();
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<float> h1((size_t)R * N), h2(h1.size());
  cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2.data(), y2, h2.size() * 4, cudaMemcpyDeviceToHost);
  double mx = 0, md = 0;
  for (size_t i = 0; i < h1.size(); i++) { mx = std::max(mx, (double)std::fabs(h1[i])); md = std::max(md, (double)std::fabs(h1[i] - h2[i])); }
  std::printf("gemm R %4d N %3d K %d: max |y| %.4f, max diff %.2e (%.2e rel)\n", R, N, K, mx, md, md / mx);
  if (timing) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int k = 0; k < 2; k++) {
      cudaEventRecord(a);
      for (int it = 0; it < 5; it++) { if (k) tc(); else old(); }
      cudaEventRecord(b); cudaEventSynchronize(b);
      float ms; cudaEventElapsedTime(&ms, a, b);
      std::printf("  %s: %.3f ms\n", k ? "bf16_gemm_tc     " : "bf16_gemv_shared ", ms / 5);
    }
  }
  cudaFree(dw); cudaFree(dx); cudaFree(y1); cudaFree(y2);
  return md / mx < 1e-4 ? 0 : 1;
}

int main() {
  int bad = 0;
  bad += gemm(1000, 32, 5120, false);
  bad += gemm(4096, 384, 5120, true);
  bad += gemm(4096, 512, 5120, true);
  bad += index(37, 3000, 1, false);
  bad += index(16, 100, 2, false);
  bad += index(1024, 31744, 1, true);
  bad += pack(16, true);
  bad += pack(32, false);
  bad += run(4, 50, true, 30, false);        // decode rows
  bad += run(8, 3000, true, 1500, false);
  bad += run(1, 200000, true, 100000, false);
  bad += run(4, 200000, true, 100000, false);
  bad += run(6, 200000, true, 100000, false);
  bad += run(16, 200000, true, 100000, false);
  bad += run(64, 0, false, 64, false);       // sequence start: windows shorter than 128, no compressed entries
  bad += run(64, 0, true, 32, false);
  bad += run(200, 3000, true, 1500, false);  // windows into the ring
  bad += run(2048, 6000, true, 3000, true);
  std::printf(bad ? "FAIL\n" : "OK\n");
  return bad;
}
