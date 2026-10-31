// Decode / verify MoE in isolation, GLM-5.3 TP2 shapes (D 4096, inter 1024 per rank, 289 experts incl. the shared one):
// NVFP4 native (fp4_moe_gate_up / fp4_moe_down + reduce_row_slots) vs EXL3 4 bpw (kernels/exl3.cuh, 5 kernels).
// Random weights / routing, a fresh random expert union per iteration (weights >> L2). Per-kernel and total times.
//   bench_x3dec [iters=200]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/ops.cuh"

using namespace ve;

constexpr int D = 4096, I = 1024, E = 289, TOPK = 8, K1 = TOPK + 1;

static int g_bits = 4;

struct Timer {
  cudaEvent_t a, b;
  Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
};

template <int R>
static void run(int S, int iters, const Fp4Matrix* d_fp4, const exl3::Mat* d_x3, std::mt19937& rng) {
  const int max_slots = R * TOPK + 1;
  std::vector<int> slot_e(max_slots), row_slot(R * K1);
  std::vector<float> slot_w((size_t)max_slots * R, 0.1f);
  int *d_se, *d_ns, *d_rs; float *d_sw, *d_part, *d_y, *d_z; __half *d_x, *d_h, *d_xh;
  VE_CUDA(cudaMalloc(&d_se, max_slots * 4)); VE_CUDA(cudaMalloc(&d_ns, 4)); VE_CUDA(cudaMalloc(&d_rs, R * K1 * 4));
  VE_CUDA(cudaMalloc(&d_sw, max_slots * R * 4)); VE_CUDA(cudaMalloc(&d_part, (size_t)max_slots * R * D * 4));
  VE_CUDA(cudaMalloc(&d_y, (size_t)R * D * 4)); VE_CUDA(cudaMalloc(&d_z, (size_t)max_slots * 2 * R * I * 4));
  VE_CUDA(cudaMalloc(&d_x, (size_t)R * D * 2)); VE_CUDA(cudaMalloc(&d_h, (size_t)max_slots * R * I * 2));
  VE_CUDA(cudaMalloc(&d_xh, (size_t)max_slots * 2 * R * D * 2));
  VE_CUDA(cudaMemset(d_x, 0, (size_t)R * D * 2));
  VE_CUDA(cudaMemcpy(d_ns, &S, 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d_sw, slot_w.data(), slot_w.size() * 4, cudaMemcpyHostToDevice));
  // per iteration: a fresh union of S experts (shared expert last), rows spread over the slots
  std::vector<std::vector<int>> unions(iters);
  for (auto& u : unions) {
    std::vector<int> p(E - 1);
    for (int e = 0; e < E - 1; e++) p[e] = e;
    std::shuffle(p.begin(), p.end(), rng);
    u.assign(p.begin(), p.begin() + S - 1);
    u.push_back(E - 1);
    u.resize(max_slots, 0);
  }
  for (int r = 0; r < R; r++) for (int k = 0; k < K1; k++) row_slot[r * K1 + k] = k == TOPK ? S - 1 : (r * TOPK + k) % (S - 1);
  VE_CUDA(cudaMemcpy(d_rs, row_slot.data(), row_slot.size() * 4, cudaMemcpyHostToDevice));
  std::vector<int*> d_unions(iters);
  for (int i = 0; i < iters; i++) {
    VE_CUDA(cudaMalloc(&d_unions[i], max_slots * 4));
    VE_CUDA(cudaMemcpy(d_unions[i], unions[i].data(), max_slots * 4, cudaMemcpyHostToDevice));
  }
  const exl3::Mat *G = d_x3, *U = d_x3 + E, *Dn = d_x3 + 2 * E;
  int *d_cnt, *d_rows, *d_jpos;   // the union's rows (every slot all R rows here: a dense upper bound)
  VE_CUDA(cudaMalloc(&d_cnt, max_slots * 4)); VE_CUDA(cudaMalloc(&d_rows, max_slots * R * 4)); VE_CUDA(cudaMalloc(&d_jpos, R * K1 * 4));
  {
    std::vector<int> c(max_slots, R), rw((size_t)max_slots * R), jp(R * K1);
    for (int s = 0; s < max_slots; s++) for (int r = 0; r < R; r++) rw[s * R + r] = r;
    for (int r = 0; r < R; r++) for (int k = 0; k < K1; k++) jp[r * K1 + k] = r;
    VE_CUDA(cudaMemcpy(d_cnt, c.data(), c.size() * 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(d_rows, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(d_jpos, jp.data(), jp.size() * 4, cudaMemcpyHostToDevice));
  }
  Timer t;
  auto time = [&](auto&& f) {
    for (int i = 0; i < 5; i++) f(d_unions[i % iters]);
    cudaEventRecord(t.a);
    for (int i = 0; i < iters; i++) f(d_unions[i]);
    cudaEventRecord(t.b);
    cudaEventSynchronize(t.b);
    float ms; cudaEventElapsedTime(&ms, t.a, t.b);
    return ms * 1e3 / iters;   // us
  };
  const double fp4_bytes = (double)S * (2.0 * I * D + (double)D * I) * (0.5 + 1.0 / 16), x3_bytes = (double)S * 3.0 * I * D * 0.5 * g_bits / 4;
  const float f_gu = time([&](int* se) {
    fp4_moe_gate_up<R, true><<<dim3(2 * I / 16, max_slots), FP4_THREADS, fp4_smem<R>()>>>(d_fp4, se, d_ns, d_x, d_h, I, 10.f); });
  const float f_dn = time([&](int* se) {
    fp4_moe_down<R, true><<<dim3(D / 16, max_slots), FP4_THREADS, fp4_smem<R>()>>>(d_fp4 + E, se, d_ns, d_h, d_sw, d_part); });
  const float f_red = time([&](int*) { ops::reduce_row_slots<<<dim3(D / 256, R), 256>>>(d_part, d_rs, d_y, R, D, K1); });
  const float x_in = time([&](int* se) { exl3::had_in<R><<<dim3(max_slots, R), 256>>>(G, U, se, d_ns, -1, d_x, d_xh, D, d_cnt, d_rows); });
  auto gu = [&](auto ntb) {
    constexpr int NTB = decltype(ntb)::value;
    return time([&](int* se) {
      exl3::gemv<R, NTB><<<dim3(2 * I / 16 / NTB, max_slots), exl3::KW * 32>>>(G, U, se, d_ns, -1, d_xh, d_z, D, I, d_cnt); });
  };
  auto dn = [&](auto ntb) {
    constexpr int NTB = decltype(ntb)::value;
    return time([&](int* se) {
      exl3::gemv<R, NTB><<<dim3(D / 16 / NTB, max_slots), exl3::KW * 32>>>(Dn, nullptr, se, d_ns, -1, d_h, d_part, I, D, d_cnt); });
  };
  auto guc = [&](auto ntb) {   // column-group layout (contiguous stream per block)
    constexpr int NTB = decltype(ntb)::value;
    return time([&](int* se) {
      exl3::gemv<R, NTB, 8 / NTB, true><<<dim3(2 * I / 16 / NTB, max_slots), exl3::KW * 32>>>(G, U, se, d_ns, -1, d_xh, d_z, D, I, d_cnt); });
  };
  auto dnc = [&](auto ntb) {
    constexpr int NTB = decltype(ntb)::value;
    return time([&](int* se) {
      exl3::gemv<R, NTB, 8 / NTB, true><<<dim3(D / 16 / NTB, max_slots), exl3::KW * 32>>>(Dn, nullptr, se, d_ns, -1, d_h, d_part, I, D, d_cnt); });
  };
  std::printf("R %2d column-group layout ntb 2/4: gu %6.1f %6.1f  dn %6.1f %6.1f us\n", R, guc(std::integral_constant<int, 2>{}),
              guc(std::integral_constant<int, 4>{}), dnc(std::integral_constant<int, 2>{}), dnc(std::integral_constant<int, 4>{}));
  const float g1 = gu(std::integral_constant<int, 1>{}), g2 = gu(std::integral_constant<int, 2>{}), g4 = gu(std::integral_constant<int, 4>{});
  const float d1 = dn(std::integral_constant<int, 1>{}), d2 = dn(std::integral_constant<int, 2>{}), d4 = dn(std::integral_constant<int, 4>{});
  std::printf("R %2d ntb 1/2/4: gu %6.1f %6.1f %6.1f  dn %6.1f %6.1f %6.1f us\n", R, g1, g2, g4, d1, d2, d4);
  const float x_gu = std::min({g1, g2, g4});
  const float x_mid = time([&](int* se) {
    exl3::mid<R><<<dim3(max_slots, R), 32 * I / 128>>>(G, U, Dn, se, d_ns, -1, d_z, d_h, I, 10.f, d_cnt); });
  const float x_dn = std::min({d1, d2, d4});
  const float x_post = time([&](int* se) { exl3::post<R><<<dim3(D / 1024, R), 256>>>(Dn, se, -1, d_part, d_rs, d_sw, d_y, D, K1, d_jpos); });
  const float f_tot = f_gu + f_dn + f_red, x_tot = x_in + x_gu + x_mid + x_dn + x_post;
  std::printf("R %2d S %3d | FP4 gu %6.1f dn %6.1f red %4.1f = %6.1f us (%5.0f GB/s) | EXL3 in %4.1f gu %6.1f mid %4.1f dn %6.1f "
              "post %4.1f = %6.1f us (gu %3.0f dn %3.0f GB/s) | %+.1f%%\n",
              R, S, f_gu, f_dn, f_red, f_tot, fp4_bytes / (f_gu + f_dn) / 1e3, x_in, x_gu, x_mid, x_dn, x_post, x_tot,
              x3_bytes * 2 / 3 / x_gu / 1e3, x3_bytes / 3 / x_dn / 1e3, (x_tot / f_tot - 1) * 100);
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  const int bits = argc > 2 ? std::atoi(argv[2]) : 4;   // EXL3 bits per weight (3: 24-word tiles)
  const size_t mw = (size_t)I * D * bits / 32;         // words per expert matrix
  g_bits = bits;
  std::mt19937 rng(5);
  // weights: every expert its own random bytes (realistic footprint: 289 x 6.75 MB FP4 + 289 x 6 MB EXL3)
  const size_t gu_w = (size_t)2 * I * D / 2, gu_s = gu_w / 8, dn_w = (size_t)D * I / 2, dn_s = dn_w / 8, per = gu_w + gu_s + dn_w + dn_s;
  uint8_t* wb; VE_CUDA(cudaMalloc(&wb, per * E));
  uint32_t* tb; VE_CUDA(cudaMalloc(&tb, (size_t)3 * I * D / 2 * E));
  float* sb; VE_CUDA(cudaMalloc(&sb, (size_t)(2 * (D + I) + I + D) * 4));
  {
    std::vector<uint8_t> h(per * E);
    for (auto& b : h) b = (uint8_t)((rng() & 0x77) | 0x30);
    VE_CUDA(cudaMemcpy(wb, h.data(), h.size(), cudaMemcpyHostToDevice));
    std::vector<uint32_t> t((size_t)3 * I * D / 8 * E);
    for (auto& w : t) w = rng();
    VE_CUDA(cudaMemcpy(tb, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> s(2 * (D + I) + I + D, 0.01f);
    VE_CUDA(cudaMemcpy(sb, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  }
  std::vector<Fp4Matrix> f(2 * E);
  std::vector<exl3::Mat> x(3 * E);
  for (int e = 0; e < E; e++) {
    uint8_t* b = wb + per * e;
    f[e] = Fp4Matrix{b, b + gu_w, 0.01f, 2 * I, D};
    f[E + e] = Fp4Matrix{b + gu_w + gu_s, b + gu_w + gu_s + dn_w, 0.01f, D, I};
    uint32_t* t = tb + 3 * mw * e;
    x[e] = {t, sb, sb + D, bits};
    x[E + e] = {t + mw, sb, sb + D, bits};
    x[2 * E + e] = {t + 2 * mw, sb, sb + I, bits};
  }
  Fp4Matrix* d_f; exl3::Mat* d_x;
  VE_CUDA(cudaMalloc(&d_f, f.size() * sizeof(Fp4Matrix))); VE_CUDA(cudaMalloc(&d_x, x.size() * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(d_f, f.data(), f.size() * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(d_x, x.data(), x.size() * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
#define VE_ATTR(RR)                                                                                                  \
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_gate_up<RR, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fp4_smem<RR>())); \
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_down<RR, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fp4_smem<RR>()));
  VE_ATTR(1) VE_ATTR(4) VE_ATTR(8) VE_ATTR(16)
  // expert-union sizes (incl. the shared slot) as measured on GLM text (VE_UNION_STATS): ~9 / 26 / 41 / 66
  run<1>(9, iters, d_f, d_x, rng);
  run<4>(26, iters, d_f, d_x, rng);
  run<8>(41, iters, d_f, d_x, rng);
  run<16>(66, iters, d_f, d_x, rng);
  return 0;
}
