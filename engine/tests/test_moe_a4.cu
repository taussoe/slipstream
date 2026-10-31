// a4::quant_pairs + a4::down (W4A4 on native block-scaled FP4 tensor cores) vs a CPU reference computed from the same
// quantized values. Weights are packed like vpack.pack_native. One group, K = 320 (a partial last chunk).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_fp8.h>

#include "core/check.h"
#include "kernels/moe_a4.cuh"

using namespace ve;

static float e2m1(int c) { const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return (c & 8 ? -1.f : 1.f) * v[c & 7]; }
static float e4m3(uint8_t b) { __nv_fp8_e4m3 f; f.__x = b; return float(f); }

int main() {
  const int N = 256, K = 320, CNT = 37;
  std::mt19937 rng(11);
  std::vector<uint8_t> codes((size_t)N * K), sc((size_t)N * K / 16);
  for (auto& c : codes) c = rng() & 15;
  for (auto& s : sc) s = 0x30 + rng() % 16;
  const float scale2 = 0.0123f;
  // native pack: tile [16][64], lane l = 4g+t: regs (g, 8t..), (g+8, 8t..), (g, 32+8t..), (g+8, 32+8t..)
  const int KT = K / 64;
  std::vector<uint8_t> w((size_t)N * K / 2), s((size_t)N * K / 16);
  for (int mt = 0; mt < N / 16; mt++)
    for (int kt = 0; kt < KT; kt++) {
      const size_t tile = (size_t)mt * KT + kt;
      for (int l = 0; l < 32; l++) {
        const int g = l / 4, t = l % 4, rows[4] = {g, g + 8, g, g + 8}, k0[4] = {8 * t, 8 * t, 32 + 8 * t, 32 + 8 * t};
        for (int r = 0; r < 4; r++)
          for (int i = 0; i < 4; i++) {
            const size_t row = mt * 16 + rows[r], k = kt * 64 + k0[r] + 2 * i;
            w[tile * 512 + l * 16 + r * 4 + i] = codes[row * K + k] | (codes[row * K + k + 1] << 4);
          }
      }
      for (int r = 0; r < 16; r++)
        for (int b = 0; b < 4; b++) s[tile * 64 + r * 4 + b] = sc[(size_t)(mt * 16 + r) * (K / 16) + kt * 4 + b];
    }
  std::vector<__half> x((size_t)CNT * K);
  float amax = 0;
  for (auto& v : x) { const float f = std::normal_distribution<float>(0, 1)(rng); v = __float2half(f); amax = fmaxf(amax, fabsf(f)); }
  const float iscale[2] = {0.f, amax / (6.f * 448.f)};
  std::vector<int> pairs(CNT), pexp(CNT, 0);
  std::vector<float> pw(CNT);
  for (int i = 0; i < CNT; i++) { pairs[i] = i; pw[i] = 0.5f + 0.01f * i; }
  const int ng = 1, ge = 0, goff = 0, gcnt = CNT;
  uint8_t *dw, *ds, *dq, *dqs; __half* dx; float *dy, *dis, *dpw; int *dpairs, *dpexp, *dng, *dge, *dgoff, *dgcnt;
  Fp4Matrix* dm;
  VE_CUDA(cudaMalloc(&dw, w.size())); VE_CUDA(cudaMalloc(&ds, s.size()));
  VE_CUDA(cudaMalloc(&dq, (size_t)CNT * K / 2)); VE_CUDA(cudaMalloc(&dqs, (size_t)CNT * a4::qs_ld(K)));
  VE_CUDA(cudaMalloc(&dx, x.size() * 2)); VE_CUDA(cudaMalloc(&dy, (size_t)CNT * N * 4));
  VE_CUDA(cudaMalloc(&dis, 8)); VE_CUDA(cudaMalloc(&dpw, CNT * 4)); VE_CUDA(cudaMalloc(&dpairs, CNT * 4));
  VE_CUDA(cudaMalloc(&dpexp, CNT * 4)); VE_CUDA(cudaMalloc(&dng, 4)); VE_CUDA(cudaMalloc(&dge, 4));
  VE_CUDA(cudaMalloc(&dgoff, 4)); VE_CUDA(cudaMalloc(&dgcnt, 4)); VE_CUDA(cudaMalloc(&dm, sizeof(Fp4Matrix)));
  Fp4Matrix m{dw, ds, scale2, N, K};
  VE_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dis, iscale, 8, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dpw, pw.data(), CNT * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dpairs, pairs.data(), CNT * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dpexp, pexp.data(), CNT * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(dge, &ge, 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dgoff, &goff, 4, cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(dgcnt, &gcnt, 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dm, &m, sizeof m, cudaMemcpyHostToDevice));
  a4::quant_pairs<<<CNT, K / 16>>>(dx, K, 1, dpexp, dis, 1, K, dq, dqs);
  VE_CUDA(cudaFuncSetAttribute(a4::down<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::SMEM));
  a4::down<64><<<dim3(N / 128, 1), a4::MT * a4::CS * 32, a4::SMEM>>>(dm, dng, dge, dgoff, dgcnt, dpairs, dq, dqs, dis, -1, dpw, dy);
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<float> y_ref_kernel((size_t)CNT * N);
  VE_CUDA(cudaMemcpy(y_ref_kernel.data(), dy, y_ref_kernel.size() * 4, cudaMemcpyDeviceToHost));
  {   // groups of up to 128 pairs (GLM): every pair's result must be identical to the 64-row kernel
    VE_CUDA(cudaMemset(dy, 0, (size_t)CNT * N * 4));
    VE_CUDA(cudaFuncSetAttribute(a4::down<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)a4::smem<128>()));
    a4::down<128><<<dim3(N / 128, 1), a4::MT * a4::CS * 32, a4::smem<128>()>>>(dm, dng, dge, dgoff, dgcnt, dpairs, dq, dqs, dis,
                                                                             -1, dpw, dy);
    VE_CUDA(cudaDeviceSynchronize());
    std::vector<float> y128((size_t)CNT * N);
    VE_CUDA(cudaMemcpy(y128.data(), dy, y128.size() * 4, cudaMemcpyDeviceToHost));
    bool same = true; for (size_t i = 0; i < y128.size(); i++) same &= y128[i] == y_ref_kernel[i];
    std::printf("a4 down<128> == a4 down<64> (bit-identical): %s\n", same ? "yes" : "NO"); if (!same) return 1;
  }
  VE_CUDA(cudaMemset(dy, 0, (size_t)CNT * N * 4));
  a4::down_k<<<dim3((N + 128 * a4::DMB - 1) / (128 * a4::DMB), 1), a4::MT * a4::CS * 32, a4::DSMEM>>>(dm, dng, dge, dgoff, dgcnt, dpairs, dq, dqs, dis, -1, dpw, dy);
  VE_CUDA(cudaDeviceSynchronize());
  { std::vector<float> yk((size_t)CNT * N); VE_CUDA(cudaMemcpy(yk.data(), dy, yk.size() * 4, cudaMemcpyDeviceToHost));
    bool same = true; for (size_t i = 0; i < yk.size(); i++) same &= yk[i] == y_ref_kernel[i];
    std::printf("a4 down_k == a4 down (bit-identical): %s\n", same ? "yes" : "NO"); if (!same) return 1; }
  std::vector<uint8_t> q((size_t)CNT * K / 2), qs((size_t)CNT * a4::qs_ld(K));
  std::vector<float> y((size_t)CNT * N);
  VE_CUDA(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(qs.data(), dqs, qs.size(), cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
  double err = 0, rmax = 0, qerr = 0;
  for (int p = 0; p < CNT; p++)
    for (int k = 0; k < K; k++) {
      const int c = (q[(size_t)p * K / 2 + k / 2] >> (4 * (k & 1))) & 15;
      const double v = e2m1(c) * e4m3(qs[(size_t)p * a4::qs_ld(K) + k / 16]) * iscale[1];
      qerr = fmax(qerr, fabs(v - __half2float(x[(size_t)p * K + k])) / amax);
    }
  for (int p = 0; p < CNT; p++)
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int k = 0; k < K; k++) {
        const int c = (q[(size_t)p * K / 2 + k / 2] >> (4 * (k & 1))) & 15;
        acc += (double)e2m1(codes[(size_t)n * K + k]) * e4m3(sc[(size_t)n * K / 16 + k / 16]) *
               e2m1(c) * e4m3(qs[(size_t)p * a4::qs_ld(K) + k / 16]);
      }
      acc *= (double)scale2 * iscale[1] * pw[p];
      err = fmax(err, fabs(acc - y[(size_t)p * N + n])); rmax = fmax(rmax, fabs(acc));
    }
  const bool ok = err / rmax < 1e-5 && qerr < 0.2;
  std::printf("a4 down: max err / max |ref| %.2e, activation quant max err / amax %.3f -> %s\n", err / rmax, qerr, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
