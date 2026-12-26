// EXL3 trellis decoding at 2, 3 and 4 bits per weight against a CPU reference written from the spec
// (research/15-exl3-spec.md 4.1-4.4: MSB-first ring of 256 * K bits per tile, 16-bit window ending at bit (p + 1) K,
// mcg codebook, tensor-core position order). One expert, random tiles and inputs; checks the decode GEMV (R = 1 and
// R = 5) and the prefill grouped GEMMs (gemm_groups4; gemm_groups4_f8, lossy: e4m3 inputs and weights) for z = x . Q.
//   test_x3bits
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"
#include "kernels/moe_grouped.cuh"

using namespace ve;

static float mcg_cpu(uint32_t state) {
  uint32_t x = state * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFF)), hi = __ushort_as_half((unsigned short)(x >> 16));
  return __half2float(__float2half(__half2float(lo) + __half2float(hi)));
}

// Q [K][N] of tiles [K/16][N/16][4 * bits_x2] uint32 (spec 4.4 + half-bit 25=2.5 bpw, 35=3.5 bpw)
static std::vector<float> decode_cpu(const std::vector<uint32_t>& tr, int K, int N, int bits) {
  std::vector<float> Q((size_t)K * N);
  const int bx2 = bits == 25 ? 5 : (bits == 35 ? 7 : 2 * bits);
  const int ka = bx2 / 2, half = bx2 & 1;
  const int TW = 4 * bx2, RB = 128 * bx2;
  for (int kt = 0; kt < K / 16; kt++)
    for (int nt = 0; nt < N / 16; nt++) {
      const uint32_t* w = &tr[((size_t)kt * (N / 16) + nt) * TW];
      for (int p = 0; p < 256; p++) {
        const int e = (p + 1) * ka + (half ? ((p + 1) >> 1) : 0);
        uint32_t st = 0;
        for (int g = e - 16; g < e; g++) {
          const int gg = (g % RB + RB) % RB;
          st = (st << 1) | ((w[gg >> 5] >> (31 - (gg & 31))) & 1u);
        }
        const int L = p / 8, j = p % 8;
        const int r = 2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1), c = L / 4 + 8 * (j >> 2);
        Q[(size_t)(kt * 16 + r) * N + nt * 16 + c] = mcg_cpu(st);
      }
    }
  return Q;
}

template <int R>
static double check_gemv(const exl3::Mat* dm, const std::vector<float>& Q, int K, int N, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__half> x((size_t)R * K);
  for (auto& v : x) v = __float2half(nd(rng));
  __half* dx; float* dz; int *dse, *dns, *dcnt;
  VE_CUDA(cudaMalloc(&dx, x.size() * 2)); VE_CUDA(cudaMalloc(&dz, (size_t)R * N * 4));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  const int se = 0, ns = 1, cnt = R;
  VE_CUDA(cudaMalloc(&dse, 4)); VE_CUDA(cudaMalloc(&dns, 4)); VE_CUDA(cudaMalloc(&dcnt, 4));
  VE_CUDA(cudaMemcpy(dse, &se, 4, cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(dns, &ns, 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dcnt, &cnt, 4, cudaMemcpyHostToDevice));
  exl3::gemv<R, 2><<<dim3(N / 16 / 2, 1), exl3::KW * 32>>>(dm, nullptr, dse, dns, -1, dx, dz, K, N, dcnt);
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<float> z((size_t)R * N);
  VE_CUDA(cudaMemcpy(z.data(), dz, z.size() * 4, cudaMemcpyDeviceToHost));
  double se2 = 0, ss = 0;
  for (int r = 0; r < R; r++)
    for (int n = 0; n < N; n++) {
      double ref = 0;
      for (int k = 0; k < K; k++) ref += (double)__half2float(x[(size_t)r * K + k]) * Q[(size_t)k * N + n];
      se2 += (z[(size_t)r * N + n] - ref) * (z[(size_t)r * N + n] - ref); ss += ref * ref;
    }
  cudaFree(dx); cudaFree(dz); cudaFree(dse); cudaFree(dns); cudaFree(dcnt);
  return std::sqrt(se2 / ss);
}

static double check_gemm(const exl3::Mat* dm, const std::vector<float>& Q, int K, int N, std::mt19937& rng, bool f8) {
  // 70 pairs routed to expert 0 (two groups of <= 64): z[pair][N] f16 = xh[pair][K] . Q
  const int np = 70;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__half> x((size_t)np * K);
  for (auto& v : x) v = __float2half(nd(rng));
  std::vector<int> pe(np, 0);
  __half *dx, *dz; int *dpe, *dng, *dge, *dgo, *dgc, *dpl;
  VE_CUDA(cudaMalloc(&dx, x.size() * 2)); VE_CUDA(cudaMalloc(&dz, (size_t)np * N * 2));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dpe, np * 4)); VE_CUDA(cudaMemcpy(dpe, pe.data(), np * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dng, 4)); VE_CUDA(cudaMalloc(&dge, np * 4)); VE_CUDA(cudaMalloc(&dgo, np * 4));
  VE_CUDA(cudaMalloc(&dgc, np * 4)); VE_CUDA(cudaMalloc(&dpl, np * 4));
  moe::build_groups<<<1, 1024>>>(dpe, np, 1, dng, dge, dgo, dgc, dpl, 64, -1);
  if (f8) {   // the inputs in e4m3 with a scale per row (as quant_rows_f8 in the engine's FP8 prefill)
    uint8_t* dq; float* ds;
    VE_CUDA(cudaMalloc(&dq, (size_t)np * K)); VE_CUDA(cudaMalloc(&ds, np * 4));
    exl3::quant_rows_f8<<<np, 256>>>(dx, K, dq, ds);
    constexpr int sm = exl3::g4f8_smem<64, 16, 64, 3>();
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4_f8<64, 8, 2, 64, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    exl3::gemm_groups4_f8<64, 8, 2, 64, 3><<<dim3(N / 16 / 16, 4), 256, sm>>>(dm, nullptr, dng, dge, dgo, dgc, dpl, -1, dq, ds, dz, K, N);
    VE_CUDA(cudaDeviceSynchronize());
    cudaFree(dq); cudaFree(ds);
  } else {
    constexpr int sm = exl3::g4_smem<64, 16, 64, 4>();
    VE_CUDA(cudaFuncSetAttribute(exl3::gemm_groups4<64, 8, 2, 64, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    exl3::gemm_groups4<64, 8, 2, 64, 4><<<dim3(N / 16 / 16, 4), 256, sm>>>(dm, nullptr, dng, dge, dgo, dgc, dpl, -1, dx, dz, K, N);
  }
  VE_CUDA(cudaDeviceSynchronize());
  std::vector<__half> z((size_t)np * N);
  VE_CUDA(cudaMemcpy(z.data(), dz, z.size() * 2, cudaMemcpyDeviceToHost));
  double se2 = 0, ss = 0;
  for (int r = 0; r < np; r++)
    for (int n = 0; n < N; n++) {
      double ref = 0;
      for (int k = 0; k < K; k++) ref += (double)__half2float(x[(size_t)r * K + k]) * Q[(size_t)k * N + n];
      const double d = __half2float(z[(size_t)r * N + n]) - ref;
      se2 += d * d; ss += ref * ref;
    }
  return std::sqrt(se2 / ss);
}

int main() {
  std::mt19937 rng(3);
  const int K = 512, N = 256;
  bool ok = true;
  for (int bits : {4, 35, 3, 25, 2}) {
    const int bx2 = bits == 25 ? 5 : (bits == 35 ? 7 : 2 * bits);
    std::vector<uint32_t> tr((size_t)K / 16 * N / 16 * 4 * bx2);
    for (auto& w : tr) w = rng();
    const std::vector<float> Q = decode_cpu(tr, K, N, bits);
    uint32_t* dtr; float* ds;
    VE_CUDA(cudaMalloc(&dtr, tr.size() * 4)); VE_CUDA(cudaMemcpy(dtr, tr.data(), tr.size() * 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMalloc(&ds, (size_t)(K + N) * 4));
    exl3::Mat m{dtr, ds, ds, bits};
    exl3::Mat* dm; VE_CUDA(cudaMalloc(&dm, sizeof m)); VE_CUDA(cudaMemcpy(dm, &m, sizeof m, cudaMemcpyHostToDevice));
    const double e1 = check_gemv<1>(dm, Q, K, N, rng), e5 = check_gemv<5>(dm, Q, K, N, rng);
    const double eg = check_gemm(dm, Q, K, N, rng, false), e8 = check_gemm(dm, Q, K, N, rng, true);
    const bool pass = e1 < 1e-3 && e5 < 1e-3 && eg < 2e-3 && e8 < 0.08;   // e4m3: ~2^-4 relative per value
    ok = ok && pass;
    std::printf("bits %d: relative RMS error gemv R1 %.2e, gemv R5 %.2e, gemm_groups4 %.2e, gemm_groups4_f8 %.2e  %s\n", bits,
                e1, e5, eg, e8, pass ? "ok" : "FAIL");
  }
  return ok ? 0 : 1;
}
