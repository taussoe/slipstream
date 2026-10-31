// fp8::gemm_wide (MXFP8 W8A8, FP8 tensor cores) + fp8::quant_mx8 vs a CPU reference on the same quantized values.
// Weights are packed exactly like tools/convert_qwen4exp.py mx8 (A-fragment tiles).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_fp8.h>

#include "core/check.h"
#include "kernels/fp8_gemm.cuh"

using namespace ve;

static float e4m3(uint8_t b) { __nv_fp8_e4m3 f; f.__x = b; return float(f); }

static int run(int N, int K, int R) {
  std::mt19937 rng(N * 7 + K + R);
  std::vector<uint8_t> codes((size_t)N * K), scales((size_t)N * K / 32);
  for (auto& b : codes) { do b = rng() & 0xff; while ((b & 0x7f) == 0x7f); }
  for (auto& b : scales) b = 118 + rng() % 12;
  // pack: tile [16 rows][32 k] -> lane l = 4g + t: (g, 4t..), (g+8, 4t..), (g, 16+4t..), (g+8, 16+4t..)
  std::vector<uint8_t> w((size_t)N * K), s((size_t)N * K / 32);
  const int KT = K / 32;
  for (int mt = 0; mt < N / 16; mt++)
    for (int kt = 0; kt < KT; kt++)
      for (int l = 0; l < 32; l++) {
        const int g = l / 4, t = l % 4, rows[4] = {g, g + 8, g, g + 8}, k0[4] = {4 * t, 4 * t, 16 + 4 * t, 16 + 4 * t};
        for (int e = 0; e < 4; e++)
          for (int b = 0; b < 4; b++)
            w[((size_t)mt * KT + kt) * 512 + l * 16 + e * 4 + b] = codes[(size_t)(mt * 16 + rows[e]) * K + kt * 32 + k0[e] + b];
        if (l < 16) s[((size_t)mt * KT + kt) * 16 + l] = scales[(size_t)(mt * 16 + l) * KT + kt];
      }
  std::vector<__half> x((size_t)R * K);
  for (auto& v : x) v = __float2half(std::normal_distribution<float>(0.f, 1.f)(rng) * ((rng() % 50) ? 1.f : 30.f));
  uint8_t *dw, *ds, *dq, *dqs; __half* dx; float* dy;
  VE_CUDA(cudaMalloc(&dw, w.size())); VE_CUDA(cudaMalloc(&ds, s.size()));
  VE_CUDA(cudaMalloc(&dq, x.size())); VE_CUDA(cudaMalloc(&dqs, x.size() / 32));
  VE_CUDA(cudaMalloc(&dx, x.size() * 2)); VE_CUDA(cudaMalloc(&dy, (size_t)R * N * 4));
  VE_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  fp8::quant_mx8<<<(unsigned)((x.size() / 32 + 255) / 256), 256>>>(dx, x.size(), dq, dqs);
  Mx8Matrix m{dw, ds, N, K};
  VE_CUDA(cudaFuncSetAttribute(fp8::gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fp8::SMEM));
  fp8::gemm_wide<<<dim3((R + 63) / 64, (N + 127) / 128), 512, fp8::SMEM>>>(m, dq, dqs, R, dy);
  std::vector<uint8_t> q(x.size()), qs(x.size() / 32);
  std::vector<float> y((size_t)R * N);
  VE_CUDA(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(qs.data(), dqs, qs.size(), cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
  // quantizer check: |x - q * 2^s| within e4m3 rounding (half an e4m3 ulp: <= 16/224 of the block max, no saturation)
  double qerr = 0;
  for (size_t b = 0; b < x.size() / 32; b++) {
    float amax = 0; for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(__half2float(x[b * 32 + i])));
    for (int i = 0; i < 32; i++) {
      const double v = e4m3(q[b * 32 + i]) * ldexp(1.0, qs[b] - 127);
      qerr = fmax(qerr, fabs(v - __half2float(x[b * 32 + i])) / (amax + 1e-30));
    }
  }
  double err = 0, ref_max = 0;
  for (int r = 0; r < R; r++)
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int k = 0; k < K; k++)
        acc += e4m3(codes[(size_t)n * K + k]) * ldexp(1.0, scales[(size_t)n * KT + k / 32] - 127) *
               e4m3(q[(size_t)r * K + k]) * ldexp(1.0, qs[(size_t)r * KT + k / 32] - 127);
      err = fmax(err, fabs(acc - y[(size_t)r * N + n])); ref_max = fmax(ref_max, fabs(acc));
    }
  const bool ok = err / ref_max < 1e-5 && qerr <= 0.072;
  std::printf("N=%5d K=%5d R=%4d  gemm max err / max |ref| %.2e  quant max rel err %.4f  %s\n", N, K, R, err / ref_max, qerr,
              ok ? "OK" : "FAIL");
  cudaFree(dw); cudaFree(ds); cudaFree(dq); cudaFree(dqs); cudaFree(dx); cudaFree(dy);
  return ok ? 0 : 1;
}

int main() {
  int f = 0;
  f += run(256, 512, 64);
  f += run(160, 384, 37);    // partial row block, N not a multiple of 128
  f += run(512, 2560, 130);
  std::printf(f ? "FAILURES\n" : "all passed\n");
  return f;
}
