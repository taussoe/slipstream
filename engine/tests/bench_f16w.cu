// f16w tiled GEMM: gemm_tile2 must be bit-identical to gemm_tile (same k order), and faster
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/f16w_gemm.cuh"
#include "kernels/ops.cuh"

using namespace ve;

int main() {
  const int shapes[][2] = {{384, 2560}, {2560, 320}, {512, 2560}, {2560, 2560}};
  const int R = 4096;
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  cudaEvent_t e0, e1;
  VE_CUDA(cudaEventCreate(&e0));
  VE_CUDA(cudaEventCreate(&e1));
  VE_CUDA(cudaFuncSetAttribute(f16w::gemm_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)f16w::TILE_SMEM));
  bool all = true;
  for (auto& s : shapes) {
    const int N = s[0], K = s[1];
    std::vector<__half> hw((size_t)N * K), hx((size_t)R * K);
    for (auto& v : hw) v = __float2half(nd(rng) * 0.05f);
    for (auto& v : hx) v = __float2half(nd(rng));
    __half *w, *x;
    float *y1, *y2;
    VE_CUDA(cudaMalloc(&w, hw.size() * 2));
    VE_CUDA(cudaMalloc(&x, hx.size() * 2));
    VE_CUDA(cudaMalloc(&y1, (size_t)R * N * 4));
    VE_CUDA(cudaMalloc(&y2, (size_t)R * N * 4));
    VE_CUDA(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    for (int wmv : {64, 128})
    for (int rr : {R, 1000, 77}) {   // partial row tiles
      VE_CUDA(cudaMemset(y1, 0, (size_t)R * N * 4));
      VE_CUDA(cudaMemset(y2, 0, (size_t)R * N * 4));
      f16w::gemm_tile<<<dim3((rr + 127) / 128, N / 64), 128, f16w::TILE_SMEM>>>(w, N, K, x, rr, y1, 0.5f);
      f16w::launch_tile(w, N, K, x, rr, y2, 0.5f, 0, wmv);
      VE_CUDA(cudaDeviceSynchronize());
      std::vector<float> a((size_t)rr * N), b((size_t)rr * N);
      VE_CUDA(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
      VE_CUDA(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
      const bool same = !memcmp(a.data(), b.data(), a.size() * 4);
      all &= same;
      if (!same) printf("MISMATCH N=%d K=%d R=%d\n", N, K, rr);
    }
    float t[3];
    for (int v = 0; v < 3; v++) {
      for (int it = 0; it < 3; it++) {
        if (v == 0) f16w::gemm_tile<<<dim3(R / 128, N / 64), 128, f16w::TILE_SMEM>>>(w, N, K, x, R, y1, 0.5f);
        else f16w::launch_tile(w, N, K, x, R, y2, 0.5f, 0, v == 1 ? 64 : 128);
      }
      VE_CUDA(cudaEventRecord(e0));
      for (int it = 0; it < 20; it++) {
        if (v == 0) f16w::gemm_tile<<<dim3(R / 128, N / 64), 128, f16w::TILE_SMEM>>>(w, N, K, x, R, y1, 0.5f);
        else f16w::launch_tile(w, N, K, x, R, y2, 0.5f, 0, v == 1 ? 64 : 128);
      }
      VE_CUDA(cudaEventRecord(e1));
      VE_CUDA(cudaEventSynchronize(e1));
      VE_CUDA(cudaEventElapsedTime(&t[v], e0, e1));
      t[v] /= 20;
    }
    const double fl = 2.0 * N * K * R;
    printf("N=%5d K=%5d R=%d  tile %.3f ms (%.1f TF)  t2/64 %.3f ms (%.1f TF)  t2/128 %.3f ms (%.1f TF)\n", N, K, R, t[0],
           fl / t[0] / 1e9, t[1], fl / t[1] / 1e9, t[2], fl / t[2] / 1e9);
    cudaFree(w); cudaFree(x); cudaFree(y1); cudaFree(y2);
  }
  {   // fused GR up + read vs tile GEMM + ops::gr_mix
    const int D = 2560, S = 4, W = D * S, K = 320, RR = 8192;
    std::vector<__nv_bfloat16> hw((size_t)W * K);
    std::vector<__half> hm((size_t)RR * K), hh((size_t)RR * W);
    for (auto& v : hw) v = __float2bfloat16(nd(rng) * 0.05f);
    for (auto& v : hm) v = __float2half(nd(rng));
    for (auto& v : hh) v = __float2half(nd(rng));
    __nv_bfloat16* wb;
    __half *w0, *w4, *m, *hn, *x1, *x2;
    float* G;
    unsigned* bad;
    VE_CUDA(cudaMalloc(&wb, hw.size() * 2));
    VE_CUDA(cudaMalloc(&w0, hw.size() * 2));
    VE_CUDA(cudaMalloc(&w4, hw.size() * 2));
    VE_CUDA(cudaMalloc(&m, hm.size() * 2));
    VE_CUDA(cudaMalloc(&hn, hh.size() * 2));
    VE_CUDA(cudaMalloc(&x1, (size_t)RR * D * 2));
    VE_CUDA(cudaMalloc(&x2, (size_t)RR * D * 2));
    VE_CUDA(cudaMalloc(&G, (size_t)RR * W * 4));
    VE_CUDA(cudaMalloc(&bad, 4));
    VE_CUDA(cudaMemcpy(wb, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(m, hm.data(), hm.size() * 2, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(hn, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    const unsigned pb = (unsigned)(((size_t)W * K / 8 + 255) / 256);
    f16w::pack<<<pb, 256>>>(wb, W, K, 64.f, w0, bad, 0);
    f16w::pack<<<pb, 256>>>(wb, W, K, 64.f, w4, bad, S);
    float t[2];
    for (int v = 0; v < 2; v++) {
      auto run = [&] {
        if (v == 0) {
          f16w::launch_tile(w0, W, K, m, RR, G, 1.f / 64, 0);
          ops::gr_mix<<<dim3((D + 255) / 256, RR), 256>>>(G, hn, nullptr, 0, 0, 1, RR, x1, nullptr, D, S);
        } else {
          f16w::launch_tile_mix(w4, W, K, m, RR, 1.f / 64, hn, x2, D, 0);
        }
      };
      run();
      VE_CUDA(cudaEventRecord(e0));
      for (int it = 0; it < 10; it++) run();
      VE_CUDA(cudaEventRecord(e1));
      VE_CUDA(cudaEventSynchronize(e1));
      VE_CUDA(cudaEventElapsedTime(&t[v], e0, e1));
      t[v] /= 10;
    }
    std::vector<__half> a((size_t)RR * D), b((size_t)RR * D);
    VE_CUDA(cudaMemcpy(a.data(), x1, a.size() * 2, cudaMemcpyDeviceToHost));
    VE_CUDA(cudaMemcpy(b.data(), x2, b.size() * 2, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); i++) diff += memcmp(&a[i], &b[i], 2) != 0;
    printf("GR up+mix R=%d: tile+gr_mix %.3f ms  fused %.3f ms  differing %zu / %zu\n", RR, t[0], t[1], diff, a.size());
    all &= diff == 0;
  }
  printf(all ? "BIT-IDENTICAL\n" : "FAIL\n");
  return all ? 0 : 1;
}
