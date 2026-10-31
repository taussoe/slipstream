// Phase 0b: first Slipstream kernel — FP4 (E2M1) weight x BF16 activation GEMV for a verify
// window of R rows (R = 1 + draft tokens). Question it answers: what fraction of the memory
// roofline does a CUDA-core dequant-GEMV reach at R = 1, 2, 4, 8, 16 on GB10?
//
// Weight format ("Slipstream lane layout", our own; repacked offline):
//   * 2 FP4 values per byte; the pair is two *adjacent* k positions.
//   * Per output row n and per 1024-wide K chunk, lane l of a warp owns 16 bytes; byte j holds
//     k = chunk + j*64 + 2l, 2l+1. A warp's 512 bytes are contiguous -> fully coalesced loads,
//     and activations are read from shared memory as conflict-free bf16x2.
//   * One FP8 E4M3 scale per 16 stored weights (bytes j=0..7 and j=8..15 of a lane), same
//     density as NVFP4 (4.5 bits/weight). The per-tensor FP32 scale is folded into the output.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int KC = 1024;          // K chunk per warp iteration
constexpr int WARPS = 8;          // warps per block
constexpr int RPW = 4;            // output rows per warp (reuse activations across rows)
constexpr int ROWS_PER_BLOCK = WARPS * RPW;

__constant__ float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

static float e2m1_host(int c) {
  static const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (c & 8) ? -t[c & 7] : t[c & 7];
}

// w: [N][K/2] bytes in lane layout, s: [N][K/16] e4m3, x: [R][K] bf16, y: [R][N] fp32
template <int R>
__global__ void __launch_bounds__(WARPS * 32)
gemv_w4a16(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
           const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int N, int K, float tscale) {
  extern __shared__ __nv_bfloat162 xs[];  // [R][KC/2]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n0 = blockIdx.x * ROWS_PER_BLOCK + warp * RPW;

  float acc[RPW][R];
#pragma unroll
  for (int q = 0; q < RPW; q++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[q][r] = 0.f;

  for (int kc = 0; kc < K; kc += KC) {
    // issue this chunk's weight + scale loads first so they overlap the smem fill
    uint4 wv[RPW]; uint16_t sv[RPW];
#pragma unroll
    for (int q = 0; q < RPW; q++) {
      const size_t row = (size_t)(n0 + q);
      wv[q] = __ldcs(reinterpret_cast<const uint4*>(w + row * (K / 2) + kc / 2) + lane);
      sv[q] = __ldcs(reinterpret_cast<const uint16_t*>(s + row * (K / 16) + kc / 16) + lane);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < R * KC / 2; i += blockDim.x) {
      int r = i / (KC / 2), c = i % (KC / 2);
      xs[i] = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)r * K + kc)[c];
    }
    __syncthreads();

    float sc[RPW][2];
#pragma unroll
    for (int q = 0; q < RPW; q++) {
      __nv_fp8_e4m3 lo, hi;
      lo.__x = sv[q] & 0xff; hi.__x = sv[q] >> 8;
      sc[q][0] = float(lo); sc[q][1] = float(hi);
    }
#pragma unroll
    for (int j = 0; j < 16; j++) {
      float2 xr[R];
#pragma unroll
      for (int r = 0; r < R; r++) xr[r] = __bfloat1622float2(xs[r * (KC / 2) + j * 32 + lane]);
#pragma unroll
      for (int q = 0; q < RPW; q++) {
        const uint32_t word = (&wv[q].x)[j >> 2];
        const uint32_t byte = (word >> ((j & 3) * 8)) & 0xff;
        const float scale = sc[q][j >> 3];
        // hardware E2M1x2 -> f16x2 conversion (low nibble -> .x); a constant-memory LUT
        // serializes on divergent indices and capped this kernel at ~29% of bandwidth
        const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        const float w0 = wf.x * scale, w1 = wf.y * scale;
#pragma unroll
        for (int r = 0; r < R; r++) acc[q][r] = fmaf(w0, xr[r].x, fmaf(w1, xr[r].y, acc[q][r]));
      }
    }
  }
#pragma unroll
  for (int q = 0; q < RPW; q++)
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = acc[q][r];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) y[(size_t)r * N + n0 + q] = v * tscale;
    }
}

template <int R>
static void run(int N, int K, int reps) {
  const size_t wbytes = (size_t)N * K / 2, sbytes = (size_t)N * K / 16;
  std::mt19937 rng(42 + R);
  std::vector<uint8_t> hw(wbytes), hs(sbytes);
  for (auto& b : hw) b = rng() & 0xff;
  for (auto& b : hs) { __nv_fp8_e4m3 f(0.25f + (rng() % 1000) / 1000.f); b = f.__x; }
  std::vector<__nv_bfloat16> hx((size_t)R * K);
  for (auto& v : hx) v = __float2bfloat16((int)(rng() % 2001) / 1000.f - 1.f);

  uint8_t *dw, *ds; __nv_bfloat16* dx; float* dy;
  CK(cudaMalloc(&dw, wbytes)); CK(cudaMalloc(&ds, sbytes));
  CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMalloc(&dy, (size_t)R * N * 4));
  CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, hs.data(), sbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

  const size_t smem = (size_t)R * KC * 2;
  CK(cudaFuncSetAttribute(gemv_w4a16<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  dim3 grid(N / ROWS_PER_BLOCK), block(WARPS * 32);
  gemv_w4a16<R><<<grid, block, smem>>>(dw, ds, dx, dy, N, K, 1.f);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());

  // correctness: CPU reference on a sample of output rows, decoding the lane layout
  std::vector<float> hy((size_t)R * N);
  CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
  double maxrel = 0;
  for (int t = 0; t < 64; t++) {
    int n = (int)(rng() % N);
    for (int r = 0; r < R; r++) {
      double ref = 0, mag = 0;
      for (int kc = 0; kc < K; kc += KC)
        for (int l = 0; l < 32; l++)
          for (int j = 0; j < 16; j++) {
            uint8_t b = hw[(size_t)n * (K / 2) + kc / 2 + l * 16 + j];
            __nv_fp8_e4m3 f; f.__x = hs[(size_t)n * (K / 16) + kc / 16 + l * 2 + (j >> 3)];
            float sc = float(f);
            int k = kc + j * 64 + 2 * l;
            double a = e2m1_host(b & 15) * sc * __bfloat162float(hx[(size_t)r * K + k]);
            double c = e2m1_host(b >> 4) * sc * __bfloat162float(hx[(size_t)r * K + k + 1]);
            ref += a + c; mag += fabs(a) + fabs(c);
          }
      maxrel = fmax(maxrel, fabs(ref - hy[(size_t)r * N + n]) / (mag + 1e-9));
    }
  }

  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  float best = 1e30f;
  for (int i = 0; i < reps; i++) {
    CK(cudaEventRecord(a));
    gemv_w4a16<R><<<grid, block, smem>>>(dw, ds, dx, dy, N, K, 1.f);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = fminf(best, ms);
  }
  const double gbs = (wbytes + sbytes) / (best * 1e-3) / 1e9;
  printf("R=%2d N=%6d K=%5d  %8.3f ms  weights+scales %7.1f GB/s  (%3.0f%% of 273)  maxrel_err=%.1e %s\n",
         R, N, K, best, gbs, 100 * gbs / 273, maxrel, maxrel < 1e-4 ? "OK" : "MISMATCH");
  CK(cudaFree(dw)); CK(cudaFree(ds)); CK(cudaFree(dx)); CK(cudaFree(dy));
}

int main() {
  // ~300 MB of weights per call: far beyond the 24 MB L2, so this measures DRAM streaming.
  const int reps = 20;
  for (int K : {4096, 2048}) {
    const int N = (int)((600ll << 20) / K);  // N*K/2 bytes = 300 MiB
    const int Nr = N / ROWS_PER_BLOCK * ROWS_PER_BLOCK;
    run<1>(Nr, K, reps); run<2>(Nr, K, reps); run<4>(Nr, K, reps);
    run<8>(Nr, K, reps); run<16>(Nr, K, reps);
  }
  return 0;
}
