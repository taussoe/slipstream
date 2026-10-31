// Phase 0g diagnostic: pure ALU ceiling of weight decoding on GB10 (no DRAM traffic).
// Each warp decodes register-resident words into A fragments and feeds mma.sync, exactly like
// gemv_mma.cu, but the words never come from memory. If this ceiling is far above the ~650
// Gweights/s a 3-bit format needs at 245 GB/s, the streaming kernel is latency/structure-bound,
// not decode-bound.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); return 1; } } while (0)
constexpr uint32_t TR_MUL = 89226354u, TR_ADD = 64248484u;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pair_tr(uint32_t s0, uint32_t s1) {
  const uint32_t x0 = ((s0 * TR_MUL + TR_ADD) & 0x8fff8fffu) ^ 0x3b603b60u;
  const uint32_t x1 = ((s1 * TR_MUL + TR_ADD) & 0x8fff8fffu) ^ 0x3b603b60u;
  const uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
  __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&hi));
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t pair_fp4(uint32_t byte, __half2 s) {
  const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&r), s);
  return *reinterpret_cast<uint32_t*>(&h);
}

// MODE 0: FP4 decode + mma, MODE 1: trellis decode + mma, MODE 2: mma only
template <int MODE>
__global__ void ceiling(uint32_t seed, int iters, float* out) {
  float acc[4] = {0, 0, 0, 0};
  uint32_t w0 = seed ^ threadIdx.x, w1 = w0 * 747796405u + 1, b0 = 0x3c003c00u, b1 = 0x3c003c00u;
  const __half2 sc = __float2half2_rn(0.5f);
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {  // 8 k16 steps = 64 weights per lane per iteration
      uint32_t a[4];
      if constexpr (MODE == 0) {
        const uint32_t word = w0 + j;
        a[0] = pair_fp4(word & 0xff, sc); a[1] = pair_fp4((word >> 8) & 0xff, sc);
        a[2] = pair_fp4((word >> 16) & 0xff, sc); a[3] = pair_fp4(word >> 24, sc);
      } else if constexpr (MODE == 1) {
        const int sh = 3 * j;
        a[0] = pair_tr(__funnelshift_r(w0, w1, sh) & 0xffff, __funnelshift_r(w0, w1, sh + 3) & 0xffff);
        a[1] = pair_tr(__funnelshift_r(w0, w1, sh + 6) & 0xffff, __funnelshift_r(w0, w1, sh + 9) & 0xffff);
        a[2] = pair_tr(__funnelshift_r(w0, w1, sh + 12) & 0xffff, __funnelshift_r(w0, w1, sh + 15) & 0xffff);
        a[3] = pair_tr(__funnelshift_r(w0, w1, sh + 18) & 0xffff, __funnelshift_r(w0, w1, sh + 21) & 0xffff);
      } else {
        a[0] = w0 + j; a[1] = w1; a[2] = w0; a[3] = w1 + j;
      }
      mma16816(acc, a, b0, b1);
    }
    w0 = w0 * 1664525u + 1013904223u; w1 ^= w0 >> 7;  // new "words" each iteration
  }
  if (acc[0] + acc[1] + acc[2] + acc[3] == 1.2345f) *out = acc[0];
}

template <int MODE>
static void bench(const char* name, int sms) {
  float* out; cudaMalloc(&out, 4);
  const int iters = 20000;
  for (int bpsm : {4, 8, 16}) {
    dim3 grid(sms * bpsm), block(256);
    ceiling<MODE><<<grid, block>>>(1, 100, out);
    cudaDeviceSynchronize();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    ceiling<MODE><<<grid, block>>>(1, iters, out);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    const double weights = (double)grid.x * 256 * iters * 64;  // per lane 64 weights / iteration
    printf("%-16s blocks/SM=%2d  %7.0f Gweights/s\n", name, bpsm, weights / (ms * 1e-3) / 1e9);
  }
}

int main() {
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  bench<2>("mma only", sms);
  bench<0>("FP4 decode+mma", sms);
  bench<1>("trellis+mma", sms);
  printf("needed at 245 GB/s:  FP4 (4.5b) %.0f  |  trellis 3.0b %.0f  |  3.25b %.0f Gweights/s\n",
         245e9 * 8 / 4.5 / 1e9, 245e9 * 8 / 3.0 / 1e9, 245e9 * 8 / 3.25 / 1e9);
  return 0;
}
