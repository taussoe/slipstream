// Peak MMA rates on this GPU: m16n8k16 f16 (fp32 accumulate), m16n8k32 e4m3 plain and block-scaled (fp32 accumulate),
// register-only loops (no memory). Prints TFLOPS.
#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>
#include "core/check.h"

template <int KIND>
__global__ void __launch_bounds__(256) mma_loop(float* out, int iters) {
  float c[8][4] = {};
  uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u}, b0 = threadIdx.x ^ 0x3c003c00u, b1 = b0 * 9u;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (KIND == 0)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
      else if (KIND == 1)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
      else if (KIND == 2)
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7F7F7F7Fu), "h"((uint16_t)0),
                       "h"((uint16_t)0), "r"(0x7F7F7F7Fu), "h"((uint16_t)0), "h"((uint16_t)0));
      else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(*reinterpret_cast<uint32_t*>(&c[j][0])), "+r"(*reinterpret_cast<uint32_t*>(&c[j][1]))
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
  }
  float s = 0.f;
  for (int j = 0; j < 8; j++) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  if (s == 12345.f) out[0] = s;
}

int main() {
  float* o; VE_CUDA(cudaMalloc(&o, 4));
  int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const int blocks = sms * 4, iters = 4096;
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  auto run = [&](const char* name, auto k, double flop_per_mma) {
    k<<<blocks, 256>>>(o, 16);
    VE_CUDA(cudaDeviceSynchronize());
    cudaEventRecord(a);
    k<<<blocks, 256>>>(o, iters);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    const double n = (double)blocks * 8 * iters * 8;   // warps * iters * 8 mma
    std::printf("%-28s %7.1f TFLOPS\n", name, n * flop_per_mma / (ms * 1e-3) / 1e12);
  };
  run("f16 m16n8k16, f32 acc", mma_loop<0>, 2.0 * 16 * 8 * 16);
  run("e4m3 m16n8k32 plain", mma_loop<1>, 2.0 * 16 * 8 * 32);
  run("e4m3 m16n8k32 block-scaled", mma_loop<2>, 2.0 * 16 * 8 * 32);
  run("f16 m16n8k16, f16 acc", mma_loop<3>, 2.0 * 16 * 8 * 16);
  return 0;
}
