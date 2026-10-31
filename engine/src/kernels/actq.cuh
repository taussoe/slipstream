#pragma once
// Activation quantization emulation (fake quant) for the checkpoint's W4A4 routed experts: NVFP4 activations with
// a calibrated static global scale s2 (input_scale) and a dynamic e4m3 scale per 16 elements. Mirrors the
// reference (engine/tools/vpack.py quantize_nvfp4 with scale2): s = e4m3_rne_sat(amax / 6 / s2), q = x / (s * s2)
// rounded to the nearest E2M1 value (ties to the even code, saturating at 6), value = (q * s) * s2.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace ve::actq {

__device__ __forceinline__ float e2m1_rne(float q) {
  const float a = fabsf(q);
  // magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; midpoints .25 .75 1.25 1.75 2.5 3.5 5 -> index = #midpoints below a
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;   // exact midpoint maps to the lower code; ties go to the even code
  return copysignf(mags[idx < 7 ? idx : 7], q);
}

// one 16-element block: in/out may alias
__device__ __forceinline__ void fq_block16(const __half* in, __half* out, float s2) {
  float v[16], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) { v[i] = __half2float(in[i]); amax = fmaxf(amax, fabsf(v[i])); }
  const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), s2), __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
  const float scv = __half2float(*reinterpret_cast<const __half*>(&hr));
  float scf = __fmul_rn(scv, s2);
  if (scf == 0.f) scf = 1.f;
#pragma unroll
  for (int i = 0; i < 16; i++) out[i] = __float2half(__fmul_rn(__fmul_rn(e2m1_rne(__fdiv_rn(v[i], scf)), scv), s2));
}

// calibration (VE_CALIB_EXPERTS): amax[expert(p) * 2 + col] = max(amax, max |x[p / K1][:D]|) over the pairs p, as
// float bits (non-negative floats order like their bits). grid np, block 256
static __global__ void amax_pairs(const __half* __restrict__ x, int ldx, int K1, const int* __restrict__ pair_expert,
                                  int D, int col, unsigned* amax) {
  const int p = blockIdx.x;
  const __half* in = x + (size_t)(p / K1) * ldx;
  float m = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) m = fmaxf(m, fabsf(__half2float(in[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  __shared__ float wm[32];
  if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) m = fmaxf(m, wm[w]);
    atomicMax(amax + pair_expert[p] * 2 + col, __float_as_uint(m));
  }
}

// out[p][:] = fq(x[p / K1][:]) with the scale of pair p's expert (column col of iscale [experts][2]); s2 <= 0:
// copy. grid np, block D / 16 threads (one 16-element block each)
static __global__ void fq_pairs(const __half* __restrict__ x, int ldx, int K1, const int* __restrict__ pair_expert,
                         const float* __restrict__ iscale, int col, int D, __half* out) {
  const int p = blockIdx.x, b = threadIdx.x;
  if (b * 16 >= D) return;
  const float s2 = iscale[pair_expert[p] * 2 + col];
  const __half* in = x + (size_t)(p / K1) * ldx + b * 16;
  __half* o = out + (size_t)p * D + b * 16;
  if (s2 <= 0.f) {
    if (o != in) for (int i = 0; i < 16; i++) o[i] = in[i];
    return;
  }
  fq_block16(in, o, s2);
}

// Dynamic MXFP8 activation quantization (OCP MX, the checkpoint's dense-projection scheme), in place on f16 rows:
// blocks of 32, shared scale 2^e with the smallest e keeping amax / 2^e <= 448, e4m3 elements (RNE). n % 32 == 0.
static __global__ void fq_mxfp8(__half* x, size_t n) {
  const size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (b * 32 >= n) return;
  __half* p = x + b * 32;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) { v[i] = __half2float(p[i]); amax = fmaxf(amax, fabsf(v[i])); }
  int e = amax > 0.f ? (int)ceilf(log2f(amax / 448.f)) : 0;   // no saturation (see fp8::quant_mx8)
  if (amax > 0.f && amax / exp2f((float)e) > 448.f) e++;
  const float sc = exp2f((float)e);
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(__fdiv_rn(v[i], sc), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    p[i] = __float2half(__fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), sc));
  }
}

}  // namespace ve::actq
