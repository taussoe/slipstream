#pragma once
// CUDA kernels for Muse Glimmer 1.5 (`muse_glimmer`, 30B dense hybrid SWA+NoPE).
// Architecture (matching HF transformers modeling_muse_glimmer.py):
//   - Raw BF16 embeddings -> weightless RMSNorm (eps=1e-5) for main model (raw unnormed for DFlash2)
//   - 52 dense layers, [Local SWA-2048 (RoPE theta=500k) x 3, Global Full (NoPE)] repeating
//   - 4 centered RMSNorms per layer (1+w): input (1e-5), post_attention (1e-8), pre_ffn (1e-5), post_ffn (1e-8)
//   - Weightless QK-RMSNorm (eps=1e-5), q *= qk_scale_factor (3.87), GQA 32/2 (HD=128, G=16), sigmoid output gate
//   - Dense SwiGLU MLP (F=19968), final plain RMSNorm (w, NOT 1+w), lm_head -> softcap * tanh(x * out_mult / softcap)
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "comm/comm_dev.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp4_lt.cuh"
#include "kernels/ops.cuh"
#include "kernels/seq.cuh"

namespace ve::glim {

constexpr int ATT_HD = 128;
constexpr int SWA_WIN = 2048;
constexpr int SWA_RING = 4096;          // >= SWA_WIN + MAX_ROWS (2048) so a prefill chunk never overwrites needed history
constexpr int SWA_RING_MASK = SWA_RING - 1;
constexpr int KV_PG = 512, KV_PG_SHIFT = 9, KV_PG_MASK = KV_PG - 1;

constexpr float ATT_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)

// ---- Embed lookup + weightless RMSNorm -> fp32 h, fused with layer-0 centered RMSNorm -> f16 xn.
// grid R, block 256; D = PER * 256 (PER = 26 -> D = 6656).
template <int PER>
static __global__ void embed_and_norm0(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok,
                                       const float* __restrict__ w0, float eps, float* __restrict__ h,
                                       __half* __restrict__ xn) {
  constexpr int D = PER * 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* row = E + (size_t)tok[r] * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = __bfloat162float(row[tid + j * 256]);
    ss += v[j] * v[j];
  }
  const float inv1 = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  float* hr = h + (size_t)r * D;
  float ss2 = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] *= inv1;
    hr[tid + j * 256] = v[j];
    ss2 += v[j] * v[j];
  }
  const float inv2 = rsqrtf(ops::block_sum(ss2, sh) / (float)D + eps);
  __half* xr = xn + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    xr[i] = __float2half(v[j] * inv2 * (1.f + w0[i]));
  }
}

// ---- Sandwich residual add + next pre-norm (+ optional TP2 all-reduce finish):
//   if y != nullptr:
//     yv = y (+ peer partial if cf.ctrl)
//     h[r] += rms(yv, post_eps) * (1 + post_w)
//   if next_w != nullptr:
//     xn[r] = f16(rms(h[r], next_eps) * (next_centered ? (1 + next_w) : next_w))
// grid R, block 256; D = PER * 256.
template <int PER>
static __global__ void sandwich_add_norm(float* __restrict__ h, const float* __restrict__ y, CommFinish cf,
                                         const float* __restrict__ post_w, float post_eps,
                                         const float* __restrict__ next_w, float next_eps, bool next_centered,
                                         __half* __restrict__ xn, float* __restrict__ y_sum) {
  constexpr int D = PER * 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float* hr = h + (size_t)r * D;
  float hv[PER];
  if (y) {
    float yv[PER], ssy = 0.f;
#pragma unroll
    for (int j = 0; j < PER; j++) {
      const int i = tid + j * 256;
      float v = y[(size_t)r * D + i];
      if (rem) {
        if (cf.f16)
          v = comm_sum(cf, __half2float(__float2half_rn(v)), __half2float(reinterpret_cast<const __half*>(rem)[(size_t)r * D + i]));
        else
          v = comm_sum(cf, v, rem[(size_t)r * D + i]);
      }
      if (y_sum) y_sum[(size_t)r * D + i] = v;
      yv[j] = v;
      ssy += v * v;
    }
    if (cf.ctrl) comm_finish_end(cf, seq);
    const float invy = rsqrtf(ops::block_sum(ssy, sh) / (float)D + post_eps);
#pragma unroll
    for (int j = 0; j < PER; j++) {
      const int i = tid + j * 256;
      hv[j] = hr[i] + yv[j] * invy * (1.f + post_w[i]);
      hr[i] = hv[j];
    }
  } else {
    if (cf.ctrl) comm_finish_end(cf, seq);
#pragma unroll
    for (int j = 0; j < PER; j++) hv[j] = hr[tid + j * 256];
  }
  if (!next_w) return;
  float ssh = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) ssh += hv[j] * hv[j];
  const float invh = rsqrtf(ops::block_sum(ssh, sh) / (float)D + next_eps);
  __half* xr = xn + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    const float w = next_centered ? (1.f + next_w[i]) : next_w[i];
    xr[i] = __float2half(hv[j] * invh * w);
  }
}

// ---- Embed + weightless RMSNorm -> fp32 h, fused with layer-0 centered RMSNorm + direct NVFP4 cuBLASLt quant.
// grid R, block 256 (each thread owns up to 2 contiguous 16-element blocks: D <= 8192).
static __global__ void embed_and_norm0_a4(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok,
                                          const float* __restrict__ w0, int D, float eps, float* __restrict__ h,
                                          uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw,
                                          float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = D >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* row = E + (size_t)tok[r] * D;
  float v0[16], v1[16];
  const bool has1 = (tid + 256) < nb;
  float ss = 0.f;
  if (tid < nb) {
    const int o = tid * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v0[i] = __bfloat162float(row[o + i]); ss += v0[i] * v0[i]; }
  }
  if (has1) {
    const int o = (tid + 256) * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v1[i] = __bfloat162float(row[o + i]); ss += v1[i] * v1[i]; }
  }
  const float inv1 = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  float* hr = h + (size_t)r * D;
  float ss2 = 0.f;
  if (tid < nb) {
    const int o = tid * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v0[i] *= inv1; hr[o + i] = v0[i]; ss2 += v0[i] * v0[i]; }
  }
  if (has1) {
    const int o = (tid + 256) * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v1[i] *= inv1; hr[o + i] = v1[i]; ss2 += v1[i] * v1[i]; }
  }
  const float inv2 = rsqrtf(ops::block_sum(ss2, sh) / (float)D + eps);
  float rmax = 0.f, am0 = 0.f, am1 = 0.f;
  if (tid < nb) {
    const int o = tid * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v0[i] = v0[i] * inv2 * (1.f + w0[o + i]); am0 = fmaxf(am0, fabsf(v0[i])); }
    rmax = fmaxf(rmax, am0);
  }
  if (has1) {
    const int o = (tid + 256) * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { v1[i] = v1[i] * inv2 * (1.f + w0[o + i]); am1 = fmaxf(am1, fabsf(v1[i])); }
    rmax = fmaxf(rmax, am1);
  }
  const float row_amax = fp4_a4::block_max(rmax, sh);
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) s2_out[r] = row_s2;
  uint8_t* qr = q_rm + (size_t)r * (D >> 1);
  auto emit_blk = [&](int b, const float (&v)[16], float amax) {
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr_s = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr_s)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv = __frcp_rn(scf);
    uint32_t w0u = 0, w1u = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0u |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1u |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0u, w1u);
    qs_sw[fp4_lt::swizzle_idx(r, b, kb)] = sc8;
  };
  if (tid < nb) emit_blk(tid, v0, am0);
  if (has1) emit_blk(tid + 256, v1, am1);
}

// ---- Sandwich residual add (from BF16 y * s2_in[r]) + next centered RMSNorm + direct NVFP4 cuBLASLt quant (zero x16 traffic!).
// When q_rm == nullptr (last layer before W4A16 lm_head), writes f16 xn instead.
// grid R, block 256 (contiguous 16-element blocks; D <= 8192).
static __global__ void sandwich_add_norm_bf16(float* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                              const float* __restrict__ s2_in, CommFinish cf,
                                              const float* __restrict__ post_w, float post_eps,
                                              const float* __restrict__ next_w, float next_eps, bool next_centered,
                                              int D, __half* __restrict__ xn, uint8_t* __restrict__ q_rm,
                                              uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = D >> 4, kb = fp4_lt::pad4(nb);
  const bool has0 = tid < nb, has1 = (tid + 256) < nb;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float* hr = h + (size_t)r * D;
  float hv0[16], hv1[16];
  if (y) {
    const __nv_bfloat16* yr = y + (size_t)r * D;
    const float sc = s2_in ? s2_in[r] : 1.f;
    float yv0[16], yv1[16], ssy = 0.f;
    auto load_y = [&](int b, float (&yv)[16]) {
      const int o = b * 16;
      const uint4 u0 = reinterpret_cast<const uint4*>(yr + o)[0];
      const uint4 u1 = reinterpret_cast<const uint4*>(yr + o)[1];
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 f0 = __bfloat1622float2(b0[i]), f1 = __bfloat1622float2(b1[i]);
        f0.x *= sc; f0.y *= sc; f1.x *= sc; f1.y *= sc;
        if (rem) {
          const int i0 = o + 2 * i, i1 = o + 8 + 2 * i;
          if (cf.f16) {
            const __half* rh = reinterpret_cast<const __half*>(rem) + (size_t)r * D;
            f0.x = comm_sum(cf, __half2float(__float2half_rn(f0.x)), __half2float(rh[i0]));
            f0.y = comm_sum(cf, __half2float(__float2half_rn(f0.y)), __half2float(rh[i0 + 1]));
            f1.x = comm_sum(cf, __half2float(__float2half_rn(f1.x)), __half2float(rh[i1]));
            f1.y = comm_sum(cf, __half2float(__float2half_rn(f1.y)), __half2float(rh[i1 + 1]));
          } else {
            const float* rf = rem + (size_t)r * D;
            f0.x = comm_sum(cf, f0.x, rf[i0]); f0.y = comm_sum(cf, f0.y, rf[i0 + 1]);
            f1.x = comm_sum(cf, f1.x, rf[i1]); f1.y = comm_sum(cf, f1.y, rf[i1 + 1]);
          }
        }
        yv[2 * i] = f0.x; yv[2 * i + 1] = f0.y;
        yv[8 + 2 * i] = f1.x; yv[8 + 2 * i + 1] = f1.y;
        ssy += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    };
    if (has0) load_y(tid, yv0);
    if (has1) load_y(tid + 256, yv1);
    if (cf.ctrl) comm_finish_end(cf, seq);
    const float invy = rsqrtf(ops::block_sum(ssy, sh) / (float)D + post_eps);
    auto add_h = [&](int b, const float (&yv)[16], float (&hv)[16]) {
      const int o = b * 16;
      const float4* hp = reinterpret_cast<const float4*>(hr + o);
      const float4* wp = reinterpret_cast<const float4*>(post_w + o);
      float4* ho = reinterpret_cast<float4*>(hr + o);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 h4 = hp[i], w4 = __ldg(wp + i);
        const float4 r4 = make_float4(
            h4.x + yv[4 * i + 0] * invy * (1.f + w4.x),
            h4.y + yv[4 * i + 1] * invy * (1.f + w4.y),
            h4.z + yv[4 * i + 2] * invy * (1.f + w4.z),
            h4.w + yv[4 * i + 3] * invy * (1.f + w4.w));
        ho[i] = r4;
        hv[4 * i + 0] = r4.x; hv[4 * i + 1] = r4.y; hv[4 * i + 2] = r4.z; hv[4 * i + 3] = r4.w;
      }
    };
    if (has0) add_h(tid, yv0, hv0);
    if (has1) add_h(tid + 256, yv1, hv1);
  } else {
    if (cf.ctrl) comm_finish_end(cf, seq);
    auto load_h = [&](int b, float (&hv)[16]) {
      const float4* hp = reinterpret_cast<const float4*>(hr + b * 16);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 h4 = hp[i];
        hv[4 * i + 0] = h4.x; hv[4 * i + 1] = h4.y; hv[4 * i + 2] = h4.z; hv[4 * i + 3] = h4.w;
      }
    };
    if (has0) load_h(tid, hv0);
    if (has1) load_h(tid + 256, hv1);
  }
  if (!next_w) return;
  float ssh = 0.f;
  if (has0) { for (int i = 0; i < 16; i++) ssh += hv0[i] * hv0[i]; }
  if (has1) { for (int i = 0; i < 16; i++) ssh += hv1[i] * hv1[i]; }
  const float invh = rsqrtf(ops::block_sum(ssh, sh) / (float)D + next_eps);
  if (!q_rm) {
    __half* xr = xn + (size_t)r * D;
    auto write_x16 = [&](int b, const float (&hv)[16]) {
      const int o = b * 16;
      const float4* wp = reinterpret_cast<const float4*>(next_w + o);
      __half2* x2 = reinterpret_cast<__half2*>(xr + o);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 w4 = __ldg(wp + i);
        const float w0 = next_centered ? (1.f + w4.x) : w4.x;
        const float w1 = next_centered ? (1.f + w4.y) : w4.y;
        const float w2 = next_centered ? (1.f + w4.z) : w4.z;
        const float w3 = next_centered ? (1.f + w4.w) : w4.w;
        x2[2 * i + 0] = __floats2half2_rn(hv[4 * i + 0] * invh * w0, hv[4 * i + 1] * invh * w1);
        x2[2 * i + 1] = __floats2half2_rn(hv[4 * i + 2] * invh * w2, hv[4 * i + 3] * invh * w3);
      }
    };
    if (has0) write_x16(tid, hv0);
    if (has1) write_x16(tid + 256, hv1);
    return;
  }
  float rmax = 0.f, am0 = 0.f, am1 = 0.f;
  auto scale_blk = [&](int b, float (&hv)[16], float& am) {
    const float4* wp = reinterpret_cast<const float4*>(next_w + b * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 w4 = __ldg(wp + i);
      hv[4 * i + 0] *= invh * (next_centered ? (1.f + w4.x) : w4.x);
      hv[4 * i + 1] *= invh * (next_centered ? (1.f + w4.y) : w4.y);
      hv[4 * i + 2] *= invh * (next_centered ? (1.f + w4.z) : w4.z);
      hv[4 * i + 3] *= invh * (next_centered ? (1.f + w4.w) : w4.w);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(hv[4 * i + 0]), fabsf(hv[4 * i + 1])),
                           fmaxf(fabsf(hv[4 * i + 2]), fabsf(hv[4 * i + 3]))));
    }
  };
  if (has0) { scale_blk(tid, hv0, am0); rmax = fmaxf(rmax, am0); }
  if (has1) { scale_blk(tid + 256, hv1, am1); rmax = fmaxf(rmax, am1); }
  const float row_amax = fp4_a4::block_max(rmax, sh);
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) s2_out[r] = row_s2;
  uint8_t* qr = q_rm + (size_t)r * (D >> 1);
  auto emit_blk = [&](int b, const float (&v)[16], float amax) {
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr_s = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr_s)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv = __frcp_rn(scf);
    uint32_t w0u = 0, w1u = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0u |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1u |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0u, w1u);
    qs_sw[fp4_lt::swizzle_idx(r, b, kb)] = sc8;
  };
  if (has0) emit_blk(tid, hv0, am0);
  if (has1) emit_blk(tid + 256, hv1, am1);
}

// ---- Fused single-pass SwiGLU from BF16 gate_up output -> direct cuBLASLt NVFP4 (q_rm, qs_sw, s2_out)!
// Zero intermediate t16 DRAM traffic. Uses s2_guess = 0.25 (covers [-672, +672] at full 3-bit E4M3 precision);
// if any row exceeds 672.0, ONLY that row automatically retries with exact row_amax / (6*448) -> zero clipping ever!
// grid R, block 256
static __global__ void silu_mul_bf16_a4(const __nv_bfloat16* __restrict__ gu, const float* __restrict__ s2_in,
                                        int I, uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw,
                                        float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = I >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* g = gu + (size_t)r * 2 * I;
  const __nv_bfloat16* u = g + I;
  uint8_t* qr = q_rm + (size_t)r * (I >> 1);
  const float sc = s2_in[r];
  constexpr float S2_GUESS = 0.02f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;   // 53.76 (fine E4M3 precision; >53.76 auto-retries exact)

  auto run_pass = [&](float row_s2, bool track_max) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      const uint4 g0 = reinterpret_cast<const uint4*>(g + b * 16)[0];
      const uint4 g1 = reinterpret_cast<const uint4*>(g + b * 16)[1];
      const uint4 u0 = reinterpret_cast<const uint4*>(u + b * 16)[0];
      const uint4 u1 = reinterpret_cast<const uint4*>(u + b * 16)[1];
      const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
      const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
      const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
      float v[16], amax = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 fg0 = __bfloat1622float2(gp0[i]), fu0 = __bfloat1622float2(up0[i]);
        const float2 fg1 = __bfloat1622float2(gp1[i]), fu1 = __bfloat1622float2(up1[i]);
        const float a0 = ops::siluf(fg0.x * sc) * (fu0.x * sc);
        const float a1 = ops::siluf(fg0.y * sc) * (fu0.y * sc);
        const float b0 = ops::siluf(fg1.x * sc) * (fu1.x * sc);
        const float b1 = ops::siluf(fg1.y * sc) * (fu1.y * sc);
        v[2 * i] = a0; v[2 * i + 1] = a1;
        v[8 + 2 * i] = b0; v[8 + 2 * i + 1] = b1;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1))));
      }
      if (track_max) rmax = fmaxf(rmax, amax);
      const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
      const __half_raw hr_s = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
      float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr_s)), row_s2);
      if (scf == 0.f) scf = 1.f;
      const float inv = __frcp_rn(scf);
      uint32_t w0u = 0, w1u = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) w0u |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
      for (int i = 0; i < 8; i++) w1u |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
      *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0u, w1u);
      qs_sw[fp4_lt::swizzle_idx(r, b, kb)] = sc8;
    }
    return rmax;
  };

  const float rmax = run_pass(S2_GUESS, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  run_pass(exact_s2, false);
}

// ---- SwiGLU: out[r][i] = f16(silu(gu[r][i]) * gu[r][I + i]). grid ((I + 255) / 256, R), block 256
static __global__ void silu_mul(const float* __restrict__ gu, int I, __half* __restrict__ out) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I) return;
  const float* g = gu + (size_t)r * 2 * I;
  out[(size_t)r * I + i] = __float2half(ops::siluf(g[i]) * g[I + i]);
}

// ---- Logit scaling + Gemma-style tanh softcap in place: x = cap * tanh(x * (mult / cap)).
static __global__ void logit_softcap(float* __restrict__ logits, size_t n, float mult, float cap) {
  const float k = mult / cap;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    logits[i] = cap * tanhf(logits[i] * k);
}

// ---- BF16 cublasLt lm_head output (* s2[r]) -> FP32 logits (with optional softcap) for batched decode R >= 48.
static __global__ void logit_bf16_to_f32(const __nv_bfloat16* __restrict__ in, const float* __restrict__ s2,
                                         float* __restrict__ out, int R, int V, float mult, float cap) {
  const size_t n2 = (size_t)R * (V >> 1);
  const int vh = V >> 1;
  const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(in);
  float2* o2 = reinterpret_cast<float2*>(out);
  const float k = cap > 0.f ? (mult / cap) : mult;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n2; idx += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(idx / vh);
    const float sc = s2[r];
    float2 v = __bfloat1622float2(i2[idx]);
    v.x *= sc; v.y *= sc;
    if (cap > 0.f) { v.x = cap * tanhf(v.x * k); v.y = cap * tanhf(v.y * k); }
    else if (mult != 1.f) { v.x *= mult; v.y *= mult; }
    o2[idx] = v;
  }
}

// ---- Copy last real row (position pend - 1) of x16 [R, D] -> dst [D]. grid 1, block 256
static __global__ void copy_last_row(const __half* __restrict__ x, int D, const int* __restrict__ pend,
                                     const int* __restrict__ pos, __half* __restrict__ dst) {
  const int r = max(0, *pend - pos[0] - 1);
  const __half* src = x + (size_t)r * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
}

// ---- Fused QKVG prep:
//   qkvg row layout: [q (qh*128) | k (kvh*128) | v (kvh*128) | gate (qh*128)]
//   - Q: weightless RMSNorm (eps) * qk_scale, optional full-128 NeoX RoPE -> q_out [R][qh][128] fp32; gate -> gate_out
//   - K: weightless RMSNorm (eps), optional full-128 NeoX RoPE -> f16 into SWA ring or paged KV pool
//   - V: -> f16 into SWA ring or paged KV pool
// grid (qh + kvh, R), block 128
template <bool SWA>
static __global__ void qkvg_prep(const float* __restrict__ qkvg, int qh, int kvh, const int* __restrict__ pos,
                                 const float* __restrict__ inv_freq, float eps, float qk_scale, bool use_rope,
                                 float* __restrict__ q_out, float* __restrict__ gate_out,
                                 __half* __restrict__ kcache, __half* __restrict__ vcache,
                                 const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps) {
  __shared__ float sh[32];
  __shared__ float x[ATT_HD];
  const int hb = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = pos[r], slot = row_slot(pos, r);
  const int qdim = qh * ATT_HD, kvdim = kvh * ATT_HD;
  const size_t stride = (size_t)(2 * qdim + 2 * kvdim);
  const float* row = qkvg + (size_t)r * stride;
  const bool is_q = hb < qh;
  const float* src = is_q ? (row + hb * ATT_HD) : (row + qdim + (hb - qh) * ATT_HD);
  const float v = src[d];
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / (float)ATT_HD + eps);
  x[d] = is_q ? (v * inv * qk_scale) : (v * inv);
  __syncthreads();
  float o = x[d];
  if (use_rope) {
    const int j = d & 63;
    const float ang = (float)p * inv_freq[j];
    const float cs = cosf(ang), sn = sinf(ang);
    o = d < 64 ? (x[d] * cs - x[d + 64] * sn) : (x[d] * cs + x[d - 64] * sn);
  }
  if (is_q) {
    q_out[((size_t)r * qh + hb) * ATT_HD + d] = o;
    gate_out[((size_t)r * qh + hb) * ATT_HD + d] = row[qdim + 2 * kvdim + hb * ATT_HD + d];
  } else {
    const int kv = hb - qh;
    const float vv = row[qdim + kvdim + kv * ATT_HD + d];
    size_t c;
    if constexpr (SWA) {
      c = ((size_t)slot * SWA_RING + (p & SWA_RING_MASK)) * kvdim + kv * ATT_HD + d;
    } else {
      const int pg = kv_pt[(size_t)slot * kv_maxpg + (p >> KV_PG_SHIFT)];
      c = (size_t)pg * kv_ps + ((size_t)(p & KV_PG_MASK) * kvh + kv) * ATT_HD + d;
    }
    kcache[c] = __float2half(o);
    vcache[c] = __float2half(vv);
  }
}

// ---- Fused QKVG prep from BF16 cublasLt output (* s2[r] on V & gate; Q/K RMSNorm is positive-scale invariant).
template <bool SWA>
static __global__ void qkvg_prep_bf16(const __nv_bfloat16* __restrict__ qkvg, const float* __restrict__ s2_in,
                                      int qh, int kvh, const int* __restrict__ pos,
                                      const float* __restrict__ inv_freq, float eps, float qk_scale, bool use_rope,
                                      float* __restrict__ q_out, float* __restrict__ gate_out,
                                      __half* __restrict__ kcache, __half* __restrict__ vcache,
                                      const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps) {
  __shared__ float sh[32];
  __shared__ float x[ATT_HD];
  const int hb = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = pos[r], slot = row_slot(pos, r);
  const float sc = s2_in[r];
  const int qdim = qh * ATT_HD, kvdim = kvh * ATT_HD;
  const size_t stride = (size_t)(2 * qdim + 2 * kvdim);
  const __nv_bfloat16* row = qkvg + (size_t)r * stride;
  const bool is_q = hb < qh;
  const __nv_bfloat16* src = is_q ? (row + hb * ATT_HD) : (row + qdim + (hb - qh) * ATT_HD);
  const float v = __bfloat162float(src[d]) * sc;
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / (float)ATT_HD + eps);
  x[d] = is_q ? (v * inv * qk_scale) : (v * inv);
  __syncthreads();
  float o = x[d];
  if (use_rope) {
    const int j = d & 63;
    const float ang = (float)p * inv_freq[j];
    const float cs = cosf(ang), sn = sinf(ang);
    o = d < 64 ? (x[d] * cs - x[d + 64] * sn) : (x[d] * cs + x[d - 64] * sn);
  }
  if (is_q) {
    q_out[((size_t)r * qh + hb) * ATT_HD + d] = o;
    gate_out[((size_t)r * qh + hb) * ATT_HD + d] = __bfloat162float(row[qdim + 2 * kvdim + hb * ATT_HD + d]) * sc;
  } else {
    const int kv = hb - qh;
    const float vv = __bfloat162float(row[qdim + kvdim + kv * ATT_HD + d]) * sc;
    size_t c;
    if constexpr (SWA) {
      c = ((size_t)slot * SWA_RING + (p & SWA_RING_MASK)) * kvdim + kv * ATT_HD + d;
    } else {
      const int pg = kv_pt[(size_t)slot * kv_maxpg + (p >> KV_PG_SHIFT)];
      c = (size_t)pg * kv_ps + ((size_t)(p & KV_PG_MASK) * kvh + kv) * ATT_HD + d;
    }
    kcache[c] = __float2half(o);
    vcache[c] = __float2half(vv);
  }
}

// ---- Flash-decoding split attention (decode / verify / short chunks), HD = 128, G = 16 -----------------------------
constexpr int ATT_T = 32, ATT_Q = 48, ATT_KLD = ATT_HD + 2;
constexpr int ATT_PART = ATT_HD + 2;
constexpr size_t ATT_SMEM = (size_t)ATT_Q * ATT_HD * 4 + 2 * (size_t)ATT_T * ATT_KLD * 2 + (size_t)ATT_Q * ATT_T * 4 +
                            3 * (size_t)ATT_Q * 4;

__device__ __forceinline__ int att_chunk(int n, int nsplit) {
  const int c = (n + nsplit - 1) / nsplit;
  return (c + ATT_T - 1) / ATT_T * ATT_T;
}

template <bool SWA>
static __global__ void __launch_bounds__(128) attn_part(const float* __restrict__ q, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, const int* __restrict__ kv_pt,
                                                        int kv_maxpg, size_t kv_ps, const int* __restrict__ pos,
                                                        int R, int rb, int qh, int kvh, float scale,
                                                        float* __restrict__ part) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);                                   // [ATT_Q][128]
  __half* ks = reinterpret_cast<__half*>(qs + ATT_Q * ATT_HD);                  // [ATT_T][ATT_KLD]
  __half* vs = ks + ATT_T * ATT_KLD;                                            // [ATT_T][ATT_KLD]
  float* sc = reinterpret_cast<float*>(vs + ATT_T * ATT_KLD);                   // [ATT_Q][ATT_T]
  float* mrun = sc + ATT_Q * ATT_T;                                             // [ATT_Q]
  float* lrun = mrun + ATT_Q;
  float* fac = lrun + ATT_Q;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = qh / kvh, kv = blockIdx.z, s = blockIdx.y, nsplit = gridDim.y;
  const int r0 = blockIdx.x * rb, r1 = min(R, r0 + rb);
  for (int ra = r0; ra < r1;) {
    const int slot = row_slot(pos, ra);
    int rz = ra + 1;
    while (rz < r1 && row_slot(pos, rz) == slot) rz++;
    const int nr = rz - ra, Q = nr * G;
    const int P = pos[rz - 1];
    const int win_lo = SWA ? (max(0, pos[ra] - (SWA_WIN - 1)) / ATT_T) * ATT_T : 0;
    const int ntok = max(0, P + 1 - win_lo);
    const int ch = att_chunk(ntok, nsplit);
    const int t0 = win_lo + s * ch, t1 = min(P + 1, t0 + ch);
    __syncthreads();
    for (int i = tid; i < Q * ATT_HD; i += 128) {
      const int qi = i / ATT_HD, d = i % ATT_HD;
      qs[i] = q[((size_t)(ra + qi / G) * qh + kv * G + qi % G) * ATT_HD + d] * scale;
    }
    if (tid < Q) { mrun[tid] = -INFINITY; lrun[tid] = 0.f; }
    float acc[ATT_Q];
#pragma unroll
    for (int i = 0; i < ATT_Q; i++) acc[i] = 0.f;
    const int* pt = SWA ? nullptr : (kv_pt + (size_t)slot * kv_maxpg);
    const size_t swa_slot_off = SWA ? (size_t)slot * SWA_RING * kvh * ATT_HD : 0;
    for (int ta = t0; ta < t1; ta += ATT_T) {
      const int tn = min(ATT_T, t1 - ta);
      const __half *kb, *vb;
      if constexpr (SWA) {
        const size_t off = swa_slot_off + ((size_t)(ta & SWA_RING_MASK) * kvh + kv) * ATT_HD;
        kb = kc + off; vb = vc + off;
      } else {
        const int pg = pt[ta >> KV_PG_SHIFT];
        const size_t off = (size_t)pg * kv_ps + ((size_t)(ta & KV_PG_MASK) * kvh + kv) * ATT_HD;
        kb = kc + off; vb = vc + off;
      }
      __syncthreads();
      for (int i = tid; i < ATT_T * (ATT_HD / 2); i += 128) {
        const int t = i / (ATT_HD / 2), d2 = i % (ATT_HD / 2);
        __half2 kv2 = __float2half2_rn(0.f), vv2 = kv2;
        if (t < tn) {
          const size_t o = (size_t)t * kvh * ATT_HD + 2 * d2;
          kv2 = *reinterpret_cast<const __half2*>(kb + o);
          vv2 = *reinterpret_cast<const __half2*>(vb + o);
        }
        *reinterpret_cast<__half2*>(ks + t * ATT_KLD + 2 * d2) = kv2;
        *reinterpret_cast<__half2*>(vs + t * ATT_KLD + 2 * d2) = vv2;
      }
      __syncthreads();
      for (int qi = warp; qi < Q; qi += 4) {
        float d = 0.f;
        if (lane < tn) {
          const float* qq = qs + qi * ATT_HD;
          const __half2* kk = reinterpret_cast<const __half2*>(ks + lane * ATT_KLD);
#pragma unroll 8
          for (int j = 0; j < ATT_HD / 2; j++) {
            const float2 k2 = __half22float2(kk[j]);
            d = fmaf(qq[2 * j], k2.x, d);
            d = fmaf(qq[2 * j + 1], k2.y, d);
          }
        }
        const int p = pos[ra + qi / G];
        const int tok = ta + lane;
        const bool ok = lane < tn && tok <= p && (!SWA || (p - tok) < SWA_WIN);
        const float sv = ok ? d : -INFINITY;
        float tm = sv;
#pragma unroll
        for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
        const float mo = mrun[qi], mn = fmaxf(mo, tm);
        const float pe = mn == -INFINITY ? 0.f : __expf(sv - mn);
        float ps = pe;
#pragma unroll
        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
        sc[qi * ATT_T + lane] = pe;
        __syncwarp();
        if (lane == 0) {
          const float f = mo == -INFINITY ? 0.f : __expf(mo - mn);
          fac[qi] = f;
          lrun[qi] = lrun[qi] * f + ps;
          mrun[qi] = mn;
        }
      }
      __syncthreads();
      const int d = tid;
#pragma unroll
      for (int qi = 0; qi < ATT_Q; qi++) {
        if (qi < Q) {
          float a = acc[qi] * fac[qi];
          const float* pp = sc + qi * ATT_T;
          for (int t = 0; t < tn; t++) a = fmaf(pp[t], __half2float(vs[t * ATT_KLD + d]), a);
          acc[qi] = a;
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < ATT_Q; qi++) {
      if (qi < Q) {
        float* o = part + (((size_t)(ra + qi / G) * nsplit + s) * qh + kv * G + qi % G) * ATT_PART;
        o[tid] = acc[qi];
        if (tid == 0) { o[ATT_HD] = mrun[qi]; o[ATT_HD + 1] = lrun[qi]; }
      }
    }
    ra = rz;
  }
}

// ---- Merge splits + sigmoid output gate -> f16 [R][qh * 128]. grid (qh, R), block 128
static __global__ void attn_combine(const float* __restrict__ part, const float* __restrict__ gate,
                                    int R, int nsplit, int qh, __half* __restrict__ out) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; s++) M = fmaxf(M, part[(((size_t)r * nsplit + s) * qh + h) * ATT_PART + ATT_HD]);
  float o = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; s++) {
    const float* p = part + (((size_t)r * nsplit + s) * qh + h) * ATT_PART;
    const float m = p[ATT_HD];
    if (m == -INFINITY) continue;
    const float f = __expf(m - M);
    o = fmaf(p[d], f, o);
    l = fmaf(p[ATT_HD + 1], f, l);
  }
  const size_t i = ((size_t)r * qh + h) * ATT_HD + d;
  out[i] = __float2half((l > 0.f ? o / l : 0.f) * ops::sigmoidf(gate[i]));
}

// ---- FlashAttention-2 register-softmax prefill attention (HD = 128, G = 16, 8 rows/CTA = 128 queries, CH = 32):
// Q stays permanently in registers (0 Q SMEM reads), online softmax runs in registers via 2-step warp shuffles + exp2f
// (0 S/P SMEM, 0 softmax barriers), and SMEM is only 34 KB -> 2 blocks/SM (4.7x faster than shared-softmax TC!).
constexpr int PF_Q = 128, PF_CH = 32, PF_LD = ATT_HD + 8;
constexpr size_t PF_SMEM = (size_t)(2 * 2 * PF_CH * PF_LD) * 2;   // 34,816 B -> 2 blocks/SM on GB10

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}

template <bool SWA>
static __global__ void __launch_bounds__(256, 2) attn_prefill_tc(const float* __restrict__ q, const float* __restrict__ gate,
                                                                 const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                                 const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps,
                                                                 const int* __restrict__ pos, int R, int qh, int kvh,
                                                                 __half* __restrict__ o16) {
  constexpr int NW = 8, NT = PF_CH / 8, G = 16;
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* ks = reinterpret_cast<__half*>(smraw);
  __half* vs = ks + 2 * PF_CH * PF_LD;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * NW, kv = blockIdx.y, r = r0 + w;
  const int r1 = min(R, r0 + NW);
  constexpr float SCALE_LOG2 = ATT_SCALE * 1.4426950408889634f;
  uint32_t qf[8][4];
  if (r < r1) {
    const float* q0 = q + ((size_t)r * qh + kv * G + g) * ATT_HD;
    const float* q1 = q + ((size_t)r * qh + kv * G + g + 8) * ATT_HD;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 16 + 2 * t;
      qf[k][0] = pack_h2(q0[d] * SCALE_LOG2, q0[d + 1] * SCALE_LOG2);
      qf[k][1] = pack_h2(q1[d] * SCALE_LOG2, q1[d + 1] * SCALE_LOG2);
      qf[k][2] = pack_h2(q0[d + 8] * SCALE_LOG2, q0[d + 9] * SCALE_LOG2);
      qf[k][3] = pack_h2(q1[d + 8] * SCALE_LOG2, q1[d + 9] * SCALE_LOG2);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; k++) qf[k][0] = qf[k][1] = qf[k][2] = qf[k][3] = 0;
  }
  const int mi = lane >> 3, rr = lane & 7;

  // Iterate over contiguous same-slot sub-ranges [ra, rz) within [r0, r1).
  // In prefill (and aligned batched decode) all 8 rows share one slot so this runs once with zero overhead.
  for (int ra = r0; ra < r1;) {
    const int slot = row_slot(pos, ra);
    int rz = ra + 1;
    int p_min = pos[ra], p_max = p_min;
    while (rz < r1 && row_slot(pos, rz) == slot) {
      const int pj = pos[rz];
      p_min = min(p_min, pj);
      p_max = max(p_max, pj);
      rz++;
    }
    const int n_max = p_max + 1, nch = (n_max + PF_CH - 1) / PF_CH;
    const int c0 = SWA ? max(0, (p_min - (SWA_WIN - 1)) / PF_CH) : 0;
    const int* pt = SWA ? nullptr : (kv_pt + (size_t)slot * kv_maxpg);
    const size_t swa_slot_off = SWA ? (size_t)slot * SWA_RING * kvh * ATT_HD : 0;
    const bool active = (r >= ra && r < rz);
    const int p_my = active ? pos[r] : -1;
    const int win_lo = SWA ? (p_my - (SWA_WIN - 1)) : 0;

    auto stage = [&](int c) {
      __half* kd = ks + (c & 1) * PF_CH * PF_LD;
      __half* vd = vs + (c & 1) * PF_CH * PF_LD;
      const int tok0 = c * PF_CH;
      const size_t base = SWA ? swa_slot_off : ((size_t)(tok0 < n_max ? pt[tok0 >> KV_PG_SHIFT] : pt[0]) * kv_ps);
      for (int i = tid; i < PF_CH * (ATT_HD / 8); i += 256) {
        const int j = i / (ATT_HD / 8), pc = i % (ATT_HD / 8), tok = tok0 + j;
        const bool ok = tok < n_max;
        const int idx = ok ? (SWA ? (tok & SWA_RING_MASK) : (tok & KV_PG_MASK)) : 0;
        const size_t src = base + ((size_t)idx * kvh + kv) * ATT_HD + pc * 8;
        fp4::cp_async16(kd + j * PF_LD + pc * 8, kc + src, ok ? 16 : 0);
        fp4::cp_async16(vd + j * PF_LD + pc * 8, vc + src, ok ? 16 : 0);
      }
      fp4::cp_async_commit();
    };
    if (c0 < nch) stage(c0);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) o[i][e] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int c = c0; c < nch; c++) {
      if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
      fp4::cp_async_wait<1>();
      __syncthreads();
      const int tok0 = c * PF_CH;
      if (active && tok0 <= p_my && (!SWA || tok0 + PF_CH - 1 >= win_lo)) {
        const uint32_t kb0 = (uint32_t)__cvta_generic_to_shared(ks + (c & 1) * PF_CH * PF_LD);
        const uint32_t vb0 = (uint32_t)__cvta_generic_to_shared(vs + (c & 1) * PF_CH * PF_LD);
        float s[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
#pragma unroll
          for (int n = 0; n < NT; n += 2) {
            uint32_t b0, b1, b2, b3;
            ldsm4(kb0 + (uint32_t)(((n * 8 + (mi >> 1) * 8 + rr) * PF_LD + k * 16 + (mi & 1) * 8) * 2), b0, b1, b2, b3);
            fp4::mma16816(s[n], qf[k], b0, b1);
            fp4::mma16816(s[n + 1], qf[k], b2, b3);
          }
        }
        if ((tok0 + PF_CH - 1 > p_my) || (SWA && tok0 < win_lo)) {
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const int k0 = tok0 + n * 8 + 2 * t, k1 = k0 + 1;
            if (k0 > p_my || (SWA && k0 < win_lo)) { s[n][0] = -INFINITY; s[n][2] = -INFINITY; }
            if (k1 > p_my || (SWA && k1 < win_lo)) { s[n][1] = -INFINITY; s[n][3] = -INFINITY; }
          }
        }
        float rm0 = m0, rm1 = m1;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          rm0 = fmaxf(rm0, fmaxf(s[n][0], s[n][1]));
          rm1 = fmaxf(rm1, fmaxf(s[n][2], s[n][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        const float a0 = m0 == -INFINITY ? 0.f : exp2f(m0 - rm0);
        const float a1 = m1 == -INFINITY ? 0.f : exp2f(m1 - rm1);
        m0 = rm0; m1 = rm1;
#pragma unroll
        for (int i = 0; i < 16; i++) {
          o[i][0] *= a0; o[i][1] *= a0;
          o[i][2] *= a1; o[i][3] *= a1;
        }
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pf[PF_CH / 16][4];
#pragma unroll
        for (int k = 0; k < PF_CH / 16; k++) {
          const float p00 = m0 == -INFINITY ? 0.f : exp2f(s[2 * k][0] - m0);
          const float p01 = m0 == -INFINITY ? 0.f : exp2f(s[2 * k][1] - m0);
          const float p10 = m1 == -INFINITY ? 0.f : exp2f(s[2 * k][2] - m1);
          const float p11 = m1 == -INFINITY ? 0.f : exp2f(s[2 * k][3] - m1);
          const float q00 = m0 == -INFINITY ? 0.f : exp2f(s[2 * k + 1][0] - m0);
          const float q01 = m0 == -INFINITY ? 0.f : exp2f(s[2 * k + 1][1] - m0);
          const float q10 = m1 == -INFINITY ? 0.f : exp2f(s[2 * k + 1][2] - m1);
          const float q11 = m1 == -INFINITY ? 0.f : exp2f(s[2 * k + 1][3] - m1);
          ps0 += p00 + p01 + q00 + q01;
          ps1 += p10 + p11 + q10 + q11;
          pf[k][0] = pack_h2(p00, p01);
          pf[k][1] = pack_h2(p10, p11);
          pf[k][2] = pack_h2(q00, q01);
          pf[k][3] = pack_h2(q10, q11);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;
#pragma unroll
        for (int k = 0; k < PF_CH / 16; k++) {
#pragma unroll
          for (int p = 0; p < 8; p++) {
            uint32_t b0, b1, b2, b3;
            ldsm4t(vb0 + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * PF_LD + p * 16 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
            fp4::mma16816(o[2 * p], pf[k], b0, b1);
            fp4::mma16816(o[2 * p + 1], pf[k], b2, b3);
          }
        }
      }
      __syncthreads();
    }
    fp4::cp_async_wait<0>();

    if (active) {
      const float il0 = l0 > 0.f ? 1.f / l0 : 0.f;
      const float il1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const int d = i * 8 + 2 * t;
        const size_t oi0 = ((size_t)r * qh + kv * G + g) * ATT_HD + d;
        const size_t oi1 = ((size_t)r * qh + kv * G + g + 8) * ATT_HD + d;
        const float2 gt0 = *reinterpret_cast<const float2*>(gate + oi0);
        const float2 gt1 = *reinterpret_cast<const float2*>(gate + oi1);
        *reinterpret_cast<__half2*>(o16 + oi0) = __floats2half2_rn(o[i][0] * il0 * ops::sigmoidf(gt0.x), o[i][1] * il0 * ops::sigmoidf(gt0.y));
        *reinterpret_cast<__half2*>(o16 + oi1) = __floats2half2_rn(o[i][2] * il1 * ops::sigmoidf(gt1.x), o[i][3] * il1 * ops::sigmoidf(gt1.y));
      }
    }
    if (rz < r1) __syncthreads();
    ra = rz;
  }
}

constexpr int ATT_NSPLIT = 64, ATT_PART_ROWS = 4096;
inline int att_nsplit(int R, bool swa) {
  const int cap = swa ? 16 : ATT_NSPLIT;
  return R >= ATT_PART_ROWS ? 1 : R <= 64 ? cap : std::min(cap, ATT_PART_ROWS / R);
}

template <bool SWA>
inline void launch_attn(cudaStream_t st, int R, const float* q, const float* gate, const __half* kc, const __half* vc,
                        const int* kv_pt, int kv_maxpg, size_t kv_ps, const int* pos, int qh, int kvh,
                        float* part, __half* out, bool tc = false) {
  const int G = qh / kvh, rb = ATT_Q / G > 0 ? ATT_Q / G : 1;
  if (tc) {
    attn_prefill_tc<SWA><<<dim3((R + PF_Q / G - 1) / (PF_Q / G), kvh), 256, PF_SMEM, st>>>(
        q, gate, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, qh, kvh, out);
    return;
  }
  const int ns = att_nsplit(R, SWA);
  attn_part<SWA><<<dim3((R + rb - 1) / rb, ns, kvh), 128, ATT_SMEM, st>>>(
      q, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, rb, qh, kvh, ATT_SCALE, part);
  attn_combine<<<dim3(qh, R), 128, 0, st>>>(part, gate, R, ns, qh, out);
}

}  // namespace ve::glim
