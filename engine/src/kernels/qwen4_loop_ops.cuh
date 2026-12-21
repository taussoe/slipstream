#pragma once
// Recurrent-depth loop kernels for Qwen3.8-Flash-Next (qwen4_exp, v3 gated-workspace adapter).
// All 1D norms/gates are FP32; 2D low-rank projection matrices (A: [rank, K], B: [rank, N]) are BF16 with FP32 math.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kernels/fp4_gemm.cuh"
#include "kernels/pdl.cuh"

namespace ve::q4_loop {

using bf16 = __nv_bfloat16;

constexpr int S = 4;

__device__ __forceinline__ float block_sum256(float v, float* sh) {
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += sh[i];
  return s;
}

// WorkspaceEntry RMS stage (s_hat_mode = "mul_ref_rms", norm weights already 1+w in v3):
//   ns = sf * rsqrt(mean(sf^2) + eps) * norm_s
//   na = af * rsqrt(mean(af^2) + eps) * norm_a
//   shat = ns * sqrt(mean(af^2) + eps)
//   cat[r] = [ns (W) | na (W)]
// grid (S, R), block 256
static __global__ void __launch_bounds__(256) entry_rms_cat(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ norm_a, const float* __restrict__ norm_s,
    float eps, float* __restrict__ cat_out, float* __restrict__ shat_out, int D) {
  pdl_wait();
  __shared__ float sh_a[8], sh_s[8];
  const int k = blockIdx.x, r = blockIdx.y, W = S * D;
  const size_t base = (size_t)r * W + (size_t)k * D;
  const float* af = anchor + base;
  const float* sf = s_prev + base;
  const float* wa = norm_a + (size_t)k * D;
  const float* ws = norm_s + (size_t)k * D;
  float sa = 0.f, ss = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float a = af[d], s = sf[d];
    sa += a * a;
    ss += s * s;
  }
  const float rms_a = sqrtf(block_sum256(sa, sh_a) / (float)D + eps);
  const float inv_a = 1.f / rms_a;
  const float inv_s = rsqrtf(block_sum256(ss, sh_s) / (float)D + eps);
  float* c_ns = cat_out + (size_t)r * (2 * W) + (size_t)k * D;
  float* c_na = c_ns + W;
  float* sh_o = shat_out + base;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float ns = sf[d] * inv_s * ws[d];
    const float na = af[d] * inv_a * wa[d];
    c_ns[d] = ns;
    c_na[d] = na;
    sh_o[d] = ns * rms_a;
  }
}

// WorkspaceEntry apply: h = anchor + gs_tanh * (shat - anchor) + gm * delta.
// grid (W / 256, R), block 256
static __global__ void __launch_bounds__(256) entry_apply(
    const float* __restrict__ anchor, const float* __restrict__ shat, const float* __restrict__ delta,
    const float* __restrict__ gs_tanh, const float* __restrict__ gm, float* __restrict__ out, int W) {
  pdl_wait();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j >= W) return;
  const size_t idx = (size_t)r * W + j;
  const float a = anchor[idx];
  out[idx] = a + gs_tanh[j] * (shat[idx] - a) + gm[j] * delta[idx];
}

// GroupedCrossPassMixer RMS stage: u[r, k] = s_prev[r, k] * rsqrt(mean(s_prev[r, k]^2) + eps) * norm[k].
// grid (S, R), block 256
static __global__ void __launch_bounds__(256) mixer_rms(
    const float* __restrict__ s_prev, const float* __restrict__ norm, float eps, float* __restrict__ u_out, int D) {
  pdl_wait();
  __shared__ float sh[8];
  const int k = blockIdx.x, r = blockIdx.y, W = S * D;
  const size_t base = (size_t)r * W + (size_t)k * D;
  const float* sf = s_prev + base;
  const float* wn = norm + (size_t)k * D;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float s = sf[d];
    ss += s * s;
  }
  const float inv = rsqrtf(block_sum256(ss, sh) / (float)D + eps);
  float* dst = u_out + base;
  for (int d = threadIdx.x; d < D; d += 256) dst[d] = sf[d] * inv * wn[d];
}

// GroupedCrossPassMixer apply: h = one_plus_dk * h + gamma * delta.
// grid (W / 256, R), block 256
static __global__ void __launch_bounds__(256) mixer_apply(
    float* __restrict__ h, const float* __restrict__ delta,
    const float* __restrict__ one_plus_dk, const float* __restrict__ gamma, int W) {
  pdl_wait();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j >= W) return;
  const size_t idx = (size_t)r * W + j;
  h[idx] = one_plus_dk[j] * h[idx] + gamma[j] * delta[idx];
}

// Optional LoopCD-Hidden (v3: global RMS over all W dims):
//   ext = s_final + omega * (s_final - s_ref); out = ext * rms(s_final) / rms(ext)
// grid R, block 256
static __global__ void __launch_bounds__(256) loop_cd_global(
    float* __restrict__ s_final, const float* __restrict__ s_ref, float omega, float eps, int W) {
  pdl_wait();
  __shared__ float sh_m[8], sh_e[8];
  const int r = blockIdx.x;
  float* mf = s_final + (size_t)r * W;
  const float* rf = s_ref + (size_t)r * W;
  float sm = 0.f, se = 0.f;
  for (int j = threadIdx.x; j < W; j += 256) {
    const float m = mf[j];
    const float e = m + omega * (m - rf[j]);
    sm += m * m;
    se += e * e;
  }
  const float sc = sqrtf(block_sum256(sm, sh_m) / (float)W + eps) *
                   rsqrtf(block_sum256(se, sh_e) / (float)W + eps);
  for (int j = threadIdx.x; j < W; j += 256) {
    const float m = mf[j];
    mf[j] = (m + omega * (m - rf[j])) * sc;
  }
}

// ---- LoopUS (SelectiveGate + step_embed) kernels ----
// Pass-0 step embedding: out[r, j] = src[r, j] + step_embed[j]. grid (W / 256, R), block 256
static __global__ void __launch_bounds__(256) loopus_add_step(
    const float* __restrict__ src, const float* __restrict__ step_embed, float* __restrict__ out, int W) {
  pdl_wait();
  const int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (j >= W) return;
  const size_t idx = (size_t)r * W + j;
  out[idx] = src[idx] + step_embed[j];
}

// SelectiveGate GroupedRMSNorm + concat: cat[r] = [norm_a(a[r]) (W) | norm_b(b[r]) (W)].
// Matches loopus_qwen4 GroupedRMSNorm (plain weight, per-stream RMS over D). grid (S, R), block 256
static __global__ void __launch_bounds__(256) loopus_gate_rms_cat(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ norm_a, const float* __restrict__ norm_b,
    float eps, float* __restrict__ cat_out, int D) {
  pdl_wait();
  __shared__ float sh_a[8], sh_b[8];
  const int k = blockIdx.x, r = blockIdx.y, W = S * D;
  const size_t base = (size_t)r * W + (size_t)k * D;
  const float* af = a + base;
  const float* bf = b + base;
  const float* wa = norm_a + (size_t)k * D;
  const float* wb = norm_b + (size_t)k * D;
  float sa = 0.f, sb = 0.f;
  for (int d = threadIdx.x; d < D; d += 256) {
    const float av = af[d], bv = bf[d];
    sa += av * av;
    sb += bv * bv;
  }
  const float inv_a = rsqrtf(block_sum256(sa, sh_a) / (float)D + eps);
  const float inv_b = rsqrtf(block_sum256(sb, sh_b) / (float)D + eps);
  float* c_a = cat_out + (size_t)r * (2 * W) + (size_t)k * D;
  float* c_b = c_a + W;
  for (int d = threadIdx.x; d < D; d += 256) {
    c_a[d] = af[d] * inv_a * wa[d];
    c_b[d] = bf[d] * inv_b * wb[d];
  }
}

// SelectiveGate fc1 + bias + SiLU: mid[r, i] = silu(sum_k x[r, k] * bf16(W1[i, k]) + b1[i]).
// W1 is [B, K] (K = 2*W, K % 8 == 0). Up to 4 rows per block. grid (B, (R + 3) / 4), block 256
static __global__ void __launch_bounds__(256) loopus_fc1_silu(
    const float* __restrict__ x, const bf16* __restrict__ W1, const float* __restrict__ b1,
    float* __restrict__ mid, int R, int K, int B) {
  pdl_wait();
  __shared__ float sh[4][8];
  const int i = blockIdx.x;
  const int r0 = blockIdx.y * 4;
  const int nr = min(4, R - r0);
  const bf16* wrow = W1 + (size_t)i * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int k8 = K >> 3;
  for (int j = threadIdx.x; j < k8; j += 256) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (j << 3));
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float wf[8];
#pragma unroll
    for (int p = 0; p < 4; p++) {
      const float2 f = __bfloat1622float2(wb[p]);
      wf[2 * p] = f.x;
      wf[2 * p + 1] = f.y;
    }
    for (int rr = 0; rr < nr; rr++) {
      const float* xrow = x + (size_t)(r0 + rr) * K + (j << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xrow);
      const float4 x1 = *reinterpret_cast<const float4*>(xrow + 4);
      acc[rr] = fmaf(x0.x, wf[0], fmaf(x0.y, wf[1], fmaf(x0.z, wf[2], fmaf(x0.w, wf[3], acc[rr]))));
      acc[rr] = fmaf(x1.x, wf[4], fmaf(x1.y, wf[5], fmaf(x1.z, wf[6], fmaf(x1.w, wf[7], acc[rr]))));
    }
  }
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  for (int rr = 0; rr < nr; rr++) {
    float v = acc[rr];
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if (lane == 0) sh[rr][wp] = v;
  }
  __syncthreads();
  if (threadIdx.x < nr) {
    float s = b1[i];
#pragma unroll
    for (int w = 0; w < 8; w++) s += sh[threadIdx.x][w];
    mid[(size_t)(r0 + threadIdx.x) * B + i] = s / (1.f + __expf(-s));
  }
}

// SelectiveGate fc2 + bias + sigmoid + residual interpolation (+ optional step_embed):
//   g = sigmoid(b2[j] + sum_i mid[r, i] * bf16(W2[i, j]))
//   out[r, j] = a[r, j] + g * (b[r, j] - a[r, j]) + (step_embed ? step_embed[j] : 0)
// W2 is [B, W] (B <= 512). Processes up to 4 rows per block for W2 reuse in prefill.
// Safe for in-place out == a (out_gate). grid ((W + 255) / 256, (R + 3) / 4), block 256
static __global__ void __launch_bounds__(256) loopus_fc2_mix(
    const float* __restrict__ mid, const bf16* __restrict__ W2, const float* __restrict__ b2,
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ step_embed,
    float* __restrict__ out, int R, int W, int B) {
  pdl_wait();
  __shared__ float tv[4][512];
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int r0 = blockIdx.y * 4;
  const int nr = min(4, R - r0);
  for (int rr = 0; rr < nr; rr++) {
    for (int i = threadIdx.x; i < B; i += 256)
      tv[rr][i] = mid[(size_t)(r0 + rr) * B + i];
  }
  __syncthreads();
  if (j >= W) return;
  const float bias = b2[j];
  const float se = step_embed ? step_embed[j] : 0.f;
  float acc[4] = {bias, bias, bias, bias};
  for (int i = 0; i < B; i++) {
    const float w = __bfloat162float(W2[(size_t)i * W + j]);
    for (int rr = 0; rr < nr; rr++) acc[rr] = fmaf(tv[rr][i], w, acc[rr]);
  }
  for (int rr = 0; rr < nr; rr++) {
    const size_t idx = (size_t)(r0 + rr) * W + j;
    const float g = 1.f / (1.f + __expf(-acc[rr]));
    const float av = a[idx], bv = b[idx];
    out[idx] = av + g * (bv - av) + se;
  }
}

// Low-rank stage A: tmp[r, i] = sum_k x[r, k] * bf16(A[i, k]).
// Supports T_IN = float or __half; processes up to 4 rows per block for weight reuse in prefill.
// A is [rank, K] (K % 8 == 0). grid (rank, (R + 3) / 4), block 256
template <typename T_IN>
static __global__ void __launch_bounds__(256) proj_a(
    const T_IN* __restrict__ x, const bf16* __restrict__ A, float* __restrict__ tmp,
    int R, int K, int rank) {
  pdl_wait();
  __shared__ float sh[4][8];
  const int i = blockIdx.x;
  const int r0 = blockIdx.y * 4;
  const int nr = min(4, R - r0);
  const bf16* arow = A + (size_t)i * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int k8 = K >> 3;
  for (int j = threadIdx.x; j < k8; j += 256) {
    const uint4 av = *reinterpret_cast<const uint4*>(arow + (j << 3));
    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    float af[8];
#pragma unroll
    for (int p = 0; p < 4; p++) {
      const float2 f = __bfloat1622float2(ab[p]);
      af[2 * p] = f.x;
      af[2 * p + 1] = f.y;
    }
    for (int rr = 0; rr < nr; rr++) {
      const T_IN* xrow = x + (size_t)(r0 + rr) * K + (j << 3);
      if constexpr (std::is_same_v<T_IN, __half>) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const float2 f = __half22float2(xh[p]);
          acc[rr] = fmaf(f.x, af[2 * p], fmaf(f.y, af[2 * p + 1], acc[rr]));
        }
      } else {
        const float4 x0 = *reinterpret_cast<const float4*>(xrow);
        const float4 x1 = *reinterpret_cast<const float4*>(xrow + 4);
        acc[rr] = fmaf(x0.x, af[0], fmaf(x0.y, af[1], fmaf(x0.z, af[2], fmaf(x0.w, af[3], acc[rr]))));
        acc[rr] = fmaf(x1.x, af[4], fmaf(x1.y, af[5], fmaf(x1.z, af[6], fmaf(x1.w, af[7], acc[rr]))));
      }
    }
  }
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  for (int rr = 0; rr < nr; rr++) {
    float v = acc[rr];
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if (lane == 0) sh[rr][wp] = v;
  }
  __syncthreads();
  if (threadIdx.x < nr) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) s += sh[threadIdx.x][w];
    tmp[(size_t)(r0 + threadIdx.x) * rank + i] = s;
  }
}

// Low-rank stage B: out[r, out_off + j] (+)= sum_i tmp[r, i] * bf16(B[i, j]).
// B is [rank, N] (rank <= 128). grid ((N + 255) / 256, R), block 256
template <bool ADD = true>
static __global__ void __launch_bounds__(256) proj_b(
    const float* __restrict__ tmp, const bf16* __restrict__ B, float* __restrict__ out,
    int N, int rank, int out_stride, int out_off) {
  pdl_wait();
  __shared__ float tv[128];
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (threadIdx.x < rank) tv[threadIdx.x] = tmp[(size_t)r * rank + threadIdx.x];
  __syncthreads();
  if (j >= N) return;
  float acc = 0.f;
  for (int i = 0; i < rank; i++) acc = fmaf(tv[i], __bfloat162float(B[(size_t)i * N + j]), acc);
  const size_t idx = (size_t)r * out_stride + out_off + j;
  if constexpr (ADD) out[idx] += acc;
  else out[idx] = acc;
}

// Zero shared-expert routing weight so the standard routed-expert kernels skip contributing the base shared expert.
static __global__ void zero_shared_slot_w(float* __restrict__ slot_w, const int* __restrict__ n_slots, int R) {
  const int r = threadIdx.x;
  if (r < R) {
    const int sh_slot = *n_slots - 1;
    if (sh_slot >= 0) slot_w[(size_t)sh_slot * R + r] = 0.f;
  }
}

static __global__ void zero_shared_pair_w(float* __restrict__ pair_w, int R, int K1) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r < R) pair_w[(size_t)r * K1 + (K1 - 1)] = 0.f;
}

// Standalone shared-expert gate_up + pre-SiLU LoRA deltas (d_gate, d_up) -> h_sh [R][inter] (f16).
// Reuses fp4::accumulate_wide_grouped<FP4_KSPLIT, NV> (bit-identical to grouped_gate_up_wide<NV> / fp4_moe_gate_up).
// grid ((R + 63) / 64, (2 * inter + WIDE_ROWS - 1) / WIDE_ROWS), block WIDE_WARPS * 32, smem fp4::GW_SMEM
template <bool NV>
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) shared_gate_up_lora(
    Fp4Matrix Wmat, const __half* __restrict__ x, int R, int inter,
    const float* __restrict__ d_gate, const float* __restrict__ d_up, __half* __restrict__ h_sh) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  const int r0 = blockIdx.x * 64, nrows = min(64, R - r0);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt = blockIdx.y * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  float acc[WIDE_NTW][4];
  fp4::accumulate_wide_grouped<FP4_KSPLIT, NV>(Wmat, x + (size_t)r0 * Wmat.k, Wmat.k, nullptr, nrows, mt, nt0, xs, acc);
  if (mt * 16 >= Wmat.n) return;
  const int j = mt * 8 + g;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < nrows) {
      const size_t idx = (size_t)(r0 + c0) * inter + j;
      const float g0 = acc[n][0] * Wmat.scale2 + d_gate[idx];
      const float u0 = acc[n][2] * Wmat.scale2 + d_up[idx];
      h_sh[idx] = __float2half(g0 / (1.f + __expf(-g0)) * u0);
    }
    if (c1 < nrows) {
      const size_t idx = (size_t)(r0 + c1) * inter + j;
      const float g1 = acc[n][1] * Wmat.scale2 + d_gate[idx];
      const float u1 = acc[n][3] * Wmat.scale2 + d_up[idx];
      h_sh[idx] = __float2half(g1 / (1.f + __expf(-g1)) * u1);
    }
  }
}

// Standalone shared-expert down + d_down, scaled by sigmoid(shared_logit[r]), accumulated into y [R][D].
// grid ((R + 63) / 64, (D + WIDE_ROWS - 1) / WIDE_ROWS), block WIDE_WARPS * 32, smem fp4::GW_SMEM
template <bool NV>
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) shared_down_add_lora(
    Fp4Matrix Wmat, const __half* __restrict__ h_sh, int R,
    const float* __restrict__ d_down, const float* __restrict__ shared_logit, float* __restrict__ y,
    bool f16_out = false) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  const int r0 = blockIdx.x * 64, nrows = min(64, R - r0);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt = blockIdx.y * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  float acc[WIDE_NTW][4];
  fp4::accumulate_wide_grouped<FP4_KSPLIT, NV>(Wmat, h_sh + (size_t)r0 * Wmat.k, Wmat.k, nullptr, nrows, mt, nt0, xs, acc);
  if (mt * 16 >= Wmat.n) return;
  const int n0 = mt * 16 + g, n1 = n0 + 8;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < nrows) {
      const int r = r0 + c0;
      const float sg = 1.f / (1.f + __expf(-shared_logit[r]));
      const float s = sg * Wmat.scale2;
      const size_t base = (size_t)r * Wmat.n;
      float v0 = acc[n][0] * s + sg * d_down[base + n0];
      float v1 = acc[n][2] * s + sg * d_down[base + n1];
      if (f16_out) { v0 = __half2float(__float2half(v0)); v1 = __half2float(__float2half(v1)); }
      y[base + n0] += v0;
      y[base + n1] += v1;
    }
    if (c1 < nrows) {
      const int r = r0 + c1;
      const float sg = 1.f / (1.f + __expf(-shared_logit[r]));
      const float s = sg * Wmat.scale2;
      const size_t base = (size_t)r * Wmat.n;
      float v0 = acc[n][1] * s + sg * d_down[base + n0];
      float v1 = acc[n][3] * s + sg * d_down[base + n1];
      if (f16_out) { v0 = __half2float(__float2half(v0)); v1 = __half2float(__float2half(v1)); }
      y[base + n0] += v0;
      y[base + n1] += v1;
    }
  }
}

}  // namespace ve::q4_loop
