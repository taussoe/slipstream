#pragma once
// Kernels for Mistral Large 5 / NemoChonk (Nano-95B & Flash-422B):
//   - 3-stream Wide Residual (write + read + RMSNorm, FP32 streams with optional BF16 rounding)
//   - Gated DeltaProduct (GDP): causal conv1d (k=4) + silu, L2-norm q/k, bounded softplus log-decay,
//     num_householder=3 lazy-commit recurrence (DK=128, DV=64), RMSNormGated (norm_before_gate=False)
//   - DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256): FP8 528-byte paged KV cache, LayerNorm +
//     FP8 Lightning Indexer + causal topk=2048 + flash-decoding split-K sparse MQA attention
//   - Shortcut Latent MoE: sigmoid + bias routing (both "score" and "logit" bias spaces), topk=10,
//     pair grouping, Clamped Squared-ReLU, routed_expert_norm
//   - MTP (1-layer DSA+MoE): megatron norm_e / norm_h concat, single-stream add+RMSNorm
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "comm/comm_dev.cuh"
#include "kernels/ops.cuh"
#include "kernels/pdl.cuh"
#include "kernels/seq.cuh"

namespace ve::nc {

using bf16 = __nv_bfloat16;

constexpr int NUM_STREAMS = 3;
constexpr int GDP_DK = 128;
constexpr int GDP_DV = 64;
constexpr int GDP_HH = 3;
constexpr int GDP_CONV_K = 4;
constexpr int DSA_HD = 256;
constexpr int IDX_HD = 128;
constexpr int KV_PG = 256;          // positions per physical KV page
constexpr int KV_PG_SHIFT = 8;
constexpr int KV_PG_MASK = KV_PG - 1;
constexpr int FP8_KV_ROW_BYTES = 528;   // 256 K e4m3 + 256 V e4m3 + 4 fp32 scales
constexpr int FP8_IDX_ROW_BYTES = 132;  // 128 K e4m3 + 1 fp32 scale

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }

__device__ __forceinline__ float pow2ceil_ue8m0(float amax, float fp8_max) {
  const float s = fmaxf(amax, 0.f) / fp8_max;
  if (s <= 0.f) return 0.f;
  uint32_t bits = __float_as_uint(s);
  bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  return __uint_as_float(bits);
}

// ---- Wide Residual: init 3 streams from embed[tok[r]] (grid R, block 256) ----
static __global__ void embed_wide(const bf16* __restrict__ emb, const int* __restrict__ tok, int D,
                                  float* __restrict__ streams) {
  const int r = blockIdx.x;
  const bf16* e = emb + (size_t)tok[r] * D;
  float* st = streams + (size_t)r * NUM_STREAMS * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __bfloat162float(e[d]);
    st[d] = v;
    st[D + d] = v;
    st[2 * D + d] = v;
  }
}

// ---- Wide Residual Read + RMSNorm -> bf16 AND f16 (both optional). grid R, block 256 ----
static __global__ void wide_read_norm(const float* __restrict__ streams, const float* __restrict__ read_logit,
                                      const float* __restrict__ w, int D, float eps, bool round_mix_bf16,
                                      bf16* __restrict__ out_bf, __half* __restrict__ out_h,
                                      float* __restrict__ out_f32 = nullptr) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* st = streams + (size_t)r * NUM_STREAMS * D;
  const float f0 = ops::sigmoidf(read_logit[0]);
  const float f1 = ops::sigmoidf(read_logit[1]);
  const float f2 = ops::sigmoidf(read_logit[2]);
  float ss = 0.f;
  for (int d = tid; d < D; d += blockDim.x) {
    float m = f0 * st[d] + f1 * st[D + d] + f2 * st[2 * D + d];
    if (round_mix_bf16) m = bfr(m);
    ss += m * m;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    float m = f0 * st[d] + f1 * st[D + d] + f2 * st[2 * D + d];
    if (round_mix_bf16) m = bfr(m);
    const float v = m * inv * w[d];
    if (out_bf) out_bf[(size_t)r * D + d] = __float2bfloat16(v);
    if (out_h) out_h[(size_t)r * D + d] = __float2half(bfr(v));
    if (out_f32) out_f32[(size_t)r * D + d] = v;
  }
}

// ---- Wide Residual Write (+ optional extra_update, optional bf16 stream rounding). grid (ceil(D/256), R), block 256 ----
static __global__ void wide_write(float* __restrict__ streams, const float* __restrict__ update,
                                  const float* __restrict__ extra, const float* __restrict__ write_logit,
                                  const float* __restrict__ ret_logit, float max_forget, int D, bool round_stream_bf16) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  float u = update[(size_t)r * D + d];
  if (extra) u += extra[(size_t)r * D + d];
  float* st = streams + (size_t)r * NUM_STREAMS * D + d;
#pragma unroll
  for (int s = 0; s < NUM_STREAMS; s++) {
    const float w = 2.f * ops::sigmoidf(write_logit[s]);
    const float ret = 1.f - max_forget * ops::sigmoidf(-ret_logit[s]);
    float nv = st[(size_t)s * D] * ret + u * w;
    if (round_stream_bf16) nv = bfr(nv);
    st[(size_t)s * D] = nv;
  }
}

// ---- Clamped Squared-ReLU: f32 -> f16 (for MXFP8 GEMMs) or bf16. grid (ceil(n/256), 1), block 256 ----
static __global__ void clamped_relu2_f16(const float* __restrict__ x, size_t n, float clamp_scale,
                                         __half* __restrict__ out_h, bf16* __restrict__ out_bf) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float c = clamp_scale * tanhf(x[i] / clamp_scale);
  const float r = c > 0.f ? c : 0.f;
  const float v = r * r;
  if (out_h) out_h[i] = __float2half(bfr(v));
  if (out_bf) out_bf[i] = __float2bfloat16(v);
}

// ---- RMSNorm f32 -> bf16 / f16 (e.g., routed_expert_norm, MTP norms). grid R, block 256 ----
static __global__ void rms_norm_rows(const float* __restrict__ x, const float* __restrict__ w, int D, float eps,
                                     bf16* __restrict__ out_bf, __half* __restrict__ out_h,
                                     float* __restrict__ out_f32 = nullptr) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  float ss = 0.f;
  for (int d = tid; d < D; d += blockDim.x) ss += xr[d] * xr[d];
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    const float v = xr[d] * inv * w[d];
    if (out_bf) out_bf[(size_t)r * D + d] = __float2bfloat16(v);
    if (out_h) out_h[(size_t)r * D + d] = __float2half(bfr(v));
    if (out_f32) out_f32[(size_t)r * D + d] = v;
  }
}

// ---- LayerNorm bf16/f32 -> f16 + bf16 (DSA indexer q_input_norm). grid R, block 256 ----
static __global__ void layer_norm_rows(const bf16* __restrict__ x, const float* __restrict__ w,
                                       const float* __restrict__ b, int D, float eps, __half* __restrict__ out_h,
                                       bf16* __restrict__ out_bf) {
  __shared__ float sh1[32], sh2[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const bf16* xr = x + (size_t)r * D;
  float sum = 0.f;
  for (int d = tid; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
  const float mean = ops::block_sum(sum, sh1) / D;
  float var = 0.f;
  for (int d = tid; d < D; d += blockDim.x) {
    const float df = __bfloat162float(xr[d]) - mean;
    var += df * df;
  }
  const float inv = rsqrtf(ops::block_sum(var, sh2) / D + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    const float v = (__bfloat162float(xr[d]) - mean) * inv * w[d] + b[d];
    if (out_h) out_h[(size_t)r * D + d] = __float2half(bfr(v));
    if (out_bf) out_bf[(size_t)r * D + d] = __float2bfloat16(v);
  }
}

// ---- Add f32 vectors: y[i] += x[i]. ----
static __global__ void add_f32(float* __restrict__ y, const float* __restrict__ x, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}

// ---- Batch-invariant BF16 decode GEMV: y[r][n] = sum_k W[n][k] * x[r][k] (exact same K-order for any R <= 16).
// Each warp computes 1 output row n for all R tokens simultaneously (4 warps per block -> 4 output rows/block).
// Templated for RR = 1..8 (minimal register pressure & unrolled inner loop); generic fallback for R = 9..16.
// grid (ceil(N/4), 1), block 128
template <int RR>
static __global__ void __launch_bounds__(128)
bf16_gemv_dec_t(const bf16* __restrict__ W, int N, int K, const bf16* __restrict__ x, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;
  const bf16* wr = W + (size_t)n * K;
  float acc[RR];
#pragma unroll
  for (int r = 0; r < RR; r++) acc[r] = 0.f;
  const int k8 = K >> 3;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr) + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    const float2 w2 = __bfloat1622float2(wb[2]);
    const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
    for (int r = 0; r < RR; r++) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * K) + i);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 x0 = __bfloat1622float2(xb[0]);
      const float2 x1 = __bfloat1622float2(xb[1]);
      const float2 x2 = __bfloat1622float2(xb[2]);
      const float2 x3 = __bfloat1622float2(xb[3]);
      acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
               fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]))))))));
    }
  }
#pragma unroll
  for (int r = 0; r < RR; r++) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * N + n] = v;
  }
}

static __global__ void __launch_bounds__(128)
bf16_gemv_dec(const bf16* __restrict__ W, int N, int K, const bf16* __restrict__ x, int R, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;
  const bf16* wr = W + (size_t)n * K;
  float acc[16];
#pragma unroll
  for (int r = 0; r < 16; r++) acc[r] = 0.f;
  // Vectorized 8-bf16 (16-byte) loads along K; every token r uses the exact same lane-sum order!
  const int k8 = K >> 3;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr) + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    const float2 w2 = __bfloat1622float2(wb[2]);
    const float2 w3 = __bfloat1622float2(wb[3]);
    for (int r = 0; r < R; r++) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * K) + i);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 x0 = __bfloat1622float2(xb[0]);
      const float2 x1 = __bfloat1622float2(xb[1]);
      const float2 x2 = __bfloat1622float2(xb[2]);
      const float2 x3 = __bfloat1622float2(xb[3]);
      acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
               fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]))))))));
    }
  }
  for (int r = 0; r < R; r++) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * N + n] = v;
  }
}

// ---- Float32 -> bf16 / f16 cast ----
static __global__ void cast_f32(const float* __restrict__ x, size_t n, bf16* __restrict__ out_bf,
                                __half* __restrict__ out_h) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  if (out_bf) out_bf[i] = __float2bfloat16(v);
  if (out_h) out_h[i] = __float2half(bfr(v));
}

// ---- bf16 -> f16 cast (for feeding bf16 outputs into ve::fp8::quant_mx8) ----
static __global__ void bf16_to_f16(const bf16* __restrict__ x, size_t n, __half* __restrict__ y) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(__bfloat162float(x[i]));
}

// ============================================================================================================
// GDP (Gated DeltaProduct: num_householder=3, DK=128, DV=64, causal conv1d k=4 + silu, lazy-commit recurrence)
// ============================================================================================================

struct GdpToken {
  const float* q;     // [H_loc][128] L2-normalized and scaled by 128^-0.5
  const float* k;     // [H_loc][3][128] L2-normalized
  const float* v;     // [H_loc][3][64]
  const float* g;     // [H_loc] log-decay (clamped to lower_bound)
  const float* beta;  // [H_loc][3] sigmoid(beta_logits)
};

// Causal depthwise conv1d (k=4) + SiLU over mixed_qkv (columns [0 .. conv_dim-1] of wqkvg_out [R, wqkvg_n]).
// Uses ring buffer conv_state [3][conv_dim] (the 3 tokens BEFORE pos0 of this sequence):
//   - When commit_conv == true (prefill): advances conv_state to hold the last 3 raw inputs of this step.
//   - When commit_conv == false (decode/verify): reads conv_state (which was updated by accept() to the last
//     accepted token!) and saves raw inputs into conv_ring[slot][r] so accept(n) can advance conv_state by n!
// grid (ceil(conv_dim/256), 1), block 256
static __global__ void gdp_conv1d_silu(const float* __restrict__ wqkvg, int wqkvg_ld, const float* __restrict__ conv_w,
                                       int conv_dim, int R, int pos0, float* __restrict__ conv_state,
                                       float* __restrict__ raw_save, float* __restrict__ out_qkv, bool commit_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const float w0 = conv_w[(size_t)c * 4 + 0];
  const float w1 = conv_w[(size_t)c * 4 + 1];
  const float w2 = conv_w[(size_t)c * 4 + 2];
  const float w3 = conv_w[(size_t)c * 4 + 3];
  float h0 = (pos0 == 0) ? 0.f : conv_state[0 * (size_t)conv_dim + c];
  float h1 = (pos0 == 0) ? 0.f : conv_state[1 * (size_t)conv_dim + c];
  float h2 = (pos0 == 0) ? 0.f : conv_state[2 * (size_t)conv_dim + c];
  for (int r = 0; r < R; r++) {
    const float x = wqkvg[(size_t)r * wqkvg_ld + c];
    if (raw_save) raw_save[(size_t)r * conv_dim + c] = x;
    const float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
    out_qkv[(size_t)r * conv_dim + c] = ops::siluf(y);
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
  if (commit_conv) {
    conv_state[0 * (size_t)conv_dim + c] = h0;
    conv_state[1 * (size_t)conv_dim + c] = h1;
    conv_state[2 * (size_t)conv_dim + c] = h2;
  }
}

// Advance conv_state by n accepted rows from raw_save [max_r][conv_dim] (after MTP verify accept(n)).
static __global__ void gdp_conv_commit(float* __restrict__ conv_state, const float* __restrict__ raw_save,
                                       int conv_dim, int n) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim || n <= 0) return;
  float h0 = conv_state[0 * (size_t)conv_dim + c];
  float h1 = conv_state[1 * (size_t)conv_dim + c];
  float h2 = conv_state[2 * (size_t)conv_dim + c];
  for (int r = 0; r < n; r++) {
    h0 = h1;
    h1 = h2;
    h2 = raw_save[(size_t)r * conv_dim + c];
  }
  conv_state[0 * (size_t)conv_dim + c] = h0;
  conv_state[1 * (size_t)conv_dim + c] = h1;
  conv_state[2 * (size_t)conv_dim + c] = h2;
}

// L2-normalize q (and scale by 128^-0.5) and k[0..2] in-place inside out_qkv [R][conv_dim],
// and compute g (bounded softplus log-decay) & beta (sigmoid) from wdb_out [R][4*H_loc].
// grid (H_loc, R), block 128
static __global__ void gdp_prep_qk_gb(float* __restrict__ out_qkv, int conv_dim, int H_loc,
                                      const float* __restrict__ wdb, const float* __restrict__ A_log,
                                      const float* __restrict__ dt_bias, float lower_bound, bool has_lb,
                                      float* __restrict__ q_dst, float* __restrict__ k_dst, float* __restrict__ v_dst,
                                      float* __restrict__ g_dst, float* __restrict__ beta_dst) {
  __shared__ float sh_q[4];
  __shared__ float sh_k[GDP_HH][4];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int q_dim = H_loc * GDP_DK;
  const int k_dim = H_loc * GDP_HH * GDP_DK;
  const float* row = out_qkv + (size_t)r * conv_dim;

  // L2 norm q[h] and scale by 128^-0.5
  const float qv = row[h * GDP_DK + tid];
  float sq = qv * qv;
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((tid & 31) == 0) sh_q[tid >> 5] = sq;
  __syncthreads();
  const float q_inv = rsqrtf(sh_q[0] + sh_q[1] + sh_q[2] + sh_q[3] + 1e-6f) * 0.08838834764831845f;  // 1/sqrt(128)
  q_dst[((size_t)r * H_loc + h) * GDP_DK + tid] = qv * q_inv;

  // L2 norm k[h][hh=0..2] (distinct shared slot per hh -> zero WAR race, zero extra barriers!)
  for (int hh = 0; hh < GDP_HH; hh++) {
    const float kv = row[q_dim + (h * GDP_HH + hh) * GDP_DK + tid];
    float sk = kv * kv;
    for (int o = 16; o; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    if ((tid & 31) == 0) sh_k[hh][tid >> 5] = sk;
    __syncthreads();
    const float k_inv = rsqrtf(sh_k[hh][0] + sh_k[hh][1] + sh_k[hh][2] + sh_k[hh][3] + 1e-6f);
    k_dst[(((size_t)r * H_loc + h) * GDP_HH + hh) * GDP_DK + tid] = kv * k_inv;
  }

  // Copy v[h][hh=0..2] (64 floats per hh -> 192 floats)
  for (int i = tid; i < GDP_HH * GDP_DV; i += 128) {
    v_dst[((size_t)r * H_loc + h) * (GDP_HH * GDP_DV) + i] = row[q_dim + k_dim + h * (GDP_HH * GDP_DV) + i];
  }

  // Compute g[h] and beta[h][0..2]
  if (tid == 0) {
    const float* db = wdb + (size_t)r * (4 * H_loc);
    const float x = db[h] + dt_bias[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    float g = -expf(A_log[h]) * sp;
    if (has_lb && g < lower_bound) g = lower_bound;
    g_dst[(size_t)r * H_loc + h] = g;
    for (int hh = 0; hh < GDP_HH; hh++) {
      beta_dst[((size_t)r * H_loc + h) * GDP_HH + hh] = ops::sigmoidf(db[H_loc + h * GDP_HH + hh]);
    }
  }
}

// Fill GdpToken pointer table for R rows on device
static __global__ void gdp_fill_table(GdpToken* __restrict__ tab, int R, int H_loc,
                                      const float* q, const float* k, const float* v,
                                      const float* g, const float* beta) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  tab[r].q = q + (size_t)r * H_loc * GDP_DK;
  tab[r].k = k + (size_t)r * H_loc * GDP_HH * GDP_DK;
  tab[r].v = v + (size_t)r * H_loc * GDP_HH * GDP_DV;
  tab[r].g = g + (size_t)r * H_loc;
  tab[r].beta = beta + (size_t)r * H_loc * GDP_HH;
}

// GDP Lazy-Commit Recurrence (DK=128, DV=64, HH=3) with 8-token shared-memory tiling:
// Each block owns one head h and 32 of the 64 v-columns (grid: (H_loc, 2), block: 256 threads).
// Thread layout: warp w (0..7), lane l (0..31), kg = l >> 2 (0..7, 16 k-rows each), cl = w * 4 + (l & 3).
constexpr int GDP_SPLIT = 2;
constexpr int GDP_COLS = GDP_DV / GDP_SPLIT;  // 32
constexpr int GDP_TT = 8;                     // tokens staged per shared-memory tile (8x fewer barriers!)
static __global__ void __launch_bounds__(256)
gdp_recurrence(float* __restrict__ S, const GdpToken* __restrict__ pending, int P,
               const GdpToken* __restrict__ fresh, int R, int H_loc, float* __restrict__ out,
               bool commit_fresh, bool zero_init) {
  constexpr int KP = 17;  // padded stride of 16-row k/q group
  __shared__ float k_sh[GDP_TT][GDP_HH][8 * KP];
  __shared__ float q_sh[GDP_TT][8 * KP];
  __shared__ float v_sh[GDP_TT][GDP_HH][GDP_COLS];
  __shared__ float g_sh[GDP_TT];
  __shared__ float b_sh[GDP_TT][GDP_HH];
  __shared__ float st[GDP_DK][GDP_COLS + 1];
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, kg = l >> 2;
  const int cl = w * 4 + (l & 3), h = blockIdx.x, c0 = blockIdx.y * GDP_COLS;
  float* Sh = S + (size_t)h * GDP_DK * GDP_DV;

  if (zero_init) {
#pragma unroll
    for (int i = 0; i < 16; i++) st[kg * 16 + i][cl] = 0.f;
  } else {
    for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
      st[i / GDP_COLS][i % GDP_COLS] = Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS];
  }
  __syncthreads();
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; i++) s[i] = st[kg * 16 + i][cl];

  const int T = P + R;
  for (int t0 = 0; t0 < T; t0 += GDP_TT) {
    const int tn = min(GDP_TT, T - t0);
    __syncthreads();
    for (int i = tid; i < tn * GDP_HH * GDP_DK; i += 256) {
      const int tt = i / (GDP_HH * GDP_DK), rem = i % (GDP_HH * GDP_DK);
      const int hh = rem / GDP_DK, kk = rem % GDP_DK;
      const int t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      k_sh[tt][hh][(kk >> 4) * KP + (kk & 15)] = tk.k[(h * GDP_HH + hh) * GDP_DK + kk];
    }
    for (int i = tid; i < tn * GDP_DK; i += 256) {
      const int tt = i / GDP_DK, kk = i % GDP_DK, t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      q_sh[tt][(kk >> 4) * KP + (kk & 15)] = tk.q[h * GDP_DK + kk];
    }
    for (int i = tid; i < tn * GDP_HH * GDP_COLS; i += 256) {
      const int tt = i / (GDP_HH * GDP_COLS), rem = i % (GDP_HH * GDP_COLS);
      const int hh = rem / GDP_COLS, cc = rem % GDP_COLS, t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      v_sh[tt][hh][cc] = tk.v[(h * GDP_HH + hh) * GDP_DV + c0 + cc];
    }
    if (tid < tn) {
      const int t = t0 + tid;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      g_sh[tid] = expf(tk.g[h]);
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) b_sh[tid][hh] = tk.beta[h * GDP_HH + hh];
    }
    __syncthreads();

    for (int tt = 0; tt < tn; tt++) {
      const int t = t0 + tt;
      const float decay = g_sh[tt];
#pragma unroll
      for (int i = 0; i < 16; i++) s[i] *= decay;
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) {
        const float* kk = &k_sh[tt][hh][kg * KP];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) mem = fmaf(s[i], kk[i], mem);
        mem += __shfl_xor_sync(0xffffffffu, mem, 4);
        mem += __shfl_xor_sync(0xffffffffu, mem, 8);
        mem += __shfl_xor_sync(0xffffffffu, mem, 16);
        const float d = (v_sh[tt][hh][cl] - mem) * b_sh[tt][hh];
#pragma unroll
        for (int i = 0; i < 16; i++) s[i] = fmaf(kk[i], d, s[i]);
      }
      if (t >= P) {
        const float* qq = &q_sh[tt][kg * KP];
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o = fmaf(s[i], qq[i], o);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        if (kg == 0) out[((size_t)(t - P) * H_loc + h) * GDP_DV + c0 + cl] = o;
      }
      if (t == P - 1 || (commit_fresh && t == T - 1)) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) st[kg * 16 + i][cl] = s[i];
      }
    }
    if (P >= t0 + 1 && P <= t0 + tn) {
      __syncthreads();
      for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
        Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = st[i / GDP_COLS][i % GDP_COLS];
    }
  }
  if ((commit_fresh && T > 0 && P != T) || (zero_init && T == 0)) {
    __syncthreads();
    for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
      Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = (zero_init && T == 0) ? 0.f : st[i / GDP_COLS][i % GDP_COLS];
  }
}

// Control block in device memory for CUDA-graph-capturable decode steps:
//   ctl[0] = pos0, ctl[1] = P (gdp_pending), ctl[2] = cur (gdp_buf 0|1), ctl[3] = slot
enum { NC_POS0 = 0, NC_P = 1, NC_CUR = 2, NC_SLOT = 3 };

static __global__ void gdp_conv1d_silu_ctl(const float* __restrict__ wqkvg, int wqkvg_ld, const float* __restrict__ conv_w,
                                           int conv_dim, int R, const int* __restrict__ ctl,
                                           float* __restrict__ conv_state_base, size_t conv_sl, int gi,
                                           float* __restrict__ raw_save_base, size_t raw_sl, int max_r,
                                           float* __restrict__ out_qkv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const int pos0 = ctl[NC_POS0], slot = ctl[NC_SLOT];
  float* conv_state = conv_state_base + (size_t)slot * conv_sl + (size_t)gi * 3 * conv_dim;
  float* raw_save = raw_save_base + (size_t)slot * raw_sl + (size_t)gi * max_r * conv_dim;
  const float w0 = conv_w[(size_t)c * 4 + 0];
  const float w1 = conv_w[(size_t)c * 4 + 1];
  const float w2 = conv_w[(size_t)c * 4 + 2];
  const float w3 = conv_w[(size_t)c * 4 + 3];
  float h0 = (pos0 == 0) ? 0.f : conv_state[0 * (size_t)conv_dim + c];
  float h1 = (pos0 == 0) ? 0.f : conv_state[1 * (size_t)conv_dim + c];
  float h2 = (pos0 == 0) ? 0.f : conv_state[2 * (size_t)conv_dim + c];
  for (int r = 0; r < R; r++) {
    const float x = wqkvg[(size_t)r * wqkvg_ld + c];
    raw_save[(size_t)r * conv_dim + c] = x;
    const float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
    out_qkv[(size_t)r * conv_dim + c] = ops::siluf(y);
    h0 = h1; h1 = h2; h2 = x;
  }
}

// Graph-capturable gdp_prep_qk_gb: selects destination buffer from ctl[NC_CUR] & ctl[NC_SLOT] on device!
static __global__ void gdp_prep_qk_gb_ctl(float* __restrict__ out_qkv, int conv_dim, int H_loc,
                                          const float* __restrict__ wdb, const float* __restrict__ A_log,
                                          const float* __restrict__ dt_bias, float lower_bound, bool has_lb,
                                          const int* __restrict__ ctl, int n_gdp, int gi, int max_r,
                                          float* __restrict__ q_base, float* __restrict__ k_base,
                                          float* __restrict__ v_base, float* __restrict__ g_base,
                                          float* __restrict__ b_base, GdpToken* __restrict__ tab_base) {
  __shared__ float sh_q[4];
  __shared__ float sh_k[GDP_HH][4];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int cur = ctl[NC_CUR], slot = ctl[NC_SLOT];
  const size_t idx0 = (((size_t)slot * n_gdp + gi) * 2 + cur) * max_r;
  float* q_dst = q_base + idx0 * H_loc * GDP_DK;
  float* k_dst = k_base + idx0 * H_loc * GDP_HH * GDP_DK;
  float* v_dst = v_base + idx0 * H_loc * GDP_HH * GDP_DV;
  float* g_dst = g_base + idx0 * H_loc;
  float* beta_dst = b_base + idx0 * H_loc * GDP_HH;

  const int q_dim = H_loc * GDP_DK;
  const int k_dim = H_loc * GDP_HH * GDP_DK;
  const float* row = out_qkv + (size_t)r * conv_dim;

  const float qv = row[h * GDP_DK + tid];
  float sq = qv * qv;
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((tid & 31) == 0) sh_q[tid >> 5] = sq;
  __syncthreads();
  const float q_inv = rsqrtf(sh_q[0] + sh_q[1] + sh_q[2] + sh_q[3] + 1e-6f) * 0.08838834764831845f;
  q_dst[((size_t)r * H_loc + h) * GDP_DK + tid] = qv * q_inv;

  for (int hh = 0; hh < GDP_HH; hh++) {
    const float kv = row[q_dim + (h * GDP_HH + hh) * GDP_DK + tid];
    float sk = kv * kv;
    for (int o = 16; o; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    if ((tid & 31) == 0) sh_k[hh][tid >> 5] = sk;
    __syncthreads();
    const float k_inv = rsqrtf(sh_k[hh][0] + sh_k[hh][1] + sh_k[hh][2] + sh_k[hh][3] + 1e-6f);
    k_dst[(((size_t)r * H_loc + h) * GDP_HH + hh) * GDP_DK + tid] = kv * k_inv;
  }
  for (int i = tid; i < GDP_HH * GDP_DV; i += 128) {
    v_dst[((size_t)r * H_loc + h) * (GDP_HH * GDP_DV) + i] = row[q_dim + k_dim + h * (GDP_HH * GDP_DV) + i];
  }
  if (tid == 0) {
    const float* db = wdb + (size_t)r * (4 * H_loc);
    const float x = db[h] + dt_bias[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    float g = -expf(A_log[h]) * sp;
    if (has_lb && g < lower_bound) g = lower_bound;
    g_dst[(size_t)r * H_loc + h] = g;
    for (int hh = 0; hh < GDP_HH; hh++) {
      beta_dst[((size_t)r * H_loc + h) * GDP_HH + hh] = ops::sigmoidf(db[H_loc + h * GDP_HH + hh]);
    }
    if (h == 0) {
      GdpToken& tk = tab_base[idx0 + r];
      tk.q = q_dst + (size_t)r * H_loc * GDP_DK;
      tk.k = k_dst + (size_t)r * H_loc * GDP_HH * GDP_DK;
      tk.v = v_dst + (size_t)r * H_loc * GDP_HH * GDP_DV;
      tk.g = g_dst + (size_t)r * H_loc;
      tk.beta = beta_dst + (size_t)r * H_loc * GDP_HH;
    }
  }
}

// Graph-capturable gdp_recurrence: reads P, cur, slot from ctl_dev_!
static __global__ void __launch_bounds__(256)
gdp_recurrence_ctl(float* __restrict__ S_base, size_t S_sl, const GdpToken* __restrict__ tab_base,
                   int n_gdp, int gi, int max_r, const int* __restrict__ ctl, int R, int H_loc,
                   float* __restrict__ out) {
  constexpr int KP = 17;
  __shared__ float k_sh[GDP_TT][GDP_HH][8 * KP];
  __shared__ float q_sh[GDP_TT][8 * KP];
  __shared__ float v_sh[GDP_TT][GDP_HH][GDP_COLS];
  __shared__ float g_sh[GDP_TT];
  __shared__ float b_sh[GDP_TT][GDP_HH];
  __shared__ float st[GDP_DK][GDP_COLS + 1];
  const int pos0 = ctl[NC_POS0], P = (pos0 == 0) ? 0 : ctl[NC_P], cur = ctl[NC_CUR], slot = ctl[NC_SLOT];
  const size_t lc_base = ((size_t)slot * n_gdp + gi) * 2;
  const GdpToken* pending = tab_base + (lc_base + (cur ^ 1)) * max_r;
  const GdpToken* fresh = tab_base + (lc_base + cur) * max_r;
  float* Sh = S_base + (size_t)slot * S_sl + ((size_t)gi * H_loc + blockIdx.x) * GDP_DK * GDP_DV;

  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, kg = l >> 2;
  const int cl = w * 4 + (l & 3), h = blockIdx.x, c0 = blockIdx.y * GDP_COLS;
  for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
    st[i / GDP_COLS][i % GDP_COLS] = (pos0 == 0) ? 0.f : Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS];
  __syncthreads();
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; i++) s[i] = st[kg * 16 + i][cl];

  const int T = P + R;
  for (int t0 = 0; t0 < T; t0 += GDP_TT) {
    const int tn = min(GDP_TT, T - t0);
    __syncthreads();
    for (int i = tid; i < tn * GDP_HH * GDP_DK; i += 256) {
      const int tt = i / (GDP_HH * GDP_DK), rem = i % (GDP_HH * GDP_DK);
      const int hh = rem / GDP_DK, kk = rem % GDP_DK, t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      k_sh[tt][hh][(kk >> 4) * KP + (kk & 15)] = tk.k[(h * GDP_HH + hh) * GDP_DK + kk];
    }
    for (int i = tid; i < tn * GDP_DK; i += 256) {
      const int tt = i / GDP_DK, kk = i % GDP_DK, t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      q_sh[tt][(kk >> 4) * KP + (kk & 15)] = tk.q[h * GDP_DK + kk];
    }
    for (int i = tid; i < tn * GDP_HH * GDP_COLS; i += 256) {
      const int tt = i / (GDP_HH * GDP_COLS), rem = i % (GDP_HH * GDP_COLS);
      const int hh = rem / GDP_COLS, cc = rem % GDP_COLS, t = t0 + tt;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      v_sh[tt][hh][cc] = tk.v[(h * GDP_HH + hh) * GDP_DV + c0 + cc];
    }
    if (tid < tn) {
      const int t = t0 + tid;
      const GdpToken tk = (t < P) ? pending[t] : fresh[t - P];
      g_sh[tid] = expf(tk.g[h]);
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) b_sh[tid][hh] = tk.beta[h * GDP_HH + hh];
    }
    __syncthreads();
    for (int tt = 0; tt < tn; tt++) {
      const int t = t0 + tt;
      const float decay = g_sh[tt];
#pragma unroll
      for (int i = 0; i < 16; i++) s[i] *= decay;
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) {
        const float* kk = &k_sh[tt][hh][kg * KP];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) mem = fmaf(s[i], kk[i], mem);
        mem += __shfl_xor_sync(0xffffffffu, mem, 4);
        mem += __shfl_xor_sync(0xffffffffu, mem, 8);
        mem += __shfl_xor_sync(0xffffffffu, mem, 16);
        const float d = (v_sh[tt][hh][cl] - mem) * b_sh[tt][hh];
#pragma unroll
        for (int i = 0; i < 16; i++) s[i] = fmaf(kk[i], d, s[i]);
      }
      if (t >= P) {
        const float* qq = &q_sh[tt][kg * KP];
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o = fmaf(s[i], qq[i], o);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        if (kg == 0) out[((size_t)(t - P) * H_loc + h) * GDP_DV + c0 + cl] = o;
      }
      if (t == P - 1) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) st[kg * 16 + i][cl] = s[i];
      }
    }
    if (P >= t0 + 1 && P <= t0 + tn) {
      __syncthreads();
      for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
        Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = st[i / GDP_COLS][i % GDP_COLS];
    }
  }
}

// ---- RMSNormGated(norm_before_gate=False, activation="silu", group_size=64) ----
// out = RMSNorm(o * silu(gate)) * o_norm_w.
// gate is at offset conv_dim in wqkvg [R, wqkvg_ld].
// grid (H_loc, R), block 64 (one thread per v_head_dim element!).
static __global__ void gdp_o_norm_gated(const float* __restrict__ o, const float* __restrict__ wqkvg, int wqkvg_ld,
                                        int gate_off, const float* __restrict__ w, int H_loc, float eps,
                                        bf16* __restrict__ out_bf, __half* __restrict__ out_h) {
  __shared__ float sh[2];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;  // 0..63
  const int col = h * GDP_DV + tid;
  const float ov = o[(size_t)r * (H_loc * GDP_DV) + col];
  const float gv = wqkvg[(size_t)r * wqkvg_ld + gate_off + col];
  const float gated = ov * ops::siluf(gv);
  float ss = gated * gated;
  for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  if ((tid & 31) == 0) sh[tid >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((sh[0] + sh[1]) * (1.f / 64.f) + eps);
  const float v = gated * inv * w[col];
  if (out_bf) out_bf[(size_t)r * (H_loc * GDP_DV) + col] = __float2bfloat16(v);
  if (out_h) out_h[(size_t)r * (H_loc * GDP_DV) + col] = __float2half(bfr(v));
}

// ============================================================================================================
// DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256, FP8 KV cache + FP8 Indexer + causal topk=2048)
// ============================================================================================================

// Quantize & write K and V (from wqkv output [R, (H_dsa_loc + 2) * 256]) into flat per-slot FP8 KV cache
// [max_pos][528 B] (or BF16 KV cache [max_pos][512 bf16] when fp8_kv == false, e.g. MTP).
// grid R, block 256
static __global__ void dsa_kv_write(const float* __restrict__ wqkv, int wqkv_ld, int kv_off, int pos0,
                                    uint8_t* __restrict__ kv_fp8, bf16* __restrict__ kv_bf16, bool use_fp8) {
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x, p = pos0 + r;
  const float* k_src = wqkv + (size_t)r * wqkv_ld + kv_off;
  const float* v_src = k_src + DSA_HD;
  if (!use_fp8) {
    bf16* dst = kv_bf16 + (size_t)p * (2 * DSA_HD);
    dst[tid] = __float2bfloat16(k_src[tid]);
    dst[DSA_HD + tid] = __float2bfloat16(v_src[tid]);
    return;
  }
  uint8_t* row = kv_fp8 + (size_t)p * FP8_KV_ROW_BYTES;
  float* scales = reinterpret_cast<float*>(row + 2 * DSA_HD);
  const int grp = tid >> 7;  // 0 for 0..127, 1 for 128..255
  const int lane = tid & 31, warp = tid >> 5;
  for (int part = 0; part < 2; part++) {
    const float val = (part == 0) ? k_src[tid] : v_src[tid];
    float am = fabsf(val);
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sh[warp] = am;
    __syncthreads();
    const float grp_am = fmaxf(fmaxf(sh[grp * 4 + 0], sh[grp * 4 + 1]),
                               fmaxf(sh[grp * 4 + 2], sh[grp * 4 + 3]));
    const float sc = pow2ceil_ue8m0(grp_am, 448.f);
    const float inv = sc > 0.f ? (1.f / sc) : 0.f;
    const float qv = fminf(fmaxf(val * inv, -448.f), 448.f);
    row[part * DSA_HD + tid] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if ((tid & 127) == 0) scales[part * 2 + grp] = sc;
    __syncthreads();
  }
}

// LayerNorm + FP8 quantize indexer K [R, 128] -> idx_k_cache [max_pos][132 B] (128 e4m3 + 1 fp32 scale).
// grid R, block 128
static __global__ void dsa_idx_k_write(const float* __restrict__ k_raw, const float* __restrict__ w,
                                       const float* __restrict__ b, float eps, int pos0,
                                       uint8_t* __restrict__ idx_k_cache) {
  __shared__ float sh_s[4], sh_v[4], sh_a[4];
  const int r = blockIdx.x, tid = threadIdx.x, p = pos0 + r;
  const float x = k_raw[(size_t)r * IDX_HD + tid];
  float s = x;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) sh_s[tid >> 5] = s;
  __syncthreads();
  const float mean = (sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3]) * (1.f / 128.f);
  const float df = x - mean;
  float v = df * df;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) sh_v[tid >> 5] = v;
  __syncthreads();
  const float inv = rsqrtf((sh_v[0] + sh_v[1] + sh_v[2] + sh_v[3]) * (1.f / 128.f) + eps);
  const float normed = bfr(df * inv * w[tid] + b[tid]);
  float am = fabsf(normed);
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if ((tid & 31) == 0) sh_a[tid >> 5] = am;
  __syncthreads();
  const float amax = fmaxf(fmaxf(sh_a[0], sh_a[1]), fmaxf(sh_a[2], sh_a[3]));
  const float sc = pow2ceil_ue8m0(amax, 448.f);
  const float qinv = sc > 0.f ? (1.f / sc) : 0.f;
  uint8_t* row = idx_k_cache + (size_t)p * FP8_IDX_ROW_BYTES;
  row[tid] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(normed * qinv, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
  if (tid == 0) *reinterpret_cast<float*>(row + IDX_HD) = sc;
}

// Fast warp-parallel Indexer scores: each block handles 1 query row r and 8 key positions t (8 warps, 256 threads).
// Query iq[r, 0..ih-1, 0..127] and scaled iw[r, 0..ih-1] are staged once in shared memory; each warp computes
// 1 key position t with coalesced 4-byte fp8 loads per lane (32 lanes x 4 = 128 dims!). ~15x faster than scalar!
// grid (ceil(max_t/8), R), block 256
static __global__ void __launch_bounds__(256)
dsa_idx_scores(const float* __restrict__ iq, const float* __restrict__ iw,
               const uint8_t* __restrict__ idx_k_cache, int idx_heads, int pos0,
               int max_t, float* __restrict__ scores) {
  __shared__ float q_sh[8 * IDX_HD];   // up to 8 indexer heads x 128 dims
  __shared__ float w_sh[8];
  const int r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float w_scale = rsqrtf((float)(IDX_HD * idx_heads));
  for (int i = tid; i < idx_heads * IDX_HD; i += 256)
    q_sh[i] = bfr(iq[(size_t)r * idx_heads * IDX_HD + i]);
  if (tid < idx_heads) w_sh[tid] = iw[(size_t)r * idx_heads + tid] * w_scale;
  __syncthreads();

  const int t = blockIdx.x * 8 + warp;
  if (t >= max_t) return;
  const int p = pos0 + r;
  if (t > p) {
    if (lane == 0) scores[(size_t)r * max_t + t] = -INFINITY;
    return;
  }
  const uint8_t* krow = idx_k_cache + (size_t)t * FP8_IDX_ROW_BYTES;
  const float ksc = *reinterpret_cast<const float*>(krow + IDX_HD);
  const uint32_t k4 = *reinterpret_cast<const uint32_t*>(krow + lane * 4);
  float kf[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    __nv_fp8_e4m3 e;
    e.__x = (uint8_t)((k4 >> (8 * j)) & 0xffu);
    kf[j] = float(e);
  }
  float total = 0.f;
  for (int h = 0; h < idx_heads; h++) {
    const float4 q4 = *reinterpret_cast<const float4*>(&q_sh[h * IDX_HD + lane * 4]);
    float dot = fmaf(q4.x, kf[0], fmaf(q4.y, kf[1], fmaf(q4.z, kf[2], q4.w * kf[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    dot *= ksc;
    if (dot > 0.f) total = fmaf(w_sh[h], dot, total);
  }
  if (lane == 0) scores[(size_t)r * max_t + t] = total;
}

static __device__ __forceinline__ uint32_t f2u_ord(float f) {
  uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// Blackwell BF16 Tensor-Core Lightning Indexer scores for prefill (16 query rows x 64 keys per block, 4 warps = 128 threads).
// Stages 64 FP8 keys -> BF16 ONCE in 17 KiB smem (16x less idx_k DRAM reads) and runs mma.m16n8k16 across all heads!
// grid (ceil(max_t/64), ceil(rc/16)), block 128
static __global__ void __launch_bounds__(128)
dsa_idx_scores_tc_prefill(const float* __restrict__ iq, const float* __restrict__ iw,
                          const uint8_t* __restrict__ idx_k_cache, int idx_heads, int pos0_chunk,
                          int rc, int max_t, float* __restrict__ scores) {
  constexpr int LD = IDX_HD + 8;  // 136 bf16 (bank-conflict-free)
  __shared__ __align__(16) bf16 k_sh[64][LD];
  __shared__ __align__(16) bf16 q_sh[16][LD];
  __shared__ float w_sh[16];

  const int t_base = blockIdx.x * 64;
  const int r0 = blockIdx.y * 16;
  const int tid = threadIdx.x;  // 0..127 (one thread per IDX_HD dim!)
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t_l = lane & 3;
  const float w_scale = rsqrtf((float)(IDX_HD * idx_heads));

  // 1. Cooperatively dequantize 64 FP8 keys -> k_sh[64][128] BF16 ONCE for all heads & 16 query rows
  const int kn = min(64, max_t - t_base);
  for (int tk = 0; tk < kn; tk++) {
    const uint8_t* krow = idx_k_cache + (size_t)(t_base + tk) * FP8_IDX_ROW_BYTES;
    const float ksc = *reinterpret_cast<const float*>(krow + IDX_HD);
    __nv_fp8_e4m3 e;
    e.__x = krow[tid];
    k_sh[tk][tid] = __float2bfloat16(float(e) * ksc);
  }
  for (int tk = kn; tk < 64; tk++) k_sh[tk][tid] = __float2bfloat16(0.f);

  float total[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const int qn = min(16, rc - r0);
  const int tk0 = warp * 16;

  // 2. Accumulate across indexer heads using mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
  for (int h = 0; h < idx_heads; h++) {
    for (int qr = 0; qr < qn; qr++) {
      q_sh[qr][tid] = __float2bfloat16(iq[((size_t)(r0 + qr) * idx_heads + h) * IDX_HD + tid]);
    }
    for (int qr = qn; qr < 16; qr++) q_sh[qr][tid] = __float2bfloat16(0.f);
    if (tid < 16) w_sh[tid] = (tid < qn) ? (iw[(size_t)(r0 + tid) * idx_heads + h] * w_scale) : 0.f;
    __syncthreads();

    float dot[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int k0 = 0; k0 < IDX_HD; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_sh[g][k0 + 2 * t_l]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_sh[g + 8][k0 + 2 * t_l]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_sh[g][k0 + 8 + 2 * t_l]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_sh[g + 8][k0 + 8 + 2 * t_l]);
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const bf16* kp = &k_sh[tk0 + n * 8 + g][k0 + 2 * t_l];
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + 8);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(dot[n][0]), "+f"(dot[n][1]), "+f"(dot[n][2]), "+f"(dot[n][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    const float w0 = w_sh[g], w1 = w_sh[g + 8];
#pragma unroll
    for (int n = 0; n < 2; n++) {
      if (dot[n][0] > 0.f) total[n][0] = fmaf(w0, dot[n][0], total[n][0]);
      if (dot[n][1] > 0.f) total[n][1] = fmaf(w0, dot[n][1], total[n][1]);
      if (dot[n][2] > 0.f) total[n][2] = fmaf(w1, dot[n][2], total[n][2]);
      if (dot[n][3] > 0.f) total[n][3] = fmaf(w1, dot[n][3], total[n][3]);
    }
    __syncthreads();
  }

  // 3. Write causal scores[r0+row][t_base+col]
  const int row0 = r0 + g, row1 = r0 + g + 8;
#pragma unroll
  for (int n = 0; n < 2; n++) {
    const int c0 = t_base + tk0 + n * 8 + 2 * t_l;
    const int c1 = c0 + 1;
    if (row0 < rc) {
      const int p0 = pos0_chunk + row0;
      if (c0 < max_t) scores[(size_t)row0 * max_t + c0] = (c0 > p0) ? -INFINITY : total[n][0];
      if (c1 < max_t) scores[(size_t)row0 * max_t + c1] = (c1 > p0) ? -INFINITY : total[n][1];
    }
    if (row1 < rc) {
      const int p1 = pos0_chunk + row1;
      if (c0 < max_t) scores[(size_t)row1 * max_t + c0] = (c0 > p1) ? -INFINITY : total[n][2];
      if (c1 < max_t) scores[(size_t)row1 * max_t + c1] = (c1 > p1) ? -INFINITY : total[n][3];
    }
  }
}

// Persistent-grid CUDA-Graph-capturable Multi-Row Indexer scores for long-context decode (RR = 1..8).
// Shares EVERY idx_k[t] DRAM load across all RR rows simultaneously (up to 8x less DRAM traffic at 60K-512K context!)
// and computes identical per-(r,t) BF16-Q x FP8-K scores regardless of RR -> 100% bit-exact draft == serial!
// grid (128, 1), block 256 (1024 warps grid-stride over 0 .. max_t-1).
template <int RR>
static __global__ void __launch_bounds__(256)
dsa_idx_scores_ctl_multi(const float* __restrict__ iq, const float* __restrict__ iw,
                         const uint8_t* __restrict__ idx_k_base, size_t idx_sl, int di, int max_pos,
                         int idx_heads, const int* __restrict__ ctl, float* __restrict__ scores) {
  __shared__ __align__(16) bf16 q_sh[RR][8 * IDX_HD];
  __shared__ float w_sh[RR][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int pos0 = ctl[NC_POS0], slot = ctl[NC_SLOT];
  const int max_t = pos0 + RR;
  const float w_scale = rsqrtf((float)(IDX_HD * idx_heads));
  const int qlen = idx_heads * IDX_HD;
#pragma unroll
  for (int r = 0; r < RR; r++) {
    const float* iq_row = iq + (size_t)r * qlen;
    for (int i = tid; i < qlen; i += 256) q_sh[r][i] = __float2bfloat16(iq_row[i]);
    if (tid < idx_heads) w_sh[r][tid] = iw[(size_t)r * idx_heads + tid] * w_scale;
  }
  __syncthreads();

  const uint8_t* idx_k_cache = idx_k_base + (size_t)slot * idx_sl + (size_t)di * max_pos * FP8_IDX_ROW_BYTES;
  const int stride = gridDim.x * 8;
  for (int t = blockIdx.x * 8 + warp; t < max_t; t += stride) {
    const uint8_t* krow = idx_k_cache + (size_t)t * FP8_IDX_ROW_BYTES;
    const float ksc = *reinterpret_cast<const float*>(krow + IDX_HD);
    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(krow + lane * 4);
    float kf[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      __nv_fp8_e4m3 e;
      e.__x = (uint8_t)((k4 >> (8 * j)) & 0xffu);
      kf[j] = float(e);
    }
#pragma unroll
    for (int r = 0; r < RR; r++) {
      const int p = pos0 + r;
      if (t > p) {
        if (lane == 0) scores[(size_t)r * max_t + t] = -INFINITY;
        continue;
      }
      float total = 0.f;
      for (int h = 0; h < idx_heads; h++) {
        const uint2 qv = *reinterpret_cast<const uint2*>(&q_sh[r][h * IDX_HD + lane * 4]);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 q0 = __bfloat1622float2(qb[0]);
        const float2 q1 = __bfloat1622float2(qb[1]);
        float dot = fmaf(q0.x, kf[0], fmaf(q0.y, kf[1], fmaf(q1.x, kf[2], q1.y * kf[3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= ksc;
        if (dot > 0.f) total = fmaf(w_sh[r][h], dot, total);
      }
      if (lane == 0) scores[(size_t)r * max_t + t] = total;
    }
  }
}

// Fast low-contention radix/histogram threshold top-K selection over [0..p] (256 threads + 4-way replicated hist):
// Uses __syncthreads_or fast-skip on empty 256-element chunks (95%+ skipped in 1 cycle at 60K-512K context!)
// and skips tie pass whenever strict-greater already filled K -> 10x faster + 100% deterministic ascending order!
static __global__ void __launch_bounds__(256)
dsa_topk_select(const float* __restrict__ scores, int max_t, int pos0, int K, int* __restrict__ topk_idx) {
  __shared__ unsigned hist[4][256];
  __shared__ int count_gt, target_bucket, out_pos;
  __shared__ int wcnt[8], woff[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bank = warp & 3;
  const int n = pos0 + r + 1;
  int* dst = topk_idx + (size_t)r * K;
  if (n <= K) {
    for (int i = tid; i < K; i += 256) dst[i] = (i < n) ? i : -1;
    return;
  }
  const float* sr = scores + (size_t)r * max_t;
  uint32_t prefix = 0u;
  int rem = K;
  const int n4 = n & ~3;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
    hist[0][tid] = 0u; hist[1][tid] = 0u; hist[2][tid] = 0u; hist[3][tid] = 0u;
    __syncthreads();
    if ((((uintptr_t)sr) & 15u) == 0u) {
      for (int i = tid * 4; i < n4; i += 1024) {
        const float4 fv = *reinterpret_cast<const float4*>(sr + i);
        const uint32_t k0 = f2u_ord(fv.x), k1 = f2u_ord(fv.y), k2 = f2u_ord(fv.z), k3 = f2u_ord(fv.w);
        if ((k0 & mask) == prefix) atomicAdd(&hist[bank][(k0 >> shift) & 0xffu], 1u);
        if ((k1 & mask) == prefix) atomicAdd(&hist[bank][(k1 >> shift) & 0xffu], 1u);
        if ((k2 & mask) == prefix) atomicAdd(&hist[bank][(k2 >> shift) & 0xffu], 1u);
        if ((k3 & mask) == prefix) atomicAdd(&hist[bank][(k3 >> shift) & 0xffu], 1u);
      }
      for (int i = n4 + tid; i < n; i += 256) {
        const uint32_t k = f2u_ord(sr[i]);
        if ((k & mask) == prefix) atomicAdd(&hist[bank][(k >> shift) & 0xffu], 1u);
      }
    } else {
      for (int i = tid; i < n; i += 256) {
        const uint32_t k = f2u_ord(sr[i]);
        if ((k & mask) == prefix) atomicAdd(&hist[bank][(k >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();
    hist[0][tid] += hist[1][tid] + hist[2][tid] + hist[3][tid];
    __syncthreads();
    if (tid == 0) {
      int acc = 0, b = 255;
      for (; b >= 0; b--) {
        if (acc + (int)hist[0][b] >= rem) break;
        acc += (int)hist[0][b];
      }
      target_bucket = max(b, 0);
      count_gt = acc;
    }
    __syncthreads();
    rem -= count_gt;
    prefix |= ((uint32_t)target_bucket << shift);
  }
  const uint32_t thresh = prefix;
  const uint32_t lmask = (1u << lane) - 1u;
  if (tid == 0) out_pos = 0;
  __syncthreads();
  for (int pass_eq = 0; pass_eq < 2; pass_eq++) {
    if (out_pos >= K) break;
    for (int i0 = 0; i0 < n; i0 += 256) {
      if (out_pos >= K) break;
      const int idx = i0 + tid;
      const bool take = (idx < n) && (pass_eq == 0 ? (f2u_ord(sr[idx]) > thresh) : (f2u_ord(sr[idx]) == thresh));
      const uint32_t bm = __ballot_sync(0xffffffffu, take);
      if (!__syncthreads_or(bm != 0u)) continue;
      if (lane == 0) wcnt[warp] = __popc(bm);
      __syncthreads();
      if (tid == 0) {
        int acc = out_pos;
        for (int w = 0; w < 8; w++) { woff[w] = acc; acc += wcnt[w]; }
        out_pos = acc;
      }
      __syncthreads();
      if (take) {
        const int p = woff[warp] + __popc(bm & lmask);
        if (p < K) dst[p] = idx;
      }
      __syncthreads();
    }
  }
}

// Graph-capturable top-K selection reading pos0 from ctl_dev_ (float4 radix + __syncthreads_or fast-skip!).
static __global__ void __launch_bounds__(256)
dsa_topk_select_ctl(const float* __restrict__ scores, int R, const int* __restrict__ ctl, int K,
                    int* __restrict__ topk_idx) {
  __shared__ unsigned hist[4][256];
  __shared__ int count_gt, target_bucket, out_pos;
  __shared__ int wcnt[8], woff[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bank = warp & 3;
  const int pos0 = ctl[NC_POS0];
  const int max_t = pos0 + R;
  const int n = pos0 + r + 1;
  int* dst = topk_idx + (size_t)r * K;
  if (n <= K) {
    for (int i = tid; i < K; i += 256) dst[i] = (i < n) ? i : -1;
    return;
  }
  const float* sr = scores + (size_t)r * max_t;
  uint32_t prefix = 0u;
  int rem = K;
  const int n4 = n & ~3;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
    hist[0][tid] = 0u; hist[1][tid] = 0u; hist[2][tid] = 0u; hist[3][tid] = 0u;
    __syncthreads();
    // Note: sr may not be 16-byte aligned when max_t % 4 != 0, so use safe scalar loads if misaligned
    if ((((uintptr_t)sr) & 15u) == 0u) {
      for (int i = tid * 4; i < n4; i += 1024) {
        const float4 fv = *reinterpret_cast<const float4*>(sr + i);
        const uint32_t k0 = f2u_ord(fv.x), k1 = f2u_ord(fv.y), k2 = f2u_ord(fv.z), k3 = f2u_ord(fv.w);
        if ((k0 & mask) == prefix) atomicAdd(&hist[bank][(k0 >> shift) & 0xffu], 1u);
        if ((k1 & mask) == prefix) atomicAdd(&hist[bank][(k1 >> shift) & 0xffu], 1u);
        if ((k2 & mask) == prefix) atomicAdd(&hist[bank][(k2 >> shift) & 0xffu], 1u);
        if ((k3 & mask) == prefix) atomicAdd(&hist[bank][(k3 >> shift) & 0xffu], 1u);
      }
      for (int i = n4 + tid; i < n; i += 256) {
        const uint32_t k = f2u_ord(sr[i]);
        if ((k & mask) == prefix) atomicAdd(&hist[bank][(k >> shift) & 0xffu], 1u);
      }
    } else {
      for (int i = tid; i < n; i += 256) {
        const uint32_t k = f2u_ord(sr[i]);
        if ((k & mask) == prefix) atomicAdd(&hist[bank][(k >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();
    hist[0][tid] += hist[1][tid] + hist[2][tid] + hist[3][tid];
    __syncthreads();
    if (tid == 0) {
      int acc = 0, b = 255;
      for (; b >= 0; b--) {
        if (acc + (int)hist[0][b] >= rem) break;
        acc += (int)hist[0][b];
      }
      target_bucket = max(b, 0);
      count_gt = acc;
    }
    __syncthreads();
    rem -= count_gt;
    prefix |= ((uint32_t)target_bucket << shift);
  }
  const uint32_t thresh = prefix;
  const uint32_t lmask = (1u << lane) - 1u;
  if (tid == 0) out_pos = 0;
  __syncthreads();
  for (int pass_eq = 0; pass_eq < 2; pass_eq++) {
    if (out_pos >= K) break;
    for (int i0 = 0; i0 < n; i0 += 256) {
      if (out_pos >= K) break;
      const int idx = i0 + tid;
      const bool take = (idx < n) && (pass_eq == 0 ? (f2u_ord(sr[idx]) > thresh) : (f2u_ord(sr[idx]) == thresh));
      const uint32_t bm = __ballot_sync(0xffffffffu, take);
      if (!__syncthreads_or(bm != 0u)) continue;
      if (lane == 0) wcnt[warp] = __popc(bm);
      __syncthreads();
      if (tid == 0) {
        int acc = out_pos;
        for (int w = 0; w < 8; w++) { woff[w] = acc; acc += wcnt[w]; }
        out_pos = acc;
      }
      __syncthreads();
      if (take) {
        const int p = woff[warp] + __popc(bm & lmask);
        if (p < K) dst[p] = idx;
      }
      __syncthreads();
    }
  }
}

// Fast 8-head shared-KV tiled MQA Prefill kernel (n_kv_heads=1, head_dim=256, scale=1/16).
// Each block of 256 threads (8 warps = 8 query heads, 32 lanes x 8 dims/lane) tiles 8 KV rows into 16 KB
// bank-conflict-free shared memory: 8x less DRAM KV traffic, 8x fewer barriers, ZERO mqa_part_ buffer!
// grid (H_dsa_loc / 8, R), block 256
static __global__ void __launch_bounds__(256)
dsa_mqa_prefill(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, int pos0, int topk,
                const int* __restrict__ topk_idx, const uint8_t* __restrict__ kv_fp8,
                const bf16* __restrict__ kv_bf16, bool use_fp8, __half* __restrict__ out_h) {
  __shared__ float k_sh[8][DSA_HD];  // 8 KB
  __shared__ float v_sh[8][DSA_HD];  // 8 KB
  __shared__ int valid_sh[8];
  const int h0 = blockIdx.x * 8, r = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = h0 + warp;
  const int p = pos0 + r;
  const bool dense = (p + 1 <= topk) || (topk_idx == nullptr);
  const int n_cand = dense ? (p + 1) : topk;

  float qv[8], acc[8];
  const float* qrow = wqkv + (size_t)r * wqkv_ld + h * DSA_HD;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    qv[j] = qrow[j * 32 + lane] * 0.0625f;
    acc[j] = 0.f;
  }
  float m = -INFINITY, l_sum = 0.f;
  const int grp = tid >> 7;

  for (int i0 = 0; i0 < n_cand; i0 += 8) {
    const int tn = min(8, n_cand - i0);
    for (int tk = 0; tk < tn; tk++) {
      const int idx = i0 + tk;
      const int t = dense ? idx : topk_idx[(size_t)r * topk + idx];
      if (tid == 0) valid_sh[tk] = (t >= 0 && t <= p) ? 1 : 0;
      if (t >= 0 && t <= p) {
        if (use_fp8) {
          const uint8_t* row = kv_fp8 + (size_t)t * FP8_KV_ROW_BYTES;
          const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
          __nv_fp8_e4m3 ek, ev;
          ek.__x = row[tid];
          ev.__x = row[DSA_HD + tid];
          k_sh[tk][tid] = float(ek) * sc[grp];
          v_sh[tk][tid] = float(ev) * sc[2 + grp];
        } else {
          const bf16* row = kv_bf16 + (size_t)t * (2 * DSA_HD);
          k_sh[tk][tid] = __bfloat162float(row[tid]);
          v_sh[tk][tid] = __bfloat162float(row[DSA_HD + tid]);
        }
      }
    }
    __syncthreads();
    for (int tk = 0; tk < tn; tk++) {
      if (!valid_sh[tk]) continue;
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) dot = fmaf(qv[j], k_sh[tk][j * 32 + lane], dot);
#pragma unroll
      for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      const float nm = fmaxf(m, dot);
      const float alpha = (m > -INFINITY) ? expf(m - nm) : 0.f;
      const float w = expf(dot - nm);
      l_sum = l_sum * alpha + w;
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = fmaf(w, v_sh[tk][j * 32 + lane], acc[j] * alpha);
      m = nm;
    }
    __syncthreads();
  }
  const float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
  __half* dst = out_h + ((size_t)r * H_dsa_loc + h) * DSA_HD;
#pragma unroll
  for (int j = 0; j < 8; j++) dst[j * 32 + lane] = __float2half(bfr(acc[j] * inv_l));
}

// Sparse MQA Attention (NoPE, head_dim=256, n_kv_heads=1, scale=1/16):
// Split-K flash-decoding over selected positions (either dense [0..p] when p+1 <= topk, or topk_idx[r][0..topk-1]).
// grid (H_dsa_loc, nsplit, R), block 256 (one thread per head_dim element!).
// Outputs partial [R][H_dsa_loc][nsplit][256] + ml [R][H_dsa_loc][nsplit] float2(max, sum_exp).
static __global__ void __launch_bounds__(256)
dsa_mqa_part(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, int pos0, int topk,
             const int* __restrict__ topk_idx, const uint8_t* __restrict__ kv_fp8, const bf16* __restrict__ kv_bf16,
             bool use_fp8, float* __restrict__ part, float2* __restrict__ ml) {
  __shared__ float sh[8];
  const int h = blockIdx.x, s = blockIdx.y, nsplit = gridDim.y, r = blockIdx.z, tid = threadIdx.x;
  const int p = pos0 + r;
  const bool dense = (p + 1 <= topk) || (topk_idx == nullptr);
  const int n_cand = dense ? (p + 1) : topk;
  // Fixed chunk size per split (independent of R) so split-K reduction order is 100% batch-invariant!
  const int chunk = (nsplit == 1) ? n_cand : 64;
  const int i0 = s * chunk, i1 = min(n_cand, i0 + chunk);

  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;  // 256^-0.5 = 1/16
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7;
  const int lane = tid & 31, warp = tid >> 5;

  for (int idx = i0; idx < i1; idx++) {
    const int t = dense ? idx : topk_idx[(size_t)r * topk + idx];
    if (t < 0 || t > p) continue;
    float kv, vv;
    if (use_fp8) {
      const uint8_t* row = kv_fp8 + (size_t)t * FP8_KV_ROW_BYTES;
      const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
      __nv_fp8_e4m3 ek, ev;
      ek.__x = row[tid];
      ev.__x = row[DSA_HD + tid];
      kv = float(ek) * sc[grp];
      vv = float(ev) * sc[2 + grp];
    } else {
      const bf16* row = kv_bf16 + (size_t)t * (2 * DSA_HD);
      kv = __bfloat162float(row[tid]);
      vv = __bfloat162float(row[DSA_HD + tid]);
    }
    float dot = qv * kv;
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) sh[warp] = dot;
    __syncthreads();
    const float score = (sh[0] + sh[1] + sh[2] + sh[3]) + (sh[4] + sh[5] + sh[6] + sh[7]);
    const float nm = fmaxf(m, score);
    const float alpha = (m > -INFINITY) ? expf(m - nm) : 0.f;
    const float w = expf(score - nm);
    l = l * alpha + w;
    acc = acc * alpha + w * vv;
    m = nm;
    __syncthreads();
  }
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit + s;
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// Graph-capturable DSA KV write, Indexer K write, and fixed-32-split MQA attention (pos0 & slot from ctl_dev_)
static __global__ void dsa_kv_write_ctl(const float* __restrict__ wqkv, int wqkv_ld, int kv_off,
                                        const int* __restrict__ ctl, int di, int max_pos,
                                        uint8_t* __restrict__ kv_fp8_base, size_t kv_sl) {
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const float* k_src = wqkv + (size_t)r * wqkv_ld + kv_off;
  const float* v_src = k_src + DSA_HD;
  uint8_t* row = kv_fp8_base + (size_t)slot * kv_sl + ((size_t)di * max_pos + p) * FP8_KV_ROW_BYTES;
  float* scales = reinterpret_cast<float*>(row + 2 * DSA_HD);
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int part = 0; part < 2; part++) {
    const float val = (part == 0) ? k_src[tid] : v_src[tid];
    float am = fabsf(val);
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sh[warp] = am;
    __syncthreads();
    const float grp_am = fmaxf(fmaxf(sh[grp * 4 + 0], sh[grp * 4 + 1]),
                               fmaxf(sh[grp * 4 + 2], sh[grp * 4 + 3]));
    const float sc = pow2ceil_ue8m0(grp_am, 448.f);
    const float inv = sc > 0.f ? (1.f / sc) : 0.f;
    const float qv = fminf(fmaxf(val * inv, -448.f), 448.f);
    row[part * DSA_HD + tid] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if ((tid & 127) == 0) scales[part * 2 + grp] = sc;
    __syncthreads();
  }
}

static __global__ void dsa_idx_k_write_ctl(const float* __restrict__ k_raw, const float* __restrict__ w,
                                           const float* __restrict__ b, float eps, const int* __restrict__ ctl,
                                           int di, int max_pos, uint8_t* __restrict__ idx_k_base, size_t idx_sl) {
  __shared__ float sh_s[4], sh_v[4], sh_a[4];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const float x = k_raw[(size_t)r * IDX_HD + tid];
  float s = x;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) sh_s[tid >> 5] = s;
  __syncthreads();
  const float mean = (sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3]) * (1.f / 128.f);
  const float df = x - mean;
  float v = df * df;
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) sh_v[tid >> 5] = v;
  __syncthreads();
  const float inv = rsqrtf((sh_v[0] + sh_v[1] + sh_v[2] + sh_v[3]) * (1.f / 128.f) + eps);
  const float normed = bfr(df * inv * w[tid] + b[tid]);
  float am = fabsf(normed);
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if ((tid & 31) == 0) sh_a[tid >> 5] = am;
  __syncthreads();
  const float amax = fmaxf(fmaxf(sh_a[0], sh_a[1]), fmaxf(sh_a[2], sh_a[3]));
  const float sc = pow2ceil_ue8m0(amax, 448.f);
  const float qinv = sc > 0.f ? (1.f / sc) : 0.f;
  uint8_t* row = idx_k_base + (size_t)slot * idx_sl + ((size_t)di * max_pos + p) * FP8_IDX_ROW_BYTES;
  row[tid] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(normed * qinv, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
  if (tid == 0) *reinterpret_cast<float*>(row + IDX_HD) = sc;
}

// Fixed 32-split x 64-position MQA kernel for CUDA graphs (covers up to topk=2048 densely, 100% bit-exact!).
static __global__ void __launch_bounds__(256)
dsa_mqa_part_ctl(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, const int* __restrict__ ctl,
                 int di, int max_pos, const uint8_t* __restrict__ kv_fp8_base, size_t kv_sl,
                 float* __restrict__ part, float2* __restrict__ ml) {
  __shared__ float sh[8];
  const int h = blockIdx.x, s = blockIdx.y, nsplit = gridDim.y, r = blockIdx.z, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const int n_cand = p + 1;
  const int i0 = s * 64, i1 = min(n_cand, i0 + 64);
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit + s;
  if (i0 >= n_cand) {
    part[base * DSA_HD + tid] = 0.f;
    if (tid == 0) ml[base] = make_float2(-INFINITY, 0.f);
    return;
  }
  const uint8_t* kv_fp8 = kv_fp8_base + (size_t)slot * kv_sl + (size_t)di * max_pos * FP8_KV_ROW_BYTES;
  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int t = i0; t < i1; t++) {
    const uint8_t* row = kv_fp8 + (size_t)t * FP8_KV_ROW_BYTES;
    const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
    __nv_fp8_e4m3 ek, ev;
    ek.__x = row[tid];
    ev.__x = row[DSA_HD + tid];
    const float kv = float(ek) * sc[grp];
    const float vv = float(ev) * sc[2 + grp];
    float dot = qv * kv;
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) sh[warp] = dot;
    __syncthreads();
    const float score = (sh[0] + sh[1] + sh[2] + sh[3]) + (sh[4] + sh[5] + sh[6] + sh[7]);
    const float nm = fmaxf(m, score);
    const float alpha = (m > -INFINITY) ? expf(m - nm) : 0.f;
    const float w = expf(score - nm);
    l = l * alpha + w;
    acc = acc * alpha + w * vv;
    m = nm;
    __syncthreads();
  }
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// Fixed 32-split x 64-position SPARSE MQA kernel for CUDA graphs at long context (pos0 + R > topk=2048).
// Reads topk_idx[r][s*64 .. s*64+63] (32 * 64 = 2048 exact!), 100% batch-invariant across R = 1..8!
static __global__ void __launch_bounds__(256)
dsa_mqa_part_sparse_ctl(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, const int* __restrict__ ctl,
                        int di, int max_pos, int topk, const int* __restrict__ topk_idx,
                        const uint8_t* __restrict__ kv_fp8_base, size_t kv_sl,
                        float* __restrict__ part, float2* __restrict__ ml) {
  __shared__ float sh[8];
  const int h = blockIdx.x, s = blockIdx.y, nsplit = gridDim.y, r = blockIdx.z, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const int i0 = s * 64, i1 = min(topk, i0 + 64);
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit + s;
  const uint8_t* kv_fp8 = kv_fp8_base + (size_t)slot * kv_sl + (size_t)di * max_pos * FP8_KV_ROW_BYTES;
  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int idx = i0; idx < i1; idx++) {
    const int t = topk_idx[(size_t)r * topk + idx];
    if (t < 0 || t > p) continue;
    const uint8_t* row = kv_fp8 + (size_t)t * FP8_KV_ROW_BYTES;
    const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
    __nv_fp8_e4m3 ek, ev;
    ek.__x = row[tid];
    ev.__x = row[DSA_HD + tid];
    const float kv = float(ek) * sc[grp];
    const float vv = float(ev) * sc[2 + grp];
    float dot = qv * kv;
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) sh[warp] = dot;
    __syncthreads();
    const float score = (sh[0] + sh[1] + sh[2] + sh[3]) + (sh[4] + sh[5] + sh[6] + sh[7]);
    const float nm = fmaxf(m, score);
    const float alpha = (m > -INFINITY) ? expf(m - nm) : 0.f;
    const float w = expf(score - nm);
    l = l * alpha + w;
    acc = acc * alpha + w * vv;
    m = nm;
    __syncthreads();
  }
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// Combine split-K MQA partials -> out_h [R][H_dsa_loc * 256] (__half for MXFP8 wo). grid (H_dsa_loc, R), block 256
static __global__ void __launch_bounds__(256)
dsa_mqa_combine(const float* __restrict__ part, const float2* __restrict__ ml, int H_dsa_loc, int nsplit,
                __half* __restrict__ out_h) {
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit;
  float m = -INFINITY;
  for (int s = 0; s < nsplit; s++) m = fmaxf(m, ml[base + s].x);
  float l = 0.f, acc = 0.f;
  for (int s = 0; s < nsplit; s++) {
    const float2 p = ml[base + s];
    if (p.y > 0.f) {
      const float fac = expf(p.x - m);
      l += p.y * fac;
      acc += part[(base + s) * DSA_HD + tid] * fac;
    }
  }
  const float v = (l > 0.f) ? (acc / l) : 0.f;
  out_h[((size_t)r * H_dsa_loc + h) * DSA_HD + tid] = __float2half(bfr(v));
}

// ============================================================================================================
// MoE Router (512 experts, topk=10, sigmoid + bias in "score" or "logit" space, scale=3.16)
// ============================================================================================================

static __device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// grid R, block 512 (E == 512). Writes pair_expert [R*K], pair_w [R*K].
static __global__ void __launch_bounds__(512)
nc_route_rows(const float* __restrict__ logits, const float* __restrict__ bias, int E, int K,
              float routed_scale, bool bias_on_logits, int* __restrict__ pair_expert, float* __restrict__ pair_w) {
  __shared__ float scores_sh[512];
  __shared__ int picked[16];
  __shared__ float pw[16];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float lg = (tid < E) ? logits[(size_t)r * E + tid] : -INFINITY;
  const float sc = (tid < E) ? ops::sigmoidf(lg) : 0.f;
  const float b = (tid < E) ? bias[tid] : 0.f;
  const float key = (tid < E) ? (bias_on_logits ? (lg + b) : (sc + b)) : -INFINITY;
  scores_sh[tid] = sc;
  __syncthreads();

  // Select top-K sequentially using warp-shuffle max + shared reduction (512 threads, K=10 -> <2 us)
  __shared__ float wmax[16];
  __shared__ int wid_sh[16];
  float my_key = key;
  const int lane = tid & 31, warp = tid >> 5;
  for (int k = 0; k < K; k++) {
    float bv = my_key;
    int bi = tid;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wmax[warp] = bv; wid_sh[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
      float lv = (lane < 16) ? wmax[lane] : -INFINITY;
      int li = (lane < 16) ? wid_sh[lane] : 0x7fffffff;
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, li, o);
        if (better_pair(ov, oi, lv, li)) { lv = ov; li = oi; }
      }
      if (lane == 0) {
        picked[k] = li;
        pw[k] = scores_sh[li];
      }
    }
    __syncthreads();
    if (tid == picked[k]) my_key = -INFINITY;
  }
  if (tid == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; k++) sum += pw[k];
    const float inv = (sum > 0.f) ? (routed_scale / sum) : 0.f;
    for (int k = 0; k < K; k++) {
      pair_expert[(size_t)r * K + k] = picked[k];
      pair_w[(size_t)r * K + k] = pw[k] * inv;
    }
  }
}

// Group pairs [0..npairs-1] by expert into chunks of <= max_rows pairs. One block of 512 threads.
static __global__ void __launch_bounds__(512)
nc_build_groups(const int* __restrict__ pair_expert, int npairs, int E, int max_rows,
                int* __restrict__ n_groups, int* __restrict__ group_expert, int* __restrict__ group_off,
                int* __restrict__ group_cnt, int* __restrict__ pair_list) {
  __shared__ int cnt[512], off[512], gbase[512], cursor[512];
  const int tid = threadIdx.x;
  cnt[tid] = 0;
  cursor[tid] = 0;
  __syncthreads();
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int e = pair_expert[i];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, g = 0;
    for (int e = 0; e < E; e++) {
      off[e] = o;
      gbase[e] = g;
      o += cnt[e];
      g += (cnt[e] + max_rows - 1) / max_rows;
    }
    *n_groups = g;
  }
  __syncthreads();
  if (tid < E) {
    for (int c = 0, g = gbase[tid]; c < cnt[tid]; c += max_rows, g++) {
      group_expert[g] = tid;
      group_off[g] = off[tid] + c;
      group_cnt[g] = min(max_rows, cnt[tid] - c);
    }
  }
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int e = pair_expert[i];
    if (e >= 0 && e < E) pair_list[off[e] + atomicAdd(&cursor[e], 1)] = i;
  }
}

// ============================================================================================================
// MTP Helpers (single-stream Megatron norm_e / norm_h + concat + add_rms)
// ============================================================================================================

// Computes [RMSNorm(embed[tok], norm_e) | RMSNorm(h_src, norm_h)] slice for this TP rank (f16 for MXFP8 mtp.linear).
// tp == 1: full [2*D] f16; tp == 2: rank 0 gets [0..D) (norm_e(embed)), rank 1 gets [D..2D) (norm_h(h_src)).
// grid R, block 256
static __global__ void mtp_input_prep(const bf16* __restrict__ embed, const int* __restrict__ tok,
                                      const float* __restrict__ h_src, const float* __restrict__ norm_e,
                                      const float* __restrict__ norm_h, int D, float eps, int tp, int rank,
                                      __half* __restrict__ out_h) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int out_w = (tp == 1) ? (2 * D) : D;
  __half* dst = out_h + (size_t)r * out_w;

  if (tp == 1 || rank == 0) {
    const bf16* e = embed + (size_t)tok[r] * D;
    float se = 0.f;
    for (int d = tid; d < D; d += blockDim.x) {
      const float v = __bfloat162float(e[d]);
      se += v * v;
    }
    const float ie = rsqrtf(ops::block_sum(se, sh) / D + eps);
    for (int d = tid; d < D; d += blockDim.x)
      dst[d] = __float2half(bfr(__bfloat162float(e[d]) * ie * norm_e[d]));
  }
  if (tp == 1 || rank == 1) {
    const float* hs = h_src + (size_t)r * D;
    float shh = 0.f;
    for (int d = tid; d < D; d += blockDim.x) shh += hs[d] * hs[d];
    const float ih = rsqrtf(ops::block_sum(shh, sh) / D + eps);
    const int off = (tp == 1) ? D : 0;
    for (int d = tid; d < D; d += blockDim.x)
      dst[off + d] = __float2half(bfr(hs[d] * ih * norm_h[d]));
  }
}

// Single-stream residual add + RMSNorm: h[r] += upd[r]; out = RMSNorm(h[r], w, eps). grid R, block 256
static __global__ void single_add_rms(float* __restrict__ h, const float* __restrict__ upd,
                                      const float* __restrict__ w, int D, float eps,
                                      bf16* __restrict__ out_bf, __half* __restrict__ out_h,
                                      float* __restrict__ out_f32 = nullptr) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  float* hr = h + (size_t)r * D;
  float ss = 0.f;
  for (int d = tid; d < D; d += blockDim.x) {
    float v = hr[d] + (upd ? upd[(size_t)r * D + d] : 0.f);
    hr[d] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int d = tid; d < D; d += blockDim.x) {
    const float v = hr[d] * inv * w[d];
    if (out_bf) out_bf[(size_t)r * D + d] = __float2bfloat16(v);
    if (out_h) out_h[(size_t)r * D + d] = __float2half(bfr(v));
    if (out_f32) out_f32[(size_t)r * D + d] = v;
  }
}

}  // namespace ve::nc
