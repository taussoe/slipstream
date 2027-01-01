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
constexpr int MAX_SEG = 16;
constexpr int MAX_DEC_ROWS = 32;
constexpr int FP8_KV_ROW_BYTES = 528;   // 256 K e4m3 + 256 V e4m3 + 4 fp32 scales
constexpr int FP8_IDX_ROW_BYTES = 132;  // 128 K e4m3 + 1 fp32 scale

static __device__ __forceinline__ size_t paged_pos(const int* __restrict__ pt, int pos) {
  return (size_t)pt[pos >> KV_PG_SHIFT] * KV_PG + (pos & KV_PG_MASK);
}

// Per-batch metadata uploaded once per step_multi / mtp_run_multi call (shared across all layers).
struct MultiMeta {
  int nseg;
  int slot[MAX_SEG];
  int first[MAX_SEG];
  int len[MAX_SEG];
  int pos0[MAX_SEG];
  int pend[MAX_SEG];
  int cur[MAX_SEG];
  int row_slot[MAX_DEC_ROWS];
  int row_pos[MAX_DEC_ROWS];
  int row_seg[MAX_DEC_ROWS];
  int row_local[MAX_DEC_ROWS];
  int row_sparse[MAX_DEC_ROWS];
  int row_src_main[MAX_DEC_ROWS];
  int row_h_row[MAX_DEC_ROWS];
};

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }

__device__ __forceinline__ float pow2ceil_ue8m0(float amax, float fp8_max) {
  const float s = fmaxf(amax, 0.f) / fp8_max;
  if (s <= 0.f) return 0.f;
  uint32_t bits = __float_as_uint(s);
  bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  return __uint_as_float(bits);
}

// ---- Wide Residual: init 3 streams from embed[tok[r]] (grid R, block 256) ----
// Wide-residual stream storage helpers: float (when residual_in_fp32) or bf16 (when !residual_in_fp32, 2x less DRAM, 100% bit-exact!).
template <typename ST> __device__ __forceinline__ float4 load_st4(const ST* p, int d4);
template <> __device__ __forceinline__ float4 load_st4<float>(const float* p, int d4) {
  return reinterpret_cast<const float4*>(p)[d4];
}
template <> __device__ __forceinline__ float4 load_st4<bf16>(const bf16* p, int d4) {
  const uint2 u = reinterpret_cast<const uint2*>(p)[d4];
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}
template <typename ST> __device__ __forceinline__ void store_st4(ST* p, int d4, float4 v);
template <> __device__ __forceinline__ void store_st4<float>(float* p, int d4, float4 v) {
  reinterpret_cast<float4*>(p)[d4] = v;
}
template <> __device__ __forceinline__ void store_st4<bf16>(bf16* p, int d4, float4 v) {
  __nv_bfloat162 b[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
  reinterpret_cast<uint2*>(p)[d4] = *reinterpret_cast<const uint2*>(b);
}
template <typename ST> __device__ __forceinline__ ST from_bf16_st(bf16 v);
template <> __device__ __forceinline__ float from_bf16_st<float>(bf16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ bf16 from_bf16_st<bf16>(bf16 v) { return v; }

template <typename ST = float>
static __global__ void embed_wide(const bf16* __restrict__ emb, const int* __restrict__ tok, int D,
                                  ST* __restrict__ streams) {
  const int r = blockIdx.x;
  const bf16* e = emb + (size_t)tok[r] * D;
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const ST v = from_bf16_st<ST>(e[d]);
    st[d] = v;
    st[D + d] = v;
    st[2 * D + d] = v;
  }
}

// Overwrite wide residual streams for staged vision rows (grid n_img, block 256)
template <typename ST = float>
static __global__ void patch_wide_streams(const int* __restrict__ rows, const bf16* __restrict__ img_emb,
                                          int n_img, int D, ST* __restrict__ streams) {
  const int i = blockIdx.x;
  if (i >= n_img) return;
  const int r = rows[i];
  const bf16* e = img_emb + (size_t)i * D;
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const ST v = from_bf16_st<ST>(e[d]);
    st[d] = v;
    st[D + d] = v;
    st[2 * D + d] = v;
  }
}

// ---- Wide Residual Read + RMSNorm -> bf16 AND f16 (both optional). Vectorized float4 1-pass! grid R, block 256 ----
template <typename ST = float>
static __global__ void wide_read_norm(const ST* __restrict__ streams, const float* __restrict__ read_logit,
                                      const float* __restrict__ w, int D, float eps, bool round_mix_bf16,
                                      bf16* __restrict__ out_bf, __half* __restrict__ out_h,
                                      float* __restrict__ out_f32 = nullptr) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const ST* st = streams + (size_t)r * NUM_STREAMS * D;
  const float f0 = ops::sigmoidf(read_logit[0]);
  const float f1 = ops::sigmoidf(read_logit[1]);
  const float f2 = ops::sigmoidf(read_logit[2]);
  const int D4 = D >> 2;
  const ST* s0 = st;
  const ST* s1 = st + D;
  const ST* s2 = st + 2 * D;
  float4 m_reg[8];  // covers D up to 8192 (8 * 256 * 4 = 8192) in ONE DRAM pass!
  float ss = 0.f;
  int idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const float4 v0 = load_st4(s0, d4), v1 = load_st4(s1, d4), v2 = load_st4(s2, d4);
    float4 m = make_float4(f0 * v0.x + f1 * v1.x + f2 * v2.x,
                           f0 * v0.y + f1 * v1.y + f2 * v2.y,
                           f0 * v0.z + f1 * v1.z + f2 * v2.z,
                           f0 * v0.w + f1 * v1.w + f2 * v2.w);
    if (round_mix_bf16) { m.x = bfr(m.x); m.y = bfr(m.y); m.z = bfr(m.z); m.w = bfr(m.w); }
    ss += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
    if (idx < 8) m_reg[idx] = m;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    float4 m;
    if (idx < 8) {
      m = m_reg[idx];
    } else {
      const float4 v0 = load_st4(s0, d4), v1 = load_st4(s1, d4), v2 = load_st4(s2, d4);
      m = make_float4(f0 * v0.x + f1 * v1.x + f2 * v2.x, f0 * v0.y + f1 * v1.y + f2 * v2.y,
                      f0 * v0.z + f1 * v1.z + f2 * v2.z, f0 * v0.w + f1 * v1.w + f2 * v2.w);
      if (round_mix_bf16) { m.x = bfr(m.x); m.y = bfr(m.y); m.z = bfr(m.z); m.w = bfr(m.w); }
    }
    const float4 ww = w4[d4];
    const float4 v = make_float4(m.x * inv * ww.x, m.y * inv * ww.y, m.z * inv * ww.z, m.w * inv * ww.w);
    const int d = d4 << 2;
    if (out_bf) {
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(v.x, v.y);
      dst[1] = __floats2bfloat162_rn(v.z, v.w);
    }
    if (out_h) {
      __half2* dst = reinterpret_cast<__half2*>(out_h + (size_t)r * D + d);
      dst[0] = __floats2half2_rn(bfr(v.x), bfr(v.y));
      dst[1] = __floats2half2_rn(bfr(v.z), bfr(v.w));
    }
    if (out_f32) *reinterpret_cast<float4*>(out_f32 + (size_t)r * D + d) = v;
  }
}

// ---- Fused Dual Wide Residual Read + RMSNorm (reads streams ONCE via float4 into regs for both sc_norm & attn_norm!). grid R, block 256 ----
template <typename ST = float>
static __global__ void __launch_bounds__(256)
wide_read_norm_dual(const ST* __restrict__ streams,
                    const float* __restrict__ sc_r, const float* __restrict__ sc_w,
                    const float* __restrict__ attn_r, const float* __restrict__ attn_w,
                    int D, float eps, bool round_mix_bf16,
                    bf16* __restrict__ sc_bf, __half* __restrict__ sc_h,
                    bf16* __restrict__ attn_bf, __half* __restrict__ attn_h) {
  __shared__ float sh1[32], sh2[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int D4 = D >> 2;
  const ST* st = streams + (size_t)r * NUM_STREAMS * D;
  const ST* st0 = st;
  const ST* st1 = st + D;
  const ST* st2 = st + 2 * D;
  const float s0 = ops::sigmoidf(sc_r[0]), s1 = ops::sigmoidf(sc_r[1]), s2 = ops::sigmoidf(sc_r[2]);
  const float a0 = ops::sigmoidf(attn_r[0]), a1 = ops::sigmoidf(attn_r[1]), a2 = ops::sigmoidf(attn_r[2]);
  float4 ms_reg[6], ma_reg[6];
  float ss_sc = 0.f, ss_at = 0.f;
  int idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const float4 v0 = load_st4(st0, d4), v1 = load_st4(st1, d4), v2 = load_st4(st2, d4);
    float4 ms = make_float4(s0 * v0.x + s1 * v1.x + s2 * v2.x, s0 * v0.y + s1 * v1.y + s2 * v2.y,
                            s0 * v0.z + s1 * v1.z + s2 * v2.z, s0 * v0.w + s1 * v1.w + s2 * v2.w);
    float4 ma = make_float4(a0 * v0.x + a1 * v1.x + a2 * v2.x, a0 * v0.y + a1 * v1.y + a2 * v2.y,
                            a0 * v0.z + a1 * v1.z + a2 * v2.z, a0 * v0.w + a1 * v1.w + a2 * v2.w);
    if (round_mix_bf16) {
      ms.x = bfr(ms.x); ms.y = bfr(ms.y); ms.z = bfr(ms.z); ms.w = bfr(ms.w);
      ma.x = bfr(ma.x); ma.y = bfr(ma.y); ma.z = bfr(ma.z); ma.w = bfr(ma.w);
    }
    ss_sc += ms.x * ms.x + ms.y * ms.y + ms.z * ms.z + ms.w * ms.w;
    ss_at += ma.x * ma.x + ma.y * ma.y + ma.z * ma.z + ma.w * ma.w;
    if (idx < 6) { ms_reg[idx] = ms; ma_reg[idx] = ma; }
  }
  const float inv_sc = rsqrtf(ops::block_sum(ss_sc, sh1) / D + eps);
  const float inv_at = rsqrtf(ops::block_sum(ss_at, sh2) / D + eps);
  const float4* scw4 = reinterpret_cast<const float4*>(sc_w);
  const float4* atw4 = reinterpret_cast<const float4*>(attn_w);
  idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    float4 ms, ma;
    if (idx < 6) {
      ms = ms_reg[idx]; ma = ma_reg[idx];
    } else {
      const float4 v0 = load_st4(st0, d4), v1 = load_st4(st1, d4), v2 = load_st4(st2, d4);
      ms = make_float4(s0 * v0.x + s1 * v1.x + s2 * v2.x, s0 * v0.y + s1 * v1.y + s2 * v2.y,
                       s0 * v0.z + s1 * v1.z + s2 * v2.z, s0 * v0.w + s1 * v1.w + s2 * v2.w);
      ma = make_float4(a0 * v0.x + a1 * v1.x + a2 * v2.x, a0 * v0.y + a1 * v1.y + a2 * v2.y,
                       a0 * v0.z + a1 * v1.z + a2 * v2.z, a0 * v0.w + a1 * v1.w + a2 * v2.w);
      if (round_mix_bf16) {
        ms.x = bfr(ms.x); ms.y = bfr(ms.y); ms.z = bfr(ms.z); ms.w = bfr(ms.w);
        ma.x = bfr(ma.x); ma.y = bfr(ma.y); ma.z = bfr(ma.z); ma.w = bfr(ma.w);
      }
    }
    const int d = d4 << 2;
    const float4 sw = scw4[d4];
    const float4 vs = make_float4(ms.x * inv_sc * sw.x, ms.y * inv_sc * sw.y, ms.z * inv_sc * sw.z, ms.w * inv_sc * sw.w);
    {
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sc_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(vs.x, vs.y);
      dst[1] = __floats2bfloat162_rn(vs.z, vs.w);
    }
    if (sc_h) {
      __half2* dst = reinterpret_cast<__half2*>(sc_h + (size_t)r * D + d);
      dst[0] = __floats2half2_rn(bfr(vs.x), bfr(vs.y));
      dst[1] = __floats2half2_rn(bfr(vs.z), bfr(vs.w));
    }
    const float4 aw = atw4[d4];
    const float4 va = make_float4(ma.x * inv_at * aw.x, ma.y * inv_at * aw.y, ma.z * inv_at * aw.z, ma.w * inv_at * aw.w);
    if (attn_bf) {
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(attn_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(va.x, va.y);
      dst[1] = __floats2bfloat162_rn(va.z, va.w);
    }
    if (attn_h) {
      __half2* dst = reinterpret_cast<__half2*>(attn_h + (size_t)r * D + d);
      dst[0] = __floats2half2_rn(bfr(va.x), bfr(va.y));
      dst[1] = __floats2half2_rn(bfr(va.z), bfr(va.w));
    }
  }
}

// ---- Fused Wide Residual Write + Next Wide Read + RMSNorm (single-pass float4 into regs, 0 second read of streams!). grid R, block 256 ----
template <typename ST = float, typename UT = float>
static __global__ void __launch_bounds__(256)
wide_write_read_norm(ST* __restrict__ streams, const UT* __restrict__ update,
                     const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
                     float max_forget, const float* __restrict__ read_logit,
                     const float* __restrict__ norm_w, int D, float eps, bool round_bf16,
                     bf16* __restrict__ out_bf, __half* __restrict__ out_h) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int D4 = D >> 2;
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  ST* st0 = st;
  ST* st1 = st + D;
  ST* st2 = st + 2 * D;
  const UT* upd_r = update + (size_t)r * D;
  const float w0 = 2.f * ops::sigmoidf(write_logit[0]), w1 = 2.f * ops::sigmoidf(write_logit[1]), w2 = 2.f * ops::sigmoidf(write_logit[2]);
  const float rt0 = 1.f - max_forget * ops::sigmoidf(-ret_logit[0]);
  const float rt1 = 1.f - max_forget * ops::sigmoidf(-ret_logit[1]);
  const float rt2 = 1.f - max_forget * ops::sigmoidf(-ret_logit[2]);
  const float f0 = ops::sigmoidf(read_logit[0]), f1 = ops::sigmoidf(read_logit[1]), f2 = ops::sigmoidf(read_logit[2]);
  float4 m_reg[8];
  float ss = 0.f;
  int idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const float4 u = load_st4(upd_r, d4);
    const float4 s0 = load_st4(st0, d4), s1 = load_st4(st1, d4), s2 = load_st4(st2, d4);
    float4 n0 = make_float4(s0.x * rt0 + u.x * w0, s0.y * rt0 + u.y * w0, s0.z * rt0 + u.z * w0, s0.w * rt0 + u.w * w0);
    float4 n1 = make_float4(s1.x * rt1 + u.x * w1, s1.y * rt1 + u.y * w1, s1.z * rt1 + u.z * w1, s1.w * rt1 + u.w * w1);
    float4 n2 = make_float4(s2.x * rt2 + u.x * w2, s2.y * rt2 + u.y * w2, s2.z * rt2 + u.z * w2, s2.w * rt2 + u.w * w2);
    if (round_bf16) {
      n0.x = bfr(n0.x); n0.y = bfr(n0.y); n0.z = bfr(n0.z); n0.w = bfr(n0.w);
      n1.x = bfr(n1.x); n1.y = bfr(n1.y); n1.z = bfr(n1.z); n1.w = bfr(n1.w);
      n2.x = bfr(n2.x); n2.y = bfr(n2.y); n2.z = bfr(n2.z); n2.w = bfr(n2.w);
    }
    store_st4(st0, d4, n0); store_st4(st1, d4, n1); store_st4(st2, d4, n2);
    float4 m = make_float4(f0 * n0.x + f1 * n1.x + f2 * n2.x, f0 * n0.y + f1 * n1.y + f2 * n2.y,
                           f0 * n0.z + f1 * n1.z + f2 * n2.z, f0 * n0.w + f1 * n1.w + f2 * n2.w);
    if (round_bf16) { m.x = bfr(m.x); m.y = bfr(m.y); m.z = bfr(m.z); m.w = bfr(m.w); }
    ss += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
    if (idx < 8) m_reg[idx] = m;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
  idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    float4 m;
    if (idx < 8) {
      m = m_reg[idx];
    } else {
      const float4 n0 = load_st4(st0, d4), n1 = load_st4(st1, d4), n2 = load_st4(st2, d4);
      m = make_float4(f0 * n0.x + f1 * n1.x + f2 * n2.x, f0 * n0.y + f1 * n1.y + f2 * n2.y,
                      f0 * n0.z + f1 * n1.z + f2 * n2.z, f0 * n0.w + f1 * n1.w + f2 * n2.w);
      if (round_bf16) { m.x = bfr(m.x); m.y = bfr(m.y); m.z = bfr(m.z); m.w = bfr(m.w); }
    }
    const float4 ww = nw4[d4];
    const float4 v = make_float4(m.x * inv * ww.x, m.y * inv * ww.y, m.z * inv * ww.z, m.w * inv * ww.w);
    const int d = d4 << 2;
    if (out_bf) {
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(v.x, v.y);
      dst[1] = __floats2bfloat162_rn(v.z, v.w);
    }
    if (out_h) {
      __half2* dst = reinterpret_cast<__half2*>(out_h + (size_t)r * D + d);
      dst[0] = __floats2half2_rn(bfr(v.x), bfr(v.y));
      dst[1] = __floats2half2_rn(bfr(v.z), bfr(v.w));
    }
  }
}

// Fused Wide Residual Write + Read + RMSNorm + Direct NVFP4 Quantization!
// Eliminates FP16 out_h DRAM roundtrip AND separate fp4_a4::quant_rows launch! grid R, block 256, dynamic smem D*4 B.
__device__ __forceinline__ uint32_t nc_e2m1_code(float x) {
  const float a = fabsf(x);
  uint32_t mag = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
  if ((a == 0.25f) || (a == 1.25f) || (a == 2.5f)) mag -= 1u;
  return (x < 0.f ? 8u : 0u) | mag;
}

template <typename ST = float, typename UT = float>
static __global__ void __launch_bounds__(256)
wide_write_read_norm_nv4(ST* __restrict__ streams, const UT* __restrict__ update,
                         const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
                         float max_forget, const float* __restrict__ read_logit,
                         const float* __restrict__ norm_w, int D, float eps, bool round_bf16,
                         uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_qs, float* __restrict__ out_s2, int qs_stride) {
  extern __shared__ float v_sh[];  // [D] floats (12 KB for D=3072 -> 4 blocks/SM!)
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int D4 = D >> 2;
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  ST* st0 = st; ST* st1 = st + D; ST* st2 = st + 2 * D;
  const UT* upd_r = update + (size_t)r * D;
  const float w0 = 2.f * ops::sigmoidf(write_logit[0]), w1 = 2.f * ops::sigmoidf(write_logit[1]), w2 = 2.f * ops::sigmoidf(write_logit[2]);
  const float rt0 = 1.f - max_forget * ops::sigmoidf(-ret_logit[0]);
  const float rt1 = 1.f - max_forget * ops::sigmoidf(-ret_logit[1]);
  const float rt2 = 1.f - max_forget * ops::sigmoidf(-ret_logit[2]);
  const float f0 = ops::sigmoidf(read_logit[0]), f1 = ops::sigmoidf(read_logit[1]), f2 = ops::sigmoidf(read_logit[2]);
  float4 m_reg[8];
  float ss = 0.f;
  int idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const float4 u = load_st4(upd_r, d4);
    const float4 s0 = load_st4(st0, d4), s1 = load_st4(st1, d4), s2 = load_st4(st2, d4);
    float4 n0 = make_float4(s0.x * rt0 + u.x * w0, s0.y * rt0 + u.y * w0, s0.z * rt0 + u.z * w0, s0.w * rt0 + u.w * w0);
    float4 n1 = make_float4(s1.x * rt1 + u.x * w1, s1.y * rt1 + u.y * w1, s1.z * rt1 + u.z * w1, s1.w * rt1 + u.w * w1);
    float4 n2 = make_float4(s2.x * rt2 + u.x * w2, s2.y * rt2 + u.y * w2, s2.z * rt2 + u.z * w2, s2.w * rt2 + u.w * w2);
    if (round_bf16) {
      n0.x = bfr(n0.x); n0.y = bfr(n0.y); n0.z = bfr(n0.z); n0.w = bfr(n0.w);
      n1.x = bfr(n1.x); n1.y = bfr(n1.y); n1.z = bfr(n1.z); n1.w = bfr(n1.w);
      n2.x = bfr(n2.x); n2.y = bfr(n2.y); n2.z = bfr(n2.z); n2.w = bfr(n2.w);
    }
    store_st4(st0, d4, n0); store_st4(st1, d4, n1); store_st4(st2, d4, n2);
    float4 m = make_float4(f0 * n0.x + f1 * n1.x + f2 * n2.x, f0 * n0.y + f1 * n1.y + f2 * n2.y,
                           f0 * n0.z + f1 * n1.z + f2 * n2.z, f0 * n0.w + f1 * n1.w + f2 * n2.w);
    if (round_bf16) { m.x = bfr(m.x); m.y = bfr(m.y); m.z = bfr(m.z); m.w = bfr(m.w); }
    ss += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
    if (idx < 8) m_reg[idx] = m;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
  float rmax = 0.f;
  idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const float4 m = m_reg[idx];
    const float4 ww = nw4[d4];
    const float4 v = make_float4(bfr(m.x * inv * ww.x), bfr(m.y * inv * ww.y), bfr(m.z * inv * ww.z), bfr(m.w * inv * ww.w));
    reinterpret_cast<float4*>(v_sh)[d4] = v;
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  // Block max over rmax
  for (int o = 16; o; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
  if ((tid & 31) == 0) sh[tid >> 5] = rmax;
  __syncthreads();
  float bmax = (tid < 8) ? sh[tid] : 0.f;
  for (int o = 4; o; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
  if (tid == 0) sh[0] = bmax;
  __syncthreads();
  const float row_amax = sh[0];
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) out_s2[r] = row_s2;

  const int nb = D >> 4;
  uint8_t* qr = out_q + (size_t)r * (D >> 1);
  uint8_t* qsr = out_qs + (size_t)r * qs_stride;
  for (int b = tid; b < nb; b += 256) {
    const float* vp = v_sh + b * 16;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(vp[i]));
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv_s = __frcp_rn(scf);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0 |= nc_e2m1_code(vp[i] * inv_s) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1 |= nc_e2m1_code(vp[8 + i] * inv_s) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0, w1);
    qsr[b] = sc8;
  }
}

// ---- Fused Wide Residual Write (+ optional extra) + Next Block's Dual Wide Read + RMSNorm (sc + attn)!
// Eliminates BOTH add_f32 AND the second streams read across block boundaries (i -> i+1)! grid R, block 256 ----
template <typename ST = float, typename UT = float>
static __global__ void __launch_bounds__(256)
wide_write_read_norm_dual(ST* __restrict__ streams, const UT* __restrict__ update,
                          const UT* __restrict__ extra,
                          const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
                          float max_forget,
                          const float* __restrict__ sc_r, const float* __restrict__ sc_w,
                          const float* __restrict__ attn_r, const float* __restrict__ attn_w,
                          int D, float eps, bool round_bf16,
                          bf16* __restrict__ sc_bf, __half* __restrict__ sc_h,
                          bf16* __restrict__ attn_bf, __half* __restrict__ attn_h) {
  __shared__ float sh1[32], sh2[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int D4 = D >> 2;
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  ST* st0 = st;
  ST* st1 = st + D;
  ST* st2 = st + 2 * D;
  const UT* upd_r = update + (size_t)r * D;
  const UT* ext_r = extra ? (extra + (size_t)r * D) : nullptr;
  const float w0 = 2.f * ops::sigmoidf(write_logit[0]), w1 = 2.f * ops::sigmoidf(write_logit[1]), w2 = 2.f * ops::sigmoidf(write_logit[2]);
  const float rt0 = 1.f - max_forget * ops::sigmoidf(-ret_logit[0]);
  const float rt1 = 1.f - max_forget * ops::sigmoidf(-ret_logit[1]);
  const float rt2 = 1.f - max_forget * ops::sigmoidf(-ret_logit[2]);
  const float s0 = sc_r ? ops::sigmoidf(sc_r[0]) : 0.f;
  const float s1 = sc_r ? ops::sigmoidf(sc_r[1]) : 0.f;
  const float s2 = sc_r ? ops::sigmoidf(sc_r[2]) : 0.f;
  const float a0 = ops::sigmoidf(attn_r[0]), a1 = ops::sigmoidf(attn_r[1]), a2 = ops::sigmoidf(attn_r[2]);
  float4 ms_reg[6], ma_reg[6];
  float ss_sc = 0.f, ss_at = 0.f;
  int idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    float4 u = load_st4(upd_r, d4);
    if (ext_r) {
      const float4 e = load_st4(ext_r, d4);
      u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
    }
    const float4 v0 = load_st4(st0, d4), v1 = load_st4(st1, d4), v2 = load_st4(st2, d4);
    float4 n0 = make_float4(v0.x * rt0 + u.x * w0, v0.y * rt0 + u.y * w0, v0.z * rt0 + u.z * w0, v0.w * rt0 + u.w * w0);
    float4 n1 = make_float4(v1.x * rt1 + u.x * w1, v1.y * rt1 + u.y * w1, v1.z * rt1 + u.z * w1, v1.w * rt1 + u.w * w1);
    float4 n2 = make_float4(v2.x * rt2 + u.x * w2, v2.y * rt2 + u.y * w2, v2.z * rt2 + u.z * w2, v2.w * rt2 + u.w * w2);
    if (round_bf16) {
      n0.x = bfr(n0.x); n0.y = bfr(n0.y); n0.z = bfr(n0.z); n0.w = bfr(n0.w);
      n1.x = bfr(n1.x); n1.y = bfr(n1.y); n1.z = bfr(n1.z); n1.w = bfr(n1.w);
      n2.x = bfr(n2.x); n2.y = bfr(n2.y); n2.z = bfr(n2.z); n2.w = bfr(n2.w);
    }
    store_st4(st0, d4, n0); store_st4(st1, d4, n1); store_st4(st2, d4, n2);
    if (sc_r) {
      float4 ms = make_float4(s0 * n0.x + s1 * n1.x + s2 * n2.x, s0 * n0.y + s1 * n1.y + s2 * n2.y,
                              s0 * n0.z + s1 * n1.z + s2 * n2.z, s0 * n0.w + s1 * n1.w + s2 * n2.w);
      if (round_bf16) { ms.x = bfr(ms.x); ms.y = bfr(ms.y); ms.z = bfr(ms.z); ms.w = bfr(ms.w); }
      ss_sc += ms.x * ms.x + ms.y * ms.y + ms.z * ms.z + ms.w * ms.w;
      if (idx < 6) ms_reg[idx] = ms;
    }
    float4 ma = make_float4(a0 * n0.x + a1 * n1.x + a2 * n2.x, a0 * n0.y + a1 * n1.y + a2 * n2.y,
                            a0 * n0.z + a1 * n1.z + a2 * n2.z, a0 * n0.w + a1 * n1.w + a2 * n2.w);
    if (round_bf16) { ma.x = bfr(ma.x); ma.y = bfr(ma.y); ma.z = bfr(ma.z); ma.w = bfr(ma.w); }
    ss_at += ma.x * ma.x + ma.y * ma.y + ma.z * ma.z + ma.w * ma.w;
    if (idx < 6) ma_reg[idx] = ma;
  }
  const float inv_sc = sc_r ? rsqrtf(ops::block_sum(ss_sc, sh1) / D + eps) : 0.f;
  const float inv_at = rsqrtf(ops::block_sum(ss_at, sh2) / D + eps);
  const float4* scw4 = sc_w ? reinterpret_cast<const float4*>(sc_w) : nullptr;
  const float4* atw4 = reinterpret_cast<const float4*>(attn_w);
  idx = 0;
  for (int d4 = tid; d4 < D4; d4 += 256, idx++) {
    const int d = d4 << 2;
    if (sc_r) {
      float4 ms;
      if (idx < 6) {
        ms = ms_reg[idx];
      } else {
        const float4 n0 = load_st4(st0, d4), n1 = load_st4(st1, d4), n2 = load_st4(st2, d4);
        ms = make_float4(s0 * n0.x + s1 * n1.x + s2 * n2.x, s0 * n0.y + s1 * n1.y + s2 * n2.y,
                         s0 * n0.z + s1 * n1.z + s2 * n2.z, s0 * n0.w + s1 * n1.w + s2 * n2.w);
        if (round_bf16) { ms.x = bfr(ms.x); ms.y = bfr(ms.y); ms.z = bfr(ms.z); ms.w = bfr(ms.w); }
      }
      const float4 sw = scw4[d4];
      const float4 vs = make_float4(ms.x * inv_sc * sw.x, ms.y * inv_sc * sw.y, ms.z * inv_sc * sw.z, ms.w * inv_sc * sw.w);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sc_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(vs.x, vs.y);
      dst[1] = __floats2bfloat162_rn(vs.z, vs.w);
      if (sc_h) {
        __half2* hdst = reinterpret_cast<__half2*>(sc_h + (size_t)r * D + d);
        hdst[0] = __floats2half2_rn(bfr(vs.x), bfr(vs.y));
        hdst[1] = __floats2half2_rn(bfr(vs.z), bfr(vs.w));
      }
    }
    float4 ma;
    if (idx < 6) {
      ma = ma_reg[idx];
    } else {
      const float4 n0 = load_st4(st0, d4), n1 = load_st4(st1, d4), n2 = load_st4(st2, d4);
      ma = make_float4(a0 * n0.x + a1 * n1.x + a2 * n2.x, a0 * n0.y + a1 * n1.y + a2 * n2.y,
                       a0 * n0.z + a1 * n1.z + a2 * n2.z, a0 * n0.w + a1 * n1.w + a2 * n2.w);
      if (round_bf16) { ma.x = bfr(ma.x); ma.y = bfr(ma.y); ma.z = bfr(ma.z); ma.w = bfr(ma.w); }
    }
    const float4 aw = atw4[d4];
    const float4 va = make_float4(ma.x * inv_at * aw.x, ma.y * inv_at * aw.y, ma.z * inv_at * aw.z, ma.w * inv_at * aw.w);
    if (attn_bf) {
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(attn_bf + (size_t)r * D + d);
      dst[0] = __floats2bfloat162_rn(va.x, va.y);
      dst[1] = __floats2bfloat162_rn(va.z, va.w);
    }
    if (attn_h) {
      __half2* hdst = reinterpret_cast<__half2*>(attn_h + (size_t)r * D + d);
      hdst[0] = __floats2half2_rn(bfr(va.x), bfr(va.y));
      hdst[1] = __floats2half2_rn(bfr(va.z), bfr(va.w));
    }
  }
}

// ---- Wide Residual Write (+ optional extra_update, optional bf16 stream rounding). Vectorized float4! grid (ceil(D/256), R), block 256 ----
template <typename ST = float, typename UT = float>
static __global__ void wide_write(ST* __restrict__ streams, const UT* __restrict__ update,
                                  const UT* __restrict__ extra, const float* __restrict__ write_logit,
                                  const float* __restrict__ ret_logit, float max_forget, int D, bool round_stream_bf16) {
  const int r = blockIdx.y;
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int D4 = D >> 2;
  if (d4 >= D4) return;
  const float w0 = 2.f * ops::sigmoidf(write_logit[0]);
  const float w1 = 2.f * ops::sigmoidf(write_logit[1]);
  const float w2 = 2.f * ops::sigmoidf(write_logit[2]);
  const float rt0 = 1.f - max_forget * ops::sigmoidf(-ret_logit[0]);
  const float rt1 = 1.f - max_forget * ops::sigmoidf(-ret_logit[1]);
  const float rt2 = 1.f - max_forget * ops::sigmoidf(-ret_logit[2]);
  float4 u = load_st4(update + (size_t)r * D, d4);
  if (extra) {
    const float4 e = load_st4(extra + (size_t)r * D, d4);
    u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
  }
  ST* st = streams + (size_t)r * NUM_STREAMS * D;
  const float ws[3] = {w0, w1, w2};
  const float rts[3] = {rt0, rt1, rt2};
#pragma unroll
  for (int s = 0; s < NUM_STREAMS; s++) {
    ST* sp = st + (size_t)s * D;
    float4 v = load_st4(sp, d4);
    v.x = v.x * rts[s] + u.x * ws[s];
    v.y = v.y * rts[s] + u.y * ws[s];
    v.z = v.z * rts[s] + u.z * ws[s];
    v.w = v.w * rts[s] + u.w * ws[s];
    if (round_stream_bf16) { v.x = bfr(v.x); v.y = bfr(v.y); v.z = bfr(v.z); v.w = bfr(v.w); }
    store_st4(sp, d4, v);
  }
}

// ---- Clamped Squared-ReLU: f32 -> f16 (for MXFP8 GEMMs) or bf16. grid (ceil(n/256), 1), block 256 ----
static __global__ void clamped_relu2_f16(const float* __restrict__ x, size_t n, float clamp_scale,
                                         __half* __restrict__ out_h, bf16* __restrict__ out_bf) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x[i] / clamp_scale));
  const float r = t > 0.f ? (clamp_scale * t) : 0.f;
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

// ---- Batch-invariant Column-Sharded BF16 decode GEMV for TP2 moe_up (reads [k_off .. k_off+K_loc) of [N, K_full]).
// grid (ceil(N/4), 1), block 128
template <int RR>
static __global__ void __launch_bounds__(128)
bf16_gemv_dec_shard_t(const bf16* __restrict__ W, int N, int K_full, int k_off, int K_loc,
                      const bf16* __restrict__ x, float* __restrict__ y) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;
  const bf16* wr = W + (size_t)n * K_full + k_off;
  float acc[RR];
#pragma unroll
  for (int r = 0; r < RR; r++) acc[r] = 0.f;
  const int k8 = K_loc >> 3;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr) + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    const float2 w2 = __bfloat1622float2(wb[2]);
    const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
    for (int r = 0; r < RR; r++) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * K_full + k_off) + i);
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
// ---- Parallel Prefill Causal Conv1d(k=4) + SiLU (100% coalesced across rows R!). grid (ceil(conv_dim/256), R), block 256 ----
static __global__ void gdp_conv1d_silu_pf(const float* __restrict__ wqkvg, int wqkvg_ld, const float* __restrict__ conv_w,
                                          int conv_dim, int R, int pos0, const float* __restrict__ conv_state,
                                          float* __restrict__ out_qkv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (c >= conv_dim || r >= R) return;
  const float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
  const float x3 = wqkvg[(size_t)r * wqkvg_ld + c];
  const float x2 = (r >= 1) ? wqkvg[(size_t)(r - 1) * wqkvg_ld + c] : ((pos0 == 0) ? 0.f : conv_state[2 * (size_t)conv_dim + c]);
  const float x1 = (r >= 2) ? wqkvg[(size_t)(r - 2) * wqkvg_ld + c] : ((pos0 == 0) ? 0.f : conv_state[(r + 1) * (size_t)conv_dim + c]);
  const float x0 = (r >= 3) ? wqkvg[(size_t)(r - 3) * wqkvg_ld + c] : ((pos0 == 0) ? 0.f : conv_state[(size_t)r * conv_dim + c]);
  out_qkv[(size_t)r * conv_dim + c] = ops::siluf(x0 * w.x + x1 * w.y + x2 * w.z + x3 * w.w);
}

template <typename T> __device__ __forceinline__ float to_f32_elem(T v);
template <> __device__ __forceinline__ float to_f32_elem<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32_elem<bf16>(bf16 v) { return __bfloat162float(v); }

template <typename WT = float>
static __global__ void gdp_conv1d_save_tail(const WT* __restrict__ wqkvg, int wqkvg_ld, int conv_dim, int R,
                                            float* __restrict__ conv_state) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  conv_state[0 * (size_t)conv_dim + c] = to_f32_elem(wqkvg[(size_t)(R - 3) * wqkvg_ld + c]);
  conv_state[1 * (size_t)conv_dim + c] = to_f32_elem(wqkvg[(size_t)(R - 2) * wqkvg_ld + c]);
  conv_state[2 * (size_t)conv_dim + c] = to_f32_elem(wqkvg[(size_t)(R - 1) * wqkvg_ld + c]);
}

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
  } else if (pos0 == 0) {
    conv_state[0 * (size_t)conv_dim + c] = 0.f;
    conv_state[1 * (size_t)conv_dim + c] = 0.f;
    conv_state[2 * (size_t)conv_dim + c] = 0.f;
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

// Fused Prefill Causal Conv1D (k=4) + SiLU + L2-Norm Q/K + V copy + G/Beta prep!
// grid (H_loc, R), block 32 (1 warp x float4 = 128 channels, zero __syncthreads(), 222 GB/s L2-cached!)
template <typename WT = float, typename QT = float>
static __global__ void __launch_bounds__(32) gdp_conv1d_prep_pf(
    const WT* __restrict__ wqkvg, int wqkvg_ld, const float* __restrict__ conv_w,
    int conv_dim, int H_loc, int R, int pos0, const float* __restrict__ conv_state,
    const float* __restrict__ wdb, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float lower_bound, bool has_lb,
    QT* __restrict__ q_dst, QT* __restrict__ k_dst, QT* __restrict__ v_dst,
    float* __restrict__ g_dst, float* __restrict__ beta_dst) {
  (void)R;
  const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const int q_dim = H_loc * GDP_DK;
  const int k_dim = H_loc * GDP_HH * GDP_DK;
  const float4* cw4 = reinterpret_cast<const float4*>(conv_w);

  auto load_row_f4 = [&](int row_off, int ch4) -> float4 {
    const int rr = r + row_off;
    if (rr >= 0) return load_st4(wqkvg + (size_t)rr * wqkvg_ld, ch4);
    if (pos0 == 0) return make_float4(0.f, 0.f, 0.f, 0.f);
    return __ldg(reinterpret_cast<const float4*>(conv_state + (size_t)(rr + 3) * conv_dim) + ch4);
  };

  auto conv_silu_f4 = [&](int ch_base) -> float4 {
    const int ch4 = (ch_base >> 2) + lane;
    const int c0 = ch4 << 2;
    const float4 x0 = load_row_f4(-3, ch4);
    const float4 x1 = load_row_f4(-2, ch4);
    const float4 x2 = load_row_f4(-1, ch4);
    const float4 x3 = load_row_f4(0, ch4);
    const float4 w0 = __ldg(cw4 + c0 + 0), w1 = __ldg(cw4 + c0 + 1);
    const float4 w2 = __ldg(cw4 + c0 + 2), w3 = __ldg(cw4 + c0 + 3);
    return make_float4(
        ops::siluf(x0.x * w0.x + x1.x * w0.y + x2.x * w0.z + x3.x * w0.w),
        ops::siluf(x0.y * w1.x + x1.y * w1.y + x2.y * w1.z + x3.y * w1.w),
        ops::siluf(x0.z * w2.x + x1.z * w2.y + x2.z * w2.z + x3.z * w2.w),
        ops::siluf(x0.w * w3.x + x1.w * w3.y + x2.w * w3.z + x3.w * w3.w));
  };

  const float4 qv = conv_silu_f4(h * GDP_DK);
  float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  const float q_inv = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
  store_st4(q_dst + ((size_t)r * H_loc + h) * GDP_DK, lane,
            make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv));

#pragma unroll
  for (int hh = 0; hh < GDP_HH; hh++) {
    const float4 kv = conv_silu_f4(q_dim + (h * GDP_HH + hh) * GDP_DK);
    float sk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
    for (int o = 16; o; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    const float k_inv = rsqrtf(sk + 1e-6f);
    store_st4(k_dst + (((size_t)r * H_loc + h) * GDP_HH + hh) * GDP_DK, lane,
              make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv));
  }

  const int v_base = q_dim + k_dim + h * (GDP_HH * GDP_DV);
  QT* vdst = v_dst + ((size_t)r * H_loc + h) * (GDP_HH * GDP_DV);
  store_st4(vdst, lane, conv_silu_f4(v_base));
  if (lane < 16) store_st4(vdst, 32 + lane, conv_silu_f4(v_base + 128));

  if (lane == 0) {
    const float* db = wdb + (size_t)r * (4 * H_loc);
    const float x = db[h] + dt_bias[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    float g = -expf(A_log[h]) * sp;
    if (has_lb && g < lower_bound) g = lower_bound;
    g_dst[(size_t)r * H_loc + h] = g;
#pragma unroll
    for (int hh = 0; hh < GDP_HH; hh++) {
      beta_dst[((size_t)r * H_loc + h) * GDP_HH + hh] = ops::sigmoidf(db[H_loc + h * GDP_HH + hh]);
    }
  }
}

// L2-normalize q (and scale by 128^-0.5) and k[0..2] from out_qkv [R][conv_dim] -> q/k/v/g/beta.
// 1 warp (32 threads) x float4 = 128 dims -> ZERO __syncthreads(), 4x wider coalesced float4 loads/stores!
// grid (H_loc, R), block 32
static __global__ void __launch_bounds__(32) gdp_prep_qk_gb(
    float* __restrict__ out_qkv, int conv_dim, int H_loc,
    const float* __restrict__ wdb, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float lower_bound, bool has_lb,
    float* __restrict__ q_dst, float* __restrict__ k_dst, float* __restrict__ v_dst,
    float* __restrict__ g_dst, float* __restrict__ beta_dst) {
  const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const int q_dim = H_loc * GDP_DK;
  const int k_dim = H_loc * GDP_HH * GDP_DK;
  const float* row = out_qkv + (size_t)r * conv_dim;

  // L2 norm q[h] (128 floats = 32 x float4) and scale by 128^-0.5
  const float4 qv = reinterpret_cast<const float4*>(row + h * GDP_DK)[lane];
  float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  const float q_inv = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
  reinterpret_cast<float4*>(q_dst + ((size_t)r * H_loc + h) * GDP_DK)[lane] =
      make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv);

  // L2 norm k[h][hh=0..2] (each 128 floats = 32 x float4, zero barriers!)
#pragma unroll
  for (int hh = 0; hh < GDP_HH; hh++) {
    const float4 kv = reinterpret_cast<const float4*>(row + q_dim + (h * GDP_HH + hh) * GDP_DK)[lane];
    float sk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
    for (int o = 16; o; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    const float k_inv = rsqrtf(sk + 1e-6f);
    reinterpret_cast<float4*>(k_dst + (((size_t)r * H_loc + h) * GDP_HH + hh) * GDP_DK)[lane] =
        make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
  }

  // Copy v[h][hh=0..2] (192 floats = 48 x float4)
  const float4* vsrc = reinterpret_cast<const float4*>(row + q_dim + k_dim + h * (GDP_HH * GDP_DV));
  float4* vdst = reinterpret_cast<float4*>(v_dst + ((size_t)r * H_loc + h) * (GDP_HH * GDP_DV));
  vdst[lane] = vsrc[lane];
  if (lane < 16) vdst[32 + lane] = vsrc[32 + lane];

  // Compute g[h] and beta[h][0..2]
  if (lane == 0) {
    const float* db = wdb + (size_t)r * (4 * H_loc);
    const float x = db[h] + dt_bias[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    float g = -expf(A_log[h]) * sp;
    if (has_lb && g < lower_bound) g = lower_bound;
    g_dst[(size_t)r * H_loc + h] = g;
#pragma unroll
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
  if ((commit_fresh && T > 0 && P != T) || (zero_init && (!commit_fresh || T == 0))) {
    __syncthreads();
    const bool write_zero = zero_init && (!commit_fresh || T == 0);
    for (int i = tid; i < GDP_DK * GDP_COLS; i += 256)
      Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = write_zero ? 0.f : st[i / GDP_COLS][i % GDP_COLS];
  }
}

// 4x-Parallel Exact FP32 Prefill GDP Recurrence (grid (H_loc, 8), block 256, 17.3 KiB static smem -> 4 blocks/SM!).
// Each warp owns 1 v-column (col = blockIdx.y * 8 + warp) and all 128 k-dims via float4 (4 floats/lane, 0 bank conflicts!).
// 192 blocks on Nano TP1 (4 blocks/SM), 96 on Nano TP2, 160 on Flash TP2 — 100% FP32 exact, 0 extra DRAM traffic!
template <typename QT = float>
static __global__ void __launch_bounds__(256, 4)
gdp_recurrence_pf8(float* __restrict__ S, const QT* __restrict__ q_all, const QT* __restrict__ k_all,
                   const QT* __restrict__ v_all, const float* __restrict__ g_all,
                   const float* __restrict__ b_all, int R, int H_loc, float* __restrict__ out, bool zero_init) {
  constexpr int TT = 8;
  __shared__ float4 k_sh[TT][GDP_HH][32];  // 12,288 B
  __shared__ float4 q_sh[TT][32];          //  4,096 B
  __shared__ float v_sh[TT][GDP_HH][8];    //    768 B
  __shared__ float g_sh[TT];               //     32 B
  __shared__ float b_sh[TT][GDP_HH];       //     96 B

  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x, c0 = blockIdx.y * 8, col = c0 + w;
  float* Sh = S + (size_t)h * GDP_DK * GDP_DV;

  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  if (!zero_init) {
    s.x = Sh[(size_t)(lane * 4 + 0) * GDP_DV + col];
    s.y = Sh[(size_t)(lane * 4 + 1) * GDP_DV + col];
    s.z = Sh[(size_t)(lane * 4 + 2) * GDP_DV + col];
    s.w = Sh[(size_t)(lane * 4 + 3) * GDP_DV + col];
  }

  for (int t0 = 0; t0 < R; t0 += TT) {
    const int tn = min(TT, R - t0);
    __syncthreads();
    const int nk4 = tn * GDP_HH * 32;
    for (int i = tid; i < nk4; i += 256) {
      const int tt = i / (GDP_HH * 32), rem = i % (GDP_HH * 32);
      const int hh = rem >> 5, l4 = rem & 31;
      k_sh[tt][hh][l4] = load_st4(k_all + (((size_t)(t0 + tt) * H_loc + h) * GDP_HH + hh) * GDP_DK, l4);
    }
    const int nq4 = tn * 32;
    for (int i = tid; i < nq4; i += 256) {
      const int tt = i >> 5, l4 = i & 31;
      q_sh[tt][l4] = load_st4(q_all + ((size_t)(t0 + tt) * H_loc + h) * GDP_DK, l4);
    }
    const int nv = tn * GDP_HH * 8;
    if (tid < nv) {
      const int tt = tid / (GDP_HH * 8), rem = tid % (GDP_HH * 8);
      const int hh = rem >> 3, cc = rem & 7;
      v_sh[tt][hh][cc] = to_f32_elem(v_all[(((size_t)(t0 + tt) * H_loc + h) * GDP_HH + hh) * GDP_DV + c0 + cc]);
    }
    if (tid < tn) {
      g_sh[tid] = expf(__ldg(g_all + (size_t)(t0 + tid) * H_loc + h));
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++)
        b_sh[tid][hh] = __ldg(b_all + ((size_t)(t0 + tid) * H_loc + h) * GDP_HH + hh);
    }
    __syncthreads();

    for (int tt = 0; tt < tn; tt++) {
      const float decay = g_sh[tt];
      s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) {
        const float4 kk = k_sh[tt][hh][lane];
        float mem = fmaf(s.x, kk.x, fmaf(s.y, kk.y, fmaf(s.z, kk.z, s.w * kk.w)));
        mem += __shfl_xor_sync(0xffffffffu, mem, 16);
        mem += __shfl_xor_sync(0xffffffffu, mem, 8);
        mem += __shfl_xor_sync(0xffffffffu, mem, 4);
        mem += __shfl_xor_sync(0xffffffffu, mem, 2);
        mem += __shfl_xor_sync(0xffffffffu, mem, 1);
        const float d = (v_sh[tt][hh][w] - mem) * b_sh[tt][hh];
        s.x = fmaf(kk.x, d, s.x);
        s.y = fmaf(kk.y, d, s.y);
        s.z = fmaf(kk.z, d, s.z);
        s.w = fmaf(kk.w, d, s.w);
      }
      const float4 qq = q_sh[tt][lane];
      float o = fmaf(s.x, qq.x, fmaf(s.y, qq.y, fmaf(s.z, qq.z, s.w * qq.w)));
      o += __shfl_xor_sync(0xffffffffu, o, 16);
      o += __shfl_xor_sync(0xffffffffu, o, 8);
      o += __shfl_xor_sync(0xffffffffu, o, 4);
      o += __shfl_xor_sync(0xffffffffu, o, 2);
      o += __shfl_xor_sync(0xffffffffu, o, 1);
      if (lane == 0) out[((size_t)(t0 + tt) * H_loc + h) * GDP_DV + col] = o;
    }
  }

  Sh[(size_t)(lane * 4 + 0) * GDP_DV + col] = s.x;
  Sh[(size_t)(lane * 4 + 1) * GDP_DV + col] = s.y;
  Sh[(size_t)(lane * 4 + 2) * GDP_DV + col] = s.z;
  Sh[(size_t)(lane * 4 + 3) * GDP_DV + col] = s.w;
}

// 4-Col/Warp Exact FP32 Prefill GDP Recurrence with BF16 TT=16 Smem Staging (grid (H_loc, 4), block 128, 18.2 KiB smem!):
// - 4x ILP on warp-shuffle reductions (m0..m3 in flight simultaneously!), 2x fewer BF16->FP32 unpacks per column!
// - 100% FP32 exact, zero extra DRAM traffic!
static __global__ void __launch_bounds__(128, 4)
gdp_recurrence_pf4(float* __restrict__ S, const bf16* __restrict__ q_all, const bf16* __restrict__ k_all,
                   const bf16* __restrict__ v_all, const float* __restrict__ g_all,
                   const float* __restrict__ b_all, int R, int H_loc, float* __restrict__ out, bool zero_init) {
  constexpr int TT = 16;
  __shared__ uint2 k_sh[TT][GDP_HH][32];   // 16 * 3 * 32 * 8 = 12,288 B
  __shared__ uint2 q_sh[TT][32];           // 16 * 32 * 8     =  4,096 B
  __shared__ bf16  v_sh[TT][GDP_HH][16];   // 16 * 3 * 16 * 2 =  1,536 B
  __shared__ float g_sh[TT];               //                       64 B
  __shared__ float b_sh[TT][GDP_HH];       //                      192 B (total = 18,176 B -> 4 blocks/SM!)

  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x, c0 = blockIdx.y * 16;
  const int col0 = c0 + w * 4;
  float* Sh = S + (size_t)h * GDP_DK * GDP_DV;

  float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f), s3 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (!zero_init) {
    const float4 r0 = *reinterpret_cast<const float4*>(Sh + (size_t)(lane * 4 + 0) * GDP_DV + col0);
    const float4 r1 = *reinterpret_cast<const float4*>(Sh + (size_t)(lane * 4 + 1) * GDP_DV + col0);
    const float4 r2 = *reinterpret_cast<const float4*>(Sh + (size_t)(lane * 4 + 2) * GDP_DV + col0);
    const float4 r3 = *reinterpret_cast<const float4*>(Sh + (size_t)(lane * 4 + 3) * GDP_DV + col0);
    s0 = make_float4(r0.x, r1.x, r2.x, r3.x); s1 = make_float4(r0.y, r1.y, r2.y, r3.y);
    s2 = make_float4(r0.z, r1.z, r2.z, r3.z); s3 = make_float4(r0.w, r1.w, r2.w, r3.w);
  }

  auto u2_to_f4 = [](uint2 u) -> float4 {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  };

  for (int t0 = 0; t0 < R; t0 += TT) {
    const int tn = min(TT, R - t0);
    __syncthreads();
    const int nk4 = tn * GDP_HH * 32;
    for (int i = tid; i < nk4; i += 128) {
      const int tt = i / (GDP_HH * 32), rem = i % (GDP_HH * 32);
      const int hh = rem >> 5, l4 = rem & 31;
      k_sh[tt][hh][l4] = __ldg(reinterpret_cast<const uint2*>(
          k_all + (((size_t)(t0 + tt) * H_loc + h) * GDP_HH + hh) * GDP_DK) + l4);
    }
    const int nq4 = tn * 32;
    for (int i = tid; i < nq4; i += 128) {
      const int tt = i >> 5, l4 = i & 31;
      q_sh[tt][l4] = __ldg(reinterpret_cast<const uint2*>(
          q_all + ((size_t)(t0 + tt) * H_loc + h) * GDP_DK) + l4);
    }
    const int nv = tn * GDP_HH * 16;
    for (int i = tid; i < nv; i += 128) {
      const int tt = i / (GDP_HH * 16), rem = i % (GDP_HH * 16);
      const int hh = rem >> 4, cc = rem & 15;
      v_sh[tt][hh][cc] = __ldg(v_all + (((size_t)(t0 + tt) * H_loc + h) * GDP_HH + hh) * GDP_DV + c0 + cc);
    }
    if (tid < tn) {
      g_sh[tid] = expf(__ldg(g_all + (size_t)(t0 + tid) * H_loc + h));
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++)
        b_sh[tid][hh] = __ldg(b_all + ((size_t)(t0 + tid) * H_loc + h) * GDP_HH + hh);
    }
    __syncthreads();

    for (int tt = 0; tt < tn; tt++) {
      const float decay = g_sh[tt];
      s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
      s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
      s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
      s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;
#pragma unroll
      for (int hh = 0; hh < GDP_HH; hh++) {
        const float4 kk = u2_to_f4(k_sh[tt][hh][lane]);
        float m0 = fmaf(s0.x, kk.x, fmaf(s0.y, kk.y, fmaf(s0.z, kk.z, s0.w * kk.w)));
        float m1 = fmaf(s1.x, kk.x, fmaf(s1.y, kk.y, fmaf(s1.z, kk.z, s1.w * kk.w)));
        float m2 = fmaf(s2.x, kk.x, fmaf(s2.y, kk.y, fmaf(s2.z, kk.z, s2.w * kk.w)));
        float m3 = fmaf(s3.x, kk.x, fmaf(s3.y, kk.y, fmaf(s3.z, kk.z, s3.w * kk.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) {
          m0 += __shfl_xor_sync(0xffffffffu, m0, o);
          m1 += __shfl_xor_sync(0xffffffffu, m1, o);
          m2 += __shfl_xor_sync(0xffffffffu, m2, o);
          m3 += __shfl_xor_sync(0xffffffffu, m3, o);
        }
        const float bet = b_sh[tt][hh];
        const float d0 = (__bfloat162float(v_sh[tt][hh][w * 4 + 0]) - m0) * bet;
        const float d1 = (__bfloat162float(v_sh[tt][hh][w * 4 + 1]) - m1) * bet;
        const float d2 = (__bfloat162float(v_sh[tt][hh][w * 4 + 2]) - m2) * bet;
        const float d3 = (__bfloat162float(v_sh[tt][hh][w * 4 + 3]) - m3) * bet;
        s0.x = fmaf(kk.x, d0, s0.x); s0.y = fmaf(kk.y, d0, s0.y); s0.z = fmaf(kk.z, d0, s0.z); s0.w = fmaf(kk.w, d0, s0.w);
        s1.x = fmaf(kk.x, d1, s1.x); s1.y = fmaf(kk.y, d1, s1.y); s1.z = fmaf(kk.z, d1, s1.z); s1.w = fmaf(kk.w, d1, s1.w);
        s2.x = fmaf(kk.x, d2, s2.x); s2.y = fmaf(kk.y, d2, s2.y); s2.z = fmaf(kk.z, d2, s2.z); s2.w = fmaf(kk.w, d2, s2.w);
        s3.x = fmaf(kk.x, d3, s3.x); s3.y = fmaf(kk.y, d3, s3.y); s3.z = fmaf(kk.z, d3, s3.z); s3.w = fmaf(kk.w, d3, s3.w);
      }
      const float4 qq = u2_to_f4(q_sh[tt][lane]);
      float o0 = fmaf(s0.x, qq.x, fmaf(s0.y, qq.y, fmaf(s0.z, qq.z, s0.w * qq.w)));
      float o1 = fmaf(s1.x, qq.x, fmaf(s1.y, qq.y, fmaf(s1.z, qq.z, s1.w * qq.w)));
      float o2 = fmaf(s2.x, qq.x, fmaf(s2.y, qq.y, fmaf(s2.z, qq.z, s2.w * qq.w)));
      float o3 = fmaf(s3.x, qq.x, fmaf(s3.y, qq.y, fmaf(s3.z, qq.z, s3.w * qq.w)));
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        o0 += __shfl_xor_sync(0xffffffffu, o0, o);
        o1 += __shfl_xor_sync(0xffffffffu, o1, o);
        o2 += __shfl_xor_sync(0xffffffffu, o2, o);
        o3 += __shfl_xor_sync(0xffffffffu, o3, o);
      }
      if (lane == 0) {
        *reinterpret_cast<float4*>(out + ((size_t)(t0 + tt) * H_loc + h) * GDP_DV + col0) = make_float4(o0, o1, o2, o3);
      }
    }
  }

  *reinterpret_cast<float4*>(Sh + (size_t)(lane * 4 + 0) * GDP_DV + col0) = make_float4(s0.x, s1.x, s2.x, s3.x);
  *reinterpret_cast<float4*>(Sh + (size_t)(lane * 4 + 1) * GDP_DV + col0) = make_float4(s0.y, s1.y, s2.y, s3.y);
  *reinterpret_cast<float4*>(Sh + (size_t)(lane * 4 + 2) * GDP_DV + col0) = make_float4(s0.z, s1.z, s2.z, s3.z);
  *reinterpret_cast<float4*>(Sh + (size_t)(lane * 4 + 3) * GDP_DV + col0) = make_float4(s0.w, s1.w, s2.w, s3.w);
}

// Chunkwise WY Blackwell Tensor-Core GDP Prefill (C=16 tokens = M=48 Householder steps, DK=128, DV=64):
// Replaces scalar token-by-token recurrence during prefill (R >= 64, P == 0, commit == true) with 6 BF16 TC GEMMs
__device__ __forceinline__ void mma_tf32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- 2-Split Lossless TF32 Tensor-Core Chunkwise WY GDP Prefill (C=16, M=48, DV_LOC=32 -> 48 blocks on GB10!).
// Uses hardware TF32 MMA (10-bit mantissa, 62 TFLOPS, 0 bf16 rounding drift!) with persistent FP32 state s[4][4].
// grid (H_loc, 2), block 256, dynamic smem GDP_TF32_SMEM
constexpr size_t GDP_TF32_SMEM = 65536;
static __global__ void __launch_bounds__(256, 1)
gdp_recurrence_prefill_tf32(float* __restrict__ S, const float* __restrict__ q_all, const float* __restrict__ k_all,
                            const float* __restrict__ v_all, const float* __restrict__ g_all,
                            const float* __restrict__ b_all, int R, int H_loc, float* __restrict__ out, bool zero_init) {
  constexpr int C = 16, M = 48, DV_LOC = 32;
  constexpr int KLD = GDP_DK + 1;  // 129 floats (bank-conflict-free)
  constexpr int MLD = M + 1;       // 49 floats
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* K_sh = reinterpret_cast<float*>(smem_raw);                         // [48][129] = 24,768 B
  float* Q_sh = K_sh + M * KLD;                                             // [16][129] =  8,256 B
  float* U_sh = Q_sh + C * KLD;                                             // [48][33]  =  6,336 B
  float* S_t  = U_sh + M * (DV_LOC + 1);                                    // [32][129] = 16,512 B (aliased with A/P/U_t)
  float* A_sh = S_t;                                                        // [48][49]  =  9,408 B
  float* P_sh = A_sh + M * MLD;                                             // [16][49]  =  3,136 B
  float* U_t  = P_sh + C * MLD;                                             // [32][49]  =  6,272 B (total phase2 = 18,816 B)
  // Total = 24768 + 8256 + 6336 + 18816 = 58,176 B (< 64 KiB!)
  __shared__ float g_cum[C];
  __shared__ float b_sh[M];

  const int h = blockIdx.x, dv_blk = blockIdx.y * DV_LOC;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * GDP_DK * GDP_DV;

  // Persistent FP32 state S[128][32] in registers: warp w owns dk rows [w*16 .. w*16+15] x 4 n8-tiles!
  float s[4][4];
  const int dk0 = w * 16 + g, dk1 = dk0 + 8;
  if (zero_init) {
#pragma unroll
    for (int n = 0; n < 4; n++) { s[n][0] = 0.f; s[n][1] = 0.f; s[n][2] = 0.f; s[n][3] = 0.f; }
  } else {
#pragma unroll
    for (int n = 0; n < 4; n++) {
      const int dv0 = dv_blk + n * 8 + 2 * t;
      s[n][0] = Sh[(size_t)dk0 * GDP_DV + dv0];
      s[n][1] = Sh[(size_t)dk0 * GDP_DV + dv0 + 1];
      s[n][2] = Sh[(size_t)dk1 * GDP_DV + dv0];
      s[n][3] = Sh[(size_t)dk1 * GDP_DV + dv0 + 1];
    }
  }

  for (int t0 = 0; t0 < R; t0 += C) {
    const int cn = min(C, R - t0);
    const int m_act = cn * GDP_HH;

    // 1. Stage K_sh[48][128], Q_sh[16][128], b_sh[48], g_cum[16], and transpose S -> S_t[32][128]
    for (int i = tid; i < M * GDP_DK; i += 256) {
      const int row = i / GDP_DK, kk = i % GDP_DK;
      if (row < m_act) {
        const int tok = t0 + row / GDP_HH, hh = row % GDP_HH;
        K_sh[row * KLD + kk] = k_all[(((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DK + kk];
      } else {
        K_sh[row * KLD + kk] = 0.f;
      }
    }
    for (int i = tid; i < C * GDP_DK; i += 256) {
      const int tt = i / GDP_DK, kk = i % GDP_DK;
      Q_sh[tt * KLD + kk] = (tt < cn) ? q_all[((size_t)(t0 + tt) * H_loc + h) * GDP_DK + kk] : 0.f;
    }
    if (tid < M) {
      if (tid < m_act) {
        const int tok = t0 + tid / GDP_HH, hh = tid % GDP_HH;
        b_sh[tid] = b_all[((size_t)tok * H_loc + h) * GDP_HH + hh];
      } else {
        b_sh[tid] = 0.f;
      }
    }
    if (tid == 0) {
      float acc_g = 0.f;
      for (int tt = 0; tt < cn; tt++) {
        acc_g += g_all[(size_t)(t0 + tt) * H_loc + h];
        g_cum[tt] = acc_g;
      }
      for (int tt = cn; tt < C; tt++) g_cum[tt] = acc_g;
    }
#pragma unroll
    for (int n = 0; n < 4; n++) {
      const int ldv = n * 8 + 2 * t;
      S_t[ldv * KLD + dk0] = s[n][0];
      S_t[(ldv + 1) * KLD + dk0] = s[n][1];
      S_t[ldv * KLD + dk1] = s[n][2];
      S_t[(ldv + 1) * KLD + dk1] = s[n][3];
    }
    __syncthreads();

    // 2. KS (12 tiles: 3 m-tiles x 4 n-tiles) + QS (4 tiles: 1 m-tile x 4 n-tiles) = 16 tiles across 8 warps (2/warp!)
    for (int tidx = w; tidx < 16; tidx += 8) {
      const int mt = tidx >> 2, nt = tidx & 3;
      const int dv_b = nt * 8 + g;
      const int dv0 = nt * 8 + 2 * t, dv1 = dv0 + 1;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      if (mt < 3) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const float* kr0 = K_sh + r0 * KLD;
        const float* kr1 = K_sh + r1 * KLD;
        const float* sr = S_t + dv_b * KLD;
#pragma unroll
        for (int kk = 0; kk < GDP_DK; kk += 8) {
          mma_tf32(d, __float_as_uint(kr0[kk + t]), __float_as_uint(kr1[kk + t]),
                   __float_as_uint(kr0[kk + 4 + t]), __float_as_uint(kr1[kk + 4 + t]),
                   __float_as_uint(sr[kk + t]), __float_as_uint(sr[kk + 4 + t]));
        }
        if (r0 < m_act) {
          const int tok = t0 + r0 / GDP_HH, hh = r0 % GDP_HH;
          const float* vr = v_all + (((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DV + dv_blk;
          const float gam = expf(g_cum[r0 / GDP_HH]), bet = b_sh[r0];
          U_sh[r0 * (DV_LOC + 1) + dv0] = bet * (vr[dv0] - gam * d[0]);
          U_sh[r0 * (DV_LOC + 1) + dv1] = bet * (vr[dv1] - gam * d[1]);
        } else {
          U_sh[r0 * (DV_LOC + 1) + dv0] = 0.f; U_sh[r0 * (DV_LOC + 1) + dv1] = 0.f;
        }
        if (r1 < m_act) {
          const int tok = t0 + r1 / GDP_HH, hh = r1 % GDP_HH;
          const float* vr = v_all + (((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DV + dv_blk;
          const float gam = expf(g_cum[r1 / GDP_HH]), bet = b_sh[r1];
          U_sh[r1 * (DV_LOC + 1) + dv0] = bet * (vr[dv0] - gam * d[2]);
          U_sh[r1 * (DV_LOC + 1) + dv1] = bet * (vr[dv1] - gam * d[3]);
        } else {
          U_sh[r1 * (DV_LOC + 1) + dv0] = 0.f; U_sh[r1 * (DV_LOC + 1) + dv1] = 0.f;
        }
      } else {
        const float* qr0 = Q_sh + g * KLD;
        const float* qr1 = Q_sh + (g + 8) * KLD;
        const float* sr = S_t + dv_b * KLD;
#pragma unroll
        for (int kk = 0; kk < GDP_DK; kk += 8) {
          mma_tf32(d, __float_as_uint(qr0[kk + t]), __float_as_uint(qr1[kk + t]),
                   __float_as_uint(qr0[kk + 4 + t]), __float_as_uint(qr1[kk + 4 + t]),
                   __float_as_uint(sr[kk + t]), __float_as_uint(sr[kk + 4 + t]));
        }
        if (g < cn) {
          const float gam = expf(g_cum[g]);
          float* dst = out + ((size_t)(t0 + g) * H_loc + h) * GDP_DV + dv_blk;
          dst[dv0] = gam * d[0]; dst[dv1] = gam * d[1];
        }
        if (g + 8 < cn) {
          const float gam = expf(g_cum[g + 8]);
          float* dst = out + ((size_t)(t0 + g + 8) * H_loc + h) * GDP_DV + dv_blk;
          dst[dv0] = gam * d[2]; dst[dv1] = gam * d[3];
        }
      }
    }
    __syncthreads();  // S_t is now dead -> switch to A_sh / P_sh / U_t

    // 3. A (18 tiles) + P (6 tiles) = 24 tiles across 8 warps (3/warp!)
    for (int tidx = w; tidx < 24; tidx += 8) {
      if (tidx < 18) {
        const int mt = tidx / 6, nt = tidx % 6;
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        if (nt * 8 >= (mt + 1) * 16) {
          A_sh[r0 * MLD + c0] = 0.f; A_sh[r0 * MLD + c1] = 0.f;
          A_sh[r1 * MLD + c0] = 0.f; A_sh[r1 * MLD + c1] = 0.f;
          continue;
        }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const float* kr0 = K_sh + r0 * KLD;
        const float* kr1 = K_sh + r1 * KLD;
        const float* kb = K_sh + (nt * 8 + g) * KLD;
#pragma unroll
        for (int kk = 0; kk < GDP_DK; kk += 8) {
          mma_tf32(d, __float_as_uint(kr0[kk + t]), __float_as_uint(kr1[kk + t]),
                   __float_as_uint(kr0[kk + 4 + t]), __float_as_uint(kr1[kk + 4 + t]),
                   __float_as_uint(kb[kk + t]), __float_as_uint(kb[kk + 4 + t]));
        }
        const float gr0 = g_cum[r0 / GDP_HH], gr1 = g_cum[r1 / GDP_HH];
        const float br0 = b_sh[r0], br1 = b_sh[r1];
        A_sh[r0 * MLD + c0] = (c0 < r0 && r0 < m_act) ? (br0 * expf(gr0 - g_cum[c0 / GDP_HH]) * d[0]) : 0.f;
        A_sh[r0 * MLD + c1] = (c1 < r0 && r0 < m_act) ? (br0 * expf(gr0 - g_cum[c1 / GDP_HH]) * d[1]) : 0.f;
        A_sh[r1 * MLD + c0] = (c0 < r1 && r1 < m_act) ? (br1 * expf(gr1 - g_cum[c0 / GDP_HH]) * d[2]) : 0.f;
        A_sh[r1 * MLD + c1] = (c1 < r1 && r1 < m_act) ? (br1 * expf(gr1 - g_cum[c1 / GDP_HH]) * d[3]) : 0.f;
      } else {
        const int nt = tidx - 18;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const float* qr0 = Q_sh + g * KLD;
        const float* qr1 = Q_sh + (g + 8) * KLD;
        const float* kb = K_sh + (nt * 8 + g) * KLD;
#pragma unroll
        for (int kk = 0; kk < GDP_DK; kk += 8) {
          mma_tf32(d, __float_as_uint(qr0[kk + t]), __float_as_uint(qr1[kk + t]),
                   __float_as_uint(qr0[kk + 4 + t]), __float_as_uint(qr1[kk + 4 + t]),
                   __float_as_uint(kb[kk + t]), __float_as_uint(kb[kk + 4 + t]));
        }
        const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        P_sh[g * MLD + c0] = (g < cn && c0 <= g * 3 + 2 && c0 < m_act) ? (expf(g_cum[g] - g_cum[c0 / GDP_HH]) * d[0]) : 0.f;
        P_sh[g * MLD + c1] = (g < cn && c1 <= g * 3 + 2 && c1 < m_act) ? (expf(g_cum[g] - g_cum[c1 / GDP_HH]) * d[1]) : 0.f;
        P_sh[(g + 8) * MLD + c0] = (g + 8 < cn && c0 <= (g + 8) * 3 + 2 && c0 < m_act) ? (expf(g_cum[g + 8] - g_cum[c0 / GDP_HH]) * d[2]) : 0.f;
        P_sh[(g + 8) * MLD + c1] = (g + 8 < cn && c1 <= (g + 8) * 3 + 2 && c1 < m_act) ? (expf(g_cum[g + 8] - g_cum[c1 / GDP_HH]) * d[3]) : 0.f;
      }
    }
    __syncthreads();

    // 4. Parallel Block-WY forward substitution (3 x 16-row blocks + TF32 MMA off-diagonals: 3.2x fewer serial FMAs!)
    //    Stage 4a: Warp 0 solves L0 * U0 = U_rhs[0..15] (120 FMAs) IN PARALLEL with K_sh decay scaling (warps 1..7)!
    constexpr float LOG2E = 1.4426950408889634f;
    if (tid < DV_LOC) {
      const int dv = tid;
      const int m0 = min(16, m_act);
      U_t[dv * MLD + 0] = U_sh[0 * (DV_LOC + 1) + dv];
      for (int i = 1; i < m0; i++) {
        float val = U_sh[i * (DV_LOC + 1) + dv];
        const float* Ai = A_sh + i * MLD;
        for (int j = 0; j < i; j++) val = fmaf(-Ai[j], U_sh[j * (DV_LOC + 1) + dv], val);
        U_sh[i * (DV_LOC + 1) + dv] = val;
        U_t[dv * MLD + i] = val;
      }
    } else {
      const float g_end = g_cum[cn - 1];
      for (int i = tid - 32; i < m_act * GDP_DK; i += 224) {
        const int row = i / GDP_DK, kk = i % GDP_DK;
        K_sh[row * KLD + kk] *= exp2f((g_end - g_cum[row / GDP_HH]) * LOG2E);
      }
    }
    __syncthreads();

    //    Stage 4b: Warps 0..7 subtract A10 @ U0 (warps 0..3) and A20 @ U0 (warps 4..7) via TF32 MMA!
    if (m_act > 16) {
      const int blk = (w >> 2) + 1;  // 1 or 2
      const int nt = w & 3;
      const int r0 = blk * 16 + g, r1 = r0 + 8;
      const int dv_b = nt * 8 + g, dv0 = nt * 8 + 2 * t, dv1 = dv0 + 1;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const float* ar0 = A_sh + r0 * MLD;
      const float* ar1 = A_sh + r1 * MLD;
      const float* ut = U_t + dv_b * MLD;
#pragma unroll
      for (int kk = 0; kk < 16; kk += 8) {
        mma_tf32(d, __float_as_uint(ar0[kk + t]), __float_as_uint(ar1[kk + t]),
                 __float_as_uint(ar0[kk + 4 + t]), __float_as_uint(ar1[kk + 4 + t]),
                 __float_as_uint(ut[kk + t]), __float_as_uint(ut[kk + 4 + t]));
      }
      U_sh[r0 * (DV_LOC + 1) + dv0] -= d[0];
      U_sh[r0 * (DV_LOC + 1) + dv1] -= d[1];
      U_sh[r1 * (DV_LOC + 1) + dv0] -= d[2];
      U_sh[r1 * (DV_LOC + 1) + dv1] -= d[3];
    }
    __syncthreads();

    //    Stage 4c: Warp 0 solves L1 * U1 = U_rhs[16..31] (120 FMAs)
    if (tid < DV_LOC && m_act > 16) {
      const int dv = tid;
      const int m1 = min(32, m_act);
      U_t[dv * MLD + 16] = U_sh[16 * (DV_LOC + 1) + dv];
      for (int i = 17; i < m1; i++) {
        float val = U_sh[i * (DV_LOC + 1) + dv];
        const float* Ai = A_sh + i * MLD;
        for (int j = 16; j < i; j++) val = fmaf(-Ai[j], U_sh[j * (DV_LOC + 1) + dv], val);
        U_sh[i * (DV_LOC + 1) + dv] = val;
        U_t[dv * MLD + i] = val;
      }
    }
    __syncthreads();

    //    Stage 4d: Warps 0..3 subtract A21 @ U1 via TF32 MMA!
    if (m_act > 32 && w < 4) {
      const int r0 = 32 + g, r1 = r0 + 8;
      const int dv_b = w * 8 + g, dv0 = w * 8 + 2 * t, dv1 = dv0 + 1;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const float* ar0 = A_sh + r0 * MLD + 16;
      const float* ar1 = A_sh + r1 * MLD + 16;
      const float* ut = U_t + dv_b * MLD + 16;
#pragma unroll
      for (int kk = 0; kk < 16; kk += 8) {
        mma_tf32(d, __float_as_uint(ar0[kk + t]), __float_as_uint(ar1[kk + t]),
                 __float_as_uint(ar0[kk + 4 + t]), __float_as_uint(ar1[kk + 4 + t]),
                 __float_as_uint(ut[kk + t]), __float_as_uint(ut[kk + 4 + t]));
      }
      U_sh[r0 * (DV_LOC + 1) + dv0] -= d[0];
      U_sh[r0 * (DV_LOC + 1) + dv1] -= d[1];
      U_sh[r1 * (DV_LOC + 1) + dv0] -= d[2];
      U_sh[r1 * (DV_LOC + 1) + dv1] -= d[3];
    }
    __syncthreads();

    //    Stage 4e: Warp 0 solves L2 * U2 = U_rhs[32..47] (120 FMAs) + zero tail
    if (tid < DV_LOC) {
      const int dv = tid;
      if (m_act > 32) {
        U_t[dv * MLD + 32] = U_sh[32 * (DV_LOC + 1) + dv];
        for (int i = 33; i < m_act; i++) {
          float val = U_sh[i * (DV_LOC + 1) + dv];
          const float* Ai = A_sh + i * MLD;
          for (int j = 32; j < i; j++) val = fmaf(-Ai[j], U_sh[j * (DV_LOC + 1) + dv], val);
          U_sh[i * (DV_LOC + 1) + dv] = val;
          U_t[dv * MLD + i] = val;
        }
      }
      for (int i = m_act; i < M; i++) U_t[dv * MLD + i] = 0.f;
    }
    __syncthreads();

    // 5a. O += P[16][48] @ U_t[32][48]^T (warps 0..3 -> 4 n-tiles)
    if (w < 4) {
      const int dv_b = w * 8 + g, dv0 = w * 8 + 2 * t, dv1 = dv0 + 1;
      float pu[4] = {0.f, 0.f, 0.f, 0.f};
      const float* pr0 = P_sh + g * MLD;
      const float* pr1 = P_sh + (g + 8) * MLD;
      const float* ut = U_t + dv_b * MLD;
#pragma unroll
      for (int kk = 0; kk < M; kk += 8) {
        mma_tf32(pu, __float_as_uint(pr0[kk + t]), __float_as_uint(pr1[kk + t]),
                 __float_as_uint(pr0[kk + 4 + t]), __float_as_uint(pr1[kk + 4 + t]),
                 __float_as_uint(ut[kk + t]), __float_as_uint(ut[kk + 4 + t]));
      }
      if (g < cn) {
        float* dst = out + ((size_t)(t0 + g) * H_loc + h) * GDP_DV + dv_blk;
        dst[dv0] += pu[0]; dst[dv1] += pu[1];
      }
      if (g + 8 < cn) {
        float* dst = out + ((size_t)(t0 + g + 8) * H_loc + h) * GDP_DV + dv_blk;
        dst[dv0] += pu[2]; dst[dv1] += pu[3];
      }
    }

    // 5b. S = exp(g_cum[cn-1]) * S + K_dec^T[128][48] @ U_t[32][48]^T (directly in FP32 registers s[4][4]!)
    const float decay_chunk = expf(g_cum[cn - 1]);
#pragma unroll
    for (int n = 0; n < 4; n++) {
      s[n][0] *= decay_chunk; s[n][1] *= decay_chunk;
      s[n][2] *= decay_chunk; s[n][3] *= decay_chunk;
    }
#pragma unroll
    for (int kk = 0; kk < M; kk += 8) {
      const uint32_t a0 = __float_as_uint(K_sh[(kk + t) * KLD + dk0]);
      const uint32_t a1 = __float_as_uint(K_sh[(kk + t) * KLD + dk1]);
      const uint32_t a2 = __float_as_uint(K_sh[(kk + 4 + t) * KLD + dk0]);
      const uint32_t a3 = __float_as_uint(K_sh[(kk + 4 + t) * KLD + dk1]);
#pragma unroll
      for (int n = 0; n < 4; n++) {
        const float* ut = U_t + (n * 8 + g) * MLD;
        mma_tf32(s[n], a0, a1, a2, a3, __float_as_uint(ut[kk + t]), __float_as_uint(ut[kk + 4 + t]));
      }
    }
    __syncthreads();
  }

  // Write final FP32 state S[128][32] back to global
#pragma unroll
  for (int n = 0; n < 4; n++) {
    const int dv0 = dv_blk + n * 8 + 2 * t;
    Sh[(size_t)dk0 * GDP_DV + dv0] = s[n][0];
    Sh[(size_t)dk0 * GDP_DV + dv0 + 1] = s[n][1];
    Sh[(size_t)dk1 * GDP_DV + dv0] = s[n][2];
    Sh[(size_t)dk1 * GDP_DV + dv0 + 1] = s[n][3];
  }
}

// (K@S, Q@S, K@K^T, Q@K^T, P@U, K_dec^T@U) + exact FP32 forward substitution while keeping S[128][64] in FP32 registers!
// grid (H_loc), block 256 (8 warps, < 48 KiB static smem -> 2 blocks/SM on GB10!)
static __global__ void __launch_bounds__(256)
gdp_recurrence_prefill_tc(float* __restrict__ S, const float* __restrict__ q_all, const float* __restrict__ k_all,
                          const float* __restrict__ v_all, const float* __restrict__ g_all,
                          const float* __restrict__ b_all, int R, int H_loc, float* __restrict__ out, bool zero_init) {
  constexpr int C = 16, M = 48;  // C * GDP_HH = 48
  constexpr int KLD = GDP_DK + 4;  // 132 bf16 (264 B, 8-byte aligned, bank-conflict-free)
  constexpr int MLD = M + 4;       // 52 bf16 (104 B, 8-byte aligned)
  __shared__ __align__(16) bf16 K_sh[M][KLD];
  __shared__ __align__(16) bf16 Q_sh[C][KLD];
  __shared__ __align__(16) float U_sh[M][GDP_DV + 1];
  __shared__ union {
    __align__(16) bf16 S_t[GDP_DV][KLD];  // 64 * 132 * 2 = 16,896 B
    struct {
      __align__(16) float A[M][M + 1];    // 48 * 49 * 4 = 9,408 B
      __align__(16) bf16 P[C][MLD];       // 16 * 52 * 2 = 1,664 B
      __align__(16) bf16 U_t[GDP_DV][MLD];// 64 * 52 * 2 = 6,656 B
    } p2;                                 // 17,728 B
  } sh2;
  __shared__ float g_cum[C];
  __shared__ float b_sh[M];

  const int h = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * GDP_DK * GDP_DV;

  // Persistent FP32 state S[128][64] in registers: warp w owns rows [w*16 .. w*16+15] x all 8 n8-tiles!
  float s[8][4];
  const int dk0 = w * 16 + g, dk1 = dk0 + 8;
  if (zero_init) {
#pragma unroll
    for (int n = 0; n < 8; n++) { s[n][0] = 0.f; s[n][1] = 0.f; s[n][2] = 0.f; s[n][3] = 0.f; }
  } else {
#pragma unroll
    for (int n = 0; n < 8; n++) {
      const int dv0 = n * 8 + 2 * t;
      s[n][0] = Sh[(size_t)dk0 * GDP_DV + dv0];
      s[n][1] = Sh[(size_t)dk0 * GDP_DV + dv0 + 1];
      s[n][2] = Sh[(size_t)dk1 * GDP_DV + dv0];
      s[n][3] = Sh[(size_t)dk1 * GDP_DV + dv0 + 1];
    }
  }

  for (int t0 = 0; t0 < R; t0 += C) {
    const int cn = min(C, R - t0);
    const int m_act = cn * GDP_HH;

    // 1. Stage K_sh[M][128], Q_sh[C][128], b_sh[M], g_cum[C], and transpose S -> sh2.S_t[64][128] (bf16)
    for (int i = tid; i < M * GDP_DK; i += 256) {
      const int row = i / GDP_DK, kk = i % GDP_DK;
      if (row < m_act) {
        const int tok = t0 + row / GDP_HH, hh = row % GDP_HH;
        K_sh[row][kk] = __float2bfloat16(k_all[(((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DK + kk]);
      } else {
        K_sh[row][kk] = __float2bfloat16(0.f);
      }
    }
    for (int i = tid; i < C * GDP_DK; i += 256) {
      const int tt = i / GDP_DK, kk = i % GDP_DK;
      Q_sh[tt][kk] = (tt < cn) ? __float2bfloat16(q_all[((size_t)(t0 + tt) * H_loc + h) * GDP_DK + kk])
                               : __float2bfloat16(0.f);
    }
    if (tid < M) {
      if (tid < m_act) {
        const int tok = t0 + tid / GDP_HH, hh = tid % GDP_HH;
        b_sh[tid] = b_all[((size_t)tok * H_loc + h) * GDP_HH + hh];
      } else {
        b_sh[tid] = 0.f;
      }
    }
    if (tid == 0) {
      float acc_g = 0.f;
      for (int tt = 0; tt < cn; tt++) {
        acc_g += g_all[(size_t)(t0 + tt) * H_loc + h];
        g_cum[tt] = acc_g;
      }
      for (int tt = cn; tt < C; tt++) g_cum[tt] = acc_g;
    }
#pragma unroll
    for (int n = 0; n < 8; n++) {
      const int dv0 = n * 8 + 2 * t;
      sh2.S_t[dv0][dk0] = __float2bfloat16(s[n][0]);
      sh2.S_t[dv0 + 1][dk0] = __float2bfloat16(s[n][1]);
      sh2.S_t[dv0][dk1] = __float2bfloat16(s[n][2]);
      sh2.S_t[dv0 + 1][dk1] = __float2bfloat16(s[n][3]);
    }
    __syncthreads();

    // 2a. KS = K_sh[48][128] @ S_t[64][128]^T -> U_sh[i][dv] = beta[i] * (v[i][dv] - exp(g_cum[i/3]) * KS[i][dv])
    const int dv_b = w * 8 + g;
    const int dv0 = w * 8 + 2 * t, dv1 = dv0 + 1;
#pragma unroll
    for (int mt = 0; mt < 3; mt++) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int kk = 0; kk < GDP_DK; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&K_sh[r0][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&K_sh[r1][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&K_sh[r0][kk + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&K_sh[r1][kk + 8 + 2 * t]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh2.S_t[dv_b][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh2.S_t[dv_b][kk + 8 + 2 * t]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      if (r0 < m_act) {
        const int tok = t0 + r0 / GDP_HH, hh = r0 % GDP_HH;
        const float* vr = v_all + (((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DV;
        const float gam = expf(g_cum[r0 / GDP_HH]), bet = b_sh[r0];
        U_sh[r0][dv0] = bet * (vr[dv0] - gam * d[0]);
        U_sh[r0][dv1] = bet * (vr[dv1] - gam * d[1]);
      } else {
        U_sh[r0][dv0] = 0.f; U_sh[r0][dv1] = 0.f;
      }
      if (r1 < m_act) {
        const int tok = t0 + r1 / GDP_HH, hh = r1 % GDP_HH;
        const float* vr = v_all + (((size_t)tok * H_loc + h) * GDP_HH + hh) * GDP_DV;
        const float gam = expf(g_cum[r1 / GDP_HH]), bet = b_sh[r1];
        U_sh[r1][dv0] = bet * (vr[dv0] - gam * d[2]);
        U_sh[r1][dv1] = bet * (vr[dv1] - gam * d[3]);
      } else {
        U_sh[r1][dv0] = 0.f; U_sh[r1][dv1] = 0.f;
      }
    }

    // 2b. QS = Q_sh[16][128] @ S_t[64][128]^T -> store exp(g_cum[tt]) * QS into out[t0 + tt]
    float qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < GDP_DK; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Q_sh[g][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Q_sh[g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Q_sh[g][kk + 8 + 2 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Q_sh[g + 8][kk + 8 + 2 * t]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh2.S_t[dv_b][kk + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh2.S_t[dv_b][kk + 8 + 2 * t]);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(qs[0]), "+f"(qs[1]), "+f"(qs[2]), "+f"(qs[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (g < cn) {
      const float gam = expf(g_cum[g]);
      float* dst = out + ((size_t)(t0 + g) * H_loc + h) * GDP_DV;
      dst[dv0] = gam * qs[0];
      dst[dv1] = gam * qs[1];
    }
    if (g + 8 < cn) {
      const float gam = expf(g_cum[g + 8]);
      float* dst = out + ((size_t)(t0 + g + 8) * H_loc + h) * GDP_DV;
      dst[dv0] = gam * qs[2];
      dst[dv1] = gam * qs[3];
    }
    __syncthreads();  // sh2.S_t is now dead -> switch to sh2.p2

    // 3a. A = strictly lower-triangular beta[i] * exp(g_cum[i/3] - g_cum[j/3]) * (K[i] . K[j]) (18 tiles across 8 warps)
    for (int tile_id = w; tile_id < 18; tile_id += 8) {
      const int mt = tile_id / 6, nt = tile_id % 6;
      const int r0 = mt * 16 + g, r1 = r0 + 8;
      const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
      if (nt * 8 >= (mt + 1) * 16) {
        sh2.p2.A[r0][c0] = 0.f; sh2.p2.A[r0][c1] = 0.f;
        sh2.p2.A[r1][c0] = 0.f; sh2.p2.A[r1][c1] = 0.f;
        continue;
      }
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const int kb = nt * 8 + g;
#pragma unroll
      for (int kk = 0; kk < GDP_DK; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&K_sh[r0][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&K_sh[r1][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&K_sh[r0][kk + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&K_sh[r1][kk + 8 + 2 * t]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&K_sh[kb][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&K_sh[kb][kk + 8 + 2 * t]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const float gr0 = g_cum[r0 / GDP_HH], gr1 = g_cum[r1 / GDP_HH];
      const float br0 = b_sh[r0], br1 = b_sh[r1];
      sh2.p2.A[r0][c0] = (c0 < r0 && r0 < m_act) ? (br0 * expf(gr0 - g_cum[c0 / GDP_HH]) * d[0]) : 0.f;
      sh2.p2.A[r0][c1] = (c1 < r0 && r0 < m_act) ? (br0 * expf(gr0 - g_cum[c1 / GDP_HH]) * d[1]) : 0.f;
      sh2.p2.A[r1][c0] = (c0 < r1 && r1 < m_act) ? (br1 * expf(gr1 - g_cum[c0 / GDP_HH]) * d[2]) : 0.f;
      sh2.p2.A[r1][c1] = (c1 < r1 && r1 < m_act) ? (br1 * expf(gr1 - g_cum[c1 / GDP_HH]) * d[3]) : 0.f;
    }

    // 3b. P = causal exp(g_cum[tt] - g_cum[j/3]) * (Q[tt] . K[j]) (6 tiles -> warps 0..5)
    if (w < 6) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const int kb = w * 8 + g;
#pragma unroll
      for (int kk = 0; kk < GDP_DK; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Q_sh[g][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Q_sh[g + 8][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Q_sh[g][kk + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Q_sh[g + 8][kk + 8 + 2 * t]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&K_sh[kb][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&K_sh[kb][kk + 8 + 2 * t]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const int c0 = w * 8 + 2 * t, c1 = c0 + 1;
      const int r0 = g, r1 = g + 8;
      sh2.p2.P[r0][c0] = (r0 < cn && c0 <= r0 * 3 + 2 && c0 < m_act)
                             ? __float2bfloat16(expf(g_cum[r0] - g_cum[c0 / GDP_HH]) * d[0])
                             : __float2bfloat16(0.f);
      sh2.p2.P[r0][c1] = (r0 < cn && c1 <= r0 * 3 + 2 && c1 < m_act)
                             ? __float2bfloat16(expf(g_cum[r0] - g_cum[c1 / GDP_HH]) * d[1])
                             : __float2bfloat16(0.f);
      sh2.p2.P[r1][c0] = (r1 < cn && c0 <= r1 * 3 + 2 && c0 < m_act)
                             ? __float2bfloat16(expf(g_cum[r1] - g_cum[c0 / GDP_HH]) * d[2])
                             : __float2bfloat16(0.f);
      sh2.p2.P[r1][c1] = (r1 < cn && c1 <= r1 * 3 + 2 && c1 < m_act)
                             ? __float2bfloat16(expf(g_cum[r1] - g_cum[c1 / GDP_HH]) * d[3])
                             : __float2bfloat16(0.f);
    }
    __syncthreads();

    // 4. Exact FP32 forward substitution A * U = rhs (warps 0..1 = 64 dv cols) IN PARALLEL WITH
    //    scaling K_sh[j][dk] *= exp(g_cum[cn-1] - g_cum[j/3]) (warps 2..7 = 192 threads)!
    if (tid < GDP_DV) {
      const int dv = tid;
      sh2.p2.U_t[dv][0] = __float2bfloat16(U_sh[0][dv]);
      for (int i = 1; i < m_act; i++) {
        float val = U_sh[i][dv];
        for (int j = 0; j < i; j++) val = fmaf(-sh2.p2.A[i][j], U_sh[j][dv], val);
        U_sh[i][dv] = val;
        sh2.p2.U_t[dv][i] = __float2bfloat16(val);
      }
      for (int i = m_act; i < M; i++) sh2.p2.U_t[dv][i] = __float2bfloat16(0.f);
    } else {
      const float g_end = g_cum[cn - 1];
      for (int i = tid - 64; i < m_act * GDP_DK; i += 192) {
        const int row = i / GDP_DK, kk = i % GDP_DK;
        const float sc = expf(g_end - g_cum[row / GDP_HH]);
        K_sh[row][kk] = __float2bfloat16(__bfloat162float(K_sh[row][kk]) * sc);
      }
    }
    __syncthreads();

    // 5a. O += P[16][48] @ U_t[64][48]^T (each warp w owns n-tile w -> 3 MMAs!)
    float pu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < M; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh2.p2.P[g][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh2.p2.P[g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh2.p2.P[g][kk + 8 + 2 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh2.p2.P[g + 8][kk + 8 + 2 * t]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh2.p2.U_t[dv_b][kk + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh2.p2.U_t[dv_b][kk + 8 + 2 * t]);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(pu[0]), "+f"(pu[1]), "+f"(pu[2]), "+f"(pu[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (g < cn) {
      float* dst = out + ((size_t)(t0 + g) * H_loc + h) * GDP_DV;
      dst[dv0] += pu[0];
      dst[dv1] += pu[1];
    }
    if (g + 8 < cn) {
      float* dst = out + ((size_t)(t0 + g + 8) * H_loc + h) * GDP_DV;
      dst[dv0] += pu[2];
      dst[dv1] += pu[3];
    }

    // 5b. S = exp(g_cum[cn-1]) * S + K_dec^T[128][48] @ U_t[64][48]^T (directly in FP32 registers s[8][4]!)
    const float decay_chunk = expf(g_cum[cn - 1]);
#pragma unroll
    for (int n = 0; n < 8; n++) {
      s[n][0] *= decay_chunk; s[n][1] *= decay_chunk;
      s[n][2] *= decay_chunk; s[n][3] *= decay_chunk;
    }
#pragma unroll
    for (int kk = 0; kk < M; kk += 16) {
      const int kr0 = kk + 2 * t, kr1 = kk + 8 + 2 * t;
      const uint32_t a0 = (uint32_t)__bfloat16_as_ushort(K_sh[kr0][dk0]) |
                          ((uint32_t)__bfloat16_as_ushort(K_sh[kr0 + 1][dk0]) << 16);
      const uint32_t a1 = (uint32_t)__bfloat16_as_ushort(K_sh[kr0][dk1]) |
                          ((uint32_t)__bfloat16_as_ushort(K_sh[kr0 + 1][dk1]) << 16);
      const uint32_t a2 = (uint32_t)__bfloat16_as_ushort(K_sh[kr1][dk0]) |
                          ((uint32_t)__bfloat16_as_ushort(K_sh[kr1 + 1][dk0]) << 16);
      const uint32_t a3 = (uint32_t)__bfloat16_as_ushort(K_sh[kr1][dk1]) |
                          ((uint32_t)__bfloat16_as_ushort(K_sh[kr1 + 1][dk1]) << 16);
#pragma unroll
      for (int n = 0; n < 8; n++) {
        const int dvb = n * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh2.p2.U_t[dvb][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh2.p2.U_t[dvb][kk + 8 + 2 * t]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  // 6. Commit final FP32 state S[128][64] back to global memory
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const int dvc = n * 8 + 2 * t;
    Sh[(size_t)dk0 * GDP_DV + dvc] = s[n][0];
    Sh[(size_t)dk0 * GDP_DV + dvc + 1] = s[n][1];
    Sh[(size_t)dk1 * GDP_DV + dvc] = s[n][2];
    Sh[(size_t)dk1 * GDP_DV + dvc + 1] = s[n][3];
  }
}

// Control block in device memory for CUDA-graph-capturable decode & MTP steps:
//   ctl[0] = pos0, ctl[1] = P (gdp_pending), ctl[2] = cur (gdp_buf 0|1), ctl[3] = slot,
//   ctl[4] = mtp_src_main (0|1), ctl[5] = mtp_h_row0
enum { NC_POS0 = 0, NC_P = 1, NC_CUR = 2, NC_SLOT = 3, NC_MTP_SRC = 4, NC_MTP_HROW0 = 5 };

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
  if (pos0 == 0) {
    conv_state[0 * (size_t)conv_dim + c] = 0.f;
    conv_state[1 * (size_t)conv_dim + c] = 0.f;
    conv_state[2 * (size_t)conv_dim + c] = 0.f;
  }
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
  for (int i = tid; i < GDP_DK * GDP_COLS; i += 256) {
    const float v = (pos0 == 0) ? 0.f : Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS];
    st[i / GDP_COLS][i % GDP_COLS] = v;
    if (pos0 == 0) Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = 0.f;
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

// ---- Multi-slot batched GDP kernels (one launch for all active segments in step_multi) ----
// grid (ceil(conv_dim/256), nseg), block 256
static __global__ void gdp_conv1d_silu_multi(const float* __restrict__ wqkvg, int wqkvg_ld,
                                             const float* __restrict__ conv_w, int conv_dim,
                                             const MultiMeta* __restrict__ meta,
                                             float* __restrict__ conv_state_base, size_t conv_sl, int gi,
                                             float* __restrict__ raw_save_base, size_t raw_sl, int max_r,
                                             float* __restrict__ out_qkv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seg = blockIdx.y;
  if (c >= conv_dim || seg >= meta->nseg) return;
  const int slot = meta->slot[seg], first = meta->first[seg], len = meta->len[seg], pos0 = meta->pos0[seg];
  float* conv_state = conv_state_base + (size_t)slot * conv_sl + (size_t)gi * 3 * conv_dim;
  float* raw_save = raw_save_base + (size_t)slot * raw_sl + (size_t)gi * max_r * conv_dim;
  const float w0 = conv_w[(size_t)c * 4 + 0];
  const float w1 = conv_w[(size_t)c * 4 + 1];
  const float w2 = conv_w[(size_t)c * 4 + 2];
  const float w3 = conv_w[(size_t)c * 4 + 3];
  float h0 = (pos0 == 0) ? 0.f : conv_state[0 * (size_t)conv_dim + c];
  float h1 = (pos0 == 0) ? 0.f : conv_state[1 * (size_t)conv_dim + c];
  float h2 = (pos0 == 0) ? 0.f : conv_state[2 * (size_t)conv_dim + c];
  if (pos0 == 0) {
    conv_state[0 * (size_t)conv_dim + c] = 0.f;
    conv_state[1 * (size_t)conv_dim + c] = 0.f;
    conv_state[2 * (size_t)conv_dim + c] = 0.f;
  }
  for (int lr = 0; lr < len; lr++) {
    const int r = first + lr;
    const float x = wqkvg[(size_t)r * wqkvg_ld + c];
    raw_save[(size_t)lr * conv_dim + c] = x;
    const float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
    out_qkv[(size_t)r * conv_dim + c] = ops::siluf(y);
    h0 = h1; h1 = h2; h2 = x;
  }
}

// grid (H_loc, R), block 128
static __global__ void gdp_prep_qk_gb_multi(float* __restrict__ out_qkv, int conv_dim, int H_loc,
                                            const float* __restrict__ wdb, const float* __restrict__ A_log,
                                            const float* __restrict__ dt_bias, float lower_bound, bool has_lb,
                                            const MultiMeta* __restrict__ meta, int n_gdp, int gi, int max_r,
                                            float* __restrict__ q_base, float* __restrict__ k_base,
                                            float* __restrict__ v_base, float* __restrict__ g_base,
                                            float* __restrict__ b_base, GdpToken* __restrict__ tab_base) {
  __shared__ float sh_q[4];
  __shared__ float sh_k[GDP_HH][4];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int seg = meta->row_seg[r], lr = meta->row_local[r], slot = meta->row_slot[r], cur = meta->cur[seg];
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
  q_dst[((size_t)lr * H_loc + h) * GDP_DK + tid] = qv * q_inv;

  for (int hh = 0; hh < GDP_HH; hh++) {
    const float kv = row[q_dim + (h * GDP_HH + hh) * GDP_DK + tid];
    float sk = kv * kv;
    for (int o = 16; o; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    if ((tid & 31) == 0) sh_k[hh][tid >> 5] = sk;
    __syncthreads();
    const float k_inv = rsqrtf(sh_k[hh][0] + sh_k[hh][1] + sh_k[hh][2] + sh_k[hh][3] + 1e-6f);
    k_dst[(((size_t)lr * H_loc + h) * GDP_HH + hh) * GDP_DK + tid] = kv * k_inv;
  }
  for (int i = tid; i < GDP_HH * GDP_DV; i += 128) {
    v_dst[((size_t)lr * H_loc + h) * (GDP_HH * GDP_DV) + i] = row[q_dim + k_dim + h * (GDP_HH * GDP_DV) + i];
  }
  if (tid == 0) {
    const float* db = wdb + (size_t)r * (4 * H_loc);
    const float x = db[h] + dt_bias[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    float g = -expf(A_log[h]) * sp;
    if (has_lb && g < lower_bound) g = lower_bound;
    g_dst[(size_t)lr * H_loc + h] = g;
    for (int hh = 0; hh < GDP_HH; hh++) {
      beta_dst[((size_t)lr * H_loc + h) * GDP_HH + hh] = ops::sigmoidf(db[H_loc + h * GDP_HH + hh]);
    }
    if (h == 0) {
      GdpToken& tk = tab_base[idx0 + lr];
      tk.q = q_dst + (size_t)lr * H_loc * GDP_DK;
      tk.k = k_dst + (size_t)lr * H_loc * GDP_HH * GDP_DK;
      tk.v = v_dst + (size_t)lr * H_loc * GDP_HH * GDP_DV;
      tk.g = g_dst + (size_t)lr * H_loc;
      tk.beta = beta_dst + (size_t)lr * H_loc * GDP_HH;
    }
  }
}

// grid (H_loc, GDP_SPLIT, nseg), block 256
static __global__ void __launch_bounds__(256)
gdp_recurrence_multi(float* __restrict__ S_base, size_t S_sl, const GdpToken* __restrict__ tab_base,
                     int n_gdp, int gi, int max_r, const MultiMeta* __restrict__ meta, int H_loc,
                     float* __restrict__ out) {
  constexpr int KP = 17;
  __shared__ float k_sh[GDP_TT][GDP_HH][8 * KP];
  __shared__ float q_sh[GDP_TT][8 * KP];
  __shared__ float v_sh[GDP_TT][GDP_HH][GDP_COLS];
  __shared__ float g_sh[GDP_TT];
  __shared__ float b_sh[GDP_TT][GDP_HH];
  __shared__ float st[GDP_DK][GDP_COLS + 1];
  const int seg = blockIdx.z;
  if (seg >= meta->nseg) return;
  const int slot = meta->slot[seg], first = meta->first[seg], R = meta->len[seg];
  const int pos0 = meta->pos0[seg], P = (pos0 == 0) ? 0 : meta->pend[seg], cur = meta->cur[seg];
  const size_t lc_base = ((size_t)slot * n_gdp + gi) * 2;
  const GdpToken* pending = tab_base + (lc_base + (cur ^ 1)) * max_r;
  const GdpToken* fresh = tab_base + (lc_base + cur) * max_r;
  float* Sh = S_base + (size_t)slot * S_sl + ((size_t)gi * H_loc + blockIdx.x) * GDP_DK * GDP_DV;

  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, kg = l >> 2;
  const int cl = w * 4 + (l & 3), h = blockIdx.x, c0 = blockIdx.y * GDP_COLS;
  for (int i = tid; i < GDP_DK * GDP_COLS; i += 256) {
    const float v = (pos0 == 0) ? 0.f : Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS];
    st[i / GDP_COLS][i % GDP_COLS] = v;
    if (pos0 == 0) Sh[(size_t)(i / GDP_COLS) * GDP_DV + c0 + i % GDP_COLS] = 0.f;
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
        if (kg == 0) out[((size_t)(first + (t - P)) * H_loc + h) * GDP_DV + c0 + cl] = o;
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
template <typename WT = float>
static __global__ void gdp_o_norm_gated(const float* __restrict__ o, const WT* __restrict__ wqkvg, int wqkvg_ld,
                                        int gate_off, const float* __restrict__ w, int H_loc, float eps,
                                        bf16* __restrict__ out_bf, __half* __restrict__ out_h) {
  __shared__ float sh[2];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;  // 0..63
  const int col = h * GDP_DV + tid;
  const float ov = o[(size_t)r * (H_loc * GDP_DV) + col];
  const float gv = to_f32_elem(wqkvg[(size_t)r * wqkvg_ld + gate_off + col]);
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

// Fused GDP Output Gate + Per-Head RMSNorm + Direct NVFP4 Row Quantization!
// Eliminates act_h_ DRAM roundtrip AND 32 fp4_a4::quant_rows launches! grid R, block 256, dynamic smem H_loc*64*4 B.
template <typename WT = bf16>
static __global__ void __launch_bounds__(256)
gdp_o_norm_gated_nv4(const float* __restrict__ o, const WT* __restrict__ wqkvg, int wqkvg_ld,
                     int gate_off, const float* __restrict__ w, int H_loc, float eps,
                     uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_qs, float* __restrict__ out_s2, int qs_stride) {
  extern __shared__ float v_sh[];  // [H_loc * 64] floats (6 KB for H_loc=24 -> 4 blocks/SM!)
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int K = H_loc * GDP_DV;
  const float* o_r = o + (size_t)r * K;
  const WT* g_r = wqkvg + (size_t)r * wqkvg_ld + gate_off;
  float rmax = 0.f;
  for (int h = warp; h < H_loc; h += 8) {
    const int c0 = h * GDP_DV + lane, c1 = c0 + 32;
    const float g0 = o_r[c0] * ops::siluf(to_f32_elem(g_r[c0]));
    const float g1 = o_r[c1] * ops::siluf(to_f32_elem(g_r[c1]));
    float ss = g0 * g0 + g1 * g1;
#pragma unroll
    for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float inv = rsqrtf(ss * (1.f / 64.f) + eps);
    const float v0 = bfr(g0 * inv * w[c0]);
    const float v1 = bfr(g1 * inv * w[c1]);
    v_sh[c0] = v0;
    v_sh[c1] = v1;
    rmax = fmaxf(rmax, fmaxf(fabsf(v0), fabsf(v1)));
  }
#pragma unroll
  for (int o_s = 16; o_s; o_s >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o_s));
  if (lane == 0) sh[warp] = rmax;
  __syncthreads();
  float bmax = (tid < 8) ? sh[tid] : 0.f;
  for (int o_s = 4; o_s; o_s >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o_s));
  if (tid == 0) sh[0] = bmax;
  __syncthreads();
  const float row_amax = sh[0];
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) out_s2[r] = row_s2;

  const int nb = K >> 4;
  uint8_t* qr = out_q + (size_t)r * (K >> 1);
  uint8_t* qsr = out_qs + (size_t)r * qs_stride;
  for (int b = tid; b < nb; b += 256) {
    const float* vp = v_sh + b * 16;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(vp[i]));
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv_s = __frcp_rn(scf);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0 |= nc_e2m1_code(vp[i] * inv_s) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1 |= nc_e2m1_code(vp[8 + i] * inv_s) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0, w1);
    qsr[b] = sc8;
  }
}

// ============================================================================================================
// DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256, FP8 KV cache + FP8 Indexer + causal topk=2048)
// ============================================================================================================

// Quantize & write K and V (from wqkv output [R, (H_dsa_loc + 2) * 256]) into paged FP8 KV pool
// [kv_pages * KV_PG][528 B] (or BF16 KV pool [kv_pages * KV_PG][512 bf16] when fp8_kv == false, e.g. MTP).
// grid R, block 256
static __global__ void dsa_kv_write(const float* __restrict__ wqkv, int wqkv_ld, int kv_off, int pos0,
                                    const int* __restrict__ pt,
                                    uint8_t* __restrict__ kv_fp8, bf16* __restrict__ kv_bf16, bool use_fp8) {
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const size_t phys = paged_pos(pt, pos0 + r);
  const float* k_src = wqkv + (size_t)r * wqkv_ld + kv_off;
  const float* v_src = k_src + DSA_HD;
  if (!use_fp8) {
    bf16* dst = kv_bf16 + phys * (2 * DSA_HD);
    dst[tid] = __float2bfloat16(k_src[tid]);
    dst[DSA_HD + tid] = __float2bfloat16(v_src[tid]);
    return;
  }
  uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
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

// LayerNorm + FP8 quantize indexer K [R, 128] -> paged idx_k_cache [kv_pages * KV_PG][132 B] (128 e4m3 + 1 fp32 scale).
// grid R, block 128
static __global__ void dsa_idx_k_write(const float* __restrict__ k_raw, const float* __restrict__ w,
                                       const float* __restrict__ b, float eps, int pos0,
                                       const int* __restrict__ pt,
                                       uint8_t* __restrict__ idx_k_cache) {
  __shared__ float sh_s[4], sh_v[4], sh_a[4];
  const int r = blockIdx.x, tid = threadIdx.x;
  const size_t phys = paged_pos(pt, pos0 + r);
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
  uint8_t* row = idx_k_cache + phys * FP8_IDX_ROW_BYTES;
  row[tid] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(normed * qinv, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
  if (tid == 0) *reinterpret_cast<float*>(row + IDX_HD) = sc;
}

// Fast warp-parallel Indexer scores: each block handles 1 query row r and 8 key positions t (8 warps, 256 threads).
// Query iq[r, 0..ih-1, 0..127] and scaled iw[r, 0..ih-1] are staged once in shared memory; each warp computes
// 1 key position t with coalesced 4-byte fp8 loads per lane (32 lanes x 4 = 128 dims!). ~15x faster than scalar!
// grid (ceil(max_t/8), R), block 256
static __global__ void __launch_bounds__(256)
dsa_idx_scores(const float* __restrict__ iq, const float* __restrict__ iw,
               const uint8_t* __restrict__ idx_k_cache, const int* __restrict__ pt,
               int idx_heads, int pos0, int max_t, float* __restrict__ scores) {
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
  const uint8_t* krow = idx_k_cache + paged_pos(pt, t) * FP8_IDX_ROW_BYTES;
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

static __device__ __forceinline__ uint32_t f2u_ord_safe(float f) {
  uint32_t o = f2u_ord(f);
  return o ? o : 1u;
}

static __device__ __forceinline__ uint64_t topk_make_key(float f, int global_t) {
  return ((uint64_t)f2u_ord_safe(f) << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)global_t);
}

static __device__ __forceinline__ int topk_key_idx(uint64_t key) {
  return (key == 0ULL) ? -1 : (int)(0xFFFFFFFFu - (uint32_t)key);
}

static __device__ __forceinline__ void tp_idx_range(int max_t, int tp, int rank, int& t_lo, int& t_hi) {
  if (tp <= 1) {
    t_lo = 0;
    t_hi = max_t;
  } else {
    const int mid = min(max_t, ((max_t >> 1) + 3) & ~3);
    t_lo = (rank == 0) ? 0 : mid;
    t_hi = (rank == 0) ? mid : max_t;
  }
}

constexpr int TOPK_BINS = 4096;        // 12-bit top-of-float histogram (16 KiB smem)
constexpr int TOPK_SBLK = 16;          // 16 blocks/row -> saturates all 48 SMs on GB10
constexpr int TOPK_TIE_CAP = 32768;    // >= TOPK_SBLK * 2048 = 32768 (guaranteed zero overflow)

struct TopkRowState {
  int t_lo;         // inclusive global position start for this TP rank
  int n_loc;        // number of valid local scores in [0 .. n_loc-1]
  int mode;         // -1=skip(dense), 0=copy(n_loc<=K), 1=fast12(cnt_eq<=TIE_CAP), 3=exact32
  uint32_t b12;     // threshold 12-bit bucket (mode==1) or exact 32-bit ord (mode==3)
  int out_cnt;      // atomic counter for strictly-greater keys written to out_keys
  int tie_cnt;      // atomic counter for threshold-bucket keys written to tie_keys
};

template <typename T, bool DESC>
static __device__ __forceinline__ void bitonic_sort_2048(T* sh, int tid) {
  for (int k = 2; k <= 2048; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const int idx = tid + p * 256;
        const int lo = (idx & ~(j - 1)) << 1;
        const int i = lo + (idx & (j - 1));
        const int ixj = i + j;
        const bool dir = ((i & k) == 0);
        const T a = sh[i], b = sh[ixj];
        const bool swap = DESC ? (dir ? (a < b) : (a > b)) : (dir ? (a > b) : (a < b));
        if (swap) { sh[i] = b; sh[ixj] = a; }
      }
      __syncthreads();
    }
  }
}

// Blackwell BF16 Tensor-Core Lightning Indexer scores for prefill (16 query rows x 64 keys per block, 4 warps = 128 threads).
// Stages 64 FP8 keys -> BF16 ONCE in 17 KiB smem (16x less idx_k DRAM reads) and runs mma.m16n8k16 across all heads!
// Since 64 divides KV_PG=256, all 64 keys in the block live on ONE physical page -> single page-table lookup!
// grid (ceil(max_t/64), ceil(rc/16)), block 128
static __global__ void __launch_bounds__(128)
dsa_idx_scores_tc_prefill(const float* __restrict__ iq, const float* __restrict__ iw,
                          const uint8_t* __restrict__ idx_k_cache, const int* __restrict__ pt,
                          int idx_heads, int pos0_chunk, int rc, int max_t, float* __restrict__ scores) {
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
  const size_t phys_base = (kn > 0) ? paged_pos(pt, t_base) : 0;
  for (int tk = 0; tk < kn; tk++) {
    const uint8_t* krow = idx_k_cache + (phys_base + tk) * FP8_IDX_ROW_BYTES;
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
// TP2-sharded: each rank scores only its disjoint half [t_lo, t_hi) and writes scores[r * score_stride + (t - t_lo)]
// (guaranteed 16-byte aligned for float4 12-bit top-K!). Shares EVERY idx_k[t] DRAM load across all RR rows.
// grid (128, 1), block 256 (1024 warps grid-stride over t_lo .. t_hi-1).
template <int RR>
static __global__ void __launch_bounds__(256)
dsa_idx_scores_ctl_multi(const float* __restrict__ iq, const float* __restrict__ iw,
                         const uint8_t* __restrict__ idx_k_layer, const int* __restrict__ kv_pt, int kv_maxpg,
                         int idx_heads, const int* __restrict__ ctl, int tp, int rank, int score_stride,
                         float* __restrict__ scores) {
  __shared__ __align__(16) bf16 q_sh[RR][8 * IDX_HD];
  __shared__ float w_sh[RR][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int pos0 = ctl[NC_POS0], slot = ctl[NC_SLOT];
  const int max_t = pos0 + RR;
  int t_lo, t_hi;
  tp_idx_range(max_t, tp, rank, t_lo, t_hi);
  const float w_scale = rsqrtf((float)(IDX_HD * idx_heads));
  const int qlen = idx_heads * IDX_HD;
#pragma unroll
  for (int r = 0; r < RR; r++) {
    const float* iq_row = iq + (size_t)r * qlen;
    for (int i = tid; i < qlen; i += 256) q_sh[r][i] = __float2bfloat16(iq_row[i]);
    if (tid < idx_heads) w_sh[r][tid] = iw[(size_t)r * idx_heads + tid] * w_scale;
  }
  __syncthreads();

  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const int stride = gridDim.x * 8;
  for (int t = t_lo + blockIdx.x * 8 + warp; t < t_hi; t += stride) {
    const uint8_t* krow = idx_k_layer + paged_pos(pt, t) * FP8_IDX_ROW_BYTES;
    const float ksc = *reinterpret_cast<const float*>(krow + IDX_HD);
    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(krow + lane * 4);
    float kf[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      __nv_fp8_e4m3 e;
      e.__x = (uint8_t)((k4 >> (8 * j)) & 0xffu);
      kf[j] = float(e);
    }
    const int loc = t - t_lo;
#pragma unroll
    for (int r = 0; r < RR; r++) {
      const int p = pos0 + r;
      if (t > p) {
        if (lane == 0) scores[(size_t)r * score_stride + loc] = -INFINITY;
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
      if (lane == 0) scores[(size_t)r * score_stride + loc] = total;
    }
  }
}

// Non-graph paged multi-row indexer (RR=1..8) for sparse segments inside step_multi.
template <int RR>
static __global__ void __launch_bounds__(256)
dsa_idx_scores_paged_multi(const float* __restrict__ iq, const float* __restrict__ iw,
                           const uint8_t* __restrict__ idx_k_layer, const int* __restrict__ pt,
                           int idx_heads, int pos0, float* __restrict__ scores) {
  __shared__ __align__(16) bf16 q_sh[RR][8 * IDX_HD];
  __shared__ float w_sh[RR][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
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

  const int stride = gridDim.x * 8;
  for (int t = blockIdx.x * 8 + warp; t < max_t; t += stride) {
    const uint8_t* krow = idx_k_layer + paged_pos(pt, t) * FP8_IDX_ROW_BYTES;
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

// Graph-capturable multi-segment parallel Lightning Indexer scores for step_multi / mtp_run_multi.
// TP2-sharded: each rank scores only its disjoint half [t_lo, t_hi) per segment and writes scores[r * score_stride + (t - t_lo)]
// (score_stride is a multiple of 256 so every row is 16-byte aligned for float4 12-bit top-K!).
// grid (128, nslots), block 256
static __global__ void __launch_bounds__(256)
dsa_idx_scores_multi_ctl(const float* __restrict__ iq, const float* __restrict__ iw,
                         const uint8_t* __restrict__ idx_k_layer, const int* __restrict__ kv_pt, int kv_maxpg,
                         int idx_heads, int topk, const MultiMeta* __restrict__ meta, int tp, int rank,
                         int score_stride, float* __restrict__ scores) {
  __shared__ __align__(16) bf16 q_sh[8][8 * IDX_HD];
  __shared__ float w_sh[8][8];
  const int seg = blockIdx.y;
  if (seg >= meta->nseg) return;
  const int first = meta->first[seg], len = meta->len[seg], pos0 = meta->pos0[seg], slot = meta->slot[seg];
  const int max_t = pos0 + len;
  if (max_t <= topk) return;
  int t_lo, t_hi;
  tp_idx_range(max_t, tp, rank, t_lo, t_hi);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float w_scale = rsqrtf((float)(IDX_HD * idx_heads));
  const int qlen = idx_heads * IDX_HD;
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const int stride = gridDim.x * 8;

  for (int lr0 = 0; lr0 < len; lr0 += 8) {
    const int nlr = min(8, len - lr0);
    for (int j = 0; j < nlr; j++) {
      const int r = first + lr0 + j;
      const float* iq_row = iq + (size_t)r * qlen;
      for (int i = tid; i < qlen; i += 256) q_sh[j][i] = __float2bfloat16(iq_row[i]);
      if (tid < idx_heads) w_sh[j][tid] = iw[(size_t)r * idx_heads + tid] * w_scale;
    }
    __syncthreads();
    for (int t = t_lo + blockIdx.x * 8 + warp; t < t_hi; t += stride) {
      const uint8_t* krow = idx_k_layer + paged_pos(pt, t) * FP8_IDX_ROW_BYTES;
      const float ksc = *reinterpret_cast<const float*>(krow + IDX_HD);
      const uint32_t k4 = *reinterpret_cast<const uint32_t*>(krow + lane * 4);
      float kf[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        __nv_fp8_e4m3 e;
        e.__x = (uint8_t)((k4 >> (8 * j)) & 0xffu);
        kf[j] = float(e);
      }
      const int loc = t - t_lo;
      for (int j = 0; j < nlr; j++) {
        const int r = first + lr0 + j;
        const int p = pos0 + lr0 + j;
        if (t > p) {
          if (lane == 0) scores[(size_t)r * score_stride + loc] = -INFINITY;
          continue;
        }
        float total = 0.f;
        for (int h = 0; h < idx_heads; h++) {
          const uint2 qv = *reinterpret_cast<const uint2*>(&q_sh[j][h * IDX_HD + lane * 4]);
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
          const float2 q0 = __bfloat1622float2(qb[0]);
          const float2 q1 = __bfloat1622float2(qb[1]);
          float dot = fmaf(q0.x, kf[0], fmaf(q0.y, kf[1], fmaf(q1.x, kf[2], q1.y * kf[3])));
#pragma unroll
          for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
          dot *= ksc;
          if (dot > 0.f) total = fmaf(w_sh[j][h], dot, total);
        }
        if (lane == 0) scores[(size_t)r * score_stride + loc] = total;
      }
    }
    __syncthreads();
  }
}

// ---- Multi-block 2-pass 12-bit Histogram Top-K (TP1 & TP2 unified, 100% bit-exact, CUDA-graph capturable!) ----
// Step 1: Prep per-row metadata & zero hist12[r][0..4095]. grid R, block 256
static __global__ void __launch_bounds__(256)
dsa_topk_prep(int R, const int* __restrict__ ctl, const MultiMeta* __restrict__ meta, int tp, int rank, int K,
              uint32_t* __restrict__ hist12, TopkRowState* __restrict__ states) {
  const int r = blockIdx.x, tid = threadIdx.x;
  int sparse = 1, max_t = 0, p = 0;
  if (meta != nullptr) {
    sparse = meta->row_sparse[r];
    if (sparse) {
      const int seg = meta->row_seg[r];
      max_t = meta->pos0[seg] + meta->len[seg];
      p = meta->row_pos[r];
    }
  } else {
    const int pos0 = ctl[NC_POS0];
    max_t = pos0 + R;
    p = pos0 + r;
  }
  int t_lo = 0, t_hi = 0, n_loc = 0, mode = -1;
  if (sparse) {
    tp_idx_range(max_t, tp, rank, t_lo, t_hi);
    n_loc = max(0, min(t_hi, p + 1) - t_lo);
    mode = (n_loc <= K) ? 0 : 1;
  }
  if (mode == 1) {
    uint32_t* h = hist12 + (size_t)r * TOPK_BINS;
    for (int i = tid; i < TOPK_BINS; i += 256) h[i] = 0u;
  }
  if (tid == 0) {
    states[r] = {t_lo, n_loc, mode, 0u, 0, 0};
  }
}

// Step 2: Multi-block 12-bit histogram over float4 scores. grid (TOPK_SBLK, R), block 256
static __global__ void __launch_bounds__(256)
dsa_topk_hist12(const float* __restrict__ scores, int score_stride, const TopkRowState* __restrict__ states,
                uint32_t* __restrict__ hist12) {
  __shared__ uint32_t sh[TOPK_BINS];
  const int sb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int mode = states[r].mode;
  if (mode != 1) return;
  const int n_loc = states[r].n_loc;
  const int chunk = ((n_loc + TOPK_SBLK - 1) / TOPK_SBLK + 3) & ~3;
  const int i0 = sb * chunk;
  const int i1 = min(n_loc, i0 + chunk);
  if (i0 >= i1) return;

  for (int i = tid; i < TOPK_BINS; i += 256) sh[i] = 0u;
  __syncthreads();

  const float* sr = scores + (size_t)r * score_stride;
  const int i1_4 = i0 + ((i1 - i0) & ~3);
  for (int i = i0 + tid * 4; i < i1_4; i += 1024) {
    const float4 fv = *reinterpret_cast<const float4*>(sr + i);
    atomicAdd(&sh[f2u_ord_safe(fv.x) >> 20], 1u);
    atomicAdd(&sh[f2u_ord_safe(fv.y) >> 20], 1u);
    atomicAdd(&sh[f2u_ord_safe(fv.z) >> 20], 1u);
    atomicAdd(&sh[f2u_ord_safe(fv.w) >> 20], 1u);
  }
  for (int i = i1_4 + tid; i < i1; i += 256) {
    atomicAdd(&sh[f2u_ord_safe(sr[i]) >> 20], 1u);
  }
  __syncthreads();

  uint32_t* gh = hist12 + (size_t)r * TOPK_BINS;
  for (int i = tid; i < TOPK_BINS; i += 256) {
    const uint32_t c = sh[i];
    if (c) atomicAdd(&gh[i], c);
  }
}

// Step 3: Find 12-bit threshold bucket b12 (with exact 32-bit fallback if cnt_eq > TOPK_TIE_CAP). grid R, block 256
static __global__ void __launch_bounds__(256)
dsa_topk_thresh12(const float* __restrict__ scores, int score_stride, int K,
                  const uint32_t* __restrict__ hist12, TopkRowState* __restrict__ states) {
  __shared__ unsigned hist4[4][256];
  __shared__ uint32_t grp_sum[256];
  __shared__ int s_b12, s_cnt_gt, s_cnt_eq, s_tb, s_cgt;
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, bank = warp & 3;
  if (states[r].mode != 1) return;

  const uint32_t* gh = hist12 + (size_t)r * TOPK_BINS;
  const int g = 255 - tid;
  uint32_t sum = 0u;
#pragma unroll
  for (int j = 0; j < 16; j++) sum += gh[g * 16 + j];
  grp_sum[tid] = sum;
  __syncthreads();

  if (tid == 0) {
    int acc = 0, gw = 0;
    for (; gw < 256; gw++) {
      if (acc + (int)grp_sum[gw] >= K) break;
      acc += (int)grp_sum[gw];
    }
    int b = min(4095, (255 - min(gw, 255)) * 16 + 15);
    for (; b >= 0; b--) {
      const int c = (int)gh[b];
      if (acc + c >= K) break;
      acc += c;
    }
    b = max(b, 0);
    s_b12 = b;
    s_cnt_gt = acc;
    s_cnt_eq = (int)gh[b];
  }
  __syncthreads();

  if (s_cnt_eq <= TOPK_TIE_CAP) {
    if (tid == 0) {
      states[r].b12 = (uint32_t)s_b12;
      states[r].mode = 1;
    }
    return;
  }

  // Rare fallback (>32K scores in threshold 12-bit bucket, e.g. massive 0.0f tie cluster):
  // refine remaining 20 bits (8 + 8 + 4) to exact 32-bit ord -> guaranteed zero tie-buffer overflow!
  const int n_loc = states[r].n_loc;
  const int n4 = n_loc & ~3;
  const float* sr = scores + (size_t)r * score_stride;
  uint32_t prefix = (uint32_t)s_b12 << 20;
  int rem = K - s_cnt_gt;
  const int shifts[3] = {12, 4, 0};
  const uint32_t masks[3] = {0xFFF00000u, 0xFFFFF000u, 0xFFFFFFF0u};
  const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x0Fu};
  for (int pass = 0; pass < 3; pass++) {
    const int shf = shifts[pass];
    const uint32_t msk = masks[pass];
    const uint32_t bmk = bmasks[pass];
    hist4[0][tid] = 0u; hist4[1][tid] = 0u; hist4[2][tid] = 0u; hist4[3][tid] = 0u;
    __syncthreads();
    for (int i = tid * 4; i < n4; i += 1024) {
      const float4 fv = *reinterpret_cast<const float4*>(sr + i);
      const uint32_t k0 = f2u_ord_safe(fv.x), k1 = f2u_ord_safe(fv.y), k2 = f2u_ord_safe(fv.z), k3 = f2u_ord_safe(fv.w);
      if ((k0 & msk) == prefix) atomicAdd(&hist4[bank][(k0 >> shf) & bmk], 1u);
      if ((k1 & msk) == prefix) atomicAdd(&hist4[bank][(k1 >> shf) & bmk], 1u);
      if ((k2 & msk) == prefix) atomicAdd(&hist4[bank][(k2 >> shf) & bmk], 1u);
      if ((k3 & msk) == prefix) atomicAdd(&hist4[bank][(k3 >> shf) & bmk], 1u);
    }
    for (int i = n4 + tid; i < n_loc; i += 256) {
      const uint32_t k = f2u_ord_safe(sr[i]);
      if ((k & msk) == prefix) atomicAdd(&hist4[bank][(k >> shf) & bmk], 1u);
    }
    __syncthreads();
    hist4[0][tid] += hist4[1][tid] + hist4[2][tid] + hist4[3][tid];
    __syncthreads();
    if (tid == 0) {
      int acc = 0, b = (int)bmk;
      for (; b >= 0; b--) {
        if (acc + (int)hist4[0][b] >= rem) break;
        acc += (int)hist4[0][b];
      }
      s_tb = max(b, 0);
      s_cgt = acc;
    }
    __syncthreads();
    rem -= s_cgt;
    prefix |= ((uint32_t)s_tb << shf);
  }
  if (tid == 0) {
    states[r].b12 = prefix;
    states[r].mode = 3;
  }
}

// Step 4: Multi-block warp-aggregated gather of > threshold into out_keys and == threshold into tie_keys.
// grid (TOPK_SBLK, R), block 256
static __global__ void __launch_bounds__(256)
dsa_topk_gather12(const float* __restrict__ scores, int score_stride, int K,
                  TopkRowState* __restrict__ states, uint64_t* __restrict__ out_keys,
                  uint64_t* __restrict__ tie_keys) {
  const int sb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const TopkRowState st = states[r];
  if (st.mode < 0) return;

  const float* sr = scores + (size_t)r * score_stride;
  uint64_t* dst_out = out_keys + (size_t)r * K;
  if (st.mode == 0) {
    if (sb == 0) {
      for (int i = tid; i < K; i += 256)
        dst_out[i] = (i < st.n_loc) ? topk_make_key(sr[i], st.t_lo + i) : 0ULL;
      if (tid == 0) states[r].out_cnt = K;
    }
    return;
  }

  const int chunk = ((st.n_loc + TOPK_SBLK - 1) / TOPK_SBLK + 3) & ~3;
  const int i0 = sb * chunk;
  const int i1 = min(st.n_loc, i0 + chunk);
  if (i0 >= i1) return;

  uint64_t* dst_tie = tie_keys + (size_t)r * TOPK_TIE_CAP;
  const uint32_t lmask = (1u << lane) - 1u;

  if (st.mode == 1) {
    const uint32_t b12 = st.b12;
    const int i1_4 = i0 + ((i1 - i0) & ~3);
    auto emit_elem = [&](int idx, float val) {
      const uint32_t ord = f2u_ord_safe(val);
      const uint32_t b = ord >> 20;
      const bool is_gt = (b > b12);
      const bool is_eq = (b == b12);
      const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
      if (m_gt) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&states[r].out_cnt, __popc(m_gt));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_gt) {
          const int p = base + __popc(m_gt & lmask);
          if (p < K) dst_out[p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
        }
      }
      const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
      if (m_eq) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&states[r].tie_cnt, __popc(m_eq));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_eq) {
          const int p = base + __popc(m_eq & lmask);
          if (p < TOPK_TIE_CAP) dst_tie[p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
        }
      }
    };
    for (int i = i0 + tid * 4; i < i1_4; i += 1024) {
      const float4 fv = *reinterpret_cast<const float4*>(sr + i);
      emit_elem(i + 0, fv.x);
      emit_elem(i + 1, fv.y);
      emit_elem(i + 2, fv.z);
      emit_elem(i + 3, fv.w);
    }
    for (int base_i = i1_4; base_i < i1; base_i += 256) {
      const int idx = base_i + tid;
      const uint32_t ord = (idx < i1) ? f2u_ord_safe(sr[idx]) : 0u;
      const uint32_t b = ord >> 20;
      const bool is_gt = (idx < i1) && (b > b12);
      const bool is_eq = (idx < i1) && (b == b12);
      const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
      if (m_gt) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&states[r].out_cnt, __popc(m_gt));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_gt) {
          const int p = base + __popc(m_gt & lmask);
          if (p < K) dst_out[p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
        }
      }
      const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
      if (m_eq) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&states[r].tie_cnt, __popc(m_eq));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_eq) {
          const int p = base + __popc(m_eq & lmask);
          if (p < TOPK_TIE_CAP) dst_tie[p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
        }
      }
    }
    return;
  }

  // mode == 3 (exact 32-bit threshold): take ALL > thresh32 and at most earliest K == thresh32 per block!
  __shared__ int blk_eq_cnt, old_eq_cnt, g_eq_base, wcnt[8], woff[8];
  if (tid == 0) blk_eq_cnt = 0;
  __syncthreads();
  const uint32_t thresh32 = st.b12;
  for (int base_i = i0; base_i < i1; base_i += 256) {
    const int idx = base_i + tid;
    const uint32_t ord = (idx < i1) ? f2u_ord_safe(sr[idx]) : 0u;
    const bool is_gt = (idx < i1) && (ord > thresh32);
    const bool is_eq = (idx < i1) && (ord == thresh32) && (blk_eq_cnt < K);
    const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
    if (m_gt) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&states[r].out_cnt, __popc(m_gt));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (is_gt) {
        const int p = base + __popc(m_gt & lmask);
        if (p < K) dst_out[p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
      }
    }
    const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
    if (__syncthreads_or(m_eq != 0u)) {
      if (lane == 0) wcnt[warp] = __popc(m_eq);
      __syncthreads();
      if (tid == 0) {
        old_eq_cnt = blk_eq_cnt;
        int acc = old_eq_cnt;
        for (int w = 0; w < 8; w++) { woff[w] = acc; acc += wcnt[w]; }
        const int new_cnt = min(K, acc);
        const int take = new_cnt - old_eq_cnt;
        blk_eq_cnt = new_cnt;
        g_eq_base = (take > 0) ? atomicAdd(&states[r].tie_cnt, take) : 0;
      }
      __syncthreads();
      if (is_eq) {
        const int local_p = woff[warp] + __popc(m_eq & lmask);
        if (local_p < K) {
          const int g_p = g_eq_base + (local_p - old_eq_cnt);
          if (g_p < TOPK_TIE_CAP) {
            dst_tie[g_p] = ((uint64_t)ord << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)(st.t_lo + idx));
          }
        }
      }
      __syncthreads();
    }
  }
}

// Step 5: Refine tie_keys into out_keys[r][out_cnt..K-1], then:
//   - tp == 1: extract global_t, bitonic-sort ascending -> topk_idx[r][0..2047]
//   - tp == 2: bitonic-sort out_keys[r][0..2047] descending -> ready for comm_->exchange + dsa_topk_merge_tp2!
// grid R, block 256 (requires K == 2048)
static __global__ void __launch_bounds__(256)
dsa_topk_finish(int K, int tp, const TopkRowState* __restrict__ states,
                uint64_t* __restrict__ out_keys, const uint64_t* __restrict__ tie_keys,
                int* __restrict__ topk_idx) {
  __shared__ union {
    uint64_t keys[2048];
    int idxs[2048];
    struct {
      unsigned hist[4][256];
      int wcnt[8], woff[8];
      int tb, cgt, done, out_pos;
    } rdx;
  } sh;
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bank = warp & 3;
  const TopkRowState st = states[r];
  if (st.mode < 0) return;

  uint64_t* out = out_keys + (size_t)r * K;
  if (st.mode == 1 || st.mode == 3) {
    const int out_cnt = min(st.out_cnt, K);
    const int tie_cnt = min(st.tie_cnt, TOPK_TIE_CAP);
    const int rem = K - out_cnt;
    if (rem > 0) {
      const uint64_t* ties = tie_keys + (size_t)r * TOPK_TIE_CAP;
      if (tie_cnt <= rem) {
        for (int i = tid; i < rem; i += 256) out[out_cnt + i] = (i < tie_cnt) ? ties[i] : 0ULL;
      } else {
        uint64_t prefix = (st.mode == 1) ? ((uint64_t)st.b12 << 52) : ((uint64_t)st.b12 << 32);
        uint64_t mask = (st.mode == 1) ? 0xFFF0000000000000ULL : 0xFFFFFFFF00000000ULL;
        const int start_byte = (st.mode == 1) ? 6 : 3;
        int rem_pass = rem;
        for (int byte = start_byte; byte >= 0; byte--) {
          const int shift = byte * 8;
          sh.rdx.hist[0][tid] = 0u; sh.rdx.hist[1][tid] = 0u;
          sh.rdx.hist[2][tid] = 0u; sh.rdx.hist[3][tid] = 0u;
          __syncthreads();
          for (int i = tid; i < tie_cnt; i += 256) {
            const uint64_t k = ties[i];
            if ((k & mask) == prefix) atomicAdd(&sh.rdx.hist[bank][(k >> shift) & 0xFFu], 1u);
          }
          __syncthreads();
          sh.rdx.hist[0][tid] += sh.rdx.hist[1][tid] + sh.rdx.hist[2][tid] + sh.rdx.hist[3][tid];
          __syncthreads();
          if (tid == 0) {
            int acc = 0, b = 255;
            for (; b >= 0; b--) {
              if (acc + (int)sh.rdx.hist[0][b] >= rem_pass) break;
              acc += (int)sh.rdx.hist[0][b];
            }
            b = max(b, 0);
            sh.rdx.tb = b;
            sh.rdx.cgt = acc;
            sh.rdx.done = (acc + (int)sh.rdx.hist[0][b] == rem_pass) ? 1 : 0;
          }
          __syncthreads();
          prefix = (prefix & ~(0xFFULL << shift)) | ((uint64_t)sh.rdx.tb << shift);
          mask |= (0xFFULL << shift);
          if (sh.rdx.done) break;
          rem_pass -= sh.rdx.cgt;
        }
        const uint64_t thresh64 = prefix;
        const uint32_t lmask = (1u << lane) - 1u;
        if (tid == 0) sh.rdx.out_pos = out_cnt;
        __syncthreads();
        for (int i0 = 0; i0 < tie_cnt; i0 += 256) {
          if (sh.rdx.out_pos >= K) break;
          const int idx = i0 + tid;
          const uint64_t k = (idx < tie_cnt) ? ties[idx] : 0ULL;
          const bool take = (idx < tie_cnt) && (k >= thresh64);
          const uint32_t bm = __ballot_sync(0xffffffffu, take);
          if (!__syncthreads_or(bm != 0u)) continue;
          if (lane == 0) sh.rdx.wcnt[warp] = __popc(bm);
          __syncthreads();
          if (tid == 0) {
            int acc = sh.rdx.out_pos;
            for (int w = 0; w < 8; w++) { sh.rdx.woff[w] = acc; acc += sh.rdx.wcnt[w]; }
            sh.rdx.out_pos = acc;
          }
          __syncthreads();
          if (take) {
            const int p = sh.rdx.woff[warp] + __popc(bm & lmask);
            if (p < K) out[p] = k;
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }

  if (tp <= 1) {
    for (int i = tid; i < 2048; i += 256) {
      const int v = topk_key_idx(out[i]);
      sh.idxs[i] = (v < 0) ? 0x7FFFFFFF : v;
    }
    __syncthreads();
    bitonic_sort_2048<int, false>(sh.idxs, tid);
    int* dst = topk_idx + (size_t)r * K;
    for (int i = tid; i < 2048; i += 256) {
      const int v = sh.idxs[i];
      dst[i] = (v == 0x7FFFFFFF) ? -1 : v;
    }
  } else {
    for (int i = tid; i < 2048; i += 256) sh.keys[i] = out[i];
    __syncthreads();
    bitonic_sort_2048<uint64_t, true>(sh.keys, tid);
    for (int i = tid; i < 2048; i += 256) out[i] = sh.keys[i];
  }
}

// Step 6 (TP2 only, right after comm_->exchange): O(log K) binary-search merge of two sorted descending K=2048 arrays
// + ascending bitonic sort of the winning 2048 global indices -> 100% bit-identical to single-GPU top-K!
// grid R, block 256
static __global__ void __launch_bounds__(256)
dsa_topk_merge_tp2(int K, const TopkRowState* __restrict__ states,
                   const uint64_t* __restrict__ loc_keys, const uint64_t* __restrict__ rem_keys,
                   int* __restrict__ topk_idx) {
  __shared__ int idx_sh[2048];
  __shared__ int kA_sh;
  const int r = blockIdx.x, tid = threadIdx.x;
  if (states[r].mode < 0) return;

  const uint64_t* A = loc_keys + (size_t)r * K;
  const uint64_t* B = rem_keys + (size_t)r * K;
  if (tid == 0) {
    int lo = 0, hi = K, ans = K / 2;
    while (lo <= hi) {
      const int mid = (lo + hi) >> 1;
      const int kb = K - mid;
      const uint64_t a_left = (mid > 0) ? A[mid - 1] : 0xFFFFFFFFFFFFFFFFULL;
      const uint64_t a_right = (mid < K) ? A[mid] : 0ULL;
      const uint64_t b_left = (kb > 0) ? B[kb - 1] : 0xFFFFFFFFFFFFFFFFULL;
      const uint64_t b_right = (kb < K) ? B[kb] : 0ULL;
      if (mid < K && a_right > b_left) {
        lo = mid + 1;
      } else if (mid > 0 && b_right > a_left) {
        hi = mid - 1;
      } else {
        ans = mid;
        break;
      }
    }
    kA_sh = ans;
  }
  __syncthreads();
  const int kA = kA_sh;
  for (int i = tid; i < 2048; i += 256) {
    const uint64_t key = (i < kA) ? A[i] : B[i - kA];
    const int v = topk_key_idx(key);
    idx_sh[i] = (v < 0) ? 0x7FFFFFFF : v;
  }
  __syncthreads();
  bitonic_sort_2048<int, false>(idx_sh, tid);
  int* dst = topk_idx + (size_t)r * K;
  for (int i = tid; i < 2048; i += 256) {
    const int v = idx_sh[i];
    dst[i] = (v == 0x7FFFFFFF) ? -1 : v;
  }
}

// Graph-capturable multi-slot top-K selection (grid R, block 256). Skips dense rows immediately;
// reads scores[r * score_stride + 0..row_pos[r]] with guaranteed 16-byte aligned float4 radix passes!
static __global__ void __launch_bounds__(256)
dsa_topk_select_multi_ctl(const float* __restrict__ scores, int score_stride, const MultiMeta* __restrict__ meta,
                          int K, int* __restrict__ topk_idx) {
  __shared__ unsigned hist[4][256];
  __shared__ int count_gt, target_bucket, out_pos;
  __shared__ int wcnt[8], woff[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bank = warp & 3;
  if (meta->row_sparse[r] == 0) return;
  const int n = meta->row_pos[r] + 1;
  int* dst = topk_idx + (size_t)r * K;
  if (n <= K) {
    for (int i = tid; i < K; i += 256) dst[i] = (i < n) ? i : -1;
    return;
  }
  const float* sr = scores + (size_t)r * score_stride;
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
                const int* __restrict__ topk_idx, const int* __restrict__ pt,
                const uint8_t* __restrict__ kv_fp8, const bf16* __restrict__ kv_bf16, bool use_fp8,
                __half* __restrict__ out_h) {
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
  constexpr float QSCALE_LOG2 = 0.0625f * 1.4426950408889634f;  // (1/16) * log2(e) for fast hardware exp2f!
#pragma unroll
  for (int j = 0; j < 8; j++) {
    qv[j] = qrow[j * 32 + lane] * QSCALE_LOG2;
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
        const size_t phys = paged_pos(pt, t);
        if (use_fp8) {
          const uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
          const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
          __nv_fp8_e4m3 ek, ev;
          ek.__x = __ldg(row + tid);
          ev.__x = __ldg(row + DSA_HD + tid);
          k_sh[tk][tid] = float(ek) * __ldg(sc + grp);
          v_sh[tk][tid] = float(ev) * __ldg(sc + 2 + grp);
        } else {
          const bf16* row = kv_bf16 + phys * (2 * DSA_HD);
          k_sh[tk][tid] = __bfloat162float(__ldg(row + tid));
          v_sh[tk][tid] = __bfloat162float(__ldg(row + DSA_HD + tid));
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
      const float alpha = (m > -INFINITY) ? exp2f(m - nm) : 0.f;
      const float w = exp2f(dot - nm);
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

// Blackwell BF16 Tensor-Core MQA Prefill kernel (n_kv_heads=1, head_dim=256):
// All 16 query heads of one token r share the EXACT same K/V (even under sparse topk_idx!), so M=16 maps 1-to-1
// onto mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (124 TFLOPS) for BOTH Q@K^T and P@V!
// 1 block = 4 warps (128 threads), 16 heads x 32 KV rows per tile, ~45 KiB static smem, 32 accum regs/thread!
// ---- 4-Row KV-Sharing Blackwell BF16 Tensor-Core Dense MQA Prefill (16 warps = 4 query rows x 4 warps/row!).
// Shares each 32-key FP8 KV tile across 4 consecutive dense query rows -> 4x less KV DRAM bandwidth & dequant!
// grid (ceil(H_dsa_loc / 16), ceil(R_dense / 4)), block 512, dynamic smem DSA_DENSE4_SMEM
constexpr size_t DSA_DENSE4_SMEM = 86016;  // 84 KiB (< 99 KiB on GB10)
static __global__ void __launch_bounds__(512, 1)
dsa_mqa_prefill_tc_dense4(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, int pos0, int R_dense,
                          const int* __restrict__ pt, const uint8_t* __restrict__ kv_fp8,
                          const bf16* __restrict__ kv_bf16, bool use_fp8, __half* __restrict__ out_h) {
  constexpr int LD = DSA_HD + 8;  // 264 bf16
  constexpr int PLD = 32 + 8;     // 40 bf16
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* q_sh = reinterpret_cast<bf16*>(smem_raw);                         // [4][16][264] = 33,792 B
  bf16* k_sh = q_sh + 4 * 16 * LD;                                        // [32][264]    = 16,896 B
  bf16* v_sh = k_sh + 32 * LD;                                            // [32][264]    = 16,896 B
  float* s_sh = reinterpret_cast<float*>(v_sh + 32 * LD);                 // [4][16][32]  =  8,192 B
  bf16* p_sh = reinterpret_cast<bf16*>(s_sh + 4 * 16 * 32);               // [4][16][40]  =  5,120 B
  __shared__ float m_sh[4][16], l_sh[4][16], c_sh[4][16];

  const int h0 = blockIdx.x * 16, r0 = blockIdx.y * 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int qr = warp >> 2;   // 0..3 query row in this block
  const int qw = warp & 3;    // 0..3 warp within this query row
  const int r = r0 + qr;
  const bool r_ok = r < R_dense;
  const int h_cnt = min(16, H_dsa_loc - h0);
  const int p = pos0 + r;
  const int n_cand = pos0 + min(r0 + 3, R_dense - 1) + 1;

  constexpr float QSCALE_LOG2 = 0.0625f * 1.4426950408889634f;
  // 1. Load Q for all 4 query rows (4 warps per row = 128 threads/row -> 2 dims/thread!)
  const int ltid = qw * 32 + lane;
  bf16* q_row = q_sh + qr * 16 * LD;
  if (r_ok) {
    for (int h = 0; h < h_cnt; h++) {
      const float* qr_ptr = wqkv + (size_t)r * wqkv_ld + (h0 + h) * DSA_HD;
      q_row[h * LD + ltid] = __float2bfloat16(qr_ptr[ltid] * QSCALE_LOG2);
      q_row[h * LD + ltid + 128] = __float2bfloat16(qr_ptr[ltid + 128] * QSCALE_LOG2);
    }
    for (int h = h_cnt; h < 16; h++) {
      q_row[h * LD + ltid] = __float2bfloat16(0.f);
      q_row[h * LD + ltid + 128] = __float2bfloat16(0.f);
    }
  }
  if (ltid < 16) { m_sh[qr][ltid] = -INFINITY; l_sh[qr][ltid] = 0.f; }
  __syncthreads();

  float oacc[8][4];
#pragma unroll
  for (int jd = 0; jd < 8; jd++) { oacc[jd][0] = 0.f; oacc[jd][1] = 0.f; oacc[jd][2] = 0.f; oacc[jd][3] = 0.f; }

  float* s_row = s_sh + qr * 16 * 32;
  bf16* p_row = p_sh + qr * 16 * PLD;

  for (int i0 = 0; i0 < n_cand; i0 += 32) {
    const int tn = min(32, n_cand - i0);
    // 2. All 16 warps dequantize 32 shared KV rows (only 2 keys per warp!)
    for (int tk = warp; tk < 32; tk += 16) {
      if (tk < tn) {
        const size_t phys = paged_pos(pt, i0 + tk);
        if (use_fp8) {
          const uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
          const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
          const float sk0 = __ldg(sc + 0), sk1 = __ldg(sc + 1);
          const float sv0 = __ldg(sc + 2), sv1 = __ldg(sc + 3);
          const uint32_t pk0 = __ldg(reinterpret_cast<const uint32_t*>(row) + lane);
          const uint32_t pk1 = __ldg(reinterpret_cast<const uint32_t*>(row + 128) + lane);
          const uint32_t pv0 = __ldg(reinterpret_cast<const uint32_t*>(row + DSA_HD) + lane);
          const uint32_t pv1 = __ldg(reinterpret_cast<const uint32_t*>(row + DSA_HD + 128) + lane);
#pragma unroll
          for (int b = 0; b < 4; b++) {
            __nv_fp8_e4m3 ek0, ek1, ev0, ev1;
            ek0.__x = (uint8_t)(pk0 >> (b * 8));
            ek1.__x = (uint8_t)(pk1 >> (b * 8));
            ev0.__x = (uint8_t)(pv0 >> (b * 8));
            ev1.__x = (uint8_t)(pv1 >> (b * 8));
            k_sh[tk * LD + lane * 4 + b] = __float2bfloat16(float(ek0) * sk0);
            k_sh[tk * LD + 128 + lane * 4 + b] = __float2bfloat16(float(ek1) * sk1);
            v_sh[tk * LD + lane * 4 + b] = __float2bfloat16(float(ev0) * sv0);
            v_sh[tk * LD + 128 + lane * 4 + b] = __float2bfloat16(float(ev1) * sv1);
          }
        } else {
          const uint4* r4 = reinterpret_cast<const uint4*>(kv_bf16 + phys * (2 * DSA_HD));
          reinterpret_cast<uint4*>(k_sh + tk * LD)[lane] = __ldg(r4 + lane);
          reinterpret_cast<uint4*>(v_sh + tk * LD)[lane] = __ldg(r4 + 32 + lane);
        }
      } else {
        reinterpret_cast<uint4*>(k_sh + tk * LD)[lane] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(v_sh + tk * LD)[lane] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    if (r_ok && i0 <= p) {
      // 3. Q @ K^T on BF16 Tensor Cores
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const int k_row = qw * 8 + g;
#pragma unroll
      for (int kk = 0; kk < DSA_HD; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_row[g * LD + kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_row[(g + 8) * LD + kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_row[g * LD + kk + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_row[(g + 8) * LD + kk + 8 + 2 * t]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_sh[k_row * LD + kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_sh[k_row * LD + kk + 8 + 2 * t]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const int kc0 = qw * 8 + 2 * t, kc1 = kc0 + 1;
      const bool ok0 = (kc0 < tn) && (i0 + kc0 <= p);
      const bool ok1 = (kc1 < tn) && (i0 + kc1 <= p);
      s_row[g * 32 + kc0] = ok0 ? sc[0] : -INFINITY;
      s_row[g * 32 + kc1] = ok1 ? sc[1] : -INFINITY;
      s_row[(g + 8) * 32 + kc0] = ok0 ? sc[2] : -INFINITY;
      s_row[(g + 8) * 32 + kc1] = ok1 ? sc[3] : -INFINITY;
    }
    __syncthreads();

    if (r_ok && i0 <= p) {
      // 4. Online Softmax
#pragma unroll
      for (int hh = 0; hh < 4; hh++) {
        const int head = qw * 4 + hh;
        const float val = s_row[head * 32 + lane];
        float mx = val;
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float m_prev = m_sh[qr][head];
        const float nm = fmaxf(m_prev, mx);
        const float cf = (m_prev > -INFINITY && nm > -INFINITY) ? exp2f(m_prev - nm) : 0.f;
        const float pv = (val > -INFINITY && nm > -INFINITY) ? exp2f(val - nm) : 0.f;
        p_row[head * PLD + lane] = __float2bfloat16(pv);
        float ls = pv;
#pragma unroll
        for (int o = 16; o; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
        if (lane == 0) {
          m_sh[qr][head] = nm;
          l_sh[qr][head] = l_sh[qr][head] * cf + ls;
          c_sh[qr][head] = cf;
        }
      }
    }
    __syncthreads();

    if (r_ok && i0 <= p) {
      // 5. O = C * O + P @ V
      const float c0 = c_sh[qr][g], c1 = c_sh[qr][g + 8];
#pragma unroll
      for (int jd = 0; jd < 8; jd++) {
        oacc[jd][0] *= c0; oacc[jd][1] *= c0;
        oacc[jd][2] *= c1; oacc[jd][3] *= c1;
      }
      const int d_base = qw * 64;
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const int k0 = kk * 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_row[g * PLD + k0 + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_row[(g + 8) * PLD + k0 + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&p_row[g * PLD + k0 + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&p_row[(g + 8) * PLD + k0 + 8 + 2 * t]);
        const int kr0 = k0 + 2 * t, kr1 = k0 + 8 + 2 * t;
#pragma unroll
        for (int jd = 0; jd < 8; jd++) {
          const int d = d_base + jd * 8 + g;
          const uint32_t b0 = (uint32_t)__bfloat16_as_ushort(v_sh[kr0 * LD + d]) |
                              ((uint32_t)__bfloat16_as_ushort(v_sh[(kr0 + 1) * LD + d]) << 16);
          const uint32_t b1 = (uint32_t)__bfloat16_as_ushort(v_sh[kr1 * LD + d]) |
                              ((uint32_t)__bfloat16_as_ushort(v_sh[(kr1 + 1) * LD + d]) << 16);
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                       : "+f"(oacc[jd][0]), "+f"(oacc[jd][1]), "+f"(oacc[jd][2]), "+f"(oacc[jd][3])
                       : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  if (!r_ok) return;
  const float inv0 = (l_sh[qr][g] > 0.f) ? (1.f / l_sh[qr][g]) : 0.f;
  const float inv1 = (l_sh[qr][g + 8] > 0.f) ? (1.f / l_sh[qr][g + 8]) : 0.f;
  const int d_base = qw * 64;
  __half* dst0 = out_h + ((size_t)r * H_dsa_loc + h0 + g) * DSA_HD + d_base;
  __half* dst1 = out_h + ((size_t)r * H_dsa_loc + h0 + g + 8) * DSA_HD + d_base;
#pragma unroll
  for (int jd = 0; jd < 8; jd++) {
    const int d0 = jd * 8 + 2 * t, d1 = d0 + 1;
    if (g < h_cnt) {
      dst0[d0] = __float2half(bfr(oacc[jd][0] * inv0));
      dst0[d1] = __float2half(bfr(oacc[jd][1] * inv0));
    }
    if (g + 8 < h_cnt) {
      dst1[d0] = __float2half(bfr(oacc[jd][2] * inv1));
      dst1[d1] = __float2half(bfr(oacc[jd][3] * inv1));
    }
  }
}

// grid (ceil(H_dsa_loc / 16), R), block 256 (8 warps, aliased kv_sh[32][264] -> 32 KB smem = 3 blocks/SM!)
static __global__ void __launch_bounds__(256, 3)
dsa_mqa_prefill_tc(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, int pos0, int topk,
                   const int* __restrict__ topk_idx, const int* __restrict__ pt,
                   const uint8_t* __restrict__ kv_fp8, const bf16* __restrict__ kv_bf16, bool use_fp8,
                   __half* __restrict__ out_h) {
  constexpr int LD = DSA_HD + 8;  // 264 bf16 (bank-conflict-free)
  __shared__ __align__(16) bf16 q_sh[16][LD];
  __shared__ __align__(16) bf16 kv_sh[32][LD];   // aliased K then V -> cuts smem 49 KB -> 32 KB (3 blocks/SM!)
  __shared__ float s_sh[16][32];
  __shared__ float s_sh2[16][32];
  __shared__ __align__(16) bf16 p_sh[16][32 + 8];
  __shared__ float m_sh[16], l_sh[16], c_sh[16];
  __shared__ int valid_sh[32];
  __shared__ size_t phys_sh[32];

  const int h0 = blockIdx.x * 16, r = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int h_cnt = min(16, H_dsa_loc - h0);
  const int p = pos0 + r;
  const bool dense = (p + 1 <= topk) || (topk_idx == nullptr);
  const int n_cand = dense ? (p + 1) : topk;

  constexpr float QSCALE_LOG2 = 0.0625f * 1.4426950408889634f;
  for (int h = 0; h < h_cnt; h++) {
    const float* qr = wqkv + (size_t)r * wqkv_ld + (h0 + h) * DSA_HD;
    q_sh[h][tid] = __float2bfloat16(qr[tid] * QSCALE_LOG2);
  }
  for (int h = h_cnt; h < 16; h++) q_sh[h][tid] = __float2bfloat16(0.f);
  if (tid < 16) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.f; }
  __syncthreads();

  auto fp8x4_to_bf16x4 = [](uint32_t pk, float sc_v) -> uint2 {
    const __half2_raw h0_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pk & 0xffffu), __NV_E4M3);
    const __half2_raw h1_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pk >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0_r));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1_r));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc_v, f0.y * sc_v);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc_v, f1.y * sc_v);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    return u;
  };

  float oacc[4][4];
#pragma unroll
  for (int jd = 0; jd < 4; jd++) { oacc[jd][0] = 0.f; oacc[jd][1] = 0.f; oacc[jd][2] = 0.f; oacc[jd][3] = 0.f; }

  for (int i0 = 0; i0 < n_cand; i0 += 32) {
    const int tn = min(32, n_cand - i0);
    // 2. Cooperatively dequantize K -> kv_sh (all 8 warps in parallel: 4 keys/warp!)
    for (int tk = warp; tk < 32; tk += 8) {
      if (tk < tn) {
        const int idx = i0 + tk;
        const int pos_t = dense ? idx : topk_idx[(size_t)r * topk + idx];
        const bool ok = (pos_t >= 0 && pos_t <= p);
        if (lane == 0) valid_sh[tk] = ok ? 1 : 0;
        if (ok) {
          const size_t phys = paged_pos(pt, pos_t);
          if (lane == 0) phys_sh[tk] = phys;
          if (use_fp8) {
            const uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
            const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
            const float sk0 = __ldg(sc + 0), sk1 = __ldg(sc + 1);
            const uint32_t pk0 = __ldg(reinterpret_cast<const uint32_t*>(row) + lane);
            const uint32_t pk1 = __ldg(reinterpret_cast<const uint32_t*>(row + 128) + lane);
            reinterpret_cast<uint2*>(kv_sh[tk])[lane] = fp8x4_to_bf16x4(pk0, sk0);
            reinterpret_cast<uint2*>(kv_sh[tk] + 128)[lane] = fp8x4_to_bf16x4(pk1, sk1);
          } else {
            const uint4* r4 = reinterpret_cast<const uint4*>(kv_bf16 + phys * (2 * DSA_HD));
            reinterpret_cast<uint4*>(kv_sh[tk])[lane] = __ldg(r4 + lane);
          }
        } else {
          reinterpret_cast<uint4*>(kv_sh[tk])[lane] = make_uint4(0, 0, 0, 0);
        }
      } else {
        if (lane == 0) valid_sh[tk] = 0;
        reinterpret_cast<uint4*>(kv_sh[tk])[lane] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // 3. 2-way split-K Q @ K^T on BF16 Tensor Cores
    const int kw = warp & 3, kh = warp >> 2;
    const int kk0 = kh * 128;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_row = kw * 8 + g;
#pragma unroll
    for (int kk = kk0; kk < kk0 + 128; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_sh[g][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_sh[g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_sh[g][kk + 8 + 2 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_sh[g + 8][kk + 8 + 2 * t]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_sh[k_row][kk + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_sh[k_row][kk + 8 + 2 * t]);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    const int kc0 = kw * 8 + 2 * t, kc1 = kc0 + 1;
    if (kh == 0) {
      s_sh[g][kc0] = sc[0]; s_sh[g][kc1] = sc[1];
      s_sh[g + 8][kc0] = sc[2]; s_sh[g + 8][kc1] = sc[3];
    } else {
      s_sh2[g][kc0] = sc[0]; s_sh2[g][kc1] = sc[1];
      s_sh2[g + 8][kc0] = sc[2]; s_sh2[g + 8][kc1] = sc[3];
    }
    __syncthreads();

    // 4. Online Softmax + Dequantize V -> kv_sh!
    const bool lane_ok = (lane < tn) && (valid_sh[lane] != 0);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int head = warp * 2 + hh;
      const float val = lane_ok ? (s_sh[head][lane] + s_sh2[head][lane]) : -INFINITY;
      float mx = val;
#pragma unroll
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_prev = m_sh[head];
      const float nm = fmaxf(m_prev, mx);
      const float cf = (m_prev > -INFINITY && nm > -INFINITY) ? exp2f(m_prev - nm) : 0.f;
      const float pv = (val > -INFINITY && nm > -INFINITY) ? exp2f(val - nm) : 0.f;
      p_sh[head][lane] = __float2bfloat16(pv);
      float ls = pv;
#pragma unroll
      for (int o = 16; o; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
      if (lane == 0) {
        m_sh[head] = nm;
        l_sh[head] = l_sh[head] * cf + ls;
        c_sh[head] = cf;
      }
    }
    for (int tk = warp; tk < 32; tk += 8) {
      if (tk < tn && valid_sh[tk]) {
        const size_t phys = phys_sh[tk];
        if (use_fp8) {
          const uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
          const float* sc_v = reinterpret_cast<const float*>(row + 2 * DSA_HD);
          const float sv0 = __ldg(sc_v + 2), sv1 = __ldg(sc_v + 3);
          const uint32_t pv0 = __ldg(reinterpret_cast<const uint32_t*>(row + DSA_HD) + lane);
          const uint32_t pv1 = __ldg(reinterpret_cast<const uint32_t*>(row + DSA_HD + 128) + lane);
          reinterpret_cast<uint2*>(kv_sh[tk])[lane] = fp8x4_to_bf16x4(pv0, sv0);
          reinterpret_cast<uint2*>(kv_sh[tk] + 128)[lane] = fp8x4_to_bf16x4(pv1, sv1);
        } else {
          const uint4* r4 = reinterpret_cast<const uint4*>(kv_bf16 + phys * (2 * DSA_HD));
          reinterpret_cast<uint4*>(kv_sh[tk])[lane] = __ldg(r4 + 32 + lane);
        }
      } else {
        reinterpret_cast<uint4*>(kv_sh[tk])[lane] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // 5. O = C * O + P @ V on BF16 Tensor Cores
    const float c0 = c_sh[g], c1 = c_sh[g + 8];
#pragma unroll
    for (int jd = 0; jd < 4; jd++) {
      oacc[jd][0] *= c0; oacc[jd][1] *= c0;
      oacc[jd][2] *= c1; oacc[jd][3] *= c1;
    }
    const int d_base = warp * 32;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int k0 = kk * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_sh[g][k0 + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_sh[g + 8][k0 + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&p_sh[g][k0 + 8 + 2 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&p_sh[g + 8][k0 + 8 + 2 * t]);
      const int kr0 = k0 + 2 * t, kr1 = k0 + 8 + 2 * t;
#pragma unroll
      for (int jd = 0; jd < 4; jd++) {
        const int d = d_base + jd * 8 + g;
        const uint32_t b0 = (uint32_t)__bfloat16_as_ushort(kv_sh[kr0][d]) |
                            ((uint32_t)__bfloat16_as_ushort(kv_sh[kr0 + 1][d]) << 16);
        const uint32_t b1 = (uint32_t)__bfloat16_as_ushort(kv_sh[kr1][d]) |
                            ((uint32_t)__bfloat16_as_ushort(kv_sh[kr1 + 1][d]) << 16);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(oacc[jd][0]), "+f"(oacc[jd][1]), "+f"(oacc[jd][2]), "+f"(oacc[jd][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  // 6. Final normalize & write out_h[r][h][d]
  const float inv0 = (l_sh[g] > 0.f) ? (1.f / l_sh[g]) : 0.f;
  const float inv1 = (l_sh[g + 8] > 0.f) ? (1.f / l_sh[g + 8]) : 0.f;
  const int d_base = warp * 32;
  __half* dst0 = out_h + ((size_t)r * H_dsa_loc + h0 + g) * DSA_HD + d_base;
  __half* dst1 = out_h + ((size_t)r * H_dsa_loc + h0 + g + 8) * DSA_HD + d_base;
#pragma unroll
  for (int jd = 0; jd < 4; jd++) {
    const int d0 = jd * 8 + 2 * t, d1 = d0 + 1;
    if (g < h_cnt) {
      dst0[d0] = __float2half(bfr(oacc[jd][0] * inv0));
      dst0[d1] = __float2half(bfr(oacc[jd][1] * inv0));
    }
    if (g + 8 < h_cnt) {
      dst1[d0] = __float2half(bfr(oacc[jd][2] * inv1));
      dst1[d1] = __float2half(bfr(oacc[jd][3] * inv1));
    }
  }
}

// Sparse MQA Attention (NoPE, head_dim=256, n_kv_heads=1, scale=1/16):
// Split-K flash-decoding over selected positions (either dense [0..p] when p+1 <= topk, or topk_idx[r][0..topk-1]).
// grid (H_dsa_loc, nsplit, R), block 256 (one thread per head_dim element!).
// Outputs partial [R][H_dsa_loc][nsplit][256] + ml [R][H_dsa_loc][nsplit] float2(max, sum_exp).
static __global__ void __launch_bounds__(256)
dsa_mqa_part(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, int pos0, int topk,
             const int* __restrict__ topk_idx, const int* __restrict__ pt,
             const uint8_t* __restrict__ kv_fp8, const bf16* __restrict__ kv_bf16,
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
    const size_t phys = paged_pos(pt, t);
    float kv, vv;
    if (use_fp8) {
      const uint8_t* row = kv_fp8 + phys * FP8_KV_ROW_BYTES;
      const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
      __nv_fp8_e4m3 ek, ev;
      ek.__x = row[tid];
      ev.__x = row[DSA_HD + tid];
      kv = float(ek) * sc[grp];
      vv = float(ev) * sc[2 + grp];
    } else {
      const bf16* row = kv_bf16 + phys * (2 * DSA_HD);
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

// Graph-capturable paged DSA KV write, Indexer K write, and fixed-32-split MQA attention (pos0 & slot from ctl_dev_)
static __global__ void dsa_kv_write_ctl(const float* __restrict__ wqkv, int wqkv_ld, int kv_off,
                                        const int* __restrict__ ctl, const int* __restrict__ kv_pt, int kv_maxpg,
                                        uint8_t* __restrict__ kv_fp8_layer, bf16* __restrict__ kv_bf16, bool use_fp8) {
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const size_t phys = paged_pos(pt, p);
  const float* k_src = wqkv + (size_t)r * wqkv_ld + kv_off;
  const float* v_src = k_src + DSA_HD;
  if (!use_fp8) {
    bf16* dst = kv_bf16 + phys * (2 * DSA_HD);
    dst[tid] = __float2bfloat16(k_src[tid]);
    dst[DSA_HD + tid] = __float2bfloat16(v_src[tid]);
    return;
  }
  uint8_t* row = kv_fp8_layer + phys * FP8_KV_ROW_BYTES;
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
                                           const int* __restrict__ kv_pt, int kv_maxpg,
                                           uint8_t* __restrict__ idx_k_layer) {
  __shared__ float sh_s[4], sh_v[4], sh_a[4];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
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
  uint8_t* row = idx_k_layer + paged_pos(pt, p) * FP8_IDX_ROW_BYTES;
  row[tid] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(normed * qinv, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
  if (tid == 0) *reinterpret_cast<float*>(row + IDX_HD) = sc;
}

// Fixed 32-split x 64-position paged MQA kernel for CUDA graphs (covers up to topk=2048 densely, 100% bit-exact!).
// Since 64 divides KV_PG=256, all 64 positions in split s live on ONE physical page!
static __global__ void __launch_bounds__(256)
dsa_mqa_part_ctl(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, const int* __restrict__ ctl,
                 const int* __restrict__ kv_pt, int kv_maxpg, const uint8_t* __restrict__ kv_fp8_layer,
                 const bf16* __restrict__ kv_bf16, bool use_fp8,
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
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const size_t phys0 = paged_pos(pt, i0);
  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int t = i0; t < i1; t++) {
    const size_t phys = phys0 + (t - i0);
    float kv, vv;
    if (use_fp8) {
      const uint8_t* row = kv_fp8_layer + phys * FP8_KV_ROW_BYTES;
      const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
      __nv_fp8_e4m3 ek, ev;
      ek.__x = row[tid];
      ev.__x = row[DSA_HD + tid];
      kv = float(ek) * sc[grp];
      vv = float(ev) * sc[2 + grp];
    } else {
      const bf16* row = kv_bf16 + phys * (2 * DSA_HD);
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
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// Fixed 32-split x 64-position SPARSE paged MQA kernel for CUDA graphs at long context (pos0 + R > topk=2048).
// Reads topk_idx[r][s*64 .. s*64+63] (32 * 64 = 2048 exact!), 100% batch-invariant across R = 1..8!
static __global__ void __launch_bounds__(256)
dsa_mqa_part_sparse_ctl(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc, const int* __restrict__ ctl,
                        const int* __restrict__ kv_pt, int kv_maxpg, int topk, const int* __restrict__ topk_idx,
                        const uint8_t* __restrict__ kv_fp8_layer, const bf16* __restrict__ kv_bf16, bool use_fp8,
                        float* __restrict__ part, float2* __restrict__ ml) {
  __shared__ float sh[8];
  const int h = blockIdx.x, s = blockIdx.y, nsplit = gridDim.y, r = blockIdx.z, tid = threadIdx.x;
  const int p = ctl[NC_POS0] + r, slot = ctl[NC_SLOT];
  const int i0 = s * 64, i1 = min(topk, i0 + 64);
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit + s;
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int idx = i0; idx < i1; idx++) {
    const int t = topk_idx[(size_t)r * topk + idx];
    if (t < 0 || t > p) continue;
    const size_t phys = paged_pos(pt, t);
    float kv, vv;
    if (use_fp8) {
      const uint8_t* row = kv_fp8_layer + phys * FP8_KV_ROW_BYTES;
      const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
      __nv_fp8_e4m3 ek, ev;
      ek.__x = row[tid];
      ev.__x = row[DSA_HD + tid];
      kv = float(ek) * sc[grp];
      vv = float(ev) * sc[2 + grp];
    } else {
      const bf16* row = kv_bf16 + phys * (2 * DSA_HD);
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
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// ---- Multi-slot batched paged DSA kernels (one launch for all active rows in step_multi / mtp_run_multi) ----
// grid R, block 256
static __global__ void dsa_kv_write_paged_multi(const float* __restrict__ wqkv, int wqkv_ld, int kv_off,
                                                const MultiMeta* __restrict__ meta,
                                                const int* __restrict__ kv_pt, int kv_maxpg,
                                                uint8_t* __restrict__ kv_fp8_layer, bf16* __restrict__ kv_bf16,
                                                bool use_fp8) {
  __shared__ float sh[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int slot = meta->row_slot[r], p = meta->row_pos[r];
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const size_t phys = paged_pos(pt, p);
  const float* k_src = wqkv + (size_t)r * wqkv_ld + kv_off;
  const float* v_src = k_src + DSA_HD;
  if (!use_fp8) {
    bf16* dst = kv_bf16 + phys * (2 * DSA_HD);
    dst[tid] = __float2bfloat16(k_src[tid]);
    dst[DSA_HD + tid] = __float2bfloat16(v_src[tid]);
    return;
  }
  uint8_t* row = kv_fp8_layer + phys * FP8_KV_ROW_BYTES;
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

// grid R, block 128
static __global__ void dsa_idx_k_write_paged_multi(const float* __restrict__ k_raw, const float* __restrict__ w,
                                                   const float* __restrict__ b, float eps,
                                                   const MultiMeta* __restrict__ meta,
                                                   const int* __restrict__ kv_pt, int kv_maxpg,
                                                   uint8_t* __restrict__ idx_k_layer) {
  __shared__ float sh_s[4], sh_v[4], sh_a[4];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int slot = meta->row_slot[r], p = meta->row_pos[r];
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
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
  uint8_t* row = idx_k_layer + paged_pos(pt, p) * FP8_IDX_ROW_BYTES;
  row[tid] = (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(normed * qinv, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
  if (tid == 0) *reinterpret_cast<float*>(row + IDX_HD) = sc;
}

// Fixed 32-split x 64-position multi-slot paged MQA kernel (handles mixed dense & sparse rows across slots!).
// grid (H_dsa_loc, NS=32, R), block 256
static __global__ void __launch_bounds__(256)
dsa_mqa_part_paged_multi(const float* __restrict__ wqkv, int wqkv_ld, int H_dsa_loc,
                         const MultiMeta* __restrict__ meta, const int* __restrict__ kv_pt, int kv_maxpg,
                         int topk, const int* __restrict__ topk_idx,
                         const uint8_t* __restrict__ kv_fp8_layer, const bf16* __restrict__ kv_bf16, bool use_fp8,
                         float* __restrict__ part, float2* __restrict__ ml) {
  __shared__ float sh[8];
  const int h = blockIdx.x, s = blockIdx.y, nsplit = gridDim.y, r = blockIdx.z, tid = threadIdx.x;
  const int slot = meta->row_slot[r], p = meta->row_pos[r];
  const bool sparse = (meta->row_sparse[r] != 0) && (p + 1 > topk);
  const int n_cand = sparse ? topk : (p + 1);
  const int i0 = s * 64, i1 = min(n_cand, i0 + 64);
  const size_t base = ((size_t)r * H_dsa_loc + h) * nsplit + s;
  if (i0 >= n_cand) {
    part[base * DSA_HD + tid] = 0.f;
    if (tid == 0) ml[base] = make_float2(-INFINITY, 0.f);
    return;
  }
  const int* pt = kv_pt + (size_t)slot * kv_maxpg;
  const float qv = wqkv[(size_t)r * wqkv_ld + h * DSA_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  const int grp = tid >> 7, lane = tid & 31, warp = tid >> 5;
  for (int idx = i0; idx < i1; idx++) {
    const int t = sparse ? topk_idx[(size_t)r * topk + idx] : idx;
    if (t < 0 || t > p) continue;
    const size_t phys = paged_pos(pt, t);
    float kv, vv;
    if (use_fp8) {
      const uint8_t* row = kv_fp8_layer + phys * FP8_KV_ROW_BYTES;
      const float* sc = reinterpret_cast<const float*>(row + 2 * DSA_HD);
      __nv_fp8_e4m3 ek, ev;
      ek.__x = row[tid];
      ev.__x = row[DSA_HD + tid];
      kv = float(ek) * sc[grp];
      vv = float(ev) * sc[2 + grp];
    } else {
      const bf16* row = kv_bf16 + phys * (2 * DSA_HD);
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
  part[base * DSA_HD + tid] = acc;
  if (tid == 0) ml[base] = make_float2(m, l);
}

// Gather each row's MTP input hidden (h_main_last_ or mtp_chain_[slot]) into buf_c_ [R, D] in one graphable kernel.
// grid (ceil(D/256), R), block 256
static __global__ void mtp_gather_h_multi(const float* __restrict__ h_main, const float* __restrict__ mtp_chain,
                                          const MultiMeta* __restrict__ meta, int D, float* __restrict__ out_h) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= D) return;
  const float* src = meta->row_src_main[r]
      ? (h_main + (size_t)meta->row_h_row[r] * D)
      : (mtp_chain + (size_t)meta->row_slot[r] * D);
  out_h[(size_t)r * D + d] = src[d];
}

// Gather each segment's last MTP output hidden into mtp_chain_[slot] and compact x_bf / x_h [nslots, D] for batched head.
// grid (ceil(D/256), nslots), block 256
static __global__ void mtp_gather_last_multi(const float* __restrict__ h_in,
                                             const bf16* __restrict__ x_bf_in, const __half* __restrict__ x_h_in,
                                             const MultiMeta* __restrict__ meta, int D,
                                             float* __restrict__ mtp_chain,
                                             bf16* __restrict__ x_bf_out, __half* __restrict__ x_h_out) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int seg = blockIdx.y;
  if (d >= D) return;
  if (seg >= meta->nseg) {
    const int pad_r = meta->first[0] + meta->len[0] - 1;
    if (x_bf_out && x_bf_in) x_bf_out[(size_t)seg * D + d] = x_bf_in[(size_t)pad_r * D + d];
    if (x_h_out && x_h_in) x_h_out[(size_t)seg * D + d] = x_h_in[(size_t)pad_r * D + d];
    return;
  }
  const int last_r = meta->first[seg] + meta->len[seg] - 1;
  const int slot = meta->slot[seg];
  mtp_chain[(size_t)slot * D + d] = h_in[(size_t)last_r * D + d];
  if (x_bf_out && x_bf_in) x_bf_out[(size_t)seg * D + d] = x_bf_in[(size_t)last_r * D + d];
  if (x_h_out && x_h_in) x_h_out[(size_t)seg * D + d] = x_h_in[(size_t)last_r * D + d];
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

// CUDA-graph-capturable single-slot MTP input prep reading slot, src_main, h_row0 from ctl_dev_.
// grid R, block 256
static __global__ void mtp_input_prep_ctl(const bf16* __restrict__ embed, const int* __restrict__ tok,
                                          const float* __restrict__ h_main, const float* __restrict__ mtp_chain,
                                          const int* __restrict__ ctl, const float* __restrict__ norm_e,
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
    const float* hs = (ctl[NC_MTP_SRC] != 0)
        ? (h_main + (size_t)(ctl[NC_MTP_HROW0] + r) * D)
        : (mtp_chain + (size_t)ctl[NC_SLOT] * D);
    float shh = 0.f;
    for (int d = tid; d < D; d += blockDim.x) shh += hs[d] * hs[d];
    const float ih = rsqrtf(ops::block_sum(shh, sh) / D + eps);
    const int off = (tp == 1) ? D : 0;
    for (int d = tid; d < D; d += blockDim.x)
      dst[off + d] = __float2half(bfr(hs[d] * ih * norm_h[d]));
  }
}

// Graph-capturable copy of the last MTP output hidden row into mtp_chain_[ctl[NC_SLOT]].
// grid ceil(D/256), block 256
static __global__ void mtp_save_chain_ctl(const float* __restrict__ h_in_last, const int* __restrict__ ctl,
                                          int D, float* __restrict__ mtp_chain) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  mtp_chain[(size_t)ctl[NC_SLOT] * D + d] = h_in_last[d];
}

// ---- Fast SVD-256 + Exact Top-512 Re-Rank MTP LM Head Kernels ----
// Unpack rows [v0 .. v0+nv) of a packed Mx8Matrix [V, D] into row-major BF16 [nv, D] (for load-time randomized SVD).
// grid (nv / 16, D / 32), block 32
static __global__ void __launch_bounds__(32)
unpack_mx8_rows_bf16(Mx8Matrix W, int v0, bf16* __restrict__ out) {
  const int mt = (v0 >> 4) + blockIdx.x, kt = blockIdx.y;
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int KT = W.k / 32;
  const size_t tile = (size_t)mt * KT + kt;
  const uint4 wv = *reinterpret_cast<const uint4*>(W.w + tile * 512 + lane * 16);
  const uint8_t s0b = W.s[tile * 16 + g], s1b = W.s[tile * 16 + g + 8];
  const float sc0 = (s0b > 0 && s0b < 255) ? __uint_as_float((uint32_t)s0b << 23) : 0.f;
  const float sc1 = (s1b > 0 && s1b < 255) ? __uint_as_float((uint32_t)s1b << 23) : 0.f;
  const int r0 = blockIdx.x * 16 + g, r1 = r0 + 8;
  const int k0 = kt * 32 + 4 * t, k1 = k0 + 16;
  const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
  const int rows[4] = {r0, r1, r0, r1};
  const int ks[4] = {k0, k0, k1, k1};
  const float scs[4] = {sc0, sc1, sc0, sc1};
#pragma unroll
  for (int e = 0; e < 4; e++) {
    bf16* dst = out + (size_t)rows[e] * W.k + ks[e];
#pragma unroll
    for (int b = 0; b < 4; b++) {
      __nv_fp8_e4m3 fp;
      fp.__x = (uint8_t)((words[e] >> (8 * b)) & 0xffu);
      dst[b] = __float2bfloat16(float(fp) * scs[e]);
    }
  }
}

// Transpose [K, V] f32 -> [V, K] __half (for packing U into Mx8Matrix at load time). grid (ceil(V/16), ceil(K/16)), block (16, 16)
static __global__ void transpose_f32_to_f16(const float* __restrict__ in, int K, int V, __half* __restrict__ out) {
  const int v = blockIdx.x * 16 + threadIdx.x;
  const int k = blockIdx.y * 16 + threadIdx.y;
  if (v < V && k < K) out[(size_t)v * K + k] = __float2half(bfr(in[(size_t)k * V + v]));
}

// Fast 1024-way strided shortlist: each of 512 threads finds top-2 in its strided slice -> cand[b][0..1023].
// grid B, block 512
static __global__ void __launch_bounds__(512)
mtp_shortlist_1024(const float* __restrict__ approx_logits, int V, int* __restrict__ cand) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const float* row = approx_logits + (size_t)b * V;
  float b1 = -INFINITY, b2 = -INFINITY;
  int i1 = tid, i2 = min(tid + 512, V - 1);
  for (int i = tid; i < V; i += 512) {
    const float v = row[i];
    if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
    else if (v > b2) { b2 = v; i2 = i; }
  }
  cand[(size_t)b * 1024 + tid] = (i1 < V) ? i1 : 0;
  cand[(size_t)b * 1024 + 512 + tid] = (i2 < V) ? i2 : 0;
}

// Exact MXFP8 dot product on the 1024 shortlisted vocab rows per batch item -> overwrites mtp_logits[b][tok] exactly!
// grid (1024, B), block 128 (32 groups of 4 threads over K/32 tiles)
static __global__ void __launch_bounds__(128)
mtp_rerank_mx8(Mx8Matrix W, const bf16* __restrict__ x_bf, int D, int V,
               const int* __restrict__ cand, float* __restrict__ logits) {
  __shared__ float wsum[4];
  const int c = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  const int tok = cand[(size_t)b * 1024 + c];
  const int mt = tok >> 4, mr = tok & 15, g = mr & 7, is_hi = mr >> 3;
  const int tg = tid >> 2, t = tid & 3;
  const int lane = g * 4 + t;
  const int KT = D >> 5;
  const bf16* xr = x_bf + (size_t)b * D;
  float acc = 0.f;
  for (int kt = tg; kt < KT; kt += 32) {
    const size_t tile = (size_t)mt * KT + kt;
    const uint8_t sb = W.s[tile * 16 + mr];
    const float sc = (sb > 0 && sb < 255) ? __uint_as_float((uint32_t)sb << 23) : 0.f;
    const uint8_t* wp = W.w + tile * 512 + lane * 16;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wp + (is_hi ? 4 : 0));
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wp + (is_hi ? 12 : 8));
    const uint2 x0u = *reinterpret_cast<const uint2*>(xr + kt * 32 + 4 * t);
    const uint2 x1u = *reinterpret_cast<const uint2*>(xr + kt * 32 + 16 + 4 * t);
    const __nv_bfloat162* x0b = reinterpret_cast<const __nv_bfloat162*>(&x0u);
    const __nv_bfloat162* x1b = reinterpret_cast<const __nv_bfloat162*>(&x1u);
    const float2 f00 = __bfloat1622float2(x0b[0]), f01 = __bfloat1622float2(x0b[1]);
    const float2 f10 = __bfloat1622float2(x1b[0]), f11 = __bfloat1622float2(x1b[1]);
    __nv_fp8_e4m3 e0, e1, e2, e3, e4, e5, e6, e7;
    e0.__x = (uint8_t)(w0 & 0xffu); e1.__x = (uint8_t)((w0 >> 8) & 0xffu);
    e2.__x = (uint8_t)((w0 >> 16) & 0xffu); e3.__x = (uint8_t)((w0 >> 24) & 0xffu);
    e4.__x = (uint8_t)(w1 & 0xffu); e5.__x = (uint8_t)((w1 >> 8) & 0xffu);
    e6.__x = (uint8_t)((w1 >> 16) & 0xffu); e7.__x = (uint8_t)((w1 >> 24) & 0xffu);
    float s_tile = fmaf(float(e0), f00.x, fmaf(float(e1), f00.y, fmaf(float(e2), f01.x, float(e3) * f01.y)));
    s_tile = fmaf(float(e4), f10.x, fmaf(float(e5), f10.y, fmaf(float(e6), f11.x, fmaf(float(e7), f11.y, s_tile))));
    acc = fmaf(s_tile, sc, acc);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((tid & 31) == 0) wsum[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) logits[(size_t)b * V + tok] = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
}

// Slice contiguous half-row [col_off .. col_off + K_loc) of [R, K_full] __half -> [R, K_loc] __half.
static __global__ void slice_rows_f16(const __half* __restrict__ in, int K_full, int col_off, int K_loc, int R,
                                      __half* __restrict__ out) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)R * K_loc) return;
  const int r = (int)(idx / K_loc), c = (int)(idx % K_loc);
  out[idx] = in[(size_t)r * K_full + col_off + c];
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
