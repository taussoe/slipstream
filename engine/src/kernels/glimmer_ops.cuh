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

// ---- Tensor-core prefill attention (HD = 128, G = 16, PF_Q = 48 = 3 rows * 16 heads) -------------------------------
constexpr int PF_Q = 48, PF_MT = PF_Q / 16, PF_CH = 32, PF_LD = ATT_HD + 8, PF_PLD = PF_CH + 8;
constexpr size_t PF_SMEM = (size_t)(PF_Q * PF_LD + 2 * 2 * PF_CH * PF_LD) * 2
                           + (size_t)PF_Q * PF_CH * 4
                           + 3 * (size_t)PF_Q * 4;

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}

template <bool SWA>
static __global__ void __launch_bounds__(128) attn_prefill_tc(const float* __restrict__ q, const float* __restrict__ gate,
                                                              const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                              const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps,
                                                              const int* __restrict__ pos, int R, int qh, int kvh,
                                                              __half* __restrict__ o16) {
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* qs = reinterpret_cast<__half*>(smraw);                  // [PF_Q][PF_LD]
  __half* ks = qs + PF_Q * PF_LD;                                 // [2][PF_CH][PF_LD]
  __half* vs = ks + 2 * PF_CH * PF_LD;                            // [2][PF_CH][PF_LD]
  float* ss = reinterpret_cast<float*>(vs + 2 * PF_CH * PF_LD);   // [PF_Q][PF_CH]
  __half* ps = reinterpret_cast<__half*>(ss);                     // [PF_Q][PF_PLD]
  float* mrow = ss + PF_Q * PF_CH;
  float* lrow = mrow + PF_Q;
  float* alpha = lrow + PF_Q;
  const int G = qh / kvh, rows = PF_Q / G, r0 = blockIdx.x * rows, kv = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rl = min(R, r0 + rows) - 1;
  const int n = pos[rl] + 1, nch = (n + PF_CH - 1) / PF_CH;
  const int c0 = SWA ? max(0, (pos[r0] - (SWA_WIN - 1)) / PF_CH) : 0;
  const int slot = row_slot(pos, r0);
  const int* pt = SWA ? nullptr : (kv_pt + (size_t)slot * kv_maxpg);
  const size_t swa_slot_off = SWA ? (size_t)slot * SWA_RING * kvh * ATT_HD : 0;

  auto stage = [&](int c) {
    __half* kd = ks + (c & 1) * PF_CH * PF_LD;
    __half* vd = vs + (c & 1) * PF_CH * PF_LD;
    const int tok0 = c * PF_CH;
    const size_t base = SWA ? swa_slot_off : ((size_t)(tok0 < n ? pt[tok0 >> KV_PG_SHIFT] : pt[0]) * kv_ps);
    for (int i = tid; i < PF_CH * (ATT_HD / 8); i += 128) {
      const int j = i / (ATT_HD / 8), pc = i % (ATT_HD / 8), tok = tok0 + j;
      const bool ok = tok < n;
      const int idx = ok ? (SWA ? (tok & SWA_RING_MASK) : (tok & KV_PG_MASK)) : 0;
      const size_t src = base + ((size_t)idx * kvh + kv) * ATT_HD + pc * 8;
      fp4::cp_async16(kd + j * PF_LD + pc * 8, kc + src, ok ? 16 : 0);
      fp4::cp_async16(vd + j * PF_LD + pc * 8, vc + src, ok ? 16 : 0);
    }
    fp4::cp_async_commit();
  };
  if (c0 < nch) stage(c0);
  for (int i = tid; i < PF_Q * ATT_HD; i += 128) {
    const int qi = i / ATT_HD, d = i % ATT_HD, r = r0 + qi / G;
    qs[qi * PF_LD + d] = __float2half(r < R ? q[((size_t)r * qh + kv * G + qi % G) * ATT_HD + d] : 0.f);
  }
  if (tid < PF_Q) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[PF_MT][4][4];   // O: m-tile x this warp's 32 dims (4 n8 tiles; 4 warps * 32 = 128)
#pragma unroll
  for (int m = 0; m < PF_MT; m++)
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][i][e] = 0.f;
  const uint32_t qb = (uint32_t)__cvta_generic_to_shared(qs);
  const int mi = lane >> 3, rr = lane & 7;
  constexpr int QW = PF_Q / 4;

  for (int c = c0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __half* kt = ks + (c & 1) * PF_CH * PF_LD;
    const __half* vt = vs + (c & 1) * PF_CH * PF_LD;
    {   // S: warp w -> tokens 8w..8w+7, k = 128 (8 steps of 16 = 4 pairs)
      float s4[PF_MT][4] = {};
      const uint32_t kb = (uint32_t)__cvta_generic_to_shared(kt + (w * 8 + rr) * PF_LD + (mi & 1) * 8);
#pragma unroll
      for (int k = 0; k < ATT_HD / 16; k += 2) {
        uint32_t b0, b1, b2, b3;
        ldsm4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
#pragma unroll
        for (int m = 0; m < PF_MT; m++) {
          uint32_t a0[4], a1[4];
          const uint32_t qp = qb + (uint32_t)(((m * 16 + (mi & 1) * 8 + rr) * PF_LD) * 2);
          ldsm4(qp + (uint32_t)((k * 16 + (mi >> 1) * 8) * 2), a0[0], a0[1], a0[2], a0[3]);
          ldsm4(qp + (uint32_t)(((k + 1) * 16 + (mi >> 1) * 8) * 2), a1[0], a1[1], a1[2], a1[3]);
          fp4::mma16816(s4[m], a0, b0, b1);
          fp4::mma16816(s4[m], a1, b2, b3);
        }
      }
#pragma unroll
      for (int m = 0; m < PF_MT; m++) {
        float* sr = ss + (m * 16 + g) * PF_CH + w * 8 + 2 * t;
        sr[0] = s4[m][0] * ATT_SCALE; sr[1] = s4[m][1] * ATT_SCALE;
        sr[8 * PF_CH] = s4[m][2] * ATT_SCALE; sr[8 * PF_CH + 1] = s4[m][3] * ATT_SCALE;
      }
    }
    __syncthreads();
    float sv[QW];
    const int tok = c * PF_CH + lane;
#pragma unroll
    for (int j = 0; j < QW; j++) {
      const int qi = w * QW + j, r = r0 + qi / G;
      const bool ok = r < R && tok <= pos[r] && (!SWA || (pos[r] - tok) < SWA_WIN);
      sv[j] = ok ? ss[qi * PF_CH + lane] : -INFINITY;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < QW; j++) {
      const int qi = w * QW + j;
      const float mo = mrow[qi], mn = fmaxf(mo, ops::warp_max(sv[j]));
      const __half ph = __float2half(mn == -INFINITY ? 0.f : __expf(sv[j] - mn));
      const float psum = ops::warp_sum(__half2float(ph));
      ps[qi * PF_PLD + lane] = ph;
      if (lane == 0) {
        const float a = mo == -INFINITY ? 0.f : __expf(mo - mn);
        alpha[qi] = a;
        lrow[qi] = lrow[qi] * a + psum;
        mrow[qi] = mn;
      }
    }
    __syncthreads();
    {   // O = alpha O + P V: warp w -> dims 32w..32w+31 (2 pairs of 16 dims)
      const uint32_t pb = (uint32_t)__cvta_generic_to_shared(ps);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(vt);
#pragma unroll
      for (int m = 0; m < PF_MT; m++) {
        const float a_lo = alpha[m * 16 + g], a_hi = alpha[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < 4; i++) { acc[m][i][0] *= a_lo; acc[m][i][1] *= a_lo; acc[m][i][2] *= a_hi; acc[m][i][3] *= a_hi; }
      }
#pragma unroll
      for (int k = 0; k < PF_CH / 16; k++) {
        uint32_t a[PF_MT][4];
#pragma unroll
        for (int m = 0; m < PF_MT; m++)
          ldsm4(pb + (uint32_t)((((m * 16 + (mi & 1) * 8 + rr) * PF_PLD + k * 16 + (mi >> 1) * 8)) * 2),
                a[m][0], a[m][1], a[m][2], a[m][3]);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int d0 = w * 32 + p * 16;
          uint32_t b0, b1, b2, b3;
          ldsm4t(vb + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * PF_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
#pragma unroll
          for (int m = 0; m < PF_MT; m++) {
            fp4::mma16816(acc[m][2 * p], a[m], b0, b1);
            fp4::mma16816(acc[m][2 * p + 1], a[m], b2, b3);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < PF_MT; m++) {
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int qi = m * 16 + g + hf * 8, r = r0 + qi / G;
      if (r >= R) continue;
      const float il = lrow[qi] > 0.f ? 1.f / lrow[qi] : 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int d = w * 32 + i * 8 + 2 * t;
        const size_t oi = ((size_t)r * qh + kv * G + qi % G) * ATT_HD + d;
        const float2 gt = *reinterpret_cast<const float2*>(gate + oi);
        *reinterpret_cast<__half2*>(o16 + oi) =
            __floats2half2_rn(acc[m][i][hf * 2] * il * ops::sigmoidf(gt.x), acc[m][i][hf * 2 + 1] * il * ops::sigmoidf(gt.y));
      }
    }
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
    attn_prefill_tc<SWA><<<dim3((R + PF_Q / G - 1) / (PF_Q / G), kvh), 128, PF_SMEM, st>>>(
        q, gate, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, qh, kvh, out);
    return;
  }
  const int ns = att_nsplit(R, SWA);
  attn_part<SWA><<<dim3((R + rb - 1) / rb, ns, kvh), 128, ATT_SMEM, st>>>(
      q, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, rb, qh, kvh, ATT_SCALE, part);
  attn_combine<<<dim3(qh, R), 128, 0, st>>>(part, gate, R, ns, qh, out);
}

}  // namespace ve::glim
