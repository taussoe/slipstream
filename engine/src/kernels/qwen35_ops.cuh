#pragma once
// Kernels of the Qwen3.5-family dense model (models/qwen35.cu, research/22).
// The GDN and q/k-prep kernels are shared with Qwen4Exp (kernels/qwen4exp_ops.cuh, kernels/gdn.cuh); this file
// holds what a single-stream dense model needs: the residual add + RMSNorm (with the all-reduce finish), SwiGLU,
// dense causal GQA attention over the KV cache, and the MTP input stage.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "comm/comm_dev.cuh"
#include "kernels/fp4_gemm.cuh"   // fp4::mma16816, cp.async helpers
#include "kernels/kv_quant.cuh"
#include "kernels/ops.cuh"
#include "kernels/qwen4exp_ops.cuh"
#include "kernels/seq.cuh"

namespace ve::q35 {

// ---- residual add + next RMSNorm (+ all-reduce finish). grid R, block 256; D = 256 * PER.
//   y_r = local partial (+ peer partial in rank order when cf.ctrl); h[r] += y_r (y == nullptr: no add);
//   xn[r] = f16(h * rsqrt(mean(h^2) + eps) * (1 + norm_w))   (norm_w == nullptr: no norm)
// y_sum (trace only): the summed y.
template <int PER>
static __global__ void add_norm(float* __restrict__ h, const float* __restrict__ y, CommFinish cf, const float* __restrict__ norm_w,
                                __half* __restrict__ xn, float eps, float* __restrict__ y_sum) {
  constexpr int D = PER * 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float* hr = h + (size_t)r * D;
  float hv[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    float v = hr[i];
    if (y) {
      float yv = y[(size_t)r * D + i];
      if (rem) {
        if (cf.f16)   // both partials as f16 (what each rank sent), summed in fp32 in rank order
          yv = comm_sum(cf, __half2float(__float2half_rn(yv)), __half2float(reinterpret_cast<const __half*>(rem)[(size_t)r * D + i]));
        else
          yv = comm_sum(cf, yv, rem[(size_t)r * D + i]);
      }
      if (y_sum) y_sum[(size_t)r * D + i] = yv;
      v += yv;
      hr[i] = v;
    }
    hv[j] = v;
    ss += v * v;
  }
  if (cf.ctrl) comm_finish_end(cf, seq);
  if (!norm_w) return;
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    xn[(size_t)r * D + i] = __float2half(hv[j] * inv * (1.f + norm_w[i]));
  }
}

// ---- out[r] = x[r] * rsqrt(mean(x^2) + eps) * (1 + w), fp32 (the final-normed hidden rows the MTP head reads).
// grid R, block 256
static __global__ void rms_f32(const float* __restrict__ x, const float* __restrict__ w, int D, float eps, float* __restrict__ out) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t)blockIdx.x * D + i] = xr[i] * inv * (1.f + w[i]);
}

// ---- SwiGLU: out[r][i] = f16(silu(gu[r][i]) * gu[r][I + i]) for gu = [gate | up] rows of width 2I. grid (I/256, R)
static __global__ void silu_mul(const float* __restrict__ gu, int I, __half* __restrict__ out) {
  const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I) return;
  const float* g = gu + (size_t)r * 2 * I;
  out[(size_t)r * I + i] = __float2half(ops::siluf(g[i]) * g[I + i]);
}

// ---- MTP input: xcat[r] = [f16((1 + wE) * rms(embed[tok[r]])) | f16((1 + wH) * rms(x))], width 2D, where x = hsrc[r]
// (the main model's last residual) or, with wF, its final-normed form (1 + wF) * rms(hsrc[r]). grid R, block 256
static __global__ void mtp_input(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, const float* __restrict__ wE,
                                 const float* __restrict__ hsrc, const float* __restrict__ wF, const float* __restrict__ wH, int D,
                                 float eps, __half* __restrict__ xcat) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* e = E + (size_t)tok[r] * D;
  const float* hs = hsrc + (size_t)r * D;
  float se = 0.f, shh = 0.f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float a = __bfloat162float(e[i]), b = hs[i];
    se += a * a; shh += b * b;
  }
  const float ie = rsqrtf(ops::block_sum(se, sh) / D + eps);
  float i0 = 1.f, ih = rsqrtf(ops::block_sum(shh, sh) / D + eps);
  if (wF) {   // the hidden branch takes the final-normed row: its own RMS over (1 + wF) * rms(h)
    i0 = ih;
    float s2 = 0.f;
    for (int i = tid; i < D; i += blockDim.x) {
      const float v = hs[i] * i0 * (1.f + wF[i]);
      s2 += v * v;
    }
    ih = rsqrtf(ops::block_sum(s2, sh) / D + eps);
  }
  __half* o = xcat + (size_t)r * 2 * D;
  for (int i = tid; i < D; i += blockDim.x) {
    const float hv = wF ? hs[i] * i0 * (1.f + wF[i]) : hs[i];
    o[i] = __float2half(__bfloat162float(e[i]) * ie * (1.f + wE[i]));
    o[D + i] = __float2half(hv * ih * (1.f + wH[i]));
  }
}

// ---- dense causal GQA attention (paged KV pool, flash-decoding splits), head dim 256 -------------------------------
// Pages of KV_PG = 512 positions per layer: kcache / vcache layout [layer][page][KV_PG][kvh][256] f16 (kv_ps halves per
// page). Per-slot page table kv_pt[slot * kv_maxpg + (pos >> KV_PG_SHIFT)] gives the physical page index.
// Because ATT_T = 32 and PF_CH = 32 divide KV_PG = 512, every 32-token tile lies inside a single page (one lookup per tile).
constexpr int ATT_HD = 256, ATT_T = 32, ATT_Q = 48, ATT_KLD = ATT_HD + 2;   // K/V smem row stride (halves): conflict-free
constexpr int ATT_PART = ATT_HD + 2;
constexpr int KV_PG = 512, KV_PG_SHIFT = 9, KV_PG_MASK = KV_PG - 1;
constexpr size_t ATT_SMEM = (size_t)ATT_Q * ATT_HD * 4 + 2 * (size_t)ATT_T * ATT_KLD * 2 + (size_t)ATT_Q * ATT_T * 4 +
                            3 * (size_t)ATT_Q * 4;

// ---- QSA prep into paged KV cache: q (RMSNorm(1+q_norm) + MRoPE), gates, k (normed + roped) and v -> paged cache.
// grid (qh + kvh, R), block 256
static __global__ void qsa_prep_paged(q4::Q4Dims dm, const float* __restrict__ qg, const float* __restrict__ kp,
                                      const float* __restrict__ vp, const float* __restrict__ q_norm,
                                      const float* __restrict__ k_norm, const int* __restrict__ pos,
                                      const float* __restrict__ inv_freq, float eps, float* __restrict__ q_out,
                                      float* __restrict__ gate_out, __half* __restrict__ kcache, __half* __restrict__ vcache,
                                      const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps, bool mrope = true) {
  __shared__ float sh[32];
  __shared__ float x[ATT_HD];
  const int hb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, p = pos[r];
  const bool is_q = hb < dm.qh;
  const float* src = is_q ? qg + (size_t)r * dm.qh * 2 * ATT_HD + hb * 2 * ATT_HD
                          : kp + ((size_t)r * dm.kvh + (hb - dm.qh)) * ATT_HD;
  const float v = src[tid];
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / ATT_HD + eps);
  x[tid] = v * inv * (1.f + (is_q ? q_norm : k_norm)[tid]);
  __syncthreads();
  q4::rope64(x, row_rope(pos, r, p, mrope), tid, inv_freq);
  __syncthreads();
  if (is_q) {
    q_out[((size_t)r * dm.qh + hb) * ATT_HD + tid] = x[tid];
    gate_out[((size_t)r * dm.qh + hb) * ATT_HD + tid] = src[ATT_HD + tid];
  } else {
    const int kv = hb - dm.qh;
    const int pg = kv_pt[(size_t)row_slot(pos, r) * kv_maxpg + (p >> KV_PG_SHIFT)];
    const size_t c = (size_t)pg * kv_ps + ((size_t)(p & KV_PG_MASK) * dm.kvh + kv) * ATT_HD + tid;
    kcache[c] = __float2half(x[tid]);
    vcache[c] = __float2half(vp[((size_t)r * dm.kvh + kv) * ATT_HD + tid]);
  }
}

__device__ __forceinline__ int att_chunk(int n, int nsplit) {   // positions per split for n positions
  const int c = (n + nsplit - 1) / nsplit;
  return (c + ATT_T - 1) / ATT_T * ATT_T;
}

static __global__ void __launch_bounds__(256) attn_part(const float* __restrict__ q, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, const int* __restrict__ kv_pt, int kv_maxpg,
                                                        size_t kv_ps, const int* __restrict__ pos,
                                                        int R, int rb, int qh, int kvh, float scale, float* __restrict__ part) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);                                   // [ATT_Q][256]
  __half* ks = reinterpret_cast<__half*>(qs + ATT_Q * ATT_HD);                  // [ATT_T][ATT_KLD]
  __half* vs = ks + ATT_T * ATT_KLD;                                            // [ATT_T][ATT_KLD]
  float* sc = reinterpret_cast<float*>(vs + ATT_T * ATT_KLD);                   // [ATT_Q][ATT_T]
  float* mrun = sc + ATT_Q * ATT_T;                                             // [ATT_Q]
  float* lrun = mrun + ATT_Q;
  float* fac = lrun + ATT_Q;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = qh / kvh, kv = blockIdx.z, s = blockIdx.y, nsplit = gridDim.y;
  const int r0 = blockIdx.x * rb, r1 = min(R, r0 + rb);
  for (int ra = r0; ra < r1;) {   // runs of rows of one slot
    const int slot = row_slot(pos, ra);
    int rz = ra + 1;
    while (rz < r1 && row_slot(pos, rz) == slot) rz++;
    const int nr = rz - ra, Q = nr * G;
    const int P = pos[rz - 1];   // the run's last (largest) position
    const int ch = att_chunk(P + 1, nsplit), t0 = s * ch, t1 = min(P + 1, t0 + ch);
    // queries of the run: query i = (row ra + i / G, head kv * G + i % G)
    __syncthreads();
    for (int i = tid; i < Q * ATT_HD; i += 256) {
      const int qi = i / ATT_HD, d = i % ATT_HD;
      qs[i] = q[((size_t)(ra + qi / G) * qh + kv * G + qi % G) * ATT_HD + d] * scale;
    }
    if (tid < Q) { mrun[tid] = -INFINITY; lrun[tid] = 0.f; }
    float acc[ATT_Q];
#pragma unroll
    for (int i = 0; i < ATT_Q; i++) acc[i] = 0.f;
    const int* pt = kv_pt + (size_t)slot * kv_maxpg;
    for (int ta = t0; ta < t1; ta += ATT_T) {
      const int tn = min(ATT_T, t1 - ta);
      const int pg = pt[ta >> KV_PG_SHIFT];
      const __half* kb = kc + (size_t)pg * kv_ps + ((size_t)(ta & KV_PG_MASK) * kvh + kv) * ATT_HD;
      const __half* vb = vc + (size_t)pg * kv_ps + ((size_t)(ta & KV_PG_MASK) * kvh + kv) * ATT_HD;
      __syncthreads();   // previous tile consumed (and the queries staged)
      for (int i = tid; i < ATT_T * (ATT_HD / 2); i += 256) {   // K and V tile, half2 per thread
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
      // scores: lane = token, warp w takes queries w, w + 8, ...
      for (int qi = warp; qi < Q; qi += 8) {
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
        const float sv = (lane < tn && ta + lane <= p) ? d : -INFINITY;
        // online softmax update of query qi with this tile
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
      // o[q][d] = o[q][d] * fac[q] + sum_t p[q][t] v[t][d]; thread = dim d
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
    // partials of the run's queries (rows without any position in this split: m = -inf, l = 0, o = 0)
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

// merge of the splits of row r, head h; out = f16(o / l * sigmoid(gate)). grid (qh, R), block 256
static __global__ void attn_combine(const float* __restrict__ part, const float* __restrict__ gate, const int* __restrict__ pos,
                                    int R, int nsplit, int qh, __half* __restrict__ out) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  // the splits that hold positions of row r: those of its run's chunking up to pos[r] (later ones are empty for it)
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
  out[i] = __float2half(o / l * ops::sigmoidf(gate[i]));
}

// ---- prefill attention on f16 tensor cores (R > 64 rows of one sequence) -------------------------------------------
// One CTA per (group of PF_Q / G consecutive rows, kv head): the PF_Q = 48 queries (rows x the G q heads of the kv
// head) share every K/V row it reads. It walks positions 0..(the group's last position) in chunks of PF_CH with an
// online softmax: S = q K^T / 16 (q as f16), P = exp(S - m) as f16, O += P V; row r masks positions > pos[r].
// Epilogue: o = O / l * sigmoid(gate) -> f16 [R][qh][256]. grid (ceil(R / (PF_Q / G)), kvh), block 128, PF_SMEM.
// Prefill only: decode and short chunks keep attn_part / attn_combine (fp32 q), so drafted == serial is unaffected.
constexpr int PF_Q = 48, PF_MT = PF_Q / 16, PF_CH = 32, PF_LD = ATT_HD + 8, PF_PLD = PF_CH + 8;
constexpr size_t PF_SMEM = (size_t)(PF_Q * PF_LD + 2 * 2 * PF_CH * PF_LD) * 2   // q, K/V double buffers (f16)
                           + (size_t)PF_Q * PF_CH * 4                           // scores (fp32); P (f16) aliases them
                           + 3 * (size_t)PF_Q * 4;                              // running max, sum, rescale

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}

static __global__ void __launch_bounds__(128) attn_prefill_tc(const float* __restrict__ q, const float* __restrict__ gate,
                                                              const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                              const int* __restrict__ kv_pt, int kv_maxpg, size_t kv_ps,
                                                              const int* __restrict__ pos, int R, int qh, int kvh,
                                                              __half* __restrict__ o16) {
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* qs = reinterpret_cast<__half*>(smraw);                 // [PF_Q][PF_LD]
  __half* ks = qs + PF_Q * PF_LD;                                 // [2][PF_CH][PF_LD]
  __half* vs = ks + 2 * PF_CH * PF_LD;                            // [2][PF_CH][PF_LD]
  float* ss = reinterpret_cast<float*>(vs + 2 * PF_CH * PF_LD);   // [PF_Q][PF_CH]
  __half* ps = reinterpret_cast<__half*>(ss);                     // [PF_Q][PF_PLD] (after the scores are read)
  float* mrow = ss + PF_Q * PF_CH;
  float* lrow = mrow + PF_Q;
  float* alpha = lrow + PF_Q;
  const int G = qh / kvh, rows = PF_Q / G, r0 = blockIdx.x * rows, kv = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rl = min(R, r0 + rows) - 1;                           // the group's last row
  const int n = pos[rl] + 1, nch = (n + PF_CH - 1) / PF_CH;
  const int* pt = kv_pt + (size_t)row_slot(pos, r0) * kv_maxpg;

  auto stage = [&](int c) {
    __half* kd = ks + (c & 1) * PF_CH * PF_LD;
    __half* vd = vs + (c & 1) * PF_CH * PF_LD;
    const int tok0 = c * PF_CH;
    const int pg = tok0 < n ? pt[tok0 >> KV_PG_SHIFT] : pt[0];
    const size_t base = (size_t)pg * kv_ps;
    for (int i = tid; i < PF_CH * (ATT_HD / 8); i += 128) {
      const int j = i / (ATT_HD / 8), pc = i % (ATT_HD / 8), tok = tok0 + j;
      const bool ok = tok < n;
      const size_t src = base + ((size_t)(ok ? (tok & KV_PG_MASK) : 0) * kvh + kv) * ATT_HD + pc * 8;
      fp4::cp_async16(kd + j * PF_LD + pc * 8, kc + src, ok ? 16 : 0);
      fp4::cp_async16(vd + j * PF_LD + pc * 8, vc + src, ok ? 16 : 0);
    }
    fp4::cp_async_commit();
  };
  if (nch > 0) stage(0);
  // query i = (row r0 + i / G, head kv * G + i % G); rows past R are zero (masked below)
  for (int i = tid; i < PF_Q * ATT_HD; i += 128) {
    const int qi = i / ATT_HD, d = i % ATT_HD, r = r0 + qi / G;
    qs[qi * PF_LD + d] = __float2half(r < R ? q[((size_t)r * qh + kv * G + qi % G) * ATT_HD + d] : 0.f);
  }
  if (tid < PF_Q) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[PF_MT][8][4];   // O: m-tile x this warp's 64 dims (8 n8 tiles)
#pragma unroll
  for (int m = 0; m < PF_MT; m++)
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][i][e] = 0.f;
  const uint32_t qb = (uint32_t)__cvta_generic_to_shared(qs);
  const int mi = lane >> 3, rr = lane & 7;
  constexpr int QW = PF_Q / 4;   // queries per warp in the softmax

  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __half* kt = ks + (c & 1) * PF_CH * PF_LD;
    const __half* vt = vs + (c & 1) * PF_CH * PF_LD;
    {   // S: warp w -> tokens 8w..8w+7 for all PF_MT m-tiles, k = 256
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
        sr[0] = s4[m][0] * 0.0625f; sr[1] = s4[m][1] * 0.0625f;
        sr[8 * PF_CH] = s4[m][2] * 0.0625f; sr[8 * PF_CH + 1] = s4[m][3] * 0.0625f;
      }
    }
    __syncthreads();
    // online softmax: warp w -> queries QW w .. QW w + QW - 1, lane = token; scores read first (P aliases them)
    float sv[QW];
    const int tok = c * PF_CH + lane;
#pragma unroll
    for (int j = 0; j < QW; j++) {
      const int qi = w * QW + j, r = r0 + qi / G;
      sv[j] = (r < R && tok <= pos[r]) ? ss[qi * PF_CH + lane] : -INFINITY;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < QW; j++) {
      const int qi = w * QW + j;
      const float mo = mrow[qi], mn = fmaxf(mo, ops::warp_max(sv[j]));
      const __half ph = __float2half(mn == -INFINITY ? 0.f : __expf(sv[j] - mn));
      const float psum = ops::warp_sum(__half2float(ph));   // l sums the f16 weights P V uses
      ps[qi * PF_PLD + lane] = ph;
      if (lane == 0) {
        const float a = mo == -INFINITY ? 0.f : __expf(mo - mn);
        alpha[qi] = a;
        lrow[qi] = lrow[qi] * a + psum;
        mrow[qi] = mn;
      }
    }
    __syncthreads();
    {   // O = alpha O + P V: warp w -> dims 64w..64w+63
      const uint32_t pb = (uint32_t)__cvta_generic_to_shared(ps);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(vt);
#pragma unroll
      for (int m = 0; m < PF_MT; m++) {
        const float a_lo = alpha[m * 16 + g], a_hi = alpha[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[m][i][0] *= a_lo; acc[m][i][1] *= a_lo; acc[m][i][2] *= a_hi; acc[m][i][3] *= a_hi; }
      }
#pragma unroll
      for (int k = 0; k < PF_CH / 16; k++) {
        uint32_t a[PF_MT][4];
#pragma unroll
        for (int m = 0; m < PF_MT; m++)
          ldsm4(pb + (uint32_t)((((m * 16 + (mi & 1) * 8 + rr) * PF_PLD + k * 16 + (mi >> 1) * 8)) * 2), a[m][0], a[m][1], a[m][2],
                a[m][3]);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int d0 = w * 64 + p * 16;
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
    __syncthreads();   // buffers (c & 1), scores / P are refilled next
  }
#pragma unroll
  for (int m = 0; m < PF_MT; m++) {
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int qi = m * 16 + g + hf * 8, r = r0 + qi / G;
      if (r >= R) continue;
      const float il = lrow[qi] > 0.f ? 1.f / lrow[qi] : 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int d = w * 64 + i * 8 + 2 * t;
        const size_t oi = ((size_t)r * qh + kv * G + qi % G) * ATT_HD + d;
        const float2 gt = *reinterpret_cast<const float2*>(gate + oi);
        *reinterpret_cast<__half2*>(o16 + oi) =
            __floats2half2_rn(acc[m][i][hf * 2] * il * ops::sigmoidf(gt.x), acc[m][i][hf * 2 + 1] * il * ops::sigmoidf(gt.y));
      }
    }
  }
}

// splits for a call of R rows: many for decode (few rows, long rows of positions), few for prefill chunks (the
// partials stay within ATT_PART_ROWS rows x splits)
constexpr int ATT_NSPLIT = 64, ATT_PART_ROWS = 4096;
inline int att_nsplit(int R) { return R >= ATT_PART_ROWS ? 1 : R <= 64 ? ATT_NSPLIT : ATT_PART_ROWS / R; }

// ---- FP8 E4M3 paged KV cache (VE_KV_QUANT=fp8): ~2x context capacity & 2x lower KV DRAM traffic ----
// Hybrid Attention-Sink Protection: prefix tokens p < KV_SINK_N (8) are ALSO stored lossless in FP16
// inside tiny per-slot sink buffers (ksink/vsink: [slots][KV_SINK_N][kvh][256]), eliminating long-context
// needle degradation at ~0 memory cost (< 2 MB total).
constexpr int KV_SINK_N = 8;
static __global__ void qsa_prep_paged_fp8(q4::Q4Dims dm, const float* __restrict__ qg, const float* __restrict__ kp,
                                          const float* __restrict__ vp, const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm, const int* __restrict__ pos,
                                          const float* __restrict__ inv_freq, float eps, float* __restrict__ q_out,
                                          float* __restrict__ gate_out, uint8_t* __restrict__ kcache8,
                                          uint8_t* __restrict__ vcache8, __half* __restrict__ kscale,
                                          __half* __restrict__ vscale, const int* __restrict__ kv_pt, int kv_maxpg,
                                          size_t kv_ps, size_t kv_sc_ps, bool mrope = true,
                                          __half* __restrict__ ksink = nullptr, __half* __restrict__ vsink = nullptr) {
  __shared__ float sh[32];
  __shared__ float x[ATT_HD];
  __shared__ float vs[ATT_HD];
  const int hb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, p = pos[r];
  const bool is_q = hb < dm.qh;
  const float* src = is_q ? qg + (size_t)r * dm.qh * 2 * ATT_HD + hb * 2 * ATT_HD
                          : kp + ((size_t)r * dm.kvh + (hb - dm.qh)) * ATT_HD;
  const float v = src[tid];
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / ATT_HD + eps);
  x[tid] = v * inv * (1.f + (is_q ? q_norm : k_norm)[tid]);
  __syncthreads();
  q4::rope64(x, row_rope(pos, r, p, mrope), tid, inv_freq);
  __syncthreads();
  if (is_q) {
    q_out[((size_t)r * dm.qh + hb) * ATT_HD + tid] = x[tid];
    gate_out[((size_t)r * dm.qh + hb) * ATT_HD + tid] = src[ATT_HD + tid];
    return;
  }
  const int kv = hb - dm.qh;
  const float vv = vp[((size_t)r * dm.kvh + kv) * ATT_HD + tid];
  vs[tid] = vv;
  // Block-wide amax for K and V (256 threads = 8 warps)
  float kam = fabsf(x[tid]), vam = fabsf(vv);
  for (int o = 16; o; o >>= 1) {
    kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, o));
    vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, o));
  }
  if ((tid & 31) == 0) { sh[tid >> 5] = kam; sh[16 + (tid >> 5)] = vam; }
  __syncthreads();
  if (tid < 32) {
    kam = tid < 8 ? sh[tid] : 0.f;
    vam = tid < 8 ? sh[16 + tid] : 0.f;
    for (int o = 4; o; o >>= 1) {
      kam = fmaxf(kam, __shfl_xor_sync(0xffffffffu, kam, o));
      vam = fmaxf(vam, __shfl_xor_sync(0xffffffffu, vam, o));
    }
    if (tid == 0) { sh[0] = kam > 0.f ? kam / 448.f : 1.f; sh[1] = vam > 0.f ? vam / 448.f : 1.f; }
  }
  __syncthreads();
  const float ksc = sh[0], vsc = sh[1];
  const float kinv = 1.f / ksc, vinv = 1.f / vsc;
  const int slot = row_slot(pos, r);
  const int pg = kv_pt[(size_t)slot * kv_maxpg + (p >> KV_PG_SHIFT)];
  if (p < KV_SINK_N && ksink && vsink) {
    const size_t so = (((size_t)slot * KV_SINK_N + p) * dm.kvh + kv) * ATT_HD + tid;
    ksink[so] = __float2half(x[tid]);
    vsink[so] = __float2half(vs[tid]);
  }
  const size_t sc_idx = (size_t)pg * kv_sc_ps + (size_t)(p & KV_PG_MASK) * dm.kvh + kv;
  if (tid == 0) {
    kscale[sc_idx] = __float2half(ksc);
    vscale[sc_idx] = __float2half(vsc);
  }
  if ((tid & 1) == 0) {
    const size_t c = (size_t)pg * kv_ps + ((size_t)(p & KV_PG_MASK) * dm.kvh + kv) * ATT_HD + tid;
    *reinterpret_cast<uint16_t*>(kcache8 + c) = ve::kvq::pack_e4m3x2(x[tid] * kinv, x[tid + 1] * kinv);
    *reinterpret_cast<uint16_t*>(vcache8 + c) = ve::kvq::pack_e4m3x2(vs[tid] * vinv, vs[tid + 1] * vinv);
  }
}

static __global__ void __launch_bounds__(256) attn_part_fp8(const float* __restrict__ q, const uint8_t* __restrict__ kc8,
                                                            const uint8_t* __restrict__ vc8, const __half* __restrict__ ksc,
                                                            const __half* __restrict__ vsc, const int* __restrict__ kv_pt,
                                                            int kv_maxpg, size_t kv_ps, size_t kv_sc_ps,
                                                            const int* __restrict__ pos, int R, int rb, int qh, int kvh,
                                                            float scale, float* __restrict__ part,
                                                            const __half* __restrict__ ksink = nullptr,
                                                            const __half* __restrict__ vsink = nullptr) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);
  __half* ks = reinterpret_cast<__half*>(qs + ATT_Q * ATT_HD);
  __half* vs = ks + ATT_T * ATT_KLD;
  float* sc = reinterpret_cast<float*>(vs + ATT_T * ATT_KLD);
  float* mrun = sc + ATT_Q * ATT_T;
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
    const int ch = att_chunk(P + 1, nsplit), t0 = s * ch, t1 = min(P + 1, t0 + ch);
    __syncthreads();
    for (int i = tid; i < Q * ATT_HD; i += 256) {
      const int qi = i / ATT_HD, d = i % ATT_HD;
      qs[i] = q[((size_t)(ra + qi / G) * qh + kv * G + qi % G) * ATT_HD + d] * scale;
    }
    if (tid < Q) { mrun[tid] = -INFINITY; lrun[tid] = 0.f; }
    float acc[ATT_Q];
#pragma unroll
    for (int i = 0; i < ATT_Q; i++) acc[i] = 0.f;
    const int* pt = kv_pt + (size_t)slot * kv_maxpg;
    for (int ta = t0; ta < t1; ta += ATT_T) {
      const int tn = min(ATT_T, t1 - ta);
      const int pg = pt[ta >> KV_PG_SHIFT];
      const uint8_t* kb = kc8 + (size_t)pg * kv_ps + ((size_t)(ta & KV_PG_MASK) * kvh + kv) * ATT_HD;
      const uint8_t* vb = vc8 + (size_t)pg * kv_ps + ((size_t)(ta & KV_PG_MASK) * kvh + kv) * ATT_HD;
      const __half* ksb = ksc + (size_t)pg * kv_sc_ps + (size_t)(ta & KV_PG_MASK) * kvh + kv;
      const __half* vsb = vsc + (size_t)pg * kv_sc_ps + (size_t)(ta & KV_PG_MASK) * kvh + kv;
      __syncthreads();
      for (int i = tid; i < ATT_T * (ATT_HD / 2); i += 256) {
        const int t = i / (ATT_HD / 2), d2 = i % (ATT_HD / 2);
        __half2 kv2 = __float2half2_rn(0.f), vv2 = kv2;
        if (t < tn) {
          const int abs_t = ta + t;
          if (abs_t < KV_SINK_N && ksink && vsink) {
            const size_t so = (((size_t)slot * KV_SINK_N + abs_t) * kvh + kv) * ATT_HD + 2 * d2;
            kv2 = *reinterpret_cast<const __half2*>(ksink + so);
            vv2 = *reinterpret_cast<const __half2*>(vsink + so);
          } else {
            const size_t o = (size_t)t * kvh * ATT_HD + 2 * d2;
            const float ks_val = __half2float(ksb[(size_t)t * kvh]);
            const float vs_val = __half2float(vsb[(size_t)t * kvh]);
            const float2 kf = ve::kvq::dequant_e4m3x2(*reinterpret_cast<const uint16_t*>(kb + o), ks_val);
            const float2 vf = ve::kvq::dequant_e4m3x2(*reinterpret_cast<const uint16_t*>(vb + o), vs_val);
            kv2 = __floats2half2_rn(kf.x, kf.y);
            vv2 = __floats2half2_rn(vf.x, vf.y);
          }
        }
        *reinterpret_cast<__half2*>(ks + t * ATT_KLD + 2 * d2) = kv2;
        *reinterpret_cast<__half2*>(vs + t * ATT_KLD + 2 * d2) = vv2;
      }
      __syncthreads();
      for (int qi = warp; qi < Q; qi += 8) {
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
        const float sv = (lane < tn && ta + lane <= p) ? d : -INFINITY;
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

inline void launch_attn_fp8(cudaStream_t st, int R, const float* q, const float* gate, const uint8_t* kc8,
                            const uint8_t* vc8, const __half* ksc, const __half* vsc, const int* kv_pt, int kv_maxpg,
                            size_t kv_ps, size_t kv_sc_ps, const int* pos, int qh, int kvh, float* part, __half* out,
                            const __half* ksink = nullptr, const __half* vsink = nullptr) {
  const int G = qh / kvh, rb = ATT_Q / G > 0 ? ATT_Q / G : 1, ns = att_nsplit(R);
  attn_part_fp8<<<dim3((R + rb - 1) / rb, ns, kvh), 256, ATT_SMEM, st>>>(q, kc8, vc8, ksc, vsc, kv_pt, kv_maxpg, kv_ps,
                                                                         kv_sc_ps, pos, R, rb, qh, kvh, 0.0625f, part,
                                                                         ksink, vsink);
  attn_combine<<<dim3(qh, R), 256, 0, st>>>(part, gate, pos, R, ns, qh, out);
}

// tc: prefill chunks on tensor cores (attn_prefill_tc; one sequence, G dividing PF_Q)
inline void launch_attn(cudaStream_t st, int R, const float* q, const float* gate, const __half* kc, const __half* vc,
                        const int* kv_pt, int kv_maxpg, size_t kv_ps,
                        const int* pos, int qh, int kvh, float* part, __half* out, bool tc = false) {
  const int G = qh / kvh, rb = ATT_Q / G > 0 ? ATT_Q / G : 1, ns = att_nsplit(R);
  if (tc) {
    attn_prefill_tc<<<dim3((R + PF_Q / G - 1) / (PF_Q / G), kvh), 128, PF_SMEM, st>>>(q, gate, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, qh, kvh, out);
    return;
  }
  attn_part<<<dim3((R + rb - 1) / rb, ns, kvh), 256, ATT_SMEM, st>>>(q, kc, vc, kv_pt, kv_maxpg, kv_ps, pos, R, rb, qh, kvh, 0.0625f, part);
  attn_combine<<<dim3(qh, R), 256, 0, st>>>(part, gate, pos, R, ns, qh, out);
}

}  // namespace ve::q35
