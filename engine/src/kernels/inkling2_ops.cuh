#pragma once
// Native CUDA kernels for thinkingmachines/Inkling-2-Mini (model_type `inkling2_loop`).
// Architecture highlights:
//   - No RoPE: learned input-dependent relative-position bias (d_rel=16 -> rel_extent=1024) + causal short convs (K=4)
//   - Hybrid SWA (window 1024, 20 physical layers) + Full attention (4 physical layers: 5, 11, 17, 23)
//   - Native 3-pass recurrence over core layers 6..17 (48 effective cache visits) with cross-pass AttnRes + MessageGate
//   - Block Attention Residuals (block size 6, unweighted RMSNorm on K and V)
//   - Per-token attention sinks, L2 norm clipping on Q/K/R, log-position scaling on Full Q/R, unweighted V RMSNorm
//   - 128-expert top-8 MoE with softcapped SwiGLU (4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)):
//       layers 0..19 in native NVFP4 (mma.m16n8k64), layers 20..23 in native MXFP8 (mma.m16n8k32)
//   - Final logit softcapping (30 * tanh(x / 30)) over unpadded_vocab_size = 200058
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/fp4_gemm.cuh"
#include "kernels/fp8_gemm.cuh"
#include "kernels/moe_grouped.cuh"
#include "kernels/ops.cuh"
#include "kernels/seq.cuh"

namespace ve::ink2 {

constexpr int D = 2304;
constexpr int NH = 24;
constexpr int NKV = 8;
constexpr int HD = 128;
constexpr int GQA = 3;
constexpr int D_REL = 16;
constexpr int REL_EXT = 1024;
constexpr int SWA_WIN = 1024;
constexpr int SWA_RING = 2048;       // power-of-2 ring buffer for SWA KV (>= SWA_WIN + MAX_ROWS_CHUNK safety)
constexpr int NE = 128;
constexpr int TOPK = 8;
constexpr int INTER = 1152;
constexpr int KCONV = 4;
constexpr int CONV_PAST = 3;
constexpr int GATE_RANK = 64;
constexpr int N_PHYS = 24;
constexpr int CORE_START = 6;
constexpr int CORE_END = 18;
constexpr int N_LOOP = 12;
constexpr int N_PASSES = 3;
constexpr int N_VISITS = 48;         // 6 + 12*3 + 6
constexpr int N_FULL_VISITS = 8;     // visits 5, 11, 17, 29, 35, 41, 47 -> wait: mapped explicitly by table!
constexpr int N_SWA_VISITS = 40;
constexpr int MAX_R_DEC = 16;        // max speculative rows per slot (for sconv staging)
constexpr int UNPADDED_VOCAB = 200058;
constexpr int PADDED_VOCAB = 200064; // multiple of 64 for f16w GEMM
constexpr float EPS = 1e-6f;
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float ROUTE_SCALE = 8.0f;
constexpr float LOGIT_SOFTCAP = 30.0f;
constexpr float LOG_SCALE_FLOOR = 8192.0f;
constexpr float LOG_SCALE_ALPHA = 0.1f;

// ---- Embed lookup + weighted RMSNorm -> fp32 [R, D]. grid R, block 256 (D = 9 * 256)
static __global__ void embed_rms_norm(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok,
                                      const float* __restrict__ w, float* __restrict__ out) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* row = E + (size_t)tok[r] * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = __bfloat162float(row[tid + j * 256]);
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
  float* dst = out + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    dst[i] = v[j] * inv * w[i];
  }
}

// ---- Weighted RMSNorm fp32 -> f16 (plain w[i], NOT 1 + w[i]). grid R, block 256
static __global__ void rms_norm_f16(const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ out) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = xr[tid + j * 256];
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
  __half* dst = out + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    dst[i] = __float2half(v[j] * inv * w[i]);
  }
}

// ---- Weighted RMSNorm fp32 -> both fp32 (for FP32 router) and f16 (for MoE experts). grid R, block 256
static __global__ void rms_norm_f32_f16(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ out32, __half* __restrict__ out16) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = xr[tid + j * 256];
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
  float* d32 = out32 + (size_t)r * D;
  __half* d16 = out16 + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    const float y = v[j] * inv * w[i];
    d32[i] = y;
    d16[i] = __float2half(y);
  }
}

// ---- Block Attention Residual mix: M inputs (blocks[0..M-2], cur) each unweighted-RMSNorm'd for both K and V,
// attended by Q learned queries (Q = 1, 3, or 4) with scale 1/sqrt(D).
// Output: out[q * R * D + r * D + d] (contiguous [Q][R][D] fp32!). grid R, block 256.
struct MixPtrs {
  const float* p[5];
};

template <int M, int Q>
static __global__ void attn_res_mix(MixPtrs in, const float* __restrict__ query, int R, float* __restrict__ out) {
  constexpr int PER = D / 256;
  static_assert(M >= 1 && M <= 5 && Q >= 1 && Q <= 4, "bounds");
  __shared__ float sh[32];
  __shared__ float probs[Q][M];
  const int r = blockIdx.x, tid = threadIdx.x;
  const size_t roff = (size_t)r * D;
  float nv[M][PER];
#pragma unroll
  for (int m = 0; m < M; m++) {
    const float* src = in.p[m] + roff;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; j++) {
      nv[m][j] = src[tid + j * 256];
      ss += nv[m][j] * nv[m][j];
    }
    const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
#pragma unroll
    for (int j = 0; j < PER; j++) nv[m][j] *= inv;
  }
  constexpr float scale = 1.f / 48.f;  // sqrtf(2304) == 48.0 exact!
#pragma unroll
  for (int q = 0; q < Q; q++) {
    const float* qr = query + (size_t)q * D;
    float sc[M];
    float mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < M; m++) {
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < PER; j++) dot = fmaf(qr[tid + j * 256], nv[m][j], dot);
      sc[m] = ops::block_sum(dot, sh) * scale;
      mx = fmaxf(mx, sc[m]);
    }
    if (tid == 0) {
      float sum = 0.f;
#pragma unroll
      for (int m = 0; m < M; m++) { probs[q][m] = expf(sc[m] - mx); sum += probs[q][m]; }
      const float invs = 1.f / sum;
#pragma unroll
      for (int m = 0; m < M; m++) probs[q][m] *= invs;
    }
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < Q; q++) {
    float* dst = out + ((size_t)q * R + r) * D;
#pragma unroll
    for (int j = 0; j < PER; j++) {
      float acc = 0.f;
#pragma unroll
      for (int m = 0; m < M; m++) acc = fmaf(probs[q][m], nv[m][j], acc);
      dst[tid + j * 256] = acc;
    }
  }
}

// ---- MessageGate step 1: cat[unweighted_rms(x), unweighted_rms(msg)] -> f16 [R, 2*D]. grid R, block 256
static __global__ void msg_gate_cat(const float* __restrict__ x, const float* __restrict__ msg, __half* __restrict__ out) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  const float* mr = msg + (size_t)r * D;
  float vx[PER], vm[PER], sx = 0.f, sm = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    vx[j] = xr[i]; sx += vx[j] * vx[j];
    vm[j] = mr[i]; sm += vm[j] * vm[j];
  }
  const float ix = rsqrtf(ops::block_sum(sx, sh) / (float)D + EPS);
  const float im = rsqrtf(ops::block_sum(sm, sh) / (float)D + EPS);
  __half* dst = out + (size_t)r * 2 * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    dst[i] = __float2half(vx[j] * ix);
    dst[D + i] = __float2half(vm[j] * im);
  }
}

constexpr int CTRL_KSPLIT = 16;  // 2*D / 16 = 288 k16 tiles = 16 * 18 exact!

// ---- Parallel split-K f16w GEMM for ctrl.down (N=64, K=4608, R <= 8): 64 blocks (16 K-splits x 4 m16 tiles).
// Writes z_part[((r * CTRL_KSPLIT + ks) * GATE_RANK) + n], deterministically reduced inside msg_gate_apply<true>.
template <int R>
static __global__ void __launch_bounds__(32) f16w_ctrl_down_splitk(
    const __half* __restrict__ w, int N, int K, const __half* __restrict__ x, float* __restrict__ z_part, float oscale) {
  static_assert(R <= 8, "direct path: one n8 tile");
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int ks = blockIdx.x, mt = blockIdx.y;
  const int KT = K / 16;  // 288
  const int k_per = KT / CTRL_KSPLIT;  // 18
  const int k_beg = ks * k_per, k_end = k_beg + k_per;
  const uint4* A = reinterpret_cast<const uint4*>(w) + (size_t)mt * KT * 32 + lane;
  const __half* xr = x + (size_t)(g < R ? g : 0) * K + 2 * t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = k_beg; k0 < k_end; k0 += 6) {
    uint4 a[6];
#pragma unroll
    for (int u = 0; u < 6; u++) a[u] = __ldcs(A + (size_t)(k0 + u) * 32);
#pragma unroll
    for (int u = 0; u < 6; u++) {
      const uint32_t b0 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16));
      const uint32_t b1 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16 + 8));
      fp4::mma16816(acc, reinterpret_cast<const uint32_t*>(&a[u]), b0, b1);
    }
  }
  const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = 2 * t, c1 = c0 + 1;
  if (c0 < R) {
    float* dst = z_part + ((size_t)c0 * CTRL_KSPLIT + ks) * N;
    dst[r0] = acc[0] * oscale;
    dst[r1] = acc[2] * oscale;
  }
  if (c1 < R) {
    float* dst = z_part + ((size_t)c1 * CTRL_KSPLIT + ks) * N;
    dst[r0] = acc[1] * oscale;
    dst[r1] = acc[3] * oscale;
  }
}

// ---- Higher-occupancy f16w GEMM (1 warp/block = N/16 blocks) for small-N projections (wk, wv: N=1024 -> 64 blocks).
// Bit-identical to f16w::gemm_direct<R>.
template <int R>
static __global__ void __launch_bounds__(32) f16w_gemm_direct_m16(
    const __half* __restrict__ w, int N, int K, const __half* __restrict__ x, float* __restrict__ y, float oscale) {
  static_assert(R <= 8, "direct path: one n8 tile");
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3, mt = blockIdx.x;
  const int KT = K / 16;
  const uint4* A = reinterpret_cast<const uint4*>(w) + (size_t)mt * KT * 32 + lane;
  const __half* xr = x + (size_t)(g < R ? g : 0) * K + 2 * t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < KT; k0 += 8) {
    uint4 a[8];
#pragma unroll
    for (int u = 0; u < 8; u++) if (k0 + u < KT) a[u] = __ldcs(A + (size_t)(k0 + u) * 32);
#pragma unroll
    for (int u = 0; u < 8; u++) {
      if (k0 + u >= KT) break;
      const uint32_t b0 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16));
      const uint32_t b1 = __ldg(reinterpret_cast<const unsigned*>(xr + (k0 + u) * 16 + 8));
      fp4::mma16816(acc, reinterpret_cast<const uint32_t*>(&a[u]), b0, b1);
    }
  }
  const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = 2 * t, c1 = c0 + 1;
  if (c0 < R) { y[(size_t)c0 * N + r0] = acc[0] * oscale; y[(size_t)c0 * N + r1] = acc[2] * oscale; }
  if (c1 < R) { y[(size_t)c1 * N + r0] = acc[1] * oscale; y[(size_t)c1 * N + r1] = acc[3] * oscale; }
}

// ---- MessageGate step 2: fg = tanh(W_forget @ z), gg = tanh(W_gain @ z), out = (1 - fg) * x + gg * msg.
// Parallel across D/64 = 36 blocks per row so all SMs stream W_forget/W_gain concurrently!
// If REDUCE_Z=true, z is [R, CTRL_KSPLIT, 64] and is deterministically summed in shared memory before dot products.
// grid (D/64, R), block 64.
template <bool REDUCE_Z>
static __global__ void __launch_bounds__(64) msg_gate_apply(
    const float* __restrict__ x, const float* __restrict__ msg, const float* __restrict__ z,
    const float* __restrict__ wf, const float* __restrict__ wg, float* __restrict__ out) {
  __shared__ float zs[GATE_RANK];
  const int tid = threadIdx.x, d = blockIdx.x * 64 + tid, r = blockIdx.y;
  if constexpr (REDUCE_Z) {
    float s = 0.f;
    const float* zp = z + (size_t)r * CTRL_KSPLIT * GATE_RANK + tid;
#pragma unroll
    for (int ks = 0; ks < CTRL_KSPLIT; ks++) s += zp[ks * GATE_RANK];
    zs[tid] = s;
  } else {
    zs[tid] = z[(size_t)r * GATE_RANK + tid];
  }
  __syncthreads();
  const float* wfd = wf + (size_t)d * GATE_RANK;
  const float* wgd = wg + (size_t)d * GATE_RANK;
  float sf = 0.f, sg = 0.f;
#pragma unroll
  for (int k = 0; k < GATE_RANK; k += 4) {
    const float4 f4 = *reinterpret_cast<const float4*>(wfd + k);
    const float4 g4 = *reinterpret_cast<const float4*>(wgd + k);
    sf = fmaf(f4.x, zs[k], fmaf(f4.y, zs[k + 1], fmaf(f4.z, zs[k + 2], fmaf(f4.w, zs[k + 3], sf))));
    sg = fmaf(g4.x, zs[k], fmaf(g4.y, zs[k + 1], fmaf(g4.z, zs[k + 2], fmaf(g4.w, zs[k + 3], sg))));
  }
  const size_t idx = (size_t)r * D + d;
  out[idx] = (1.f - tanhf(sf)) * x[idx] + tanhf(sg) * msg[idx];
}

// ---- Exact FP32 small matrix-vector / matrix-matrix product: y[r, n] = dot(W[n, 0..D-1], x[r, 0..D-1]).
// Used for sink_proj (N=24), k/v_sconv_proj (N=32), and router (N=128).
// One warp per output (r, n): grid (ceil(N/8), R), block 256 (8 warps).
template <typename XType>
static __global__ void small_gemm_f32(const float* __restrict__ W, const XType* __restrict__ x, int N, int K,
                                      float* __restrict__ y) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp, r = blockIdx.y;
  if (n >= N) return;
  const float* wn = W + (size_t)n * K;
  const XType* xr = x + (size_t)r * K;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) {
    float xv;
    if constexpr (std::is_same_v<XType, __half>) xv = __half2float(xr[k]);
    else xv = xr[k];
    acc = fmaf(wn[k], xv, acc);
  }
  acc = ops::warp_sum(acc);
  if (lane == 0) y[(size_t)r * N + n] = acc;
}

constexpr int SCONV_TOT = NKV * HD + NKV * HD + D + D;  // 1024 + 1024 + 2304 + 2304 = 6656 channels per visit
constexpr int SCONV_OFF_K = 0;
constexpr int SCONV_OFF_V = NKV * HD;
constexpr int SCONV_OFF_ATTN = 2 * NKV * HD;
constexpr int SCONV_OFF_MLP = 2 * NKV * HD + D;

// ---- Causal Short Convolution (static or dynamic), supporting both prefill (commit_direct=true) and
// decode / batched decode / speculative verify (commit_direct=false -> stages history for accept()).
// All weights are in lag order [C, 4]: tap 0 = current (lag 0), tap 1 = t-1, tap 2 = t-2, tap 3 = t-3.
// ring_v:  [nslots+1][3][SCONV_TOT] (for one visit; channel offset chan_off)
// stage_v: [nslots+1][MAX_R_DEC+3][SCONV_TOT] (for one visit; used when !commit_direct)
// ctl:   [first_row_of_seg..., len_of_seg..., slot_of_seg..., n_segs] (exact seq.cuh layout!)
// grid (ceil(C/256), R), block 256
template <bool DYNAMIC, bool COMMIT_DIRECT>
static __global__ void sconv_apply(const float* __restrict__ x, const float* __restrict__ w_static,
                                   const float* __restrict__ dyn_w, const int* __restrict__ pos,
                                   const int* __restrict__ ctl, int R, int C, int chan_off,
                                   float* __restrict__ ring_v, float* __restrict__ stage_v, float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (c >= C || r >= R) return;
  const int slot = row_slot(pos, r);
  const int p = pos[r];
  int seg_start = 0;
  if constexpr (!COMMIT_DIRECT) {
    const int nseg = ctl[CTL_NSEG];
    for (int s = 0; s < nseg; s++) {
      const int f = ctl[CTL_SFIRST + s], l = ctl[CTL_SLEN + s];
      if (r >= f && r < f + l) { seg_start = f; break; }
    }
  }
  const int lr = r - seg_start;
  const float* ring_s = ring_v + (size_t)slot * CONV_PAST * SCONV_TOT + chan_off;
  const float x_cur = x[(size_t)r * C + c];

  float val[4];
  val[0] = x_cur;
#pragma unroll
  for (int lag = 1; lag < 4; lag++) {
    if (p - lag < 0) {
      val[lag] = 0.f;
    } else if (lr >= lag) {
      val[lag] = x[(size_t)(r - lag) * C + c];
    } else {
      val[lag] = ring_s[(size_t)(CONV_PAST - (lag - lr)) * SCONV_TOT + c];
    }
  }

  const float4 ws = *reinterpret_cast<const float4*>(w_static + (size_t)c * 4);
  float w0 = ws.x, w1 = ws.y, w2 = ws.z, w3 = ws.w;
  if constexpr (DYNAMIC) {
    const int h = c / HD;
    const float4 wd = *reinterpret_cast<const float4*>(dyn_w + ((size_t)r * NKV + h) * 4);
    w0 += wd.x; w1 += wd.y; w2 += wd.z; w3 += wd.w;
  }
  const float conv = fmaf(w0, val[0], fmaf(w1, val[1], fmaf(w2, val[2], w3 * val[3])));
  constexpr float inv_scale = DYNAMIC ? 0.3333333333333333f : 0.44721359549995793f;
  out[(size_t)r * C + c] = (conv + x_cur) * inv_scale;

  if constexpr (!COMMIT_DIRECT) {
    float* st_s = stage_v + (size_t)slot * (MAX_R_DEC + CONV_PAST) * SCONV_TOT + chan_off;
    if (lr == 0) {
      st_s[0 * SCONV_TOT + c] = ring_s[0 * SCONV_TOT + c];
      st_s[1 * SCONV_TOT + c] = ring_s[1 * SCONV_TOT + c];
      st_s[2 * SCONV_TOT + c] = ring_s[2 * SCONV_TOT + c];
    }
    st_s[(size_t)(CONV_PAST + lr) * SCONV_TOT + c] = x_cur;
  }
}

// ---- Commit prefill conv history into ring_v[slot][0..2][chan_off + c] (CUDA-graph safe: reads slot from pos[0]).
// grid ceil(C/256), block 256.
static __global__ void sconv_commit_prefill(const float* __restrict__ x, const int* __restrict__ pos, int R, int C,
                                            int chan_off, float* __restrict__ ring_v) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int slot = row_slot(pos, 0);
  float* ring_s = ring_v + (size_t)slot * CONV_PAST * SCONV_TOT + chan_off;
  float h[CONV_PAST];
  h[0] = ring_s[0 * SCONV_TOT + c];
  h[1] = ring_s[1 * SCONV_TOT + c];
  h[2] = ring_s[2 * SCONV_TOT + c];
#pragma unroll
  for (int j = 0; j < CONV_PAST; j++) {
    const int idx = R - CONV_PAST + j;
    ring_s[(size_t)j * SCONV_TOT + c] = idx >= 0 ? x[(size_t)idx * C + c] : h[CONV_PAST + idx];
  }
}

// ---- Commit accepted decode/verify rows from stage into ring across ALL 48 visits (single kernel launch!).
static __global__ void sconv_accept_all(float* __restrict__ ring_all, const float* __restrict__ stage_all,
                                        int nslots_alloc, int slot, int n_accept) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y;
  if (c >= SCONV_TOT || v >= N_VISITS) return;
  const size_t r_off = ((size_t)v * nslots_alloc + slot) * CONV_PAST * SCONV_TOT;
  const size_t s_off = ((size_t)v * nslots_alloc + slot) * (MAX_R_DEC + CONV_PAST) * SCONV_TOT;
  for (int j = 0; j < CONV_PAST; j++) {
    ring_all[r_off + (size_t)j * SCONV_TOT + c] = stage_all[s_off + (size_t)(n_accept + j) * SCONV_TOT + c];
  }
}

// ---- Prepare Q (scaled L2 clip + optional log scale) and R (scaled L2 clip + optional log scale).
// Input qgr: [R, 6528] where [0..3071]=Q, [3072..6143]=gate, [6144..6527]=R.
// Outputs: q_out [R, NH, HD] fp32, r_out [R, NH, D_REL] fp32.
// grid (NH, R), block 128 (one block per (row, head))
template <bool LOG_SCALE>
static __global__ void prep_q_and_r(const float* __restrict__ qgr, const float* __restrict__ q_scale,
                                    const float* __restrict__ r_scale, const int* __restrict__ pos,
                                    float* __restrict__ q_out, float* __restrict__ r_out) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const float* row = qgr + (size_t)r * (NH * HD * 2 + NH * D_REL);
  float tau = 1.f;
  if constexpr (LOG_SCALE) {
    const float ratio = fmaxf((float)(pos[r] + 1) / LOG_SCALE_FLOOR, 1.f);
    tau = 1.f + LOG_SCALE_ALPHA * logf(ratio);
  }
  // Q: 128 dims across 128 threads (4 warps)
  __shared__ float ws[4];
  const float qv = row[h * HD + d] * q_scale[h * HD + d];
  float qss = ops::warp_sum(qv * qv);
  if ((d & 31) == 0) ws[d >> 5] = qss;
  __syncthreads();
  const float qnorm = sqrtf(ws[0] + ws[1] + ws[2] + ws[3]);
  const float qfac = fminf(1.f, QK_CLIP / (qnorm + EPS)) * tau;
  q_out[((size_t)r * NH + h) * HD + d] = qv * qfac;

  // R: 16 dims (first 16 threads of warp 0)
  if (d < D_REL) {
    const float rv = row[NH * HD * 2 + h * D_REL + d] * r_scale[h * D_REL + d];
    float rss = rv * rv;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) rss += __shfl_xor_sync(0x0000ffffu, rss, off);
    const float rnorm = sqrtf(rss);
    const float rfac = fminf(1.f, REL_CLIP / (rnorm + EPS)) * tau;
    r_out[((size_t)r * NH + h) * D_REL + d] = rv * rfac;
  }
}

// ---- Relative position logits: rel_logits[r, h, dist] = sum_{d=0..15} r_in[r, h, d] * rel_proj[d, dist].
// rel_proj: [16, 1024] fp32. grid (4, NH, R), block 256 (each thread computes 1 dist in 0..1023).
static __global__ void compute_rel_logits(const float* __restrict__ r_in, const float* __restrict__ rel_proj,
                                          float* __restrict__ rel_logits) {
  __shared__ float rs[D_REL];
  const int dist = blockIdx.x * 256 + threadIdx.x;
  const int h = blockIdx.y, r = blockIdx.z;
  if (threadIdx.x < D_REL) rs[threadIdx.x] = r_in[((size_t)r * NH + h) * D_REL + threadIdx.x];
  __syncthreads();
  float acc = 0.f;
#pragma unroll
  for (int d = 0; d < D_REL; d++) acc = fmaf(rs[d], rel_proj[d * REL_EXT + dist], acc);
  rel_logits[((size_t)r * NH + h) * REL_EXT + dist] = acc;
}

// ---- Prepare K (L2 clip) and V (unweighted RMSNorm) and store to KV cache (__half).
// k_in, v_in: [R, NKV, HD] fp32 (post-sconv).
// kcache, vcache: [nslots+1][kv_cap][NKV][HD] __half (kv_sl = kv_cap * NKV * HD halves per slot).
// grid (NKV, R), block 128
template <bool IS_SWA>
static __global__ void kv_norm_store(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                     const int* __restrict__ pos, __half* __restrict__ kcache,
                                     __half* __restrict__ vcache, size_t kv_sl) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int slot = row_slot(pos, r);
  const int p = pos[r];
  const int dst_p = IS_SWA ? (p & (SWA_RING - 1)) : p;
  __shared__ float wks[4], wvs[4];
  const float kv = k_in[((size_t)r * NKV + h) * HD + d];
  const float vv = v_in[((size_t)r * NKV + h) * HD + d];
  const float kss = ops::warp_sum(kv * kv);
  const float vss = ops::warp_sum(vv * vv);
  if ((d & 31) == 0) { wks[d >> 5] = kss; wvs[d >> 5] = vss; }
  __syncthreads();
  const float knorm = sqrtf(wks[0] + wks[1] + wks[2] + wks[3]);
  const float kfac = fminf(1.f, QK_CLIP / (knorm + EPS));
  const float vinv = rsqrtf((wvs[0] + wvs[1] + wvs[2] + wvs[3]) / (float)HD + EPS);
  const size_t dst_off = (size_t)slot * kv_sl + ((size_t)dst_p * NKV + h) * HD + d;
  kcache[dst_off] = __float2half(kv * kfac);
  vcache[dst_off] = __float2half(vv * vinv);
}

// ---- Inkling-2 Causal GQA Attention (SWA or Full) with relative position bias + per-token sinks.
// Adapted from qwen35_ops.cuh (HD = 128, G = 3, ATT_T = 32, ATT_Q = 48 -> up to rb = 16 rows/block).
constexpr int ATT_T = 32;
constexpr int ATT_Q = 48;            // max queries per block = rb * G (rb <= 16, G = 3)
constexpr int ATT_KLD = HD + 2;      // 130 halves: bank-conflict-free
constexpr int ATT_PART = HD + 2;     // [o[128], m, l]
constexpr size_t ATT_SMEM = (size_t)ATT_Q * HD * 4 + 2 * (size_t)ATT_T * ATT_KLD * 2 + (size_t)ATT_Q * ATT_T * 4 +
                            3 * (size_t)ATT_Q * 4;

__device__ __forceinline__ int att_chunk(int n, int nsplit) {
  const int c = (n + nsplit - 1) / nsplit;
  return (c + ATT_T - 1) / ATT_T * ATT_T;
}

template <bool IS_SWA>
static __global__ void __launch_bounds__(256) ink2_attn_part(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, size_t kv_sl,
    const float* __restrict__ rel_logits, const int* __restrict__ pos, int R, int rb, float* __restrict__ part) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* qs = reinterpret_cast<float*>(smem);                        // [ATT_Q][128]
  __half* ks = reinterpret_cast<__half*>(qs + ATT_Q * HD);           // [ATT_T][ATT_KLD]
  __half* vs = ks + ATT_T * ATT_KLD;                                 // [ATT_T][ATT_KLD]
  float* sc = reinterpret_cast<float*>(vs + ATT_T * ATT_KLD);        // [ATT_Q][ATT_T]
  float* mrun = sc + ATT_Q * ATT_T;                                  // [ATT_Q]
  float* lrun = mrun + ATT_Q;
  float* fac = lrun + ATT_Q;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv = blockIdx.z, s = blockIdx.y, nsplit = gridDim.y;
  const int r0 = blockIdx.x * rb, r1 = min(R, r0 + rb);
  constexpr float scale = 0.08838834764831845f;  // 1 / sqrt(128)

  for (int ra = r0; ra < r1;) {
    const int slot = row_slot(pos, ra);
    int rz = ra + 1;
    while (rz < r1 && row_slot(pos, rz) == slot) rz++;
    const int nr = rz - ra, Q = nr * GQA;
    const int P_min = pos[ra];
    const int P_max = pos[rz - 1];
    const int win_lo = IS_SWA ? max(0, P_min - SWA_WIN + 1) : 0;
    const int win_hi = P_max + 1;
    const int npos = win_hi - win_lo;
    const int ch = att_chunk(npos, nsplit);
    const int t0 = win_lo + s * ch;
    const int t1 = min(win_hi, t0 + ch);

    __syncthreads();
    for (int i = tid; i < Q * HD; i += 256) {
      const int qi = i / HD, d = i % HD;
      qs[i] = q[((size_t)(ra + qi / GQA) * NH + kv * GQA + qi % GQA) * HD + d] * scale;
    }
    if (tid < Q) { mrun[tid] = -INFINITY; lrun[tid] = 0.f; }
    // Each of the 256 threads handles either 1 dim (tid < 128) or we split 256 threads as (2 halves x 128 dims)!
    // Even cleaner: threads 0..127 hold acc for even/all qi? With 256 threads, let tid0 = tid & 127, hi = tid >> 7:
    // hi==0 handles qi even (0,2,...,46), hi==1 handles qi odd (1,3,...,47) -> only 24 floats/thread in registers!!
    float acc[ATT_Q / 2];
#pragma unroll
    for (int i = 0; i < ATT_Q / 2; i++) acc[i] = 0.f;

    const __half* kb = kc + (size_t)slot * kv_sl + (size_t)kv * HD;
    const __half* vb = vc + (size_t)slot * kv_sl + (size_t)kv * HD;

    for (int ta = t0; ta < t1; ta += ATT_T) {
      const int tn = min(ATT_T, t1 - ta);
      __syncthreads();
      for (int i = tid; i < ATT_T * (HD / 2); i += 256) {
        const int t = i / (HD / 2), d2 = i % (HD / 2);
        __half2 kv2 = __float2half2_rn(0.f), vv2 = kv2;
        if (t < tn) {
          const int tp = IS_SWA ? ((ta + t) & (SWA_RING - 1)) : (ta + t);
          const size_t o = (size_t)tp * NKV * HD + 2 * d2;
          kv2 = *reinterpret_cast<const __half2*>(kb + o);
          vv2 = *reinterpret_cast<const __half2*>(vb + o);
        }
        *reinterpret_cast<__half2*>(ks + t * ATT_KLD + 2 * d2) = kv2;
        *reinterpret_cast<__half2*>(vs + t * ATT_KLD + 2 * d2) = vv2;
      }
      __syncthreads();

      // Scores: lane = token in tile (0..31), warp w takes queries w, w+8, ...
      for (int qi = warp; qi < Q; qi += 8) {
        const int row = ra + qi / GQA;
        const int h = kv * GQA + qi % GQA;
        const int p = pos[row];
        const int kp = ta + lane;
        const int dist = p - kp;
        const bool valid = (lane < tn) && (dist >= 0) && (!IS_SWA || dist < SWA_WIN);
        float d = 0.f;
        if (valid) {
          const float* qq = qs + qi * HD;
          const __half2* kk = reinterpret_cast<const __half2*>(ks + lane * ATT_KLD);
#pragma unroll 8
          for (int j = 0; j < HD / 2; j++) {
            const float2 k2 = __half22float2(kk[j]);
            d = fmaf(qq[2 * j], k2.x, d);
            d = fmaf(qq[2 * j + 1], k2.y, d);
          }
          if (dist < REL_EXT) {
            d += rel_logits[((size_t)row * NH + h) * REL_EXT + dist];
          }
        }
        const float sv = valid ? d : -INFINITY;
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

      const int d = tid & 127, hi = tid >> 7;
#pragma unroll
      for (int i = 0; i < ATT_Q / 2; i++) {
        const int qi = i * 2 + hi;
        if (qi < Q) {
          float a = acc[i] * fac[qi];
          const float* pp = sc + qi * ATT_T;
          for (int t = 0; t < tn; t++) a = fmaf(pp[t], __half2float(vs[t * ATT_KLD + d]), a);
          acc[i] = a;
        }
      }
    }

    __syncthreads();
    const int d = tid & 127, hi = tid >> 7;
#pragma unroll
    for (int i = 0; i < ATT_Q / 2; i++) {
      const int qi = i * 2 + hi;
      if (qi < Q) {
        float* o = part + (((size_t)(ra + qi / GQA) * nsplit + s) * NH + kv * GQA + qi % GQA) * ATT_PART;
        o[d] = acc[i];
        if (d == 0) { o[HD] = mrun[qi]; o[HD + 1] = lrun[qi]; }
      }
    }
    ra = rz;
  }
}

// ---- Merge splits + per-token attention sink + sigmoid output gate -> f16 [R, NH * HD].
// qgr: [R, 6528] where gate lives at offset NH*HD (3072..6143).
// grid (NH, R), block 128
static __global__ void ink2_attn_combine(const float* __restrict__ part, const float* __restrict__ qgr,
                                         const float* __restrict__ sinks, int nsplit, __half* __restrict__ out) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const float sink_val = sinks[(size_t)r * NH + h];
  float M = sink_val;
  for (int s = 0; s < nsplit; s++) {
    M = fmaxf(M, part[(((size_t)r * nsplit + s) * NH + h) * ATT_PART + HD]);
  }
  float o = 0.f;
  float l = __expf(sink_val - M);  // virtual sink split: o_sink = 0, l_sink = 1, m_sink = sink_val!
  for (int s = 0; s < nsplit; s++) {
    const float* p = part + (((size_t)r * nsplit + s) * NH + h) * ATT_PART;
    const float m = p[HD];
    if (m != -INFINITY) {
      const float f = __expf(m - M);
      o = fmaf(f, p[d], o);
      l = fmaf(f, p[HD + 1], l);
    }
  }
  const float gate = qgr[(size_t)r * (NH * HD * 2 + NH * D_REL) + NH * HD + h * HD + d];
  out[((size_t)r * NH + h) * HD + d] = __float2half((o / l) * ops::sigmoidf(gate));
}

// ---- Residual add: out[i] = a[i] + b[i]. grid ceil(n/256), block 256
static __global__ void add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// ---- Inkling-2 MoE Router: sigmoid(logits) + bias top-8, normalize * ROUTE_SCALE (8.0).
// logits: [R, NE=128] fp32, bias: [128] fp32. Writes pair_expert[R*8], pair_w[R*8].
// grid R, block 128 (4 warps, 1 thread per expert!)
static __global__ void ink2_route_rows(const float* __restrict__ logits, const float* __restrict__ bias,
                                       int* __restrict__ pair_expert, float* __restrict__ pair_w,
                                       float topk_thresh = 0.f) {
  __shared__ float sc_sh[NE];
  __shared__ float bi_sh[NE];
  __shared__ int picked[TOPK];
  __shared__ float pw[TOPK];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float s = ops::sigmoidf(logits[(size_t)r * NE + tid]);
  sc_sh[tid] = s;
  bi_sh[tid] = s + bias[tid];
  __syncthreads();
  // One warp selects top-8 sequentially over 128 items (4 elements per lane -> 8 warp reductions = ~40 cycles!)
  if (tid < 32) {
    float lv[4];
    int li[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      li[j] = tid + 32 * j;
      lv[j] = bi_sh[li[j]];
    }
    auto better = [](float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); };
    for (int k = 0; k < TOPK; k++) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < 4; j++) if (better(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
#pragma unroll
      for (int j = 0; j < 4; j++) if (li[j] == bi) lv[j] = -INFINITY;
      if (tid == 0) { picked[k] = bi; pw[k] = sc_sh[bi]; }
    }
    if (tid == 0) {
      // Dynamic MoE top-k pruning (VE_MOE_TOPK_THRESH): always keep k == 0, prune tail experts < thresh * top1
      if (topk_thresh > 0.f) {
        const float cut = topk_thresh * pw[0];
#pragma unroll
        for (int k = 1; k < TOPK; k++) {
          if (pw[k] < cut) { picked[k] = -1; pw[k] = 0.f; }
        }
      }
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; k++) sum += pw[k];
      const float scale = ROUTE_SCALE / (sum + 1e-20f);
#pragma unroll
      for (int k = 0; k < TOPK; k++) {
        pair_expert[r * TOPK + k] = picked[k];
        pair_w[r * TOPK + k] = pw[k] * scale;
      }
    }
  }
}

// ---- Inkling-2 Softcapped SwiGLU: 4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)
__device__ __forceinline__ float softcapped_swiglu(float g, float u) {
  return (4.f * tanhf(g * 0.25f)) * ops::sigmoidf(g) * (25.f * tanhf(u * 0.04f));
}

// ---- NVFP4 Grouped MoE Decode (Layers 0..19, native nvf4 layout, softcapped SwiGLU)
template <bool GATE_UP, int NT>
__device__ __forceinline__ void nv4_grouped_dec_chunk(
    const Fp4Matrix& W, const int* __restrict__ pairs, int nr, const __half* __restrict__ x, int ldx,
    __half* __restrict__ hpair, const float* __restrict__ pair_w, float* __restrict__ ypair, int mt, float* red) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, wk = threadIdx.x >> 5;
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int c = g + 8 * n;
    const int pr = pairs[c < nr ? c : 0];
    xr[n] = x + (size_t)(GATE_UP ? pr / TOPK : pr) * ldx + 8 * t;
  }
  float acc[NT][4];
  fp4::accumulate_direct_nv_row<FP4_KSPLIT, (NT == 1 ? 8 : 4), NT>(W, xr, mt, wk, acc);
  fp4::reduce_splitk<8 * NT, FP4_KSPLIT>(acc, red);
  if (wk != 0) return;
#pragma unroll
  for (int n = 0; n < NT; n++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int c = 8 * n + 2 * t + h;
      if (c >= nr) continue;
      const int p = pairs[c];
      if constexpr (GATE_UP) {
        const float gv = acc[n][h] * W.scale2, uv = acc[n][2 + h] * W.scale2;
        hpair[(size_t)p * INTER + mt * 8 + g] = __float2half(softcapped_swiglu(gv, uv));
      } else {
        const float sc = pair_w[p] * W.scale2;
        ypair[(size_t)p * W.n + mt * 16 + g] = acc[n][h] * sc;
        ypair[(size_t)p * W.n + mt * 16 + g + 8] = acc[n][2 + h] * sc;
      }
    }
  }
}

template <bool GATE_UP>
static __global__ void __launch_bounds__(FP4_THREADS) nv4_moe_grouped_dec(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const __half* __restrict__ x, int ldx, __half* __restrict__ hpair, const float* __restrict__ pair_w,
    float* __restrict__ ypair) {
  __shared__ float red[(FP4_KSPLIT - 1) * 4 * 4 * 32];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const Fp4Matrix W = experts[group_expert[grp]];
  const int mt = blockIdx.x;
  if (mt * 16 >= W.n) return;
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int c0 = 0; c0 < cnt; c0 += 32) {
    const int nr = min(32, cnt - c0);
    const int* pairs = pair_list + off + c0;
    if (nr <= 8) nv4_grouped_dec_chunk<GATE_UP, 1>(W, pairs, nr, x, ldx, hpair, pair_w, ypair, mt, red);
    else if (nr <= 16) nv4_grouped_dec_chunk<GATE_UP, 2>(W, pairs, nr, x, ldx, hpair, pair_w, ypair, mt, red);
    else nv4_grouped_dec_chunk<GATE_UP, 4>(W, pairs, nr, x, ldx, hpair, pair_w, ypair, mt, red);
    __syncthreads();
  }
}

// ---- NVFP4 Grouped MoE Prefill Gate/Up (wide 128-row tiles, softcapped SwiGLU)
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) nv4_moe_grouped_gate_up_wide(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const __half* __restrict__ x, int ldx, __half* __restrict__ hpair) {
  const int grp = blockIdx.y, tile = blockIdx.x;
  if (grp >= *n_groups) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  __shared__ int rows[moe::MAX_ROWS], pairs[moe::MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) { pairs[i] = pair_list[off + i]; rows[i] = pairs[i] / TOPK; }
  __syncthreads();
  const Fp4Matrix W = experts[group_expert[grp]];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt = tile * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  float acc[WIDE_NTW][4];
  fp4::accumulate_wide_grouped<FP4_KSPLIT, true>(W, x, ldx, rows, cnt, mt, nt0, xs, acc);
  if (mt * 16 >= W.n) return;
  const int j = mt * 8 + g;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    const float g0 = acc[n][0] * W.scale2, u0 = acc[n][2] * W.scale2;
    const float g1 = acc[n][1] * W.scale2, u1 = acc[n][3] * W.scale2;
    if (c0 < cnt) hpair[(size_t)pairs[c0] * INTER + j] = __float2half(softcapped_swiglu(g0, u0));
    if (c1 < cnt) hpair[(size_t)pairs[c1] * INTER + j] = __float2half(softcapped_swiglu(g1, u1));
  }
}

// ---- MXFP8 Grouped MoE (Layers 20..23): native mma.m16n8k32 e4m3 x e4m3 + ue8m0 scales!
// 4 warps split K by k32 % 4 (exact same arithmetic as ve::fp8::gemm_dec), up to 32 pairs/chunk.
// grid (N/16, max_groups), block 128
template <bool GATE_UP, int NT>
__device__ __forceinline__ void mx8_grouped_chunk(
    const Mx8Matrix& W, const int* __restrict__ pairs, int nr, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs, int ldx, __half* __restrict__ hpair, const float* __restrict__ pair_w,
    float* __restrict__ ypair, int mt, float* red) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, wk = threadIdx.x >> 5;
  const int KT = W.k / 32;
  const uint8_t* xr[NT];
  const uint8_t* sr[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int c = g + 8 * n;
    const int pr = pairs[c < nr ? c : 0];
    const int row = GATE_UP ? pr / TOPK : pr;
    xr[n] = xq + (size_t)row * ldx + 4 * t;
    sr[n] = xs + (size_t)row * (ldx / 32);
  }
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;

  constexpr int U = (NT == 1 ? 8 : 4);
  for (int base = wk; base < KT; base += U * 4) {
    uint4 wv[U];
    uint32_t sa[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt < KT) {
        const size_t tile = (size_t)mt * KT + kt;
        wv[i] = __ldcs(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        sa[i] = __ldcs(W.s + tile * 16 + (t == 0 ? g : g + 8));
      }
    }
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * 4;
      if (kt >= KT) break;
      const uint32_t a[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xr[n] + kt * 32));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xr[n] + kt * 32 + 16));
        const uint32_t sb = (uint32_t)__ldg(sr[n] + kt);
        fp8::mma_mx8(acc[n], a, b0, b1, sa[i], sb);
      }
    }
  }
  // Split-K reduction across the 4 warps in fixed warp order (0+1+2+3)
  if (wk > 0) {
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[((wk - 1) * NT + n) * 128 + e * 32 + lane] = acc[n][e];
  }
  __syncthreads();
  if (wk != 0) return;
#pragma unroll
  for (int n = 0; n < NT; n++) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float s0 = acc[n][e];
      float s1 = red[(0 * NT + n) * 128 + e * 32 + lane];
      float s2 = red[(1 * NT + n) * 128 + e * 32 + lane];
      float s3 = red[(2 * NT + n) * 128 + e * 32 + lane];
      acc[n][e] = ((s0 + s1) + s2) + s3;
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int c = 8 * n + 2 * t + h;
      if (c >= nr) continue;
      const int p = pairs[c];
      if constexpr (GATE_UP) {
        hpair[(size_t)p * INTER + mt * 8 + g] = __float2half(softcapped_swiglu(acc[n][h], acc[n][2 + h]));
      } else {
        const float sc = pair_w[p];
        ypair[(size_t)p * W.n + mt * 16 + g] = acc[n][h] * sc;
        ypair[(size_t)p * W.n + mt * 16 + g + 8] = acc[n][2 + h] * sc;
      }
    }
  }
}

template <bool GATE_UP>
static __global__ void __launch_bounds__(128) mx8_moe_grouped(
    const Mx8Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int ldx, __half* __restrict__ hpair,
    const float* __restrict__ pair_w, float* __restrict__ ypair) {
  __shared__ float red[3 * 4 * 128];
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  const Mx8Matrix W = experts[group_expert[grp]];
  const int mt = blockIdx.x;
  if (mt * 16 >= W.n) return;
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int c0 = 0; c0 < cnt; c0 += 32) {
    const int nr = min(32, cnt - c0);
    const int* pairs = pair_list + off + c0;
    if (nr <= 8) mx8_grouped_chunk<GATE_UP, 1>(W, pairs, nr, xq, xs, ldx, hpair, pair_w, ypair, mt, red);
    else if (nr <= 16) mx8_grouped_chunk<GATE_UP, 2>(W, pairs, nr, xq, xs, ldx, hpair, pair_w, ypair, mt, red);
    else mx8_grouped_chunk<GATE_UP, 4>(W, pairs, nr, xq, xs, ldx, hpair, pair_w, ypair, mt, red);
    __syncthreads();
  }
}

// ---- Final logit softcap: 30 * tanh(x / 30) for v < UNPADDED_VOCAB, -INF for padding columns.
// grid (ceil(PADDED_VOCAB/256), R), block 256
static __global__ void logit_softcap(float* __restrict__ logits, int R, int stride, int unpadded) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (v >= stride || r >= R) return;
  float* p = logits + (size_t)r * stride + v;
  if (v < unpadded) {
    *p = LOGIT_SOFTCAP * tanhf(*p / LOGIT_SOFTCAP);
  } else {
    *p = -INFINITY;
  }
}

// ========================================================================================================
// Inkling-2 8-Token MTP Block Drafter (DSpark / DFlare: 3 dense layers + Markov RNN-hidden head)
// ========================================================================================================
constexpr int MTP_LAYERS = 3;
constexpr int MTP_BLOCK = 8;
constexpr int MTP_INTER = 9216;
constexpr int MTP_MRANK = 256;
constexpr float MTP_ROPE_THETA = 1000000.f;

// ---- Mix 4 target taps [4][tap_stride_rows][D] with 4 weights alpha[0..3], weighted RMSNorm -> f16 and/or f32.
// grid R, block 256
static __global__ void mtp_mix_norm(const float* __restrict__ taps, size_t tap_stride, const float* __restrict__ alpha,
                                    const float* __restrict__ w, float* __restrict__ out32, __half* __restrict__ out16) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
  const float* t0 = taps + (size_t)r * D;
  const float* t1 = t0 + tap_stride;
  const float* t2 = t1 + tap_stride;
  const float* t3 = t2 + tap_stride;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    const float x = fmaf(a0, t0[i], fmaf(a1, t1[i], fmaf(a2, t2[i], a3 * t3[i])));
    v[j] = x;
    ss += x * x;
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    const float y = v[j] * inv * w[i];
    if (out32) out32[(size_t)r * D + i] = y;
    if (out16) out16[(size_t)r * D + i] = __float2half(y);
  }
}

// ---- Weighted RMSNorm fp32 -> fp32 (for MTP final norm and tap 3). grid R, block 256
static __global__ void rms_norm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = xr[tid + j * 256];
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
  float* dst = out + (size_t)r * D;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    dst[i] = v[j] * inv * w[i];
  }
}

// ---- MTP context KV prep & store: kv_ctx [R, 2*NKV*HD] -> K (per-head RMSNorm + NeoX RoPE) & V into cache (__half).
// grid (NKV, R), block 128
template <bool IS_SWA>
static __global__ void mtp_ctx_kv_store(const float* __restrict__ kv_raw, const float* __restrict__ k_norm,
                                        const float* __restrict__ inv_freq, int pos0, int slot,
                                        __half* __restrict__ kc, __half* __restrict__ vc, size_t kv_sl) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = pos0 + r;
  const int dst_p = IS_SWA ? (p & (SWA_RING - 1)) : p;
  const float* row = kv_raw + (size_t)r * (2 * NKV * HD);
  __shared__ float ks[HD];
  __shared__ float ws[4];
  const float kv = row[h * HD + d];
  const float ss = ops::warp_sum(kv * kv);
  if ((d & 31) == 0) ws[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / (float)HD + EPS);
  ks[d] = kv * inv * k_norm[d];
  __syncthreads();
  // NeoX half-split RoPE: pair (j, j + 64)
  const int j = d & 63;
  const float ang = (float)p * inv_freq[j];
  float s, c;
  __sincosf(ang, &s, &c);
  const float k_rot = (d < 64) ? (ks[j] * c - ks[j + 64] * s) : (ks[j + 64] * c + ks[j] * s);
  const size_t off = (size_t)slot * kv_sl + ((size_t)dst_p * NKV + h) * HD + d;
  kc[off] = __float2half(k_rot);
  vc[off] = __float2half(row[NKV * HD + h * HD + d]);
}

// ---- Fused BF16 -> MXFP8 quantize + fp8::pack A-fragment tile layout in ONE kernel (0 temp RAM, 0 host sync).
// 4 warps/block = 4 tiles of (16 rows x 32 cols) per block. grid ceil((N/16)*(K/32)/4), block 128.
static __global__ void __launch_bounds__(128) quant_pack_mx8_bf16(
    const __nv_bfloat16* __restrict__ src, int N, int K, uint8_t* __restrict__ w, uint8_t* __restrict__ s) {
  __shared__ uint8_t sh_q[4][16][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KT = K / 32;
  const size_t ntiles = (size_t)(N / 16) * KT;
  const size_t tile = (size_t)blockIdx.x * 4 + warp;
  if (tile >= ntiles) return;
  const int mt = (int)(tile / KT), kt = (int)(tile % KT);
  if (lane < 16) {
    const __nv_bfloat16* p = src + (size_t)(mt * 16 + lane) * K + kt * 32;
    float v[32], amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      v[j] = __bfloat162float(p[j]);
      amax = fmaxf(amax, fabsf(v[j]));
    }
    int e = amax > 0.f ? (int)ceilf(log2f(amax / 448.f)) : 0;
    if (amax > 0.f && amax / exp2f((float)e) > 448.f) e++;
    const float inv = ldexpf(1.f, -e);
#pragma unroll
    for (int j = 0; j < 32; j++) {
      sh_q[warp][lane][j] = (uint8_t)__nv_cvt_float_to_fp8(__fmul_rn(v[j], inv), __NV_SATFINITE, __NV_E4M3);
    }
    s[tile * 16 + lane] = (uint8_t)min(max(e + 127, 0), 254);
  }
  __syncwarp();
  const int g = lane >> 2, t = lane & 3;
  const int rows[4] = {g, g + 8, g, g + 8}, k0[4] = {4 * t, 4 * t, 16 + 4 * t, 16 + 4 * t};
  uint32_t out[4];
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const uint8_t* rq = &sh_q[warp][rows[e]][k0[e]];
    out[e] = (uint32_t)rq[0] | ((uint32_t)rq[1] << 8) | ((uint32_t)rq[2] << 16) | ((uint32_t)rq[3] << 24);
  }
  *reinterpret_cast<uint4*>(w + tile * 512 + lane * 16) = make_uint4(out[0], out[1], out[2], out[3]);
}

// ---- MTP block init (CUDA-graph safe: args = {tok, pos, slot}, also initializes prev_tok[0] = tok & zeros rnn_state).
// grid 8, block 256
static __global__ void mtp_init_block(const __nv_bfloat16* __restrict__ E, const float* __restrict__ embed_norm,
                                      const float* __restrict__ mask_embed, const int* __restrict__ args,
                                      float* __restrict__ out, int* __restrict__ prev_tok, float* __restrict__ rnn_state) {
  constexpr int PER = D / 256;
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  float* dst = out + (size_t)r * D;
  if (r > 0) {
    if (r == 1 && tid < MTP_MRANK) rnn_state[tid] = 0.f;
#pragma unroll
    for (int j = 0; j < PER; j++) dst[tid + j * 256] = mask_embed[tid + j * 256];
    return;
  }
  const int tok = args[0];
  if (tid == 0) prev_tok[0] = tok;
  const __nv_bfloat16* row = E + (size_t)tok * D;
  float v[PER], ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    v[j] = __bfloat162float(row[tid + j * 256]);
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + EPS);
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    dst[i] = v[j] * inv * embed_norm[i];
  }
}

// ---- MTP block Q/K/V prep (CUDA-graph safe: reads pos0 = args[1]). grid (NH + NKV, 8), block 128
static __global__ void mtp_prep_block_qkv(const float* __restrict__ qkv, const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm, const float* __restrict__ inv_freq,
                                          const int* __restrict__ args, float* __restrict__ q_out,
                                          __half* __restrict__ k_blk, __half* __restrict__ v_blk) {
  const int blk_h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = args[1] + r;
  const float* row = qkv + (size_t)r * (NH * HD + 2 * NKV * HD);
  __shared__ float sh_v[HD];
  __shared__ float ws[4];
  const bool is_q = blk_h < NH;
  const int h = is_q ? blk_h : (blk_h - NH);
  const float val = is_q ? row[h * HD + d] : row[NH * HD + h * HD + d];
  const float ss = ops::warp_sum(val * val);
  if ((d & 31) == 0) ws[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / (float)HD + EPS);
  sh_v[d] = val * inv * (is_q ? q_norm[d] : k_norm[d]);
  __syncthreads();
  const int j = d & 63;
  const float ang = (float)p * inv_freq[j];
  float s, c;
  __sincosf(ang, &s, &c);
  const float rot = (d < 64) ? (sh_v[j] * c - sh_v[j + 64] * s) : (sh_v[j + 64] * c + sh_v[j] * s);
  if (is_q) {
    q_out[((size_t)r * NH + h) * HD + d] = rot;
  } else {
    k_blk[((size_t)r * NKV + h) * HD + d] = __float2half(rot);
    v_blk[((size_t)r * NKV + h) * HD + d] = __float2half(row[NH * HD + NKV * HD + h * HD + d]);
  }
}

// ---- MTP non-causal block attention over context [win_lo, P) + 8 block K/V tokens (CUDA-graph safe: args={tok,P,slot}).
// grid (nsplit, NKV), block 256, smem ATT_SMEM.
template <bool IS_SWA>
static __global__ void __launch_bounds__(256) mtp_block_attn_part(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, size_t kv_sl,
    const __half* __restrict__ k_blk, const __half* __restrict__ v_blk, const int* __restrict__ args,
    float* __restrict__ part) {
  const int P = args[1], slot = args[2];
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int Q = MTP_BLOCK * GQA;  // 24
  float* qs = reinterpret_cast<float*>(smem);                        // [24][128]
  __half* ks = reinterpret_cast<__half*>(qs + ATT_Q * HD);           // [32][130]
  __half* vs = ks + ATT_T * ATT_KLD;                                 // [32][130]
  float* sc = reinterpret_cast<float*>(vs + ATT_T * ATT_KLD);        // [24][32]
  float* mrun = sc + ATT_Q * ATT_T;
  float* lrun = mrun + ATT_Q;
  float* fac = lrun + ATT_Q;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int s = blockIdx.x, nsplit = gridDim.x, kv = blockIdx.y;
  constexpr float scale = 0.08838834764831845f;

  for (int i = tid; i < Q * HD; i += 256) {
    const int qi = i / HD, d = i % HD;
    qs[i] = q[((size_t)(qi / GQA) * NH + kv * GQA + qi % GQA) * HD + d] * scale;
  }
  if (tid < Q) { mrun[tid] = -INFINITY; lrun[tid] = 0.f; }
  float acc[12];
#pragma unroll
  for (int i = 0; i < 12; i++) acc[i] = 0.f;

  const int win_lo = IS_SWA ? max(0, P - SWA_WIN) : 0;
  const int nctx = max(0, P - win_lo);
  const int ch = att_chunk(nctx, nsplit);
  const int t0 = win_lo + s * ch;
  const int t1 = min(P, t0 + ch);

  const __half* kb = kc + (size_t)slot * kv_sl + (size_t)kv * HD;
  const __half* vb = vc + (size_t)slot * kv_sl + (size_t)kv * HD;

  auto attend_tile = [&](int tn) {
    __syncthreads();
    for (int qi = warp; qi < Q; qi += 8) {
      float d = 0.f;
      if (lane < tn) {
        const float* qq = qs + qi * HD;
        const __half2* kk = reinterpret_cast<const __half2*>(ks + lane * ATT_KLD);
#pragma unroll 8
        for (int j = 0; j < HD / 2; j++) {
          const float2 k2 = __half22float2(kk[j]);
          d = fmaf(qq[2 * j], k2.x, d);
          d = fmaf(qq[2 * j + 1], k2.y, d);
        }
      }
      const float sv = (lane < tn) ? d : -INFINITY;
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
    const int d = tid & 127, hi = tid >> 7;
#pragma unroll
    for (int i = 0; i < 12; i++) {
      const int qi = i * 2 + hi;
      float a = acc[i] * fac[qi];
      const float* pp = sc + qi * ATT_T;
      for (int t = 0; t < tn; t++) a = fmaf(pp[t], __half2float(vs[t * ATT_KLD + d]), a);
      acc[i] = a;
    }
  };

  for (int ta = t0; ta < t1; ta += ATT_T) {
    const int tn = min(ATT_T, t1 - ta);
    __syncthreads();
    for (int i = tid; i < ATT_T * (HD / 2); i += 256) {
      const int t = i / (HD / 2), d2 = i % (HD / 2);
      __half2 kv2 = __float2half2_rn(0.f), vv2 = kv2;
      if (t < tn) {
        const int tp = IS_SWA ? ((ta + t) & (SWA_RING - 1)) : (ta + t);
        const size_t o = (size_t)tp * NKV * HD + 2 * d2;
        kv2 = *reinterpret_cast<const __half2*>(kb + o);
        vv2 = *reinterpret_cast<const __half2*>(vb + o);
      }
      *reinterpret_cast<__half2*>(ks + t * ATT_KLD + 2 * d2) = kv2;
      *reinterpret_cast<__half2*>(vs + t * ATT_KLD + 2 * d2) = vv2;
    }
    attend_tile(tn);
  }

  // Split 0 also attends to the 8 block K/V tokens (non-causal)
  if (s == 0) {
    __syncthreads();
    for (int i = tid; i < MTP_BLOCK * (HD / 2); i += 256) {
      const int t = i / (HD / 2), d2 = i % (HD / 2);
      const size_t o = ((size_t)t * NKV + kv) * HD + 2 * d2;
      *reinterpret_cast<__half2*>(ks + t * ATT_KLD + 2 * d2) = *reinterpret_cast<const __half2*>(k_blk + o);
      *reinterpret_cast<__half2*>(vs + t * ATT_KLD + 2 * d2) = *reinterpret_cast<const __half2*>(v_blk + o);
    }
    attend_tile(MTP_BLOCK);
  }

  __syncthreads();
  const int d = tid & 127, hi = tid >> 7;
#pragma unroll
  for (int i = 0; i < 12; i++) {
    const int qi = i * 2 + hi;
    float* o = part + (((size_t)(qi / GQA) * nsplit + s) * NH + kv * GQA + qi % GQA) * ATT_PART;
    o[d] = acc[i];
    if (d == 0) { o[HD] = mrun[qi]; o[HD + 1] = lrun[qi]; }
  }
}

// ---- Combine MTP attention splits -> f16 [8, NH * HD]. grid (NH, 8), block 128
static __global__ void mtp_block_attn_combine(const float* __restrict__ part, int nsplit, __half* __restrict__ out) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; s++) M = fmaxf(M, part[(((size_t)r * nsplit + s) * NH + h) * ATT_PART + HD]);
  float o = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; s++) {
    const float* p = part + (((size_t)r * nsplit + s) * NH + h) * ATT_PART;
    const float m = p[HD];
    if (m != -INFINITY) {
      const float f = __expf(m - M);
      o = fmaf(f, p[d], o);
      l = fmaf(f, p[HD + 1], l);
    }
  }
  out[((size_t)r * NH + h) * HD + d] = __float2half(o / l);
}

// ---- MTP dense SwiGLU: out[r, i] = f16(silu(gu[r, i]) * gu[r, MTP_INTER + i]). grid (MTP_INTER/256, 8), block 256
static __global__ void mtp_swiglu_f16(const float* __restrict__ gu, __half* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= MTP_INTER) return;
  const float* row = gu + (size_t)r * 2 * MTP_INTER;
  out[(size_t)r * MTP_INTER + i] = __float2half(ops::siluf(row[i]) * row[MTP_INTER + i]);
}

// ---- Markov RNN input assembly (CUDA-graph safe: reads slot = args[2] for f_rnn_all). grid 20, block 256
static __global__ void mtp_markov_prep(const float* __restrict__ state, const __nv_bfloat16* __restrict__ w1,
                                       const int* __restrict__ prev_tok, const float* __restrict__ cur_i,
                                       const float* __restrict__ f_rnn_all, const int* __restrict__ args,
                                       __half* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 5120) return;
  float v;
  if (i < MTP_MRANK) {
    v = state[i];
  } else if (i < 2 * MTP_MRANK) {
    v = __bfloat162float(w1[(size_t)(*prev_tok) * MTP_MRANK + (i - MTP_MRANK)]);
  } else if (i < 2 * MTP_MRANK + D) {
    v = cur_i[i - 2 * MTP_MRANK];
  } else {
    v = f_rnn_all[(size_t)args[2] * D + (i - (2 * MTP_MRANK + D))];
  }
  out[i] = __float2half(v);
}

// ---- Markov RNN gate update: joint[768] + bias[768] -> state = g*state + (1-g)*c, markov_out = f16(tanh(j2)).
// grid 1, block 256
static __global__ void mtp_markov_update(const float* __restrict__ joint, const float* __restrict__ bias,
                                         float* __restrict__ state, __half* __restrict__ markov_out) {
  const int i = threadIdx.x;
  const float g = ops::sigmoidf(joint[i] + bias[i]);
  const float c = tanhf(joint[MTP_MRANK + i] + bias[MTP_MRANK + i]);
  const float m = tanhf(joint[2 * MTP_MRANK + i] + bias[2 * MTP_MRANK + i]);
  state[i] = g * state[i] + (1.f - g) * c;
  markov_out[i] = __float2half(m);
}

// ---- Combine base_i + markov_bias + w2_bias + softcap (30*tanh(x/30)). grid ceil(PADDED_VOCAB/256), block 256
static __global__ void mtp_combine_logits(const float* __restrict__ base_i, const float* __restrict__ bias,
                                          const float* __restrict__ w2_b, float* __restrict__ out) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= PADDED_VOCAB) return;
  if (v < UNPADDED_VOCAB) {
    const float x = base_i[v] + bias[v] + w2_b[v];
    out[v] = LOGIT_SOFTCAP * tanhf(x / LOGIT_SOFTCAP);
  } else {
    out[v] = -INFINITY;
  }
}

// ---- Argmax + top-1 softmax probability over [UNPADDED_VOCAB] logits for cost-aware draft length planning.
// grid 1, block 1024
static __global__ void mtp_argmax_prob(const float* __restrict__ logits, int* __restrict__ tok_out,
                                       float* __restrict__ prob_out) {
  __shared__ float s_val[32];
  __shared__ int s_idx[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float bv = -INFINITY;
  int bi = 0;
  for (int v = tid; v < UNPADDED_VOCAB; v += 1024) {
    const float x = logits[v];
    if (x > bv) { bv = x; bi = v; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    bv = s_val[lane];
    bi = s_idx[lane];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[0] = bv; s_idx[0] = bi; }
  }
  __syncthreads();
  const float mv = s_val[0];
  float se = 0.f;
  for (int v = tid; v < UNPADDED_VOCAB; v += 1024) se += __expf(logits[v] - mv);
  se = ops::warp_sum(se);
  if (lane == 0) s_val[warp] = se;
  __syncthreads();
  if (warp == 0) {
    se = ops::warp_sum(s_val[lane]);
    if (lane == 0) {
      *tok_out = s_idx[0];
      *prob_out = 1.f / se;
    }
  }
}

// ---- On-GPU BF16 -> NVFP4 tile pack (fragment-native E2M1 + E4M3 block scales, matching fp4_gemm.cuh).
// Grid (k/64, n/16), block 64. amax: single uint32 float bit-pattern from f16w::absmax.
__device__ __forceinline__ uint8_t ink2_e2m1(float q) {
  const float a = fabsf(q);
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;
  idx = min(idx, 7);
  return (uint8_t)(idx | (q < 0.f ? 8 : 0));
}

static __global__ void quant_pack_fp4_bf16(const __nv_bfloat16* __restrict__ w, int k, const unsigned* __restrict__ amax,
                                           uint8_t* __restrict__ wq, uint8_t* __restrict__ sq) {
  const int kt = blockIdx.x, mt = blockIdx.y, KT = gridDim.x, rr = threadIdx.x >> 2, j = threadIdx.x & 3;
  float s2 = __uint_as_float(*amax) / (6.f * 448.f);
  if (s2 == 0.f) s2 = 1.f / (6.f * 448.f);
  const __nv_bfloat16* src = w + (size_t)(mt * 16 + rr) * k + kt * 64 + j * 16;
  float v[16], bm = 0.f;
#pragma unroll
  for (int e = 0; e < 16; e++) { v[e] = __bfloat162float(src[e]); bm = fmaxf(bm, fabsf(v[e])); }
  const __nv_fp8_e4m3 sc(bm / 6.f / s2);
  float scf = (float)sc * s2;
  if (scf == 0.f) scf = 1.f;
  const size_t tile = (size_t)mt * KT + kt;
  sq[tile * 64 + rr * 4 + j] = sc.__x;
  const int g = rr & 7, rhi = rr >> 3;
#pragma unroll
  for (int e = 0; e < 16; e += 2) {
    const int hi8 = e >> 3, t = (e & 7) >> 1, b = rhi + 2 * hi8, lane = g * 4 + t;
    const uint8_t lo = ink2_e2m1(v[e] / scf), hi = ink2_e2m1(v[e + 1] / scf);
    wq[tile * 512 + lane * 16 + j * 4 + b] = (uint8_t)(lo | (hi << 4));
  }
}

}  // namespace ve::ink2
