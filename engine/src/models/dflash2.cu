// DFlash2 block drafter (research/14-dflash2-spec.md). See dflash2.h.
#include "models/dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#include "comm/comm.h"
#include "core/check.h"
#include "core/json.h"
#include "core/safetensors.h"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp4_lt.cuh"
#include "kernels/ops.cuh"

namespace ve {

// shared-memory opt-in of the staged FP4 GEMMs (9..32 rows) the drafter launches
template <int N>
static void set_st_attr() {
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense_st<N, (N > 16 ? 4 : 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)fp4_st_smem<N, (N > 16 ? 4 : 2)>()));
}
template <int... I>
static void set_st_attrs(std::integer_sequence<int, I...>) { (set_st_attr<I + 9>(), ...); }

namespace df {

constexpr int HD = Dflash2::HD;

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

// y[r] = w * bf16(x[r] * rsqrt(mean(x^2) + eps)) (Qwen3 RMSNorm: fp32 statistics, normalized value rounded to the
// activation dtype, then the weight). grid rows, block 256
__global__ void rmsnorm(const float* __restrict__ x, int ld_in, const __nv_bfloat16* __restrict__ w, int n, float eps,
                        float* __restrict__ out, __half* __restrict__ out_h) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * ld_in;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = round_bf16(xr[i] * rs) * bf(w[i]);
    if (out) out[(size_t)blockIdx.x * n + i] = v;
    if (out_h) out_h[(size_t)blockIdx.x * n + i] = __float2half(v);
  }
}

// two-tap grouped dynamic conv along the block rows (spec 3.4): coef_{s,tap}[t][c] = base[s][tap][c] + kd[t][s][tap][c/16];
// out[t] = coef0 * y[t] + coef1 * y[t-1] (y[-1] = 0) [+ resid[t]]. grid (D / 256, rows), block 256
__global__ void conv2(const float* __restrict__ y, const float* __restrict__ kd, const __nv_bfloat16* __restrict__ base,
                      int side, const float* resid, float* out, __half* __restrict__ out_h, int D, int B) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, g = c >> 4;
  const int NG = D >> 4, KP = 4 * NG;
  const float* k = kd + (size_t)t * KP + side * (2 * NG);
  const float c0 = round_bf16(bf(base[(side * 2 + 0) * D + c]) + k[g]);
  const float c1 = round_bf16(bf(base[(side * 2 + 1) * D + c]) + k[NG + g]);
  float v = c0 * y[(size_t)t * D + c];
  if (t % B > 0) v += c1 * y[(size_t)(t - 1) * D + c];   // rows of several blocks: taps stay inside a block
  v = round_bf16(v);
  if (resid) v += resid[(size_t)t * D + c];
  out[(size_t)t * D + c] = v;
  if (out_h) out_h[(size_t)t * D + c] = __float2half(v);
}

// per-head RMSNorm (128 dims, weight w) then NeoX RoPE at position pos0 + row. In: x [rows][nh][128]
// fp32. Out: fp32 in place, or bf16 into a ring ([pos % RING][nh * 128]). grid (nh, rows), block 128
__global__ void head_norm_rope(float* x, const __nv_bfloat16* __restrict__ w, int nh, float eps,
                               const float* __restrict__ inv_freq, int pos0,
                               __nv_bfloat16* __restrict__ ring, const int* __restrict__ pos_dev = nullptr, int B = Dflash2::B) {
  __shared__ float sh[32];
  __shared__ float v[HD];
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = pos_dev ? pos_dev[r / B] + r % B : pos0 + r;   // block rows: their block's P + row
  float* xr = x + ((size_t)r * nh + h) * HD;
  const float a = xr[d];
  const float rs = rsqrtf(ops::block_sum(a * a, sh) / HD + eps);
  v[d] = round_bf16(round_bf16(a * rs) * bf(w[d]));
  __syncthreads();
  const int j = d & 63;
  const float ang = (float)pos * inv_freq[j];
  const float cs = round_bf16(cosf(ang)), sn = round_bf16(sinf(ang));
  const float o = d < 64 ? v[d] * cs - v[d + 64] * sn : v[d] * cs + v[d - 64] * sn;
  if (ring) ring[(size_t)(pos % Dflash2::RING) * nh * HD + h * HD + d] = __float2bfloat16(o);
  else xr[d] = round_bf16(o);
}

// V rows (fp32 [rows][nh*128]) -> bf16 ring at positions pos0 + row. grid rows, block 256
__global__ void v_to_ring(const float* __restrict__ v, int n, int pos0, __nv_bfloat16* __restrict__ ring) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    ring[(size_t)((pos0 + r) % Dflash2::RING) * n + i] = __float2bfloat16(v[(size_t)r * n + i]);
}

// Batched absorb helpers: per-row (src_row, slot, pos) across multiple sequences in a single pass
__global__ void bf16_to_half_gather(const __nv_bfloat16* __restrict__ taps, const int* __restrict__ src_row, int row_elems,
                                    __half* __restrict__ out) {
  const int r = blockIdx.x;
  const __nv_bfloat16* src = taps + (size_t)src_row[r] * row_elems;
  __half* dst = out + (size_t)r * row_elems;
  for (int i = threadIdx.x; i < row_elems; i += blockDim.x) dst[i] = __float2half(bf(src[i]));
}

__global__ void head_norm_rope_multi(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int nh, float eps,
                                     const float* __restrict__ inv_freq, const int* __restrict__ pos_row,
                                     const int* __restrict__ slot_row, __nv_bfloat16* __restrict__ ring0, size_t slot_stride) {
  __shared__ float sh[32];
  __shared__ float v[HD];
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = pos_row[r], slot = slot_row[r];
  const float* xr = x + ((size_t)r * nh + h) * HD;
  const float a = xr[d];
  const float rs = rsqrtf(ops::block_sum(a * a, sh) / HD + eps);
  v[d] = round_bf16(round_bf16(a * rs) * bf(w[d]));
  __syncthreads();
  const int j = d & 63;
  const float ang = (float)pos * inv_freq[j];
  const float cs = round_bf16(cosf(ang)), sn = round_bf16(sinf(ang));
  const float o = d < 64 ? v[d] * cs - v[d + 64] * sn : v[d] * cs + v[d - 64] * sn;
  __nv_bfloat16* ring = ring0 + (size_t)slot * slot_stride;
  ring[(size_t)(pos % Dflash2::RING) * nh * HD + h * HD + d] = __float2bfloat16(o);
}

__global__ void v_to_ring_multi(const float* __restrict__ v, int n, const int* __restrict__ pos_row,
                                const int* __restrict__ slot_row, __nv_bfloat16* __restrict__ ring0, size_t slot_stride) {
  const int r = blockIdx.x;
  const int pos = pos_row[r], slot = slot_row[r];
  __nv_bfloat16* ring = ring0 + (size_t)slot * slot_stride;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    ring[(size_t)(pos % Dflash2::RING) * n + i] = __float2bfloat16(v[(size_t)r * n + i]);
}

// attention of block row i (query position P + i) and head h over the context positions p in [max(0, P+i-WIN), P)
// (ring) and the 8 block keys (non-causal). 4 warps split the keys (online softmax each), merged at the end.
// q fp32 [8][H][128]; kb/vb fp32 [8][HKV][128]; out f16 [8][H*128]. grid (H, 8), block 128
__global__ void attn(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                     const __nv_bfloat16* __restrict__ ck, const __nv_bfloat16* __restrict__ cv, size_t slot_stride,
                     __half* __restrict__ out, int H, int HKV, const int* __restrict__ P_dev, const int* __restrict__ slot_dev,
                     int B) {
  // this rank's heads; several blocks: grid y = blocks * B, block b's first position P_dev[b] and context ring of slot
  // slot_dev[b] (ck / cv: this layer's ring of slot 0, slot_stride apart)
  const int KV = HKV * HD;
  const int blk = blockIdx.y / B, P = P_dev[blk];
  ck += (size_t)slot_dev[blk] * slot_stride; cv += (size_t)slot_dev[blk] * slot_stride;
  q += (size_t)blk * B * H * HD; kb += (size_t)blk * B * KV; vb += (size_t)blk * B * KV;
  out += (size_t)blk * B * H * HD;
  const int h = blockIdx.x, i = blockIdx.y % B, hk = h / (H / HKV), lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int lo = max(0, P + i - Dflash2::WIN), nctx = P - lo, nk = nctx + B;
  const float scale = rsqrtf((float)HD);
  float qv[4];
#pragma unroll
  for (int e = 0; e < 4; e++) qv[e] = q[((size_t)i * H + h) * HD + lane * 4 + e];
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = w; k < nk; k += 4) {
    float kv[4], vv[4];
    if (k < nctx) {
      const size_t off = (size_t)((lo + k) % Dflash2::RING) * KV + hk * HD + lane * 4;
#pragma unroll
      for (int e = 0; e < 4; e++) { kv[e] = bf(ck[off + e]); vv[e] = bf(cv[off + e]); }
    } else {
      const size_t off = (size_t)(k - nctx) * KV + hk * HD + lane * 4;
#pragma unroll
      for (int e = 0; e < 4; e++) { kv[e] = kb[off + e]; vv[e] = vb[off + e]; }
    }
    float s = qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
    s = ops::warp_sum(s) * scale;
    const float mn = fmaxf(m, s), cf = __expf(m - mn), p = __expf(s - mn);
    l = l * cf + p;
#pragma unroll
    for (int e = 0; e < 4; e++) acc[e] = acc[e] * cf + p * vv[e];
    m = mn;
  }
  __shared__ float sm[4], sl[4], sacc[4][HD];
  if (lane == 0) { sm[w] = m; sl[w] = l; }
#pragma unroll
  for (int e = 0; e < 4; e++) sacc[w][lane * 4 + e] = acc[e];
  __syncthreads();
  const int d = threadIdx.x;
  float M = -INFINITY;
  for (int u = 0; u < 4; u++) M = fmaxf(M, sm[u]);
  float L = 0.f, A = 0.f;
  for (int u = 0; u < 4; u++) {
    if (sm[u] == -INFINITY) continue;
    const float f = __expf(sm[u] - M);
    L += sl[u] * f;
    A += sacc[u][d] * f;
  }
  out[(size_t)i * H * HD + h * HD + d] = __float2half(round_bf16(A / L));
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

// Shared-KV FP16 Tensor Core (mma16816) block attention for multi-slot DFlash2 (nb >= 2, B * G == NW * 16).
// Reads each KV vector ONCE per (block, kv_head) instead of B*G (64x) times — critical as KV grows toward 2048.
// grid (HKV, nb), block NW * 32.
template <int NW>
__global__ void attn_tc(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                        const __nv_bfloat16* __restrict__ ck, const __nv_bfloat16* __restrict__ cv, size_t slot_stride,
                        __half* __restrict__ out, int H, int HKV, const int* __restrict__ P_dev,
                        const int* __restrict__ slot_dev, int B) {
  constexpr int DF_CH = 32, DF_LD = HD + 8, NT = DF_CH / 8;
  __shared__ __align__(16) __half ks[DF_CH * DF_LD];
  __shared__ __align__(16) __half vs[DF_CH * DF_LD];
  const int hk = blockIdx.x, blk = blockIdx.y;
  const int G = H / HKV, KV = HKV * HD;
  const int P = P_dev[blk];
  ck += (size_t)slot_dev[blk] * slot_stride;
  cv += (size_t)slot_dev[blk] * slot_stride;
  q += (size_t)blk * B * H * HD;
  kb += (size_t)blk * B * KV;
  vb += (size_t)blk * B * KV;
  out += (size_t)blk * B * H * HD;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, rr = lane & 7;
  const int q_idx0 = w * 16 + g, q_idx1 = w * 16 + g + 8;
  const int i0 = q_idx0 / G, h0 = hk * G + (q_idx0 % G);
  const int i1 = q_idx1 / G, h1 = hk * G + (q_idx1 % G);

  constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
  const float* qp0 = q + ((size_t)i0 * H + h0) * HD;
  const float* qp1 = q + ((size_t)i1 * H + h1) * HD;
  uint32_t qf[8][4];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int d = k * 16 + 2 * t;
    qf[k][0] = pack_h2(qp0[d] * SCALE_LOG2, qp0[d + 1] * SCALE_LOG2);
    qf[k][1] = pack_h2(qp1[d] * SCALE_LOG2, qp1[d + 1] * SCALE_LOG2);
    qf[k][2] = pack_h2(qp0[d + 8] * SCALE_LOG2, qp0[d + 9] * SCALE_LOG2);
    qf[k][3] = pack_h2(qp1[d + 8] * SCALE_LOG2, qp1[d + 9] * SCALE_LOG2);
  }

  const int lo_blk = max(0, P - Dflash2::WIN), nctx = P - lo_blk, nk = nctx + B;
  const int min_k0 = max(0, P + i0 - Dflash2::WIN) - lo_blk;
  const int min_k1 = max(0, P + i1 - Dflash2::WIN) - lo_blk;
  const int min_k_max = max(min_k0, min_k1);
  const int nch = (nk + DF_CH - 1) / DF_CH;

  const uint32_t kb0 = (uint32_t)__cvta_generic_to_shared(ks);
  const uint32_t vb0 = (uint32_t)__cvta_generic_to_shared(vs);

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[i][e] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  for (int c = 0; c < nch; c++) {
    const int k0_ch = c * DF_CH;
    for (int idx = tid; idx < DF_CH * (HD / 8); idx += NW * 32) {
      const int j = idx >> 4, pc = idx & 15, k = k0_ch + j;
      uint4 hk_u, hv_u;
      if (k < nctx) {
        const size_t off = (size_t)((lo_blk + k) % Dflash2::RING) * KV + hk * HD + pc * 8;
        const uint4 ku = *reinterpret_cast<const uint4*>(ck + off);
        const uint4 vu = *reinterpret_cast<const uint4*>(cv + off);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
        __half2* kh2 = reinterpret_cast<__half2*>(&hk_u);
        __half2* vh2 = reinterpret_cast<__half2*>(&hv_u);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          kh2[e] = __float22half2_rn(__bfloat1622float2(k2[e]));
          vh2[e] = __float22half2_rn(__bfloat1622float2(v2[e]));
        }
      } else if (k < nk) {
        const size_t off = (size_t)(k - nctx) * KV + hk * HD + pc * 8;
        const float4 kf0 = *reinterpret_cast<const float4*>(kb + off);
        const float4 kf1 = *reinterpret_cast<const float4*>(kb + off + 4);
        const float4 vf0 = *reinterpret_cast<const float4*>(vb + off);
        const float4 vf1 = *reinterpret_cast<const float4*>(vb + off + 4);
        __half2* kh2 = reinterpret_cast<__half2*>(&hk_u);
        __half2* vh2 = reinterpret_cast<__half2*>(&hv_u);
        kh2[0] = __floats2half2_rn(kf0.x, kf0.y); kh2[1] = __floats2half2_rn(kf0.z, kf0.w);
        kh2[2] = __floats2half2_rn(kf1.x, kf1.y); kh2[3] = __floats2half2_rn(kf1.z, kf1.w);
        vh2[0] = __floats2half2_rn(vf0.x, vf0.y); vh2[1] = __floats2half2_rn(vf0.z, vf0.w);
        vh2[2] = __floats2half2_rn(vf1.x, vf1.y); vh2[3] = __floats2half2_rn(vf1.z, vf1.w);
      } else {
        hk_u = make_uint4(0, 0, 0, 0);
        hv_u = make_uint4(0, 0, 0, 0);
      }
      *reinterpret_cast<uint4*>(ks + j * DF_LD + pc * 8) = hk_u;
      *reinterpret_cast<uint4*>(vs + j * DF_LD + pc * 8) = hv_u;
    }
    __syncthreads();

    float s[NT][4];
#pragma unroll
    for (int n = 0; n < NT; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
#pragma unroll
      for (int n = 0; n < NT; n += 2) {
        uint32_t b0, b1, b2, b3;
        ldsm4(kb0 + (uint32_t)(((n * 8 + (mi >> 1) * 8 + rr) * DF_LD + k * 16 + (mi & 1) * 8) * 2), b0, b1, b2, b3);
        fp4::mma16816(s[n], qf[k], b0, b1);
        fp4::mma16816(s[n + 1], qf[k], b2, b3);
      }
    }
    if (k0_ch < min_k_max || k0_ch + DF_CH > nk) {
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const int ka = k0_ch + n * 8 + 2 * t, kb_i = ka + 1;
        if (ka < min_k0 || ka >= nk) s[n][0] = -INFINITY;
        if (kb_i < min_k0 || kb_i >= nk) s[n][1] = -INFINITY;
        if (ka < min_k1 || ka >= nk) s[n][2] = -INFINITY;
        if (kb_i < min_k1 || kb_i >= nk) s[n][3] = -INFINITY;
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
    if (a0 != 1.f) {
#pragma unroll
      for (int i = 0; i < 16; i++) { o[i][0] *= a0; o[i][1] *= a0; }
    }
    if (a1 != 1.f) {
#pragma unroll
      for (int i = 0; i < 16; i++) { o[i][2] *= a1; o[i][3] *= a1; }
    }
    float ps0 = 0.f, ps1 = 0.f;
    uint32_t pf[DF_CH / 16][4];
#pragma unroll
    for (int k = 0; k < DF_CH / 16; k++) {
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
    for (int k = 0; k < DF_CH / 16; k++) {
#pragma unroll
      for (int p = 0; p < 8; p++) {
        uint32_t b0, b1, b2, b3;
        ldsm4t(vb0 + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * DF_LD + p * 16 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
        fp4::mma16816(o[2 * p], pf[k], b0, b1);
        fp4::mma16816(o[2 * p + 1], pf[k], b2, b3);
      }
    }
    __syncthreads();
  }

  const float il0 = l0 > 0.f ? 1.f / l0 : 0.f;
  const float il1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int d = i * 8 + 2 * t;
    const size_t oi0 = ((size_t)i0 * H + h0) * HD + d;
    const size_t oi1 = ((size_t)i1 * H + h1) * HD + d;
    *reinterpret_cast<__half2*>(out + oi0) = __floats2half2_rn(round_bf16(o[i][0] * il0), round_bf16(o[i][1] * il0));
    *reinterpret_cast<__half2*>(out + oi1) = __floats2half2_rn(round_bf16(o[i][2] * il1), round_bf16(o[i][3] * il1));
  }
}

__global__ void swiglu(const float* __restrict__ g, const float* __restrict__ u, int n, __half* __restrict__ out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float a = round_bf16(g[i]), b = round_bf16(u[i]);
  out[i] = __float2half(round_bf16(round_bf16(a / (1.f + __expf(-a))) * b));
}

// Fused single-pass BF16 SwiGLU (g_bf, u_bf from cublasLt * s2_in[r]) -> direct cuBLASLt NVFP4 (q_rm, qs_sw, s2_out).
// Eliminates 2x bf16_scale_to_f32 + swiglu + quant_rows_lt. Safe when s2_out == s2_in. grid R, block 256.
__global__ void swiglu_bf16_a4(const __nv_bfloat16* __restrict__ g_bf, const __nv_bfloat16* __restrict__ u_bf,
                               const float* __restrict__ s2_in, int F, uint8_t* __restrict__ q_rm,
                               uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = F >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* g = g_bf + (size_t)r * F;
  const __nv_bfloat16* u = u_bf + (size_t)r * F;
  uint8_t* qr = q_rm + (size_t)r * (F >> 1);
  const float sc = s2_in[r];
  constexpr float S2_GUESS = 0.02f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;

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

__device__ __forceinline__ uint16_t bf16_topk_key(uint16_t u) {
  return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

// Direct 2-pass BF16 top-K radix select on cublasLt lm_head output (V % 8 == 0, s2[r] > 0, mult > 0).
// Eliminates bf16_scale_to_f32 + scale_softcap + 5-pass FP32 topk_rows (~8x less DRAM traffic).
// Applies s2[r] and optional mult/softcap only to the final K winners. grid R, block 1024.
__global__ void __launch_bounds__(1024) topk_rows_bf16(const __nv_bfloat16* __restrict__ y_bf,
                                                       const float* __restrict__ s2, int V, int vocab_off, int K,
                                                       float mult, float cap, float* __restrict__ cand) {
  constexpr int FAST_CAP = 512;
  __shared__ unsigned hist4[4][256];
  __shared__ unsigned hist_lo[256];
  __shared__ unsigned s_bin_hi, s_bin_lo, s_fast, s_rem_k;
  __shared__ int n_buf, n_gt, n_eq;
  __shared__ uint32_t ck[FAST_CAP];
  __shared__ int ci[FAST_CAP];
  __shared__ uint16_t cu[FAST_CAP];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* row = y_bf + (size_t)r * V;
  const uint4* r4 = reinterpret_cast<const uint4*>(row);
  const int v8 = V >> 3;
  const int bank = tid & 3;

  // Pass 1: histogram of high 8 bits of 16-bit monotone BF16 key (4-way banked SMEM)
  hist4[tid >> 8][tid & 255] = 0;
  __syncthreads();
  for (int i = tid; i < v8; i += 1024) {
    const uint4 u = r4[i];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
#pragma unroll
    for (int j = 0; j < 8; j++) atomicAdd(&hist4[bank][bf16_topk_key(h[j]) >> 8], 1u);
  }
  __syncthreads();
  if (tid < 256) hist_lo[tid] = hist4[0][tid] + hist4[1][tid] + hist4[2][tid] + hist4[3][tid];
  __syncthreads();
  if (tid == 0) {
    unsigned cum = 0;
    int bin = 255;
    for (; bin > 0; bin--) {
      if (cum + hist_lo[bin] >= (unsigned)K) break;
      cum += hist_lo[bin];
    }
    s_bin_hi = (unsigned)bin;
    s_rem_k = (unsigned)K - cum;
    s_fast = (cum + hist_lo[bin] <= (unsigned)FAST_CAP) ? 1u : 0u;
    n_buf = 0; n_gt = 0; n_eq = 0;
  }
  __syncthreads();
  const unsigned bin_hi = s_bin_hi;
  const auto finalize_val = [&](uint16_t raw_u) -> float {
    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&raw_u);
    float v = __bfloat162float(b) * s2[r];
    if (cap > 0.f) v = cap * tanhf(v * (mult / cap));
    else if (mult != 1.f) v *= mult;
    return v;
  };

  if (s_fast) {
    // Fast path (99.999%): Pass 2 collects all <= 512 elements with (key >> 8) >= bin_hi directly!
    for (int i = tid; i < v8; i += 1024) {
      const uint4 u = r4[i];
      const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
      const int base = (i << 3) + vocab_off;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint16_t k16 = bf16_topk_key(h[j]);
        if ((k16 >> 8) >= bin_hi) {
          const int pos = atomicAdd(&n_buf, 1);
          if (pos < FAST_CAP) {
            ck[pos] = (uint32_t)k16 + 1u;   // +1 so 0 is strictly below all valid keys
            ci[pos] = base + j;
            cu[pos] = h[j];
          }
        }
      }
    }
    __syncthreads();
    // Warp 0 extracts top-K in parallel (exact descending key, ascending id ties)
    if (tid < 32) {
      const int n = min(n_buf, FAST_CAP);
      float* o = cand + (size_t)r * K * 2;
      for (int out_k = 0; out_k < K; out_k++) {
        uint32_t bk = 0;
        int bi = 0x7fffffff, bs = -1;
        for (int p = tid; p < n; p += 32) {
          const uint32_t kv = ck[p];
          const int iv = ci[p];
          if (kv > bk || (kv == bk && kv != 0 && iv < bi)) { bk = kv; bi = iv; bs = p; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const uint32_t ok = __shfl_xor_sync(0xffffffffu, bk, off);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
          const int os = __shfl_xor_sync(0xffffffffu, bs, off);
          if (ok > bk || (ok == bk && ok != 0 && oi < bi)) { bk = ok; bi = oi; bs = os; }
        }
        if (tid == 0) {
          if (bs >= 0) {
            o[2 * out_k] = finalize_val(cu[bs]);
            o[2 * out_k + 1] = __int_as_float(bi);
            ck[bs] = 0;
          } else {
            o[2 * out_k] = -INFINITY;
            o[2 * out_k + 1] = __int_as_float(0x7fffffff);
          }
        }
        __syncwarp();
      }
    }
    return;
  }

  // Fallback path when >512 elements share bin_hi: Pass 2 low-byte histogram, Pass 3 collect
  if (tid < 256) hist_lo[tid] = 0;
  __syncthreads();
  for (int i = tid; i < v8; i += 1024) {
    const uint4 u = r4[i];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint16_t k16 = bf16_topk_key(h[j]);
      if ((k16 >> 8) == bin_hi) atomicAdd(&hist_lo[k16 & 255u], 1u);
    }
  }
  __syncthreads();
  if (tid == 0) {
    unsigned cum = 0, need = s_rem_k;
    int bin = 255;
    for (; bin > 0; bin--) {
      if (cum + hist_lo[bin] >= need) break;
      cum += hist_lo[bin];
    }
    s_bin_lo = (unsigned)bin;
  }
  __syncthreads();
  const uint16_t thr = (uint16_t)((bin_hi << 8) | s_bin_lo);
  for (int i = tid; i < v8; i += 1024) {
    const uint4 u = r4[i];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
    const int base = (i << 3) + vocab_off;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint16_t k16 = bf16_topk_key(h[j]);
      if (k16 > thr) {
        const int s = atomicAdd(&n_gt, 1);
        if (s < 64) { ck[s] = k16; ci[s] = base + j; cu[s] = h[j]; }
      } else if (k16 == thr) {
        const int s = atomicAdd(&n_eq, 1);
        if (s < 256) { ci[64 + s] = base + j; cu[64] = h[j]; }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int ng = min(n_gt, 64), ne = min(n_eq, 256);
    for (int a = 1; a < ng; a++) {
      const uint32_t xk = ck[a]; const int xi = ci[a]; const uint16_t xu = cu[a]; int b = a;
      while (b > 0 && (ck[b - 1] < xk || (ck[b - 1] == xk && ci[b - 1] > xi))) {
        ck[b] = ck[b - 1]; ci[b] = ci[b - 1]; cu[b] = cu[b - 1]; b--;
      }
      ck[b] = xk; ci[b] = xi; cu[b] = xu;
    }
    for (int a = 65; a < 64 + ne; a++) {
      const int xi = ci[a]; int b = a;
      while (b > 64 && ci[b - 1] > xi) { ci[b] = ci[b - 1]; b--; }
      ci[b] = xi;
    }
    float* o = cand + (size_t)r * K * 2;
    int w = 0;
    for (int a = 0; a < ng && w < K; a++, w++) { o[2 * w] = finalize_val(cu[a]); o[2 * w + 1] = __int_as_float(ci[a]); }
    const float eq_v = ne > 0 ? finalize_val(cu[64]) : -INFINITY;
    for (int a = 0; a < ne && w < K; a++, w++) { o[2 * w] = eq_v; o[2 * w + 1] = __int_as_float(ci[64 + a]); }
    for (; w < K; w++) { o[2 * w] = -INFINITY; o[2 * w + 1] = __int_as_float(0x7fffffff); }
  }
}

// rows 1..B-1 of every block (the draft positions), RMSNorm with weight w -> f16 [blocks * (B-1)][D].
__global__ void rmsnorm_drafts(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int D, float eps,
                               __half* __restrict__ out_h, int B) {
  __shared__ float sh[32];
  const int r = blockIdx.x, src = (r / (B - 1)) * B + 1 + r % (B - 1);
  const float* xr = x + (size_t)src * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out_h[(size_t)r * D + i] = __float2half(round_bf16(xr[i] * rs) * bf(w[i]));
}

__global__ void scale_softcap(float* __restrict__ logits, size_t n, float mult, float cap) {
  const float k = cap > 0.f ? (mult / cap) : mult;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    logits[i] = cap > 0.f ? (cap * tanhf(logits[i] * k)) : (logits[i] * k);
}

// block rows: row 0 = embed(tok), rows 1..7 = embed(MASK) (ids [blocks][8]). grid blocks * 8, block 256
__global__ void embed_block(const __nv_bfloat16* __restrict__ E, const int* __restrict__ ids, int D, float* __restrict__ x) {
  const int r = blockIdx.x, id = ids[r];
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[(size_t)r * D + i] = bf(E[(size_t)id * D + i]);
}

__global__ void bf16_to_half(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __float2half(bf(in[i]));
}

// Unscale BF16 cublasLt output by per-row s2[r] -> FP32 y[rows][N]. grid (min(4096, ceil(rows*N/512))), block 256
__global__ void bf16_scale_to_f32(const __nv_bfloat16* __restrict__ in, const float* __restrict__ s2,
                                  float* __restrict__ out, int rows, int N) {
  const size_t n2 = (size_t)rows * (N >> 1);
  const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(in);
  float2* o2 = reinterpret_cast<float2*>(out);
  const int nh = N >> 1;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n2; idx += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(idx / nh);
    const float sc = s2[r];
    const float2 v = __bfloat1622float2(i2[idx]);
    o2[idx] = make_float2(v.x * sc, v.y * sc);
  }
}

// Helper: quantize 16 floats into NVFP4 E2M1 + swizzled UE4M3 scale for cuBLASLt
__device__ __forceinline__ void emit_a4_blk(int r, int b, int kb, int K, const float (&v)[16], float amax,
                                            float row_s2, uint8_t* q_rm, uint8_t* qs_sw) {
  const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr_s = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
  float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr_s)), row_s2);
  if (scf == 0.f) scf = 1.f;
  const float inv = __frcp_rn(scf);
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) w0 |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
  for (int i = 0; i < 8; i++) w1 |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
  *reinterpret_cast<uint2*>(q_rm + (size_t)r * (K >> 1) + b * 8) = make_uint2(w0, w1);
  qs_sw[fp4_lt::swizzle_idx(r, b, kb)] = sc8;
}

// Fused RMSNorm -> FP32 u_out + direct cuBLASLt NVFP4 (q_rm, qs_sw, s2_out). Eliminates quant_rows_lt. grid R, block 256.
__global__ void rmsnorm_a4(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int D, float eps,
                           float* __restrict__ u_out, uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw,
                           float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = D >> 4, kb = fp4_lt::pad4(nb);
  const float* xr = x + (size_t)r * D;
  float* ur = u_out ? (u_out + (size_t)r * D) : nullptr;
  float ss = 0.f;
  const float4* x4 = reinterpret_cast<const float4*>(xr);
  for (int i = tid; i < (D >> 2); i += 256) {
    const float4 a = x4[i];
    ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  }
  const float rs = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  // 1-pass optimistic S2_GUESS with exact fallback (vectorized float4/uint4 loads/stores)
  constexpr float S2_GUESS = 0.03f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
  auto pass = [&](float row_s2, bool write_u, bool track_max) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      const int o = b * 16;
      const float4* xb = reinterpret_cast<const float4*>(xr + o);
      const uint4 w0 = reinterpret_cast<const uint4*>(w + o)[0];
      const uint4 w1 = reinterpret_cast<const uint4*>(w + o)[1];
      const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      float v[16], am = 0.f;
      float4* ub = (write_u && ur) ? reinterpret_cast<float4*>(ur + o) : nullptr;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 xv = xb[q];
        const float2 wb0 = __bfloat1622float2(q < 2 ? wp0[2 * q] : wp1[2 * (q - 2)]);
        const float2 wb1 = __bfloat1622float2(q < 2 ? wp0[2 * q + 1] : wp1[2 * (q - 2) + 1]);
        const float v0 = round_bf16(xv.x * rs) * wb0.x;
        const float v1 = round_bf16(xv.y * rs) * wb0.y;
        const float v2 = round_bf16(xv.z * rs) * wb1.x;
        const float v3 = round_bf16(xv.w * rs) * wb1.y;
        v[4 * q] = v0; v[4 * q + 1] = v1; v[4 * q + 2] = v2; v[4 * q + 3] = v3;
        if (ub) ub[q] = make_float4(v0, v1, v2, v3);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
      }
      if (track_max) rmax = fmaxf(rmax, am);
      emit_a4_blk(r, b, kb, D, v, am, row_s2, q_rm, qs_sw);
    }
    return rmax;
  };
  const float rmax = pass(S2_GUESS, true, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  pass(exact_s2, false, false);
}

// RMSNorm writing FP32 u_out and BF16 bf_out (for cuBLASLt BF16 kernel_projection). grid R, block 256.
__global__ void rmsnorm_bf16(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int D, float eps,
                             float* __restrict__ u_out, __nv_bfloat16* __restrict__ bf_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)r * D;
  float ss = 0.f;
  for (int i = tid; i < D; i += 256) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  float* ur = u_out + (size_t)r * D;
  __nv_bfloat16* br = bf_out + (size_t)r * D;
  for (int i = tid; i < D; i += 256) {
    const float val = round_bf16(xr[i] * rs) * bf(w[i]);
    ur[i] = val;
    br[i] = __float2bfloat16(val);
  }
}

// Fused bf16_scale(kd_bf * s2_in -> kd_out) [or direct FP32 kd_out when kd_bf == nullptr] + conv2(side=0) -> direct cuBLASLt NVFP4.
// Safe when s2_out == s2_in (each block r reads s2_in[r] once before writing s2_out[r]). grid R, block 256.
__global__ void conv2_side0_a4(const float* __restrict__ u, const __nv_bfloat16* __restrict__ kd_bf,
                               const float* __restrict__ s2_in, const __nv_bfloat16* __restrict__ base,
                               float* __restrict__ kd_out, int D, int B,
                               uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  __shared__ float sk0[512], sk1[512];   // D <= 8192 -> NG <= 512
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = D >> 4, kb = fp4_lt::pad4(nb), KP = 4 * nb;
  float* kdst = kd_out + (size_t)r * KP;
  if (kd_bf) {
    const float sc = s2_in[r];
    const __nv_bfloat16* ksrc = kd_bf + (size_t)r * KP;
    for (int i = tid; i < KP; i += 256) {
      const float kv = bf(ksrc[i]) * sc;
      kdst[i] = kv;
      if (i < nb) sk0[i] = kv;
      else if (i < 2 * nb) sk1[i - nb] = kv;
    }
  } else {
    for (int i = tid; i < 2 * nb; i += 256) {
      const float kv = kdst[i];
      if (i < nb) sk0[i] = kv;
      else sk1[i - nb] = kv;
    }
  }
  __syncthreads();
  const float* ur = u + (size_t)r * D;
  const float* up = (r % B > 0) ? (u + (size_t)(r - 1) * D) : nullptr;
  constexpr float S2_GUESS = 0.01f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
  auto pass = [&](float row_s2, bool track_max) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      const float k0 = sk0[b], k1 = sk1[b];
      const int o = b * 16;
      float v[16], am = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float c0 = round_bf16(bf(base[o + i]) + k0);
        float val = c0 * ur[o + i];
        if (up) {
          const float c1 = round_bf16(bf(base[D + o + i]) + k1);
          val += c1 * up[o + i];
        }
        val = round_bf16(val);
        v[i] = val;
        am = fmaxf(am, fabsf(val));
      }
      if (track_max) rmax = fmaxf(rmax, am);
      emit_a4_blk(r, b, kb, D, v, am, row_s2, q_rm, qs_sw);
    }
    return rmax;
  };
  const float rmax = pass(S2_GUESS, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  pass(exact_s2, false);
}

// Fused QKV prep directly from BF16 wqkv_lt output [R, (Hl + 2*HKVl)*HD]:
// head RMSNorm (scale-invariant!) + RoPE for Q and K, * s2_in[r] for V. grid (Hl + 2*HKVl, R), block 128.
__global__ void qkv_prep_bf16(const __nv_bfloat16* __restrict__ qkv_bf, const float* __restrict__ s2_in,
                              const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
                              int Hl, int HKVl, float eps, const float* __restrict__ inv_freq,
                              const int* __restrict__ par_dev, int B,
                              float* __restrict__ q_out, float* __restrict__ kb_out, float* __restrict__ vb_out) {
  __shared__ float sh[32];
  __shared__ float v[HD];
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int tot_h = Hl + 2 * HKVl;
  const __nv_bfloat16* src = qkv_bf + ((size_t)r * tot_h + h) * HD;
  if (h >= Hl + HKVl) {
    const int hk = h - Hl - HKVl;
    vb_out[((size_t)r * HKVl + hk) * HD + d] = bf(src[d]) * s2_in[r];
    return;
  }
  const float sc = s2_in[r];
  const float a = bf(src[d]) * sc;
  const float rs = rsqrtf(ops::block_sum(a * a, sh) / (float)HD + eps);
  const __nv_bfloat16* nw = (h < Hl) ? q_norm : k_norm;
  v[d] = round_bf16(round_bf16(a * rs) * bf(nw[d]));
  __syncthreads();
  const int pos = par_dev[r / B] + r % B;
  const int j = d & 63;
  const float ang = (float)pos * inv_freq[j];
  const float cs = round_bf16(cosf(ang)), sn = round_bf16(sinf(ang));
  const float o = round_bf16(d < 64 ? v[d] * cs - v[d + 64] * sn : v[d] * cs + v[d - 64] * sn);
  if (h < Hl) q_out[((size_t)r * Hl + h) * HD + d] = o;
  else kb_out[((size_t)r * HKVl + (h - Hl)) * HD + d] = o;
}

// Fused bf16_scale(o_bf * s2_in) + conv2(side=1) + residual add into x_io (TP1). grid (D/256, R), block 256.
__global__ void conv2_side1_bf16(const __nv_bfloat16* __restrict__ o_bf, const float* __restrict__ s2_in,
                                 const float* __restrict__ kd, const __nv_bfloat16* __restrict__ base,
                                 float* __restrict__ x_io, int D, int B) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, g = c >> 4;
  const int NG = D >> 4, KP = 4 * NG;
  const float* k = kd + (size_t)t * KP + 2 * NG;
  const float c0 = round_bf16(bf(base[2 * D + c]) + k[g]);
  const float c1 = round_bf16(bf(base[3 * D + c]) + k[NG + g]);
  float v = c0 * (bf(o_bf[(size_t)t * D + c]) * s2_in[t]);
  if (t % B > 0) v += c1 * (bf(o_bf[(size_t)(t - 1) * D + c]) * s2_in[t - 1]);
  x_io[(size_t)t * D + c] += round_bf16(v);
}

// Fused single-pass BF16 SwiGLU directly from fused wgu_lt output [R, 2*F] -> cuBLASLt NVFP4. grid R, block 256.
__global__ void swiglu_gu_bf16_a4(const __nv_bfloat16* __restrict__ gu_bf, const float* __restrict__ s2_in, int F,
                                  uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = F >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* g = gu_bf + (size_t)r * (2 * F);
  const __nv_bfloat16* u = g + F;
  const float sc = s2_in[r];
  constexpr float S2_GUESS = 0.02f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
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
      emit_a4_blk(r, b, kb, F, v, amax, row_s2, q_rm, qs_sw);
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

// Fused rmsnorm_drafts -> direct cuBLASLt NVFP4 (+ optional BF16 copy for BF16 hp_w_). grid RD, block 256.
__global__ void rmsnorm_drafts_a4(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int D, float eps,
                                  int B, uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out,
                                  __nv_bfloat16* __restrict__ bf_out = nullptr) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int src = (r / (B - 1)) * B + 1 + r % (B - 1);
  const int nb = D >> 4, kb = fp4_lt::pad4(nb);
  const float* xr = x + (size_t)src * D;
  __nv_bfloat16* br = bf_out ? (bf_out + (size_t)r * D) : nullptr;
  float ss = 0.f;
  for (int i = tid; i < D; i += 256) ss += xr[i] * xr[i];
  const float rs = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  constexpr float S2_GUESS = 0.01f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
  auto pass = [&](float row_s2, bool track_max, bool write_bf) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      float v[16], am = 0.f;
      const int o = b * 16;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float val = round_bf16(xr[o + i] * rs) * bf(w[o + i]);
        v[i] = val;
        if (write_bf && br) br[o + i] = __float2bfloat16(val);
        am = fmaxf(am, fabsf(val));
      }
      if (track_max) rmax = fmaxf(rmax, am);
      emit_a4_blk(r, b, kb, D, v, am, row_s2, q_rm, qs_sw);
    }
    return rmax;
  };
  const float rmax = pass(S2_GUESS, true, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  pass(exact_s2, false, false);
}

// Fused taps BF16 (contiguous or gathered via src_row) -> direct cuBLASLt NVFP4 for absorb/absorb_multi. grid tot, block 256.
__global__ void bf16_to_a4_gather(const __nv_bfloat16* __restrict__ taps, const int* __restrict__ src_row, int K,
                                  uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int sr = src_row ? src_row[r] : r;
  const int nb = K >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* src = taps + (size_t)sr * K;
  constexpr float S2_GUESS = 0.05f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
  auto pass = [&](float row_s2, bool track_max) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      const uint4 u0 = reinterpret_cast<const uint4*>(src + b * 16)[0];
      const uint4 u1 = reinterpret_cast<const uint4*>(src + b * 16)[1];
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
      float v[16], am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 f0 = __bfloat1622float2(b0[i]), f1 = __bfloat1622float2(b1[i]);
        v[2 * i] = f0.x; v[2 * i + 1] = f0.y; v[8 + 2 * i] = f1.x; v[8 + 2 * i + 1] = f1.y;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
      }
      if (track_max) rmax = fmaxf(rmax, am);
      emit_a4_blk(r, b, kb, K, v, am, row_s2, q_rm, qs_sw);
    }
    return rmax;
  };
  const float rmax = pass(S2_GUESS, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  pass(exact_s2, false);
}

// Fused BF16 cproj -> hidden_norm RMSNorm -> direct cuBLASLt NVFP4 for absorb/absorb_multi. grid tot, block 256.
__global__ void rmsnorm_bf16_a4(const __nv_bfloat16* __restrict__ in_bf, const float* __restrict__ s2_in,
                                const __nv_bfloat16* __restrict__ w, int D, float eps,
                                uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int nb = D >> 4, kb = fp4_lt::pad4(nb);
  const __nv_bfloat16* src = in_bf + (size_t)r * D;
  const float sc = s2_in[r];
  float ss = 0.f;
  for (int i = tid; i < D; i += 256) { const float a = bf(src[i]) * sc; ss += a * a; }
  const float rs = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  constexpr float S2_GUESS = 0.01f;
  constexpr float MAX_SAFE = 6.f * 448.f * S2_GUESS;
  auto pass = [&](float row_s2, bool track_max) -> float {
    float rmax = 0.f;
    for (int b = tid; b < nb; b += 256) {
      float v[16], am = 0.f;
      const int o = b * 16;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float val = round_bf16(bf(src[o + i]) * sc * rs) * bf(w[o + i]);
        v[i] = val;
        am = fmaxf(am, fabsf(val));
      }
      if (track_max) rmax = fmaxf(rmax, am);
      emit_a4_blk(r, b, kb, D, v, am, row_s2, q_rm, qs_sw);
    }
    return rmax;
  };
  const float rmax = pass(S2_GUESS, true);
  const float row_amax = fp4_a4::block_max(rmax, sh);
  if (row_amax <= MAX_SAFE) {
    if (tid == 0) s2_out[r] = S2_GUESS;
    return;
  }
  const float exact_s2 = fmaxf(row_amax / (6.f * 448.f), 1e-12f);
  if (tid == 0) s2_out[r] = exact_s2;
  pass(exact_s2, false);
}

// Fused KV ring write directly from BF16 wkv_lt output [tot, 2*HKVl*HD] (both absorb & absorb_multi).
// grid (2*HKVl, tot), block 128.
__global__ void kv_ring_bf16_multi(const __nv_bfloat16* __restrict__ kv_bf, const float* __restrict__ s2_in,
                                   const __nv_bfloat16* __restrict__ k_norm, int HKVl, float eps,
                                   const float* __restrict__ inv_freq, const int* __restrict__ pos_row,
                                   const int* __restrict__ slot_row, int pos0_single, int slot_single,
                                   __nv_bfloat16* __restrict__ ring_k0, __nv_bfloat16* __restrict__ ring_v0,
                                   size_t slot_stride) {
  __shared__ float sh[32];
  __shared__ float v[HD];
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = pos_row ? pos_row[r] : (pos0_single + r);
  const int slot = slot_row ? slot_row[r] : slot_single;
  const __nv_bfloat16* src = kv_bf + ((size_t)r * (2 * HKVl) + h) * HD;
  const float sc = s2_in[r];
  if (h >= HKVl) {
    const int hk = h - HKVl;
    __nv_bfloat16* rv = ring_v0 + (size_t)slot * slot_stride;
    rv[(size_t)(pos % Dflash2::RING) * HKVl * HD + hk * HD + d] = __float2bfloat16(bf(src[d]) * sc);
    return;
  }
  const float a = bf(src[d]) * sc;
  const float rs = rsqrtf(ops::block_sum(a * a, sh) / (float)HD + eps);
  v[d] = round_bf16(round_bf16(a * rs) * bf(k_norm[d]));
  __syncthreads();
  const int j = d & 63;
  const float ang = (float)pos * inv_freq[j];
  const float cs = round_bf16(cosf(ang)), sn = round_bf16(sinf(ang));
  const float o = d < 64 ? v[d] * cs - v[d + 64] * sn : v[d] * cs + v[d - 64] * sn;
  __nv_bfloat16* rk = ring_k0 + (size_t)slot * slot_stride;
  rk[(size_t)(pos % Dflash2::RING) * HKVl * HD + h * HD + d] = __float2bfloat16(o);
}

// greedy selector walk (spec 5): slot e (position P+1+e), candidates (value, id) descending; score(c) = U[c] +
// sum_j A[prev][j] hp[e][j] B[cand_c][j]; pick = argmax (lowest index on ties); conf = softmax(score)[pick].
// grid blocks, block 256 (8 warps x 2 candidates)
__global__ void select_walk(const float* __restrict__ cand, const float* __restrict__ hp, const __nv_bfloat16* __restrict__ A,
                            const __nv_bfloat16* __restrict__ Bc, const int* __restrict__ tok, int slots_n,
                            int* __restrict__ out, float* __restrict__ conf) {
  constexpr int K = Dflash2::TOPK, R = Dflash2::RANK;
  const int B = slots_n + 1;
  {   // several blocks: grid x = blocks, each walks its own slots_n slots
    const int b = blockIdx.x;
    cand += (size_t)b * slots_n * K * 2; hp += (size_t)b * slots_n * R; tok += (size_t)b * B;
    out += (size_t)b * slots_n; conf += (size_t)b * slots_n;
  }
  __shared__ float S[K];
  __shared__ int prev;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (threadIdx.x == 0) prev = tok[0];
  __syncthreads();
  for (int e = 0; e < slots_n; e++) {
    const float* ce = cand + (size_t)e * K * 2;
    for (int c = w; c < K; c += 8) {
      const int id = __float_as_int(ce[2 * c + 1]);
      float s = 0.f;
      if (id >= 0 && id != 0x7fffffff)
        for (int j = lane; j < R; j += 32)
          s += bf(A[(size_t)prev * R + j]) * hp[(size_t)e * R + j] * bf(Bc[(size_t)id * R + j]);
      s = ops::warp_sum(s);
      if (lane == 0) S[c] = ce[2 * c] + s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int c = 1; c < K; c++) if (S[c] > S[best]) best = c;
      float z = 0.f;
      for (int c = 0; c < K; c++) z += __expf(S[c] - S[best]);
      out[e] = __float_as_int(ce[2 * best + 1]);
      conf[e] = 1.f / z;
      prev = out[e];
    }
    __syncthreads();
  }
}

// Best-first optimal 16-node Tree-Speculation selector walk over the already-computed cand[e] & hp[e].
// Expands the highest cumulative-probability frontier (parent_node v, candidate c) at each step:
// automatically produces a deep chain on confident code and a wide top-2/3 tree on uncertain chat/sampled text,
// using the exact same 15 A*hp*B dot products as linear select_walk (~20 us). grid blocks, block 256.
__global__ void select_walk_tree(const float* __restrict__ cand, const float* __restrict__ hp,
                                 const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ Bc,
                                 const int* __restrict__ tok, int slots_n, const float* __restrict__ inv_temp_arr,
                                 int* __restrict__ out, float* __restrict__ conf,
                                 int* __restrict__ out_par, int* __restrict__ out_dep, uint16_t* __restrict__ out_msk) {
  constexpr int K = Dflash2::TOPK, R = Dflash2::RANK, MB = Dflash2::MAX_B;
  const int B = slots_n + 1;
  const int b = blockIdx.x;
  const float inv_temp = inv_temp_arr[b];
  cand += (size_t)b * slots_n * K * 2;
  hp += (size_t)b * slots_n * R;
  tok += (size_t)b * B;
  out += (size_t)b * slots_n;
  conf += (size_t)b * slots_n;
  out_par += (size_t)b * B;
  out_dep += (size_t)b * B;
  out_msk += (size_t)b * B;

  __shared__ float S[K];
  __shared__ int tok_n[MB], par_n[MB], dep_n[MB];
  __shared__ uint16_t msk_n[MB];
  __shared__ float path_p[MB];
  __shared__ float child_p[MB][K];
  __shared__ int child_id[MB][K];

  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (threadIdx.x == 0) {
    tok_n[0] = tok[0];
    par_n[0] = -1;
    dep_n[0] = 0;
    msk_n[0] = 1u;
    path_p[0] = 1.f;
  }
  __syncthreads();

  auto expand = [&](int v) {
    const int e = dep_n[v];
    if (e < slots_n) {
      const float* ce = cand + (size_t)e * K * 2;
      const int ptok = tok_n[v];
      for (int c = w; c < K; c += 8) {
        const int id = __float_as_int(ce[2 * c + 1]);
        float s = 0.f;
        if (id >= 0 && id != 0x7fffffff) {
          for (int j = lane; j < R; j += 32)
            s += bf(A[(size_t)ptok * R + j]) * hp[(size_t)e * R + j] * bf(Bc[(size_t)id * R + j]);
        }
        s = ops::warp_sum(s);
        if (lane == 0) {
          S[c] = (id >= 0 && id != 0x7fffffff) ? (ce[2 * c] + s) : -INFINITY;
          child_id[v][c] = id;
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int c = 0; c < K; c++) mx = fmaxf(mx, S[c]);
        float z = 0.f;
        for (int c = 0; c < K; c++) if (S[c] > -INFINITY) z += __expf((S[c] - mx) * inv_temp);
        const float iz = z > 0.f ? 1.f / z : 0.f;
        for (int c = 0; c < K; c++)
          child_p[v][c] = (S[c] > -INFINITY) ? (__expf((S[c] - mx) * inv_temp) * iz) : -1.f;
      }
    } else if (threadIdx.x < K) {
      child_p[v][threadIdx.x] = -1.f;
      child_id[v][threadIdx.x] = -1;
    }
    __syncthreads();
  };

  expand(0);
  for (int u = 1; u <= slots_n; u++) {
    if (threadIdx.x == 0) {
      int bv = 0, bc = 0;
      float bp = -1.f;
      for (int v = 0; v < u; v++) {
        const float pv = path_p[v];
        for (int c = 0; c < K; c++) {
          const float cp = child_p[v][c];
          if (cp >= 0.f) {
            const float score = pv * cp;
            if (score > bp) { bp = score; bv = v; bc = c; }
          }
        }
      }
      tok_n[u] = child_id[bv][bc];
      par_n[u] = bv;
      dep_n[u] = dep_n[bv] + 1;
      msk_n[u] = msk_n[bv] | (uint16_t)(1u << u);
      path_p[u] = bp > 0.f ? bp : 0.f;
      child_p[bv][bc] = -1.f;
    }
    __syncthreads();
    if (u < slots_n) expand(u);
  }
  if (threadIdx.x < B) {
    const int u = threadIdx.x;
    out_par[u] = par_n[u];
    out_dep[u] = dep_n[u];
    out_msk[u] = msk_n[u];
    if (u > 0) {
      out[u - 1] = tok_n[u];
      conf[u - 1] = path_p[u];
    }
  }
}


// top-16 of two descending (value, id) lists per row (ties: lower id), into a. grid 1, block rows
__global__ void merge_cand(float* __restrict__ a, const float* __restrict__ b) {
  constexpr int K = Dflash2::TOPK;
  float* ra = a + (size_t)threadIdx.x * K * 2;
  const float* rb = b + (size_t)threadIdx.x * K * 2;
  float v[K], id[K];
  int i = 0, j = 0;
  for (int o = 0; o < K; o++) {
    const float va = ra[2 * i], vb = rb[2 * j];
    const int ia = __float_as_int(ra[2 * i + 1]), ib = __float_as_int(rb[2 * j + 1]);
    const bool take_a = va > vb || (va == vb && ia < ib);
    if (take_a) { v[o] = va; id[o] = ra[2 * i + 1]; i++; } else { v[o] = vb; id[o] = rb[2 * j + 1]; j++; }
  }
  for (int o = 0; o < K; o++) { ra[2 * o] = v[o]; ra[2 * o + 1] = id[o]; }
}

// ---- NVFP4 quantization at load (tools/vpack.py quantize_nvfp4 + pack_fragment numerics, on the GPU) ----
__global__ void absmax(const __nv_bfloat16* __restrict__ w, int rows, int cols, int ld, unsigned* __restrict__ out) {
  float m = 0.f;
  const size_t n = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(bf(w[(i / cols) * ld + i % cols])));
  m = ops::warp_max(m);
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));   // non-negative floats order as uints
}

__device__ __forceinline__ uint8_t e2m1_code(float q) {   // nearest E2M1 (saturating at 6), ties to the even code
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

// one block per tile (mt, kt) = rows mt*16..+15 x k kt*64..+63; thread (rr, j) = row rr, 16-block j. grid (k/64, n/16), block 64
__global__ void quant_fp4_tiles(const __nv_bfloat16* __restrict__ w, int ld, const unsigned* __restrict__ amax,
                                uint8_t* __restrict__ wq, uint8_t* __restrict__ sq) {
  const int kt = blockIdx.x, mt = blockIdx.y, KT = gridDim.x, rr = threadIdx.x >> 2, j = threadIdx.x & 3;
  float s2 = __uint_as_float(*amax) / (6.f * 448.f);
  if (s2 == 0.f) s2 = 1.f / (6.f * 448.f);
  const __nv_bfloat16* src = w + (size_t)(mt * 16 + rr) * ld + kt * 64 + j * 16;
  float v[16], bm = 0.f;
#pragma unroll
  for (int e = 0; e < 16; e++) { v[e] = bf(src[e]); bm = fmaxf(bm, fabsf(v[e])); }
  const __nv_fp8_e4m3 sc(bm / 6.f / s2);   // round to nearest even, saturating
  float scf = (float)sc * s2;
  if (scf == 0.f) scf = 1.f;
  const size_t tile = (size_t)mt * KT + kt;
  sq[tile * 64 + rr * 4 + j] = sc.__x;
  const int g = rr & 7, rhi = rr >> 3;
#pragma unroll
  for (int e = 0; e < 16; e += 2) {   // k-in-16 e, e+1 -> one byte: 2t + 8*hi8 = e
    const int hi8 = e >> 3, t = (e & 7) >> 1, b = rhi + 2 * hi8, lane = g * 4 + t;
    const uint8_t lo = e2m1_code(v[e] / scf), hi = e2m1_code(v[e + 1] / scf);
    wq[tile * 512 + lane * 16 + j * 4 + b] = (uint8_t)(lo | (hi << 4));
  }
}

// Lossless repack of pre-quantized ModelOpt NVFP4 (row-major packed uint8 + e4m3 scales) -> fragment tiles.
// grid (nc/64, nr/16), block 64
__global__ void repack_fp4_tiles(const uint8_t* __restrict__ src_w, int ld_w,
                                 const uint8_t* __restrict__ src_s, int ld_s,
                                 uint8_t* __restrict__ wq, uint8_t* __restrict__ sq) {
  const int kt = blockIdx.x, mt = blockIdx.y, KT = gridDim.x;
  const int rr = threadIdx.x >> 2, j = threadIdx.x & 3;
  const size_t tile = (size_t)mt * KT + kt;
  const int row = mt * 16 + rr;
  sq[tile * 64 + rr * 4 + j] = src_s[(size_t)row * ld_s + kt * 4 + j];
  const int g = rr & 7, rhi = rr >> 3;
  const uint8_t* sw = src_w + (size_t)row * ld_w + kt * 32 + j * 8;
#pragma unroll
  for (int e = 0; e < 16; e += 2) {
    const int hi8 = e >> 3, t = (e & 7) >> 1, b = rhi + 2 * hi8, lane = g * 4 + t;
    wq[tile * 512 + lane * 16 + j * 4 + b] = sw[e >> 1];
  }
}
}  // namespace df

const __nv_bfloat16* Dflash2::load(const std::string& name, const std::vector<int64_t>& shape) {
  const SafeTensors& st = *static_cast<SafeTensors*>(name == "lm_head.weight" ? stt_ : sts_);
  const TensorInfo& t = st.get(name);
  VE_CHECK(t.dtype == DType::BF16 && t.shape == shape, "dflash2: %s: unexpected dtype / shape", name.c_str());
  void* p = arena_.alloc(t.nbytes);
  loader_.read_to_device(t.file, t.offset, t.nbytes, p);
  weight_bytes_ += t.nbytes;
  return static_cast<const __nv_bfloat16*>(p);
}

Dflash2::DM Dflash2::load_dm(const std::string& name, int n, int k, int row0, int nr, int col0, int nc) {
  if (nr < 0) nr = n;
  if (nc < 0) nc = k;
  DM m;
  m.n = nr; m.k = nc;
  const SafeTensors& st = *static_cast<SafeTensors*>(name == "lm_head.weight" ? stt_ : sts_);
  const TensorInfo& t = st.get(name);
  if (t.dtype == DType::U8) {   // Pre-quantized ModelOpt NVFP4 (weight U8 [n, k/2], weight_scale F8_E4M3 [n, k/16], weight_scale_2 F32)
    const TensorInfo& ts = st.get(name + "_scale");
    const TensorInfo& ts2 = st.get(name + "_scale_2");
    VE_CHECK(t.shape == std::vector<int64_t>({n, k / 2}) && ts.shape == std::vector<int64_t>({n, k / 16}) &&
             ts2.dtype == DType::F32 && ts2.nbytes == 4 && nr % 16 == 0 && nc % 64 == 0 &&
             row0 + nr <= n && col0 % 16 == 0 && col0 + nc <= k,
             "dflash2: %s: unexpected NVFP4 shape / slice", name.c_str());
    const uint64_t rbw = (uint64_t)(k / 2), rbs = (uint64_t)(k / 16);
    uint8_t *tmp_w = nullptr, *tmp_s = nullptr;
    float* tmp_s2 = nullptr;
    VE_CUDA(cudaMalloc(&tmp_w, (size_t)nr * rbw));
    VE_CUDA(cudaMalloc(&tmp_s, (size_t)nr * rbs));
    VE_CUDA(cudaMalloc(&tmp_s2, 4));
    loader_.read_to_device(t.file, t.offset + (uint64_t)row0 * rbw, (uint64_t)nr * rbw, tmp_w);
    loader_.read_to_device(ts.file, ts.offset + (uint64_t)row0 * rbs, (uint64_t)nr * rbs, tmp_s);
    loader_.read_to_device(ts2.file, ts2.offset, 4, tmp_s2);
    float s2 = 1.f;
    VE_CUDA(cudaMemcpy(&s2, tmp_s2, 4, cudaMemcpyDeviceToHost));
    uint8_t* wq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 2));
    uint8_t* sq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 16));
    df::repack_fp4_tiles<<<dim3(nc / 64, nr / 16), 64, 0, st_>>>(tmp_w + col0 / 2, k / 2, tmp_s + col0 / 16, k / 16, wq, sq);
    VE_CUDA(cudaStreamSynchronize(st_));
    VE_CUDA(cudaFree(tmp_w));
    VE_CUDA(cudaFree(tmp_s));
    VE_CUDA(cudaFree(tmp_s2));
    m.f4.w = wq; m.f4.s = sq; m.f4.n = nr; m.f4.k = nc; m.f4.scale2 = s2;
    weight_bytes_ += (size_t)nr * nc / 2 + (size_t)nr * nc / 16;
    return m;
  }
  VE_CHECK(t.dtype == DType::BF16 && t.shape == std::vector<int64_t>({n, k}) && nr % 16 == 0 && nc % 64 == 0 &&
           row0 + nr <= n && col0 + nc <= k, "dflash2: %s: unexpected dtype / shape / slice", name.c_str());
  // the rows of the slice (contiguous), then the column range inside them
  const uint64_t rb = (uint64_t)k * 2;
  void* tmp;
  VE_CUDA(cudaMalloc(&tmp, (size_t)nr * rb));
  loader_.read_to_device(t.file, t.offset + (uint64_t)row0 * rb, (uint64_t)nr * rb, tmp);
  const auto* w = static_cast<const __nv_bfloat16*>(tmp) + col0;
  if (!fp4_) {
    auto* dst = static_cast<__nv_bfloat16*>(arena_.alloc((size_t)nr * nc * 2));
    VE_CUDA(cudaMemcpy2DAsync(dst, (size_t)nc * 2, w, rb, (size_t)nc * 2, nr, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    VE_CUDA(cudaFree(tmp));
    m.bf = dst;
    weight_bytes_ += (size_t)nr * nc * 2;
    return m;
  }
  unsigned* amax;
  VE_CUDA(cudaMalloc(&amax, 4));
  VE_CUDA(cudaMemsetAsync(amax, 0, 4, st_));
  df::absmax<<<1024, 256, 0, st_>>>(w, nr, nc, k, amax);
  uint8_t* wq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 2));
  uint8_t* sq = static_cast<uint8_t*>(arena_.alloc((size_t)nr * nc / 16));
  df::quant_fp4_tiles<<<dim3(nc / 64, nr / 16), 64, 0, st_>>>(w, k, amax, wq, sq);
  unsigned a = 0;
  VE_CUDA(cudaMemcpyAsync(&a, amax, 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
  VE_CUDA(cudaFree(tmp));
  VE_CUDA(cudaFree(amax));
  float am;
  std::memcpy(&am, &a, 4);
  m.f4.w = wq; m.f4.s = sq; m.f4.n = nr; m.f4.k = nc;
  m.f4.scale2 = am > 0.f ? am / (6.f * 448.f) : 1.f / (6.f * 448.f);
  weight_bytes_ += (size_t)nr * nc / 2 + (size_t)nr * nc / 16;
  return m;
}

static int df_pad_lt(int rows) {
  for (int r : {16, 32, 48, 64, 96, 128, 160, 192, 256, 512, 1024, 2048, 2112})
    if (rows <= r) return r;
  return rows;
}

Dflash2::Dflash2(const std::string& dir, const std::string& target_dir, const __nv_bfloat16* embed, int vocab, int slots,
                 Arena& arena, Loader& loader, cudaStream_t st, int rank, int tp, Comm* comm, Fp4Matrix ext_lm_head,
                 float logit_mult, float logit_softcap, bool fast_lt, fp4_lt::LtMatrix ext_lm_head_lt)
    : dir_(dir), arena_(arena), loader_(loader), st_(st), embed_(embed), vocab_(vocab), slots_(slots), rank_(rank), tp_(tp),
      comm_(comm), logit_mult_(logit_mult), logit_softcap_(logit_softcap), fast_lt_(fast_lt),
      nb_cap_(std::min(NBMAX, std::max(1, slots))) {
  VE_CHECK(tp == 1 || (tp == 2 && comm), "dflash2: tp %d", tp);
  {
    std::ifstream cf(dir + "/config.json");
    VE_CHECK(cf.good(), "dflash2: cannot open %s/config.json", dir.c_str());
    std::ostringstream ss;
    ss << cf.rdbuf();
    const Json cfg = Json::parse(ss.str());
    D_ = (int)cfg["hidden_size"].as_int();
    NL_ = (int)cfg["num_hidden_layers"].as_int();
    H_ = (int)cfg["num_attention_heads"].as_int();
    HKV_ = (int)cfg["num_key_value_heads"].as_int();
    F_ = (int)cfg["intermediate_size"].as_int();
    VE_CHECK(!cfg.has("head_dim") || (int)cfg["head_dim"].as_int() == HD, "dflash2: head_dim must be %d", HD);
    VE_CHECK(!cfg.has("sliding_window") || (int)cfg["sliding_window"].as_int() == RING, "dflash2: sliding_window must be %d", RING);
    eps_ = cfg.has("rms_norm_eps") ? (float)cfg["rms_norm_eps"].as_double() : 1e-5f;
    if (cfg.has("rope_parameters") && cfg["rope_parameters"].has("rope_theta"))
      theta_ = cfg["rope_parameters"]["rope_theta"].as_double();
    else if (cfg.has("rope_theta"))
      theta_ = cfg["rope_theta"].as_double();
    else
      theta_ = 10000.0;
    const Json& dc = cfg["dflash_config"];
    B_ = (int)dc["block_size"].as_int();
    if (const char* eb = std::getenv("VE_DFLASH_B"); eb && *eb) B_ = std::atoi(eb);
    VE_CHECK(B_ >= 2 && B_ <= MAX_B, "dflash2: block_size %d out of range 2..%d", B_, MAX_B);
    VE_CHECK((int)dc["conv_group_size"].as_int() == 16 && (int)dc["conv_kernel_size"].as_int() == 2,
             "dflash2: conv group 16 / kernel 2 required");
    VE_CHECK((int)dc["selector_rank"].as_int() == RANK && (int)dc["selector_top_k"].as_int() == TOPK,
             "dflash2: selector rank %d / top_k %d required", RANK, TOPK);
    mask_id_ = (int)dc["mask_token_id"].as_int();
    const Json& tids = dc["target_layer_ids"];
    VE_CHECK((int)tids.size() == NTAP, "dflash2: expected %d target_layer_ids (got %zu)", NTAP, tids.size());
    tap_layers_.resize(NTAP);
    for (int i = 0; i < NTAP; i++) tap_layers_[i] = (int)tids[i].as_int();
    KP_ = 4 * (D_ / 16);
    VE_CHECK(D_ % 256 == 0 && H_ % tp == 0 && HKV_ % tp == 0 && F_ % (tp * 64) == 0 && (H_ / tp) % (HKV_ / tp) == 0,
             "dflash2: unsupported dims D=%d H=%d HKV=%d F=%d tp=%d", D_, H_, HKV_, F_, tp);
  }
  Hl_ = H_ / tp; HKVl_ = HKV_ / tp; Fl_ = F_ / tp; Vl_ = vocab / tp;
  VE_CHECK(Vl_ * tp == vocab && Vl_ % 16 == 0, "dflash2: vocab %d over %d ranks", vocab, tp);
  const int r = rank;
  if (const char* e = std::getenv("VE_DFLASH_BF16")) fp4_ = std::atoi(e) == 0;
  auto* sts = new SafeTensors(dir);
  SafeTensors* stt = ext_lm_head.w ? nullptr : new SafeTensors(target_dir);
  sts_ = sts; stt_ = stt;
  for (int l = 0; l < NL_; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer y;
    y.in_norm = load(p + "input_layernorm.weight", {D_});
    y.post_norm = load(p + "post_attention_layernorm.weight", {D_});
    y.q_norm = load(p + "self_attn.q_norm.weight", {HD});
    y.k_norm = load(p + "self_attn.k_norm.weight", {HD});
    y.wq = load_dm(p + "self_attn.q_proj.weight", H_ * HD, D_, r * Hl_ * HD, Hl_ * HD);
    y.wk = load_dm(p + "self_attn.k_proj.weight", HKV_ * HD, D_, r * HKVl_ * HD, HKVl_ * HD);
    y.wv = load_dm(p + "self_attn.v_proj.weight", HKV_ * HD, D_, r * HKVl_ * HD, HKVl_ * HD);
    y.wo = load_dm(p + "self_attn.o_proj.weight", D_, H_ * HD, 0, -1, r * Hl_ * HD, Hl_ * HD);
    y.wg = load_dm(p + "mlp.gate_proj.weight", F_, D_, r * Fl_, Fl_);
    y.wu = load_dm(p + "mlp.up_proj.weight", F_, D_, r * Fl_, Fl_);
    y.wd = load_dm(p + "mlp.down_proj.weight", D_, F_, 0, -1, r * Fl_, Fl_);
    y.a_base = load(p + "attention_conv.base_kernel", {2, 2, D_});
    y.a_kp = load_dm(p + "attention_conv.kernel_projection.weight", KP_, D_);
    y.m_base = load(p + "mlp_conv.base_kernel", {2, 2, D_});
    y.m_kp = load_dm(p + "mlp_conv.kernel_projection.weight", KP_, D_);
    L_.push_back(y);
  }
  fc_ = load_dm("fc.weight", D_, NTAP * D_);
  hidden_norm_ = load("hidden_norm.weight", {D_});
  norm_ = load("norm.weight", {D_});
  if (rank == 0) {   // the selector walks on rank 0 only
    hp_w_ = load_dm("candidate_selector.hidden_projection.weight", RANK, D_);
    codeA_ = load("candidate_selector.predecessor_codebook", {vocab, RANK});
    codeB_ = load("candidate_selector.successor_codebook", {vocab, RANK});
  }
  if (ext_lm_head.w) {
    VE_CHECK(ext_lm_head.n == Vl_ && ext_lm_head.k == D_, "dflash2: external lm_head [%d, %d] != [%d, %d]",
             ext_lm_head.n, ext_lm_head.k, Vl_, D_);
    lm_head_.bf = nullptr; lm_head_.f4 = ext_lm_head; lm_head_.lt = ext_lm_head_lt;
    lm_head_.n = ext_lm_head.n; lm_head_.k = ext_lm_head.k;
  } else {
    lm_head_ = load_dm("lm_head.weight", vocab, D_, r * Vl_, Vl_);
  }
  delete sts; sts_ = nullptr;
  delete stt; stt_ = nullptr;
  fast_lt_ = fast_lt_ && fp4_;
  if (const char* e = std::getenv("VE_DF_W4A16"); e && std::atoi(e) != 0) fast_lt_ = false;
  if (const char* e = std::getenv("VE_DF_TREE"); e && std::atoi(e) != 0) tree_mode_ = true;
  if (const char* e = std::getenv("VE_DF_TREE_TEMP"); e && *e) tree_temp_ = std::max(0.1f, (float)std::atof(e));
  if (const char* e = std::getenv("VE_DF_TREE_TEMP_SAMPLED"); e && *e)
    tree_temp_sampled_ = std::max(0.1f, (float)std::atof(e));
  else
    tree_temp_sampled_ = std::max(tree_temp_, 1.8f);
  if (fast_lt_) {
    auto repack = [&](DM& m) {
      if (!m.f4.w || m.lt.w) return;
      const size_t wb = (size_t)m.f4.n * (m.f4.k / 2);
      const size_t sb = fp4_lt::scale_bytes(m.f4.n, m.f4.k);
      uint8_t* w = static_cast<uint8_t*>(arena_.alloc(wb));
      uint8_t* s = static_cast<uint8_t*>(arena_.alloc(sb));
      VE_CUDA(cudaMemsetAsync(s, 0, sb, st_));
      fp4_lt::repack_frag_to_lt<<<dim3(m.f4.k / 64, m.f4.n / 16), 64, 0, st_>>>(m.f4, w, s);
      m.lt.w = w; m.lt.s = s; m.lt.scale2 = m.f4.scale2; m.lt.n = m.f4.n; m.lt.k = m.f4.k;
      weight_bytes_ += wb + sb;
    };
    auto repack_concat = [&](const std::vector<Fp4Matrix>& mats, fp4_lt::LtMatrix& out) {
      int tot_n = 0, K = mats[0].k;
      float s2 = mats[0].scale2;
      for (const auto& m : mats) {
        if (!m.w || m.k != K || m.scale2 != s2 || (m.n % 128) != 0) return false;
        tot_n += m.n;
      }
      const size_t wb = (size_t)tot_n * (K / 2);
      const size_t sb = fp4_lt::scale_bytes(tot_n, K);
      uint8_t* w = static_cast<uint8_t*>(arena_.alloc(wb));
      uint8_t* s = static_cast<uint8_t*>(arena_.alloc(sb));
      VE_CUDA(cudaMemsetAsync(s, 0, sb, st_));
      const size_t kb4 = (size_t)(fp4_lt::pad4(K / 16) / 4);
      int row_off = 0;
      for (const auto& m : mats) {
        uint8_t* w_dst = w + (size_t)row_off * (K / 2);
        uint8_t* s_dst = s + (size_t)(row_off / 128) * kb4 * 512;
        fp4_lt::repack_frag_to_lt<<<dim3(K / 64, m.n / 16), 64, 0, st_>>>(m, w_dst, s_dst);
        row_off += m.n;
      }
      out.w = w; out.s = s; out.scale2 = s2; out.n = tot_n; out.k = K;
      weight_bytes_ += wb + sb;
      return true;
    };
    for (auto& y : L_) {
      if (repack_concat({y.wq.f4, y.wk.f4, y.wv.f4}, y.wqkv_lt)) {
        const size_t kb4 = (size_t)(fp4_lt::pad4(D_ / 16) / 4);
        y.wkv_lt.w = y.wqkv_lt.w + (size_t)y.wq.n * (D_ / 2);
        y.wkv_lt.s = y.wqkv_lt.s + (size_t)(y.wq.n / 128) * kb4 * 512;
        y.wkv_lt.scale2 = y.wqkv_lt.scale2;
        y.wkv_lt.n = y.wk.n + y.wv.n;
        y.wkv_lt.k = D_;
      } else {
        repack(y.wq); repack(y.wk); repack(y.wv);
      }
      repack(y.wo);
      if (!repack_concat({y.wg.f4, y.wu.f4}, y.wgu_lt)) {
        repack(y.wg); repack(y.wu);
      }
      repack(y.wd);
      repack(y.a_kp); repack(y.m_kp);
    }
    repack(fc_);
    if (rank == 0) repack(hp_w_);
    repack(lm_head_);
  }
  {
    float inv[HD / 2];
    for (int j = 0; j < HD / 2; j++) inv[j] = (float)(1.0 / std::pow(theta_, 2.0 * j / (double)HD));
    inv_freq_ = static_cast<float*>(arena_.alloc(sizeof inv));
    VE_CUDA(cudaMemcpyAsync(inv_freq_, inv, sizeof inv, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
  }
  set_st_attrs(std::make_integer_sequence<int, 24>{});
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_wide, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_SMEM));
  auto falloc = [&](size_t n) { float* p = static_cast<float*>(arena_.alloc(n * 4)); VE_CUDA(cudaMemsetAsync(p, 0, n * 4, st_)); return p; };
  auto halloc = [&](size_t n) { return static_cast<__half*>(arena_.alloc(n * 2)); };
  const size_t ring = (size_t)slots * NL_ * RING * HKVl_ * HD;
  ck_ = static_cast<__nv_bfloat16*>(arena_.alloc(ring * 2));
  cv_ = static_cast<__nv_bfloat16*>(arena_.alloc(ring * 2));
  const int RB = nb_cap_ * B_, RD = nb_cap_ * (B_ - 1), RD_PAD = df_pad_lt(RD);   // block rows / draft rows of nb_cap_ blocks
  x_ = falloc((size_t)RB * D_); u_ = falloc((size_t)RB * D_); t_ = falloc((size_t)RB * D_); kd_ = falloc((size_t)RB * KP_);
  q_ = falloc((size_t)RB * Hl_ * HD);
  kb_ = falloc((size_t)RB * HKVl_ * HD); vb_ = falloc((size_t)RB * HKVl_ * HD); o_ = falloc((size_t)RB * D_); g_ = falloc((size_t)RB * Fl_);
  up_ = falloc((size_t)RB * Fl_);
  logits_ = falloc((size_t)RD * Vl_); cand_ = falloc(RD * TOPK * 2); cand_peer_ = falloc(RD * TOPK * 2);
  hp_ = falloc((size_t)RD_PAD * RANK);
  uh_ = halloc((size_t)RB * D_); ah_ = halloc((size_t)RB * Hl_ * HD); acth_ = halloc((size_t)RB * Fl_); hh_ = halloc((size_t)RD_PAD * D_);
  tok_dev_ = static_cast<int*>(arena_.alloc((RB + 2 * nb_cap_) * 4));   // ids [blocks][B], then P [blocks], slots [blocks]
  par_dev_ = tok_dev_ + RB;
  slot_dev_ = par_dev_ + nb_cap_;
  abs_meta_dev_ = static_cast<int*>(arena_.alloc(3 * (size_t)nb_cap_ * B_ * 4));
  tree_par_dev_ = static_cast<int*>(arena_.alloc((size_t)nb_cap_ * B_ * 4));
  tree_dep_dev_ = static_cast<int*>(arena_.alloc((size_t)nb_cap_ * B_ * 4));
  tree_msk_dev_ = static_cast<uint16_t*>(arena_.alloc((size_t)nb_cap_ * B_ * 2));
  inv_temp_dev_ = falloc((size_t)nb_cap_);
  out_dev_ = static_cast<int*>(arena_.alloc(RD * 4));
  conf_dev_ = falloc(RD);
  tapsh_ = halloc((size_t)ABSORB_MAX * NTAP * D_);
  cproj_ = falloc((size_t)ABSORB_MAX * D_);
  ckv_ = falloc((size_t)ABSORB_MAX * HKVl_ * HD);
  ch_ = halloc((size_t)ABSORB_MAX * D_);
  if (fast_lt_) {
    const int max_r = std::max(ABSORB_MAX, df_pad_lt(RB));
    const int max_k = std::max({NTAP * D_, Hl_ * HD, Fl_, D_});
    xq4_ = static_cast<uint8_t*>(arena_.alloc((size_t)max_r * (max_k / 2)));
    const size_t sb = fp4_lt::scale_bytes(max_r, max_k);
    xs4_ = static_cast<uint8_t*>(arena_.alloc(sb));
    VE_CUDA(cudaMemsetAsync(xs4_, 0, sb, st_));
    xs2_ = falloc((size_t)max_r);
    const size_t max_out_elems = std::max({(size_t)df_pad_lt(RD) * Vl_, (size_t)2 * df_pad_lt(RB) * Fl_,
                                           (size_t)df_pad_lt(RB) * (Hl_ + 2 * HKVl_) * HD, (size_t)ABSORB_MAX * D_});
    y_bf_ = static_cast<__nv_bfloat16*>(arena_.alloc(max_out_elems * 2));
    lt_ws_ = arena_.alloc(fp4_lt::Runner::WS_BYTES);
    VE_CUDA(cudaMemsetAsync(lt_ws_, 0, fp4_lt::Runner::WS_BYTES, st_));
    lt_.init(lt_ws_, fp4_lt::Runner::WS_BYTES);
    for (int tr : {16, 32, 48, 64, 96, 128, 160, 192, 256}) {
      if (tr <= max_r) tune_lt_rows(tr);
    }
    lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, 2048, st_);
    if (L_[0].wkv_lt.w) lt_.tune(L_[0].wkv_lt, xq4_, xs4_, y_bf_, 2048, st_);
    else {
      lt_.tune(L_[0].wk.lt, xq4_, xs4_, y_bf_, 2048, st_);
      lt_.tune(L_[0].wv.lt, xq4_, xs4_, y_bf_, 2048, st_);
    }
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  std::fprintf(stderr, "[dflash2] %s: D=%d NL=%d F=%d B=%d mask=%d, %.2f GB on rank %d of %d (%s%s, %s lm_head), context ring %.1f MB, %d slot(s)\n",
               dir.c_str(), D_, NL_, F_, B_, mask_id_, weight_bytes_ / 1e9, rank, tp, fp4_ ? "nvfp4" : "bf16",
               fast_lt_ ? "+lt" : "", ext_lm_head.w ? "shared target" : "target", ring * 4 / 1e6, slots);
}

void Dflash2::tune_lt_rows(int rp) {
  if (!fast_lt_ || L_.empty()) return;
  const Layer& y = L_[0];
  if (y.a_kp.lt.w) lt_.tune(y.a_kp.lt, xq4_, xs4_, y_bf_, rp, st_);
  else if (y.a_kp.bf && rp <= nb_cap_ * B_)
    lt_.tune_bf16(y.a_kp.n, rp, y.a_kp.k, y.a_kp.bf, reinterpret_cast<const __nv_bfloat16*>(uh_), kd_, st_);
  if (y.wqkv_lt.w) {
    lt_.tune(y.wqkv_lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(y.wkv_lt, xq4_, xs4_, y_bf_, rp, st_);
  } else {
    lt_.tune(y.wq.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(y.wk.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(y.wv.lt, xq4_, xs4_, y_bf_, rp, st_);
  }
  lt_.tune(y.wo.lt, xq4_, xs4_, y_bf_, rp, st_);
  if (y.wgu_lt.w) lt_.tune(y.wgu_lt, xq4_, xs4_, y_bf_, rp, st_);
  else {
    lt_.tune(y.wg.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(y.wu.lt, xq4_, xs4_, y_bf_, rp, st_);
  }
  lt_.tune(y.wd.lt, xq4_, xs4_, y_bf_, rp, st_);
  if (fc_.lt.w) lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
  if (rank_ == 0 && hp_w_.lt.w) lt_.tune(hp_w_.lt, xq4_, xs4_, y_bf_, rp, st_);
  else if (rank_ == 0 && hp_w_.bf && rp <= df_pad_lt(nb_cap_ * (B_ - 1)))
    lt_.tune_bf16(hp_w_.n, rp, hp_w_.k, hp_w_.bf, reinterpret_cast<const __nv_bfloat16*>(hh_), hp_, st_);
  if (lm_head_.lt.w && rp <= df_pad_lt(nb_cap_ * (B_ - 1))) lt_.tune(lm_head_.lt, xq4_, xs4_, y_bf_, rp, st_);
}

// y[rows][N] = W x (f16 activations, fp32 out). NVFP4: the direct GEMV (rows <= 32 per launch, the weights read once
// per launch); bf16: warp-per-row GEMV, 32-row chunks share activations
void Dflash2::gemv(const DM& W, const __half* x, float* y, int rows) {
  const int N = W.n, K = W.k;
  int r0 = 0;
  if (W.bf) {
    const dim3 g((N + 7) / 8);
    for (; rows - r0 >= 32; r0 += 32) ops::bf16_gemv_shared<32><<<g, 256, 0, st_>>>(W.bf, x + (size_t)r0 * K, y + (size_t)r0 * N, N, K);
    for (; rows - r0 >= 8; r0 += 8) ops::bf16_gemv<8><<<g, 256, 0, st_>>>(W.bf, x + (size_t)r0 * K, y + (size_t)r0 * N, N, K);
    const __half* xr = x + (size_t)r0 * K;
    float* yr = y + (size_t)r0 * N;
    switch (rows - r0) {
#define VE_G(n) case n: ops::bf16_gemv<n><<<g, 256, 0, st_>>>(W.bf, xr, yr, N, K); break;
      VE_G(1) VE_G(2) VE_G(3) VE_G(4) VE_G(5) VE_G(6) VE_G(7)
#undef VE_G
      default: break;
    }
    return;
  }
  if (fast_lt_ && W.lt.w && rows >= 48) {
    fp4_lt::quant_rows_lt<<<rows, 256, 0, st_>>>(x, rows, K, xq4_, xs4_, xs2_);
    gemv_prequant(W, y, rows);
    return;
  }
  if (rows > 32) {
    fp4_gemm_wide<<<dim3((rows + 63) / 64, (N + WIDE_ROWS - 1) / WIDE_ROWS, 1), WIDE_WARPS * 32, WIDE_SMEM, st_>>>(W.f4, x, rows, y);
    return;
  }
  const dim3 g(N / 16);
  if (rows > 8 && rows <= 32) {   // one pass over the weights (staged activations, fp4_gemm_dense_st)
    switch (rows) {
#define VE_S(n) case n: { constexpr int MT = n > 16 ? 4 : 2;                                                                \
      fp4_gemm_dense_st<n, MT><<<(N / 16 + MT - 1) / MT, 128 * MT, fp4_st_smem<n, MT>(), st_>>>(W.f4, x, y); break; }
      VE_S(9) VE_S(10) VE_S(11) VE_S(12) VE_S(13) VE_S(14) VE_S(15) VE_S(16) VE_S(17) VE_S(18) VE_S(19) VE_S(20)
      VE_S(21) VE_S(22) VE_S(23) VE_S(24) VE_S(25) VE_S(26) VE_S(27) VE_S(28) VE_S(29) VE_S(30) VE_S(31) VE_S(32)
#undef VE_S
      default: break;
    }
    return;
  }
  for (; rows - r0 >= 32; r0 += 32)
    fp4_gemm_dense<32><<<g, FP4_THREADS, fp4_direct_smem<32>(), st_>>>(W.f4, x + (size_t)r0 * K, y + (size_t)r0 * N);
  for (; rows - r0 >= 8; r0 += 8)
    fp4_gemm_dense<8><<<g, FP4_THREADS, fp4_direct_smem<8>(), st_>>>(W.f4, x + (size_t)r0 * K, y + (size_t)r0 * N);
  const __half* xr = x + (size_t)r0 * K;
  float* yr = y + (size_t)r0 * N;
  switch (rows - r0) {
#define VE_G(n) case n: fp4_gemm_dense<n><<<g, FP4_THREADS, fp4_direct_smem<n>(), st_>>>(W.f4, xr, yr); break;
    VE_G(1) VE_G(2) VE_G(3) VE_G(4) VE_G(5) VE_G(6) VE_G(7)
#undef VE_G
    default: break;
  }
}

void Dflash2::gemv_prequant(const DM& W, float* y, int rows) {
  const int rp = df_pad_lt(rows);
  lt_.run(W.lt, xq4_, xs4_, y_bf_, rp, st_);
  const size_t n2 = (size_t)rows * (W.n >> 1);
  const int blk = (int)std::min<size_t>(4096, (n2 + 255) / 256);
  df::bf16_scale_to_f32<<<blk, 256, 0, st_>>>(y_bf_, xs2_, y, rows, W.n);
}

void Dflash2::absorb(int slot, const __nv_bfloat16* taps, int n, int pos0) {
  if (n <= 0) return;
  if (n > ABSORB_MAX) { taps += (size_t)(n - ABSORB_MAX) * NTAP * D_; pos0 += n - ABSORB_MAX; n = ABSORB_MAX; }   // the window
  const size_t lsz = (size_t)RING * HKVl_ * HD;
  const size_t sstride = (size_t)NL_ * lsz;
  if (fast_lt_ && fc_.lt.w && !L_.empty() && L_[0].wkv_lt.w) {
    const int rp = df_pad_lt(n);
    lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wkv_lt, xq4_, xs4_, y_bf_, rp, st_);
    df::bf16_to_a4_gather<<<n, 256, 0, st_>>>(taps, nullptr, NTAP * D_, xq4_, xs4_, xs2_);
    lt_.run(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    df::rmsnorm_bf16_a4<<<n, 256, 0, st_>>>(y_bf_, xs2_, hidden_norm_, D_, eps_, xq4_, xs4_, xs2_);
    for (int l = 0; l < NL_; l++) {
      lt_.run(L_[l].wkv_lt, xq4_, xs4_, y_bf_, rp, st_);
      df::kv_ring_bf16_multi<<<dim3(2 * HKVl_, n), HD, 0, st_>>>(
          y_bf_, xs2_, L_[l].k_norm, HKVl_, eps_, inv_freq_, nullptr, nullptr, pos0, slot,
          ck_ + (size_t)l * lsz, cv_ + (size_t)l * lsz, sstride);
    }
    return;
  }
  if (fast_lt_ && n >= 48) {
    const int rp = df_pad_lt(n);
    lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wk.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wv.lt, xq4_, xs4_, y_bf_, rp, st_);
  }
  df::bf16_to_half<<<1024, 256, 0, st_>>>(taps, tapsh_, (size_t)n * NTAP * D_);
  gemv(fc_, tapsh_, cproj_, n);
  df::rmsnorm<<<n, 256, 0, st_>>>(cproj_, D_, hidden_norm_, D_, eps_, nullptr, ch_);
  const bool preq_kv = fast_lt_ && n >= 48 && !L_.empty() && L_[0].wk.lt.w && L_[0].wv.lt.w;
  if (preq_kv) fp4_lt::quant_rows_lt<<<n, 256, 0, st_>>>(ch_, n, D_, xq4_, xs4_, xs2_);
  for (int l = 0; l < NL_; l++) {
    __nv_bfloat16* rk = ck_ + ((size_t)slot * NL_ + l) * lsz;
    __nv_bfloat16* rv = cv_ + ((size_t)slot * NL_ + l) * lsz;
    if (preq_kv) gemv_prequant(L_[l].wk, ckv_, n); else gemv(L_[l].wk, ch_, ckv_, n);
    df::head_norm_rope<<<dim3(HKVl_, n), HD, 0, st_>>>(ckv_, L_[l].k_norm, HKVl_, eps_, inv_freq_, pos0, rk);
    if (preq_kv) gemv_prequant(L_[l].wv, ckv_, n); else gemv(L_[l].wv, ch_, ckv_, n);
    df::v_to_ring<<<n, 256, 0, st_>>>(ckv_, HKVl_ * HD, pos0, rv);
  }
}

void Dflash2::absorb_multi(const int* slots, const int* pos0s, const int* counts, const int* src_offs, int nb,
                           const __nv_bfloat16* taps) {
  if (nb <= 0) return;
  if (nb == 1) {
    absorb(slots[0], taps + (size_t)src_offs[0] * NTAP * D_, counts[0], pos0s[0]);
    return;
  }
  int tot = 0;
  for (int i = 0; i < nb; i++) tot += counts[i];
  if (tot <= 0) return;
  VE_CHECK(tot <= nb_cap_ * B_ && tot <= ABSORB_MAX, "dflash2 absorb_multi: %d rows > cap %d", tot, nb_cap_ * B_);
  int meta[3 * NBMAX * MAX_B];
  int* h_src = meta;
  int* h_slot = meta + tot;
  int* h_pos = meta + 2 * tot;
  int k = 0;
  for (int i = 0; i < nb; i++) {
    for (int j = 0; j < counts[i]; j++) {
      h_src[k] = src_offs[i] + j;
      h_slot[k] = slots[i];
      h_pos[k] = pos0s[i] + j;
      k++;
    }
  }
  VE_CUDA(cudaMemcpyAsync(abs_meta_dev_, meta, (size_t)3 * tot * 4, cudaMemcpyHostToDevice, st_));
  const int* d_src = abs_meta_dev_;
  const int* d_slot = abs_meta_dev_ + tot;
  const int* d_pos = abs_meta_dev_ + 2 * tot;
  const size_t lsz = (size_t)RING * HKVl_ * HD;
  const size_t sstride = (size_t)NL_ * lsz;
  if (fast_lt_ && fc_.lt.w && !L_.empty() && L_[0].wkv_lt.w) {
    const int rp = df_pad_lt(tot);
    lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wkv_lt, xq4_, xs4_, y_bf_, rp, st_);
    df::bf16_to_a4_gather<<<tot, 256, 0, st_>>>(taps, d_src, NTAP * D_, xq4_, xs4_, xs2_);
    lt_.run(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    df::rmsnorm_bf16_a4<<<tot, 256, 0, st_>>>(y_bf_, xs2_, hidden_norm_, D_, eps_, xq4_, xs4_, xs2_);
    for (int l = 0; l < NL_; l++) {
      lt_.run(L_[l].wkv_lt, xq4_, xs4_, y_bf_, rp, st_);
      df::kv_ring_bf16_multi<<<dim3(2 * HKVl_, tot), HD, 0, st_>>>(
          y_bf_, xs2_, L_[l].k_norm, HKVl_, eps_, inv_freq_, d_pos, d_slot, 0, 0,
          ck_ + (size_t)l * lsz, cv_ + (size_t)l * lsz, sstride);
    }
    return;
  }
  if (fast_lt_ && tot >= 48) {
    const int rp = df_pad_lt(tot);
    lt_.tune(fc_.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wk.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.tune(L_[0].wv.lt, xq4_, xs4_, y_bf_, rp, st_);
  }
  df::bf16_to_half_gather<<<tot, 256, 0, st_>>>(taps, d_src, NTAP * D_, tapsh_);
  gemv(fc_, tapsh_, cproj_, tot);
  df::rmsnorm<<<tot, 256, 0, st_>>>(cproj_, D_, hidden_norm_, D_, eps_, nullptr, ch_);
  const bool preq_kv = fast_lt_ && tot >= 48 && !L_.empty() && L_[0].wk.lt.w && L_[0].wv.lt.w;
  if (preq_kv) fp4_lt::quant_rows_lt<<<tot, 256, 0, st_>>>(ch_, tot, D_, xq4_, xs4_, xs2_);
  for (int l = 0; l < NL_; l++) {
    __nv_bfloat16* rk = ck_ + (size_t)l * lsz;
    __nv_bfloat16* rv = cv_ + (size_t)l * lsz;
    if (preq_kv) gemv_prequant(L_[l].wk, ckv_, tot); else gemv(L_[l].wk, ch_, ckv_, tot);
    df::head_norm_rope_multi<<<dim3(HKVl_, tot), HD, 0, st_>>>(ckv_, L_[l].k_norm, HKVl_, eps_, inv_freq_, d_pos, d_slot, rk, sstride);
    if (preq_kv) gemv_prequant(L_[l].wv, ckv_, tot); else gemv(L_[l].wv, ch_, ckv_, tot);
    df::v_to_ring_multi<<<tot, 256, 0, st_>>>(ckv_, HKVl_ * HD, d_pos, d_slot, rv, sstride);
  }
}

void Dflash2::layer_forward(int l, int nb) {
  const Layer& y = L_[l];
  const size_t lsz = (size_t)RING * HKVl_ * HD;
  const __nv_bfloat16* rk = ck_ + (size_t)l * lsz;   // slot 0's ring of this layer; slots NL_ * lsz apart
  const __nv_bfloat16* rv = cv_ + (size_t)l * lsz;
  const int R = nb * B_;
  const dim3 cg(D_ / 256, R);
  const int G = Hl_ / HKVl_;
  const bool fused_lt = fast_lt_ && R >= 16 && D_ <= 8192 && (y.a_kp.lt.w || y.a_kp.bf) && y.wqkv_lt.w && y.wo.lt.w &&
                        (y.m_kp.lt.w || y.m_kp.bf) && y.wgu_lt.w && y.wd.lt.w;
  if (fused_lt) {
    const int rp = df_pad_lt(R);
    __nv_bfloat16* u_bf = reinterpret_cast<__nv_bfloat16*>(uh_);
    // Attention sub-block: fully fused BF16->NVFP4 (cuBLASLt BF16 for a_kp + single wqkv_lt GEMM)
    if (y.a_kp.lt.w) {
      df::rmsnorm_a4<<<R, 256, 0, st_>>>(x_, y.in_norm, D_, eps_, u_, xq4_, xs4_, xs2_);
      lt_.run(y.a_kp.lt, xq4_, xs4_, y_bf_, rp, st_);
      df::conv2_side0_a4<<<R, 256, 0, st_>>>(u_, y_bf_, xs2_, y.a_base, kd_, D_, B_, xq4_, xs4_, xs2_);
    } else {
      df::rmsnorm_bf16<<<R, 256, 0, st_>>>(x_, y.in_norm, D_, eps_, u_, u_bf);
      lt_.run_bf16(y.a_kp.n, rp, y.a_kp.k, y.a_kp.bf, u_bf, kd_, st_);
      df::conv2_side0_a4<<<R, 256, 0, st_>>>(u_, nullptr, nullptr, y.a_base, kd_, D_, B_, xq4_, xs4_, xs2_);
    }
    lt_.run(y.wqkv_lt, xq4_, xs4_, y_bf_, rp, st_);
    df::qkv_prep_bf16<<<dim3(Hl_ + 2 * HKVl_, R), HD, 0, st_>>>(
        y_bf_, xs2_, y.q_norm, y.k_norm, Hl_, HKVl_, eps_, inv_freq_, par_dev_, B_, q_, kb_, vb_);
    if (B_ * G == 64) {
      df::attn_tc<4><<<dim3(HKVl_, nb), 128, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
    } else if (B_ * G == 32) {
      df::attn_tc<2><<<dim3(HKVl_, nb), 64, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
    } else {
      df::attn<<<dim3(Hl_, R), 128, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
    }
    fp4_lt::quant_rows_lt<<<R, 256, 0, st_>>>(ah_, R, Hl_ * HD, xq4_, xs4_, xs2_);
    if (tp_ == 1) {
      lt_.run(y.wo.lt, xq4_, xs4_, y_bf_, rp, st_);
      df::conv2_side1_bf16<<<cg, 256, 0, st_>>>(y_bf_, xs2_, kd_, y.a_base, x_, D_, B_);
    } else {
      gemv_prequant(y.wo, o_, R);
      comm_->allreduce(o_, (size_t)R * D_, st_);
      df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.a_base, 1, x_, x_, nullptr, D_, B_);
    }
    // MLP sub-block: cuBLASLt BF16 for m_kp + single fused wgu_lt + swiglu_gu_bf16_a4 + conv2_side1_bf16
    if (y.m_kp.lt.w) {
      df::rmsnorm_a4<<<R, 256, 0, st_>>>(x_, y.post_norm, D_, eps_, u_, xq4_, xs4_, xs2_);
      lt_.run(y.m_kp.lt, xq4_, xs4_, y_bf_, rp, st_);
      df::conv2_side0_a4<<<R, 256, 0, st_>>>(u_, y_bf_, xs2_, y.m_base, kd_, D_, B_, xq4_, xs4_, xs2_);
    } else {
      df::rmsnorm_bf16<<<R, 256, 0, st_>>>(x_, y.post_norm, D_, eps_, u_, u_bf);
      lt_.run_bf16(y.m_kp.n, rp, y.m_kp.k, y.m_kp.bf, u_bf, kd_, st_);
      df::conv2_side0_a4<<<R, 256, 0, st_>>>(u_, nullptr, nullptr, y.m_base, kd_, D_, B_, xq4_, xs4_, xs2_);
    }
    lt_.run(y.wgu_lt, xq4_, xs4_, y_bf_, rp, st_);
    df::swiglu_gu_bf16_a4<<<R, 256, 0, st_>>>(y_bf_, xs2_, Fl_, xq4_, xs4_, xs2_);
    if (tp_ == 1) {
      lt_.run(y.wd.lt, xq4_, xs4_, y_bf_, rp, st_);
      df::conv2_side1_bf16<<<cg, 256, 0, st_>>>(y_bf_, xs2_, kd_, y.m_base, x_, D_, B_);
    } else {
      gemv_prequant(y.wd, o_, R);
      comm_->allreduce(o_, (size_t)R * D_, st_);
      df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.m_base, 1, x_, x_, nullptr, D_, B_);
    }
    return;
  }
  // attention sub-block: dynamic kernels from the normed input, conv before (side 0) and after (side 1)
  df::rmsnorm<<<R, 256, 0, st_>>>(x_, D_, y.in_norm, D_, eps_, u_, uh_);
  gemv(y.a_kp, uh_, kd_, R);
  df::conv2<<<cg, 256, 0, st_>>>(u_, kd_, y.a_base, 0, nullptr, t_, uh_, D_, B_);
  if (fast_lt_ && R >= 48 && y.wq.lt.w && y.wk.lt.w && y.wv.lt.w) {
    fp4_lt::quant_rows_lt<<<R, 256, 0, st_>>>(uh_, R, D_, xq4_, xs4_, xs2_);
    gemv_prequant(y.wq, q_, R);
    gemv_prequant(y.wk, kb_, R);
    gemv_prequant(y.wv, vb_, R);
  } else {
    gemv(y.wq, uh_, q_, R);
    gemv(y.wk, uh_, kb_, R);
    gemv(y.wv, uh_, vb_, R);
  }
  df::head_norm_rope<<<dim3(Hl_, R), HD, 0, st_>>>(q_, y.q_norm, Hl_, eps_, inv_freq_, 0, nullptr, par_dev_, B_);
  df::head_norm_rope<<<dim3(HKVl_, R), HD, 0, st_>>>(kb_, y.k_norm, HKVl_, eps_, inv_freq_, 0, nullptr, par_dev_, B_);
  if (B_ * G == 64) {
    df::attn_tc<4><<<dim3(HKVl_, nb), 128, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
  } else if (B_ * G == 32) {
    df::attn_tc<2><<<dim3(HKVl_, nb), 64, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
  } else {
    df::attn<<<dim3(Hl_, R), 128, 0, st_>>>(q_, kb_, vb_, rk, rv, (size_t)NL_ * lsz, ah_, Hl_, HKVl_, par_dev_, slot_dev_, B_);
  }
  gemv(y.wo, ah_, o_, R);
  if (tp_ > 1) comm_->allreduce(o_, (size_t)R * D_, st_);   // the heads' partial sums
  df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.a_base, 1, x_, x_, nullptr, D_, B_);
  // MLP sub-block
  df::rmsnorm<<<R, 256, 0, st_>>>(x_, D_, y.post_norm, D_, eps_, u_, uh_);
  gemv(y.m_kp, uh_, kd_, R);
  df::conv2<<<cg, 256, 0, st_>>>(u_, kd_, y.m_base, 0, nullptr, t_, uh_, D_, B_);
  if (fast_lt_ && R >= 48 && y.wg.lt.w && y.wu.lt.w && y.wd.lt.w) {
    const int rp = df_pad_lt(R);
    __nv_bfloat16* u_bf = y_bf_ + (size_t)rp * Fl_;
    fp4_lt::quant_rows_lt<<<R, 256, 0, st_>>>(uh_, R, D_, xq4_, xs4_, xs2_);
    lt_.run(y.wg.lt, xq4_, xs4_, y_bf_, rp, st_);
    lt_.run(y.wu.lt, xq4_, xs4_, u_bf, rp, st_);
    df::swiglu_bf16_a4<<<R, 256, 0, st_>>>(y_bf_, u_bf, xs2_, Fl_, xq4_, xs4_, xs2_);
    gemv_prequant(y.wd, o_, R);
  } else {
    gemv(y.wg, uh_, g_, R);
    gemv(y.wu, uh_, up_, R);
    df::swiglu<<<(R * Fl_ + 255) / 256, 256, 0, st_>>>(g_, up_, R * Fl_, acth_);
    gemv(y.wd, acth_, o_, R);
  }
  if (tp_ > 1) comm_->allreduce(o_, (size_t)R * D_, st_);
  df::conv2<<<cg, 256, 0, st_>>>(o_, kd_, y.m_base, 1, x_, x_, nullptr, D_, B_);
}

// the forward of nb blocks (+ merge / selector on rank 0) as one CUDA graph per block count: the token ids, the blocks'
// P and slots come from device memory (tok_dev_ / par_dev_ / slot_dev_), so a replay serves every round
// (VE_DFLASH_GRAPH=0: eager). The weights are read once for all blocks.
void Dflash2::draft_kernels(int nb) {
  const int RD = nb * (B_ - 1);
  df::embed_block<<<nb * B_, 256, 0, st_>>>(embed_, tok_dev_, D_, x_);
  for (int l = 0; l < NL_; l++) layer_forward(l, nb);
  const bool bf16_head = fast_lt_ && lm_head_.lt.w && RD >= 15 && logit_mult_ > 0.f;
  __nv_bfloat16* hh_bf = (bf16_head && rank_ == 0 && hp_w_.bf) ? reinterpret_cast<__nv_bfloat16*>(hh_) : nullptr;
  if (bf16_head) {
    const int rp = df_pad_lt(RD);
    df::rmsnorm_drafts_a4<<<RD, 256, 0, st_>>>(x_, norm_, D_, eps_, B_, xq4_, xs4_, xs2_, hh_bf);
    lt_.run(lm_head_.lt, xq4_, xs4_, y_bf_, rp, st_);
    df::topk_rows_bf16<<<RD, 1024, 0, st_>>>(y_bf_, xs2_, Vl_, rank_ * Vl_, TOPK, logit_mult_, logit_softcap_, cand_);
  } else {
    df::rmsnorm_drafts<<<RD, 256, 0, st_>>>(x_, norm_, D_, eps_, hh_, B_);   // rows 1..B-1 of each block
    gemv(lm_head_, hh_, logits_, RD);
    if (logit_softcap_ > 0.f || logit_mult_ != 1.f) {
      const size_t n = (size_t)RD * Vl_;
      df::scale_softcap<<<(int)std::min<size_t>(2048, (n + 255) / 256), 256, 0, st_>>>(logits_, n, logit_mult_, logit_softcap_);
    }
    ops::topk_rows<<<RD, 1024, 0, st_>>>(logits_, Vl_, rank_ * Vl_, TOPK, cand_);
  }
  if (tp_ > 1) {   // both ranks' lists; rank 0 merges and walks
    comm_->exchange(cand_, cand_peer_, (size_t)RD * TOPK * 2, st_);
    if (rank_ != 0) return;
    df::merge_cand<<<1, RD, 0, st_>>>(cand_, cand_peer_);
  }
  if (bf16_head && hp_w_.lt.w) {
    gemv_prequant(hp_w_, hp_, RD);
  } else if (hh_bf) {
    lt_.run_bf16(hp_w_.n, df_pad_lt(RD), hp_w_.k, hp_w_.bf, hh_bf, hp_, st_);
  } else {
    if (bf16_head) df::rmsnorm_drafts<<<RD, 256, 0, st_>>>(x_, norm_, D_, eps_, hh_, B_);
    gemv(hp_w_, hh_, hp_, RD);
  }
  if (tree_mode_) {
    df::select_walk_tree<<<nb, 256, 0, st_>>>(cand_, hp_, codeA_, codeB_, tok_dev_, B_ - 1, inv_temp_dev_,
                                              out_dev_, conf_dev_, tree_par_dev_, tree_dep_dev_, tree_msk_dev_);
  } else {
    df::select_walk<<<nb, 256, 0, st_>>>(cand_, hp_, codeA_, codeB_, tok_dev_, B_ - 1, out_dev_, conf_dev_);
  }
}

int Dflash2::draft_multi(const int* slots, const int* toks, const int* P, int nb, int* out, float* conf,
                         int* tree_par, int* tree_dep, uint16_t* tree_msk, const float* temps) {
  static const bool use_graph = [] { const char* e = std::getenv("VE_DFLASH_GRAPH"); return !e || std::atoi(e); }();
  VE_CHECK(nb >= 1 && nb <= nb_cap_, "dflash2: %d blocks (1..%d)", nb, nb_cap_);
  int ids[NBMAX * MAX_B + 2 * NBMAX];
  float inv_t[NBMAX];
  for (int b = 0; b < nb; b++) {
    ids[b * B_] = toks[b];
    for (int i = 1; i < B_; i++) ids[b * B_ + i] = mask_id_;
    const float tt = (temps && temps[b] > 0.f) ? tree_temp_sampled_ : tree_temp_;
    inv_t[b] = 1.f / tt;
  }
  for (int b = 0; b < nb_cap_; b++) {
    ids[nb_cap_ * B_ + b] = b < nb ? P[b] : 0;
    ids[nb_cap_ * B_ + nb_cap_ + b] = b < nb ? slots[b] : 0;
  }
  VE_CUDA(cudaMemcpyAsync(tok_dev_, ids, nb * B_ * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(par_dev_, ids + nb_cap_ * B_, 2 * nb_cap_ * 4, cudaMemcpyHostToDevice, st_));
  if (tree_mode_) VE_CUDA(cudaMemcpyAsync(inv_temp_dev_, inv_t, nb * 4, cudaMemcpyHostToDevice, st_));
  if (!use_graph) {
    if (fast_lt_) {
      if (nb * B_ >= 16) tune_lt_rows(df_pad_lt(nb * B_));
      if (nb * (B_ - 1) >= 15) tune_lt_rows(df_pad_lt(nb * (B_ - 1)));
    }
    draft_kernels(nb);
  } else {
    if (!graphs_[nb - 1]) {
      if (fast_lt_) {
        if (nb * B_ >= 16) tune_lt_rows(df_pad_lt(nb * B_));
        if (nb * (B_ - 1) >= 15) tune_lt_rows(df_pad_lt(nb * (B_ - 1)));
      }
      cudaGraph_t g;
      VE_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
      draft_kernels(nb);
      VE_CUDA(cudaStreamEndCapture(st_, &g));
      VE_CUDA(cudaGraphInstantiate(&graphs_[nb - 1], g, 0));
      VE_CUDA(cudaGraphDestroy(g));
    }
    VE_CUDA(cudaGraphLaunch(graphs_[nb - 1], st_));
  }
  if (rank_ != 0) { VE_CUDA(cudaStreamSynchronize(st_)); return 0; }
  VE_CUDA(cudaMemcpyAsync(out, out_dev_, nb * (B_ - 1) * 4, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaMemcpyAsync(conf, conf_dev_, nb * (B_ - 1) * 4, cudaMemcpyDeviceToHost, st_));
  if (tree_mode_ && tree_par && tree_dep && tree_msk) {
    VE_CUDA(cudaMemcpyAsync(tree_par, tree_par_dev_, nb * B_ * 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaMemcpyAsync(tree_dep, tree_dep_dev_, nb * B_ * 4, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaMemcpyAsync(tree_msk, tree_msk_dev_, nb * B_ * 2, cudaMemcpyDeviceToHost, st_));
  }
  VE_CUDA(cudaStreamSynchronize(st_));
  return B_ - 1;
}

int Dflash2::draft(int slot, int tok, int P, int* out, float* conf,
                   int* tree_par, int* tree_dep, uint16_t* tree_msk, float temp) {
  return draft_multi(&slot, &tok, &P, 1, out, conf, tree_par, tree_dep, tree_msk, &temp);
}

void Dflash2::ctx_copy(int slot, void* buf, bool save) {
  const size_t half = ctx_bytes() / 2, off = (size_t)slot * NL_ * RING * HKVl_ * HD;
  uint8_t* b = static_cast<uint8_t*>(buf);
  if (save) {
    VE_CUDA(cudaMemcpyAsync(b, ck_ + off, half, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(b + half, cv_ + off, half, cudaMemcpyDeviceToDevice, st_));
  } else {
    VE_CUDA(cudaMemcpyAsync(ck_ + off, b, half, cudaMemcpyDeviceToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(cv_ + off, b + half, half, cudaMemcpyDeviceToDevice, st_));
  }
}

}  // namespace ve
