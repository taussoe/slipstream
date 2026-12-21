#pragma once
// Sparse attention for the fast prefill path: f16 tensor cores, one CTA per (row, kv head) walking the row's whole
// token list with an online softmax (no split partials; the sigmoid gate is applied in the epilogue).
//   S = (q K^T) / 16 over the 12 q heads of the kv head (padded to an m16 tile), P = exp(S - m) as f16, O += P V.
// Every row is computed on its own (same kernel and token order for any chunking), so fast prefill stays
// deterministic across prefill chunk sizes. Decode and exact prefill keep qsa::attn_sparse_part/combine (fp32).
//
// Inputs as for qsa::launch_qsa_sparse_attn: q [R][nh][256] fp32 (normed + roped), gate [R][nh][256] fp32,
// caches [pos][nkv][256] f16, tok_cnt [R], tok_idx [R][tok_ld] (ascending positions). Output o16 [R][nh][256].
// grid (R, nh / 12), block 128 (4 warps), dynamic smem PF_SMEM.
#include <cstdint>
#include <cuda_fp16.h>

#include "kernels/fp4_gemm.cuh"   // fp4::mma16816, cp.async helpers
#include "kernels/qsa_sparse.cuh"

namespace ve::qsa {

constexpr int PF_CH = 32;                 // tokens per chunk (4 warps x n8 for S)
constexpr int PF_LD = HD + 8;             // f16 row stride of Q / K / V tiles (conflict-free ldmatrix)
constexpr int PF_PLD = PF_CH + 8;         // f16 row stride of P
constexpr size_t PF_SMEM = (size_t)(2 * 16 * PF_LD + 2 * 2 * PF_CH * PF_LD + 16 * PF_PLD) * 2 + (16 * PF_CH + 3 * 16) * 4;

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& a, uint32_t& b) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}

template <int GQA_N = GQA>
__global__ void __launch_bounds__(128) attn_prefill_tc(const float* __restrict__ q, const float* __restrict__ gate,
                                                       const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                       size_t kv_sl, const int* __restrict__ pos,
                                                       const int* __restrict__ tok_cnt, const int* __restrict__ tok_idx,
                                                       int tok_ld, __half* __restrict__ o16, int nh) {
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* qs = reinterpret_cast<__half*>(smraw);                 // [2][16][PF_LD]: q = hi + lo (f16 pair ~ fp32 q)
  __half* ks = qs + 2 * 16 * PF_LD;                                 // [2][PF_CH][PF_LD]
  __half* vs = ks + 2 * PF_CH * PF_LD;                           // [2][PF_CH][PF_LD]
  __half* ps = vs + 2 * PF_CH * PF_LD;                           // [16][PF_PLD]
  float* ss = reinterpret_cast<float*>(ps + 16 * PF_PLD);        // [16][PF_CH]
  float* mrow = ss + 16 * PF_CH;                                 // [16] running max
  float* lrow = mrow + 16;                                       // [16] running sum
  float* alpha = lrow + 16;                                      // [16] rescale of this chunk
  const int r = blockIdx.x, kv = blockIdx.y, nkv = nh / GQA_N;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int n = tok_cnt[r], nch = (n + PF_CH - 1) / PF_CH;
  kc += row_slot(pos, r) * kv_sl;
  vc += row_slot(pos, r) * kv_sl;
  const int* tl = tok_idx + (size_t)r * tok_ld;

  auto stage = [&](int c) {
    __half* kd = ks + (c & 1) * PF_CH * PF_LD;
    __half* vd = vs + (c & 1) * PF_CH * PF_LD;
    for (int i = tid; i < PF_CH * (HD / 8); i += 128) {
      const int j = i / (HD / 8), pc = i % (HD / 8), jj = c * PF_CH + j;
      const bool ok = jj < n;
      const size_t src = ((size_t)(ok ? tl[jj] : 0) * nkv + kv) * HD + pc * 8;
      fp4::cp_async16(kd + j * PF_LD + pc * 8, kc + src, ok ? 16 : 0);
      fp4::cp_async16(vd + j * PF_LD + pc * 8, vc + src, ok ? 16 : 0);
    }
    fp4::cp_async_commit();
  };
  if (nch > 0) stage(0);
  // Q tile: GQA_N heads of this kv head as f16 hi + lo, rows GQA_N..15 zero
  for (int i = tid; i < 16 * HD; i += 128) {
    const int h = i / HD, d = i % HD;
    const float v = h < GQA_N ? q[((size_t)r * nh + kv * GQA_N + h) * HD + d] : 0.f;
    const __half hi = __float2half(v);
    qs[h * PF_LD + d] = hi;
    qs[16 * PF_LD + h * PF_LD + d] = __float2half(v - __half2float(hi));
  }
  if (tid < 16) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[8][4];   // O: rows g / g+8 (heads) x this warp's 64 dims (8 n8 tiles)
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[i][e] = 0.f;
  const uint32_t qb = (uint32_t)__cvta_generic_to_shared(qs);
  const int mi = lane >> 3, rr = lane & 7;

  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __half* kt = ks + (c & 1) * PF_CH * PF_LD;
    const __half* vt = vs + (c & 1) * PF_CH * PF_LD;
    // S: warp w -> tokens 8w..8w+7, k = 256 in 16 steps
    {
      float s4[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t kb = (uint32_t)__cvta_generic_to_shared(kt + (w * 8 + rr) * PF_LD + (mi & 1) * 8);
#pragma unroll
      for (int k = 0; k < HD / 16; k += 2) {
        uint32_t b0, b1, b2, b3;
        // B (K rows = tokens): {k0-7} {k8-15} of step k, then of step k + 1
        ldsm_x4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
#pragma unroll
        for (int part = 0; part < 2; part++) {   // q hi, then q lo
          const uint32_t qp = qb + (uint32_t)(part * 16 * PF_LD * 2);
          uint32_t a0[4], a1[4];
          // A (Q): matrices {rows 0-7, k0-7} {rows 8-15, k0-7} {rows 0-7, k8-15} {rows 8-15, k8-15}
          ldsm_x4(qp + (uint32_t)((((mi & 1) * 8 + rr) * PF_LD + k * 16 + (mi >> 1) * 8) * 2), a0[0], a0[1], a0[2], a0[3]);
          ldsm_x4(qp + (uint32_t)((((mi & 1) * 8 + rr) * PF_LD + (k + 1) * 16 + (mi >> 1) * 8) * 2), a1[0], a1[1], a1[2], a1[3]);
          fp4::mma16816(s4, a0, b0, b1);
          fp4::mma16816(s4, a1, b2, b3);
        }
      }
      ss[g * PF_CH + w * 8 + 2 * t] = s4[0] * 0.0625f;
      ss[g * PF_CH + w * 8 + 2 * t + 1] = s4[1] * 0.0625f;
      ss[(g + 8) * PF_CH + w * 8 + 2 * t] = s4[2] * 0.0625f;
      ss[(g + 8) * PF_CH + w * 8 + 2 * t + 1] = s4[3] * 0.0625f;
    }
    __syncthreads();
    // online softmax: warp w -> heads 4w..4w+3, lane = token
    const int cnt = min(PF_CH, n - c * PF_CH);
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
      const int h = w * 4 + hh;
      const float sv = lane < cnt && h < GQA_N ? ss[h * PF_CH + lane] : -INFINITY;
      const float mo = mrow[h], mn = fmaxf(mo, detail::wmax(sv));
      // l sums the f16-rounded weights that P V uses (consistent normalization)
      const __half ph = __float2half((lane < cnt && h < GQA_N) ? expf(sv - mn) : 0.f);
      const float ps_sum = detail::wsum(__half2float(ph));
      ps[h * PF_PLD + lane] = ph;
      __syncwarp();
      if (lane == 0) {
        const float a = h < GQA_N ? expf(mo - mn) : 1.f;   // mo = -inf on the first chunk -> 0
        alpha[h] = a;
        lrow[h] = lrow[h] * a + ps_sum;
        mrow[h] = h < GQA_N ? mn : 0.f;
      }
    }
    __syncthreads();
    // O = alpha * O + P V: warp w -> dims 64w..64w+63
    {
      const float a_lo = alpha[g], a_hi = alpha[g + 8];
#pragma unroll
      for (int i = 0; i < 8; i++) { acc[i][0] *= a_lo; acc[i][1] *= a_lo; acc[i][2] *= a_hi; acc[i][3] *= a_hi; }
      const uint32_t pb = (uint32_t)__cvta_generic_to_shared(ps);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(vt);
#pragma unroll
      for (int k = 0; k < PF_CH / 16; k++) {
        uint32_t a[4];
        ldsm_x4(pb + (uint32_t)((((mi & 1) * 8 + rr) * PF_PLD + k * 16 + (mi >> 1) * 8) * 2), a[0], a[1], a[2], a[3]);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          // V (rows = tokens = k): matrices {tok k0-7, dims d} {tok k8-15, d} {tok k0-7, d+8} {tok k8-15, d+8}, transposed
          const int d0 = w * 64 + p * 16;
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(vb + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * PF_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
          fp4::mma16816(acc[2 * p], a, b0, b1);
          fp4::mma16816(acc[2 * p + 1], a, b2, b3);
        }
      }
    }
    __syncthreads();   // buffers (c & 1), ss, ps are refilled next
  }
  // epilogue: o = O / l * sigmoid(gate), heads < GQA_N
  const float il_lo = g < GQA_N && lrow[g] > 0.f ? 1.f / lrow[g] : 0.f;
  const float il_hi = g + 8 < GQA_N && lrow[g + 8] > 0.f ? 1.f / lrow[g + 8] : 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int d = w * 64 + i * 8 + 2 * t;
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int h = g + hf * 8;
      if (h >= GQA_N) continue;
      const size_t oi = ((size_t)r * nh + kv * GQA_N + h) * HD + d;
      const float il = hf ? il_hi : il_lo;
      const float2 gt = *reinterpret_cast<const float2*>(gate + oi);
      const float o0 = acc[i][hf * 2] * il / (1.f + expf(-gt.x)), o1 = acc[i][hf * 2 + 1] * il / (1.f + expf(-gt.y));
      *reinterpret_cast<__half2*>(o16 + oi) = __floats2half2_rn(o0, o1);
    }
  }
}

// ---- grouped variant: 4 consecutive rows of a chunk share one CTA and walk the union of their token lists ----
// Neighbouring rows select mostly the same tokens (nested lists while dense), so K/V are read ~once per group
// instead of once per row. union_lists builds, per group, the ascending union of the 4 lists and a 4-bit membership
// mask per token; rows that are padding (pos >= *pend) contribute nothing. A row's result depends only on the real
// rows of its group (groups = rows 4k..4k+3 of the chunk; chunks start at multiples of 16 positions), so fast
// prefill stays deterministic across chunkings.
constexpr int UG = 4;                                  // rows per group
constexpr int UL = UG * TOK_MAX + 32;                  // union capacity per group
constexpr int UB_WIN = 32768, UB_WORDS = UB_WIN / 32;  // the position bitmap covers windows of 32768 positions

// grid ceil(R/4), block 256. Positions are walked in windows of UB_WIN (16 KB of bitmaps for any context): each list's
// entries inside the window (a sub-range, the lists are ascending) set their bits, then the window's union is
// enumerated in ascending order after the previous windows'. Windows without entries are skipped.
__global__ void __launch_bounds__(256) union_lists(const int* __restrict__ tok_cnt, const int* __restrict__ tok_idx,
                                                   int tok_ld, const int* __restrict__ pos, const int* __restrict__ pend,
                                                   int R, int* __restrict__ u_cnt, int* __restrict__ u_idx,
                                                   uint8_t* __restrict__ u_msk) {
  __shared__ uint32_t bm[UG][UB_WORDS];
  __shared__ int wsum[256 / 32];
  __shared__ int rng[UG][2];   // [lo, hi) of each list inside the current window
  const int grp = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  int top = 0;   // positions in use: last entry + 1
  int cnt[UG];
#pragma unroll
  for (int i = 0; i < UG; i++) {
    const int r = grp * UG + i;
    cnt[i] = (r < R && pos[r] < *pend) ? tok_cnt[r] : 0;
    if (cnt[i] > 0) top = max(top, tok_idx[(size_t)r * tok_ld + cnt[i] - 1] + 1);
  }
  int base = 0;
  for (int p0 = 0; p0 < top; p0 += UB_WIN) {
    if (tid < 2 * UG) {   // lower_bound of p0 (tid even) / p0 + UB_WIN (odd) in list tid / 2
      const int i = tid >> 1, v = p0 + (tid & 1) * UB_WIN;
      const int* tl = tok_idx + (size_t)(grp * UG + i) * tok_ld;
      int lo = 0, hi = cnt[i];
      while (lo < hi) { const int m = (lo + hi) >> 1; if (tl[m] < v) lo = m + 1; else hi = m; }
      rng[i][tid & 1] = lo;
    }
    __syncthreads();
    int any = 0;
#pragma unroll
    for (int i = 0; i < UG; i++) any += rng[i][1] - rng[i][0];
    if (any) {   // block-uniform
      const int nw = (min(top - p0, UB_WIN) + 31) / 32;
      const int nwp = (nw + 255) / 256 * 256;   // whole passes of 256 words
      for (int i = tid; i < UG * nwp; i += 256) bm[i / nwp][i % nwp] = 0u;
      __syncthreads();
#pragma unroll
      for (int i = 0; i < UG; i++) {
        const int* tl = tok_idx + (size_t)(grp * UG + i) * tok_ld;
        for (int j = rng[i][0] + tid; j < rng[i][1]; j += 256) {
          const int p = tl[j] - p0;
          atomicOr(&bm[i][p >> 5], 1u << (p & 31));
        }
      }
      __syncthreads();
      // ascending enumeration: pass over 256-word windows, block prefix sum of the union popcounts
      for (int w0 = 0; w0 < nwp; w0 += 256) {
        const int w = w0 + tid;
        uint32_t u = 0;
#pragma unroll
        for (int i = 0; i < UG; i++) u |= bm[i][w];
        const int c = __popc(u);
        // inclusive warp scan, then warp totals
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[wp] = x;
        __syncthreads();
        int off = base + x - c;
        for (int i = 0; i < wp; i++) off += wsum[i];
        int tot = 0;
        for (int i = 0; i < 8; i++) tot += wsum[i];
        while (u) {
          const int b = __ffs(u) - 1;
          u &= u - 1;
          uint8_t m = 0;
#pragma unroll
          for (int i = 0; i < UG; i++) m |= ((bm[i][w] >> b) & 1u) << i;
          u_idx[(size_t)grp * UL + off] = p0 + w * 32 + b;
          u_msk[(size_t)grp * UL + off] = m;
          off++;
        }
        base += tot;
        __syncthreads();
      }
    }
    __syncthreads();   // rng and bm are rewritten for the next window
  }
  if (tid == 0) u_cnt[grp] = base;
}

constexpr int PG_CH = 32, PG_SLD = PG_CH + 4;   // tokens per chunk; S row stride (floats), P is f16 in place
template <int GQA_N = GQA>
constexpr size_t pg_smem() {
  return (size_t)2 * 2 * PG_CH * PF_LD * 2 + (size_t)UG * GQA_N * PG_SLD * 4 + UG * GQA_N * 3 * 4;
}
constexpr size_t PG_SMEM = pg_smem<GQA>();

// grid (ceil(R/4), nh / GQA_N), block NT = (UG * GQA_N / 16) * 4 * 32 (384 for GQA=12, 256 for GQA=8), dynamic smem pg_smem<GQA_N>()
template <int GQA_N = GQA>
__global__ void __launch_bounds__((UG * GQA_N / 16) * 128, 1) attn_prefill_grp(const float* __restrict__ q, const float* __restrict__ gate,
                                                           const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                           size_t kv_sl, const int* __restrict__ pos,
                                                           const int* __restrict__ u_cnt, const int* __restrict__ u_idx,
                                                           const uint8_t* __restrict__ u_msk, int R,
                                                           __half* __restrict__ o16, int nh) {
  static_assert((UG * GQA_N) % 16 == 0, "UG * GQA_N must be a multiple of 16");
  constexpr int M = UG * GQA_N;            // 48 (3 m16 tiles) for GQA=12, 32 (2 m16 tiles) for GQA=8
  constexpr int NT = (M / 16) * 4 * 32;    // 384 (12 warps) for GQA=12, 256 (8 warps) for GQA=8
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* ks = reinterpret_cast<__half*>(smraw);                 // [2][PG_CH][PF_LD]
  __half* vs = ks + 2 * PG_CH * PF_LD;                           // [2][PG_CH][PF_LD]
  float* ss = reinterpret_cast<float*>(vs + 2 * PG_CH * PF_LD);  // [M][PG_SLD] scores; P (f16) in place, row stride 2*PG_SLD halves
  float* mrow = ss + M * PG_SLD;
  float* lrow = mrow + M;
  float* alpha = lrow + M;
  const int grp = blockIdx.x, kv = blockIdx.y, nkv = nh / GQA_N, r0 = grp * UG;
  kc += row_slot(pos, r0) * kv_sl;   // one sequence per prefill call
  vc += row_slot(pos, r0) * kv_sl;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mt = w >> 2, wq = w & 3;   // S: (m tile, n8 tile); PV: (m tile, 64-dim quarter)
  const int n = u_cnt[grp], nch = (n + PG_CH - 1) / PG_CH;
  const int* ul = u_idx + (size_t)grp * UL;
  const uint8_t* um = u_msk + (size_t)grp * UL;

  auto stage = [&](int c) {
    __half* kd = ks + (c & 1) * PG_CH * PF_LD;
    __half* vd = vs + (c & 1) * PG_CH * PF_LD;
    for (int i = tid; i < PG_CH * (HD / 8); i += NT) {
      const int j = i / (HD / 8), pc = i % (HD / 8), jj = c * PG_CH + j;
      const bool ok = jj < n;
      const size_t src = ((size_t)(ok ? ul[jj] : 0) * nkv + kv) * HD + pc * 8;
      fp4::cp_async16(kd + j * PF_LD + pc * 8, kc + src, ok ? 16 : 0);
      fp4::cp_async16(vd + j * PF_LD + pc * 8, vc + src, ok ? 16 : 0);
    }
    fp4::cp_async_commit();
  };
  if (nch > 0) stage(0);
  // this warp's A fragments of Q (m tile mt, all 16 k steps) in registers: q-row = mt*16 + {g, g+8} -> (row, head)
  uint32_t qa[HD / 16][4];
  {
    const int qr0 = mt * 16 + g, qr1 = qr0 + 8;
    const int ra = qr0 / GQA_N, ha = qr0 % GQA_N, rb = qr1 / GQA_N, hb = qr1 % GQA_N;
    const bool oka = r0 + ra < R, okb = r0 + rb < R;
    const float* qa_p = q + ((size_t)(r0 + ra) * nh + kv * GQA_N + ha) * HD;
    const float* qb_p = q + ((size_t)(r0 + rb) * nh + kv * GQA_N + hb) * HD;
#pragma unroll
    for (int k = 0; k < HD / 16; k++) {
      const int c0 = k * 16 + 2 * t, c1 = c0 + 8;
      const float2 x0 = oka ? *reinterpret_cast<const float2*>(qa_p + c0) : make_float2(0.f, 0.f);
      const float2 x1 = okb ? *reinterpret_cast<const float2*>(qb_p + c0) : make_float2(0.f, 0.f);
      const float2 x2 = oka ? *reinterpret_cast<const float2*>(qa_p + c1) : make_float2(0.f, 0.f);
      const float2 x3 = okb ? *reinterpret_cast<const float2*>(qb_p + c1) : make_float2(0.f, 0.f);
      __half2 h0 = __floats2half2_rn(x0.x, x0.y), h1 = __floats2half2_rn(x1.x, x1.y);
      __half2 h2 = __floats2half2_rn(x2.x, x2.y), h3 = __floats2half2_rn(x3.x, x3.y);
      qa[k][0] = *reinterpret_cast<uint32_t*>(&h0); qa[k][1] = *reinterpret_cast<uint32_t*>(&h1);
      qa[k][2] = *reinterpret_cast<uint32_t*>(&h2); qa[k][3] = *reinterpret_cast<uint32_t*>(&h3);
    }
  }
  if (tid < M) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[i][e] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;

  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const __half* kt = ks + (c & 1) * PG_CH * PF_LD;
    const __half* vt = vs + (c & 1) * PG_CH * PF_LD;
    {   // S tile (m tile mt, tokens 8wq..8wq+7)
      float s4[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t kb = (uint32_t)__cvta_generic_to_shared(kt + (wq * 8 + rr) * PF_LD + (mi & 1) * 8);
#pragma unroll
      for (int k = 0; k < HD / 16; k += 2) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(kb + (uint32_t)((k * 16 + (mi >> 1) * 16) * 2), b0, b1, b2, b3);
        fp4::mma16816(s4, qa[k], b0, b1);
        fp4::mma16816(s4, qa[k + 1], b2, b3);
      }
      const int row0 = mt * 16 + g, col = wq * 8 + 2 * t;
      ss[row0 * PG_SLD + col] = s4[0] * 0.0625f;
      ss[row0 * PG_SLD + col + 1] = s4[1] * 0.0625f;
      ss[(row0 + 8) * PG_SLD + col] = s4[2] * 0.0625f;
      ss[(row0 + 8) * PG_SLD + col + 1] = s4[3] * 0.0625f;
    }
    __syncthreads();
    {   // online softmax: warp w -> q-rows 4w..4w+3, lane = token; P (f16) written in place of the row's scores
      const int jj = c * PG_CH + lane;
      const uint8_t msk = jj < n ? __ldg(um + jj) : 0;
#pragma unroll
      for (int hh = 0; hh < 4; hh++) {
        const int qr = w * 4 + hh, ri = qr / GQA_N;
        const bool on = (msk >> ri) & 1;
        const float sv = on ? ss[qr * PG_SLD + lane] : -INFINITY;
        const float mo = mrow[qr], mn = fmaxf(mo, detail::wmax(sv));
        const __half ph = __float2half(on ? expf(sv - mn) : 0.f);
        const float psum = detail::wsum(__half2float(ph));
        __syncwarp();
        reinterpret_cast<__half*>(ss + qr * PG_SLD)[lane] = ph;
        if (lane == 0) {
          const float a = mn == -INFINITY ? 1.f : expf(mo - mn);   // no token of this row yet: nothing to rescale
          alpha[qr] = a;
          lrow[qr] = lrow[qr] * a + psum;
          mrow[qr] = mn;
        }
      }
    }
    __syncthreads();
    {   // O = alpha O + P V for (m tile mt, dims 64wq..)
      const float a_lo = alpha[mt * 16 + g], a_hi = alpha[mt * 16 + g + 8];
#pragma unroll
      for (int i = 0; i < 8; i++) { acc[i][0] *= a_lo; acc[i][1] *= a_lo; acc[i][2] *= a_hi; acc[i][3] *= a_hi; }
      const uint32_t pb = (uint32_t)__cvta_generic_to_shared(ss + mt * 16 * PG_SLD);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(vt);
#pragma unroll
      for (int k = 0; k < PG_CH / 16; k++) {
        uint32_t a[4];
        ldsm_x4(pb + (uint32_t)((((mi & 1) * 8 + rr) * (2 * PG_SLD) + k * 16 + (mi >> 1) * 8) * 2), a[0], a[1], a[2], a[3]);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int d0 = wq * 64 + p * 16;
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(vb + (uint32_t)(((k * 16 + (mi & 1) * 8 + rr) * PF_LD + d0 + (mi >> 1) * 8) * 2), b0, b1, b2, b3);
          fp4::mma16816(acc[2 * p], a, b0, b1);
          fp4::mma16816(acc[2 * p + 1], a, b2, b3);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int hf = 0; hf < 2; hf++) {
    const int qr = mt * 16 + g + hf * 8, ri = qr / GQA_N, h = qr % GQA_N;
    if (r0 + ri >= R) continue;
    const float l = lrow[qr], il = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int d = wq * 64 + i * 8 + 2 * t;
      const size_t oi = ((size_t)(r0 + ri) * nh + kv * GQA_N + h) * HD + d;
      const float2 gt = *reinterpret_cast<const float2*>(gate + oi);
      const float o0 = acc[i][hf * 2] * il / (1.f + expf(-gt.x)), o1 = acc[i][hf * 2 + 1] * il / (1.f + expf(-gt.y));
      *reinterpret_cast<__half2*>(o16 + oi) = __floats2half2_rn(o0, o1);
    }
  }
}

inline void launch_attn_prefill_grp(cudaStream_t st, int R, const float* q, const float* gate, const __half* kc,
                                    const __half* vc, size_t kv_sl, const int* tok_cnt, const int* tok_idx, int tok_ld, const int* pos,
                                    const int* pend, int* u_cnt, int* u_idx, uint8_t* u_msk, __half* o16, int nh, int gqa = GQA) {
  const int G = (R + UG - 1) / UG;
  union_lists<<<G, 256, 0, st>>>(tok_cnt, tok_idx, tok_ld, pos, pend, R, u_cnt, u_idx, u_msk);
  if (gqa == 8)
    attn_prefill_grp<8><<<dim3(G, nh / 8), 256, pg_smem<8>(), st>>>(q, gate, kc, vc, kv_sl, pos, u_cnt, u_idx, u_msk, R, o16, nh);
  else
    attn_prefill_grp<12><<<dim3(G, nh / 12), 384, pg_smem<12>(), st>>>(q, gate, kc, vc, kv_sl, pos, u_cnt, u_idx, u_msk, R, o16, nh);
}

inline void launch_attn_prefill_tc(cudaStream_t st, int R, const float* q, const float* gate, const __half* kc,
                                   const __half* vc, size_t kv_sl, const int* pos, const int* tok_cnt, const int* tok_idx,
                                   int tok_ld, __half* o16, int nh, int gqa = GQA) {
  if (gqa == 8)
    attn_prefill_tc<8><<<dim3(R, nh / 8), 128, PF_SMEM, st>>>(q, gate, kc, vc, kv_sl, pos, tok_cnt, tok_idx, tok_ld, o16, nh);
  else
    attn_prefill_tc<12><<<dim3(R, nh / 12), 128, PF_SMEM, st>>>(q, gate, kc, vc, kv_sl, pos, tok_cnt, tok_idx, tok_ld, o16, nh);
}

}  // namespace ve::qsa
