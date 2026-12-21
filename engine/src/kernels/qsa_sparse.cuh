#pragma once
// QSA indexer + sparse attention for Qwen3.8-Flash-Next (research/08 §3.6, §4; reference engine/ref/qwen4exp.py qsa()).
// Our own design, derived from the model math and GB10 constraints.
//
// One call processes R rows (1..64) at consecutive absolute positions pos[r] (device array, ascending).
// Row r may only see positions <= pos[r]. All kernels read pos from device memory and use grids that do not
// depend on pos, so the whole sequence is CUDA-graph capturable.
//
// ---------------------------------------------------------------------------------------------------------------
// Per-layer caches (caller allocates; MAX_POS = KV capacity, e.g. 262144 = Qwen3.8-Flash-Next's native window)
//   ik_ring  fp32 [IK_RING=128][128]      raw (pre-norm, pre-RoPE) indexer keys, slot pos % 128. Only the <= 3
//                                         keys of an incomplete block (+ the rows of the current call) are ever
//                                         needed, so a ring replaces a full [MAX_POS] array. 64 KB/layer total.
//                                         Rejected speculative rows are simply overwritten by the next call.
//   kblk     f16  [MAX_POS/4][128]        pooled, RMSNorm(1+k_layernorm)'d, RoPE'd (at 4b) block keys.
//                                         256 B per block = 64 B per token per layer (HF stores bf16).
//                                         Written once when a block completes; rewritten if the completing
//                                         row is re-run after a speculative rejection.
//   (existing) kcache/vcache f16 [MAX_POS][2][256] = 2 KB per token per layer.
// Per-call workspaces (can be shared across layers; sizes for R rows)
//   iqn      fp32 [R][4][128]             normed + RoPE'd indexer queries
//   scores   fp32 [R][blk_ld]             block scores (blk_ld >= MAX_POS/4, multiple of SCORE_CHUNK)
//   tok_cnt  int  [R], tok_idx int [R][tok_ld] (tok_ld >= TOK_MAX = 2051): ascending token list per row
//   part     fp32 [R][ATT_NSPLIT=33][24][258] split-softmax partials (o[256], m, l)   (= 817 KB per row)
//
// ---------------------------------------------------------------------------------------------------------------
// Kernels, in launch order (see launch_qsa_indexer / launch_qsa_sparse_attn at the bottom):
//  1 idx_prep   grid (5,R)  blk 128: heads 0..3: RMSNorm(1+q_ln) + RoPE(pos) -> iqn; block 4: raw key -> ring.
//  2 idx_pool   grid R      blk 128: rows with (pos+1)%4==0 pool raw keys pos-3..pos (fp32 sequential sum *0.25),
//                                    RMSNorm(1+k_ln), RoPE at 4b -> kblk[b] (f16). Blocks completed by earlier rows
//                                    of the same call are pooled by those rows; all of it precedes scoring.
//  3 idx_score  grid blk_ld/64, blk 256: one CTA per chunk of 64 blocks; chunks beyond the last row's nb exit,
//                 and everything exits while all rows are dense (nb <= 512: idx_topk does not read scores).
//                 The chunk's keys are staged once in smem (fp32, padded) and reused for all R rows.
//                 lane = (block parity, head, quarter): the lane keeps 32 query dims of 2 rows in registers and
//                 reuses each float4 key read for both rows (64 FMA per 8 smem loads), then 2 shuffles finish the
//                 head dot, relu, 2 shuffles sum the heads. score = sum_h relu(iq_h.kb)/sqrt(128), fp32.
//  4 idx_topk   grid R, blk 1024: nb <= 512 -> list = 0..pos (exactly dense). Otherwise an exact radix select
//                 on order-preserving uint32 keys of the fp32 scores, contiguous keys per thread (8 in registers
//                 for nb <= 8192, else ceil(nb/1024) re-read from the scores each pass): 3 passes (11/11/10-bit digits), per-thread run-length counts + one warp-aggregated
//                 atomic into a 2048-bin smem histogram, block-parallel suffix scan -> the 512th largest key T and how
//                 many ties at T are needed. Keys > T plus the lowest-index ties are kept (a block prefix sum ranks
//                 the ties), so the result equals a stable sort (score desc, index asc): deterministic. A second
//                 prefix sum gives each thread its output slot; blocks are emitted ascending, then the tail 4nb..pos.
//  5 attn_sparse_part    grid (R, 33 splits, 2 kv heads), blk 256: split-softmax (flash-decoding) over 64
//                 tokens of the row's list; one CTA serves the 12 q-heads of one kv head, so each K/V row is read
//                 once per CTA. tok_cnt and the token ids are loaded together; the 64 V rows go to smem by cp.async
//                 while each warp loads its 8 K rows into registers (lane = 8 dims, 16 B) and scores them against
//                 q in smem, finishing the 24 dot products of each 2-token round with a butterfly reduce-scatter
//                 (27 shuffles per 2 tokens instead of 120). PV: thread = (2 dims, 6 heads), float4 reads of P.
//                 Writes partial o, m, l. Splits beyond the row's count exit immediately.
//  6 attn_sparse_combine grid (24,R), blk 256: merges the splits (rescale by exp(m_s - M)), * sigmoid(gate), f16.
//                 With the list = all positions this is the same math as dense attn_decode (only fp32 summation
//                 order differs).
//
// Complexity per layer at context n: scoring n/4 blocks x 512 FMA per row (reads n*64 B of kblk once per call,
// shared by all rows), select O(n/4) per row (3 passes over 8 register-resident keys per thread), attention
// <= 2051 tokens x 2 KB per row (DRAM-bound for R = 1).
// GB10 timings, us per layer (CUDA graph; test_qsa_sparse; all 6 kernels):
//            pos 2000   pos 8000   pos 30000        (dense q4::attn_decode at pos 2000: 108 us R=1, 188 us R=8)
//   R = 1      19.5       31.5       37.6
//   R = 8      77.5      106.4      233.2   (test rows use independent random queries -> disjoint selections)
// Details and per-kernel numbers: engine/tests/QSA_SPARSE.md.
//
// RoPE: inv_freq_j = float(1 / theta^(2j/64)) computed in double on the host (rope_inv_freq, as numpy/HF build it;
// a 32-float device table), angle = float(p)*inv_freq in fp32 (as HF), then sincosf (full-range, not __sincosf).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/pdl.cuh"
#include "kernels/seq.cuh"

namespace ve::qsa {

constexpr int NH = 24, NKV = 2, HD = 256, GQA = NH / NKV;   // full model; a TP rank owns nh = NH/tp q heads (nh/GQA kv heads)
constexpr int IH = 4, ID = 128, IQK = IH * ID + ID;  // indexer projection width 640
constexpr int BLK = 4, TOPK = 512;
constexpr int TOK_MAX = TOPK * BLK + BLK - 1;        // 2051 tokens attended at most
constexpr int IK_RING = 128;                         // >= max rows per call + 3
constexpr int MAX_ROWS = 64;
constexpr int SCORE_CHUNK = 64;                      // blocks per idx_score CTA
constexpr int ATT_CH = 64;                           // tokens per attention split (multiple of 16)
constexpr int ATT_NSPLIT = (TOK_MAX + ATT_CH - 1) / ATT_CH;  // 33
constexpr int PART_STRIDE = HD + 2;                  // per (row, split, head): o[256], m, l
static_assert(IK_RING >= MAX_ROWS + BLK - 1, "raw-key ring too small");

// RoPE inverse frequencies exactly as numpy/HF build them: float(1 / theta^(2j/64)) in double. Upload once (32 floats).
inline void rope_inv_freq(float theta, float* out32) {
  for (int j = 0; j < 32; j++) out32[j] = (float)(1.0 / std::pow((double)theta, 2.0 * j / 64.0));
}
inline size_t part_floats(int R) { return (size_t)R * ATT_NSPLIT * NH * PART_STRIDE; }

namespace detail {
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// deterministic block sum (fixed order), blockDim multiple of 32
__device__ __forceinline__ float bsum(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = wsum(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < nw; i++) r += sh[i];
  return r;
}
// RoPE on smem vector x (first 64 dims, NeoX halves); threads 0..31 work. inv_freq: 32 floats (rope_inv_freq)
// p: the rope position (t, h, w); frequency tid takes its MRoPE component (all equal for text)
__device__ __forceinline__ void rope64(float* x, int3 p, int tid, const float* __restrict__ inv_freq) {
  if (tid < 32) {
    float sn, cs;
    sincosf((float)mrope_pick(p, tid) * inv_freq[tid], &sn, &cs);
    const float a = x[tid], b = x[tid + 32];
    x[tid] = a * cs - b * sn;
    x[tid + 32] = b * cs + a * sn;
  }
}
// order-preserving uint32 key of a float (+0 and -0 map to the same key)
__device__ __forceinline__ unsigned okey(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) == 0) u = 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// block-wide exclusive prefix sum of v in thread order (returns it; total via `total`); 2 barriers
__device__ __forceinline__ int bscan_sum(int v, int* wsum, int& total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += t;
  }
  __syncthreads();  // previous use of wsum done
  if (lane == 31) wsum[w] = inc;
  __syncthreads();
  const int wv = lane < nw ? wsum[lane] : 0;
  int winc = wv;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, winc, o);
    if (lane >= o) winc += t;
  }
  total = __shfl_sync(0xffffffffu, winc, 31);
  return __shfl_sync(0xffffffffu, winc - wv, w) + inc - v;
}
// butterfly reduce-scatter step: lanes with `upper` keep (and receive the partner's copy of) the upper half
template <int N>
__device__ __forceinline__ void rs_step(float* v, int off, bool upper) {
#pragma unroll
  for (int i = 0; i < N / 2; i++) {
    const float send = upper ? v[i] : v[i + N / 2];
    const float keep = upper ? v[i + N / 2] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
  }
}
__device__ __forceinline__ void h8(const uint4& u, float* f) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) { const float2 t = __half22float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
}  // namespace detail

// ---- 1. indexer prep. iq [R][iq_ld] fp32 (4 x 128 query | 128 raw key). grid (5, R), block 128.
__global__ void __launch_bounds__(128) idx_prep(const float* __restrict__ iq, int iq_ld, const float* __restrict__ q_ln,
                                                const int* __restrict__ pos, const float* __restrict__ inv_freq, float eps,
                                                float* __restrict__ iqn, float* __restrict__ ik_ring, size_t ik_sl,
                                                const int* __restrict__ pend = nullptr, bool mrope = false) {
  __shared__ float sh[32];
  __shared__ float x[ID];
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, p = pos[r];
  const float v = iq[(size_t)r * iq_ld + h * ID + tid];
  if (h == IH) {   // padded prefill: positions past the real rows must not overwrite the raw keys of real ones
    if (!pend || p < *pend) ik_ring[row_slot(pos, r) * ik_sl + (size_t)(p % IK_RING) * ID + tid] = v;
    return;
  }
  const float inv = rsqrtf(detail::bsum(v * v, sh) / ID + eps);
  x[tid] = v * inv * (1.f + q_ln[tid]);
  __syncthreads();
  detail::rope64(x, row_rope(pos, r, p, mrope), tid, inv_freq);
  __syncthreads();
  iqn[((size_t)r * IH + h) * ID + tid] = x[tid];
}

// ---- 2. block pooling for rows that complete a block. grid R, block 128.
__global__ void __launch_bounds__(128) idx_pool(const float* __restrict__ ik_ring, size_t ik_sl, const float* __restrict__ k_ln,
                                                const int* __restrict__ pos, const float* __restrict__ inv_freq, float eps,
                                                __half* __restrict__ kblk, size_t kblk_sl, bool mrope = false) {
  __shared__ float sh[32];
  __shared__ float x[ID];
  const int r = blockIdx.x, tid = threadIdx.x, p = pos[r];
  if ((p + 1) % BLK) return;
  ik_ring += row_slot(pos, r) * ik_sl;
  kblk += row_slot(pos, r) * kblk_sl;
  const int b0 = p + 1 - BLK;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < BLK; i++) s += ik_ring[(size_t)((b0 + i) % IK_RING) * ID + tid];
  s *= 1.f / BLK;
  const float inv = rsqrtf(detail::bsum(s * s, sh) / ID + eps);
  x[tid] = s * inv * (1.f + k_ln[tid]);
  __syncthreads();
  detail::rope64(x, row_rope(pos, r, b0, mrope, ROW_BT), tid, inv_freq);
  __syncthreads();
  kblk[(size_t)(b0 / BLK) * ID + tid] = __float2half(x[tid]);
}

// ---- 3. block scores. grid blk_ld / SCORE_CHUNK, block 256. scores[r][b] for b < (pos[r]+1)/4.
// One sequence per blockIdx.y: with ctl (decode / verify), segment blockIdx.y of the ctl block (its rows of the call
// and its slot's kblk); without ctl, all R rows (one sequence: the slot of row 0).
__global__ void __launch_bounds__(256) idx_score(const float* __restrict__ iqn, const __half* __restrict__ kblk,
                                                 size_t kblk_sl, const int* __restrict__ pos, int R,
                                                 float* __restrict__ scores, int blk_ld, const int* __restrict__ ctl) {
  constexpr int QS = 36;  // padded quarter stride (floats): conflict-free float4 reads
  __shared__ __align__(16) float ks[SCORE_CHUNK][4 * QS];
  __shared__ int nbs[MAX_ROWS];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int b0 = blockIdx.x * SCORE_CHUNK;
  if (ctl) {
    if ((int)blockIdx.y >= ctl[CTL_NSEG]) return;
    const int first = ctl[CTL_SFIRST + blockIdx.y];
    R = ctl[CTL_SLEN + blockIdx.y];
    iqn += (size_t)first * IH * ID; pos += first; scores += (size_t)first * blk_ld;
  }
  kblk += row_slot(pos, 0) * kblk_sl;
  if (tid < R) nbs[tid] = (pos[tid] + 1) / BLK;
  __syncthreads();
  int nbmax = 0;
  for (int r = 0; r < R; r++) nbmax = max(nbmax, nbs[r]);
  if (b0 >= nbmax || nbmax <= TOPK) return;  // dense rows (nb <= 512) never read their scores
  for (int i = tid; i < SCORE_CHUNK * (ID / 8); i += 256) {
    const int b = i / (ID / 8), seg = i % (ID / 8);
    float f[8];
    if (b0 + b < nbmax) {
      detail::h8(*reinterpret_cast<const uint4*>(kblk + (size_t)(b0 + b) * ID + seg * 8), f);
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) f[j] = 0.f;
    }
    float4* d = reinterpret_cast<float4*>(&ks[b][(seg >> 2) * QS + (seg & 3) * 8]);
    d[0] = make_float4(f[0], f[1], f[2], f[3]);
    d[1] = make_float4(f[4], f[5], f[6], f[7]);
  }
  __syncthreads();
  // lane = (block parity, head, quarter); a warp scores 2 blocks x 2 rows per step, each lane reusing every
  // float4 of key for both rows (64 FMAs per 8 smem loads)
  const int bp = lane >> 4, h = (lane >> 2) & 3, q = lane & 3;
  const int ngrp = (R + 1) / 2, gsz = max(1, 8 / ngrp);
  for (int task = w; task < ngrp * gsz; task += 8) {
    const int grp = task / gsz, sub = task % gsz, r0 = grp * 2, r1 = r0 + 1;
    float qa[32], qb[32];
    {
      const float4* sa = reinterpret_cast<const float4*>(iqn + ((size_t)r0 * IH + h) * ID + q * 32);
      const float4* sb = reinterpret_cast<const float4*>(iqn + ((size_t)min(r1, R - 1) * IH + h) * ID + q * 32);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float4 t = sa[i], u = sb[i];
        qa[4*i] = t.x; qa[4*i+1] = t.y; qa[4*i+2] = t.z; qa[4*i+3] = t.w;
        qb[4*i] = u.x; qb[4*i+1] = u.y; qb[4*i+2] = u.z; qb[4*i+3] = u.w;
      }
    }
    const int nb0 = nbs[r0], nb1 = r1 < R ? nbs[r1] : 0;
    for (int b = 2 * sub + bp; b < SCORE_CHUNK; b += 2 * gsz) {
      const float4* kp = reinterpret_cast<const float4*>(&ks[b][q * QS]);
      float a = 0.f, c = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float4 k4 = kp[i];
        a = fmaf(qa[4*i], k4.x, a); a = fmaf(qa[4*i+1], k4.y, a); a = fmaf(qa[4*i+2], k4.z, a); a = fmaf(qa[4*i+3], k4.w, a);
        c = fmaf(qb[4*i], k4.x, c); c = fmaf(qb[4*i+1], k4.y, c); c = fmaf(qb[4*i+2], k4.z, c); c = fmaf(qb[4*i+3], k4.w, c);
      }
      a += __shfl_xor_sync(0xffffffffu, a, 1); c += __shfl_xor_sync(0xffffffffu, c, 1);
      a += __shfl_xor_sync(0xffffffffu, a, 2); c += __shfl_xor_sync(0xffffffffu, c, 2);
      a = fmaxf(a, 0.f); c = fmaxf(c, 0.f);
      a += __shfl_xor_sync(0xffffffffu, a, 4); c += __shfl_xor_sync(0xffffffffu, c, 4);
      a += __shfl_xor_sync(0xffffffffu, a, 8); c += __shfl_xor_sync(0xffffffffu, c, 8);
      if ((lane & 15) == 0) {
        if (b0 + b < nb0) scores[(size_t)r0 * blk_ld + b0 + b] = a * 0.08838834764831845f;  // 1/sqrt(128)
        if (b0 + b < nb1) scores[(size_t)r1 * blk_ld + b0 + b] = c * 0.08838834764831845f;
      }
    }
  }
}

// ---- 4. top-512 selection + token list. grid R, block TOPK_THREADS (1024; 256/512 measured slower).
// Exact radix select in 3 passes (digits of 11, 11, 10 bits) on order-preserving uint32 keys of the scores: each thread
// counts runs of equal digits in its keys, the warp merges the leader lane's bin into one atomic, the 2048-bin
// histogram is suffix-scanned by the block -> the 512th largest key T and how many ties at T are needed. Keys > T plus
// the lowest-index ties are kept, so the result equals a stable sort (score desc, index asc): deterministic.
//  nb <= 8192 (MAX_POS <= 32768): thread t owns the TOPK_KPT = 8 contiguous blocks [8t, 8t+8) in registers; two block
//    prefix sums rank the ties and give each thread its output slot; blocks are emitted ascending.
//  nb > 8192 (longer contexts, e.g. 262144 positions = 65536 blocks): the keys are re-read from the row's scores
//    (<= 256 KB, L2-resident). The radix passes read them strided (thread t: blocks t, t + 1024, ...; coalesced, the
//    histogram does not depend on order), the selection reads contiguous runs of C = ceil(nb/1024) blocks per thread
//    twice: counts of keys > T and == T (two prefix sums give the output slot and tie rank), then the emission.
// Both paths are chosen per row inside the kernel (one graph for any context) and give the same selection.
#ifndef QSA_TOPK_THREADS
#define QSA_TOPK_THREADS 1024
#endif
constexpr int TOPK_THREADS = QSA_TOPK_THREADS, TOPK_REG_BLOCKS = 8192, TOPK_KPT = TOPK_REG_BLOCKS / TOPK_THREADS;
constexpr int TOPK_HB = 2048 / TOPK_THREADS;  // histogram bins per thread in the suffix scan
namespace detail {
struct TopkSmem {
  unsigned hist[2048];
  unsigned prefix;
  int krem;
  int wsum[32];
};
// one radix pass: the histogram of digit (key >> shift) & dm over keys with (key & mask) == prefix, then the bin
// holding the krem-th largest key -> prefix / krem. key(e) for e < n is this thread's e-th key (if ok(e)).
template <int UNROLL, typename KeyF, typename OkF>
__device__ __forceinline__ void radix_pass(KeyF key, OkF ok, int n, int shift, unsigned dm, unsigned& prefix, unsigned mask,
                                           int& krem, TopkSmem& sm) {
  const int tid = threadIdx.x, lane = tid & 31, nt = blockDim.x;
  for (int i = tid; i < 2048; i += nt) sm.hist[i] = 0;
  __syncthreads();
  unsigned rbin = 0xffffffffu, rcnt = 0;
#pragma unroll UNROLL
  for (int e = 0; e < n; e++) {
    const unsigned k = key(e);
    if (ok(e) && (k & mask) == prefix) {
      const unsigned bin = (k >> shift) & dm;
      if (bin != rbin) {
        if (rcnt) atomicAdd(&sm.hist[rbin], rcnt);
        rbin = bin;
        rcnt = 0;
      }
      rcnt++;
    }
  }
  {  // merge the last runs: the leader's bin with one atomic
    const bool act = rcnt > 0;
    const unsigned am = __ballot_sync(0xffffffffu, act);
    if (am) {
      const int ld = __ffs(am) - 1;
      const unsigned bl = __shfl_sync(0xffffffffu, rbin, ld);
      const bool same = act && rbin == bl;
      const unsigned tot = __reduce_add_sync(0xffffffffu, same ? rcnt : 0u);
      if (lane == ld) atomicAdd(&sm.hist[bl], tot);
      else if (act && !same) atomicAdd(&sm.hist[rbin], rcnt);
    }
  }
  __syncthreads();
  {  // block-parallel suffix scan: thread t owns bins dm - HB*t - j (j < HB, descending); bins < 0 are empty
    unsigned c[TOPK_HB], loc = 0;
#pragma unroll
    for (int j = 0; j < TOPK_HB; j++) {
      const int b = (int)dm - TOPK_HB * tid - j;
      c[j] = b >= 0 ? sm.hist[b] : 0u;
      loc += c[j];
    }
    int tot_all;
    int above = bscan_sum((int)loc, sm.wsum, tot_all);  // count in bins above this thread's
#pragma unroll
    for (int j = 0; j < TOPK_HB; j++) {
      if (above < krem && above + (int)c[j] >= krem) {
        sm.prefix = prefix | ((unsigned)((int)dm - TOPK_HB * tid - j) << shift);
        sm.krem = krem - above;
      }
      above += (int)c[j];
    }
  }
  __syncthreads();
  prefix = sm.prefix;
  krem = sm.krem;
}
__device__ __forceinline__ void topk_tail(int nb, int nvis, int* __restrict__ out, int* __restrict__ tok_cnt) {
  for (int t = threadIdx.x; t < nvis - nb * BLK; t += blockDim.x) out[TOPK * BLK + t] = nb * BLK + t;
  if (threadIdx.x == 0) *tok_cnt = TOPK * BLK + nvis - nb * BLK;
}
// nb <= TOPK_REG_BLOCKS: 8 contiguous keys per thread in registers (the original kernel body, unchanged)
__device__ __forceinline__ void topk_row_reg(const float* __restrict__ sc, int nb, int nvis, int* __restrict__ out,
                                             int* __restrict__ tok_cnt, TopkSmem& sm) {
  const int tid = threadIdx.x, lane = tid & 31, nt = blockDim.x;
  const int i0 = tid * TOPK_KPT, nv = max(0, min(TOPK_KPT, nb - i0));
  unsigned key[TOPK_KPT];
#pragma unroll
  for (int e = 0; e < TOPK_KPT; e++) key[e] = e < nv ? okey(sc[i0 + e]) : 0u;
  unsigned prefix = 0, mask = 0;
  int krem = TOPK;
#pragma unroll 1
  for (int ps = 0; ps < 3; ps++) {
    const int shift = ps == 0 ? 21 : ps == 1 ? 10 : 0, bits = ps == 2 ? 10 : 11;
    const unsigned dm = (1u << bits) - 1u;
    for (int i = tid; i < 2048; i += nt) sm.hist[i] = 0;
    __syncthreads();
    unsigned rbin = 0xffffffffu, rcnt = 0;
#pragma unroll
    for (int e = 0; e < TOPK_KPT; e++) {
      if (e < nv && (key[e] & mask) == prefix) {
        const unsigned bin = (key[e] >> shift) & dm;
        if (bin != rbin) {
          if (rcnt) atomicAdd(&sm.hist[rbin], rcnt);
          rbin = bin;
          rcnt = 0;
        }
        rcnt++;
      }
    }
    {  // merge the last runs: the leader's bin with one atomic
      const bool act = rcnt > 0;
      const unsigned am = __ballot_sync(0xffffffffu, act);
      if (am) {
        const int ld = __ffs(am) - 1;
        const unsigned bl = __shfl_sync(0xffffffffu, rbin, ld);
        const bool same = act && rbin == bl;
        const unsigned tot = __reduce_add_sync(0xffffffffu, same ? rcnt : 0u);
        if (lane == ld) atomicAdd(&sm.hist[bl], tot);
        else if (act && !same) atomicAdd(&sm.hist[rbin], rcnt);
      }
    }
    __syncthreads();
    {  // block-parallel suffix scan: thread t owns bins dm - HB*t - j (j < HB, descending); bins < 0 are empty
      unsigned c[TOPK_HB], loc = 0;
#pragma unroll
      for (int j = 0; j < TOPK_HB; j++) {
        const int b = (int)dm - TOPK_HB * tid - j;
        c[j] = b >= 0 ? sm.hist[b] : 0u;
        loc += c[j];
      }
      int tot_all;
      int above = bscan_sum((int)loc, sm.wsum, tot_all);  // count in bins above this thread's
#pragma unroll
      for (int j = 0; j < TOPK_HB; j++) {
        if (above < krem && above + (int)c[j] >= krem) {
          sm.prefix = prefix | ((unsigned)((int)dm - TOPK_HB * tid - j) << shift);
          sm.krem = krem - above;
        }
        above += (int)c[j];
      }
    }
    __syncthreads();
    prefix = sm.prefix;
    krem = sm.krem;
    mask |= dm << shift;
  }
  // prefix = key of the 512th largest score: keep keys > prefix and the krem lowest-index keys == prefix
  int ce = 0;
#pragma unroll
  for (int e = 0; e < TOPK_KPT; e++) ce += (e < nv && key[e] == prefix);
  int tot;
  int eq_rank = bscan_sum(ce, sm.wsum, tot);
  bool sel[TOPK_KPT];
  int cs = 0;
#pragma unroll
  for (int e = 0; e < TOPK_KPT; e++) {
    const bool eq = e < nv && key[e] == prefix;
    sel[e] = (e < nv && key[e] > prefix) || (eq && eq_rank < krem);
    eq_rank += eq;
    cs += sel[e];
  }
  int o = bscan_sum(cs, sm.wsum, tot);
#pragma unroll
  for (int e = 0; e < TOPK_KPT; e++) {
    if (sel[e]) {
#pragma unroll
      for (int t = 0; t < BLK; t++) out[o * BLK + t] = (i0 + e) * BLK + t;
      o++;
    }
  }
  topk_tail(nb, nvis, out, tok_cnt);
}
// nb > TOPK_REG_BLOCKS: keys re-read from the scores (strided for the radix passes, contiguous runs for the selection)
__device__ __forceinline__ void topk_row_mem(const float* __restrict__ sc, int nb, int nvis, int* __restrict__ out,
                                             int* __restrict__ tok_cnt, TopkSmem& sm) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const int ns = (nb - tid + nt - 1) / nt;   // strided keys of this thread: blocks tid + e * nt
  unsigned prefix = 0, mask = 0;
  int krem = TOPK;
#pragma unroll 1
  for (int ps = 0; ps < 3; ps++) {
    const int shift = ps == 0 ? 21 : ps == 1 ? 10 : 0, bits = ps == 2 ? 10 : 11;
    const unsigned dm = (1u << bits) - 1u;
    radix_pass<4>([&](int e) { return okey(sc[tid + e * nt]); }, [](int) { return true; }, ns, shift, dm, prefix, mask,
                  krem, sm);
    mask |= dm << shift;
  }
  const int C = (nb + nt - 1) / nt, i0 = tid * C, nv = max(0, min(C, nb - i0));
  int gt = 0, eq = 0;
  for (int e = 0; e < nv; e++) {
    const unsigned k = okey(sc[i0 + e]);
    gt += k > prefix;
    eq += k == prefix;
  }
  int tot;
  int eq_rank = bscan_sum(eq, sm.wsum, tot);            // ties at the threshold in lower-index threads
  const int gt_before = bscan_sum(gt, sm.wsum, tot);
  int o = gt_before + min(eq_rank, krem);                // selected blocks in lower-index threads
  if (gt + (eq_rank < krem ? min(eq, krem - eq_rank) : 0) == 0) { topk_tail(nb, nvis, out, tok_cnt); return; }
  for (int e = 0; e < nv; e++) {
    const unsigned k = okey(sc[i0 + e]);
    const bool t_eq = k == prefix;
    if (k > prefix || (t_eq && eq_rank < krem)) {
#pragma unroll
      for (int t = 0; t < BLK; t++) out[o * BLK + t] = (i0 + e) * BLK + t;
      o++;
    }
    eq_rank += t_eq;
  }
  topk_tail(nb, nvis, out, tok_cnt);
}
}  // namespace detail

__global__ void __launch_bounds__(TOPK_THREADS) idx_topk(const float* __restrict__ scores, int blk_ld,
                                                         const int* __restrict__ pos, int* __restrict__ tok_cnt,
                                                         int* __restrict__ tok_idx, int tok_ld) {
  __shared__ detail::TopkSmem sm;
  const int r = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const int nvis = pos[r] + 1, nb = nvis / BLK;
  int* out = tok_idx + (size_t)r * tok_ld;
  if (nb <= TOPK) {  // every block selected: exactly dense causal
    for (int i = tid; i < nvis; i += nt) out[i] = i;
    if (tid == 0) tok_cnt[r] = nvis;
    return;
  }
  const float* sc = scores + (size_t)r * blk_ld;
  if (nb <= TOPK_REG_BLOCKS) detail::topk_row_reg(sc, nb, nvis, out, tok_cnt + r, sm);
  else detail::topk_row_mem(sc, nb, nvis, out, tok_cnt + r, sm);
}

// ---- 5. sparse attention partials. q [R][24][256] fp32 (normed+roped), caches [pos][2][256] f16.
// grid (R, ATT_NSPLIT, 2), block 256, dynamic smem ATT_SMEM. Memory latency is paid ~twice per CTA: tok_cnt and the
// token indices are loaded together, then all 64 V rows go to smem with cp.async while the 8 K rows of each warp
// are loaded into registers and scored.
template <int GQA_N = GQA>
constexpr int att_smem() {
  return ATT_CH * HD * 2 + GQA_N * HD * 4 + GQA_N * ATT_CH * 4;  // <= 48128 B (< 48 KB default limit)
}
constexpr int ATT_SMEM = att_smem<GQA>();
template <int GQA_N = GQA>
__global__ void __launch_bounds__(256, 2) attn_sparse_part(const float* __restrict__ q, const __half* __restrict__ kc,
                                                           const __half* __restrict__ vc, size_t kv_sl,
                                                           const int* __restrict__ pos, const int* __restrict__ tok_cnt,
                                                           const int* __restrict__ tok_idx, int tok_ld,
                                                           float* __restrict__ part, int nh) {
  static_assert(GQA_N == 12 || GQA_N == 8, "attn_sparse_part supports GQA 12 or 8");
  constexpr int TPW = ATT_CH / 8;
  constexpr int V2 = 2 * GQA_N;
  constexpr int OUTPQ = V2 / 8;   // 3 for GQA=12, 2 for GQA=8
  constexpr int HPG = GQA_N / 2;  // 6 for GQA=12, 4 for GQA=8
  kc += row_slot(pos, blockIdx.x) * kv_sl;   // the row's sequence
  vc += row_slot(pos, blockIdx.x) * kv_sl;
  const int nkv = nh / GQA_N;   // kv heads on this rank (cache layout [pos][nkv][256])
  extern __shared__ __align__(16) unsigned char smraw[];
  __half* vs = reinterpret_cast<__half*>(smraw);                             // [ATT_CH][HD]
  float* qs = reinterpret_cast<float*>(smraw + ATT_CH * HD * 2);             // [GQA_N][HD]
  float* ps = qs + GQA_N * HD;                                               // [GQA_N][ATT_CH]
  __shared__ float mh[GQA_N], lh[GQA_N];
  const int r = blockIdx.x, split = blockIdx.y, g = blockIdx.z;  // rows fastest: CTAs reading the same chunk run together
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int start = split * ATT_CH;
  const int* tl = tok_idx + (size_t)r * tok_ld;
  const int n = tok_cnt[r];
  // V tile: thread loads 16 B chunks c = tid & 31 of rows j = tid/32 + 8i (token index read per row)
  int tv[ATT_CH / 8];
#pragma unroll
  for (int i = 0; i < ATT_CH / 8; i++) { const int j = start + (tid >> 5) + 8 * i; tv[i] = j < tok_ld ? tl[j] : 0; }
  int tk[TPW];
#pragma unroll
  for (int t = 0; t < TPW; t++) { const int j = start + w * TPW + t; tk[t] = j < tok_ld ? tl[j] : 0; }
  if (start >= n) return;
  const int cnt = min(ATT_CH, n - start);
#pragma unroll
  for (int i = 0; i < ATT_CH / 8; i++) {
    const int j = (tid >> 5) + 8 * i, t = j < cnt ? tv[i] : 0;
    const unsigned dst = (unsigned)__cvta_generic_to_shared(vs + j * HD + lane * 8);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(vc + ((size_t)t * nkv + g) * HD + lane * 8));
  }
  asm volatile("cp.async.commit_group;\n" ::);
  uint4 kraw[TPW];
#pragma unroll
  for (int t = 0; t < TPW; t++) {
    const int j = w * TPW + t;
    kraw[t] = *reinterpret_cast<const uint4*>(kc + ((size_t)(j < cnt ? tk[t] : 0) * nkv + g) * HD + lane * 8);
  }
  {
    const float4* src = reinterpret_cast<const float4*>(q + ((size_t)r * nh + g * GQA_N) * HD);
    for (int i = tid; i < GQA_N * HD / 4; i += 256) reinterpret_cast<float4*>(qs)[i] = src[i];
  }
  __syncthreads();
  // QK: 4 rounds of 2 tokens. Per round the lane forms V2 = 2*GQA_N partial dots, then butterfly reduce-scatter
  // leaves OUTPQ = V2/8 partial sums per lane quad, finished by xor-2 and xor-1 steps.
#pragma unroll
  for (int rd = 0; rd < TPW / 2; rd++) {
    float v[V2];
#pragma unroll
    for (int h = 0; h < GQA_N; h++) {
      const float4 a = reinterpret_cast<const float4*>(qs + h * HD)[lane * 2];
      const float4 b = reinterpret_cast<const float4*>(qs + h * HD)[lane * 2 + 1];
#pragma unroll
      for (int t = 0; t < 2; t++) {
        float k[8];
        detail::h8(kraw[rd * 2 + t], k);
        float x = a.x * k[0];
        x = fmaf(a.y, k[1], x); x = fmaf(a.z, k[2], x); x = fmaf(a.w, k[3], x);
        x = fmaf(b.x, k[4], x); x = fmaf(b.y, k[5], x); x = fmaf(b.z, k[6], x); x = fmaf(b.w, k[7], x);
        v[t * GQA_N + h] = x;
      }
    }
    detail::rs_step<V2>(v, 16, lane & 16);
    detail::rs_step<V2 / 2>(v, 8, lane & 8);
    detail::rs_step<V2 / 4>(v, 4, lane & 4);
#pragma unroll
    for (int i = 0; i < OUTPQ; i++) {
      v[i] += __shfl_xor_sync(0xffffffffu, v[i], 2);
      v[i] += __shfl_xor_sync(0xffffffffu, v[i], 1);
    }
    if (!(lane & 3)) {
#pragma unroll
      for (int i = 0; i < OUTPQ; i++) {
        const int idx = OUTPQ * (lane >> 2) + i, t = idx / GQA_N, h = idx % GQA_N, j = w * TPW + rd * 2 + t;
        if (j < cnt) ps[h * ATT_CH + j] = v[i] * 0.0625f;  // 1/sqrt(256)
      }
    }
  }
  __syncthreads();
  for (int h = w; h < GQA_N; h += 8) {
    float m = -INFINITY;
    for (int j = lane; j < cnt; j += 32) m = fmaxf(m, ps[h * ATT_CH + j]);
    m = detail::wmax(m);
    float l = 0.f;
    for (int j = lane; j < ATT_CH; j += 32) {
      const float e = j < cnt ? expf(ps[h * ATT_CH + j] - m) : 0.f;
      ps[h * ATT_CH + j] = e;
      l += e;
    }
    l = detail::wsum(l);
    if (lane == 0) { mh[h] = m; lh[h] = l; }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  // PV: thread = (dim pair d2, head group hg of HPG heads); per 4 tokens 4 half2 V reads + HPG float4 P reads
  const int d2 = tid & 127, hg = tid >> 7;
  float acc[HPG][2];
#pragma unroll
  for (int h = 0; h < HPG; h++) acc[h][0] = acc[h][1] = 0.f;
  const int cnt4 = (cnt + 3) & ~3;  // rows cnt..cnt4 hold position 0 with weight 0
  for (int j = 0; j < cnt4; j += 4) {
    float2 vv[4];
#pragma unroll
    for (int t = 0; t < 4; t++) vv[t] = __half22float2(reinterpret_cast<const __half2*>(vs + (j + t) * HD)[d2]);
#pragma unroll
    for (int h = 0; h < HPG; h++) {
      const float4 p4 = *reinterpret_cast<const float4*>(ps + (hg * HPG + h) * ATT_CH + j);
      acc[h][0] = fmaf(p4.x, vv[0].x, acc[h][0]); acc[h][1] = fmaf(p4.x, vv[0].y, acc[h][1]);
      acc[h][0] = fmaf(p4.y, vv[1].x, acc[h][0]); acc[h][1] = fmaf(p4.y, vv[1].y, acc[h][1]);
      acc[h][0] = fmaf(p4.z, vv[2].x, acc[h][0]); acc[h][1] = fmaf(p4.z, vv[2].y, acc[h][1]);
      acc[h][0] = fmaf(p4.w, vv[3].x, acc[h][0]); acc[h][1] = fmaf(p4.w, vv[3].y, acc[h][1]);
    }
  }
  float* pp = part + (((size_t)r * ATT_NSPLIT + split) * nh + g * GQA_N) * PART_STRIDE;
#pragma unroll
  for (int h = 0; h < HPG; h++)
    *reinterpret_cast<float2*>(pp + (hg * HPG + h) * PART_STRIDE + 2 * d2) = make_float2(acc[h][0], acc[h][1]);
  if (tid < GQA_N) { pp[tid * PART_STRIDE + HD] = mh[tid]; pp[tid * PART_STRIDE + HD + 1] = lh[tid]; }
}

// ---- 6. merge splits, apply sigmoid gate. gate [R][24*256] fp32, o16 [R][24*256]. grid (24, R), block 256.
__global__ void __launch_bounds__(256) attn_sparse_combine(const float* __restrict__ part, const float* __restrict__ gate,
                                                           const int* __restrict__ tok_cnt, __half* __restrict__ o16, int nh) {
  pdl_trigger();
  static_assert(ATT_NSPLIT <= 64, "combine handles <= 64 splits");
  const size_t SS = (size_t)nh * PART_STRIDE;
  __shared__ float wts[64];
  __shared__ float sL;
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int ns = (tok_cnt[r] + ATT_CH - 1) / ATT_CH;
  const float* pp = part + ((size_t)r * ATT_NSPLIT * nh + h) * PART_STRIDE;
  const size_t oi = ((size_t)r * nh + h) * HD + tid;
  const float gt = gate[oi];
  if (tid < 32) {
    const int s0 = tid, s1 = tid + 32;
    const float m0 = s0 < ns ? pp[s0 * SS + HD] : -INFINITY, m1 = s1 < ns ? pp[s1 * SS + HD] : -INFINITY;
    const float l0 = s0 < ns ? pp[s0 * SS + HD + 1] : 0.f, l1 = s1 < ns ? pp[s1 * SS + HD + 1] : 0.f;
    const float M = detail::wmax(fmaxf(m0, m1));
    const float e0 = s0 < ns ? expf(m0 - M) : 0.f, e1 = s1 < ns ? expf(m1 - M) : 0.f;
    const float L = detail::wsum(l0 * e0 + l1 * e1);
    wts[s0] = e0;
    wts[s1] = e1;
    if (tid == 0) sL = L;
  }
  __syncthreads();
  float acc = 0.f;
#pragma unroll 4
  for (int s = 0; s < ns; s++) acc = fmaf(pp[s * SS + tid], wts[s], acc);
  o16[oi] = __float2half(acc / sL / (1.f + expf(-gt)));
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side launch helpers (graph-capturable: no syncs, grids independent of pos).
struct IndexerBufs {
  float* iqn;        // [R][4][128]
  float* ik_ring;    // per layer [IK_RING][128]
  __half* kblk;      // per layer [blk_ld][128]
  float* scores;     // [R][blk_ld]
  int blk_ld;        // >= MAX_POS/4, multiple of SCORE_CHUNK
  int* tok_cnt;      // [R]
  int* tok_idx;      // [R][tok_ld]
  int tok_ld;        // >= TOK_MAX
  size_t ik_sl = 0, kblk_sl = 0;   // per-slot strides of ik_ring / kblk (the row's slot picks its state)
  const int* ctl = nullptr;        // decode / verify: rows of several sequences (segments of the ctl block)
  bool mrope = false;              // pos carries 3D rope offsets (kernels/seq.cuh row_rope)
};

inline void launch_qsa_indexer(cudaStream_t st, int R, const float* iq, int iq_ld, const float* q_ln, const float* k_ln,
                               const int* pos, const float* inv_freq, float eps, const IndexerBufs& b,
                               const int* pend = nullptr) {
  if (R < 1 || R > MAX_ROWS || b.blk_ld % SCORE_CHUNK || b.tok_ld < TOK_MAX) {
    std::fprintf(stderr, "launch_qsa_indexer: bad shape (R=%d blk_ld=%d tok_ld=%d)\n", R, b.blk_ld, b.tok_ld);
    std::abort();
  }
  idx_prep<<<dim3(IH + 1, R), ID, 0, st>>>(iq, iq_ld, q_ln, pos, inv_freq, eps, b.iqn, b.ik_ring, b.ik_sl, pend, b.mrope);
  idx_pool<<<R, ID, 0, st>>>(b.ik_ring, b.ik_sl, k_ln, pos, inv_freq, eps, b.kblk, b.kblk_sl, b.mrope);
  idx_score<<<dim3(b.blk_ld / SCORE_CHUNK, b.ctl ? R : 1), 256, 0, st>>>(b.iqn, b.kblk, b.kblk_sl, pos, R, b.scores,
                                                                         b.blk_ld, b.ctl);
  idx_topk<<<R, TOPK_THREADS, 0, st>>>(b.scores, b.blk_ld, pos, b.tok_cnt, b.tok_idx, b.tok_ld);
}

// nh: q heads owned by this rank (NH for tp = 1, NH/2 for tp = 2); kv heads = nh / gqa
inline void launch_qsa_sparse_attn(cudaStream_t st, int R, const float* q, const float* gate, const __half* kc,
                                   const __half* vc, size_t kv_sl, const int* pos, const int* tok_cnt, const int* tok_idx,
                                   int tok_ld, float* part, __half* o16, int nh = NH, int gqa = GQA) {
  if (gqa == 8)
    attn_sparse_part<8><<<dim3(R, ATT_NSPLIT, nh / 8), 256, att_smem<8>(), st>>>(q, kc, vc, kv_sl, pos, tok_cnt, tok_idx, tok_ld,
                                                                                  part, nh);
  else
    attn_sparse_part<12><<<dim3(R, ATT_NSPLIT, nh / 12), 256, att_smem<12>(), st>>>(q, kc, vc, kv_sl, pos, tok_cnt, tok_idx, tok_ld,
                                                                                    part, nh);
  attn_sparse_combine<<<dim3(nh, R), 256, 0, st>>>(part, gate, tok_cnt, o16, nh);
}

}  // namespace ve::qsa
