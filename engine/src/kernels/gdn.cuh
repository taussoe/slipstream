#pragma once
// Gated DeltaNet recurrence for decode / speculative verify, with *lazy commit*.
//
// Per V-head h the state S_h is a 128x128 fp32 matrix indexed [k_dim][v_dim] (research/08 §3.5):
//     S <- exp(g) * S ;  mem = S^T k ;  d = (v - mem) * beta ;  S <- S + k (x) d ;  o = S^T q
//
// Lazy commit (slipstream design): a verify round of R tokens never writes S. It reads S, first applies
// the P "pending" updates (the tokens accepted in the previous round, whose k/v/g/beta were kept),
// writes S back once, then runs the R new tokens on a register-resident copy and emits their outputs.
// After acceptance the caller marks the first n of these R tokens as the next round's pending set.
// Cost per round: one read + one write of the state, independent of R and n.
//
// Thread layout: GDN_SPLIT blocks per V-head, see gdn_lazy_commit_body.
#include <cstdint>

#include "kernels/seq.cuh"

namespace ve {

struct GdnToken {        // per token, per layer (device pointers, fp32)
  const float* q;        // [n_qk_heads][128], already L2-normalised and scaled by 128^-0.5
  const float* k;        // [n_qk_heads][128], L2-normalised
  const float* v;        // [n_v_heads][128]
  const float* g;        // [n_v_heads] log-decay (<= 0)
  const float* beta;     // [n_v_heads]
};

constexpr int GDN_D = 128;
constexpr int GDN_THREADS = 256;
constexpr int GDN_SPLIT = 4;               // blocks per V-head (each owns 32 of the 128 v columns)
constexpr int GDN_COLS = GDN_D / GDN_SPLIT;
constexpr int GDN_TT = 16;                 // tokens staged per shared-memory tile

// Thread layout (per block: V-head h, v columns c0 .. c0+31): warp w, lane l -> column c0 + w*4 + (l & 3), k rows
// kg*16 .. kg*16+15 with kg = l >> 2. The 8 threads of a column are lanes {l & 3 + 4*kg}: their partial sums
// (S^T k, S^T q) are combined with xor-shuffles over offsets 4, 8, 16 (bit-identical in all 8 lanes), so the token
// loop needs no block barriers; k/q/v/g/beta of GDN_TT tokens are staged per tile. The v columns of S are
// independent under the delta rule, which is what makes the split exact.
__device__ __forceinline__ void gdn_lazy_commit_body(float* __restrict__ S, const GdnToken* __restrict__ pending, int P,
                                                     const GdnToken* __restrict__ fresh, int R, int n_v_heads, int qk_group,
                                                     float* __restrict__ out, int h, bool commit_fresh = false) {
  constexpr int KP = 17;   // padded stride of a 16-row k/q group in smem (conflict-free broadcast reads)
  __shared__ float kq[GDN_TT][2][8 * KP];
  __shared__ float vv[GDN_TT][GDN_COLS];
  __shared__ float gb[GDN_TT][2];
  __shared__ float st[GDN_D][GDN_COLS + 1];   // state tile staging (coalesced global load / store)
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, kg = l >> 2;
  const int cl = w * 4 + (l & 3), c0 = blockIdx.y * GDN_COLS, hk = h / qk_group;
  float* Sh = S + (size_t)h * GDN_D * GDN_D;

  for (int i = tid; i < GDN_D * GDN_COLS; i += GDN_THREADS) st[i / GDN_COLS][i % GDN_COLS] = Sh[(size_t)(i / GDN_COLS) * GDN_D + c0 + i % GDN_COLS];
  __syncthreads();
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; i++) s[i] = st[kg * 16 + i][cl];

  const int T = P + R;
  for (int t0 = 0; t0 < T; t0 += GDN_TT) {
    const int tn = min(GDN_TT, T - t0);
    __syncthreads();   // previous tile fully consumed
    for (int i = tid; i < tn * 2 * GDN_D; i += GDN_THREADS) {
      const int tt = i / (2 * GDN_D), e = i % (2 * GDN_D), which = e / GDN_D, kk = e % GDN_D;
      const int t = t0 + tt;
      const GdnToken tk = t < P ? pending[t] : fresh[t - P];
      kq[tt][which][(kk >> 4) * KP + (kk & 15)] = (which ? tk.q : tk.k)[hk * GDN_D + kk];
    }
    for (int i = tid; i < tn * GDN_COLS; i += GDN_THREADS) {
      const int tt = i / GDN_COLS, t = t0 + tt;
      const GdnToken tk = t < P ? pending[t] : fresh[t - P];
      vv[tt][i % GDN_COLS] = tk.v[h * GDN_D + c0 + i % GDN_COLS];
    }
    if (tid < tn) {
      const int t = t0 + tid;
      const GdnToken tk = t < P ? pending[t] : fresh[t - P];
      gb[tid][0] = __expf(tk.g[h]); gb[tid][1] = tk.beta[h];
    }
    __syncthreads();
    for (int tt = 0; tt < tn; tt++) {
      const int t = t0 + tt;
      const float decay = gb[tt][0], beta = gb[tt][1];
      const float* kk = &kq[tt][0][kg * KP];
      const float* qq = &kq[tt][1][kg * KP];
      float mem = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) { s[i] *= decay; mem = fmaf(s[i], kk[i], mem); }
      mem += __shfl_xor_sync(0xffffffffu, mem, 4);
      mem += __shfl_xor_sync(0xffffffffu, mem, 8);
      mem += __shfl_xor_sync(0xffffffffu, mem, 16);
      const float d = (vv[tt][cl] - mem) * beta;
      float o = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) { s[i] = fmaf(kk[i], d, s[i]); o = fmaf(s[i], qq[i], o); }
      if (t == P - 1 || (commit_fresh && t == T - 1)) {   // commit once: after pending (or after all, prefill)
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) st[kg * 16 + i][cl] = s[i];
      }
      if (t >= P) {
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        if (kg == 0) out[((size_t)(t - P) * n_v_heads + h) * GDN_D + c0 + cl] = o;
      }
    }
    if (P >= t0 + 1 && P <= t0 + tn) {   // the commit happened in this tile: write the staged state back
      __syncthreads();
      for (int i = tid; i < GDN_D * GDN_COLS; i += GDN_THREADS) Sh[(size_t)(i / GDN_COLS) * GDN_D + c0 + i % GDN_COLS] = st[i / GDN_COLS][i % GDN_COLS];
    }
  }
  if (commit_fresh && T > 0 && P != T) {   // prefill: final state (unless it already was written with the pending commit)
    __syncthreads();
    for (int i = tid; i < GDN_D * GDN_COLS; i += GDN_THREADS) Sh[(size_t)(i / GDN_COLS) * GDN_D + c0 + i % GDN_COLS] = st[i / GDN_COLS][i % GDN_COLS];
  }
}

// pending: P tokens to commit first; fresh: R new tokens (outputs emitted); out: [R][n_v_heads][128]
// qk_group: V-head h uses QK-head h / qk_group (3 for Qwen3.8-Flash-Next). grid (n_v_heads, GDN_SPLIT)
static __global__ void __launch_bounds__(GDN_THREADS) gdn_lazy_commit(float* __restrict__ S, const GdnToken* __restrict__ pending,
                                                              int P, const GdnToken* __restrict__ fresh, int R,
                                                              int n_v_heads, int qk_group,
                                                              float* __restrict__ out) {
  gdn_lazy_commit_body(S, pending, P, fresh, R, n_v_heads, qk_group, out, blockIdx.x);
}

// Graph-friendly decode / verify variant, one segment (sequence) per blockIdx.z: its slot, pending rows, buffer and
// rows come from the ctl block (seq.cuh). S: slot-0 state (slot stride S_sl); tables: slot-0 [2 buffers][max_r]
// GdnToken (slot stride tables_sl); pending rows are in the other buffer. grid (n_v_heads, GDN_SPLIT, >= segments)
static __global__ void __launch_bounds__(GDN_THREADS) gdn_lazy_commit_ctl(float* __restrict__ S, size_t S_sl,
                                                                  const GdnToken* __restrict__ tables, size_t tables_sl,
                                                                  int max_r, const int* __restrict__ ctl,
                                                                  int n_v_heads, int qk_group, float* __restrict__ out) {
  const int sg = blockIdx.z;
  if (sg >= ctl[CTL_NSEG]) return;
  const int first = ctl[CTL_SFIRST + sg], R = ctl[CTL_SLEN + sg], slot = ctl[CTL_SSLOT + sg];
  const int P = ctl[CTL_SP + sg], cur = ctl[CTL_SBUF + sg];
  const GdnToken* tb = tables + slot * tables_sl;
  gdn_lazy_commit_body(S + slot * S_sl, tb + (cur ^ 1) * max_r, P, tb + cur * max_r, R, n_v_heads, qk_group,
                       out + (size_t)first * n_v_heads * GDN_D, blockIdx.x);
}

// Prefill variant: fresh rows come from a separate table and are all accepted, so the state is written once
// after the last row and nothing stays pending (the caller sets pending = 0 for the next step).
// pend/pos (optional): padded prefill -- only the real rows (positions < *pend) are run and committed.
// One sequence (the slot of row 0). S / tables: slot-0 bases with slot strides as above.
static __global__ void __launch_bounds__(GDN_THREADS) gdn_commit_all_ctl(float* __restrict__ S, size_t S_sl,
                                                                 const GdnToken* __restrict__ tables, size_t tables_sl,
                                                                 int max_r, const int* __restrict__ ctl,
                                                                 const GdnToken* __restrict__ fresh, int R, int n_v_heads,
                                                                 int qk_group, float* __restrict__ out,
                                                                 const int* __restrict__ pend, const int* __restrict__ pos) {
  const int P = ctl[0], cur = ctl[1], slot = row_slot(pos, 0);
  R = min(R, max(0, *pend - pos[0]));
  const GdnToken* tb = tables + slot * tables_sl;
  gdn_lazy_commit_body(S + slot * S_sl, tb + (cur ^ 1) * max_r, P, fresh, R, n_v_heads, qk_group, out, blockIdx.x, true);
}

}  // namespace ve
