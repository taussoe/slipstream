#pragma once
// Kimi Delta Attention recurrence (GLM-5.3-Flash, research/10 §5.5) for decode / verify and prefill, with lazy commit.
//
// Same structure as kernels/gdn.cuh, but the decay is per KEY channel instead of per head:
//     S <- diag(exp(g)) S ;  mem = S^T k ;  d = (v - mem) * beta ;  S <- S + k (x) d ;  o = S^T q
// with g [128] per head and token (S indexed [k_dim][v_dim]). q, k, v have the same head count (no GQA).
// Lazy commit: a step never writes S for its own rows; it first applies the P pending (accepted) rows of the previous
// step, writes S once, then runs its R fresh rows on the register copy. See gdn.cuh for the thread layout.
#include <cstdint>

#include "kernels/pdl.cuh"
#include "kernels/seq.cuh"

namespace ve {

struct KdaToken {        // per token, per layer (device pointers, fp32)
  const float* q;        // [H][128] L2-normalised, scaled by 128^-0.5
  const float* k;        // [H][128] L2-normalised
  const float* v;        // [H][128]
  const float* g;        // [H][128] log-decay per key channel (<= 0)
  const float* beta;     // [H]
};

constexpr int KDA_D = 128;
constexpr int KDA_THREADS = 256;
constexpr int KDA_SPLIT = 4;               // blocks per head (each owns 32 of the 128 v columns)
constexpr int KDA_COLS = KDA_D / KDA_SPLIT;
constexpr int KDA_TT = 8;                  // tokens staged per shared-memory tile
constexpr int KDA_KP = 16;   // key-group stride of the staged k / q / exp(g) (float4 slots swizzled: kda_sw)
constexpr size_t KDA_FLOATS = (size_t)KDA_TT * 3 * 8 * KDA_KP + KDA_TT * KDA_COLS + KDA_TT + KDA_D * (KDA_COLS + 1);
constexpr size_t KDA_COMMIT_SMEM =          // kqd, vv, bb, st, the next tile's tokens (kda_lazy_commit_body)
    (KDA_FLOATS * 4 + 15) / 16 * 16 + KDA_TT * sizeof(KdaToken);

__device__ __forceinline__ void kda_lazy_commit_body(float* __restrict__ S, const KdaToken* __restrict__ pending, int P,
                                                     const KdaToken* __restrict__ fresh, int R, int H,
                                                     float* __restrict__ out, int h, int cg, unsigned char* smem,
                                                     bool commit_fresh = false) {
  constexpr int KP = KDA_KP;   // smem: KDA_COMMIT_SMEM bytes (static in the kernels, the megakernel's dynamic buffer)
  // float4 slot i4 of key group g lives at slot g * 4 + (i4 ^ ((g >> 1) & 3)): the 8 groups' loads of one logical slot
  // hit 8 distinct 16-byte bank groups (no conflicts without padding)
  auto sw = [](int kk) { const int g = kk >> 4; return g * 16 + ((((kk >> 2) & 3) ^ ((g >> 1) & 3)) << 2) + (kk & 3); };
  float (*kqd)[3][8 * KP] = reinterpret_cast<float (*)[3][8 * KP]>(smem);   // k, q, exp(g) per key row group
  float (*vv)[KDA_COLS] = reinterpret_cast<float (*)[KDA_COLS]>(smem + KDA_TT * 3 * 8 * KP * 4);
  float* bb = reinterpret_cast<float*>(smem + (KDA_TT * 3 * 8 * KP + KDA_TT * KDA_COLS) * 4);
  float (*st)[KDA_COLS + 1] = reinterpret_cast<float (*)[KDA_COLS + 1]>(smem + (KDA_TT * 3 * 8 * KP + KDA_TT * KDA_COLS + KDA_TT) * 4);
  KdaToken* tks = reinterpret_cast<KdaToken*>(smem + (KDA_FLOATS * 4 + 15) / 16 * 16);   // the next tile's tokens
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, kg = l >> 2;
  const int cl = w * 4 + (l & 3), c0 = cg * KDA_COLS;   // column group (blockIdx.y; virtual in the megakernel)
  float* Sh = S + (size_t)h * KDA_D * KDA_D;

  for (int i = tid; i < KDA_D * KDA_COLS; i += KDA_THREADS) st[i / KDA_COLS][i % KDA_COLS] = Sh[(size_t)(i / KDA_COLS) * KDA_D + c0 + i % KDA_COLS];
  __syncthreads();
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; i++) s[i] = st[kg * 16 + i][cl];

  const int T = P + R;
  // staging, software-pipelined: the next tile's values are loaded into registers (all loads independent: its tokens
  // come from shared memory) while the current tile is computed; same values and order of use as a plain staging
  constexpr int NE = KDA_TT * 3 * KDA_D / KDA_THREADS, NV = (KDA_TT * KDA_COLS + KDA_THREADS - 1) / KDA_THREADS;
  float ev[NE], vr[NV], br = 0.f;
  auto fetch = [&](int t0) {   // tks holds tile t0's tokens
    const int tn = min(KDA_TT, T - t0);
#pragma unroll
    for (int j = 0; j < NE; j++) {
      const int i = tid + j * KDA_THREADS, tt = i / (3 * KDA_D), e = i % (3 * KDA_D), which = e / KDA_D, kk = e % KDA_D;
      if (tt < tn) ev[j] = (which == 0 ? tks[tt].k : which == 1 ? tks[tt].q : tks[tt].g)[(size_t)h * KDA_D + kk];
    }
#pragma unroll
    for (int j = 0; j < NV; j++) {
      const int i = tid + j * KDA_THREADS;
      if (i < tn * KDA_COLS) vr[j] = tks[i / KDA_COLS].v[h * KDA_D + c0 + i % KDA_COLS];
    }
    if (tid < tn) br = tks[tid].beta[h];
  };
  auto tokens = [&](int t0) {   // tile t0's tokens -> tks
    if (tid < min(KDA_TT, T - t0)) tks[tid] = t0 + tid < P ? pending[t0 + tid] : fresh[t0 + tid - P];
  };
  if (T > 0) {
    tokens(0);
    __syncthreads();
    fetch(0);
  }
  for (int t0 = 0; t0 < T; t0 += KDA_TT) {
    const int tn = min(KDA_TT, T - t0);
    __syncthreads();   // the previous tile's compute is done with kqd / vv / bb, and fetch with tks
#pragma unroll
    for (int j = 0; j < NE; j++) {
      const int i = tid + j * KDA_THREADS, tt = i / (3 * KDA_D), e = i % (3 * KDA_D), which = e / KDA_D, kk = e % KDA_D;
      if (tt < tn) kqd[tt][which][sw(kk)] = which == 2 ? __expf(ev[j]) : ev[j];
    }
#pragma unroll
    for (int j = 0; j < NV; j++) {
      const int i = tid + j * KDA_THREADS;
      if (i < tn * KDA_COLS) vv[i / KDA_COLS][i % KDA_COLS] = vr[j];
    }
    if (tid < tn) bb[tid] = br;
    if (t0 + KDA_TT < T) tokens(t0 + KDA_TT);
    __syncthreads();
    if (t0 + KDA_TT < T) fetch(t0 + KDA_TT);
    for (int tt = 0; tt < tn; tt++) {
      const int t = t0 + tt;
      float kk[16], qq[16], dd[16];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int o = sw(kg * 16 + 4 * i);
        *reinterpret_cast<float4*>(&kk[4 * i]) = *reinterpret_cast<const float4*>(&kqd[tt][0][o]);
        *reinterpret_cast<float4*>(&qq[4 * i]) = *reinterpret_cast<const float4*>(&kqd[tt][1][o]);
        *reinterpret_cast<float4*>(&dd[4 * i]) = *reinterpret_cast<const float4*>(&kqd[tt][2][o]);
      }
      float mem = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) { s[i] *= dd[i]; mem = fmaf(s[i], kk[i], mem); }
      mem += __shfl_xor_sync(0xffffffffu, mem, 4);
      mem += __shfl_xor_sync(0xffffffffu, mem, 8);
      mem += __shfl_xor_sync(0xffffffffu, mem, 16);
      const float d = (vv[tt][cl] - mem) * bb[tt];
      float o = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) { s[i] = fmaf(kk[i], d, s[i]); o = fmaf(s[i], qq[i], o); }
      if (t == P - 1 || (commit_fresh && t == T - 1)) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) st[kg * 16 + i][cl] = s[i];
      }
      if (t >= P) {
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        if (kg == 0) out[((size_t)(t - P) * H + h) * KDA_D + c0 + cl] = o;
      }
    }
    if (P >= t0 + 1 && P <= t0 + tn) {
      __syncthreads();
      for (int i = tid; i < KDA_D * KDA_COLS; i += KDA_THREADS) Sh[(size_t)(i / KDA_COLS) * KDA_D + c0 + i % KDA_COLS] = st[i / KDA_COLS][i % KDA_COLS];
    }
  }
  if (commit_fresh && T > 0 && P != T) {
    __syncthreads();
    for (int i = tid; i < KDA_D * KDA_COLS; i += KDA_THREADS) Sh[(size_t)(i / KDA_COLS) * KDA_D + c0 + i % KDA_COLS] = st[i / KDA_COLS][i % KDA_COLS];
  }
}

// Decode / verify, one segment per blockIdx.z (ctl block, seq.cuh). tables: slot-0 [2 buffers][max_r] KdaToken
// (slot stride tables_sl); pending rows are in the other buffer. out: [rows][H][128]. grid (H, KDA_SPLIT, >= segments)
__device__ __forceinline__ void kda_lazy_commit_ctl_body(const uint3 blockIdx, const dim3 gridDim, float* __restrict__ S, size_t S_sl,
                                                                  const KdaToken* __restrict__ tables, size_t tables_sl,
                                                                  int max_r, const int* __restrict__ ctl, int H,
                                                                  float* __restrict__ out, unsigned char* smem) {
  pdl_trigger(); pdl_wait();
  const int sg = blockIdx.z;
  if (sg >= ctl[CTL_NSEG]) return;
  const int first = ctl[CTL_SFIRST + sg], R = ctl[CTL_SLEN + sg], slot = ctl[CTL_SSLOT + sg];
  const int P = ctl[CTL_SP + sg], cur = ctl[CTL_SBUF + sg];
  const KdaToken* tb = tables + slot * tables_sl;
  kda_lazy_commit_body(S + slot * S_sl, tb + (cur ^ 1) * max_r, P, tb + cur * max_r, R, H, out + (size_t)first * H * KDA_D,
                       blockIdx.x, blockIdx.y, smem);
}
__global__ void __launch_bounds__(KDA_THREADS) kda_lazy_commit_ctl(float* __restrict__ S, size_t S_sl,
                                                                  const KdaToken* __restrict__ tables, size_t tables_sl,
                                                                  int max_r, const int* __restrict__ ctl, int H,
                                                                  float* __restrict__ out) {
  __shared__ __align__(16) unsigned char sm[KDA_COMMIT_SMEM];
  kda_lazy_commit_ctl_body(blockIdx, gridDim, S, S_sl, tables, tables_sl, max_r, ctl, H, out, sm);
}

// Prefill: the fresh rows (own table) are all accepted; the state is written after the last real row (< *pend).
// 3 blocks per SM: the 32 x 4 blocks run in one wave
__global__ void __launch_bounds__(KDA_THREADS) kda_commit_all_ctl(float* __restrict__ S, size_t S_sl,
                                                                 const KdaToken* __restrict__ tables, size_t tables_sl,
                                                                 int max_r, const int* __restrict__ ctl,
                                                                 const KdaToken* __restrict__ fresh, int R, int H,
                                                                 float* __restrict__ out, const int* __restrict__ pend,
                                                                 const int* __restrict__ pos) {
  pdl_trigger(); pdl_wait();
  const int P = ctl[0], cur = ctl[1], slot = row_slot(pos, 0);
  R = min(R, max(0, *pend - pos[0]));
  const KdaToken* tb = tables + slot * tables_sl;
  __shared__ __align__(16) unsigned char sm[KDA_COMMIT_SMEM];
  kda_lazy_commit_body(S + slot * S_sl, tb + (cur ^ 1) * max_r, P, fresh, R, H, out, blockIdx.x, blockIdx.y, sm, true);
}

}  // namespace ve
