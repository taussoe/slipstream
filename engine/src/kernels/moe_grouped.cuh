#pragma once
// Grouped MoE for large row counts (prefill chunks, up to 64 rows): every expert computes only the rows
// routed to it. Work items are (row, rank) "pairs" with the fixed index pair = r * (K+1) + k, where
// k = 0..K-1 are the row's routed experts in rank order and k = K is the shared expert. Pairs are grouped
// by expert (stable: ascending pair index), each group gathers its rows into shared memory, and the final
// per-row reduction sums the row's K+1 pair outputs in rank order. Per-pair results do not depend on how
// the pairs are grouped (mma columns are independent), so outputs are identical to the decode path.
#include <cstdint>
#include <cuda_fp16.h>

#include "kernels/fp4_gemm.cuh"
#include "kernels/ops.cuh"

namespace ve::moe {

constexpr int GROUP_NT = 8;            // up to 64 rows per expert group per launch
constexpr int MAX_ROWS = GROUP_NT * 8;

// ---- decode path: expert union over R <= 8 rows from the pair arrays: first-seen order over (row, rank), shared
// expert as the last slot, row_slot[r][k] in rank order. Executed by one warp.
constexpr int UNION_MAX = 32 * 9;   // pairs of a decode step: R <= 32 rows x (top-8 + shared); also bounds the union
__device__ __forceinline__ void build_union_warp(const int* __restrict__ pair_expert, const float* __restrict__ pair_w,
                                                 int R, int K, int* __restrict__ n_slots, int* __restrict__ slot_expert,
                                                 float* __restrict__ slot_w, int* __restrict__ row_slot, int* uid, int* nu) {
  const int K1 = K + 1, lane = threadIdx.x & 31;
  __shared__ int pe[UNION_MAX];   // pair ids staged by the whole warp: the serial dedupe below then reads smem only
  for (int i = lane; i < R * K1; i += 32) pe[i] = pair_expert[i];
  __syncwarp();
  if (lane == 0) {
    int n = 0;
    for (int r = 0; r < R; r++)
      for (int k = 0; k < K; k++) {
        const int e = pe[r * K1 + k];
        if (e < 0) continue;
        bool seen = false;
        for (int i = 0; i < n; i++) seen |= uid[i] == e;
        if (!seen) uid[n++] = e;
      }
    uid[n] = pe[K];   // shared expert id
    *nu = n;
    *n_slots = n + 1;
  }
  __syncwarp();
  const int n = *nu;
  for (int i = lane; i <= n; i += 32) slot_expert[i] = uid[i];
  for (int i = lane; i < (n + 1) * R; i += 32) {
    const int slot = i / R, r = i % R;
    float w = 0.f;
    if (slot == n) w = pair_w[r * K1 + K];
    else
      for (int k = 0; k < K; k++) if (pe[r * K1 + k] == uid[slot]) w = pair_w[r * K1 + k];
    slot_w[i] = w;
  }
  for (int i = lane; i < R * K1; i += 32) {
    const int r = i / K1, k = i % K1;
    int slot = n;
    if (k < K) {
      const int e = pe[r * K1 + k];
      if (e < 0) slot = -1;
      else
        for (int u = 0; u < n; u++) if (uid[u] == e) slot = u;
    }
    row_slot[i] = slot;
  }
}

// ---- per-row router: softmax over E, top-K (ties -> lower id), renormalise. Writes pair ids / weights
// [R][K+1]; the last entry is the shared expert (id = shared_id, weight = sigmoid(shared logit)).
// Top-K by rank counting: element i's rank = #{j : p_j > p_i or (p_j == p_i and j < i)} (one pass over shared
// memory per thread, no sequential selection rounds). union_cnt != nullptr (decode, R <= 8): the last block to
// finish also builds the expert union (build_union_warp). grid R, block 512 (E == 512)
static __global__ void route_rows(const float* __restrict__ logits, const float* __restrict__ shared_logit, int E, int K,
                           int shared_id, int* __restrict__ pair_expert, float* __restrict__ pair_w,
                           unsigned* __restrict__ union_cnt = nullptr, int* __restrict__ n_slots = nullptr,
                           int* __restrict__ slot_expert = nullptr, float* __restrict__ slot_w = nullptr,
                           int* __restrict__ row_slot = nullptr, float topk_thresh = 0.f) {
  __shared__ float p[512];
  __shared__ float red[32];
  __shared__ int wbi[16][16];   // per-warp top-K ids (values in p[warp * 16 + k])
  __shared__ int picked[16];
  __shared__ float pw[16];
  __shared__ int uid[96];
  __shared__ int nu;
  __shared__ bool last;
  const int r = blockIdx.x, tid = threadIdx.x;
  const float v = tid < E ? logits[(size_t)r * E + tid] : -INFINITY;
  float m = ops::warp_max(v);
  if ((tid & 31) == 0) red[tid >> 5] = m;
  __syncthreads();
  m = -INFINITY;
  for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, red[i]);
  const float e = tid < E ? __expf(v - m) : 0.f;
  const float z = ops::block_sum(e, red);
  // top-K in two levels, ordered by (value desc, id asc): each warp extracts its own top-K with shuffle argmax
  // rounds (no block barriers), then warp 0 merges the 16 x K candidates the same way.
  const int lane = tid & 31, wid = tid >> 5;
  auto better = [](float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); };
  {
    float cv = tid < E ? e / z : -INFINITY; int ci = tid;
    for (int k = 0; k < K; k++) {
      float bv = cv; int bi = ci;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) p[wid * 16 + k] = bv;
      if (ci == bi) cv = -INFINITY;   // the winner leaves this warp's pool
      if (lane == k) wbi[wid][k] = bi;
    }
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5, nc = nw * K;
    float lv[16]; int li[16];   // candidates c = lane + 32 * j
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int c = lane + 32 * j;
      lv[j] = c < nc ? p[(c / K) * 16 + c % K] : -INFINITY;
      li[j] = c < nc ? wbi[c / K][c % K] : 0x7fffffff;
    }
    for (int k = 0; k < K; k++) {
      float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < 16; j++) if (better(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) if (li[j] == bi) lv[j] = -INFINITY;
      if (lane == 0) { picked[k] = bi; pw[k] = bv; }
    }
  }
  __syncthreads();
  if (tid == 0) {
    if (topk_thresh > 0.f) {
      const float cut = topk_thresh * pw[0];
      for (int k = 1; k < K; k++) {
        if (pw[k] < cut) { picked[k] = -1; pw[k] = 0.f; }
      }
    }
    float s = 0.f;
    for (int k = 0; k < K; k++) s += pw[k];
    const float inv = s > 0.f ? 1.f / s : 0.f;
    for (int k = 0; k < K; k++) { pair_expert[r * (K + 1) + k] = picked[k]; pair_w[r * (K + 1) + k] = pw[k] * inv; }
    pair_expert[r * (K + 1) + K] = shared_id;
    pair_w[r * (K + 1) + K] = ops::sigmoidf(shared_logit[r]);
    if (union_cnt) {
      __threadfence();
      last = atomicAdd(union_cnt, 1u) == gridDim.x - 1;
    }
  }
  if (!union_cnt) return;
  __syncthreads();
  if (!last) return;
  if (tid < 32) {
    if (tid == 0) *union_cnt = 0;
    build_union_warp(pair_expert, pair_w, gridDim.x, K, n_slots, slot_expert, slot_w, row_slot, uid, &nu);
  }
}

// ---- standalone union (kept for tests / R > 8 debugging). One warp.
static __global__ void build_union(const int* __restrict__ pair_expert, const float* __restrict__ pair_w, int R, int K,
                            int* __restrict__ n_slots, int* __restrict__ slot_expert, float* __restrict__ slot_w,
                            int* __restrict__ row_slot) {
  __shared__ int uid[96];
  __shared__ int nu;
  build_union_warp(pair_expert, pair_w, R, K, n_slots, slot_expert, slot_w, row_slot, uid, &nu);
}

// ---- grouping of pairs by expert. Order inside a group is irrelevant for the results (every pair's output is
// written to its own row and mma columns are independent), so placement uses atomics; group boundaries come
// from an exclusive scan over the experts. Groups are split into chunks of <= MAX_ROWS pairs.
// Outputs: n_groups, group_expert[g], group_off[g], group_cnt[g], pair_list[]. One block of 1024 threads.
static __global__ void build_groups(const int* __restrict__ pair_expert, int npairs, int n_experts_total,
                             int* __restrict__ n_groups, int* __restrict__ group_expert, int* __restrict__ group_off,
                             int* __restrict__ group_cnt, int* __restrict__ pair_list, int max_rows = MAX_ROWS,
                             int small_id = -1) {   // groups of <= max_rows pairs (expert small_id: <= MAX_ROWS)
  __shared__ int cnt[1024], off[1024], gbase[1024], cursor[1024];
  const int tid = threadIdx.x;
  for (int i = tid; i < 1024; i += blockDim.x) { cnt[i] = 0; cursor[i] = 0; }
  __syncthreads();
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int e = pair_expert[i];
    if (e >= 0) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {   // 513 experts: a serial scan is cheaper than a block scan here
    int o = 0, g = 0;
    for (int e = 0; e < n_experts_total; e++) {
      off[e] = o; gbase[e] = g;
      const int mr = e == small_id ? MAX_ROWS : max_rows;
      o += cnt[e]; g += (cnt[e] + mr - 1) / mr;
    }
    *n_groups = g;
  }
  __syncthreads();
  for (int e = tid; e < n_experts_total; e += blockDim.x)
    for (int c = 0, g = gbase[e], mr = e == small_id ? MAX_ROWS : max_rows; c < cnt[e]; c += mr, g++) {
      group_expert[g] = e; group_off[g] = off[e] + c; group_cnt[g] = min(mr, cnt[e] - c);
    }
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int e = pair_expert[i];
    if (e >= 0) pair_list[off[e] + atomicAdd(&cursor[e], 1)] = i;
  }
}

// ---- grouped gate_up + SwiGLU: hpair[pair][j] (f16, [npairs][inter]). x rows: pair -> row = pair / (K+1).
// grid (2*inter/16, max_groups), block FP4_THREADS
static __global__ void __launch_bounds__(FP4_THREADS) grouped_gate_up(const Fp4Matrix* __restrict__ experts,
                                                               const int* __restrict__ n_groups,
                                                               const int* __restrict__ group_expert,
                                                               const int* __restrict__ group_off,
                                                               const int* __restrict__ group_cnt,
                                                               const int* __restrict__ pair_list, int K1,
                                                               const __half* __restrict__ x, int ldx,
                                                               __half* __restrict__ hpair, int inter,
                                                               float limit = INFINITY) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  using C = fp4::Cfg<MAX_ROWS>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + C::xs_bytes());
  __shared__ int rows[MAX_ROWS], pairs[MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) { pairs[i] = pair_list[off + i]; rows[i] = pairs[i] / K1; }
  __syncthreads();
  const Fp4Matrix W = experts[group_expert[grp]];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, mt = blockIdx.x;
  float acc[GROUP_NT][4];
  fp4::accumulate_gather<GROUP_NT, FP4_KSPLIT>(W, x, ldx, rows, cnt, mt, threadIdx.x >> 5, xs, acc);
  fp4::reduce_splitk<MAX_ROWS, FP4_KSPLIT>(acc, red);
  if (threadIdx.x >= 32) return;
  const int j = mt * 8 + g;
#pragma unroll
  for (int n = 0; n < GROUP_NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    const float g0 = fminf(acc[n][0] * W.scale2, limit), u0 = fminf(fmaxf(acc[n][2] * W.scale2, -limit), limit);
    const float g1 = fminf(acc[n][1] * W.scale2, limit), u1 = fminf(fmaxf(acc[n][3] * W.scale2, -limit), limit);
    if (c0 < cnt) hpair[(size_t)pairs[c0] * inter + j] = __float2half(g0 / (1.f + __expf(-g0)) * u0);
    if (c1 < cnt) hpair[(size_t)pairs[c1] * inter + j] = __float2half(g1 / (1.f + __expf(-g1)) * u1);
  }
}

// ---- grouped down: ypair[pair][n] = w[pair] * (down_n . hpair[pair]). grid (D/16, max_groups)
static __global__ void __launch_bounds__(FP4_THREADS) grouped_down(const Fp4Matrix* __restrict__ experts,
                                                            const int* __restrict__ n_groups,
                                                            const int* __restrict__ group_expert,
                                                            const int* __restrict__ group_off,
                                                            const int* __restrict__ group_cnt,
                                                            const int* __restrict__ pair_list,
                                                            const __half* __restrict__ hpair, int inter,
                                                            const float* __restrict__ pair_w, float* __restrict__ ypair) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups) return;
  using C = fp4::Cfg<MAX_ROWS>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + C::xs_bytes());
  __shared__ int pairs[MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) pairs[i] = pair_list[off + i];
  __syncthreads();
  const Fp4Matrix W = experts[group_expert[grp]];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, mt = blockIdx.x;
  float acc[GROUP_NT][4];
  fp4::accumulate_gather<GROUP_NT, FP4_KSPLIT>(W, hpair, inter, pairs, cnt, mt, threadIdx.x >> 5, xs, acc);
  fp4::reduce_splitk<MAX_ROWS, FP4_KSPLIT>(acc, red);
  if (threadIdx.x >= 32) return;
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < GROUP_NT; n++) {
    const int c0 = n * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) { const int pr = pairs[c0]; const float s = pair_w[pr] * W.scale2;
                    ypair[(size_t)pr * W.n + r0] = acc[n][0] * s; ypair[(size_t)pr * W.n + r1] = acc[n][2] * s; }
    if (c1 < cnt) { const int pr = pairs[c1]; const float s = pair_w[pr] * W.scale2;
                    ypair[(size_t)pr * W.n + r0] = acc[n][1] * s; ypair[(size_t)pr * W.n + r1] = acc[n][3] * s; }
  }
}

// ---- decode-sized grouped MoE (batched decode steps of several sequences: few rows per expert). One block per
// (m16 tile, expert group): the group's pairs in chunks of 8 with the direct native-FP4 path (4 warps split K, each
// lane reading its pair's activation row) -- the arithmetic of fp4_moe_gate_up / fp4_moe_down and of
// grouped_*_wide<true>, so rows are bit-identical to the other decode / prefill paths.
// GATE_UP: x = activations [rows][ldx] (row = pair / K1) -> hpair; else x = hpair (row = pair) -> ypair (fp32, * pair_w).
// grid (N/16, max_groups), block FP4_THREADS
template <bool GATE_UP, int NT>
__device__ __forceinline__ void grouped_dec_chunk(const Fp4Matrix& W, const int* __restrict__ pairs, int nr, int K1,
                                                  const __half* __restrict__ x, int ldx, __half* __restrict__ hpair, int inter,
                                                  const float* __restrict__ pair_w, float* __restrict__ ypair, int mt,
                                                  float* red) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, wk = threadIdx.x >> 5;
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int c = g + 8 * n;
    const int pr = pairs[c < nr ? c : 0];
    xr[n] = x + (size_t)(GATE_UP ? pr / K1 : pr) * ldx + 8 * t;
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
      if constexpr (GATE_UP) {   // interleaved gate/up rows: C rows g / g+8 = gate / up of output j
        const float gv = acc[n][h] * W.scale2, uv = acc[n][2 + h] * W.scale2;
        hpair[(size_t)p * inter + mt * 8 + g] = __float2half(gv / (1.f + __expf(-gv)) * uv);
      } else {
        const float sc = pair_w[p] * W.scale2;
        ypair[(size_t)p * W.n + mt * 16 + g] = acc[n][h] * sc;
        ypair[(size_t)p * W.n + mt * 16 + g + 8] = acc[n][2 + h] * sc;
      }
    }
  }
}

// ---- decode-sized grouped MoE (batched decode steps of several sequences: few rows per expert). One block per
// (m16 tile, expert group): the group's pairs in chunks of up to 32 (n8 tiles sharing each weight load) with the
// direct native-FP4 path (4 warps split K, each lane reading its pairs' activation rows) -- the arithmetic of
// fp4_moe_gate_up / fp4_moe_down and of grouped_*_wide<true>, so rows are bit-identical to the other paths.
// GATE_UP: x = activations [rows][ldx] (row = pair / K1) -> hpair; else x = hpair (row = pair) -> ypair (fp32, * pair_w).
// grid (N/16, max_groups), block FP4_THREADS
template <bool GATE_UP>
static __global__ void __launch_bounds__(FP4_THREADS) grouped_dec(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list, int K1,
    const __half* __restrict__ x, int ldx, __half* __restrict__ hpair, int inter, const float* __restrict__ pair_w,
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
    if (nr <= 8) grouped_dec_chunk<GATE_UP, 1>(W, pairs, nr, K1, x, ldx, hpair, inter, pair_w, ypair, mt, red);
    else if (nr <= 16) grouped_dec_chunk<GATE_UP, 2>(W, pairs, nr, K1, x, ldx, hpair, inter, pair_w, ypair, mt, red);
    else grouped_dec_chunk<GATE_UP, 4>(W, pairs, nr, K1, x, ldx, hpair, inter, pair_w, ypair, mt, red);
    __syncthreads();   // red is reused by the next chunk
  }
}

// ---- wide grouped variants (prefill): one block = 128 weight rows of one expert group, activations gathered
// once into shared memory. grid (ceil(N/128), max_groups), block WIDE_WARPS*32, smem WIDE_SMEM.
template <bool NV = false>
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) grouped_gate_up_wide(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list, int K1,
    const __half* __restrict__ x, int ldx, __half* __restrict__ hpair, int inter, int only_expert = -1,
    float limit = INFINITY,     // clamped SwiGLU (GLM): gate <= limit, |up| <= limit
    int raster = 0) {           // 1: grid (max_groups, tiles) -- the groups of one expert run together (L2 reuse)
  const int grp = raster ? blockIdx.x : blockIdx.y, tile = raster ? blockIdx.y : blockIdx.x;
  if (grp >= *n_groups || (only_expert >= 0 && group_expert[grp] != only_expert)) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  __shared__ int rows[MAX_ROWS], pairs[MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) { pairs[i] = pair_list[off + i]; rows[i] = pairs[i] / K1; }
  __syncthreads();
  const Fp4Matrix W = experts[group_expert[grp]];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warp = threadIdx.x >> 5;
  const int mt = tile * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  float acc[WIDE_NTW][4];
  fp4::accumulate_wide_grouped<FP4_KSPLIT, NV>(W, x, ldx, rows, cnt, mt, nt0, xs, acc);
  if (mt * 16 >= W.n) return;
  const int j = mt * 8 + g;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    const float g0 = fminf(acc[n][0] * W.scale2, limit), u0 = fminf(fmaxf(acc[n][2] * W.scale2, -limit), limit);
    const float g1 = fminf(acc[n][1] * W.scale2, limit), u1 = fminf(fmaxf(acc[n][3] * W.scale2, -limit), limit);
    if (c0 < cnt) hpair[(size_t)pairs[c0] * inter + j] = __float2half(g0 / (1.f + __expf(-g0)) * u0);
    if (c1 < cnt) hpair[(size_t)pairs[c1] * inter + j] = __float2half(g1 / (1.f + __expf(-g1)) * u1);
  }
}

template <bool NV = false>
static __global__ void __launch_bounds__(WIDE_WARPS * 32, 1) grouped_down_wide(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const __half* __restrict__ hpair, int inter, const float* __restrict__ pair_w, float* __restrict__ ypair,
    int only_expert = -1, __half* __restrict__ ypair_h = nullptr, int raster = 0) {
  const int grp = raster ? blockIdx.x : blockIdx.y, tile = raster ? blockIdx.y : blockIdx.x;
  if (grp >= *n_groups || (only_expert >= 0 && group_expert[grp] != only_expert)) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* xs = reinterpret_cast<__half*>(smem_raw);
  __shared__ int pairs[MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) pairs[i] = pair_list[off + i];
  __syncthreads();
  const Fp4Matrix W = experts[group_expert[grp]];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warp = threadIdx.x >> 5;
  const int mt = tile * WIDE_MT + warp / WIDE_CSPLIT, nt0 = (warp % WIDE_CSPLIT) * WIDE_NTW;
  float acc[WIDE_NTW][4];
  fp4::accumulate_wide_grouped<FP4_KSPLIT, NV>(W, hpair, inter, pairs, cnt, mt, nt0, xs, acc);
  if (mt * 16 >= W.n) return;
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < WIDE_NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    if (c0 < cnt) { const int pr = pairs[c0]; const float s = pair_w[pr] * W.scale2;
                    if (ypair_h) { ypair_h[(size_t)pr * W.n + r0] = __float2half(acc[n][0] * s); ypair_h[(size_t)pr * W.n + r1] = __float2half(acc[n][2] * s); }
                    else { ypair[(size_t)pr * W.n + r0] = acc[n][0] * s; ypair[(size_t)pr * W.n + r1] = acc[n][2] * s; } }
    if (c1 < cnt) { const int pr = pairs[c1]; const float s = pair_w[pr] * W.scale2;
                    if (ypair_h) { ypair_h[(size_t)pr * W.n + r0] = __float2half(acc[n][1] * s); ypair_h[(size_t)pr * W.n + r1] = __float2half(acc[n][3] * s); }
                    else { ypair[(size_t)pr * W.n + r0] = acc[n][1] * s; ypair[(size_t)pr * W.n + r1] = acc[n][3] * s; } }
  }
}

// ---- same with f16 pair outputs (fast prefill), fp32 sums in rank order. grid (D/256, R)
static __global__ void reduce_pairs_h(const __half* __restrict__ ypair, int K1, int Dm, float* __restrict__ y,
                                      const int* __restrict__ pair_expert = nullptr) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= Dm) return;
  float acc = 0.f;
  for (int k = 0; k < K1; k++) {
    if (pair_expert && pair_expert[r * K1 + k] < 0) continue;
    acc += __half2float(ypair[((size_t)r * K1 + k) * Dm + d]);
  }
  y[(size_t)r * Dm + d] = acc;
}

// ---- per-row reduction in rank order: y[r][d] = sum_k ypair[r*K1 + k][d]. grid (D/256, R)
static __global__ void reduce_pairs(const float* __restrict__ ypair, int K1, int Dm, float* __restrict__ y,
                                    const int* __restrict__ pair_expert = nullptr) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= Dm) return;
  float acc = 0.f;
  for (int k = 0; k < K1; k++) {
    if (pair_expert && pair_expert[r * K1 + k] < 0) continue;
    acc += ypair[((size_t)r * K1 + k) * Dm + d];
  }
  y[(size_t)r * Dm + d] = acc;
}

}  // namespace ve::moe
