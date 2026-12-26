#pragma once
// Qwen3.8-Flash-Next specific decode kernels (research/08 §3.4-3.6). Each verify row r has its own
// absolute position pos[r]; per-position state lives in rings / caches indexed by position, so rows
// that are later rejected are simply overwritten (no explicit rollback needed for conv states / KV).
#include <cstdint>
#include <cuda_fp16.h>

#include "kernels/ops.cuh"
#include "kernels/seq.cuh"

#include "comm/comm_dev.cuh"

namespace ve::q4 {

constexpr int S = 4;
constexpr int GDN_HD = 128;
constexpr int CONV_RING = 128;  // >= 3 + rows per step (all rows are stored before any row is read)
constexpr int QSA_HD = 256, ROPE = 64;
constexpr int PLE_RING = 128;   // >= 9 + rows per step

// Per-rank head counts (tensor parallel: each rank owns a contiguous half of the heads).
struct Q4Dims {
  int nk = 16, nv = 48;   // GDN qk heads / v heads on this rank (v head h uses qk head h / (nv / nk))
  int qh = 24, kvh = 2;   // QSA q heads / kv heads on this rank
  __host__ __device__ int conv() const { return (2 * nk + nv) * GDN_HD; }          // q|k|v channels
  __host__ __device__ int tok_floats() const { return 2 * nk * GDN_HD + nv * GDN_HD + 2 * nv; }
};

// ---- GDN prep. Inputs: qkv rows [R][conv] (stride qkv_ld), a/b [R][nv] (stride ab_ld) from the fused GEMM.
// Per row: causal conv (taps t-3..t) + silu, L2-norm of q/k heads (q also * 128^-0.5), beta = sigmoid(b),
// g = -exp(A_log) * softplus(a + dt_bias). out per row (fp32, stride tok_floats): q[nk*128] k[nk*128] v[nv*128] g[nv] beta[nv]
// grid (conv/128 chunks + 1, R); block 128
static __global__ void gdn_ring_store(Q4Dims dm, const float* __restrict__ qkv, int ld, float* __restrict__ ring,
                               const int* __restrict__ pos) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, C = dm.conv();
  if (c < C) ring[(size_t)(pos[r] % CONV_RING) * C + c] = qkv[(size_t)r * ld + c];
}

// The causal conv reads positions p-3..p: positions of this call come straight from the GEMM output qkv
// (row = pp - pos[0], stride qkv_ld), older ones from the ring. The ring is updated AFTER this kernel
// (gdn_ring_store), so a call may have more rows than the ring has slots.
// ring: the slot-0 ring; ring_sl: ring floats per slot (the row's slot picks its ring). o: this row's output
__device__ __forceinline__ void gdn_prep_body(Q4Dims dm, const float* __restrict__ ring, size_t ring_sl,
                                              const float* __restrict__ qkv, int qkv_ld, const int* __restrict__ pos,
                                              const float* __restrict__ conv_w, const float* __restrict__ a,
                                              const float* __restrict__ b, int ab_ld, const float* __restrict__ A_log,
                                              const float* __restrict__ dt_bias, float* __restrict__ o) {
  __shared__ float sh[32];
  const int r = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x, C = dm.conv();
  ring += (size_t)row_slot(pos, r) * ring_sl;
  const int p = pos[r];
  if (chunk == C / 128) {  // gates
    if (tid < dm.nv) {
      const float av = a[(size_t)r * ab_ld + tid] + dt_bias[tid];
      const float sp = av > 20.f ? av : log1pf(__expf(av));
      o[2 * dm.nk * GDN_HD + dm.nv * GDN_HD + tid] = -__expf(A_log[tid]) * sp;                       // g
      o[2 * dm.nk * GDN_HD + dm.nv * GDN_HD + dm.nv + tid] = ops::sigmoidf(b[(size_t)r * ab_ld + tid]);  // beta
    }
    return;
  }
  const int c = chunk * 128 + tid;
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {  // tap i <-> position p-3+i (positions < 0 are zero state)
    const int pp = p - 3 + i;
    if (pp < 0) continue;
    const int rr = tap_row(pos, r, pp);
    const float v = rr >= 0 ? qkv[(size_t)rr * qkv_ld + c] : ring[(size_t)(pp % CONV_RING) * C + c];
    acc += conv_w[c * 4 + i] * v;
  }
  const float u = ops::siluf(acc);
  if (c < 2 * dm.nk * GDN_HD) {  // q or k head: L2 normalise over the 128 channels of this chunk
    const float ss = ops::block_sum(u * u, sh);
    float v = u * rsqrtf(ss + 1e-6f);
    if (c < dm.nk * GDN_HD) v *= rsqrtf((float)GDN_HD);
    o[c] = v;
  } else {
    o[c] = u;
  }
}

static __global__ void gdn_prep(Q4Dims dm, const float* __restrict__ ring, size_t ring_sl, const float* __restrict__ qkv,
                         int qkv_ld, const int* __restrict__ pos, const float* __restrict__ conv_w,
                         const float* __restrict__ a, const float* __restrict__ b, int ab_ld, const float* __restrict__ A_log,
                         const float* __restrict__ dt_bias, float* __restrict__ out) {
  gdn_prep_body(dm, ring, ring_sl, qkv, qkv_ld, pos, conv_w, a, b, ab_ld, A_log, dt_bias,
                out + (size_t)blockIdx.y * dm.tok_floats());
}

// decode / verify: row r goes to its slot's lazy-commit buffer ctl[CTL_SLOTBUF + slot] of tok_base
// [slot][2][max_r][tok_floats] (slot stride tok_sl), at its index within its segment
static __global__ void gdn_prep_ctl(Q4Dims dm, const float* __restrict__ ring, size_t ring_sl, const float* __restrict__ qkv,
                             int qkv_ld, const int* __restrict__ pos, const float* __restrict__ conv_w,
                             const float* __restrict__ a, const float* __restrict__ b, int ab_ld,
                             const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ tok_base,
                             size_t tok_sl, int max_r, const int* __restrict__ ctl) {
  const int r = blockIdx.y, slot = row_slot(pos, r);
  gdn_prep_body(dm, ring, ring_sl, qkv, qkv_ld, pos, conv_w, a, b, ab_ld, A_log, dt_bias,
                tok_base + slot * tok_sl + ((size_t)ctl[CTL_SLOTBUF + slot] * max_r + (pos[r] - row_spos(pos, r))) * dm.tok_floats());
}

// ---- GDN output: per head gated RMSNorm (plain w) * sigmoid(z) (silu_gate: * silu(z), Qwen3.5's "swish" gate)
// -> f16 [R][nv*128]. grid (nv, R), block 128
static __global__ void gdn_out(Q4Dims dm, const float* __restrict__ core, const float* __restrict__ z, int z_ld,
                        const float* __restrict__ w, __half* __restrict__ out, float eps, bool silu_gate = false) {
  pdl_trigger();
  __shared__ float sh[32];
  const int h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const size_t idx = ((size_t)r * dm.nv + h) * GDN_HD + i;
  const float v = core[idx];
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / GDN_HD + eps);
  const float zv = z[(size_t)r * z_ld + h * GDN_HD + i];
  out[idx] = __float2half(v * inv * w[i] * (silu_gate ? ops::siluf(zv) : ops::sigmoidf(zv)));
}

// ---- RoPE (NeoX halves, first 64 dims) helper on a smem head vector ----
// inv_freq: 32-entry table computed on the host in double (as numpy/HF build it), shared with the indexer
// p: the rope position (t, h, w); frequency tid takes its MRoPE component (all equal for text)
__device__ __forceinline__ void rope64(float* x, int3 p, int tid, const float* __restrict__ inv_freq_tab) {
  if (tid < ROPE / 2) {
    const float inv_freq = inv_freq_tab[tid];
    float sn, cs;
    sincosf(mrope_pick(p, tid) * inv_freq, &sn, &cs);
    const float a = x[tid], b = x[tid + ROPE / 2];
    x[tid] = a * cs - b * sn;
    x[tid + ROPE / 2] = b * cs + a * sn;
  }
}

// ---- QSA prep: q (qh heads, RMSNorm(1+q_norm) + RoPE), gates, k (RMSNorm(1+k_norm) + RoPE), v.
// Appends k,v (f16) to the cache at pos[r] (layout [pos][kvh][256]). qg [R][qh*512], k/v [R][kvh*256].
// grid (qh + kvh, R), block 256. (Attention itself: kernels/qsa_sparse.cuh.)
static __global__ void qsa_prep(Q4Dims dm, const float* __restrict__ qg, const float* __restrict__ kp, const float* __restrict__ vp,
                         const float* __restrict__ q_norm, const float* __restrict__ k_norm, const int* __restrict__ pos,
                         const float* __restrict__ inv_freq, float eps, float* __restrict__ q_out, float* __restrict__ gate_out,
                         __half* __restrict__ kcache, __half* __restrict__ vcache, size_t kv_sl, bool mrope = false) {
  __shared__ float sh[32];
  __shared__ float x[QSA_HD];
  const int hb = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, p = pos[r];
  const bool is_q = hb < dm.qh;
  const float* src = is_q ? qg + (size_t)r * dm.qh * 2 * QSA_HD + hb * 2 * QSA_HD
                          : kp + ((size_t)r * dm.kvh + (hb - dm.qh)) * QSA_HD;
  const float v = src[tid];
  const float inv = rsqrtf(ops::block_sum(v * v, sh) / QSA_HD + eps);
  x[tid] = v * inv * (1.f + (is_q ? q_norm : k_norm)[tid]);
  __syncthreads();
  rope64(x, row_rope(pos, r, p, mrope), tid, inv_freq);
  __syncthreads();
  if (is_q) {
    q_out[((size_t)r * dm.qh + hb) * QSA_HD + tid] = x[tid];
    gate_out[((size_t)r * dm.qh + hb) * QSA_HD + tid] = src[QSA_HD + tid];
  } else {
    const int kv = hb - dm.qh;
    const size_t c = row_slot(pos, r) * kv_sl + ((size_t)p * dm.kvh + kv) * QSA_HD + tid;
    kcache[c] = __float2half(x[tid]);
    vcache[c] = __float2half(vp[((size_t)r * dm.kvh + kv) * QSA_HD + tid]);
  }
}

// ---- image rows of a prefill step: h[rows[i]][s][:] = img[i] in every stream (the vision tower's embeddings replace
// the image placeholder tokens'); *nimg rows are staged (0: none, the step is unchanged). grid R, block 256
static __global__ void inject_rows(const __nv_bfloat16* __restrict__ img, const int* __restrict__ rows, const int* __restrict__ nimg,
                            float* __restrict__ h, int D, int S) {
  if ((int)blockIdx.x >= *nimg) return;
  const int r = rows[blockIdx.x];
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __bfloat162float(img[(size_t)blockIdx.x * D + d]);
    for (int s = 0; s < S; s++) h[((size_t)r * S + s) * D + d] = v;
  }
}

// ---- MoE row reduction (ops::reduce_row_slots arithmetic) that also posts the result for the all-reduce
// (tensor parallel): y and the send slot get the same values. grid (D/256, R), block 256
static __global__ void reduce_row_slots_post(const float* __restrict__ partial, const int* __restrict__ row_slot,
                                      float* __restrict__ y, int R, int D, int K1, CommPost cp) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t seq;
  float* dst = comm_post_slot(cp, seq);
  if (d < D) {
    float acc = 0.f;
    for (int k = 0; k < K1; k++) {
      const int s = row_slot[r * K1 + k];
      if (s >= 0) acc += partial[((size_t)s * R + r) * D + d];
    }
    y[(size_t)r * D + d] = acc;
    dst[(size_t)r * D + d] = acc;
  }
  comm_post_end(cp, seq, (size_t)R * D * 4);
}

// ---- padded prefill (a chunk padded to an instantiated size; pend = position after the last real row):
// stores of persistent per-position state keep to the real rows. Real rows of the call: min(R, pend - pos[0]).
__device__ __forceinline__ int real_rows(const int* pend, const int* pos, int R) { return min(R, max(0, *pend - pos[0])); }

// conv ring: the last gridDim.y real rows (all of them if fewer). grid (conv/128, min(R, CONV_RING)), block 128
static __global__ void gdn_ring_store_tail(Q4Dims dm, const float* __restrict__ qkv, int ld, float* __restrict__ ring,
                                    size_t ring_sl, const int* __restrict__ pos, int R, const int* __restrict__ pend) {
  const int ne = real_rows(pend, pos, R), rr = ne - (int)gridDim.y + (int)blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x, C = dm.conv();
  if (rr < 0 || c >= C) return;
  ring[row_slot(pos, rr) * ring_sl + (size_t)(pos[rr] % CONV_RING) * C + c] = qkv[(size_t)rr * ld + c];
}

// PLE ring: same for the normalized n rows. grid (W/256, min(R, PLE_RING)), block 256
static __global__ void ple_ring_store_tail(const float* __restrict__ nbuf, float* __restrict__ ring, size_t ring_sl,
                                    const int* __restrict__ pos, int R, const int* __restrict__ pend, int W) {
  const int ne = real_rows(pend, pos, R), rr = ne - (int)gridDim.y + (int)blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (rr < 0 || c >= W) return;
  ring[row_slot(pos, rr) * ring_sl + (size_t)(pos[rr] % PLE_RING) * W + c] = nbuf[(size_t)rr * W + c];
}

// the last row of each segment of the step (ctl block), rows of segments >= nseg: row 0. grid MAX_SEG, block 256
static __global__ void seg_last_rows(const __half* __restrict__ x, int D_, const int* __restrict__ ctl, __half* __restrict__ out) {
  const int s = blockIdx.x;
  const int row = s < ctl[CTL_NSEG] ? ctl[CTL_SFIRST + s] + ctl[CTL_SLEN + s] - 1 : 0;
  for (int i = threadIdx.x; i < D_; i += blockDim.x) out[(size_t)s * D_ + i] = x[(size_t)row * D_ + i];
}

// same for one half of a pipelined step (rows x [rows][D], positions pos[0..rows)): copies only if the last real
// position falls into this half. grid 1, block 256
static __global__ void copy_last_row_in(const __half* __restrict__ x, int D_, const int* __restrict__ pend,
                                 const int* __restrict__ pos, int rows, __half* __restrict__ out) {
  const int row = *pend - 1 - pos[0];
  if (row < 0 || row >= rows) return;
  for (int i = threadIdx.x; i < D_; i += blockDim.x) out[i] = x[(size_t)row * D_ + i];
}

// out = x row of the last real position (the lm_head input of a prefill chunk). grid 1, block 256
static __global__ void copy_last_row(const __half* __restrict__ x, int D_, const int* __restrict__ pend, const int* __restrict__ pos,
                              __half* __restrict__ out) {
  const int row = *pend - 1 - pos[0];
  for (int i = threadIdx.x; i < D_; i += blockDim.x) out[i] = x[(size_t)row * D_ + i];
}

// ---- fused GR write + next RMSNorm (+ all-reduce finish). One block per (stream s, row r), 256 threads:
//   y_r = local partial (+ peer partial in rank order when cf.ctrl), h[r][s] += gate[r][s] * y_r,
//   hn[r][s] = f16(h * rsqrt(mean(h^2) + eps) * (1 + norm_w))   (norm_w == nullptr: no norm)
// Same element -> thread mapping and block_sum order as ops::group_rmsnorm_f16 (bit-identical norm).
// y_sum (optional, trace): the summed y (written by the s == 0 blocks; y itself is never modified).
// spb streams per block (1 or S): with S the peer partial (pinned host memory) and y are read once per row; the
// per-stream arithmetic is the same for both. grid (S / spb, R), block 256
template <int D_VAL>
static __global__ void gr_write_norm(float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ y,
                              CommFinish cf, const float* __restrict__ norm_w, __half* __restrict__ hn, float eps,
                              float* __restrict__ y_sum, int spb) {
  pdl_trigger();
  static_assert(D_VAL % 256 == 0, "gr_write_norm requires D % 256 == 0");
  constexpr int PER = D_VAL / 256;
  constexpr int W_VAL = S * D_VAL;
  __shared__ float sh[32];
  const int s0 = blockIdx.x * spb, r = blockIdx.y, tid = threadIdx.x;
  uint32_t seq = 0;
  const float* rem = cf.ctrl ? comm_finish_begin(cf, seq) : nullptr;
  float yv[PER];   // the block output (peer partial added once, shared by the block's streams)
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int i = tid + j * 256;
    float v = y[(size_t)r * D_VAL + i];
    if (rem) {
      if (cf.f16)   // both partials as f16 (what each rank sent), summed in fp32 in rank order
        v = comm_sum(cf, __half2float(__float2half_rn(v)), __half2float(reinterpret_cast<const __half*>(rem)[(size_t)r * D_VAL + i]));
      else
        v = comm_sum(cf, v, rem[(size_t)r * D_VAL + i]);
    }
    else if (cf.f16) v = __half2float(__float2half_rn(v));   // single-rank emulation of the f16 all-reduce (VE_EMU_AR16)
    if (y_sum && s0 == 0) y_sum[(size_t)r * D_VAL + i] = v;
    yv[j] = v;
  }
  if (cf.ctrl) comm_finish_end(cf, seq);
  if (spb == S && norm_w) {   // prefill: all streams' loads in flight at once, one barrier pair for the 4 sums
    float hv[S][PER], ss[S];
#pragma unroll
    for (int s = 0; s < S; s++) {
      const float g = gate[r * S + s];
      const float* hr = h + (size_t)r * W_VAL + s * D_VAL;
#pragma unroll
      for (int j = 0; j < PER; j++) hv[s][j] = hr[tid + j * 256] + g * yv[j];
    }
#pragma unroll
    for (int s = 0; s < S; s++) {
      float* hr = h + (size_t)r * W_VAL + s * D_VAL;
      ss[s] = 0.f;
#pragma unroll
      for (int j = 0; j < PER; j++) { hr[tid + j * 256] = hv[s][j]; ss[s] += hv[s][j] * hv[s][j]; }
    }
    // S block sums, each with ops::block_sum's arithmetic (warp tree, then warps in order)
    __shared__ float sh4[S][32];
    const int lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int s = 0; s < S; s++) {
      const float v = ops::warp_sum(ss[s]);
      if (lane == 0) sh4[s][w] = v;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; s++) {
      float tot = 0.f;
      for (int i = 0; i < nw; i++) tot += sh4[s][i];
      const float inv = rsqrtf(tot / D_VAL + eps);
#pragma unroll
      for (int j = 0; j < PER; j++) {
        const int i = tid + j * 256;
        hn[(size_t)r * W_VAL + s * D_VAL + i] = __float2half(hv[s][j] * inv * (1.f + norm_w[s * D_VAL + i]));
      }
    }
    return;
  }
  for (int s = s0; s < s0 + spb; s++) {
    float* hr = h + (size_t)r * W_VAL + s * D_VAL;
    const float g = gate[r * S + s];
    float hv[PER], ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; j++) {
      const int i = tid + j * 256;
      hv[j] = hr[i] + g * yv[j];
      hr[i] = hv[j];
      ss += hv[j] * hv[j];
    }
    if (!norm_w) continue;
    const float inv = rsqrtf(ops::block_sum(ss, sh) / D_VAL + eps);
#pragma unroll
    for (int j = 0; j < PER; j++) {
      const int i = tid + j * 256;
      hn[(size_t)r * W_VAL + s * D_VAL + i] = __float2half(hv[j] * inv * (1.f + norm_w[s * D_VAL + i]));
    }
  }
}

// ---- PLE: dequantize the 16 gathered n-gram rows (NVFP4: phd/2 B codes + phd/16 B e4m3 scales each, phd = D/16) -> emb f16 [R][D]
// rows: [R][16][rb] bytes as gathered on the host. grid R, block 256
static __global__ void ple_dequant(const uint8_t* __restrict__ rows, float s2, __half* __restrict__ emb, int D) {
  const int r = blockIdx.x;
  const int phd = D / 16, cb = phd / 2, sb = phd / 16, rb = cb + sb;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const int hd = i / phd, j = i % phd;
    const uint8_t* row = rows + ((size_t)r * 16 + hd) * rb;
    const uint8_t byte = row[j / 2];
    const int code = (j & 1) ? byte >> 4 : byte & 15;
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)code, __NV_E2M1);
    __nv_fp8_e4m3 sc; sc.__x = row[cb + j / 16];
    emb[(size_t)r * D + i] = __float2half(__half2float(__ushort_as_half(hr.x)) * float(sc) * s2);
  }
}

// same, gathering the rows from the device-resident table: idx [R][16] global row ids, shards [n][2] {codes cb B/row,
// scales sb B/row}. grid R, block 256
static __global__ void ple_gather_dequant(const int64_t* __restrict__ idx, const uint8_t* const* __restrict__ shards,
                                   int64_t shard_rows, float s2, __half* __restrict__ emb, int D) {
  const int r = blockIdx.x;
  const int phd = D / 16, cb = phd / 2, sb = phd / 16;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const int hd = i / phd, j = i % phd;
    const int64_t row = idx[(size_t)r * 16 + hd], sh = row / shard_rows, local = row % shard_rows;
    const uint8_t byte = shards[2 * sh][local * cb + j / 2];
    const int code = (j & 1) ? byte >> 4 : byte & 15;
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)code, __NV_E2M1);
    __nv_fp8_e4m3 sc; sc.__x = shards[2 * sh + 1][local * sb + j / 16];
    emb[(size_t)r * D + i] = __float2half(__half2float(__ushort_as_half(hr.x)) * float(sc) * s2);
  }
}

// ---- PLE combine, parallel over rows in three kernels (same per-row arithmetic as a sequential pass):
// (1) ple_gate_norm, one block per row (1024 threads): K = GroupRMSNorm(kraw; norm_key), Q = GroupRMSNorm(h;
//     norm_query), g_s = <K_s,Q_s>/sqrt(D), g_s = sign*sqrt(max(|g|,1e-6)), gate_s = sigmoid(g_s),
//     n = GroupRMSNorm(gate * V; norm_conv) -- written over the row's kraw (consumed by then) -> nbuf.
// (2) ple_conv_apply: c = silu(dilated conv over taps p-9, p-6, p-3, p) of n, h += gate * V + c. Taps inside this
//     call come from nbuf (row pp - pos[0]), older ones from the position ring.
// (3) ple_ring_store: the last min(R, PLE_RING) rows of n into the ring (after (2) read the old entries).
static __global__ void ple_gate_norm(const float* __restrict__ h, float* __restrict__ kraw_n, const float* __restrict__ vraw,
                              const float* __restrict__ norm_key, const float* __restrict__ norm_query,
                              const float* __restrict__ norm_conv, float* __restrict__ gates, float eps, int D) {
  __shared__ float red[32];
  __shared__ float gs[S];
  const int tid = threadIdx.x, r = blockIdx.x, W = S * D;
  const float* hr = h + (size_t)r * W;
  float* kr = kraw_n + (size_t)r * W;
  const float* vr = vraw + (size_t)r * D;
  for (int s = 0; s < S; s++) {
    float sk = 0.f, sq = 0.f;
    for (int i = tid; i < D; i += blockDim.x) { sk += kr[s * D + i] * kr[s * D + i]; sq += hr[s * D + i] * hr[s * D + i]; }
    const float ik = rsqrtf(ops::block_sum(sk, red) / D + eps);
    const float iq = rsqrtf(ops::block_sum(sq, red) / D + eps);
    float dot = 0.f;
    for (int i = tid; i < D; i += blockDim.x) {
      const int c = s * D + i;
      dot += (kr[c] * ik * (1.f + norm_key[c])) * (hr[c] * iq * (1.f + norm_query[c]));
    }
    float g = ops::block_sum(dot, red) / sqrtf((float)D);
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    if (tid == 0) { gs[s] = ops::sigmoidf(g); gates[r * S + s] = gs[s]; }
    __syncthreads();
  }
  for (int s = 0; s < S; s++) {   // n = GroupRMSNorm(gv) ; gv_s = gs[s] * V   (kraw is no longer needed)
    float ss = 0.f;
    for (int i = tid; i < D; i += blockDim.x) { const float gv = gs[s] * vr[i]; ss += gv * gv; }
    const float inv = rsqrtf(ops::block_sum(ss, red) / D + eps);
    for (int i = tid; i < D; i += blockDim.x) kr[s * D + i] = gs[s] * vr[i] * inv * (1.f + norm_conv[s * D + i]);
  }
}

// grid (W/256, R), block 256
static __global__ void ple_conv_apply(float* __restrict__ h, const float* __restrict__ vraw, const float* __restrict__ gates,
                               const float* __restrict__ nbuf, const float* __restrict__ ring, size_t ring_sl,
                               const float* __restrict__ conv_w, const int* __restrict__ pos, int D) {
  const int W = S * D;
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, p = pos[r];
  if (c >= W) return;
  ring += row_slot(pos, r) * ring_sl;
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {   // tap i <-> position p-9+3i
    const int pp = p - 9 + 3 * i;
    if (pp < 0) continue;
    const int rr = tap_row(pos, r, pp);
    const float n = rr >= 0 ? nbuf[(size_t)rr * W + c] : ring[(size_t)(pp % PLE_RING) * W + c];
    acc += conv_w[c * 4 + i] * n;
  }
  h[(size_t)r * W + c] += gates[r * S + c / D] * vraw[(size_t)r * D + c % D] + ops::siluf(acc);
}

// grid (W/256, rows), block 256: nbuf/pos already offset to the first stored row
static __global__ void ple_ring_store(const float* __restrict__ nbuf, float* __restrict__ ring, const int* __restrict__ pos, int W) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < W) ring[(size_t)(pos[r] % PLE_RING) * W + c] = nbuf[(size_t)r * W + c];
}

// ---- MTP input stage (research/09 §2) ----
// x16[r] = f16( (1 + w) * rms(embed[tok[r]]) )   grid R, block 256
static __global__ void mtp_embed_norm(const __nv_bfloat16* __restrict__ E, const int* __restrict__ tok, const float* __restrict__ w,
                               __half* __restrict__ out, float eps, int D) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  const __nv_bfloat16* row = E + (size_t)tok[r] * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = __bfloat162float(row[i]); ss += v * v; }
  const float inv = rsqrtf(ops::block_sum(ss, sh) / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    out[(size_t)r * D + i] = __float2half(__bfloat162float(row[i]) * inv * (1.f + w[i]));
}
// h[r][s*D + d] = F[r][s*D + d] + E[r][d]   (projected embedding broadcast onto the 4 projected streams)
static __global__ void mtp_combine(const float* __restrict__ F, const float* __restrict__ E, float* __restrict__ h, int D) {
  const int r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x, W = S * D;
  if (d >= D) return;
  const float e = E[(size_t)r * D + d];
  for (int s = 0; s < S; s++) h[(size_t)r * W + s * D + d] = F[(size_t)r * W + s * D + d] + e;
}

}  // namespace ve::q4
