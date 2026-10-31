#pragma once
// W4A4 routed experts for the fast prefill mode (the checkpoint's own scheme for its routed experts): NVFP4 weights in
// the native layout (vpack.pack_native) x NVFP4 activations (calibrated static input_scale per expert, dynamic e4m3
// scale per 16) on the native block-scaled FP4 tensor cores:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 e2m1 x e2m1, ue4m3 scales, fp32 accumulate
// (GB10: 497 TFLOPS, 4x f16). Fragment layout verified on GB10 against a CPU reference: lane l = 4g + t holds A
// (row g, k 8t..8t+7), (row g+8, same), (row g, k 32+8t..), (row g+8, same); B (col g, k 8t..8t+7), (col g, k 32+8t..);
// A scales (4 x e4m3 = the row's four 16-blocks) of row g from lane t = 0 and of row g+8 from t = 1, B scales of
// column g from t = 0.
//
// Activations are quantized once per (row, expert) pair (quant_pairs) with exactly the rules of the emulation that was
// quality-tested (actq::fq_block16); results are deterministic and independent of the grouping.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "kernels/actq.cuh"
#include "kernels/fp4_gemm.cuh"
#include "kernels/fp4_types.h"
#include "kernels/moe_grouped.cuh"

namespace ve::a4 {

// row stride of the activation scale rows: K/16 bytes rounded up to 16 (cp.async needs 16-byte aligned rows)
__host__ __device__ constexpr int qs_ld(int K) { return (K / 16 + 15) / 16 * 16; }

// e2m1 code of a (pre-scaled) value: RNE with ties to the even code, saturating at 6 (as actq::e2m1_rne)
__device__ __forceinline__ uint32_t e2m1_code(float q) {
  const float a = fabsf(q);
  const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
  int idx = 0;
  bool tie = false;
#pragma unroll
  for (int i = 0; i < 7; i++) { idx += a > mids[i]; tie |= a == mids[i]; }
  if (tie && (idx & 1)) idx++;
  return (uint32_t)(idx < 7 ? idx : 7) | (q < 0.f ? 8u : 0u);
}

// q[p][K/2] packed NVFP4 codes (low nibble = even k), qs[p][qs_ld(K)] e4m3 block scales of x[p / K1] with the input scale
// of pair p's expert (column col of iscale). Pairs of experts without an input scale (shared expert) are skipped.
// grid np, block K / 16 (one 16-block per thread)
static __global__ void quant_pairs(const __half* __restrict__ x, int ldx, int K1, const int* __restrict__ pair_expert,
                            const float* __restrict__ iscale, int col, int K, uint8_t* __restrict__ q,
                            uint8_t* __restrict__ qs) {
  const int p = blockIdx.x, b = threadIdx.x;
  if (b * 16 >= K) return;
  const float s2 = iscale[pair_expert[p] * 2 + col];
  if (s2 <= 0.f) return;
  const __half* in = x + (size_t)(p / K1) * ldx + b * 16;
  float v[16], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) { v[i] = __half2float(in[i]); amax = fmaxf(amax, fabsf(v[i])); }
  const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), s2), __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
  float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), s2);
  if (scf == 0.f) scf = 1.f;
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) w0 |= e2m1_code(__fdiv_rn(v[i], scf)) << (4 * i);
#pragma unroll
  for (int i = 0; i < 8; i++) w1 |= e2m1_code(__fdiv_rn(v[8 + i], scf)) << (4 * i);
  *reinterpret_cast<uint2*>(q + (size_t)p * (K / 2) + b * 8) = make_uint2(w0, w1);
  qs[(size_t)p * qs_ld(K) + b] = sc8;
}

__device__ __forceinline__ void mma_nvf4(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// block: 8 m16 tiles (128 weight rows of the group's expert) x the group's pairs (<= 64 = 8 n8 tiles); 16 warps = 8
// m-tiles x 2 column halves (4 n8 tiles each). K in chunks of KC staged (codes + scales) with cp.async, two buffers.
// ROWS (template, 64 or 128): pairs per group (moe::build_groups max_rows); NTW = ROWS / 16 n8 tiles per warp.
constexpr int MT = 8, CS = 2, NTW = 4, KC = 256, KTC = KC / 64;
constexpr int QLD = KC / 2 + 16;   // activation code row stride in bytes (conflict-free ldmatrix)
constexpr int SLD = KC / 16;       // activation scale bytes per row and chunk
constexpr int ABUF = 64 * QLD + 64 * SLD;
constexpr size_t SMEM = 2 * (size_t)ABUF;
template <int ROWS> constexpr int abuf() { return ROWS * QLD + ROWS * SLD; }
template <int ROWS> constexpr size_t smem() { return 2 * (size_t)abuf<ROWS>(); }

// Shared body: acc[n][e] for the warp's (m-tile, 4 n8 tiles) of group grp. Returns false if the block has nothing to do.
template <int ROWS = 64>
__device__ __forceinline__ bool group_mma(const Fp4Matrix& W, const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs,
                                         const int* pairs, int cnt, int mt, int nt0, uint8_t* sm, float (&acc)[ROWS / 16][4]) {
  constexpr int NTW = ROWS / 16, ABUF = abuf<ROWS>();
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int K = W.k, KT = K / 64, nchunks = (K + KC - 1) / KC, ntact = (cnt + 7) / 8;
#pragma unroll
  for (int n = 0; n < NTW; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  auto stage = [&](int c) {
    uint8_t* b = sm + (c & 1) * ABUF;
    const int kc = c * KC, klen = min(KC, K - kc);
    for (int i = threadIdx.x; i < ntact * 8 * (klen / 32); i += blockDim.x) {   // codes: 16 B = 32 k per piece
      const int r = i / (klen / 32), pc = i % (klen / 32);
      const bool ok = r < cnt;
      fp4::cp_async16(b + r * QLD + pc * 16, q + (size_t)(ok ? pairs[r] : pairs[0]) * (K / 2) + kc / 2 + pc * 16, ok ? 16 : 0);
    }
    for (int r = threadIdx.x; r < ntact * 8; r += blockDim.x) {   // scales: one 16-byte piece (KC / 16) per row
      const bool ok = r < cnt;
      fp4::cp_async16(b + ROWS * QLD + r * SLD, qs + (size_t)(ok ? pairs[r] : pairs[0]) * qs_ld(K) + kc / 16, ok ? klen / 16 : 0);
    }
    fp4::cp_async_commit();
  };
  stage(0);
  for (int c = 0; c < nchunks; c++) {
    if (c + 1 < nchunks) stage(c + 1); else fp4::cp_async_commit();
    fp4::cp_async_wait<1>();
    __syncthreads();
    const uint8_t* b = sm + (c & 1) * ABUF;
    const int ntiles = min(KC, K - c * KC) / 64;
    uint4 wv[KTC]; uint32_t sw[KTC];
#pragma unroll
    for (int tt = 0; tt < KTC; tt++) {
      if (tt < ntiles) {
        const size_t tile = (size_t)mt * KT + c * KTC + tt;
        wv[tt] = __ldg(reinterpret_cast<const uint4*>(W.w + tile * 512) + lane);
        sw[tt] = __ldg(reinterpret_cast<const uint32_t*>(W.s + tile * 64) + (t == 1 ? g + 8 : g));
      }
    }
#pragma unroll
    for (int tt = 0; tt < KTC; tt++) {
      if (tt >= ntiles) break;
#pragma unroll
      for (int n = 0; n < NTW; n += 2) {
        if (nt0 + n >= ntact) break;
        // matrices {n, k 0-31} {n, k 32-63} {n+1, k 0-31} {n+1, k 32-63}: 8 pair rows x 16 bytes each
        const int mi = lane >> 3, rr = lane & 7;
        const uint8_t* ap = b + ((nt0 + n + (mi >> 1)) * 8 + rr) * QLD + tt * 32 + (mi & 1) * 16;
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = *reinterpret_cast<const uint32_t*>(b + ROWS * QLD + ((nt0 + n) * 8 + g) * SLD + tt * 4);
        const uint32_t sb1 = *reinterpret_cast<const uint32_t*>(b + ROWS * QLD + ((nt0 + n + 1) * 8 + g) * SLD + tt * 4);
        mma_nvf4(acc[n], wv[tt], b00, b01, sw[tt], sb0);
        if (nt0 + n + 1 < ntact) mma_nvf4(acc[n + 1], wv[tt], b10, b11, sw[tt], sb1);
      }
    }
    __syncthreads();
  }
  return true;
}

// gate_up: h[pair][j] = silu(gate_j . x) * (up_j . x) (f16), routed groups only (shared expert: W4A16 kernel).
// grid (2*inter/128, max_groups), block MT*CS*32, smem SMEM
template <int ROWS = 64>
static __global__ void __launch_bounds__(MT * CS * 32, 2) gate_up(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs, const float* __restrict__ iscale, int shared_id,
    __half* __restrict__ hpair, int inter, float limit = INFINITY) {   // clamped SwiGLU (GLM)
  const int grp = blockIdx.y;
  if (grp >= *n_groups || group_expert[grp] == shared_id) return;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int pairs[ROWS];
  constexpr int NTW = ROWS / 16;
  const int cnt = group_cnt[grp], off = group_off[grp], e = group_expert[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) pairs[i] = pair_list[off + i];
  __syncthreads();
  const Fp4Matrix W = experts[e];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt = blockIdx.x * MT + warp / CS, nt0 = (warp % CS) * NTW;
  float acc[NTW][4];
  group_mma<ROWS>(W, q, qs, pairs, cnt, mt, nt0, sm, acc);
  if (mt * 16 >= W.n) return;
  const float sc = W.scale2 * iscale[e * 2];
  const int j = mt * 8 + g;   // interleaved gate/up rows: C rows g / g+8 = gate / up of output j
#pragma unroll
  for (int n = 0; n < NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    const float g0 = fminf(acc[n][0] * sc, limit), u0 = fminf(fmaxf(acc[n][2] * sc, -limit), limit);
    const float g1 = fminf(acc[n][1] * sc, limit), u1 = fminf(fmaxf(acc[n][3] * sc, -limit), limit);
    if (c0 < cnt) hpair[(size_t)pairs[c0] * inter + j] = __float2half(g0 / (1.f + __expf(-g0)) * u0);
    if (c1 < cnt) hpair[(size_t)pairs[c1] * inter + j] = __float2half(g1 / (1.f + __expf(-g1)) * u1);
  }
}

// down: ypair[pair][n] = route_w[pair] * (down_n . h[pair]), routed groups only. grid (D/128, max_groups)
template <int ROWS = 64>
static __global__ void __launch_bounds__(MT * CS * 32, 2) down(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs, const float* __restrict__ iscale, int shared_id,
    const float* __restrict__ pair_w, float* __restrict__ ypair, __half* __restrict__ ypair_h = nullptr) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups || group_expert[grp] == shared_id) return;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int pairs[ROWS];
  constexpr int NTW = ROWS / 16;
  const int cnt = group_cnt[grp], off = group_off[grp], e = group_expert[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) pairs[i] = pair_list[off + i];
  __syncthreads();
  const Fp4Matrix W = experts[e];
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int mt = blockIdx.x * MT + warp / CS, nt0 = (warp % CS) * NTW;
  float acc[NTW][4];
  group_mma<ROWS>(W, q, qs, pairs, cnt, mt, nt0, sm, acc);
  if (mt * 16 >= W.n) return;
  const float sc = W.scale2 * iscale[e * 2 + 1];
  const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < NTW; n++) {
    const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
    // f16 output (fast mode): the per-pair outputs are the largest memory stream of the MoE (D values per pair)
    if (c0 < cnt) { const int pr = pairs[c0]; const float s = pair_w[pr] * sc;
                    if (ypair_h) { ypair_h[(size_t)pr * W.n + r0] = __float2half(acc[n][0] * s); ypair_h[(size_t)pr * W.n + r1] = __float2half(acc[n][2] * s); }
                    else { ypair[(size_t)pr * W.n + r0] = acc[n][0] * s; ypair[(size_t)pr * W.n + r1] = acc[n][2] * s; } }
    if (c1 < cnt) { const int pr = pairs[c1]; const float s = pair_w[pr] * sc;
                    if (ypair_h) { ypair_h[(size_t)pr * W.n + r0] = __float2half(acc[n][1] * s); ypair_h[(size_t)pr * W.n + r1] = __float2half(acc[n][3] * s); }
                    else { ypair[(size_t)pr * W.n + r0] = acc[n][1] * s; ypair[(size_t)pr * W.n + r1] = acc[n][3] * s; } }
  }
}

// down with the whole K staged once (K <= DK_MAX: the expert intermediate dim is 640 / 320 per rank): the block then
// walks DMB blocks of 128 output rows with weights straight from global, so activations are staged once per DMB*128
// rows instead of once per 128. grid (ceil(D / (128 * DMB)), max_groups), block MT*CS*32, smem DSMEM
constexpr int DK_MAX = 640, DMB = 4;
constexpr int DQLD = DK_MAX / 2 + 16, DSLD = qs_ld(DK_MAX);
constexpr size_t DSMEM = (size_t)64 * DQLD + 64 * DSLD;

static __global__ void __launch_bounds__(MT * CS * 32, 2) down_k(
    const Fp4Matrix* __restrict__ experts, const int* __restrict__ n_groups, const int* __restrict__ group_expert,
    const int* __restrict__ group_off, const int* __restrict__ group_cnt, const int* __restrict__ pair_list,
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs, const float* __restrict__ iscale, int shared_id,
    const float* __restrict__ pair_w, float* __restrict__ ypair) {
  const int grp = blockIdx.y;
  if (grp >= *n_groups || group_expert[grp] == shared_id) return;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int pairs[moe::MAX_ROWS];
  const int cnt = group_cnt[grp], off = group_off[grp], e = group_expert[grp];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) pairs[i] = pair_list[off + i];
  __syncthreads();
  const Fp4Matrix W = experts[e];
  const int K = W.k, KT = K / 64, QL = qs_ld(K), ntact = (cnt + 7) / 8;
  // stage all activation codes and scales of the group's pairs (zero rows past cnt)
  for (int i = threadIdx.x; i < ntact * 8 * (K / 32); i += blockDim.x) {
    const int r = i / (K / 32), pc = i % (K / 32);
    const bool ok = r < cnt;
    fp4::cp_async16(sm + r * DQLD + pc * 16, q + (size_t)(ok ? pairs[r] : pairs[0]) * (K / 2) + pc * 16, ok ? 16 : 0);
  }
  for (int i = threadIdx.x; i < ntact * 8 * (QL / 16); i += blockDim.x) {
    const int r = i / (QL / 16), pc = i % (QL / 16);
    const bool ok = r < cnt;
    fp4::cp_async16(sm + 64 * DQLD + r * DSLD + pc * 16, qs + (size_t)(ok ? pairs[r] : pairs[0]) * QL + pc * 16, ok ? 16 : 0);
  }
  fp4::cp_async_commit();
  fp4::cp_async_wait<0>();
  __syncthreads();
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int nt0 = (warp % CS) * NTW;
  const float sc = W.scale2 * iscale[e * 2 + 1];
  for (int mb = 0; mb < DMB; mb++) {
    const int mt = (blockIdx.x * DMB + mb) * MT + warp / CS;
    if (mt * 16 >= W.n) break;
    float acc[NTW][4];
#pragma unroll
    for (int n = 0; n < NTW; n++)
#pragma unroll
      for (int x = 0; x < 4; x++) acc[n][x] = 0.f;
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(W.w + (size_t)mt * KT * 512) + lane);
    uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(W.s + (size_t)mt * KT * 64) + (t == 1 ? g + 8 : g));
    for (int kt = 0; kt < KT; kt++) {
      uint4 wn = wv; uint32_t sn = sw;   // prefetch the next tile while this one is used
      if (kt + 1 < KT) {
        wn = __ldg(reinterpret_cast<const uint4*>(W.w + ((size_t)mt * KT + kt + 1) * 512) + lane);
        sn = __ldg(reinterpret_cast<const uint32_t*>(W.s + ((size_t)mt * KT + kt + 1) * 64) + (t == 1 ? g + 8 : g));
      }
#pragma unroll
      for (int n = 0; n < NTW; n += 2) {
        if (nt0 + n >= ntact) break;
        const int mi = lane >> 3, rr = lane & 7;
        const uint8_t* ap = sm + ((nt0 + n + (mi >> 1)) * 8 + rr) * DQLD + kt * 32 + (mi & 1) * 16;
        uint32_t b00, b01, b10, b11;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"((uint32_t)__cvta_generic_to_shared(ap)));
        const uint32_t sb0 = *reinterpret_cast<const uint32_t*>(sm + 64 * DQLD + ((nt0 + n) * 8 + g) * DSLD + kt * 4);
        const uint32_t sb1 = *reinterpret_cast<const uint32_t*>(sm + 64 * DQLD + ((nt0 + n + 1) * 8 + g) * DSLD + kt * 4);
        mma_nvf4(acc[n], wv, b00, b01, sw, sb0);
        if (nt0 + n + 1 < ntact) mma_nvf4(acc[n + 1], wv, b10, b11, sw, sb1);
      }
      wv = wn; sw = sn;
    }
    const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int n = 0; n < NTW; n++) {
      const int c0 = (nt0 + n) * 8 + 2 * t, c1 = c0 + 1;
      if (c0 < cnt) { const int pr = pairs[c0]; const float s = pair_w[pr] * sc;
                      ypair[(size_t)pr * W.n + r0] = acc[n][0] * s; ypair[(size_t)pr * W.n + r1] = acc[n][2] * s; }
      if (c1 < cnt) { const int pr = pairs[c1]; const float s = pair_w[pr] * sc;
                      ypair[(size_t)pr * W.n + r0] = acc[n][1] * s; ypair[(size_t)pr * W.n + r1] = acc[n][3] * s; }
    }
  }
}

}  // namespace ve::a4
