#pragma once
// EXL3 4 bpw routed experts (research/15-exl3-spec.md). Per matrix W [K in, N out]:
//   xh = Had128(x * suh);  z = xh . Q (Q decoded on the fly from the trellis, mcg codebook);  y = Had128(z) * svh
// Expert pipeline (gate / up K = D, N = inter; down K = inter, N = D; inter = this rank's slice):
//   had_in   xh[gate|up] = Had(x * su)                         (per slot / pair: suh differs per matrix)
//   gemv     z[gate|up] = xh . Q                                (trellis, mma.m16n8k16, decoded B fragments)
//   mid      h = silu(min(Had(zg) * svg, L)) * clamp(Had(zu) * svu);  hd = Had(h * su_down)
//   gemv     zd = hd . Q_down
//   post     y[r] = sum over the row's slots of w * Had(zd) * sv_down     (fixed order: deterministic)
// Decode / verify (R <= 32 rows, expert union = slots) and prefill (pairs grouped per expert) variants.
#include <cstdint>

#include <cuda_fp16.h>

#include "kernels/pdl.cuh"

namespace ve::exl3 {

struct Mat {                   // one EXL3 matrix on the device (K, N from the role)
  const uint32_t* tr = nullptr;   // [K/16][N/16][4 * bits_x2] uint32: one 16x16 tile = 16 * bits_x2 B (int16 words)
  const float* su = nullptr;      // [K]
  const float* sv = nullptr;      // [N]
  int bits = 4;                   // 2, 3, 4 (integer bpw) or 25, 35 (2.5, 3.5 bpw half-bit mcg); gate = up
};

// Map Mat::bits (2, 25, 3, 35, 4) -> doubled bit-rate bits_x2 (4, 5, 6, 7, 8) and tile uint32 count (4 * bits_x2).
template <int B> constexpr int bits_to_x2() { return B == 25 ? 5 : (B == 35 ? 7 : 2 * B); }
template <int B> constexpr int tile_words() { return 4 * bits_to_x2<B>(); }

__host__ __device__ __forceinline__ int bits_to_x2_rt(int b) {
  return b == 25 ? 5 : (b == 35 ? 7 : 2 * b);
}
__host__ inline bool valid_bits(int b) { return b == 2 || b == 25 || b == 3 || b == 35 || b == 4; }
__host__ inline uint64_t expected_trellis_bytes(uint64_t K, uint64_t N, int b) {
  return K * N * (uint64_t)bits_to_x2_rt(b) / 16;
}
__host__ inline int infer_bits(uint64_t trellis_bytes, uint64_t K, uint64_t N) {
  if (K == 0 || N == 0) return 0;
  const uint64_t bx2 = (trellis_bytes * 16) / (K * N);
  if (bx2 == 5) return 25;
  if (bx2 == 7) return 35;
  return (int)(bx2 / 2);
}

constexpr float HS = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr int KW = 4;                        // warps per GEMV / GEMM block (split K)

// in-warp fast Walsh-Hadamard transform of 128 values in natural (Sylvester) order; lane holds elements 4 lane .. +3
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float p = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? p - v[j] : v[j] + p;
    }
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] *= HS;
}

__device__ __forceinline__ void load4(const __half* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void load4(const float* p, float (&v)[4]) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}
__device__ __forceinline__ void store4(__half* p, const float (&v)[4]) {
  __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
  uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ void store4(float* p, const float (&v)[4]) { *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]); }

// two 16-bit trellis states -> half2 of their mcg codebook values (s0 low, s1 high)
__device__ __forceinline__ uint32_t mcg2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
  x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const uint32_t lows = __byte_perm(x0, x1, 0x5410), highs = __byte_perm(x0, x1, 0x7632);
  const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&lows), *reinterpret_cast<const __half2*>(&highs));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// the trellis codebook: mcg
__device__ __forceinline__ uint32_t cb2(uint32_t s0, uint32_t s1) { return mcg2(s0, s1); }

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// the lane's B fragments of one tile: word = its uint32 of the tile, the 8 states come from (previous lane's word, word)
__device__ __forceinline__ void tile_frags(uint32_t word, int lane, uint32_t (&b)[4]) {
#ifdef VE_X3_NODECODE   // benchmark only: B = raw words (measures the GEMM without the trellis decode)
  b[0] = word; b[1] = word ^ 1u; b[2] = word ^ 2u; b[3] = word ^ 3u;
  return;
#endif
  const uint32_t prev = __shfl_sync(0xffffffffu, word, (lane + 31) & 31);
  const unsigned long long v = ((unsigned long long)prev << 32) | word;
  uint32_t st[8];
#pragma unroll
  for (int j = 0; j < 8; j++) st[j] = (uint32_t)(v >> (28 - 4 * j)) & 0xFFFFu;
  b[0] = cb2(st[0], st[1]); b[1] = cb2(st[2], st[3]);   // left 8 columns: k rows 2t,2t+1 / 2t+8,2t+9
  b[2] = cb2(st[4], st[5]); b[3] = cb2(st[6], st[7]);   // right 8 columns
}

// K bits per weight (3, 2 here; 4 has tile_frags above): a tile's ring of 256 * K bits is 8 * K uint32 words, MSB-first
// (spec 4.2 / 4.4). Lane L decodes code positions 8L .. 8L+7, whose 16-bit windows end at bits K * (8L + j + 1) and
// lie in the two words wa(L), wa(L) + 1 (mod 8K): the window of position 8L starts at bit 8KL + K - 16 (mod 256K).
template <int K> __device__ __forceinline__ int tile_wa(int lane) { return ((8 * K * lane + K - 16 + 256 * K) % (256 * K)) >> 5; }

// the lane's fragments from its two words hi = word wa(lane), lo = word wa(lane) + 1 (same order as tile_frags)
template <int K>
__device__ __forceinline__ void frags_k(uint32_t hi, uint32_t lo, int lane, uint32_t (&b)[4]) {
  constexpr int RB = 256 * K;
  const int base = tile_wa<K>(lane) * 32, rel0 = (8 * K * lane + K - base + RB) % RB;   // window end of j = 0, 16..64
  const unsigned long long v = ((unsigned long long)hi << 32) | lo;
  uint32_t st[8];
#pragma unroll
  for (int j = 0; j < 8; j++) st[j] = (uint32_t)(v >> (64 - rel0 - K * j)) & 0xFFFFu;
  b[0] = cb2(st[0], st[1]); b[1] = cb2(st[2], st[3]);
  b[2] = cb2(st[4], st[5]); b[3] = cb2(st[6], st[7]);
}

// Half-integer and integer bitrates: B in {2, 25 (2.5 bpw), 3, 35 (3.5 bpw), 4}.
// For half-bit (BX2 odd, KA = BX2 / 2): code position p consumes KA + (p & 1) bits (0xAAAA mask).
// Window end bit of position p is S(p) = (p + 1) * KA + (HALF ? ((p + 1) >> 1) : 0).
// Lane L owns positions 8L..8L+7; all 8 windows fit within 3 consecutive uint32 words wa, wa+1, wa+2 (mod TW).
template <int B> __device__ __forceinline__ int bit_end_b(int p) {
  constexpr int BX2 = bits_to_x2<B>(), KA = BX2 / 2, HALF = BX2 & 1;
  return (p + 1) * KA + (HALF ? ((p + 1) >> 1) : 0);
}
template <int B> __device__ __forceinline__ int tile_wa_b(int lane) {
  constexpr int BX2 = bits_to_x2<B>(), RB = 128 * BX2;
  const int s0 = ((bit_end_b<B>(8 * lane) - 16) % RB + RB) % RB;
  return s0 >> 5;
}
template <int B>
__device__ __forceinline__ void frags_half_b(uint32_t w0, uint32_t w1, uint32_t w2, int lane, uint32_t (&b)[4]) {
  constexpr int BX2 = bits_to_x2<B>(), RB = 128 * BX2;
  const int base = tile_wa_b<B>(lane) * 32;
  const unsigned long long v01 = ((unsigned long long)w0 << 32) | w1;
  const unsigned long long v12 = ((unsigned long long)w1 << 32) | w2;
  uint32_t st[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int rel = (bit_end_b<B>(8 * lane + j) - base + RB) % RB;
    st[j] = (rel <= 64 ? (uint32_t)(v01 >> (64 - rel)) : (uint32_t)(v12 >> (96 - rel))) & 0xFFFFu;
  }
  b[0] = cb2(st[0], st[1]); b[1] = cb2(st[2], st[3]);
  b[2] = cb2(st[4], st[5]); b[3] = cb2(st[6], st[7]);
}

// as tile_frags at K bits: word = this lane's word of the tile (lanes < TW; others 0)
template <int K>
__device__ __forceinline__ void tile_frags_k(uint32_t word, int lane, uint32_t (&b)[4]) {
  if constexpr (K == 4) { tile_frags(word, lane, b); return; }
  if constexpr (K == 25 || K == 35) {
    constexpr int TW = tile_words<K>();
    const int wa = tile_wa_b<K>(lane);
    const uint32_t w0 = __shfl_sync(0xffffffffu, word, wa);
    const uint32_t w1 = __shfl_sync(0xffffffffu, word, (wa + 1) % TW);
    const uint32_t w2 = __shfl_sync(0xffffffffu, word, (wa + 2) % TW);
    frags_half_b<K>(w0, w1, w2, lane, b);
    return;
  }
  const int wa = tile_wa<K>(lane);
  const uint32_t hi = __shfl_sync(0xffffffffu, word, wa), lo = __shfl_sync(0xffffffffu, word, (wa + 1) % (8 * K));
  frags_k<K>(hi, lo, lane, b);
}

// as tile_frags_k from a tile in shared memory (its TW words; any stride)
template <int K>
__device__ __forceinline__ void tile_frags_smem(const uint32_t* tile, int lane, uint32_t (&b)[4]) {
  if constexpr (K == 4) tile_frags(tile[lane], lane, b);
  else if constexpr (K == 25 || K == 35) {
    constexpr int TW = tile_words<K>();
    const int wa = tile_wa_b<K>(lane);
    frags_half_b<K>(tile[wa], tile[(wa + 1) % TW], tile[(wa + 2) % TW], lane, b);
  } else {
    const int wa = tile_wa<K>(lane);
    frags_k<K>(tile[wa], tile[(wa + 1) % (8 * K)], lane, b);
  }
}

// ================================ decode / verify (R <= 16) ================================

// compact rows per slot: slot s lists the rows routed to it (increasing; the shared slot every row): rows[s][j], cnt[s];
// jpos[r][k] = j of row r in the list of its pair k's slot (row_slot). One block of 256 threads
static __global__ void slot_rows(const int* __restrict__ n_slots, const int* __restrict__ row_slot, int R, int K1,
                          int* __restrict__ cnt, int* __restrict__ rows, int* __restrict__ jpos) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int ns = *n_slots;
  for (int s = threadIdx.x; s < ns; s += blockDim.x) {
    int c = 0;
    for (int r = 0; r < R; r++) {
      int hit = -1;
      for (int k = 0; k < K1; k++) if (row_slot[r * K1 + k] == s) hit = k;
      if (hit < 0) continue;
      for (int k = 0; k < K1; k++) if (row_slot[r * K1 + k] == s) jpos[r * K1 + k] = c;
      rows[s * R + c++] = r;
    }
    cnt[s] = c;
  }
}

// xh[slot][m][j][K] = Had(x[rows[slot][j]] * su_m) for the slot's j < cnt rows, m = gate, up.  grid (max_slots, R), block 256
template <int R>
static __global__ void __launch_bounds__(256) had_in(const Mat* __restrict__ gate, const Mat* __restrict__ up,
                                              const int* __restrict__ slot_expert, const int* __restrict__ n_slots,
                                              int shared_id, const __half* __restrict__ x, __half* __restrict__ xh, int K,
                                              const int* __restrict__ cnt, const int* __restrict__ rows) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int slot = blockIdx.x, j = blockIdx.y;
  if (slot >= *n_slots || j >= cnt[slot]) return;
  const int r = rows[slot * R + j];
  const int e = slot_expert[slot];
  if (e == shared_id) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, KB = K / 128;
  for (int it = blockIdx.z * 8 + w; it < 2 * KB; it += 8 * gridDim.z) {   // gridDim.z > 1: the 2 KB transforms spread
    const int m = it / KB, kb = it % KB;
    const float* su = (m ? up : gate)[e].su + kb * 128 + 4 * lane;
    float v[4];
    load4(x + (size_t)r * K + kb * 128 + 4 * lane, v);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= su[j];
    fwht128(v, lane);
    store4(xh + (((size_t)slot * 2 + m) * R + j) * K + kb * 128 + 4 * lane, v);
  }
}

// z[slot][m][R][N] = xh[slot][m][R][K] . Q_m, M matrices per slot (gate_up 2, down 1). One block = NTB consecutive
// 16-column n-tiles of matrix m (the A fragments of a k-tile are loaded once for all of them), KW warps split K.
// grid (M * N/16 / NTB, max_slots), block KW*32
template <int BITS, int R, int NTB, int U, bool CL, bool KS, bool WL, bool EARLY>
__device__ __forceinline__ void gemv_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int slot, int e,
                                          const __half* __restrict__ xh, float* __restrict__ z, int K, int N,
                                          const int* __restrict__ cnt, int rstride, int cmin, float* sm);

// CL: column-group layout [N/16/NTB][K/16][NTB] tiles; KS: K split over gridDim.z blocks (z gets gridDim.z parts)
// WL: 16 B loads of the block's 3-bit tiles into shared memory (see gemv_body). EARLY: the matrices, slots and counts
// are fixed (dense weights, not the step's routing): the first tiles are loaded before the PDL wait, while the
// previous kernels still run
template <int R, int NTB = 1, int U = 8 / NTB, bool CL = false, bool KS = false, bool WL = false, bool EARLY = false>
static __global__ void __launch_bounds__(KW * 32) gemv(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                const int* __restrict__ slot_expert, const int* __restrict__ n_slots,
                                                int shared_id, const __half* __restrict__ xh, float* __restrict__ z,
                                                int K, int N, const int* __restrict__ cnt, int rstride = R, int cmin = 0) {
  if constexpr (!EARLY) pdl_wait();   // PDL: the graph may launch this before its predecessor ends (EARLY: gemv_body)
  // rstride: the slot buffers' row stride (the step's rows; >= R); slots with fewer than cmin rows are left to another
  // launch (big steps: the few slots with > 16 rows take the 2-tile variant, the rest the 1-tile one)
  const int slot = blockIdx.y;
  if (slot >= *n_slots) return;
  const int e = slot_expert[slot];
  if (e == shared_id) return;
  // 3 / 2 bits: 1.5x / 2x the tiles per iteration (the same bytes in flight as at 4 bits)
  // (wide loads only pay at 3 bits: 2-bit decode is ALU-bound, 4-bit 128 B tiles are already line-aligned). One
  // shared buffer for every BITS branch (static smem per inlined branch would add up and cost occupancy): the
  // split-K reduction and the 3-bit stage
  constexpr int MT = (R + 15) / 16, U3 = (3 * U + 1) / 2;
  constexpr int RED = (KW - 1) * MT * NTB * 8 * 32, STG = WL ? KW * U3 * NTB * 24 : 0;
  __shared__ __align__(16) float sm[RED > STG ? RED : STG];
  if (mat0[e].bits == 3) gemv_body<3, R, NTB, U3, CL, KS, WL, EARLY>(mat0, mat1, slot, e, xh, z, K, N, cnt, rstride, cmin, sm);
  else if (mat0[e].bits == 2) gemv_body<2, R, NTB, 2 * U, CL, KS, false, EARLY>(mat0, mat1, slot, e, xh, z, K, N, cnt, rstride, cmin, sm);
  else if (mat0[e].bits == 25) gemv_body<25, R, NTB, U3, CL, KS, false, EARLY>(mat0, mat1, slot, e, xh, z, K, N, cnt, rstride, cmin, sm);
  else if (mat0[e].bits == 35) gemv_body<35, R, NTB, U, CL, KS, false, EARLY>(mat0, mat1, slot, e, xh, z, K, N, cnt, rstride, cmin, sm);
  else gemv_body<4, R, NTB, U, CL, KS, false, EARLY>(mat0, mat1, slot, e, xh, z, K, N, cnt, rstride, cmin, sm);
}

template <int BITS, int R, int NTB, int U, bool CL, bool KS, bool WL, bool EARLY>
__device__ __forceinline__ void gemv_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int slot, int e,
                                          const __half* __restrict__ xh, float* __restrict__ z, int K, int N,
                                          const int* __restrict__ cnt, int rstride, int cmin, float* sm) {
  constexpr int MT = (R + 15) / 16;   // m16 row tiles (batched steps: up to 2); the slot's cnt rows are compacted
  constexpr int TW = tile_words<BITS>();        // words per tile (16, 20, 24, 28, 32)
  const int NT = N / 16, KT = K / 16, M = mat1 ? 2 : 1, NB = NT / NTB;
  const int m = blockIdx.x / NB, nt0 = (blockIdx.x % NB) * NTB;
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr;
  const __half* xs = xh + ((size_t)slot * M + m) * rstride * K;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int rc = cnt ? cnt[slot] : R, mts = (rc + 15) / 16;   // rows of this slot, row tiles used
  if (rc < cmin || rc > R) return;   // another launch's slot
  const __half* xr[MT][2];   // A rows 16 mt + g and + 8 (rows >= rc read row 0)
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r0 = 16 * mt + g, r1 = r0 + 8;
    xr[mt][0] = xs + (size_t)(r0 < rc ? r0 : 0) * K;
    xr[mt][1] = xs + (size_t)(r1 < rc ? r1 : 0) * K;
  }
  float c[MT][NTB][2][4] = {};   // [row tile][n-tile][left / right 8 columns][C fragment]
  // split K over gridDim.z blocks (dense matrices with few n-tiles): part kp of z, summed by had_out_dense
  const int kp = KS ? blockIdx.z : 0, kt0 = KS ? KT * kp / gridDim.z : 0, kt1 = KS ? KT * (kp + 1) / gridDim.z : KT;
  // WL: the block's NTB tiles of a k-tile are NTB * TW consecutive words (CL off): one 16 B load per lane < NV into this
  // warp's stage, the tiles decoded from shared memory (3-bit tiles are 96 B: 32-bit loads straddle 128 B lines)
  constexpr int NV = NTB * TW / 4;
  static_assert(!WL || (!CL && NV <= 32), "wide loads: plain layout, one uint4 per lane");
  uint32_t* stg = reinterpret_cast<uint32_t*>(sm);   // [KW][U][NTB * TW] (WL)
  uint32_t word[U][NTB];   // the tiles of the next iteration (WL: v, staged before use)
  uint4 v[U];
  auto fetch = [&](int base) {
    if constexpr (WL) {
#pragma unroll
      for (int i = 0; i < U; i++) {
        const int kt = base + i * KW;
        v[i] = kt < kt1 && lane < NV ? __ldcs(reinterpret_cast<const uint4*>(tr + ((size_t)kt * NT + nt0) * TW) + lane)
                                     : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
#pragma unroll
      for (int i = 0; i < U; i++) {
        const int kt = base + i * KW;
#pragma unroll
        for (int j = 0; j < NTB; j++)
          word[i][j] = kt < kt1 && (TW == 32 || lane < TW)
                           ? __ldcs(tr + (CL ? (((size_t)(nt0 / NTB) * KT + kt) * NTB + j) : ((size_t)kt * NT + nt0 + j)) * TW + lane)
                           : 0u;
      }
    }
  };
  fetch(kt0 + w);
  if constexpr (EARLY) pdl_wait();   // the activations (xh) and z come from / go to the step's other kernels
  for (int base = kt0 + w; base < kt1; base += KW * U) {
    uint32_t cur[U][NTB];
    if constexpr (WL) {
      __syncwarp();   // the previous iteration's reads of the stage are done
#pragma unroll
      for (int i = 0; i < U; i++)
        if (lane < NV) reinterpret_cast<uint4*>(stg + ((size_t)w * U + i) * NTB * TW)[lane] = v[i];
      __syncwarp();
    } else {
#pragma unroll
      for (int i = 0; i < U; i++)
#pragma unroll
        for (int j = 0; j < NTB; j++) cur[i][j] = word[i][j];
    }
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KW;
      if (kt >= kt1) break;
      const int k0 = kt * 16 + 2 * t;
      uint32_t a[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        if (mt >= mts) break;
        a[mt][0] = *reinterpret_cast<const uint32_t*>(xr[mt][0] + k0);
        a[mt][1] = *reinterpret_cast<const uint32_t*>(xr[mt][1] + k0);
        a[mt][2] = *reinterpret_cast<const uint32_t*>(xr[mt][0] + k0 + 8);
        a[mt][3] = *reinterpret_cast<const uint32_t*>(xr[mt][1] + k0 + 8);
      }
#pragma unroll
      for (int j = 0; j < NTB; j++) {
        uint32_t b[4];
        if constexpr (WL) tile_frags_smem<BITS>(stg + ((size_t)w * U + i) * NTB * TW + j * TW, lane, b);
        else tile_frags_k<BITS>(cur[i][j], lane, b);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          if (mt >= mts) break;
          mma16816(c[mt][j][0], a[mt], b[0], b[1]);
          mma16816(c[mt][j][1], a[mt], b[2], b[3]);
        }
      }
    }
    if (base + KW * U < kt1) fetch(base + KW * U);
  }
  if constexpr (WL) __syncthreads();   // the stage and red share sm
  float (*red)[MT * NTB * 8][32] = reinterpret_cast<float (*)[MT * NTB * 8][32]>(sm);   // [KW - 1]
  if (w > 0)
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int j = 0; j < NTB; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) red[w - 1][(mt * NTB + j) * 8 + i][lane] = c[mt][j][i >> 2][i & 3];
  __syncthreads();
  if (w > 0) return;
  for (int u = 0; u < KW - 1; u++)
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int j = 0; j < NTB; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[mt][j][i >> 2][i & 3] += red[u][(mt * NTB + j) * 8 + i][lane];
  float* zs = z + ((KS ? (size_t)kp * gridDim.y * M : 0) + (size_t)slot * M + m) * rstride * N;
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int j = 0; j < NTB; j++) {
      const int col = (nt0 + j) * 16 + 2 * t, r0 = 16 * mt + g, r1 = r0 + 8;   // C fragment: rows g / g+8, cols 2t, 2t+1
      if (r0 < rc) {
        *reinterpret_cast<float2*>(zs + (size_t)r0 * N + col) = make_float2(c[mt][j][0][0], c[mt][j][0][1]);
        *reinterpret_cast<float2*>(zs + (size_t)r0 * N + col + 8) = make_float2(c[mt][j][1][0], c[mt][j][1][1]);
      }
      if (r1 < rc) {
        *reinterpret_cast<float2*>(zs + (size_t)r1 * N + col) = make_float2(c[mt][j][0][2], c[mt][j][0][3]);
        *reinterpret_cast<float2*>(zs + (size_t)r1 * N + col + 8) = make_float2(c[mt][j][1][2], c[mt][j][1][3]);
      }
    }
}

// gate / up output transform, clamped SwiGLU, down input transform:
// hd[s][r] = Had(h * su_d), h = silu(min(Had(zg) svg, L)) * clamp(Had(zu) svu, +-L) (h rounded to f16 like the FP4 path)
// z: [slot][2][R][I] fp32 (decode) or [pair][2][I] f16 (prefill, R = 1 per pair).  grid (items), block 32 * I/128
template <class T>
__device__ __forceinline__ void mid_body(const Mat& G, const Mat& U, const Mat& Dn, const T* zg, const T* zu,
                                         __half* hd, float limit) {
  const int lane = threadIdx.x & 31, b = threadIdx.x >> 5, o = b * 128 + 4 * lane;
  float g[4], u[4];
  load4(zg + o, g); load4(zu + o, u);
  fwht128(g, lane); fwht128(u, lane);
  float h[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float gv = fminf(g[j] * G.sv[o + j], limit), uv = fminf(fmaxf(u[j] * U.sv[o + j], -limit), limit);
    h[j] = __half2float(__float2half(gv / (1.f + __expf(-gv)) * uv)) * Dn.su[o + j];
  }
  fwht128(h, lane);
  store4(hd + o, h);
}

template <int R>
static __global__ void mid(const Mat* __restrict__ gate, const Mat* __restrict__ up, const Mat* __restrict__ down,
                    const int* __restrict__ slot_expert, const int* __restrict__ n_slots, int shared_id,
                    const float* __restrict__ z, __half* __restrict__ hd, int I, float limit, const int* __restrict__ cnt) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int slot = blockIdx.x, r = blockIdx.y;   // r: the slot's compact row j
  if (slot >= *n_slots || r >= cnt[slot]) return;
  const int e = slot_expert[slot];
  if (e == shared_id) return;
  const float* zg = z + (((size_t)slot * 2 + 0) * R + r) * I;
  const float* zu = z + (((size_t)slot * 2 + 1) * R + r) * I;
  mid_body(gate[e], up[e], down[e], zg, zu, hd + ((size_t)slot * R + r) * I, limit);
}

// y[r][n] = sum_k w(slot k of row r) * (Had(zd[slot][r]) * sv)[n], slots in row_slot order, shared slot skipped.
// grid (D/128 / 8, R), block 256 (one warp per 128-column block)
template <int R>
static __global__ void __launch_bounds__(256) post(const Mat* __restrict__ down, const int* __restrict__ slot_expert,
                                            int shared_id, const float* __restrict__ zd, const int* __restrict__ row_slot,
                                            const float* __restrict__ slot_w, float* __restrict__ y, int D, int K1,
                                            const int* __restrict__ jpos) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int lane = threadIdx.x & 31, r = blockIdx.y, o = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 128 + 4 * lane;
  float acc[4] = {0, 0, 0, 0};
  for (int k = 0; k < K1; k++) {
    const int s = row_slot[r * K1 + k];
    if (s < 0) continue;
    const int e = slot_expert[s];
    if (e == shared_id) continue;
    float v[4];
    load4(zd + ((size_t)s * R + jpos[r * K1 + k]) * D + o, v);   // the row's compact place in its slot
    fwht128(v, lane);
    const float wt = slot_w[s * R + r];
    const float* sv = down[e].sv + o;
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += wt * v[j] * sv[j];
  }
  store4(y + (size_t)r * D + o, acc);
}

// ---- dense matrices through the slot GEMV (gemv with slot s = mat[s], cnt null: all R rows) ----

// xh[s][r] = Had(x[s][r] * su_s): x rows K apart, slot s's rows xslot apart (0: every slot reads the same rows).
// grid (R, slots, ceil(K / 1024)), block 256 (a warp per 128 elements)
static __global__ void __launch_bounds__(256) had_in_dense(const Mat* __restrict__ mat, const __half* __restrict__ x,
                                                    size_t xslot, int R, int K, __half* __restrict__ xh) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const __half* xr = x + s * xslot + (size_t)r * K;
  for (int kb = blockIdx.z * 8 + w; kb < K / 128; kb += 8 * gridDim.z) {
    const float* su = mat[s].su + kb * 128 + 4 * lane;
    float v[4];
    load4(xr + kb * 128 + 4 * lane, v);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= su[j];
    fwht128(v, lane);
    store4(xh + ((size_t)s * R + r) * K + kb * 128 + 4 * lane, v);
  }
}

// y[s][r] = Had(z[s][r]) * sv_s (z: gemv's output [kparts][slot][R][N], the K parts summed in order).
// grid (R, slots, ceil(N / 1024)), block 256 (a warp per 128 columns)
static __global__ void __launch_bounds__(256) had_out_dense(const Mat* __restrict__ mat, const float* __restrict__ z,
                                                     int R, int N, float* __restrict__ y, int kparts = 1) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int r = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const size_t part = (size_t)gridDim.y * R * N;
  for (int nb = blockIdx.z * 8 + w; nb < N / 128; nb += 8 * gridDim.z) {
    const size_t o = ((size_t)s * R + r) * N + nb * 128 + 4 * lane;
    float v[4];
    load4(z + o, v);
    for (int kp = 1; kp < kparts; kp++) {
      float u[4];
      load4(z + kp * part + o, u);
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] += u[j];
    }
    fwht128(v, lane);
    const float* sv = mat[s].sv + nb * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= sv[j];
    store4(y + o, v);
  }
}

// ================================ prefill (pairs grouped per expert) ================================

// xh[p][m][K] = Had(x[row(p)] * su_m) (up null: gate's alone, xh[p][K]).  grid npairs, block 256
static __global__ void __launch_bounds__(256) had_in_pairs(const Mat* __restrict__ gate, const Mat* __restrict__ up,
                                                    const int* __restrict__ pair_e, int K1, int shared_id,
                                                    const __half* __restrict__ x, __half* __restrict__ xh, int K) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int p = blockIdx.x, e = pair_e[p];
  if (e == shared_id) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, KB = K / 128, nm = up ? 2 : 1;
  const __half* xr = x + (size_t)(p / K1) * K;
  for (int it = w; it < nm * KB; it += 8) {
    const int m = it / KB, kb = it % KB;
    const float* su = (m ? up : gate)[e].su + kb * 128 + 4 * lane;
    float v[4];
    load4(xr + kb * 128 + 4 * lane, v);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= su[j];
    fwht128(v, lane);
    store4(xh + ((size_t)p * nm + m) * K + kb * 128 + 4 * lane, v);
  }
}

// grouped GEMM: z[p][m][N] (f16) = xh[p][m][K] . Q_m(e) for the <= 64 pairs of group blockIdx.y (one expert).
// One block = one 16-column n-tile of matrix m = blockIdx.x / NT, KW warps split K; the tile is decoded once per
// k-tile and reused for up to 4 16-row chunks.  grid (M * N/16, max_groups), block KW*32
constexpr int PF_ROWS = 64;
static __global__ void __launch_bounds__(KW * 32) gemm_groups(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                       const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                       const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                       const int* __restrict__ pair_list, int shared_id,
                                                       const __half* __restrict__ xh, __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  const int NT = N / 16, KT = K / 16, M = mat1 ? 2 : 1;
  const int m = blockIdx.x / NT, nt = blockIdx.x % NT;
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr;
  const int cnt = group_cnt[gi], off = group_off[gi], nch = (cnt + 15) / 16;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const __half* xr[4][2];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int i0 = c * 16 + g, i1 = i0 + 8;
    xr[c][0] = xh + ((size_t)pair_list[off + (i0 < cnt ? i0 : 0)] * M + m) * K;
    xr[c][1] = xh + ((size_t)pair_list[off + (i1 < cnt ? i1 : 0)] * M + m) * K;
  }
  float acc[4][2][4];   // [row chunk][left / right 8 columns][C fragment]
#pragma unroll
  for (int c = 0; c < 4; c++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[c][0][i] = acc[c][1][i] = 0.f;
  constexpr int U = 4;
  for (int base = w; base < KT; base += KW * U) {
    uint32_t word[U];
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KW;
      word[i] = kt < KT ? __ldg(tr + ((size_t)kt * NT + nt) * 32 + lane) : 0u;
    }
#pragma unroll
    for (int i = 0; i < U; i++) {
      const int kt = base + i * KW;
      if (kt >= KT) break;
      uint32_t b[4];
      tile_frags(word[i], lane, b);
      const int k0 = kt * 16 + 2 * t;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        if (c >= nch) break;
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(xr[c][0] + k0);
        a[1] = *reinterpret_cast<const uint32_t*>(xr[c][1] + k0);
        a[2] = *reinterpret_cast<const uint32_t*>(xr[c][0] + k0 + 8);
        a[3] = *reinterpret_cast<const uint32_t*>(xr[c][1] + k0 + 8);
        mma16816(acc[c][0], a, b[0], b[1]);
        mma16816(acc[c][1], a, b[2], b[3]);
      }
    }
  }
  __shared__ float red[KW - 1][32][32];
  if (w > 0)
    for (int c = 0; c < 4; c++)
      for (int i = 0; i < 8; i++) red[w - 1][c * 8 + i][lane] = acc[c][i >> 2][i & 3];
  __syncthreads();
  if (w > 0) return;
  for (int u = 0; u < KW - 1; u++)
    for (int c = 0; c < 4; c++)
      for (int i = 0; i < 8; i++) acc[c][i >> 2][i & 3] += red[u][c * 8 + i][lane];
  const int col = nt * 16 + 2 * t;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int i0 = c * 16 + g, i1 = i0 + 8;
    if (i0 < cnt) {
      __half* zr = z + ((size_t)pair_list[off + i0] * M + m) * N + col;
      *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][0][0], acc[c][0][1]);
      *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][1][0], acc[c][1][1]);
    }
    if (i1 < cnt) {
      __half* zr = z + ((size_t)pair_list[off + i1] * M + m) * N + col;
      *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][0][2], acc[c][0][3]);
      *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][1][2], acc[c][1][3]);
    }
  }
}

// Tiled grouped GEMM (prefill): block = the <= ROWS pairs of group blockIdx.y x NW*NPW n-tiles of matrix m; warp w owns
// NPW n-tiles over all of K (no split-K; the staged A rows serve NW*NPW n-tiles). The pairs' xh rows are staged in shared memory in k slabs of 64 (cp.async, double
// buffered), A fragments come from ldmatrix, each warp decodes its own tile per k-tile into B fragments and runs up to
// ROWS/16 row chunks x 2 mma on it (dynamic smem g2_smem<ROWS>()).  grid (M * N/16 / (NW*NPW), max_groups), block NW*32
constexpr int G2_KS = 64, G2_LD = G2_KS + 8;   // k slab, padded smem row (halves): ldmatrix rows hit distinct banks
__device__ __forceinline__ void cp16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(g));
}
template <int ROWS = 64, int NW = 4, int NPW = 1, int KS = G2_KS, int ST = 2, bool FULL = false>
static __global__ void __launch_bounds__(NW * 32) gemm_groups2(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                        const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                        const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                        const int* __restrict__ pair_list, int shared_id,
                                                        const __half* __restrict__ xh, __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  const int NT = N / 16, KT = K / 16, M = mat1 ? 2 : 1, NB = NT / (NW * NPW);
  const int m = blockIdx.x / NB, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int nt = ((blockIdx.x % NB) * NW + w) * NPW;   // the warp's first n-tile
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr + (size_t)nt * 32 + lane;
  const int cnt = group_cnt[gi], off = group_off[gi], nch = (cnt + 15) / 16;
  extern __shared__ __align__(16) unsigned char g2_smem[];
  auto As = reinterpret_cast<__half (*)[ROWS][(KS + 8)]>(g2_smem);   // [ST][ROWS][KS + 8]
  __shared__ int rows[ROWS];
  for (int i = threadIdx.x; i < ROWS; i += NW * 32) rows[i] = pair_list[off + (i < cnt ? i : 0)];
  __syncthreads();
  const int nslab = K / KS;
  auto load = [&](int sl, int buf) {   // 64 rows x 64 halves = 512 16-byte pieces
    for (int i = threadIdx.x; i < ROWS * KS / 8; i += NW * 32) {
      const int r = i / (KS / 8), c = i % (KS / 8);
      if (FULL || r < nch * 16) cp16(&As[buf][r][c * 8], xh + ((size_t)rows[r] * M + m) * K + sl * KS + c * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  constexpr int CH = ROWS / 16;
  float acc[CH][NPW][2][4] = {};
  uint32_t word[KS / 16][NPW], nxt[KS / 16][NPW];
#pragma unroll
  for (int i = 0; i < KS / 16; i++)
#pragma unroll
    for (int j = 0; j < NPW; j++) word[i][j] = __ldcs(tr + ((size_t)i * NT + j) * 32);
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {   // prologue: slabs 0 .. ST-2 in flight
    if (i < nslab) load(i, i);
    else asm volatile("cp.async.commit_group;");
  }
  // ldmatrix.x4 source row / column of this lane: matrices (rows 0-7, k 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15)
  const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lk = 8 * (lane >> 4);
  for (int sl = 0; sl < nslab; sl++) {
    const int buf = sl % ST;
    asm volatile("cp.async.wait_group %0;" :: "n"(ST - 2));   // slab sl has landed (this thread's part)
    __syncthreads();   // everyone's part; and every warp is done with the buffer the next load overwrites
    if (sl + ST - 1 < nslab) load(sl + ST - 1, (sl + ST - 1) % ST);
    else asm volatile("cp.async.commit_group;");
    if (sl + 1 < nslab) {
#pragma unroll
      for (int i = 0; i < KS / 16; i++)
#pragma unroll
        for (int j = 0; j < NPW; j++) nxt[i][j] = __ldcs(tr + ((size_t)((sl + 1) * (KS / 16) + i) * NT + j) * 32);
    }
#pragma unroll
    for (int kk = 0; kk < KS / 16; kk++) {
      uint32_t b[NPW][4];
#pragma unroll
      for (int j = 0; j < NPW; j++) tile_frags(word[kk][j], lane, b[j]);
#pragma unroll
      for (int c = 0; c < CH; c++) {
        if (!FULL && c >= nch) break;   // FULL: every chunk (no data-dependent branch; padded rows are discarded)
        uint32_t a[4];
        const unsigned addr = (unsigned)__cvta_generic_to_shared(&As[buf][c * 16 + lr][kk * 16 + lk]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          mma16816(acc[c][j][0], a, b[j][0], b[j][1]);
          mma16816(acc[c][j][1], a, b[j][2], b[j][3]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < KS / 16; i++)
#pragma unroll
      for (int j = 0; j < NPW; j++) word[i][j] = nxt[i][j];
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    const int col = (nt + j) * 16 + 2 * t;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int i0 = c * 16 + g, i1 = i0 + 8;
      if (i0 < cnt) {
        __half* zr = z + ((size_t)rows[i0] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][0], acc[c][j][0][1]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][0], acc[c][j][1][1]);
      }
      if (i1 < cnt) {
        __half* zr = z + ((size_t)rows[i1] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][2], acc[c][j][0][3]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][2], acc[c][j][1][3]);
      }
    }
  }
}

// As gemm_groups2, with the weight tiles in the same cp.async pipeline (ST stages of A rows + the block's NW*NPW
// tiles per k-tile in shared memory): the weight stream is ST-1 slabs ahead instead of one, and no registers hold it.
// grid (M * N/16 / (NW*NPW), max_groups), block NW*32, smem g4_smem<ROWS, NW*NPW, KS, ST>()
template <int ROWS, int NTB, int KS, int ST> constexpr int g4_smem() { return ST * (ROWS * (KS + 8) * 2 + KS / 16 * NTB * 128); }
template <int BITS, int ROWS, int NW, int NPW, int KS, int ST>
__device__ __forceinline__ void gemm_groups4_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int gi, int e,
                                                  const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                  const int* __restrict__ pair_list, const __half* __restrict__ xh,
                                                  __half* __restrict__ z, int K, int N);

template <int ROWS = 64, int NW = 8, int NPW = 2, int KS = 64, int ST = 4>
static __global__ void __launch_bounds__(NW * 32) gemm_groups4(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                        const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                        const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                        const int* __restrict__ pair_list, int shared_id,
                                                        const __half* __restrict__ xh, __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  if (mat0[e].bits == 3)
    gemm_groups4_body<3, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, z, K, N);
  else if (mat0[e].bits == 2)
    gemm_groups4_body<2, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, z, K, N);
  else if (mat0[e].bits == 25)
    gemm_groups4_body<25, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, z, K, N);
  else if (mat0[e].bits == 35)
    gemm_groups4_body<35, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, z, K, N);
  else gemm_groups4_body<4, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, z, K, N);
}

// the tile stage keeps 32 words per tile (TW used); a lane reads its words from shared memory
template <int BITS, int ROWS, int NW, int NPW, int KS, int ST>
__device__ __forceinline__ void gemm_groups4_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int gi, int e,
                                                  const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                  const int* __restrict__ pair_list, const __half* __restrict__ xh,
                                                  __half* __restrict__ z, int K, int N) {
  constexpr int NTB = NW * NPW, KK = KS / 16, CH = ROWS / 16, TW = tile_words<BITS>();
  constexpr int A_B = ROWS * (KS + 8) * 2, STAGE = A_B + KK * NTB * 128;
  const int NT = N / 16, M = mat1 ? 2 : 1, NB = NT / NTB;
  const int m = blockIdx.x / NB, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int nt0 = (blockIdx.x % NB) * NTB;   // the block's first n-tile; warp w owns nt0 + w*NPW ..
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr;
  const int cnt = group_cnt[gi], off = group_off[gi], nch = (cnt + 15) / 16;
  extern __shared__ __align__(16) unsigned char g4_raw[];
  __shared__ int rows[ROWS];
  for (int i = threadIdx.x; i < ROWS; i += NW * 32) rows[i] = pair_list[off + (i < cnt ? i : 0)];
  __syncthreads();
  const int nslab = K / KS;
  auto A = [&](int buf) { return reinterpret_cast<__half (*)[KS + 8]>(g4_raw + buf * STAGE); };
  auto Wt = [&](int buf) { return reinterpret_cast<uint32_t (*)[NTB][32]>(g4_raw + buf * STAGE + A_B); };
  auto load = [&](int sl, int buf) {
    __half (*As)[KS + 8] = A(buf);
    for (int i = threadIdx.x; i < nch * 16 * KS / 8; i += NW * 32) {   // only the group's 16-row chunks
      const int r = i / (KS / 8), c = i % (KS / 8);
      cp16(&As[r][c * 8], xh + ((size_t)rows[r] * M + m) * K + sl * KS + c * 8);
    }
    uint32_t (*Ws)[NTB][32] = Wt(buf);
    constexpr int PC = TW / 4;   // 16-byte pieces per tile
    for (int i = threadIdx.x; i < KK * NTB * PC; i += NW * 32) {
      const int kt = i / (NTB * PC), t = (i / PC) % NTB, pc = i % PC;
      cp16(&Ws[kt][t][pc * 4], tr + ((size_t)(sl * KK + kt) * NT + nt0 + t) * TW + pc * 4);
    }
    asm volatile("cp.async.commit_group;");
  };
  float acc[CH][NPW][2][4] = {};
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nslab) load(i, i);
    else asm volatile("cp.async.commit_group;");
  }
  const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lk = 8 * (lane >> 4);
  for (int sl = 0; sl < nslab; sl++) {
    const int buf = sl % ST;
    asm volatile("cp.async.wait_group %0;" :: "n"(ST - 2));
    __syncthreads();
    if (sl + ST - 1 < nslab) load(sl + ST - 1, (sl + ST - 1) % ST);
    else asm volatile("cp.async.commit_group;");
    __half (*As)[KS + 8] = A(buf);
    uint32_t (*Ws)[NTB][32] = Wt(buf);
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      uint32_t b[NPW][4];
#pragma unroll
      for (int j = 0; j < NPW; j++) tile_frags_smem<BITS>(Ws[kk][w * NPW + j], lane, b[j]);
#pragma unroll
      for (int c = 0; c < CH; c++) {
        if (c >= nch) break;   // the group's rows end here (uniform per block)
        uint32_t a[4];
        const unsigned addr = (unsigned)__cvta_generic_to_shared(&As[c * 16 + lr][kk * 16 + lk]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          mma16816(acc[c][j][0], a, b[j][0], b[j][1]);
          mma16816(acc[c][j][1], a, b[j][2], b[j][3]);
        }
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    const int col = (nt0 + w * NPW + j) * 16 + 2 * t;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int i0 = c * 16 + g, i1 = i0 + 8;
      if (i0 < cnt) {
        __half* zr = z + ((size_t)rows[i0] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][0], acc[c][j][0][1]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][0], acc[c][j][1][1]);
      }
      if (i1 < cnt) {
        __half* zr = z + ((size_t)rows[i1] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][2], acc[c][j][0][3]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][2], acc[c][j][1][3]);
      }
    }
  }
}

#ifndef G5_PF
#define G5_PF 8   // gemm_groups5: weight slabs prefetched into L2 ahead of the cp.async pipeline (0: none)
#endif
// gemm_groups4 with the group's 16-row chunk count NCH a template parameter (no branches in the unrolled loops) and
// all of a k-tile's A fragments loaded before its MMAs (gemm_groups5)
template <int BITS, int ROWS, int NW, int NPW, int KS, int ST, int NCH>
__device__ __forceinline__ void gemm_groups5_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int gi, int e,
                                                  const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                  const int* __restrict__ pair_list, const __half* __restrict__ xh, int* rows,
                                                  __half* __restrict__ z, int K, int N) {
  constexpr int NTB = NW * NPW, KK = KS / 16, CH = ROWS / 16, TW = 8 * BITS;
  constexpr int A_B = ROWS * (KS + 8) * 2, STAGE = A_B + KK * NTB * 128;
  const int NT = N / 16, M = mat1 ? 2 : 1, NB = (NT + NTB - 1) / NTB;   // a last block may be partial
  const int m = blockIdx.x / NB, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int nt0 = (blockIdx.x % NB) * NTB;   // the block's first n-tile; warp w owns nt0 + w*NPW ..
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr;
  const int cnt = group_cnt[gi], off = group_off[gi];
  extern __shared__ __align__(16) unsigned char g4_raw[];
  for (int i = threadIdx.x; i < ROWS; i += NW * 32) rows[i] = pair_list[off + (i < cnt ? i : 0)];
  __syncthreads();
  const int nslab = K / KS;
  auto A = [&](int buf) { return reinterpret_cast<__half (*)[KS + 8]>(g4_raw + buf * STAGE); };
  auto Wt = [&](int buf) { return reinterpret_cast<uint32_t (*)[NTB][32]>(g4_raw + buf * STAGE + A_B); };
  auto load = [&](int sl, int buf) {
    __half (*As)[KS + 8] = A(buf);
    for (int i = threadIdx.x; i < NCH * 16 * KS / 8; i += NW * 32) {   // only the group's 16-row chunks
      const int r = i / (KS / 8), c = i % (KS / 8);
      cp16(&As[r][c * 8], xh + ((size_t)rows[r] * M + m) * K + sl * KS + c * 8);
    }
    uint32_t (*Ws)[NTB][32] = Wt(buf);
    constexpr int PC = TW / 4;   // 16-byte pieces per tile
    for (int i = threadIdx.x; i < KK * NTB * PC; i += NW * 32) {
      const int kt = i / (NTB * PC), t = (i / PC) % NTB, pc = i % PC;
      if (nt0 + t < NT) cp16(&Ws[kt][t][pc * 4], tr + ((size_t)(sl * KK + kt) * NT + nt0 + t) * TW + pc * 4);
    }
    if (G5_PF > 0 && sl + G5_PF < nslab)   // the weight tiles G5_PF slabs ahead into L2 (one 128 B line per thread)
      for (int i = threadIdx.x; i < KK * NTB * TW * 4 / 128; i += NW * 32) {
        const int kt = i / (NTB * TW * 4 / 128), rem = i % (NTB * TW * 4 / 128);
        const uint32_t* q = tr + ((size_t)((sl + G5_PF) * KK + kt) * NT + nt0) * TW + rem * 32;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(q));
      }
    asm volatile("cp.async.commit_group;");
  };
  float acc[NCH][NPW][2][4] = {};
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nslab) load(i, i);
    else asm volatile("cp.async.commit_group;");
  }
  const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lk = 8 * (lane >> 4);
  for (int sl = 0; sl < nslab; sl++) {
    const int buf = sl % ST;
    asm volatile("cp.async.wait_group %0;" :: "n"(ST - 2));
    __syncthreads();
    if (sl + ST - 1 < nslab) load(sl + ST - 1, (sl + ST - 1) % ST);
    else asm volatile("cp.async.commit_group;");
    __half (*As)[KS + 8] = A(buf);
    uint32_t (*Ws)[NTB][32] = Wt(buf);
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      uint32_t b[NPW][4];
#pragma unroll
      for (int j = 0; j < NPW; j++) tile_frags_smem<BITS>(Ws[kk][w * NPW + j], lane, b[j]);
      uint32_t a[NCH][4];
#pragma unroll
      for (int c = 0; c < NCH; c++) {
        const unsigned addr = (unsigned)__cvta_generic_to_shared(&As[c * 16 + lr][kk * 16 + lk]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[c][0]), "=r"(a[c][1]), "=r"(a[c][2]), "=r"(a[c][3]) : "r"(addr));
      }
#pragma unroll
      for (int c = 0; c < NCH; c++)
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          mma16816(acc[c][j][0], a[c], b[j][0], b[j][1]);
          mma16816(acc[c][j][1], a[c], b[j][2], b[j][3]);
        }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    if (nt0 + w * NPW + j >= NT) break;   // beyond a partial block's tiles (their MMAs ran on stale tiles)
    const int col = (nt0 + w * NPW + j) * 16 + 2 * t;
#pragma unroll
    for (int c = 0; c < NCH; c++) {
      const int i0 = c * 16 + g, i1 = i0 + 8;
      if (i0 < cnt) {
        __half* zr = z + ((size_t)rows[i0] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][0], acc[c][j][0][1]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][0], acc[c][j][1][1]);
      }
      if (i1 < cnt) {
        __half* zr = z + ((size_t)rows[i1] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][2], acc[c][j][0][3]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][2], acc[c][j][1][3]);
      }
    }
  }
}


template <int ROWS = 128, int NW = 8, int NPW = 1, int KS = 64, int ST = 4>
static __global__ void __launch_bounds__(NW * 32) gemm_groups5(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                        const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                        const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                        const int* __restrict__ pair_list, int shared_id,
                                                        const __half* __restrict__ xh, __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  __shared__ int rows[ROWS];
  const int nch = (group_cnt[gi] + 15) / 16, bits = mat0[e].bits;
#define VE_G5(B, C) gemm_groups5_body<B, ROWS, NW, NPW, KS, ST, C>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xh, rows, z, K, N)
#define VE_G5B(B)                                                                                                        \
  switch (nch) {                                                                                                         \
    case 1: VE_G5(B, 1); break; case 2: VE_G5(B, (ROWS >= 32 ? 2 : 1)); break;                                          \
    case 3: VE_G5(B, (ROWS >= 48 ? 3 : 1)); break; case 4: VE_G5(B, (ROWS >= 64 ? 4 : 1)); break;                       \
    case 5: VE_G5(B, (ROWS >= 80 ? 5 : 1)); break; case 6: VE_G5(B, (ROWS >= 96 ? 6 : 1)); break;                       \
    case 7: VE_G5(B, (ROWS >= 112 ? 7 : 1)); break; default: VE_G5(B, (ROWS >= 128 ? 8 : ROWS / 16)); break;            \
  }
  if (bits == 3) { VE_G5B(3) } else if (bits == 2) { VE_G5B(2) } else if (bits == 25) { VE_G5B(25) } else if (bits == 35) { VE_G5B(35) } else { VE_G5B(4) }
#undef VE_G5B
#undef VE_G5
}

// ---- FP8 prefill GEMM (lossy, fast prefill): A rows in e4m3 with one fp32 scale per row, the trellis weights decoded
// to f16 fragments and rounded to e4m3, m16n8k32 e4m3 MMAs (twice the f16 rate) ----

__device__ __forceinline__ uint32_t f16x2_e4m3x2(uint32_t h2) {   // -> 2 bytes (low half -> low byte)
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}

// one n8 half of a 16x16 tile: the lane's f16 B fragment pairs lo (k 2t, 2t+1) and hi (k 2t+8, 2t+9) -> its e4m3 B
// fragment of k 4t..4t+3 (m16n8k32 layout), gathered from the lanes of its quad
__device__ __forceinline__ uint32_t frag_f8(uint32_t lo, uint32_t hi, int lane) {
  const uint32_t p = f16x2_e4m3x2(lo) | (f16x2_e4m3x2(hi) << 16);
  const int t = lane & 3, sa = (lane & ~3) | ((2 * t) & 3);
  const uint32_t va = __shfl_sync(0xffffffffu, p, sa), vb = __shfl_sync(0xffffffffu, p, sa + 1);
  return t < 2 ? (va & 0xFFFFu) | (vb << 16) : (va >> 16) | (vb & 0xFFFF0000u);
}

// the block-scaled form (scales 2^0): GB10 runs it at twice the f16 rate, the plain e4m3 MMA does not
__device__ __forceinline__ void mma_f8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7F7F7F7Fu), "h"((uint16_t)0),
                 "h"((uint16_t)0), "r"(0x7F7F7F7Fu), "h"((uint16_t)0), "h"((uint16_t)0));
}

// As gemm_groups4 with A in e4m3: xq [pair rows * M][K] bytes, xs [pair rows * M] fp32 row scales; z = f16 (acc * scale).
// grid (M * N/16 / (NW*NPW), max_groups), block NW*32, smem g4f8_smem<ROWS, NW*NPW, KS, ST>()
template <int ROWS, int NTB, int KS, int ST> constexpr int g4f8_smem() { return ST * (ROWS * (KS + 16) + KS / 16 * NTB * 128); }
template <int BITS, int ROWS, int NW, int NPW, int KS, int ST>
__device__ __forceinline__ void gemm_groups4_f8_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int gi, int e,
                                                     const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                     const int* __restrict__ pair_list, const uint8_t* __restrict__ xq,
                                                     const float* __restrict__ xs, __half* __restrict__ z, int K, int N);

template <int ROWS = 64, int NW = 8, int NPW = 2, int KS = 64, int ST = 4>
static __global__ void __launch_bounds__(NW * 32) gemm_groups4_f8(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1,
                                                           const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                           const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                           const int* __restrict__ pair_list, int shared_id,
                                                           const uint8_t* __restrict__ xq, const float* __restrict__ xs,
                                                           __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  if (mat0[e].bits == 3)
    gemm_groups4_f8_body<3, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xq, xs, z, K, N);
  else if (mat0[e].bits == 2)
    gemm_groups4_f8_body<2, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xq, xs, z, K, N);
  else if (mat0[e].bits == 25)
    gemm_groups4_f8_body<25, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xq, xs, z, K, N);
  else if (mat0[e].bits == 35)
    gemm_groups4_f8_body<35, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xq, xs, z, K, N);
  else gemm_groups4_f8_body<4, ROWS, NW, NPW, KS, ST>(mat0, mat1, gi, e, group_off, group_cnt, pair_list, xq, xs, z, K, N);
}

template <int BITS, int ROWS, int NW, int NPW, int KS, int ST>
__device__ __forceinline__ void gemm_groups4_f8_body(const Mat* __restrict__ mat0, const Mat* __restrict__ mat1, int gi, int e,
                                                     const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                     const int* __restrict__ pair_list, const uint8_t* __restrict__ xq,
                                                     const float* __restrict__ xs, __half* __restrict__ z, int K, int N) {
  static_assert(KS % 32 == 0, "k32 MMAs");
  constexpr int NTB = NW * NPW, KK = KS / 16, CH = ROWS / 16, LDA = KS + 16, TW = tile_words<BITS>();
  constexpr int A_B = ROWS * LDA, STAGE = A_B + KK * NTB * 128;
  const int NT = N / 16, M = mat1 ? 2 : 1, NB = NT / NTB;
  const int m = blockIdx.x / NB, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int nt0 = (blockIdx.x % NB) * NTB;
  const uint32_t* __restrict__ tr = (m ? mat1 : mat0)[e].tr;
  const int cnt = group_cnt[gi], off = group_off[gi];
  extern __shared__ __align__(16) unsigned char g4f8_raw[];
  __shared__ int rows[ROWS];
  for (int i = threadIdx.x; i < ROWS; i += NW * 32) rows[i] = pair_list[off + (i < cnt ? i : 0)];
  __syncthreads();
  const int nslab = K / KS;
  auto A = [&](int buf) { return reinterpret_cast<uint8_t (*)[LDA]>(g4f8_raw + buf * STAGE); };
  auto Wt = [&](int buf) { return reinterpret_cast<uint32_t (*)[NTB][32]>(g4f8_raw + buf * STAGE + A_B); };
  auto load = [&](int sl, int buf) {
    uint8_t (*As)[LDA] = A(buf);
    for (int i = threadIdx.x; i < ROWS * KS / 16; i += NW * 32) {
      const int r = i / (KS / 16), c = i % (KS / 16);
      cp16(&As[r][c * 16], xq + ((size_t)rows[r] * M + m) * K + sl * KS + c * 16);
    }
    uint32_t (*Ws)[NTB][32] = Wt(buf);
    constexpr int PC = TW / 4;   // 16-byte pieces per tile
    for (int i = threadIdx.x; i < KK * NTB * PC; i += NW * 32) {
      const int kt = i / (NTB * PC), t = (i / PC) % NTB, pc = i % PC;
      cp16(&Ws[kt][t][pc * 4], tr + ((size_t)(sl * KK + kt) * NT + nt0 + t) * TW + pc * 4);
    }
    asm volatile("cp.async.commit_group;");
  };
  float acc[CH][NPW][2][4] = {};
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nslab) load(i, i);
    else asm volatile("cp.async.commit_group;");
  }
  const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lk = 16 * (lane >> 4);
  for (int sl = 0; sl < nslab; sl++) {
    const int buf = sl % ST;
    asm volatile("cp.async.wait_group %0;" :: "n"(ST - 2));
    __syncthreads();
    if (sl + ST - 1 < nslab) load(sl + ST - 1, (sl + ST - 1) % ST);
    else asm volatile("cp.async.commit_group;");
    uint8_t (*As)[LDA] = A(buf);
    uint32_t (*Ws)[NTB][32] = Wt(buf);
#pragma unroll
    for (int k2 = 0; k2 < KK / 2; k2++) {
      uint32_t b[NPW][4];   // per n-tile: left n8 (k 0-15, k 16-31), right n8 (k 0-15, k 16-31)
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        uint32_t f0[4], f1[4];
        tile_frags_smem<BITS>(Ws[2 * k2][w * NPW + j], lane, f0);
        tile_frags_smem<BITS>(Ws[2 * k2 + 1][w * NPW + j], lane, f1);
        b[j][0] = frag_f8(f0[0], f0[1], lane); b[j][1] = frag_f8(f1[0], f1[1], lane);
        b[j][2] = frag_f8(f0[2], f0[3], lane); b[j][3] = frag_f8(f1[2], f1[3], lane);
      }
#pragma unroll
      for (int c = 0; c < CH; c++) {
        uint32_t a[4];
        const unsigned addr = (unsigned)__cvta_generic_to_shared(&As[c * 16 + lr][k2 * 32 + lk]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          mma_f8(acc[c][j][0], a, b[j][0], b[j][1]);
          mma_f8(acc[c][j][1], a, b[j][2], b[j][3]);
        }
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    const int i0 = c * 16 + g, i1 = i0 + 8;
    const float s0 = i0 < cnt ? xs[(size_t)rows[i0] * M + m] : 0.f, s1 = i1 < cnt ? xs[(size_t)rows[i1] * M + m] : 0.f;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int col = (nt0 + w * NPW + j) * 16 + 2 * t;
      if (i0 < cnt) {
        __half* zr = z + ((size_t)rows[i0] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][0] * s0, acc[c][j][0][1] * s0);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][0] * s0, acc[c][j][1][1] * s0);
      }
      if (i1 < cnt) {
        __half* zr = z + ((size_t)rows[i1] * M + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][2] * s1, acc[c][j][0][3] * s1);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][2] * s1, acc[c][j][1][3] * s1);
      }
    }
  }
}

// f16 rows [n][K] -> e4m3 rows + fp32 scale (amax / 448) per row.  grid n, block 256 (K % 2048 == 0 or K <= 2048)
static __global__ void __launch_bounds__(256) quant_rows_f8(const __half* __restrict__ x, int K, uint8_t* __restrict__ q,
                                                     float* __restrict__ s) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const __half* xr = x + (size_t)blockIdx.x * K;
  float amax = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(xr + i);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) { const float2 f = __half22float2(h[j]); amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y))); }
  }
  __shared__ float red[8];
#pragma unroll
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = red[0];
#pragma unroll
  for (int i = 1; i < 8; i++) amax = fmaxf(amax, red[i]);
  const float sc = amax > 0.f ? amax / 448.f : 1.f, inv = 1.f / sc;   // fp32: 1 / sc can exceed the f16 range
  if (threadIdx.x == 0) s[blockIdx.x] = sc;
  auto cvt = [inv](__half2 h) {   // -> 2 e4m3 bytes, low half -> low byte
    const float2 f = __half22float2(h);
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(f.y * inv), "f"(f.x * inv));
    return (uint32_t)r;
  };
  for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(xr + i);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    uint2 o;
    o.x = cvt(h[0]) | (cvt(h[1]) << 16);
    o.y = cvt(h[2]) | (cvt(h[3]) << 16);
    *reinterpret_cast<uint2*>(q + (size_t)blockIdx.x * K + i) = o;
  }
}

template <int ROWS, int KS = G2_KS, int ST = 2> constexpr int g2_smem() { return ST * ROWS * (KS + 8) * 2; }

// gate / up GEMM with the input transform fused (prefill): A rows = Had128(x[row(pair)] * su_m(e)) computed per 128-wide
// k slab while staging (one warp per row: 4 values per lane, in-warp FWHT), so no per-pair xh buffer is written.
// x [rows][K] f16, pair p -> row p / K1.  grid (2 * N/16 / (NW*NPW), max_groups), block NW*32, smem g3_smem<ROWS>()
constexpr int G3_KS = 128, G3_LD = G3_KS + 8;
template <int ROWS> constexpr int g3_smem() { return 2 * ROWS * G3_LD * 2; }
template <int ROWS = 64, int NW = 8, int NPW = 2>
static __global__ void __launch_bounds__(NW * 32) gemm_groups_xin(const Mat* __restrict__ gate, const Mat* __restrict__ up,
                                                           const int* __restrict__ n_groups, const int* __restrict__ group_expert,
                                                           const int* __restrict__ group_off, const int* __restrict__ group_cnt,
                                                           const int* __restrict__ pair_list, int K1, int shared_id,
                                                           const __half* __restrict__ x, __half* __restrict__ z, int K, int N) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int gi = blockIdx.y;
  if (gi >= *n_groups) return;
  const int e = group_expert[gi];
  if (e == shared_id) return;
  const int NT = N / 16, NB = NT / (NW * NPW);
  const int m = blockIdx.x / NB, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int nt = ((blockIdx.x % NB) * NW + w) * NPW;
  const Mat& W = (m ? up : gate)[e];
  const uint32_t* __restrict__ tr = W.tr + (size_t)nt * 32 + lane;
  const int cnt = group_cnt[gi], off = group_off[gi], nch = (cnt + 15) / 16;
  extern __shared__ __align__(16) unsigned char g3_raw[];
  auto As = reinterpret_cast<__half (*)[ROWS][G3_LD]>(g3_raw);   // [2][ROWS][G3_LD]
  __shared__ int prow[ROWS], xrow[ROWS];
  for (int i = threadIdx.x; i < ROWS; i += NW * 32) { const int p = pair_list[off + (i < cnt ? i : 0)]; prow[i] = p; xrow[i] = p / K1; }
  __syncthreads();
  constexpr int CH = ROWS / 16, KK = G3_KS / 16;
  float acc[CH][NPW][2][4] = {};
  const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lk = 8 * (lane >> 4);
  for (int sl = 0; sl < K / G3_KS; sl++) {
    const int buf = sl & 1;
    uint32_t word[KK][NPW];
#pragma unroll
    for (int i = 0; i < KK; i++)
#pragma unroll
      for (int j = 0; j < NPW; j++) word[i][j] = __ldcs(tr + ((size_t)(sl * KK + i) * NT + j) * 32);
    float su[4];
    load4(W.su + sl * G3_KS + 4 * lane, su);
    for (int r = w; r < nch * 16; r += NW) {   // stage: Had(x * su) of this slab, one row per warp
      float v[4];
      load4(x + (size_t)xrow[r] * K + sl * G3_KS + 4 * lane, v);
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] *= su[j];
      fwht128(v, lane);
      store4(&As[buf][r][4 * lane], v);
    }
    __syncthreads();   // (the other buffer was released by the previous iteration's barrier)
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      uint32_t b[NPW][4];
#pragma unroll
      for (int j = 0; j < NPW; j++) tile_frags(word[kk][j], lane, b[j]);
#pragma unroll
      for (int c = 0; c < CH; c++) {
        if (c >= nch) break;
        uint32_t a[4];
        const unsigned addr = (unsigned)__cvta_generic_to_shared(&As[buf][c * 16 + lr][kk * 16 + lk]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          mma16816(acc[c][j][0], a, b[j][0], b[j][1]);
          mma16816(acc[c][j][1], a, b[j][2], b[j][3]);
        }
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    const int col = (nt + j) * 16 + 2 * t;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int i0 = c * 16 + g, i1 = i0 + 8;
      if (i0 < cnt) {
        __half* zr = z + ((size_t)prow[i0] * 2 + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][0], acc[c][j][0][1]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][0], acc[c][j][1][1]);
      }
      if (i1 < cnt) {
        __half* zr = z + ((size_t)prow[i1] * 2 + m) * N + col;
        *reinterpret_cast<__half2*>(zr) = __floats2half2_rn(acc[c][j][0][2], acc[c][j][0][3]);
        *reinterpret_cast<__half2*>(zr + 8) = __floats2half2_rn(acc[c][j][1][2], acc[c][j][1][3]);
      }
    }
  }
}

// grid npairs, block 32 * I/128
static __global__ void mid_pairs(const Mat* __restrict__ gate, const Mat* __restrict__ up, const Mat* __restrict__ down,
                          const int* __restrict__ pair_e, int shared_id, const __half* __restrict__ z,
                          __half* __restrict__ hd, int I, float limit) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int p = blockIdx.x, e = pair_e[p];
  if (e == shared_id) return;
  mid_body(gate[e], up[e], down[e], z + (size_t)p * 2 * I, z + ((size_t)p * 2 + 1) * I, hd + (size_t)p * I, limit);
}
// as mid_pairs with the gate / up outputs in separate arrays zg, zu [pairs][I] (one GEMM per matrix)
static __global__ void mid_pairs_split(const Mat* __restrict__ gate, const Mat* __restrict__ up, const Mat* __restrict__ down,
                                const int* __restrict__ pair_e, int shared_id, const __half* __restrict__ zg,
                                const __half* __restrict__ zu, __half* __restrict__ hd, int I, float limit) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int p = blockIdx.x, e = pair_e[p];
  if (e == shared_id) return;
  mid_body(gate[e], up[e], down[e], zg + (size_t)p * I, zu + (size_t)p * I, hd + (size_t)p * I, limit);
}

// ---- FP8 prefill (VE_X3_FP8): the transforms above with e4m3 outputs and one fp32 scale (amax / 448) per row ----

__device__ __forceinline__ uint32_t e4m3x4(const float (&v)[4], float inv) {   // 4 values -> 4 bytes, v[0] lowest
  unsigned short a, b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a) : "f"(v[1] * inv), "f"(v[0] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(v[3] * inv), "f"(v[2] * inv));
  return (uint32_t)a | ((uint32_t)b << 16);
}

// as had_in_pairs: q[p][m][K] e4m3, s[p * 2 + m].  grid np, block 256; K <= 4096 (2 K / 128 <= 64 chunks, 8 per warp)
static __global__ void __launch_bounds__(256) had_in_pairs_f8(const Mat* __restrict__ gate, const Mat* __restrict__ up,
                                                       const int* __restrict__ pair_e, int K1, int shared_id,
                                                       const __half* __restrict__ x, uint8_t* __restrict__ q,
                                                       float* __restrict__ s, int K) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int p = blockIdx.x, e = pair_e[p];
  if (e == shared_id) return;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, KB = K / 128;
  const __half* xr = x + (size_t)(p / K1) * K;
  float v[8][4], am[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int it = w + 8 * i;
    if (it >= 2 * KB) break;
    const int m = it / KB, kb = it % KB;
    const float* su = (m ? up : gate)[e].su + kb * 128 + 4 * lane;
    load4(xr + kb * 128 + 4 * lane, v[i]);
#pragma unroll
    for (int j = 0; j < 4; j++) v[i][j] *= su[j];
    fwht128(v[i], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) am[m] = fmaxf(am[m], fabsf(v[i][j]));
  }
  __shared__ float red[8][2];
#pragma unroll
  for (int m = 0; m < 2; m++) {
#pragma unroll
    for (int o = 16; o; o >>= 1) am[m] = fmaxf(am[m], __shfl_xor_sync(0xffffffffu, am[m], o));
  }
  if (lane == 0) { red[w][0] = am[0]; red[w][1] = am[1]; }
  __syncthreads();
  float sc[2];
#pragma unroll
  for (int m = 0; m < 2; m++) {
    float a = red[0][m];
#pragma unroll
    for (int i = 1; i < 8; i++) a = fmaxf(a, red[i][m]);
    sc[m] = a > 0.f ? a / 448.f : 1.f;
  }
  if (threadIdx.x < 2) s[(size_t)p * 2 + threadIdx.x] = sc[threadIdx.x];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int it = w + 8 * i;
    if (it >= 2 * KB) break;
    const int m = it / KB, kb = it % KB;
    *reinterpret_cast<uint32_t*>(q + ((size_t)p * 2 + m) * K + kb * 128 + 4 * lane) = e4m3x4(v[i], 1.f / sc[m]);
  }
}

// as mid_pairs: hq[p][I] e4m3, s[p].  grid np, block 32 * I / 128 (<= 1024 threads)
static __global__ void mid_pairs_f8(const Mat* __restrict__ gate, const Mat* __restrict__ up, const Mat* __restrict__ down,
                             const int* __restrict__ pair_e, int shared_id, const __half* __restrict__ z,
                             uint8_t* __restrict__ hq, float* __restrict__ s, int I, float limit) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int p = blockIdx.x, e = pair_e[p];
  if (e == shared_id) return;
  const Mat &G = gate[e], &U = up[e], &Dn = down[e];
  const int lane = threadIdx.x & 31, b = threadIdx.x >> 5, o = b * 128 + 4 * lane, nw = blockDim.x >> 5;
  float g[4], u[4];
  load4(z + (size_t)p * 2 * I + o, g); load4(z + ((size_t)p * 2 + 1) * I + o, u);
  fwht128(g, lane); fwht128(u, lane);
  float h[4], am = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float gv = fminf(g[j] * G.sv[o + j], limit), uv = fminf(fmaxf(u[j] * U.sv[o + j], -limit), limit);
    h[j] = __half2float(__float2half(gv / (1.f + __expf(-gv)) * uv)) * Dn.su[o + j];
  }
  fwht128(h, lane);
#pragma unroll
  for (int j = 0; j < 4; j++) am = fmaxf(am, fabsf(h[j]));
#pragma unroll
  for (int k = 16; k; k >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, k));
  __shared__ float red[32];
  if (lane == 0) red[b] = am;
  __syncthreads();
  float a = red[0];
  for (int i = 1; i < nw; i++) a = fmaxf(a, red[i]);
  const float sc = a > 0.f ? a / 448.f : 1.f;
  if (threadIdx.x == 0) s[p] = sc;
  *reinterpret_cast<uint32_t*>(hq + (size_t)p * I + o) = e4m3x4(h, 1.f / sc);
}

// y[r][n] = sum_k pair_w * (Had(zd[r*K1+k]) * sv)[n].  grid (D/128 / 8, rows), block 256
static __global__ void __launch_bounds__(256) post_pairs(const Mat* __restrict__ down, const int* __restrict__ pair_e,
                                                  const float* __restrict__ pair_w, int shared_id,
                                                  const __half* __restrict__ zd, float* __restrict__ y, int D, int K1) {
  pdl_wait();   // PDL: the graph may launch this before its predecessor ends
  const int lane = threadIdx.x & 31, r = blockIdx.y, o = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 128 + 4 * lane;
  float acc[4] = {0, 0, 0, 0};
  for (int k = 0; k < K1; k++) {
    const int p = r * K1 + k, e = pair_e[p];
    if (e == shared_id) continue;
    float v[4];
    load4(zd + (size_t)p * D + o, v);
    fwht128(v, lane);
    const float wt = pair_w[p];
    const float* sv = down[e].sv + o;
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] += wt * v[j] * sv[j];
  }
  store4(y + (size_t)r * D + o, acc);
}

}  // namespace ve::exl3
