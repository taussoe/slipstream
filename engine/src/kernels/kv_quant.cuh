#pragma once
// Compressed KV-cache kernels for DGX Spark (GB10, sm_121a):
//   1. FP8 E4M3 (per-head-token fp16 scale -> 2x KV capacity & bandwidth savings vs BF16/FP16)
//   2. INT4 symmetric group-32 (per-32-elem fp16 scale -> ~3.56x KV capacity & bandwidth savings)
//
// Designed for drop-in integration with KvPages (engine/src/core/kv_pages.h) so 1-Spark 64/128 GB
// hosts can serve 128k-512k agent contexts at near-zero KV bandwidth overhead.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace ve::kvq {

// Hybrid KV-cache policy: protect attention-sink prefix tokens [0, sink_tokens) and the most recent
// [cur_pos - local_window, cur_pos] tokens at full FP16 precision, while compressing middle positions.
enum KvMode : int { KV_FP16 = 0, KV_FP8 = 1, KV_INT4 = 2 };

struct HybridKvConfig {
  KvMode mode = KV_FP16;
  int sink_tokens = 8;
  int local_window = 128;
};

__host__ __device__ __forceinline__ bool is_protected_pos(int pos, int cur_pos, const HybridKvConfig& cfg) {
  return pos < cfg.sink_tokens || (cur_pos - pos) <= cfg.local_window;
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
  unsigned short packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(b), "f"(a));
  return packed;
}

// ---- Fused Blackwell sm_121a RMSNorm + FP8 E4M3 quantization (single DRAM pass, no FP16 roundtrip) ----
// x: [rows][D] float/half, norm_w: [D] float, q_out: [rows][D] uint8 (E4M3), scale_out: [rows] __half.
// grid: rows, block: 256 (8 warps), D multiple of 64.
static __global__ void rmsnorm_quant_fp8_rows(const __half* __restrict__ x, const float* __restrict__ norm_w,
                                              uint8_t* __restrict__ q_out, __half* __restrict__ scale_out,
                                              int rows, int D, float eps) {
  __shared__ float sh[16];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (r >= rows) return;
  const __half* xr = x + (size_t)r * D;
  uint8_t* qr = q_out + (size_t)r * D;

  float ss = 0.f;
  for (int i = tid * 2; i < D; i += 512) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sh[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float s = lane < 8 ? sh[lane] : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sh[0] = rsqrtf(s / (float)D + eps);
  }
  __syncthreads();
  const float inv_rms = sh[0];

  float amax = 0.f;
  for (int i = tid * 2; i < D; i += 512) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
    const float a = v.x * inv_rms * norm_w[i];
    const float b = v.y * inv_rms * norm_w[i + 1];
    amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  if (lane == 0) sh[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float m = lane < 8 ? sh[lane] : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) {
      const float sc = m > 0.f ? m / 448.f : 1.f;
      sh[1] = sc;
      scale_out[r] = __float2half(sc);
    }
  }
  __syncthreads();
  const float inv_sc = 1.f / sh[1];

  for (int i = tid * 2; i < D; i += 512) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
    const float a = v.x * inv_rms * norm_w[i] * inv_sc;
    const float b = v.y * inv_rms * norm_w[i + 1] * inv_sc;
    *reinterpret_cast<uint16_t*>(qr + i) = pack_e4m3x2(a, b);
  }
}

// ---- FP8 E4M3 per-vector (head_dim D, multiple of 32) ----
// q_out: [rows][D] uint8 (E4M3), scale_out: [rows] __half (amax / 448.0f)
static __global__ void quant_fp8_rows(const __half* __restrict__ x, uint8_t* __restrict__ q_out,
                               __half* __restrict__ scale_out, int rows, int D) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  const __half* xr = x + (size_t)r * D;
  uint8_t* qr = q_out + (size_t)r * D;

  float amax = 0.f;
  for (int i = lane * 2; i < D; i += 64) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
    amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float sc = amax > 0.f ? amax / 448.f : 1.f;
  const float inv = 1.f / sc;
  if (lane == 0) scale_out[r] = __float2half(sc);

  for (int i = lane * 2; i < D; i += 64) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(xr + i));
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v.y * inv), "f"(v.x * inv));
    *reinterpret_cast<uint16_t*>(qr + i) = packed;
  }
}

__device__ __forceinline__ float2 dequant_e4m3x2(uint16_t packed, float scale) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  return make_float2(f.x * scale, f.y * scale);
}

// Warp-level fused Q . K_fp8 dot product over D elements (one warp per key row)
__device__ __forceinline__ float dot_q_k_fp8(const float* __restrict__ q_row, const uint8_t* __restrict__ k_row,
                                             __half k_scale, int D, int lane) {
  const float sc = __half2float(k_scale);
  float acc = 0.f;
  for (int i = lane * 2; i < D; i += 64) {
    const uint16_t pk = *reinterpret_cast<const uint16_t*>(k_row + i);
    const float2 kv = dequant_e4m3x2(pk, sc);
    acc = fmaf(q_row[i], kv.x, acc);
    acc = fmaf(q_row[i + 1], kv.y, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

// ---- INT4 symmetric group-32 (signed nibble [-7, +7] stored unsigned +8 in [1..15]) ----
// q_out: [rows][D/2] uint8 (low nibble = even idx, high nibble = odd idx), scales: [rows][D/32] __half
static __global__ void quant_int4_g32_rows(const __half* __restrict__ x, uint8_t* __restrict__ q_out,
                                    __half* __restrict__ scale_out, int rows, int D) {
  const int r = blockIdx.x;
  const int g = blockIdx.y;   // group index in [0, D/32)
  if (r >= rows || g * 32 >= D) return;
  const int lane = threadIdx.x & 31;
  const int base = g * 32;
  const float v = __half2float(x[(size_t)r * D + base + lane]);
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float sc = amax > 0.f ? amax / 7.f : 1.f;
  const float inv = 1.f / sc;
  if (lane == 0) scale_out[(size_t)r * (D / 32) + g] = __float2half(sc);

  int qi = __float2int_rn(fminf(fmaxf(v * inv, -7.f), 7.f)) + 8;   // 1..15
  const int partner = __shfl_xor_sync(0xffffffffu, qi, 1);
  if ((lane & 1) == 0) {
    q_out[(size_t)r * (D / 2) + g * 16 + (lane >> 1)] = (uint8_t)((qi & 0xF) | ((partner & 0xF) << 4));
  }
}

// Warp-level fused Q . K_int4_g32 dot product over D elements (32-aligned)
__device__ __forceinline__ float dot_q_k_int4_g32(const float* __restrict__ q_row, const uint8_t* __restrict__ k_row,
                                                  const __half* __restrict__ k_scales, int D, int lane) {
  float acc = 0.f;
  const int ng = D >> 5;
  for (int g = 0; g < ng; g++) {
    const float sc = __half2float(k_scales[g]);
    const uint8_t byte = k_row[g * 16 + (lane >> 1)];
    const int nib = (lane & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
    const float kv = (float)(nib - 8) * sc;
    acc = fmaf(q_row[g * 32 + lane], kv, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  return acc;
}

}  // namespace ve::kvq
