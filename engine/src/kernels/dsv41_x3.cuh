#pragma once
// DeepSeek-V4.1-Flash decode kernels that join an attention step with the dense EXL3 matrices' input / output
// transforms (kernels/exl3.cuh's had_in_dense / had_out_dense), one launch where there were three or four. Include
// after kernels/exl3.cuh and kernels/dsv41_ops.cuh.
#include "kernels/dsv41_ops.cuh"
#include "kernels/exl3.cuh"

namespace ve::ds {

// sa_combine whose output goes straight into wo_a's input transform: head hh (group g = hh / 8, its 512 values at
// (hh % 8) * 512 of the group's 4096) -> xh[g][r][..] = Had(f16(o) * su_g), as group_rows + had_in_dense do.
// grid (R, nh), block 128
static __global__ void __launch_bounds__(128) sa_combine_x3(const float* __restrict__ part, const float2* __restrict__ ml,
                                                           int nh, int nc, const float* __restrict__ sink,
                                                           const int* __restrict__ pos, const float2* __restrict__ tab,
                                                           const exl3::Mat* __restrict__ oa, int R, __half* __restrict__ xh,
                                                           int r0 = 0) {
  pdl_wait();
  __shared__ float v[LAT];
  __shared__ float wc[(WIN + ITOPK) / SA_CH];
  const int r = r0 + blockIdx.x, hh = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;   // r0: a segment's first row
  const size_t b = (size_t)r * nh + hh;
  float M = -INFINITY;
  for (int c = 0; c < nc; c++) M = fmaxf(M, ml[b * nc + c].x);
  float den = expf(sink[hh] - M);
  for (int c = 0; c < nc; c++) {
    const float2 x = ml[b * nc + c];
    const float f = x.x == -INFINITY ? 0.f : expf(x.x - M);
    den += f * x.y;
    if (t == 0) wc[c] = f;
  }
  __syncthreads();
  const float inv = 1.f / den;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = t + 128 * j;
    float a = 0.f;
    for (int c = 0; c < nc; c++) a += wc[c] * part[(b * nc + c) * LAT + i];
    v[i] = bfr(a * inv);
  }
  __syncthreads();
  if (t < RD / 2) {   // inverse RoPE (conjugate rotation)
    const float2 cs = tab[rope_row(pos[r]) + t];
    float a = v[LAT - RD + 2 * t], bb = v[LAT - RD + 2 * t + 1];
    rot(a, bb, cs.x, -cs.y);
    v[LAT - RD + 2 * t] = bfr(a); v[LAT - RD + 2 * t + 1] = bfr(bb);
  }
  __syncthreads();
  const int g = hh / 8, k = (hh % 8) * LAT + w * 128 + 4 * lane;   // warp w: the head's w-th 128-block
  const float* su = oa[g].su + k;
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; j++) x[j] = __half2float(__float2half(v[w * 128 + 4 * lane + j])) * su[j];
  exl3::fwht128(x, lane);
  exl3::store4(xh + ((size_t)g * R + r) * 8 * LAT + k, x);
}

// wo_a's output transform (its ns group slots, kparts K parts summed), the bf16 / f16 regrouping (ungroup_rows) and
// wo_b's input transform in one pass: xh[0][r][g * 1024 + i] = Had(f16(bf16(Had(z_g[r]) * sv_g))[i] * su_b).
// grid (R, ns), block 256 (a warp per 128 of the group's 1024)
static __global__ void __launch_bounds__(256) oa_ob_mid(const exl3::Mat* __restrict__ oa, const float* __restrict__ z,
                                                       int kparts, int R, int ns, const exl3::Mat* __restrict__ ob,
                                                       __half* __restrict__ xh) {
  pdl_wait();
  constexpr int N = 1024;
  const int r = blockIdx.x, g = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const size_t o = ((size_t)g * R + r) * N + w * 128 + 4 * lane, part = (size_t)ns * R * N;
  float v[4];
  exl3::load4(z + o, v);
  for (int kp = 1; kp < kparts; kp++) {
    float u[4];
    exl3::load4(z + kp * part + o, u);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] += u[j];
  }
  exl3::fwht128(v, lane);
  const int k = g * N + w * 128 + 4 * lane;
  const float* sv = oa[g].sv + w * 128 + 4 * lane;
  const float* su = ob[0].su + k;
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = __half2float(__float2half(bfr(v[j] * sv[j]))) * su[j];
  exl3::fwht128(v, lane);
  exl3::store4(xh + (size_t)r * ns * N + k, v);
}

}  // namespace ve::ds
