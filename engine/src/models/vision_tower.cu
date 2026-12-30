#include "models/vision_tower.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "core/check.h"

namespace ve {

#define VE_CUBLAS(x)                                                                    \
  do {                                                                                  \
    const cublasStatus_t cbs_ = (x);                                                    \
    VE_CHECK(cbs_ == CUBLAS_STATUS_SUCCESS, "cuBLAS error %d at %s", (int)cbs_, #x);    \
  } while (0)

namespace vis {


__device__ __forceinline__ float block_sum(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; i++) t += sh[i];
  return t;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float t = -INFINITY;
  for (int i = 0; i < nw; i++) t = fmaxf(t, sh[i]);
  return t;
}

// y = bf16(x / rms(x) * w), rows of C.  grid rows, block 256
__global__ void rmsnorm(const float* __restrict__ x, const float* __restrict__ w, int C, float eps, __nv_bfloat16* __restrict__ y) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * C;
  float s = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i] * xr[i];
  const float r = rsqrtf(block_sum(s, sh) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x) y[(size_t)blockIdx.x * C + i] = __float2bfloat16(xr[i] * r * w[i]);
}

// y[r][c] += b[c].  grid-stride
__global__ void add_bias(float* __restrict__ y, const float* __restrict__ b, long long rows, int n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < rows * n; i += (long long)gridDim.x * blockDim.x)
    y[i] += b[i % n];
}

// qkv rows (+ bias) -> q, k (RMSNorm per head when qn, axial 2D RoPE) and v, bf16 [head][N][HDP] (dims HD .. HDP-1
// zero: the flash kernel's padded head). Thread l handles dims l and l + HD/2. grid (rows, heads), block HD/2
__global__ void qk_prep(const float* __restrict__ qkv, const float* __restrict__ bias, const float* __restrict__ qn,
                        const float* __restrict__ kn, const int* __restrict__ ph, const int* __restrict__ pw, int row0,
                        int N, int H, int HD, int HDP, float theta, float eps, int pixtral_rope,
                        __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v) {
  const int r = blockIdx.x, h = blockIdx.y, l = threadIdx.x, row = row0 + r, half = HD / 2, quarter = HD / 4;
  const float* src = qkv + (size_t)r * 3 * H;
  // angle of dims l and l + HD/2:
  //   default (GLM/Qwen/DSV/Glimmer): first quarter height, second width, inv freq theta^(-2 (l % quarter) / half)
  //   pixtral_rope: freqs[::2] for height (4*l / HD), freqs[1::2] for width ((4*(l-quarter)+2) / HD)
  const double exp_num = pixtral_rope
      ? (l < quarter ? (double)(4 * l) : (double)(4 * (l - quarter) + 2))
      : (double)(4 * (l % quarter));
  const double inv = pow((double)theta, -exp_num / (double)HD);
  double dsn, dcs;
  sincos((l < quarter ? ph[row] : pw[row]) * (double)(float)inv, &dsn, &dcs);
  const float sn = (float)dsn, cs = (float)dcs;
  const size_t o = ((size_t)h * N + row) * HDP;
  const int i0 = pixtral_rope ? (2 * l) : l;
  const int i1 = pixtral_rope ? (2 * l + 1) : (l + half);
#pragma unroll
  for (int part = 0; part < 2; part++) {   // q, k
    const int base = part * H + h * HD;
    float a = src[base + i0] + bias[base + i0], b = src[base + i1] + bias[base + i1];
    const float* nw = part ? kn : qn;
    if (nw) {   // (GLM: HD = 64, one warp)
      float ss = a * a + b * b;
      for (int s = 16; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
      const float rr = rsqrtf(ss / HD + eps);
      a *= rr * nw[i0]; b *= rr * nw[i1];
    }
    __nv_bfloat16* dst = part ? k : q;
    dst[o + i0] = __float2bfloat16(a * cs - b * sn);
    dst[o + i1] = __float2bfloat16(b * cs + a * sn);
    if (l < HDP - HD) dst[o + HD + l] = __float2bfloat16(0.f);
  }
  const int vb = 2 * H + h * HD;
  v[o + i0] = __float2bfloat16(src[vb + i0] + bias[vb + i0]);
  v[o + i1] = __float2bfloat16(src[vb + i1] + bias[vb + i1]);
  if (l < HDP - HD) v[o + HD + l] = __float2bfloat16(0.f);
}

// y = bf16(layernorm(x) * w + b), rows of C.  grid rows, block 256
__global__ void layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int C,
                          float eps, __nv_bfloat16* __restrict__ y) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * C;
  float s = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i];
  const float mu = block_sum(s, sh) / C;
  float v = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) v += (xr[i] - mu) * (xr[i] - mu);
  const float rs = rsqrtf(block_sum(v, sh) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x) y[(size_t)blockIdx.x * C + i] = __float2bfloat16((xr[i] - mu) * rs * w[i] + b[i]);
}

// g = bf16(gelu(f + b)), tanh approximation (tanh_gelu) or exact (erf).  grid-stride
__global__ void gelu_bias(const float* __restrict__ f, const float* __restrict__ b, long long rows, int n, int tanh_gelu,
                          __nv_bfloat16* __restrict__ g) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < rows * n; i += (long long)gridDim.x * blockDim.x) {
    const float x = f[i] + b[i % n];
    const float y = tanh_gelu ? 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)))
                              : 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
    g[i] = __float2bfloat16(y);
  }
}

// x[r] += sum_j table[idx[r % per][j]] * w[r % per][j] (4 bilinear taps of the learned position grid).  grid rows, block 256
__global__ void pos_add(float* __restrict__ x, const float* __restrict__ table, const int* __restrict__ idx,
                        const float* __restrict__ w, int per, int H) {
  const int r = blockIdx.x, p = r % per;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) a += table[(size_t)idx[p * 4 + j] * H + c] * w[p * 4 + j];
    x[(size_t)r * H + c] += a;
  }
}

// P = bf16(softmax(S)) per row of n.  grid rows, block 256
__global__ void softmax_rows(const float* __restrict__ S, int n, __nv_bfloat16* __restrict__ P) {
  __shared__ float sh[32];
  const float* s = S + (size_t)blockIdx.x * n;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, s[i]);
  m = block_max(m, sh);
  float t = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) t += __expf(s[i] - m);
  const float inv = 1.f / block_sum(t, sh);
  for (int i = threadIdx.x; i < n; i += blockDim.x) P[(size_t)blockIdx.x * n + i] = __float2bfloat16(__expf(s[i] - m) * inv);
}

// g = bf16(silu(min(gate + bg, L)) * clamp(up + bu, +-L)); f rows [gate n | up n].  grid-stride
__global__ void swiglu(const float* __restrict__ f, const float* __restrict__ bg, const float* __restrict__ bu, long long rows,
                       int n, float lim, __nv_bfloat16* __restrict__ g) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < rows * n; i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / n;
    const int c = (int)(i % n);
    float a = f[r * 2 * n + c] + (bg ? bg[c] : 0.f), b = f[r * 2 * n + n + c] + (bu ? bu[c] : 0.f);
    a = fminf(a, lim);
    b = fminf(fmaxf(b, -lim), lim);
    g[i] = __float2bfloat16(a / (1.f + __expf(-a)) * b);
  }
}

// y = bf16(gelu(layernorm(x) * w + b)), exact (erf) GELU.  grid rows, block 256
__global__ void layernorm_gelu(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int C,
                               float eps, __nv_bfloat16* __restrict__ y) {
  __shared__ float sh[32];
  const float* xr = x + (size_t)blockIdx.x * C;
  float s = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i];
  const float mu = block_sum(s, sh) / C;
  float v = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) v += (xr[i] - mu) * (xr[i] - mu);
  const float rs = rsqrtf(block_sum(v, sh) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    const float t = (xr[i] - mu) * rs * w[i] + b[i];
    y[(size_t)blockIdx.x * C + i] = __float2bfloat16(0.5f * t * (1.f + erff(t * 0.70710678118654752f)));
  }
}

// Flash attention (non-causal): o[q][h * HD + d] = softmax(q k^T * scale) v for the queries of each segment, scores in
// registers (online softmax, base 2). q, k, v bf16 [head][N][HDP] (head dim HD zero-padded to HDP, a multiple of 16).
// 4 warps x 16 queries per block, 64-key tiles in shared memory, mma.m16n8k16 bf16 with fp32 accumulation.
// seg: rows per attention segment (an image, or one temporal pair of a video): blockIdx.z = segment.
// grid (ceil(seg / 64), heads, segments), block 128
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t pack_u16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}

template <int HDP>
__global__ void __launch_bounds__(128) flash_attn(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                                  const __nv_bfloat16* __restrict__ v, int N, int seg, int H, int HD,
                                                  float scale_log2, __nv_bfloat16* __restrict__ o) {
  constexpr int LD = HDP + 8, KK = HDP / 16, ND = HDP / 8;
  __shared__ __align__(16) __nv_bfloat16 Ks[64][LD], Vs[64][LD];
  const int h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int base = blockIdx.z * seg, end = base + seg;
  const int q0 = base + blockIdx.x * 64 + w * 16;
  const __nv_bfloat16* qh = q + (size_t)h * N * HDP;
  const __nv_bfloat16* kh = k + (size_t)h * N * HDP;
  const __nv_bfloat16* vh = v + (size_t)h * N * HDP;
  uint32_t qf[KK][4];
  const int r0 = q0 + g, r1 = q0 + g + 8;
#pragma unroll
  for (int kk = 0; kk < KK; kk++) {
    const int c = kk * 16 + 2 * t;
    qf[kk][0] = r0 < end ? *reinterpret_cast<const uint32_t*>(qh + (size_t)r0 * HDP + c) : 0u;
    qf[kk][1] = r1 < end ? *reinterpret_cast<const uint32_t*>(qh + (size_t)r1 * HDP + c) : 0u;
    qf[kk][2] = r0 < end ? *reinterpret_cast<const uint32_t*>(qh + (size_t)r0 * HDP + c + 8) : 0u;
    qf[kk][3] = r1 < end ? *reinterpret_cast<const uint32_t*>(qh + (size_t)r1 * HDP + c + 8) : 0u;
  }
  float oacc[ND][4] = {};
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  for (int k0 = base; k0 < end; k0 += 64) {
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * (HDP / 8); i += 128) {   // 64 rows x HDP/8 pieces of 16 bytes, K and V
      const int r = i / (HDP / 8), c = (i % (HDP / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (k0 + r < end) {
        kv = *reinterpret_cast<const uint4*>(kh + (size_t)(k0 + r) * HDP + c);
        vv = *reinterpret_cast<const uint4*>(vh + (size_t)(k0 + r) * HDP + c);
      }
      *reinterpret_cast<uint4*>(&Ks[r][c]) = kv;
      *reinterpret_cast<uint4*>(&Vs[r][c]) = vv;
    }
    __syncthreads();
    float sacc[8][4] = {};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int kk = 0; kk < KK; kk++) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[j * 8 + g][kk * 16 + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[j * 8 + g][kk * 16 + 2 * t + 8]);
        mma_bf16(sacc[j], qf[kk], b0, b1);
      }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int key = k0 + j * 8 + 2 * t;
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const bool ok = key + e < end;
        sacc[j][e] = ok ? sacc[j][e] * scale_log2 : -INFINITY;
        sacc[j][2 + e] = ok ? sacc[j][2 + e] * scale_log2 : -INFINITY;
        mx0 = fmaxf(mx0, sacc[j][e]);
        mx1 = fmaxf(mx1, sacc[j][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      sacc[j][0] = exp2f(sacc[j][0] - n0); sacc[j][1] = exp2f(sacc[j][1] - n0);
      sacc[j][2] = exp2f(sacc[j][2] - n1); sacc[j][3] = exp2f(sacc[j][3] - n1);
      s0 += sacc[j][0] + sacc[j][1];
      s1 += sacc[j][2] + sacc[j][3];
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 = l0 * c0 + s0; l1 = l1 * c1 + s1;
    m0 = n0; m1 = n1;
#pragma unroll
    for (int j = 0; j < ND; j++) { oacc[j][0] *= c0; oacc[j][1] *= c0; oacc[j][2] *= c1; oacc[j][3] *= c1; }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {   // O += P V over the tile's keys kk*16 .. +15
      const uint32_t a[4] = {pack_bf16(sacc[2 * kk][0], sacc[2 * kk][1]), pack_bf16(sacc[2 * kk][2], sacc[2 * kk][3]),
                             pack_bf16(sacc[2 * kk + 1][0], sacc[2 * kk + 1][1]), pack_bf16(sacc[2 * kk + 1][2], sacc[2 * kk + 1][3])};
      const int kr = kk * 16 + 2 * t;
#pragma unroll
      for (int jd = 0; jd < ND; jd++) {
        const int d = jd * 8 + g;
        const uint32_t b0 = pack_u16(Vs[kr][d], Vs[kr + 1][d]), b1 = pack_u16(Vs[kr + 8][d], Vs[kr + 9][d]);
        mma_bf16(oacc[jd], a, b0, b1);
      }
    }
  }
  const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
  for (int jd = 0; jd < ND; jd++) {
    const int dd = jd * 8 + 2 * t;
    if (dd >= HD) continue;
    const int d = h * HD + dd;
    if (r0 < end) *reinterpret_cast<__nv_bfloat162*>(o + (size_t)r0 * H + d) = __floats2bfloat162_rn(oacc[jd][0] * i0, oacc[jd][1] * i0);
    if (r1 < end) *reinterpret_cast<__nv_bfloat162*>(o + (size_t)r1 * H + d) = __floats2bfloat162_rn(oacc[jd][2] * i1, oacc[jd][3] * i1);
  }
}

// DSV41 aligner input: cell c (row-major over the ceil(gh / 3) x ceil(gw / 3) grid) of rows c0 .. as F.unfold's column:
// out[c - c0][ch * 9 + ki * 3 + kj] = x[(3 ci + ki) * gw + 3 cj + kj][ch], zero past the grid.  grid (cells, 9), block 256
__global__ void unfold3(const __nv_bfloat16* __restrict__ x, int gh, int gw, int c0, int H, __nv_bfloat16* __restrict__ out) {
  const int c = c0 + blockIdx.x, k = blockIdx.y, w3 = (gw + 2) / 3, ph = 3 * (c / w3) + k / 3, pw = 3 * (c % w3) + k % 3;
  const bool in = ph < gh && pw < gw;
  const __nv_bfloat16* src = x + ((size_t)ph * gw + pw) * H;
  __nv_bfloat16* dst = out + (size_t)blockIdx.x * 9 * H + k;
  for (int ch = threadIdx.x; ch < H; ch += blockDim.x) dst[(size_t)ch * 9] = in ? src[ch] : __float2bfloat16(0.f);
}

// DSV41 prompt span of an image: [start] + ([cell] * w3 + [newline]) * h3 + [end], cells from al (row-major).
// grid span rows, block 256
__global__ void span3(const __nv_bfloat16* __restrict__ al, int h3, int w3, const __nv_bfloat16* __restrict__ st,
                      const __nv_bfloat16* __restrict__ nl, const __nv_bfloat16* __restrict__ en, int OUT,
                      __nv_bfloat16* __restrict__ out) {
  const int s = blockIdx.x, S = h3 * (w3 + 1) + 2;
  const __nv_bfloat16* src;
  if (s == 0) src = st;
  else if (s == S - 1) src = en;
  else {
    const int q = s - 1, i = q / (w3 + 1), j = q % (w3 + 1);
    src = j == w3 ? nl : al + ((size_t)i * w3 + j) * OUT;
  }
  for (int c = threadIdx.x; c < OUT; c += blockDim.x) out[(size_t)s * OUT + c] = src[c];
}

__global__ void to_bf16(const float* __restrict__ x, long long n, __nv_bfloat16* __restrict__ y) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    y[i] = __float2bfloat16(x[i]);
}

__global__ void bf16_to_f32(const __nv_bfloat16* __restrict__ x, long long n, float* __restrict__ y) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    y[i] = __bfloat162float(x[i]);
}

__global__ void gelu_nobias(const float* __restrict__ f, long long n, __nv_bfloat16* __restrict__ g) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    const float x = f[i];
    g[i] = __float2bfloat16(0.5f * x * (1.f + erff(x * 0.70710678118654752f)));
  }
}

__global__ void gelu_tanh_nobias(const float* __restrict__ f, long long n, __nv_bfloat16* __restrict__ g) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    const float x = f[i];
    g[i] = __float2bfloat16(0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
  }
}

}  // namespace vis

VisionTower::VisionTower(const std::string& dir, Arena& arena, Loader& loader, int max_tokens)
    : vb_(dir, arena, loader, {}), max_tokens_(max_tokens) {
  const Json& c = vb_.config();
  kind_ = vb_.has("pixtral.merge.w") ? PIXTRAL
          : vb_.has("adapter.proj.w") ? GLIMMER
          : vb_.has("aligner.w1.w") ? DSV41
          : vb_.has("pos_embed") ? QWEN : GLM5;
  depth_ = (int)c["depth"].as_int();
  H_ = (int)c["hidden_size"].as_int();
  I_ = (int)c["intermediate_size"].as_int();
  NH_ = (int)c["num_heads"].as_int();
  P_ = (int)c["patch_size"].as_int();
  OUT_ = (int)c["out_hidden_size"].as_int();
  theta_ = (float)c["rope_theta"].as_double();
  HD_ = H_ / NH_;
  HDP_ = (HD_ + 15) / 16 * 16;
  PK_ = 3 * ((kind_ == DSV41 || kind_ == PIXTRAL) ? 1 : 2) * P_ * P_;   // DSV41 & PIXTRAL: single frame
  M_ = (int)c["spatial_merge_size"].as_int();
  if (kind_ == PIXTRAL) {
    eps_ = c.has("norm_eps") ? (float)c["norm_eps"].as_double() : 1e-5f;
    VE_CHECK(M_ == 2 && HD_ == 128, "vision: unexpected Pixtral config");
  } else if (kind_ == DSV41) {
    eps_ = 1e-6f;
    VE_CHECK(M_ == 3 && HD_ == 64, "vision: unexpected DeepSeek config");
  } else if (kind_ == GLM5) {
    PI_ = (int)c["projection_intermediate_size"].as_int();
    eps_ = 1e-5f;
    VE_CHECK(HD_ == 64 && OUT_ == 4 * H_, "vision: unexpected GLM config");
  } else if (kind_ == GLIMMER) {
    PI_ = (int)c["projector_hidden_size"].as_int();
    eps_ = c.has("layer_norm_eps") ? (float)c["layer_norm_eps"].as_double() : 1e-5f;
    side_ = (int)std::lround(std::sqrt((double)c["num_position_embeddings"].as_int()));
  } else {
    eps_ = 1e-6f;
    side_ = (int)std::lround(std::sqrt((double)c["num_position_embeddings"].as_int()));
  }
  VE_CHECK((HDP_ == 64 || HDP_ == 80 || HDP_ == 96 || HDP_ == 128) && (M_ == 2 || kind_ == DSV41) && (HD_ / 2) % 2 == 0,
           "vision: unsupported head dim %d", HD_);
  VE_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  VE_CUBLAS(cublasCreate(&cb_));
  VE_CUBLAS(cublasSetStream(cb_, st_));
  const size_t N = (size_t)M_ * M_ * max_tokens_, T = max_tokens_;
  mlp_rows_ = (int)std::min<size_t>(N, 2048);
  mrg_rows_ = (int)std::min<size_t>(T, 512);
  auto f32 = [&](size_t n) { return static_cast<float*>(arena.alloc(n * 4)); };
  auto b16 = [&](size_t n) { return static_cast<__nv_bfloat16*>(arena.alloc(n * 2)); };
  const size_t MW = kind_ == GLM5 ? (size_t)2 * PI_ : (kind_ == DSV41 || kind_ == GLIMMER || kind_ == PIXTRAL) ? (size_t)std::max(OUT_, 4 * H_) : (size_t)4 * H_;
  pin_ = f32(N * PK_);
  x_ = f32(N * H_);
  y_ = b16(N * H_);
  f_ = f32(std::max((size_t)mlp_rows_ * std::max(3 * H_, 2 * I_), (size_t)mrg_rows_ * MW));
  q_ = b16(N * NH_ * HDP_); k_ = b16(N * NH_ * HDP_); v_ = b16(N * NH_ * HDP_);
  o_ = b16(std::max(N * H_, (2 * T + 2) * (size_t)OUT_));
  g_ = b16(std::max((size_t)mlp_rows_ * I_, (size_t)mrg_rows_ * (kind_ == GLM5 ? (size_t)PI_ : (size_t)std::max({OUT_, PI_, 4 * H_}))));
  m_ = f32(T * std::max({OUT_, PI_, 4 * H_}));
  ph_ = static_cast<int*>(arena.alloc(N * 4));
  pw_ = static_cast<int*>(arena.alloc(N * 4));
  if (kind_ == QWEN || kind_ == GLIMMER) { pidx_ = static_cast<int*>(arena.alloc(N * 16)); pw8_ = f32(N * 4); }
  std::fprintf(stderr, "[vision] %s tower: %d blocks of %d, up to %d tokens per image, %.2f GB weights\n",
               kind_ == GLM5 ? "GLM-5.3" : kind_ == QWEN ? "Qwen" : kind_ == GLIMMER ? "Muse-Glimmer" : kind_ == PIXTRAL ? "Pixtral" : "DeepSeek-V4.1",
               depth_, H_, max_tokens_, vb_.device_bytes() / 1e9);
}

VisionTower::~VisionTower() {
  if (cb_) cublasDestroy(cb_);
  if (st_) cudaStreamDestroy(st_);
}

// y[rows][n] (f32, row stride ldy, default n) = x[rows][k] (bf16) . w[n][k]^T + beta * y
void VisionTower::gemm(const void* x, int rows, int k, const __nv_bfloat16* w, int n, float* y, float beta, int ldy) {
  const float one = 1.f;
  VE_CUBLAS(cublasGemmEx(cb_, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, y,
                         CUDA_R_32F, ldy ? ldy : n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int VisionTower::out_rows(int gh, int gw) const {
  if (kind_ != DSV41) return gh * gw / 4;
  const int h3 = (gh + 2) / 3, w3 = (gw + 2) / 3;
  return h3 * (w3 + 1) + 2;
}

bool VisionTower::encode(const float* patches, int t, int gh, int gw, uint16_t* out) {
  const int seg = gh * gw;
  if (kind_ == DSV41) {   // one image: its cells within max_tokens
    if (t != 1 || seg <= 0 || ((gh + 2) / 3) * ((gw + 2) / 3) > max_tokens_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    encode_chunk(patches, 1, gh, gw, out);
    return true;
  }
  if (gh % 2 || gw % 2 || seg <= 0 || t <= 0 || seg / 4 > max_tokens_) return false;
  std::lock_guard<std::mutex> lk(mu_);
  const int per = std::max(1, 4 * max_tokens_ / seg);   // temporal pairs per pass (attention never crosses a pair)
  for (int t0 = 0; t0 < t; t0 += per) {
    const int n = std::min(per, t - t0);
    encode_chunk(patches + (size_t)t0 * seg * PK_, n, gh, gw, out + (size_t)t0 * seg / 4 * OUT_);
  }
  return true;
}

void VisionTower::encode_chunk(const float* patches, int G, int gh, int gw, uint16_t* out) {
  using namespace vis;
  const int seg = gh * gw, N = G * seg, T = N / 4, H = H_, I = I_, PK = PK_;
  const float one = 1.f, zero = 0.f;
  auto W = [&](const std::string& n) { return vb_.dev<__nv_bfloat16>(n); };
  auto F = [&](const std::string& n) { return vb_.dev<float>(n); };
  auto blocks = [](long long n) { return (int)std::min<long long>((n + 255) / 256, 4096); };
  // positions (h, w) of the patches in block-major order (2x2 merge blocks, row-major blocks), per temporal pair
  // (DSV41: row-major; the aligner's 3x3 cells are gathered from it)
  std::vector<int> hh(N), ww(N);
  if (kind_ == DSV41)
    for (int i = 0; i < N; i++) { hh[i] = i / gw; ww[i] = i % gw; }
  else
    for (int i = 0, gt = 0; gt < G; gt++)
      for (int bh = 0; bh < gh / 2; bh++)
        for (int bw = 0; bw < gw / 2; bw++)
          for (int mi = 0; mi < 2; mi++)
            for (int mj = 0; mj < 2; mj++, i++) { hh[i] = bh * 2 + mi; ww[i] = bw * 2 + mj; }
  VE_CUDA(cudaMemcpyAsync(ph_, hh.data(), N * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pw_, ww.data(), N * 4, cudaMemcpyHostToDevice, st_));
  VE_CUDA(cudaMemcpyAsync(pin_, patches, (size_t)N * PK * 4, cudaMemcpyHostToDevice, st_));
  VE_CUBLAS(cublasSgemm(cb_, CUBLAS_OP_T, CUBLAS_OP_N, H, N, PK, &one, F("patch.w"), PK, pin_, PK, &zero, x_, H));
  add_bias<<<blocks((long long)N * H), 256, 0, st_>>>(x_, F("patch.b"), N, H);
  if (kind_ == PIXTRAL) {
    rmsnorm<<<N, 256, 0, st_>>>(x_, F("ln_pre"), H, eps_, y_);
    bf16_to_f32<<<blocks((long long)N * H), 256, 0, st_>>>(y_, (long long)N * H, x_);
  }
  if (kind_ == QWEN || kind_ == GLIMMER) {   // learned position grid, bilinear with aligned corners, per patch of a pair
    std::vector<int> idx((size_t)seg * 4);
    std::vector<float> wt((size_t)seg * 4);
    auto taps = [&](int i, int size, int* tp, float* tw) {
      const float src = (float)i * (side_ - 1) / (float)std::max(size - 1, 1), fl = std::floor(src);
      for (int j = 0; j < 2; j++) {
        tp[j] = std::min(std::max((int)fl + j, 0), side_ - 1);
        tw[j] = std::max(0.f, 1.f - std::fabs(src - fl - j));
      }
    };
    for (int p = 0; p < seg; p++) {
      int th[2], tw2[2];
      float wh[2], ww2[2];
      taps(hh[p], gh, th, wh);
      taps(ww[p], gw, tw2, ww2);
      for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) { idx[p * 4 + a * 2 + b] = th[a] * side_ + tw2[b]; wt[p * 4 + a * 2 + b] = wh[a] * ww2[b]; }
    }
    VE_CUDA(cudaMemcpyAsync(pidx_, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice, st_));
    VE_CUDA(cudaMemcpyAsync(pw8_, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice, st_));
    pos_add<<<N, 256, 0, st_>>>(x_, F("pos_embed"), pidx_, pw8_, seg, H);
    if (kind_ == GLIMMER) {
      layernorm<<<N, 256, 0, st_>>>(x_, F("ln_pre.w"), F("ln_pre.b"), H, eps_, y_);
      bf16_to_f32<<<blocks((long long)N * H), 256, 0, st_>>>(y_, (long long)N * H, x_);
    }
  }
  const float scale_log2 = 1.4426950408889634f / std::sqrt((float)HD_);
  const bool use_ln = (kind_ == QWEN || kind_ == GLIMMER);
  for (int b = 0; b < depth_; b++) {
    const std::string p = "B" + std::to_string(b) + ".";
    if (!use_ln) rmsnorm<<<N, 256, 0, st_>>>(x_, F(p + "norm1"), H, eps_, y_);
    else layernorm<<<N, 256, 0, st_>>>(x_, F(p + "norm1.w"), F(p + "norm1.b"), H, eps_, y_);
    for (int r0 = 0; r0 < N; r0 += mlp_rows_) {
      const int rows = std::min(mlp_rows_, N - r0);
      gemm(y_ + (size_t)r0 * H, rows, H, W(p + "qkv.w"), 3 * H, f_, 0.f);
      qk_prep<<<dim3(rows, NH_), HD_ / 2, 0, st_>>>(f_, F(p + "qkv.b"), kind_ == GLM5 ? F(p + "q_norm") : nullptr,
                                                    kind_ == GLM5 ? F(p + "k_norm") : nullptr, ph_, pw_, r0, N, H, HD_, HDP_,
                                                    theta_, eps_, kind_ == PIXTRAL ? 1 : 0, q_, k_, v_);
    }
    if (HDP_ == 64) flash_attn<64><<<dim3((seg + 63) / 64, NH_, G), 128, 0, st_>>>(q_, k_, v_, N, seg, H, HD_, scale_log2, o_);
    else if (HDP_ == 80) flash_attn<80><<<dim3((seg + 63) / 64, NH_, G), 128, 0, st_>>>(q_, k_, v_, N, seg, H, HD_, scale_log2, o_);
    else if (HDP_ == 96) flash_attn<96><<<dim3((seg + 63) / 64, NH_, G), 128, 0, st_>>>(q_, k_, v_, N, seg, H, HD_, scale_log2, o_);
    else flash_attn<128><<<dim3((seg + 63) / 64, NH_, G), 128, 0, st_>>>(q_, k_, v_, N, seg, H, HD_, scale_log2, o_);
    gemm(o_, N, H, W(p + "proj.w"), H, x_, 1.f);
    add_bias<<<blocks((long long)N * H), 256, 0, st_>>>(x_, F(p + "proj.b"), N, H);
    if (!use_ln) rmsnorm<<<N, 256, 0, st_>>>(x_, F(p + "norm2"), H, eps_, y_);
    else layernorm<<<N, 256, 0, st_>>>(x_, F(p + "norm2.w"), F(p + "norm2.b"), H, eps_, y_);
    for (int r0 = 0; r0 < N; r0 += mlp_rows_) {
      const int rows = std::min(mlp_rows_, N - r0);
      if (kind_ == DSV41 || kind_ == PIXTRAL) {   // w13 = [gate | up], no bias, no clamp; w2 no bias
        gemm(y_ + (size_t)r0 * H, rows, H, W(p + "w13.w"), 2 * I, f_, 0.f);
        swiglu<<<blocks((long long)rows * I), 256, 0, st_>>>(f_, nullptr, nullptr, rows, I, INFINITY, g_);
        gemm(g_, rows, I, W(p + "w2.w"), H, x_ + (size_t)r0 * H, 1.f);
      } else if (kind_ == GLM5) {
        gemm(y_ + (size_t)r0 * H, rows, H, W(p + "gate.w"), I, f_, 0.f, 2 * I);
        gemm(y_ + (size_t)r0 * H, rows, H, W(p + "up.w"), I, f_ + I, 0.f, 2 * I);
        swiglu<<<blocks((long long)rows * I), 256, 0, st_>>>(f_, F(p + "gate.b"), F(p + "up.b"), rows, I, 10.f, g_);
        gemm(g_, rows, I, W(p + "down.w"), H, x_ + (size_t)r0 * H, 1.f);
        add_bias<<<blocks((long long)rows * H), 256, 0, st_>>>(x_ + (size_t)r0 * H, F(p + "down.b"), rows, H);
      } else {
        gemm(y_ + (size_t)r0 * H, rows, H, W(p + "fc1.w"), I, f_, 0.f);
        gelu_bias<<<blocks((long long)rows * I), 256, 0, st_>>>(f_, F(p + "fc1.b"), rows, I, kind_ == GLIMMER ? 0 : 1, g_);
        gemm(g_, rows, I, W(p + "fc2.w"), H, x_ + (size_t)r0 * H, 1.f);
        add_bias<<<blocks((long long)rows * H), 256, 0, st_>>>(x_ + (size_t)r0 * H, F(p + "fc2.b"), rows, H);
      }
    }
  }
  if (kind_ == DSV41) {   // final RMSNorm; aligner per piece of cells (3x3 unfold, w1 + GELU, w2) -> v_; the span -> o_
    rmsnorm<<<N, 256, 0, st_>>>(x_, F("post_norm"), H, eps_, y_);
    const int h3 = (gh + 2) / 3, w3 = (gw + 2) / 3, C = h3 * w3, S = h3 * (w3 + 1) + 2;
    for (int r0 = 0; r0 < C; r0 += mrg_rows_) {
      const int rows = std::min(mrg_rows_, C - r0);
      unfold3<<<dim3(rows, 9), 256, 0, st_>>>(y_, gh, gw, r0, H, q_);
      gemm(q_, rows, 9 * H, W("aligner.w1.w"), OUT_, f_, 0.f);
      gelu_bias<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(f_, F("aligner.w1.b"), rows, OUT_, 0, g_);
      gemm(g_, rows, OUT_, W("aligner.w2.w"), OUT_, m_, 0.f);
      add_bias<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(m_, F("aligner.w2.b"), rows, OUT_);
      to_bf16<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(m_, (long long)rows * OUT_, v_ + (size_t)r0 * OUT_);
    }
    span3<<<S, 256, 0, st_>>>(v_, h3, w3, W("img.image_start"), W("img.image_newline"), W("img.image_end"), OUT_, o_);
    VE_CUDA(cudaMemcpyAsync(out, o_, (size_t)S * OUT_ * 2, cudaMemcpyDeviceToHost, st_));
    VE_CUDA(cudaStreamSynchronize(st_));
    return;
  }
  if (kind_ == GLM5) {
    rmsnorm<<<N, 256, 0, st_>>>(x_, F("post_norm"), H, eps_, y_);
    gemm(y_, T, 4 * H, W("down.w"), OUT_, m_, 0.f);                       // 2x2 downsample: 4 patch rows per token
    add_bias<<<blocks((long long)T * OUT_), 256, 0, st_>>>(m_, F("down.b"), T, OUT_);
    to_bf16<<<blocks((long long)T * OUT_), 256, 0, st_>>>(m_, (long long)T * OUT_, y_);
    gemm(y_, T, OUT_, W("merger.proj.w"), OUT_, x_, 0.f);
    layernorm_gelu<<<T, 256, 0, st_>>>(x_, F("merger.ln.w"), F("merger.ln.b"), OUT_, eps_, y_);
    for (int r0 = 0; r0 < T; r0 += mrg_rows_) {
      const int rows = std::min(mrg_rows_, T - r0);
      gemm(y_ + (size_t)r0 * OUT_, rows, OUT_, W("merger.gate.w"), PI_, f_, 0.f, 2 * PI_);
      gemm(y_ + (size_t)r0 * OUT_, rows, OUT_, W("merger.up.w"), PI_, f_ + PI_, 0.f, 2 * PI_);
      swiglu<<<blocks((long long)rows * PI_), 256, 0, st_>>>(f_, nullptr, nullptr, rows, PI_, 10.f, g_);
      VE_CUBLAS(cublasGemmEx(cb_, CUBLAS_OP_T, CUBLAS_OP_N, OUT_, rows, PI_, &one, W("merger.down.w"), CUDA_R_16BF, PI_, g_,
                             CUDA_R_16BF, PI_, &zero, o_ + (size_t)r0 * OUT_, CUDA_R_16BF, OUT_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  } else if (kind_ == PIXTRAL) {   // pre_mm_projector_norm -> 2x2 merge [4*H -> H] -> w_in [H -> OUT] -> GELU(tanh) -> w_out [OUT -> OUT]
    rmsnorm<<<N, 256, 0, st_>>>(x_, F("post_norm"), H, eps_, y_);
    const int MH = 4 * H;
    for (int r0 = 0; r0 < T; r0 += mrg_rows_) {
      const int rows = std::min(mrg_rows_, T - r0);
      gemm(y_ + (size_t)r0 * MH, rows, MH, W("pixtral.merge.w"), H, f_, 0.f);
      to_bf16<<<blocks((long long)rows * H), 256, 0, st_>>>(f_, (long long)rows * H, g_);
      gemm(g_, rows, H, W("pixtral.w_in.w"), OUT_, m_, 0.f);
      gelu_tanh_nobias<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(m_, (long long)rows * OUT_, g_);
      VE_CUBLAS(cublasGemmEx(cb_, CUBLAS_OP_T, CUBLAS_OP_N, OUT_, rows, OUT_, &one, W("pixtral.w_out.w"), CUDA_R_16BF, OUT_, g_,
                             CUDA_R_16BF, OUT_, &zero, o_ + (size_t)r0 * OUT_, CUDA_R_16BF, OUT_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  } else if (kind_ == GLIMMER) {   // ln_post, 2x2 spatial concat [4*H=6144], adapter.fc1 -> GELU -> adapter.fc2 -> adapter.proj -> OUT (6656)
    layernorm<<<N, 256, 0, st_>>>(x_, F("ln_post.w"), F("ln_post.b"), H, eps_, y_);
    const int MH = 4 * H;
    for (int r0 = 0; r0 < T; r0 += mrg_rows_) {
      const int rows = std::min(mrg_rows_, T - r0);
      gemm(y_ + (size_t)r0 * MH, rows, MH, W("adapter.fc1.w"), PI_, f_, 0.f);
      gelu_nobias<<<blocks((long long)rows * PI_), 256, 0, st_>>>(f_, (long long)rows * PI_, g_);
      gemm(g_, rows, PI_, W("adapter.fc2.w"), PI_, m_, 0.f);
      to_bf16<<<blocks((long long)rows * PI_), 256, 0, st_>>>(m_, (long long)rows * PI_, g_);
      VE_CUBLAS(cublasGemmEx(cb_, CUBLAS_OP_T, CUBLAS_OP_N, OUT_, rows, PI_, &one, W("adapter.proj.w"), CUDA_R_16BF, PI_, g_,
                             CUDA_R_16BF, PI_, &zero, o_ + (size_t)r0 * OUT_, CUDA_R_16BF, OUT_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  } else {   // LayerNorm per patch, 4 patches of a block as one row, fc1 -> GELU -> fc2
    layernorm<<<N, 256, 0, st_>>>(x_, F("merger.ln.w"), F("merger.ln.b"), H, eps_, y_);
    const int MH = 4 * H;
    for (int r0 = 0; r0 < T; r0 += mrg_rows_) {
      const int rows = std::min(mrg_rows_, T - r0);
      gemm(y_ + (size_t)r0 * MH, rows, MH, W("merger.fc1.w"), MH, f_, 0.f);
      gelu_bias<<<blocks((long long)rows * MH), 256, 0, st_>>>(f_, F("merger.fc1.b"), rows, MH, 0, g_);
      gemm(g_, rows, MH, W("merger.fc2.w"), OUT_, m_, 0.f);
      add_bias<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(m_, F("merger.fc2.b"), rows, OUT_);
      to_bf16<<<blocks((long long)rows * OUT_), 256, 0, st_>>>(m_, (long long)rows * OUT_, o_ + (size_t)r0 * OUT_);
    }
  }
  VE_CUDA(cudaMemcpyAsync(out, o_, (size_t)T * OUT_ * 2, cudaMemcpyDeviceToHost, st_));
  VE_CUDA(cudaStreamSynchronize(st_));
}

}  // namespace ve
