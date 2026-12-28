#pragma once
// Blackwell NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) GEMM via cuBLASLt with BF16 output (285-315 TFLOPS on GB10).
// Repacks standard pack_fragment Fp4Matrix weights into row-major E2M1 + 128x4 swizzled E4M3 scales once at load,
// autotunes the fastest Blackwell kernel per (M, N, K) outside CUDA Graph capture, and runs capture-safe matmuls.
#include <cstdint>
#include <cstdio>
#include <unordered_map>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "core/check.h"
#include "kernels/fp4_types.h"
#ifdef __CUDACC__
#include "kernels/fp4_a4_dense.cuh"
#include "kernels/ops.cuh"
#endif

namespace ve::fp4_lt {

struct LtMatrix {
  const uint8_t* w = nullptr;   // [n, k/2] row-major packed E2M1 (low nibble = even k)
  const uint8_t* s = nullptr;   // [pad128(n), pad4(k/16)] 128x4 swizzled UE4M3 block scales
  float scale2 = 1.f;
  int n = 0, k = 0;
};

#ifdef __CUDACC__
__host__ __device__ constexpr int pad128(int x) { return (x + 127) / 128 * 128; }
__host__ __device__ constexpr int pad4(int x) { return (x + 3) / 4 * 4; }

// cuBLASLt 128x4 block-scale layout index for logical row r and 16-element block b (kb = pad4(K / 16))
__host__ __device__ __forceinline__ size_t swizzle_idx(int r, int b, int kb) {
  const int rt = r >> 7, ri = r & 127;
  const int kt = b >> 2, ki = b & 3;
  const int sm = ri & 31, sg = ri >> 5;
  return (size_t)(rt * (kb >> 2) + kt) * 512 + (sm << 4) + (sg << 2) + ki;
}

__host__ __device__ constexpr size_t scale_bytes(int rows, int K) {
  return (size_t)pad128(rows) * pad4(K / 16);
}

// Inverse of pack_fragment: unpacks Fp4Matrix tiles -> row-major E2M1 [n, k/2] + 128x4 swizzled scales [pad128(n), k/16].
// grid (k / 64, n / 16), block 64 (one thread per (row-in-16, 16-block-in-64)).
static __global__ void repack_frag_to_lt(Fp4Matrix src, uint8_t* __restrict__ dst_w, uint8_t* __restrict__ dst_s) {
  const int kt = blockIdx.x, mt = blockIdx.y, KT = gridDim.x;
  const int rr = threadIdx.x >> 2, j = threadIdx.x & 3;
  const size_t tile = (size_t)mt * KT + kt;
  const int row = mt * 16 + rr;
  const int kb = pad4(src.k >> 4);
  dst_s[swizzle_idx(row, kt * 4 + j, kb)] = src.s[tile * 64 + rr * 4 + j];
  const int g = rr & 7, rhi = rr >> 3;
  uint8_t* out = dst_w + (size_t)row * (src.k >> 1) + kt * 32 + j * 8;
#pragma unroll
  for (int e = 0; e < 16; e += 2) {
    const int hi8 = e >> 3, t = (e & 7) >> 1, b = rhi + 2 * hi8, lane = g * 4 + t;
    out[e >> 1] = src.w[tile * 512 + lane * 16 + j * 4 + b];
  }
}

// Dynamic per-row + per-16-block NVFP4 activation quantization directly into cuBLASLt row-major E2M1 + 128x4 swizzled scales.
// grid R, block 256
static __global__ void quant_rows_lt(const __half* __restrict__ x, int R, int K, uint8_t* __restrict__ q_rm,
                                     uint8_t* __restrict__ qs_sw, float* __restrict__ s2_out) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= R) return;
  const __half* xr = x + (size_t)r * K;
  const int nb = K >> 4, kb = pad4(nb);
  float rmax = 0.f;
  for (int b = tid; b < nb; b += 256) {
    const uint4 u0 = reinterpret_cast<const uint4*>(xr + b * 16)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr + b * 16)[1];
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
  }
  const float row_amax = fp4_a4::block_max(rmax, sh);
  const float row_s2 = row_amax > 0.f ? fmaxf(row_amax / (6.f * 448.f), 1e-12f) : 1.f;
  if (tid == 0) s2_out[r] = row_s2;

  uint8_t* qr = q_rm + (size_t)r * (K >> 1);
  for (int b = tid; b < nb; b += 256) {
    const uint4 u0 = reinterpret_cast<const uint4*>(xr + b * 16)[0];
    const uint4 u1 = reinterpret_cast<const uint4*>(xr + b * 16)[1];
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
    float v[16], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
      v[2 * i] = f0.x; v[2 * i + 1] = f0.y;
      v[8 + 2 * i] = f1.x; v[8 + 2 * i + 1] = f1.y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
    float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), row_s2);
    if (scf == 0.f) scf = 1.f;
    const float inv = __frcp_rn(scf);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w0 |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
    for (int i = 0; i < 8; i++) w1 |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
    *reinterpret_cast<uint2*>(qr + b * 8) = make_uint2(w0, w1);
    qs_sw[swizzle_idx(r, b, kb)] = sc8;
  }
}

// Single-pass NVFP4 quantization when row_s2[r] was already computed by the producer (e.g. silu_mul_bf16).
// grid (ceil((K/16)/256), R), block 256
static __global__ void quant_rows_lt_fast(const __half* __restrict__ x, int R, int K, const float* __restrict__ s2_in,
                                          uint8_t* __restrict__ q_rm, uint8_t* __restrict__ qs_sw) {
  const int r = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x;
  const int nb = K >> 4;
  if (r >= R || b >= nb) return;
  const int kb = pad4(nb);
  const float row_s2 = s2_in[r];
  const __half* xr = x + (size_t)r * K + b * 16;
  const uint4 u0 = reinterpret_cast<const uint4*>(xr)[0];
  const uint4 u1 = reinterpret_cast<const uint4*>(xr)[1];
  const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
  const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
  float v[16], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 f0 = __half22float2(h0[i]), f1 = __half22float2(h1[i]);
    v[2 * i] = f0.x; v[2 * i + 1] = f0.y;
    v[8 + 2 * i] = f1.x; v[8 + 2 * i + 1] = f1.y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
  }
  const __nv_fp8_storage_t sc8 = __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.f), row_s2), __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(sc8, __NV_E4M3);
  float scf = __fmul_rn(__half2float(*reinterpret_cast<const __half*>(&hr)), row_s2);
  if (scf == 0.f) scf = 1.f;
  const float inv = __frcp_rn(scf);
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) w0 |= fp4_a4::e2m1_code(v[i] * inv) << (4 * i);
#pragma unroll
  for (int i = 0; i < 8; i++) w1 |= fp4_a4::e2m1_code(v[8 + i] * inv) << (4 * i);
  *reinterpret_cast<uint2*>(q_rm + (size_t)r * (K >> 1) + b * 8) = make_uint2(w0, w1);
  qs_sw[swizzle_idx(r, b, kb)] = sc8;
}
#endif  // __CUDACC__

class Runner {
 public:
  static constexpr size_t WS_BYTES = 32ull << 20;

  Runner() = default;
  ~Runner() { destroy(); }

  void init(void* ws, size_t ws_bytes) {
    if (lt_) return;
    ws_ = ws;
    ws_bytes_ = ws_bytes;
    VE_CHECK(cublasLtCreate(&lt_) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
    VE_CHECK(cublasLtMatmulPreferenceCreate(&pref_) == CUBLAS_STATUS_SUCCESS, "cublasLtMatmulPreferenceCreate failed");
    VE_CHECK(cublasLtMatmulPreferenceSetAttribute(pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_,
                                                  sizeof(ws_bytes_)) == CUBLAS_STATUS_SUCCESS,
             "cublasLt pref ws");
    VE_CHECK(cublasLtMatmulDescCreate(&desc_, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc create");
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS, "opT");
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS, "opN");
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS, "smA");
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS, "smB");
    VE_CHECK(cublasLtMatmulDescCreate(&desc_bf16_, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc_bf16 create");
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_bf16_, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS, "bf16 opT");
    VE_CHECK(cublasLtMatmulDescSetAttribute(desc_bf16_, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS, "bf16 opN");
  }

  void destroy() {
    for (auto& kv : plans_) {
      if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
      if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
      if (kv.second.lD) cublasLtMatrixLayoutDestroy(kv.second.lD);
    }
    plans_.clear();
    if (desc_bf16_) { cublasLtMatmulDescDestroy(desc_bf16_); desc_bf16_ = nullptr; }
    if (desc_) { cublasLtMatmulDescDestroy(desc_); desc_ = nullptr; }
    if (pref_) { cublasLtMatmulPreferenceDestroy(pref_); pref_ = nullptr; }
    if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
  }

  // Must be called OUTSIDE CUDA Graph capture (e.g. inside set_attrs<R>()) to select & cache the fastest Blackwell algo.
  void tune(const LtMatrix& W, const uint8_t* q_rm, const uint8_t* qs_sw, void* y, int R, cudaStream_t st) {
    const uint64_t key = make_key(W.n, R, W.k);
    if (plans_.count(key)) return;
    Plan p{};
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_4F_E2M1, W.k, W.n, W.k) == CUBLAS_STATUS_SUCCESS, "lA");
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_4F_E2M1, W.k, R, W.k) == CUBLAS_STATUS_SUCCESS, "lB");
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lD, CUDA_R_16BF, W.n, R, W.n) == CUBLAS_STATUS_SUCCESS, "lD");
    cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.s, sizeof(W.s));
    cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &qs_sw, sizeof(qs_sw));
    cublasLtMatmulHeuristicResult_t heur[32];
    int ret = 0;
    VE_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, desc_, p.lA, p.lB, p.lD, p.lD, pref_, 32, heur, &ret) == CUBLAS_STATUS_SUCCESS &&
             ret > 0, "cublasLt NVFP4 heuristic failed M=%d N=%d K=%d (ret=%d)", W.n, R, W.k, ret);
    float alpha = W.scale2, beta = 0.f;
    double best_ms = 1e30;
    bool found = false;
    cudaEvent_t e0, e1;
    VE_CUDA(cudaEventCreate(&e0));
    VE_CUDA(cudaEventCreate(&e1));
    for (int i = 0; i < ret; i++) {
      if (cublasLtMatmul(lt_, desc_, &alpha, W.w, p.lA, q_rm, p.lB, &beta, y, p.lD, y, p.lD, &heur[i].algo, ws_, ws_bytes_, st) !=
          CUBLAS_STATUS_SUCCESS)
        continue;
      VE_CUDA(cudaStreamSynchronize(st));
      VE_CUDA(cudaEventRecord(e0, st));
      for (int rep = 0; rep < 3; rep++)
        cublasLtMatmul(lt_, desc_, &alpha, W.w, p.lA, q_rm, p.lB, &beta, y, p.lD, y, p.lD, &heur[i].algo, ws_, ws_bytes_, st);
      VE_CUDA(cudaEventRecord(e1, st));
      VE_CUDA(cudaEventSynchronize(e1));
      float ms = 0.f;
      VE_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (!found || ms < best_ms) {
        best_ms = ms;
        p.algo = heur[i].algo;
        found = true;
      }
    }
    VE_CUDA(cudaEventDestroy(e0));
    VE_CUDA(cudaEventDestroy(e1));
    VE_CHECK(found, "cublasLt NVFP4: no runnable algo for M=%d N=%d K=%d", W.n, R, W.k);
    plans_.emplace(key, p);
  }

  // Capture-safe matmul: outputs BF16 y[R, W.n] = W.scale2 * (W_e2m1_s @ x_e2m1_s^T) (multiply by s2[r] in consumer).
  void run(const LtMatrix& W, const uint8_t* q_rm, const uint8_t* qs_sw, __nv_bfloat16* y, int R, cudaStream_t st) {
    const auto it = plans_.find(make_key(W.n, R, W.k));
    VE_CHECK(it != plans_.end(), "cublasLt NVFP4: missing tuned plan M=%d N=%d K=%d", W.n, R, W.k);
    const Plan& p = it->second;
    cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.s, sizeof(W.s));
    cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &qs_sw, sizeof(qs_sw));
    const float alpha = W.scale2, beta = 0.f;
    const cublasStatus_t st_lt =
        cublasLtMatmul(lt_, desc_, &alpha, W.w, p.lA, q_rm, p.lB, &beta, y, p.lD, y, p.lD, &p.algo, ws_, ws_bytes_, st);
    VE_CHECK(st_lt == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed (%d) M=%d N=%d K=%d", (int)st_lt, W.n, R, W.k);
  }

  // Autotune & run capture-safe BF16 x BF16 -> FP32 Tensor Core matmul: Y[R, N] = X[R, K] @ W[N, K]^T.
  void tune_bf16(int N, int R, int K, const __nv_bfloat16* W, const __nv_bfloat16* X, float* Y, cudaStream_t st) {
    const uint64_t key = make_key(N, R, K) | (1ull << 63);
    if (plans_.count(key)) return;
    Plan p{};
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS, "bf16 lA");
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16BF, K, R, K) == CUBLAS_STATUS_SUCCESS, "bf16 lB");
    VE_CHECK(cublasLtMatrixLayoutCreate(&p.lD, CUDA_R_32F, N, R, N) == CUBLAS_STATUS_SUCCESS, "bf16 lD");
    cublasLtMatmulHeuristicResult_t heur[16];
    int ret = 0;
    VE_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, desc_bf16_, p.lA, p.lB, p.lD, p.lD, pref_, 16, heur, &ret) ==
                     CUBLAS_STATUS_SUCCESS && ret > 0,
             "cublasLt BF16 heuristic failed M=%d N=%d K=%d (ret=%d)", N, R, K, ret);
    const float alpha = 1.f, beta = 0.f;
    double best_ms = 1e30;
    bool found = false;
    cudaEvent_t e0, e1;
    VE_CUDA(cudaEventCreate(&e0));
    VE_CUDA(cudaEventCreate(&e1));
    for (int i = 0; i < ret; i++) {
      if (cublasLtMatmul(lt_, desc_bf16_, &alpha, W, p.lA, X, p.lB, &beta, Y, p.lD, Y, p.lD, &heur[i].algo, ws_,
                         ws_bytes_, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      VE_CUDA(cudaStreamSynchronize(st));
      VE_CUDA(cudaEventRecord(e0, st));
      for (int rep = 0; rep < 3; rep++)
        cublasLtMatmul(lt_, desc_bf16_, &alpha, W, p.lA, X, p.lB, &beta, Y, p.lD, Y, p.lD, &heur[i].algo, ws_,
                       ws_bytes_, st);
      VE_CUDA(cudaEventRecord(e1, st));
      VE_CUDA(cudaEventSynchronize(e1));
      float ms = 0.f;
      VE_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (!found || ms < best_ms) {
        best_ms = ms;
        p.algo = heur[i].algo;
        found = true;
      }
    }
    VE_CUDA(cudaEventDestroy(e0));
    VE_CUDA(cudaEventDestroy(e1));
    VE_CHECK(found, "cublasLt BF16: no runnable algo for M=%d N=%d K=%d", N, R, K);
    plans_.emplace(key, p);
  }

  void run_bf16(int N, int R, int K, const __nv_bfloat16* W, const __nv_bfloat16* X, float* Y, cudaStream_t st) {
    const auto it = plans_.find(make_key(N, R, K) | (1ull << 63));
    VE_CHECK(it != plans_.end(), "cublasLt BF16: missing tuned plan M=%d N=%d K=%d", N, R, K);
    const Plan& p = it->second;
    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st_lt =
        cublasLtMatmul(lt_, desc_bf16_, &alpha, W, p.lA, X, p.lB, &beta, Y, p.lD, Y, p.lD, &p.algo, ws_, ws_bytes_, st);
    VE_CHECK(st_lt == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul BF16 failed (%d) M=%d N=%d K=%d", (int)st_lt, N, R, K);
  }

 private:
  struct Plan {
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lD = nullptr;
    cublasLtMatmulAlgo_t algo{};
  };
  static uint64_t make_key(int M, int N, int K) {
    return ((uint64_t)(uint32_t)M << 36) ^ ((uint64_t)(uint32_t)N << 18) ^ (uint64_t)(uint32_t)K;
  }

  cublasLtHandle_t lt_ = nullptr;
  cublasLtMatmulPreference_t pref_ = nullptr;
  cublasLtMatmulDesc_t desc_ = nullptr;
  cublasLtMatmulDesc_t desc_bf16_ = nullptr;
  void* ws_ = nullptr;
  size_t ws_bytes_ = 0;
  std::unordered_map<uint64_t, Plan> plans_;
};

}  // namespace ve::fp4_lt
