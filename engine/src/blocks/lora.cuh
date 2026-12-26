#pragma once
// 0-ms Hot-Swap LoRA adapter kernel & .vlora loader (Fase 5.2).
// Mirrors engine/src/kernels/steer.cuh: one resident base model serves multiple domain
// specialists (coding, Danish, project-specific) at 0 ms switch latency and ~50-150 MB VRAM.
//
// Computes:  y[r, n] += (scale_r) * sum_{k=0..r-1} (sum_{d=0..K-1} x[r, d] * A[k, d]) * B[n, k]
// Binary format (.vlora):
//   Header: magic "VLRA" (4B), uint32 version (1), uint32 n_modules, uint32 rank, float alpha
//   Per module: uint32 name_len, char[name_len], uint32 in_dim, uint32 out_dim,
//               __half A[rank * in_dim], __half B[out_dim * rank]
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/check.h"

namespace ve::blocks {

// Stage 1: h[r, i] = sum_k x[r, k] * A[i, k]  (x: [R, K] f16, A: [rank, K] f16, h: [R, rank] f32)
// Grid: (rank, R), Block: 128
__global__ void lora_shrink_f16(const __half* __restrict__ x, const __half* __restrict__ A,
                                float* __restrict__ h, int R, int K, int rank, float scale) {
  const int i = blockIdx.x, r = blockIdx.y;
  if (i >= rank || r >= R) return;
  const __half* xr = x + (size_t)r * K;
  const __half* ar = A + (size_t)i * K;
  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    acc = fmaf(__half2float(xr[k]), __half2float(ar[k]), acc);
  __shared__ float sm[4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = sm[0] + sm[1] + sm[2] + sm[3];
    h[(size_t)r * rank + i] = s * scale;
  }
}

// Stage 2: y[r, n] += sum_i h[r, i] * B[n, i]  (y: [R, N] f32 in-place, B: [N, rank] f16)
// Grid: ((N + 255) / 256, R), Block: 256
__global__ void lora_expand_add_f32(const float* __restrict__ h, const __half* __restrict__ B,
                                    float* __restrict__ y, int R, int N, int rank) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (n >= N || r >= R) return;
  const float* hr = h + (size_t)r * rank;
  const __half* br = B + (size_t)n * rank;
  float acc = 0.f;
  for (int i = 0; i < rank; i++) acc = fmaf(hr[i], __half2float(br[i]), acc);
  y[(size_t)r * N + n] += acc;
}

struct LoraModule {
  int in_dim = 0, out_dim = 0, rank = 0;
  float scale = 1.f;
  __half* A_d = nullptr;
  __half* B_d = nullptr;
};

class LoraAdapter {
 public:
  LoraAdapter() = default;
  ~LoraAdapter() { clear(); }
  LoraAdapter(const LoraAdapter&) = delete;
  LoraAdapter& operator=(const LoraAdapter&) = delete;

  bool load(const std::string& path) {
    clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {};
    uint32_t ver = 0, n_mod = 0, rank = 0;
    float alpha = 1.f;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n_mod), 4);
    f.read(reinterpret_cast<char*>(&rank), 4);
    f.read(reinterpret_cast<char*>(&alpha), 4);
    if (!f || std::memcmp(magic, "VLRA", 4) != 0 || ver != 1 || rank == 0 || rank > 256) return false;
    rank_ = (int)rank;
    scale_ = alpha / (float)rank;
    for (uint32_t i = 0; i < n_mod; i++) {
      uint32_t nlen = 0, in_d = 0, out_d = 0;
      f.read(reinterpret_cast<char*>(&nlen), 4);
      if (!f || nlen == 0 || nlen > 512) { clear(); return false; }
      std::string name(nlen, '\0');
      f.read(&name[0], nlen);
      f.read(reinterpret_cast<char*>(&in_d), 4);
      f.read(reinterpret_cast<char*>(&out_d), 4);
      const size_t a_n = (size_t)rank * in_d, b_n = (size_t)out_d * rank;
      std::vector<__half> ha(a_n), hb(b_n);
      f.read(reinterpret_cast<char*>(ha.data()), a_n * sizeof(__half));
      f.read(reinterpret_cast<char*>(hb.data()), b_n * sizeof(__half));
      if (!f) { clear(); return false; }
      LoraModule m{(int)in_d, (int)out_d, (int)rank, scale_, nullptr, nullptr};
      VE_CUDA(cudaMalloc(&m.A_d, a_n * sizeof(__half)));
      VE_CUDA(cudaMalloc(&m.B_d, b_n * sizeof(__half)));
      VE_CUDA(cudaMemcpy(m.A_d, ha.data(), a_n * sizeof(__half), cudaMemcpyHostToDevice));
      VE_CUDA(cudaMemcpy(m.B_d, hb.data(), b_n * sizeof(__half), cudaMemcpyHostToDevice));
      mods_.emplace(std::move(name), m);
    }
    return true;
  }

  void clear() {
    for (auto& kv : mods_) {
      if (kv.second.A_d) cudaFree(kv.second.A_d);
      if (kv.second.B_d) cudaFree(kv.second.B_d);
    }
    mods_.clear();
    if (scratch_d_) { cudaFree(scratch_d_); scratch_d_ = nullptr; scratch_cap_ = 0; }
    rank_ = 0;
  }

  bool has(const std::string& name) const { return mods_.find(name) != mods_.end(); }
  int rank() const { return rank_; }
  size_t num_modules() const { return mods_.size(); }

  void apply(const std::string& name, const __half* x, float* y, int R, float strength, cudaStream_t st) {
    if (strength == 0.f) return;
    auto it = mods_.find(name);
    if (it == mods_.end()) return;
    const LoraModule& m = it->second;
    const size_t need = (size_t)R * m.rank;
    if (need > scratch_cap_) {
      if (scratch_d_) cudaFree(scratch_d_);
      VE_CUDA(cudaMalloc(&scratch_d_, need * sizeof(float)));
      scratch_cap_ = need;
    }
    lora_shrink_f16<<<dim3(m.rank, R), 128, 0, st>>>(x, m.A_d, scratch_d_, R, m.in_dim, m.rank, m.scale * strength);
    lora_expand_add_f32<<<dim3((m.out_dim + 255) / 256, R), 256, 0, st>>>(scratch_d_, m.B_d, y, R, m.out_dim, m.rank);
  }

 private:
  int rank_ = 0;
  float scale_ = 1.f;
  std::unordered_map<std::string, LoraModule> mods_;
  float* scratch_d_ = nullptr;
  size_t scratch_cap_ = 0;
};

}  // namespace ve::blocks
