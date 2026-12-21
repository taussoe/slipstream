#pragma once
// Runtime residual-stream steering / directional ablation (abliteration) shared by every model.
//
// File format (VSTEER01, little-endian, ~0.7–1.3 MB per model):
//   Header (32 bytes):
//     char     magic[8]      = "VSTEER01"
//     uint32_t version       = 1
//     uint32_t layers        = L
//     uint32_t dim           = D
//     uint32_t flags         = bit 0: conditional (project out only when dot(x, r) > 0)
//     float    default_alpha = default strength when client requests steer=1.0
//     uint32_t reserved[2]   = {0, 0}
//   Payload:
//     float attn_scale[L]    // post-attention ablation multiplier (0 = skip, keeping fused kernels untouched)
//     float mlp_scale[L]     // post-MLP ablation multiplier (0 = skip)
//     float dirs[L][D]       // unit-normalized direction vector per layer
//
// For each active (layer, subblock), row r, and residual stream s in [0, S):
//   a = row_steer[r] * layer_scale
//   if a == 0: no-op (bit-identical stock behavior for normal requests on the same running engine)
//   dot = <h[r, s], dir[l]>
//   if conditional && dot <= 0: no-op
//   h[r, s] -= (a * dot) * dir[l]
//
// Also includes a lightweight activation capture helper (off during normal serving) so calibrate_steer.py can extract
// post-MLP hidden states directly from the quantized Slipstream engine on 1-2 Sparks without loading BF16 weights.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include "core/check.h"
#ifdef __CUDACC__
#include "kernels/pdl.cuh"
#endif
#include "runtime/model.h"

namespace ve::steer {

constexpr uint32_t FLAG_CONDITIONAL = 1u << 0;

struct Header {
  char magic[8];
  uint32_t version;
  uint32_t layers;
  uint32_t dim;
  uint32_t flags;
  float default_alpha;
  uint32_t reserved;
};
static_assert(sizeof(Header) == 32, "VSTEER01 header must be 32 bytes");

#ifdef __CUDACC__
__device__ __forceinline__ float block_sum(float v, float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  float tot = 0.f;
  if (warp == 0) {
    tot = lane < nwarps ? sh[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sh[0] = tot;
  }
  __syncthreads();
  return sh[0];
}

// Grid: (S, R), Block: 256. Operates in-place on h[R][S][D] (float or __nv_bfloat16).
template <class T>
__global__ void apply_kernel(T* __restrict__ h, int S, int D, const float* __restrict__ row_steer,
                             const float* __restrict__ dir, float layer_scale, int conditional) {
  pdl_wait();
  const int s = blockIdx.x;
  const int r = blockIdx.y;
  const float a = row_steer[r] * layer_scale;
  if (a == 0.f) return;
  T* hr = h + ((size_t)r * S + s) * D;
  float dot = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v;
    if constexpr (std::is_same_v<T, float>) v = hr[i];
    else v = __bfloat162float(hr[i]);
    dot += v * dir[i];
  }
  __shared__ float sh[32];
  dot = block_sum(dot, sh);
  if (conditional && dot <= 0.f) return;
  const float coeff = a * dot;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    if constexpr (std::is_same_v<T, float>) {
      hr[i] -= coeff * dir[i];
    } else {
      hr[i] = __float2bfloat16(__bfloat162float(hr[i]) - coeff * dir[i]);
    }
  }
}

// Calibration capture: stream-mean of row `row_idx` of h[R][S][D] -> out[D] (float32).
// Grid: ((D + 255) / 256), Block: 256.
template <class T>
__global__ void capture_row_kernel(const T* __restrict__ h, int row_idx, int S, int D, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) return;
  float acc = 0.f;
  for (int s = 0; s < S; s++) {
    const T v = h[((size_t)row_idx * S + s) * D + i];
    if constexpr (std::is_same_v<T, float>) acc += v;
    else acc += __bfloat162float(v);
  }
  out[i] = acc * (1.f / (float)S);
}
#endif  // __CUDACC__

inline std::string expand_home(const std::string& p) {
  if (!p.empty() && p[0] == '~') {
    const char* home = std::getenv("HOME");
    if (home) return std::string(home) + p.substr(1);
  }
  return p;
}

class State {
 public:
  State() = default;
  ~State() { free_dev(); }
  State(const State&) = delete;
  State& operator=(const State&) = delete;

  void init(int L, int D, int max_rows, int nslots) {
    L_ = L;
    D_ = D;
    max_rows_ = max_rows;
    nslots_ = nslots;
    attn_scale_.assign(L, 0.f);
    mlp_scale_.assign(L, 0.f);
    slot_steer_.assign(nslots, 0.f);
    row_steer_h_.assign(max_rows, 0.f);
  }

  bool read_file_bytes(const std::string& path_in, std::vector<uint8_t>& out, bool quiet_missing = false) const {
    const std::string path = expand_home(path_in);
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
      if (!quiet_missing) std::fprintf(stderr, "[steer] cannot open %s\n", path.c_str());
      return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz < (std::streamsize)sizeof(Header)) {
      std::fprintf(stderr, "[steer] %s: file too small (%lld B)\n", path.c_str(), (long long)sz);
      return false;
    }
    f.seekg(0);
    out.resize((size_t)sz);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
  }

  // Read VE_STEER on rank 0 (gracefully returns false if unset or file not calibrated yet).
  bool read_env_bytes(std::vector<uint8_t>& out) const {
    const char* e = std::getenv("VE_STEER");
    if (!e || !*e) return false;
    if (!read_file_bytes(e, out, true)) {
      std::fprintf(stderr, "[steer] %s not found (abliteration off until calibrated)\n", expand_home(e).c_str());
      return false;
    }
    return true;
  }

  bool load_bytes(const uint8_t* data, size_t len, cudaStream_t st) {
    if (len < sizeof(Header)) {
      std::fprintf(stderr, "[steer] invalid buffer (%zu bytes)\n", len);
      return false;
    }
    Header h{};
    std::memcpy(&h, data, sizeof h);
    if (std::memcmp(h.magic, "VSTEER01", 8) != 0 || h.version != 1) {
      std::fprintf(stderr, "[steer] bad magic or version (%u)\n", h.version);
      return false;
    }
    if ((int)h.layers != L_ || (int)h.dim != D_) {
      std::fprintf(stderr, "[steer] shape mismatch: file has L=%u D=%u, model has L=%d D=%d\n", h.layers, h.dim, L_, D_);
      return false;
    }
    const size_t need = sizeof(Header) + ((size_t)L_ * 2 + (size_t)L_ * D_) * sizeof(float);
    if (len < need) {
      std::fprintf(stderr, "[steer] truncated payload: got %zu, need %zu\n", len, need);
      return false;
    }
    const float* p = reinterpret_cast<const float*>(data + sizeof(Header));
    attn_scale_.assign(p, p + L_);
    p += L_;
    mlp_scale_.assign(p, p + L_);
    p += L_;
    conditional_ = (h.flags & FLAG_CONDITIONAL) != 0;
    default_alpha_ = h.default_alpha > 0.f ? h.default_alpha : 1.f;
    ensure_dev();
    VE_CUDA(cudaMemcpyAsync(dirs_d_, p, (size_t)L_ * D_ * sizeof(float), cudaMemcpyHostToDevice, st));
    VE_CUDA(cudaMemsetAsync(row_steer_d_, 0, (size_t)max_rows_ * sizeof(float), st));
    VE_CUDA(cudaStreamSynchronize(st));
    // FNV-1a hash of the loaded .vsteer bytes so disk/RAM prefix caches automatically distinguish recalibrations.
    uint32_t hval = 2166136261u;
    for (size_t i = 0; i < len; i++) { hval ^= data[i]; hval *= 16777619u; }
    hash_ = hval ? hval : 1u;
    loaded_ = true;
    int na = 0, nm = 0;
    for (int l = 0; l < L_; l++) {
      if (attn_scale_[l] != 0.f) na++;
      if (mlp_scale_[l] != 0.f) nm++;
    }
    std::fprintf(stderr, "[steer] loaded L=%d D=%d (attn=%d, mlp=%d active layers, %s, default_alpha=%.2f)\n",
                 L_, D_, na, nm, conditional_ ? "conditional" : "unconditional", default_alpha_);
    return true;
  }

  void unload() {
    loaded_ = false;
    hash_ = 0;
    std::fill(attn_scale_.begin(), attn_scale_.end(), 0.f);
    std::fill(mlp_scale_.begin(), mlp_scale_.end(), 0.f);
  }

  bool loaded() const { return loaded_; }
  uint32_t hash() const { return hash_; }
  int layers() const { return L_; }
  int dim() const { return D_; }
  bool active(int l, int sub) const {
    if (!loaded_ || l < 0 || l >= L_) return false;
    return (sub == 0 ? attn_scale_[l] : mlp_scale_[l]) != 0.f;
  }
  float scale(int l, int sub) const { return (sub == 0 ? attn_scale_[l] : mlp_scale_[l]) * default_alpha_; }

  void set_slot(int slot, float alpha) {
    if (slot >= 0 && slot < nslots_) slot_steer_[slot] = alpha;
  }
  float slot_alpha(int slot) const { return (slot >= 0 && slot < nslots_) ? slot_steer_[slot] : 0.f; }

  void upload_uniform(int R, int slot, cudaStream_t st) {
    if (!loaded_) return;
    const float a = slot_alpha(slot);
    std::fill(row_steer_h_.begin(), row_steer_h_.begin() + R, a);
    VE_CUDA(cudaMemcpyAsync(row_steer_d_, row_steer_h_.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice, st));
  }

  void upload_segs(const std::vector<Model::SeqRows>& segs, int R_pad, cudaStream_t st) {
    if (!loaded_) return;
    std::fill(row_steer_h_.begin(), row_steer_h_.begin() + R_pad, 0.f);
    int r = 0;
    for (const auto& s : segs) {
      const float a = slot_alpha(s.slot);
      for (size_t i = 0; i < s.tokens.size() && r < R_pad; i++) row_steer_h_[r++] = a;
    }
    VE_CUDA(cudaMemcpyAsync(row_steer_d_, row_steer_h_.data(), (size_t)R_pad * sizeof(float), cudaMemcpyHostToDevice, st));
  }

#ifdef __CUDACC__
  template <class T>
  void apply(T* h, int R, int S, int l, int sub, cudaStream_t st, int row_off = 0) const {
    if (!active(l, sub) || R <= 0) return;
    const float sc = scale(l, sub);
    apply_kernel<T><<<dim3(S, R), 256, 0, st>>>(h, S, D_, row_steer_d_ + row_off, dirs_d_ + (size_t)l * D_, sc,
                                                conditional_ ? 1 : 0);
  }
#endif

  // ---- Calibration hidden-state capture (off during normal serving) ----
  void enable_capture(bool on) {
    cap_on_ = on;
    if (on && !cap_d_ && L_ > 0 && D_ > 0) {
      VE_CUDA(cudaMalloc(&cap_d_, (size_t)L_ * D_ * sizeof(float)));
    }
  }
  bool capturing() const { return cap_on_; }
  void set_capture_row(int r) { cap_row_ = r; }

#ifdef __CUDACC__
  template <class T>
  void capture(const T* h, int S, int l, cudaStream_t st, int row_override = -1) const {
    if (!cap_on_ || !cap_d_ || l < 0 || l >= L_) return;
    const int r = row_override >= 0 ? row_override : cap_row_;
    if (r < 0) return;
    capture_row_kernel<T><<<(D_ + 255) / 256, 256, 0, st>>>(h, r, S, D_, cap_d_ + (size_t)l * D_);
  }
#endif

  bool read_capture(std::vector<float>& out, cudaStream_t st) const {
    if (!cap_d_ || L_ <= 0 || D_ <= 0) return false;
    out.resize((size_t)L_ * D_);
    VE_CUDA(cudaMemcpyAsync(out.data(), cap_d_, (size_t)L_ * D_ * sizeof(float), cudaMemcpyDeviceToHost, st));
    VE_CUDA(cudaStreamSynchronize(st));
    return true;
  }

 private:
  void ensure_dev() {
    if (!dirs_d_) VE_CUDA(cudaMalloc(&dirs_d_, (size_t)L_ * D_ * sizeof(float)));
    if (!row_steer_d_) VE_CUDA(cudaMalloc(&row_steer_d_, (size_t)max_rows_ * sizeof(float)));
  }

  void free_dev() {
    if (dirs_d_) { cudaFree(dirs_d_); dirs_d_ = nullptr; }
    if (row_steer_d_) { cudaFree(row_steer_d_); row_steer_d_ = nullptr; }
    if (cap_d_) { cudaFree(cap_d_); cap_d_ = nullptr; }
  }

  int L_ = 0, D_ = 0, max_rows_ = 0, nslots_ = 0;
  bool loaded_ = false, conditional_ = true;
  uint32_t hash_ = 0;
  float default_alpha_ = 1.f;
  std::vector<float> attn_scale_, mlp_scale_;
  std::vector<float> slot_steer_, row_steer_h_;
  float* dirs_d_ = nullptr;
  float* row_steer_d_ = nullptr;
  bool cap_on_ = false;
  int cap_row_ = 0;
  float* cap_d_ = nullptr;
};

}  // namespace ve::steer
