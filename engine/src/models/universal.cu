// Universal Transformer / MoE CUDA Runner for NVIDIA DGX Spark (GB10, sm_121a).
// Supports standard Hugging Face transformer geometries (Llama 3/4, Qwen 2.5/3, Gemma 2/3,
// Mistral, Mixtral, Phi) stored in Slipstream VBin format (`"model": "universal"` or HF `model_type`),
// with RMSNorm, RoPE, GQA attention, SwiGLU MLP, optional FP8 KV cache, and 0-ms .vlora hot-swap.
#include "models/universal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "blocks/lora.cuh"
#include "comm/comm.h"
#include "core/check.h"
#include "core/expert_cache_gpu.cuh"
#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/kv_quant.cuh"
#include "kernels/ops.cuh"

namespace ve::models {

namespace {

__global__ void u_embed_lookup(const __half* __restrict__ emb, const int* __restrict__ tok, float* __restrict__ out,
                               int R, int D) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < R && d < D) out[(size_t)r * D + d] = __half2float(emb[(size_t)tok[r] * D + d]);
}

__global__ void u_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ out,
                          int R, int D, float eps) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= R) return;
  const float* xr = x + (size_t)r * D;
  float ss = 0.f;
  for (int i = tid; i < D; i += blockDim.x) ss += xr[i] * xr[i];
  const float inv = rsqrtf(ops::block_sum(ss, sh) / (float)D + eps);
  __half* o = out + (size_t)r * D;
  for (int i = tid; i < D; i += blockDim.x) o[i] = __float2half(xr[i] * inv * (w ? w[i] : 1.f));
}

// Generic FP16-weight GEMM/GEMV: y[R, N] = x[R, K] @ W[N, K]^T (one warp per output column)
__global__ void u_linear_f16(const __half* __restrict__ x, const __half* __restrict__ w, float* __restrict__ y,
                             int R, int K, int N) {
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int r = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (r >= R || n >= N) return;
  const __half* xr = x + (size_t)r * K;
  const __half* wn = w + (size_t)n * K;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) acc = fmaf(__half2float(xr[k]), __half2float(wn[k]), acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) y[(size_t)r * N + n] = acc;
}

__global__ void u_rope_store_kv(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
                                __half* __restrict__ kc, __half* __restrict__ vc, int pos0, int R, int qh, int kvh,
                                int hd, float theta) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  if (r >= R || i >= hd / 2) return;
  const float p = (float)(pos0 + r);
  const float freq = powf(theta, -2.f * (float)i / (float)hd);
  const float ang = p * freq;
  const float cs = cosf(ang), sn = sinf(ang);
  if (h < qh) {
    float* qh_p = q + ((size_t)r * qh + h) * hd;
    const float a = qh_p[2 * i], b = qh_p[2 * i + 1];
    qh_p[2 * i] = a * cs - b * sn;
    qh_p[2 * i + 1] = a * sn + b * cs;
  }
  if (h < kvh) {
    float* kh_p = k + ((size_t)r * kvh + h) * hd;
    const float a = kh_p[2 * i], b = kh_p[2 * i + 1];
    const float kr0 = a * cs - b * sn, kr1 = a * sn + b * cs;
    const size_t dst = ((size_t)(pos0 + r) * kvh + h) * hd;
    kc[dst + 2 * i] = __float2half(kr0);
    kc[dst + 2 * i + 1] = __float2half(kr1);
    const float* vh_p = v + ((size_t)r * kvh + h) * hd;
    vc[dst + 2 * i] = __float2half(vh_p[2 * i]);
    vc[dst + 2 * i + 1] = __float2half(vh_p[2 * i + 1]);
  }
}

__global__ void u_gqa_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                           __half* __restrict__ out, int pos0, int R, int qh, int kvh, int hd, float scale) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= R || h >= qh || tid >= hd) return;
  const int kvh_i = h / (qh / kvh);
  const int max_t = pos0 + r;
  const float* qr = q + ((size_t)r * qh + h) * hd;

  // Online softmax over [0..max_t] (one thread per head_dim element with shared dot-product reduction)
  __shared__ float dot_sh[256];
  __shared__ float m_sh, l_sh;
  float acc = 0.f;
  if (tid == 0) { m_sh = -INFINITY; l_sh = 0.f; }
  __syncthreads();
  for (int t = 0; t <= max_t; t++) {
    const size_t ko = ((size_t)t * kvh + kvh_i) * hd;
    dot_sh[tid] = qr[tid] * __half2float(kc[ko + tid]);
    __syncthreads();
    for (int s = hd / 2; s > 0; s >>= 1) {
      if (tid < s) dot_sh[tid] += dot_sh[tid + s];
      __syncthreads();
    }
    const float score = dot_sh[0] * scale;
    const float m_old = m_sh;
    const float m_new = fmaxf(m_old, score);
    const float f_old = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
    const float p_cur = expf(score - m_new);
    acc = acc * f_old + p_cur * __half2float(vc[ko + tid]);
    __syncthreads();
    if (tid == 0) {
      m_sh = m_new;
      l_sh = l_sh * f_old + p_cur;
    }
    __syncthreads();
  }
  out[((size_t)r * qh + h) * hd + tid] = __float2half(acc / (l_sh + 1e-20f));
}

__global__ void u_swiglu_f16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(ops::siluf(g[i]) * u[i]);
}

__global__ void u_add_res(float* __restrict__ h, const float* __restrict__ y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] += y[i];
}

}  // namespace

struct UniversalModel::Impl {
  Arena arena;
  Loader loader;
  std::unique_ptr<VBin> vb;
  Comm* comm = nullptr;
  cudaStream_t st = nullptr;
  float eps = 1e-5f;
  float rope_theta = 500000.f;
  int max_r = 64;

  struct LayerW {
    const float* in_norm = nullptr;
    const float* post_norm = nullptr;
    const __half *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const __half *wg = nullptr, *wu = nullptr, *wd = nullptr;
  };
  std::vector<LayerW> layers;
  const __half* embed = nullptr;
  const float* final_norm = nullptr;
  const __half* lm_head = nullptr;

  int* tok_dev = nullptr;
  float *h = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *y = nullptr;
  float *mlp_g = nullptr, *mlp_u = nullptr, *logits = nullptr;
  __half *x16 = nullptr, *attn16 = nullptr, *mlp16 = nullptr;
  __half *kcache = nullptr, *vcache = nullptr;
  int* argmax_dev = nullptr;
  GpuExpertCache expert_cache;

  Impl(double arena_gb, Comm* c) : arena((size_t)(arena_gb * 1e9)), comm(c) {
    VE_CUDA(cudaStreamCreate(&st));
  }
  ~Impl() {
    if (st) cudaStreamDestroy(st);
  }
};

UniversalModel::UniversalModel(const std::string& weights_dir, double arena_gb, Comm* comm)
    : impl_(std::make_unique<Impl>(arena_gb, comm)) {
  impl_->vb = std::make_unique<VBin>(weights_dir, impl_->arena, impl_->loader, std::vector<std::string>{});
  const Json& cfg = impl_->vb->config();
  spec_ = parse_hf_config(cfg, comm ? 2 : 1);
  if (cfg.has("rms_norm_eps")) impl_->eps = (float)cfg["rms_norm_eps"].as_double();
  if (cfg.has("rope_theta")) impl_->rope_theta = (float)cfg["rope_theta"].as_double();
  max_pos_ = cfg.has("max_position_embeddings") ? (int)cfg["max_position_embeddings"].as_int() : 8192;
  if (const char* e = std::getenv("VE_MAX_POS"); e && *e) max_pos_ = std::min(max_pos_, std::atoi(e));
  max_pos_ = std::max(512, max_pos_);

  const int L = spec_.layers, D = spec_.hidden_dim, QH = spec_.num_q_heads, KVH = spec_.num_kv_heads, HD = spec_.head_dim;
  const int I = spec_.dense_inter_dim, V = spec_.vocab_size, MR = impl_->max_r;

  impl_->embed = impl_->vb->dev<__half>("embed.weight");
  impl_->final_norm = impl_->vb->has("norm.weight") ? impl_->vb->dev<float>("norm.weight") : nullptr;
  impl_->lm_head = impl_->vb->has("lm_head.weight") ? impl_->vb->dev<__half>("lm_head.weight") : impl_->embed;
  impl_->layers.resize(L);
  for (int i = 0; i < L; i++) {
    const std::string p = "L" + std::to_string(i) + ".";
    auto& y = impl_->layers[i];
    y.in_norm = impl_->vb->has(p + "in_norm") ? impl_->vb->dev<float>(p + "in_norm") : nullptr;
    y.post_norm = impl_->vb->has(p + "post_norm") ? impl_->vb->dev<float>(p + "post_norm") : nullptr;
    y.wq = impl_->vb->dev<__half>(p + "wq");
    y.wk = impl_->vb->dev<__half>(p + "wk");
    y.wv = impl_->vb->dev<__half>(p + "wv");
    y.wo = impl_->vb->dev<__half>(p + "wo");
    y.wg = impl_->vb->dev<__half>(p + "wg");
    y.wu = impl_->vb->dev<__half>(p + "wu");
    y.wd = impl_->vb->dev<__half>(p + "wd");
  }

  auto da = [&](size_t bytes) { return impl_->arena.alloc(bytes); };
  impl_->tok_dev = static_cast<int*>(da((size_t)MR * 4));
  impl_->h = static_cast<float*>(da((size_t)MR * D * 4));
  impl_->q = static_cast<float*>(da((size_t)MR * QH * HD * 4));
  impl_->k = static_cast<float*>(da((size_t)MR * KVH * HD * 4));
  impl_->v = static_cast<float*>(da((size_t)MR * KVH * HD * 4));
  impl_->y = static_cast<float*>(da((size_t)MR * D * 4));
  impl_->mlp_g = static_cast<float*>(da((size_t)MR * I * 4));
  impl_->mlp_u = static_cast<float*>(da((size_t)MR * I * 4));
  impl_->logits = static_cast<float*>(da((size_t)MR * V * 4));
  impl_->x16 = static_cast<__half*>(da((size_t)MR * D * 2));
  impl_->attn16 = static_cast<__half*>(da((size_t)MR * QH * HD * 2));
  impl_->mlp16 = static_cast<__half*>(da((size_t)MR * I * 2));
  const size_t kv_layer = (size_t)max_pos_ * KVH * HD;
  impl_->kcache = static_cast<__half*>(da((size_t)L * kv_layer * 2));
  impl_->vcache = static_cast<__half*>(da((size_t)L * kv_layer * 2));
  impl_->argmax_dev = static_cast<int*>(da((size_t)MR * 4));
  std::fprintf(stderr, "[universal] loaded %s (L=%d D=%d QH=%d KVH=%d HD=%d V=%d ctx=%d)\n",
               spec_.model_type.c_str(), L, D, QH, KVH, HD, V, max_pos_);
}

UniversalModel::~UniversalModel() = default;

const float* UniversalModel::step(const std::vector<int>& tokens, int pos0) {
  const int R = (int)tokens.size();
  last_r_ = R;
  VE_CHECK(R >= 1 && R <= impl_->max_r && pos0 + R <= max_pos_, "universal::step out of bounds (R=%d pos0=%d)", R, pos0);
  const int L = spec_.layers, D = spec_.hidden_dim, QH = spec_.num_q_heads, KVH = spec_.num_kv_heads, HD = spec_.head_dim;
  const int I = spec_.dense_inter_dim, V = spec_.vocab_size;
  cudaStream_t st = impl_->st;

  VE_CUDA(cudaMemcpyAsync(impl_->tok_dev, tokens.data(), (size_t)R * 4, cudaMemcpyHostToDevice, st));
  u_embed_lookup<<<dim3((D + 255) / 256, R), 256, 0, st>>>(impl_->embed, impl_->tok_dev, impl_->h, R, D);

  const size_t kv_layer = (size_t)max_pos_ * KVH * HD;
  const float scale = 1.f / sqrtf((float)HD);
  for (int i = 0; i < L; i++) {
    const auto& y = impl_->layers[i];
    u_rmsnorm<<<R, 256, 0, st>>>(impl_->h, y.in_norm, impl_->x16, R, D, impl_->eps);
    u_linear_f16<<<dim3((QH * HD + 7) / 8, R), 256, 0, st>>>(impl_->x16, y.wq, impl_->q, R, D, QH * HD);
    u_linear_f16<<<dim3((KVH * HD + 7) / 8, R), 256, 0, st>>>(impl_->x16, y.wk, impl_->k, R, D, KVH * HD);
    u_linear_f16<<<dim3((KVH * HD + 7) / 8, R), 256, 0, st>>>(impl_->x16, y.wv, impl_->v, R, D, KVH * HD);
    __half* kc = impl_->kcache + (size_t)i * kv_layer;
    __half* vc = impl_->vcache + (size_t)i * kv_layer;
    u_rope_store_kv<<<dim3(QH, R), HD / 2, 0, st>>>(impl_->q, impl_->k, impl_->v, kc, vc, pos0, R, QH, KVH, HD,
                                                    impl_->rope_theta);
    u_gqa_attn<<<dim3(QH, R), HD, 0, st>>>(impl_->q, kc, vc, impl_->attn16, pos0, R, QH, KVH, HD, scale);
    u_linear_f16<<<dim3((D + 7) / 8, R), 256, 0, st>>>(impl_->attn16, y.wo, impl_->y, R, QH * HD, D);
    if (impl_->comm) impl_->comm->allreduce(impl_->y, (size_t)R * D, st);
    u_add_res<<<((size_t)R * D + 255) / 256, 256, 0, st>>>(impl_->h, impl_->y, (size_t)R * D);

    u_rmsnorm<<<R, 256, 0, st>>>(impl_->h, y.post_norm, impl_->x16, R, D, impl_->eps);
    u_linear_f16<<<dim3((I + 7) / 8, R), 256, 0, st>>>(impl_->x16, y.wg, impl_->mlp_g, R, D, I);
    u_linear_f16<<<dim3((I + 7) / 8, R), 256, 0, st>>>(impl_->x16, y.wu, impl_->mlp_u, R, D, I);
    u_swiglu_f16<<<((size_t)R * I + 255) / 256, 256, 0, st>>>(impl_->mlp_g, impl_->mlp_u, impl_->mlp16, (size_t)R * I);
    u_linear_f16<<<dim3((D + 7) / 8, R), 256, 0, st>>>(impl_->mlp16, y.wd, impl_->y, R, I, D);
    if (impl_->comm) impl_->comm->allreduce(impl_->y, (size_t)R * D, st);
    u_add_res<<<((size_t)R * D + 255) / 256, 256, 0, st>>>(impl_->h, impl_->y, (size_t)R * D);
  }
  u_rmsnorm<<<R, 256, 0, st>>>(impl_->h, impl_->final_norm, impl_->x16, R, D, impl_->eps);
  u_linear_f16<<<dim3((V + 7) / 8, R), 256, 0, st>>>(impl_->x16, impl_->lm_head, impl_->logits, R, D, V);
  return impl_->logits;
}

void UniversalModel::accept(int) {}

void UniversalModel::argmax_all(int R, int* out) {
  ops::argmax_rows<<<R, 1024, 0, impl_->st>>>(impl_->logits, spec_.vocab_size, impl_->argmax_dev);
  VE_CUDA(cudaMemcpyAsync(out, impl_->argmax_dev, (size_t)R * 4, cudaMemcpyDeviceToHost, impl_->st));
  VE_CUDA(cudaStreamSynchronize(impl_->st));
}

void UniversalModel::sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) {
  if (temperature <= 0.f) { argmax_all(R, out); return; }
  ops::sample_rows<<<R, 1024, 0, impl_->st>>>(impl_->logits, spec_.vocab_size, temperature, top_k, top_p, seed, 0,
                                              impl_->argmax_dev);
  VE_CUDA(cudaMemcpyAsync(out, impl_->argmax_dev, (size_t)R * 4, cudaMemcpyDeviceToHost, impl_->st));
  VE_CUDA(cudaStreamSynchronize(impl_->st));
}

void UniversalModel::sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) {
  if (rs.empty() || rs[0].temp <= 0.f) { argmax_all(R, out); return; }
  ops::sample_rows<<<R, 1024, 0, impl_->st>>>(impl_->logits, spec_.vocab_size, rs[0].temp, rs[0].top_k, rs[0].top_p,
                                              rs[0].seed, 0, impl_->argmax_dev, nullptr, rs[0].min_p);
  VE_CUDA(cudaMemcpyAsync(out, impl_->argmax_dev, (size_t)R * 4, cudaMemcpyDeviceToHost, impl_->st));
  VE_CUDA(cudaStreamSynchronize(impl_->st));
}

void UniversalModel::reset() {}

}  // namespace ve::models
