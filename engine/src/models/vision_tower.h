#pragma once
// Vision towers of the served models (research/18): image / video patches -> one embedding row per merged 2x2 patch
// block, the rows that replace the image's placeholder tokens in the prompt.
//   GLM-5.3-Flash (glm5_next_vision): patch 14, 24 blocks of 1024 (RMSNorm, q/k RMSNorm, SwiGLU with clamp), post
//     RMSNorm, 2x2 downsample conv, merger (proj, LayerNorm, GELU, SwiGLU) -> 4096. tools/convert_glm5_vision.py.
//   Qwen3.8-Flash-Next (qwen3_5_vision): patch 16, learned 48x48 position grid (bilinear), 27 blocks of 1152 (LayerNorm,
//     head dim 72, gelu(tanh) MLP), merger (LayerNorm per patch, 4 patches -> fc1 -> GELU -> fc2) -> 2560.
//     tools/convert_qwen_vision.py.
//   DeepSeek-V4.1-Flash (deepseek_v41_vision): patch 14 (one frame), 32 blocks of 1024 (RMSNorm, SwiGLU without bias or
//     clamp), final RMSNorm, aligner (3x3 unfold, Linear + GELU + Linear) -> 5120; encode returns the image's whole prompt
//     span (learned start, rows of cells each closed by a learned newline, learned end). tools/convert_dsv41_vision.py.
// All: axial 2D RoPE, full attention within each image / video temporal pair (flash attention, bf16 mma), cuBLAS bf16
// GEMMs with fp32 accumulation, fp32 residual stream. Validated against ref/glm5_vision.py and ref/qwen_vision.py
// (numpy fp32, equal to transformers).
#include <cstdint>
#include <mutex>
#include <string>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "core/vbin.h"

namespace ve {

class VisionTower {
 public:
  enum Kind { GLM5, QWEN, DSV41, GLIMMER, PIXTRAL };
  // max_tokens: merged tokens of the largest image / temporal pair (4 patches each; DSV41: 3x3 cells); scratch is sized
  // for it
  VisionTower(const std::string& dir, Arena& arena, Loader& loader, int max_tokens);
  ~VisionTower();
  int max_tokens() const { return max_tokens_; }
  int out_dim() const { return OUT_; }
  int patch_dim() const { return PK_; }
  Kind kind() const { return kind_; }
  // patches [t * gh * gw][patch_dim()] float32 (ref/*_vision.py order; an image: t = 1, its frame repeated) ->
  // out [t * gh * gw / 4][out_dim()] bf16 (host). Attention within each temporal pair; long videos in passes of up to
  // max_tokens. Thread-safe (own stream); false if one pair exceeds max_tokens.
  bool encode(const float* patches, int t, int gh, int gw, uint16_t* out);
  // the rows encode() returns for one image (t = 1) of gh x gw patches: GLM / Qwen gh * gw / 4; DSV41 its span,
  // ceil(gh / 3) * (ceil(gw / 3) + 1) + 2
  int out_rows(int gh, int gw) const;

 private:
  void encode_chunk(const float* patches, int G, int gh, int gw, uint16_t* out);
  void gemm(const void* x, int rows, int k, const __nv_bfloat16* w, int n, float* y, float beta, int ldy = 0);
  VBin vb_;
  Kind kind_ = GLM5;
  int max_tokens_, depth_ = 0, H_ = 1024, I_ = 4096, PI_ = 0, NH_ = 16, HD_ = 64, HDP_ = 64, P_ = 14, PK_ = 1176, OUT_ = 4096;
  int side_ = 0;   // Qwen: the learned position grid's side
  int M_ = 2;      // merge: 2x2 patches per token (GLM, Qwen), DSV41's aligner 3x3
  float theta_ = 10000.f, eps_ = 1e-5f;
  cudaStream_t st_ = nullptr;
  cublasHandle_t cb_ = nullptr;
  std::mutex mu_;
  float *pin_ = nullptr, *x_ = nullptr, *f_ = nullptr, *m_ = nullptr, *pw8_ = nullptr;
  __nv_bfloat16 *y_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *o_ = nullptr, *g_ = nullptr;
  int *ph_ = nullptr, *pw_ = nullptr, *pidx_ = nullptr;
  int mlp_rows_ = 2048, mrg_rows_ = 512;
};

}  // namespace ve
