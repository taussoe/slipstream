#pragma once
// DFlash2 block drafter (research/14-dflash2-spec.md, research/24-qwen27b-single-stream.md).
// Model-agnostic: dimensions (hidden size, layers, heads, MLP width, conv groups, mask token, tap layers, eps,
// RoPE theta) come from <dir>/config.json. Supports GLM-5.3-Flash (BF16 lm_head from target_dir) and Qwen3.8-27B
// (reusing the target's already-loaded NVFP4 lm_head).
//
// One draft block = 8 rows (pending token + 7 mask tokens) through NL Qwen3-style layers with two-tap dynamic convs,
// attending to a per-slot context of projected target features (taps of 5 target layers, sliding window 2047). The
// target's lm_head gives top-16 candidates per row; a low-rank selector walks one path from the pending token.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "kernels/fp4_lt.cuh"
#include "kernels/fp4_types.h"

namespace ve {

class Comm;

class Dflash2 {
 public:
  static constexpr int B = 8, MAX_B = 16, NTAP = 5, HD = 128;
  static constexpr int TOPK = 16, RANK = 256;
  static constexpr int WIN = 2047;   // a block row at q sees context p with q - p <= WIN
  static constexpr int RING = 2048;  // context K/V ring per layer (positions mod RING; the newest WIN+1 suffice)
  // Legacy GLM-5.3-Flash tap layer defaults (runtime config overrides via tap_layers())
  static constexpr int TAP_LAYERS[NTAP] = {5, 14, 24, 33, 42};
  static constexpr int ABSORB_MAX = 2112;   // rows per absorb call (prefill: the last WIN rows of a chunk + slack)
  static constexpr int NBMAX = 16;          // blocks (sequences) per batched draft

  // dir: the DFlash2 snapshot; target_dir: the target's HF snapshot (bf16 lm_head, unused when ext_lm_head.w != nullptr);
  // embed: the target's bf16 embedding table [vocab][D] (device); ext_lm_head: optional pre-loaded NVFP4 lm_head
  // shard [vocab/tp][D] owned by the target model (avoids loading a separate BF16 lm_head).
  // tp > 1: tensor parallel like the target (query heads, KV heads, MLP columns, lm_head rows split evenly across ranks;
  // all-reduce after o_proj and down_proj, top-16 lists merged on rank 0, which alone walks the selector).
  Dflash2(const std::string& dir, const std::string& target_dir, const __nv_bfloat16* embed, int vocab, int slots,
          Arena& arena, Loader& loader, cudaStream_t st, int rank = 0, int tp = 1, Comm* comm = nullptr,
          Fp4Matrix ext_lm_head = {}, float logit_mult = 1.f, float logit_softcap = 0.f,
          bool fast_lt = false, fp4_lt::LtMatrix ext_lm_head_lt = {});
  // context: n rows of taps ([n][NTAP][D] bf16, device) at positions pos0 .. pos0 + n - 1 of slot `slot`
  void absorb(int slot, const __nv_bfloat16* taps, int n, int pos0);
  // batched context absorb across nb sequences (one pass over fc_ / wk / wv instead of nb separate passes)
  void absorb_multi(const int* slots, const int* pos0s, const int* counts, const int* src_offs, int nb,
                    const __nv_bfloat16* taps);
  // greedy block: drafts for positions P+1 .. P+7 from the pending token `tok` at P; conf[i] = softmax over the 16
  // selector scores of the pick (truncation rule). Returns the number of drafts (7)
  int draft(int slot, int tok, int P, int* out, float* conf,
            int* tree_par = nullptr, int* tree_dep = nullptr, uint16_t* tree_msk = nullptr, float temp = 0.f);
  // nb blocks of different sequences in one forward (the weights read once): block b drafts for slot slots[b] from
  // token toks[b] at P[b]; out / conf [nb][B-1]. When tree_mode() and tree_* are non-null, fills [nb][B] tree arrays.
  int draft_multi(const int* slots, const int* toks, const int* P, int nb, int* out, float* conf,
                  int* tree_par = nullptr, int* tree_dep = nullptr, uint16_t* tree_msk = nullptr,
                  const float* temps = nullptr);
  bool tree_mode() const { return tree_mode_; }
  double weight_gb() const { return weight_bytes_ / 1e9; }
  int hidden_size() const { return D_; }
  int num_layers() const { return NL_; }
  int block_size() const { return B_; }
  int draft_len() const { return B_ - 1; }
  const std::vector<int>& tap_layers() const { return tap_layers_; }
  // one slot's context ring (K and V of every layer, this rank's heads): its size, and a copy of it to (save) or from
  // a device buffer -- the prefix cache's snapshots carry it, so a restore in another slot drafts from its own context
  size_t ctx_bytes() const { return (size_t)2 * NL_ * RING * HKVl_ * HD * 2; }
  void ctx_copy(int slot, void* buf, bool save);
  void ctx_ptrs(int slot, void*& ck, void*& cv) const {
    const size_t off = (size_t)slot * NL_ * RING * HKVl_ * HD;
    ck = ck_ + off; cv = cv_ + off;
  }

 private:
  // a projection: NVFP4 (default, quantized at load: amax scale2, e4m3 block scales, fragment tiles) or bf16
  // (VE_DFLASH_BF16=1)
  struct DM {
    const __nv_bfloat16* bf = nullptr;
    Fp4Matrix f4;
    fp4_lt::LtMatrix lt;
    int n = 0, k = 0;
  };
  struct Layer {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    DM wq, wk, wv, wo, wg, wu, wd, a_kp, m_kp;
    fp4_lt::LtMatrix wqkv_lt, wkv_lt, wgu_lt;
    const __nv_bfloat16 *a_base, *m_base;
  };
  const __nv_bfloat16* load(const std::string& name, const std::vector<int64_t>& shape);
  // rows [row0, row0 + nr) x columns [col0, col0 + nc) of the stored [n][k] matrix (nr / nc < 0: all)
  DM load_dm(const std::string& name, int n, int k, int row0 = 0, int nr = -1, int col0 = 0, int nc = -1);
  void gemv(const DM& W, const __half* x, float* y, int rows);
  void gemv_prequant(const DM& W, float* y, int rows);
  void tune_lt_rows(int rp);
  void layer_forward(int l, int nb);
  void draft_kernels(int nb);
  cudaGraphExec_t graphs_[NBMAX] = {};   // per block count

  void* sts_ = nullptr;   // SafeTensors of dir (opaque, freed after ctor)
  void* stt_ = nullptr;   // SafeTensors of target_dir (opaque, freed after ctor)
  std::string dir_;
  Arena& arena_;
  Loader& loader_;
  cudaStream_t st_;
  const __nv_bfloat16* embed_;
  int vocab_, slots_;
  int rank_ = 0, tp_ = 1;
  Comm* comm_ = nullptr;
  // model dimensions from <dir>/config.json
  int D_ = 0, NL_ = 0, H_ = 0, HKV_ = 0, F_ = 0, KP_ = 0, mask_id_ = 0, B_ = B;
  float eps_ = 1e-5f, logit_mult_ = 1.f, logit_softcap_ = 0.f;
  double theta_ = 10000.0;
  std::vector<int> tap_layers_;
  float* inv_freq_ = nullptr;   // [HD / 2] RoPE inverse frequencies (device)
  int Hl_ = 0, HKVl_ = 0, Fl_ = 0, Vl_ = 0;   // this rank's query heads, KV heads, MLP columns, vocab rows
  float* cand_peer_ = nullptr;
  size_t weight_bytes_ = 0;
  std::vector<Layer> L_;
  bool fp4_ = true;
  bool fast_lt_ = false;
  bool tree_mode_ = false;
  float tree_temp_ = 1.f;
  float tree_temp_sampled_ = 1.8f;
  int nb_cap_ = NBMAX;
  DM fc_, hp_w_, lm_head_;
  const __nv_bfloat16 *hidden_norm_, *norm_, *codeA_, *codeB_;
  // context ring [slot][layer][RING][HKV * HD] bf16 (K rope'd + normed, V)
  __nv_bfloat16 *ck_, *cv_;
  // block scratch
  float *x_, *u_, *t_, *kd_, *q_, *kb_, *vb_, *o_, *g_, *up_, *logits_, *cand_, *hp_;
  __half *uh_, *ah_, *acth_, *hh_;
  int *tok_dev_, *out_dev_, *par_dev_, *slot_dev_;
  int *abs_meta_dev_ = nullptr;   // [3 * NBMAX * MAX_B]: src_row, slot, pos for absorb_multi
  int *tree_par_dev_ = nullptr, *tree_dep_dev_ = nullptr;
  uint16_t* tree_msk_dev_ = nullptr;
  float* inv_temp_dev_ = nullptr;
  float* conf_dev_;
  // cuBLASLt NVFP4 scratch (fast_lt_)
  uint8_t *xq4_ = nullptr, *xs4_ = nullptr;
  float* xs2_ = nullptr;
  __nv_bfloat16* y_bf_ = nullptr;
  void* lt_ws_ = nullptr;
  fp4_lt::Runner lt_;
  // absorb scratch
  __half* tapsh_;
  float *cproj_, *ckv_;
  __half* ch_;
};

}  // namespace ve
