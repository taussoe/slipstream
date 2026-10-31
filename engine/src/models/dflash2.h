#pragma once
// DFlash2 block drafter for GLM-5.3-Flash (research/14-dflash2-spec.md; our implementation of the drafter's
// published model). OPT-IN, non-commercial weights: the user downloads incoai/GLM-5.3-Flash-DFlash2 (CC BY-NC-ND 4.0) and
// points VE_DFLASH at the snapshot; Slipstream never ships them.
//
// One draft block = 8 rows (pending token + 7 mask tokens) through 5 Qwen3-style layers with two-tap dynamic convs,
// attending to a per-slot context of projected target features (taps of 5 target layers, sliding window 2047). The
// target's lm_head gives top-16 candidates per row; a low-rank selector walks one path from the pending token.
// Phase 1: runs on one GPU (the leader) with bf16 weights and the full bf16 lm_head of the target checkpoint.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "kernels/fp4_types.h"

namespace ve {

class Comm;

class Dflash2 {
 public:
  static constexpr int B = 8, NL = 5, NTAP = 5, D = 4096, H = 32, HKV = 8, HD = 128, F = 12288;
  static constexpr int KP = 1024;    // conv kernel projection: [side 2][tap 2][group 256]
  static constexpr int TOPK = 16, RANK = 256;
  static constexpr int WIN = 2047;   // a block row at q sees context p with q - p <= WIN
  static constexpr int RING = 2048;  // context K/V ring per layer (positions mod RING; the newest WIN+1 suffice)
  static constexpr int MASK = 154856;
  static constexpr int TAP_LAYERS[NTAP] = {5, 14, 24, 33, 42};   // 0-based target layers (their completed output)
  static constexpr int ABSORB_MAX = 2112;   // rows per absorb call (prefill: the last WIN rows of a chunk + slack)
  static constexpr int NBMAX = 4;           // blocks (sequences) per batched draft

  // dir: the DFlash2 snapshot; target_dir: the target's HF snapshot (bf16 lm_head); embed: the target's bf16
  // embedding table [vocab][D] (device)
  // tp > 1: tensor parallel like the target (rank r: query heads [16r, 16r+16), KV heads [4r, 4r+4), MLP columns
  // [6144r, ..), o_proj / down_proj input columns of those, lm_head rows [V/2 r, ..); all-reduce after o_proj and
  // down_proj, top-16 lists merged on rank 0, which alone walks the selector). Both ranks run every absorb / draft.
  Dflash2(const std::string& dir, const std::string& target_dir, const __nv_bfloat16* embed, int vocab, int slots,
          Arena& arena, Loader& loader, cudaStream_t st, int rank = 0, int tp = 1, Comm* comm = nullptr);
  // context: n rows of taps ([n][NTAP][D] bf16, device) at positions pos0 .. pos0 + n - 1 of slot `slot`
  void absorb(int slot, const __nv_bfloat16* taps, int n, int pos0);
  // greedy block: drafts for positions P+1 .. P+7 from the pending token `tok` at P; conf[i] = softmax over the 16
  // selector scores of the pick (truncation rule). Returns the number of drafts (7)
  int draft(int slot, int tok, int P, int* out, float* conf);
  // nb blocks of different sequences in one forward (the weights read once): block b drafts for slot slots[b] from
  // token toks[b] at P[b]; out / conf [nb][7]. Returns 7 per block (rank 0; 0 elsewhere)
  int draft_multi(const int* slots, const int* toks, const int* P, int nb, int* out, float* conf);
  double weight_gb() const { return weight_bytes_ / 1e9; }
  // one slot's context ring (K and V of every layer, this rank's heads): its size, and a copy of it to (save) or from
  // a device buffer -- the prefix cache's snapshots carry it, so a restore in another slot drafts from its own context
  size_t ctx_bytes() const { return (size_t)2 * NL * RING * HKVl_ * HD * 2; }
  void ctx_copy(int slot, void* buf, bool save);

 private:
  // a projection: NVFP4 (default, quantized at load: amax scale2, e4m3 block scales, fragment tiles) or bf16
  // (VE_DFLASH_BF16=1)
  struct DM {
    const __nv_bfloat16* bf = nullptr;
    Fp4Matrix f4;
    int n = 0, k = 0;
  };
  struct Layer {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    DM wq, wk, wv, wo, wg, wu, wd, a_kp, m_kp;
    const __nv_bfloat16 *a_base, *m_base;
  };
  const __nv_bfloat16* load(const std::string& name, const std::vector<int64_t>& shape);
  // rows [row0, row0 + nr) x columns [col0, col0 + nc) of the stored [n][k] matrix (nr / nc < 0: all)
  DM load_dm(const std::string& name, int n, int k, int row0 = 0, int nr = -1, int col0 = 0, int nc = -1);
  void gemv(const DM& W, const __half* x, float* y, int rows);
  void layer_forward(int l, int nb);
  void draft_kernels(int nb);
  cudaGraphExec_t graphs_[NBMAX] = {};   // per block count

  void* sts_;   // SafeTensors of dir (opaque)
  void* stt_;   // SafeTensors of target_dir
  std::string dir_;
  Arena& arena_;
  Loader& loader_;
  cudaStream_t st_;
  const __nv_bfloat16* embed_;
  int vocab_, slots_;
  int rank_ = 0, tp_ = 1;
  Comm* comm_ = nullptr;
  int Hl_ = H, HKVl_ = HKV, Fl_ = F, Vl_ = 0;   // this rank's query heads, KV heads, MLP columns, vocab rows
  float* cand_peer_ = nullptr;
  size_t weight_bytes_ = 0;
  std::vector<Layer> L_;
  bool fp4_ = true;
  DM fc_, hp_w_, lm_head_;
  const __nv_bfloat16 *hidden_norm_, *norm_, *codeA_, *codeB_;
  // context ring [slot][layer][RING][HKV * HD] bf16 (K rope'd + normed, V)
  __nv_bfloat16 *ck_, *cv_;
  // block scratch
  float *x_, *u_, *t_, *kd_, *q_, *kb_, *vb_, *o_, *g_, *up_, *logits_, *cand_, *hp_;
  __half *uh_, *ah_, *acth_, *hh_;
  int *tok_dev_, *out_dev_, *par_dev_, *slot_dev_;
  float* conf_dev_;
  // absorb scratch
  __half* tapsh_;
  float *cproj_, *ckv_;
  __half* ch_;
};

}  // namespace ve
