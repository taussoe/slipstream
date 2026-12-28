#pragma once
// Native Slipstream model for Meta Muse Glimmer 1.5 (`muse_glimmer`, 30B dense hybrid SWA-2048 + Global NoPE).
// Supports TP1 (1 Spark) and TP2 (2 Sparks), CUDA graphs, PDL, paged KV pool (13 global layers),
// 4096-ring SWA caches (39 local layers), MXFP8 W8A8 prefill + NVFP4 W4A16 decode, DFlash2 block-16 drafter,
// prefix-cache snapshots + disk tier, runtime steering, grammar masking, penalties, and logprobs.
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/kv_pages.h"
#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/fp4_lt.cuh"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "kernels/steer.cuh"
#include "models/dflash2.h"
#include "models/vision_tower.h"
#include "runtime/model.h"

namespace ve {

class Comm;

class MuseGlimmer : public Model {
 public:
  static constexpr int MAX_R = 16;          // decode / speculative verify window per sequence (matches DFlash2 B=16!)
  static constexpr int MAX_ROWS = 2048;     // prefill chunk cap (<= SWA_RING - SWA_WIN = 2048!)
  static constexpr int MAX_DEC = 256;       // batched decode rows across up to 16 slots x 16 rows
  static constexpr int DENSE_MAX = 32;      // decode GEMMs <= 32 use direct/staged W4A16; >= 48 use wide / W4A4
  static constexpr int ALL_LOGITS_ROWS = 512;

  MuseGlimmer(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  ~MuseGlimmer() override;

  int max_r() const override { return MAX_R; }
  int max_dec() const override { return MAX_DEC; }
  int max_rows() const override { return mr_; }
  int max_pos() const override { return max_pos_; }
  double extra_row_cost() const override { return 0.001; }
  size_t decode_bytes() const override { return 15500000000ull / (size_t)tp_; }
  int prefill_fit(int pos0, int n) const override;
  void serve_follower() override;
  void stop_follower() override;
  int tp() const { return tp_; }

  bool has_steer() const override { return steer_.loaded(); }
  uint32_t steer_hash() const override { return steer_.hash(); }
  int steer_layers() const override { return L_; }
  int steer_dim() const override { return D_; }
  void set_steer(float alpha) override;
  bool load_steer(const std::string& path) override;
  void set_hidden_capture(bool on) override;
  bool get_hidden_last(std::vector<float>& out) override;

  const float* step(const std::vector<int>& tokens, int pos0) override;
  void accept(int n) override;
  int slots() const override { return nslots_; }
  int slot() const override { return slot_; }
  void select_slot(int s) override;
  const float* step_multi(const std::vector<SeqRows>& segs) override;
  void accept_multi(const std::vector<int>& n) override;
  int logits_rows() const override { return logits_rows_; }
  int vision_max_tokens() const override { return vis_ ? vis_->max_tokens() : 0; }
  int image_dim() const override { return vis_ ? vis_->out_dim() : 0; }
  bool vision_encode(const float* patches, int t, int gh, int gw, uint16_t* out) override {
    return vis_ && vis_->encode(patches, t, gh, gw, out);
  }
  void stage_images(const std::vector<int>& rows, const uint16_t* emb) override;
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override;

  bool has_mtp() const override { return false; }
  int mtp_run(const std::vector<int>&, int, bool, int = 0, const ops::RowSample* = nullptr) override { return -1; }
  float mtp_conf() const override { return 0.f; }
  void mtp_run_multi(const std::vector<MtpSeg>&, std::vector<int>&, std::vector<float>&) override {}

  bool has_block_drafter() const override { return df_ != nullptr; }
  bool has_tree_spec() const override { return df_ != nullptr && df_->tree_mode(); }
  void set_next_trees(const std::vector<DraftTree>& trees) override;
  void get_last_trees(int nseg, DraftTree* out) const override;
  void get_last_accepted_tokens(std::vector<std::vector<int>>& out) const override { out = last_acc_toks_; }
  int block_draft_len() const override { return df_ ? df_->draft_len() : 7; }
  int block_draft(int tok, int pos, int* out, float* conf) override;
  void block_absorb(int n) override;
  int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                   const ops::RowSample* rs = nullptr) override;
  int block_draft_max_seqs() const override;
  bool block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                          const std::vector<ops::RowSample>* rs = nullptr) override;

  bool mask_logits(int R, const uint32_t* bits, int words, const char* on) override;
  bool can_mask() const override { return true; }
  bool can_penalize() const override { return true; }
  bool can_logprobs() const override { return true; }
  bool penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) override;
  bool row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) override;

  void reset() override;
  int snap_count() const override { return nsnap_; }
  void snap_save(int id) override;
  void snap_restore(int id, int pos) override;
  int kv_resident(int slot) const override;
  bool seq_pages() const override { return kv_.pool; }
  void seq_park(int seq, int n) override;
  void seq_map(int seq, int n, bool move, int src_slot = -1) override;
  void seq_cut(int seq, int n) override;
  void seq_order(const std::vector<std::pair<int, int>>& steps) override;
  std::vector<std::pair<int, int>> seq_evicted() override;
  void seq_clear() override;
  std::string persist_dir() const override { return pdir_; }
  bool persist_save(int snap_id, int entry) override;
  bool persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) override;
  bool persist_busy() const override { return !pw_done_; }
  bool persist_wait() override;
  bool persist_load(int entry, const std::vector<int>& tokens) override;
  void persist_drop(int entry) override;
  int vocab() const override { return vocab_; }

  void set_graphs(bool on) { use_graphs_ = on; }
  void set_all_logits(bool on);
  void rows_nll(const int* targets, float* nll, int* top1);
  int argmax_last(int R);

  std::function<void(const std::string&, const float*, size_t)> trace;
  int trace_row = 0;

 private:
  struct Layer {
    bool is_swa = true;
    bool use_rope = true;
    int si = -1;   // index among SWA layers (0..38)
    int gi = -1;   // index among global layers (0..12)
    const float *in_norm = nullptr, *post_attn_norm = nullptr, *pre_ffn_norm = nullptr, *post_ffn_norm = nullptr;
    Fp4Matrix qkvg, o, gate_up, down;
    Fp4Matrix qkvg_nv, o_nv, gate_up_nv, down_nv;
    fp4_lt::LtMatrix qkvg_lt, o_lt, gate_up_lt, down_lt;
    Mx8Matrix qkvg8, o8, gate_up8, down8;
  };
  struct SlotHost { int cur_R = 0, pos0 = 0, end = 0; };

  void fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens);
  void fill_ctl(int pend);
  void stage_in(int R);
  void run_step(int R, bool is_dec);
  template <int R, bool IS_DEC> void device_step();
  template <int R, bool IS_DEC> void attn_block(const Layer& y, const int* pos);
  template <int R, bool IS_DEC> void mlp_block(const Layer& y);
  template <int R, bool IS_DEC> void sandwich_norm(float* h, bool add, const float* post_w, const float* next_w,
                                                   bool next_centered, __half* xn, const std::string& name);
  template <int R> void gemm(const Fp4Matrix& m, const __half* x, float* y);
  template <int R, bool IS_DEC> void gemm_l(const Fp4Matrix& m, const Fp4Matrix& m_nv, const Mx8Matrix& m8,
                                            const __half* x, float* y);
  bool fast_pf(int R, bool is_dec) const { return !is_dec && prefill_fp8_; }
  template <int R> void set_attrs();
  void size_context(int ng_global);
  void clear_graphs();
  void emit(const std::string& name, const float* p, size_t n);
  void capture_taps(int layer, int R, bool is_dec, const int* pos, bool h_is_bf16 = false);
  void materialize_logits_f32(int R);
  void pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev = nullptr);
  bool leader() const { return tp_ > 1 && rank_ == 0; }
  void kv_reserve(const std::vector<KvPages::Need>& need);
  void kv_upload(const std::vector<char>& dirty);
  void kv_copy(const std::vector<KvPages::Copy>& cp);
  void snap_apply(const uint8_t* p, const SlotHost& x, int pos);
  void persist_init(const std::string& dir);
  bool persist_agree(bool ok);
  bool persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x, uint8_t* st);
  std::string persist_path(int entry, char kind) const {
    return pdir_ + "/" + std::to_string(entry) + "." + kind + std::to_string(rank_);
  }

  enum { CMD_STOP, CMD_STEP, CMD_ACCEPT, CMD_ARGMAX, CMD_SAMPLE, CMD_RESET, CMD_SLOT, CMD_STEP_MULTI,
         CMD_ACCEPT_MULTI, CMD_SAMPLE_MULTI, CMD_MASK, CMD_SNAP_SAVE, CMD_SNAP_RESTORE, CMD_PENALIZE,
         CMD_LOGPROBS, CMD_DF_DRAFT, CMD_DF_ABSORB, CMD_DF_VERIFY, CMD_DF_VERIFY_MULTI,
         CMD_PERSIST_SAVE, CMD_PERSIST_SEQ, CMD_PERSIST_WAIT, CMD_PERSIST_LOAD, CMD_PERSIST_DROP,
         CMD_SEQ_PARK, CMD_SEQ_MAP, CMD_SEQ_CUT, CMD_SEQ_ORDER, CMD_SEQ_CLEAR,
         CMD_STEER, CMD_STEER_LOAD, CMD_STEER_CAP, CMD_SET_TREES, CMD_IMG };
  void stage_images_local(const std::vector<int>& rows, const uint16_t* emb);
  void send_cmd(int op, const std::vector<int>& tokens, int pos0, int a = 0, float temp = 0, int top_k = 0, float top_p = 1,
                unsigned long long seed = 0);

  Arena arena_;
  Loader loader_;
  VBin vb_;
  cudaStream_t st_ = nullptr;
  Comm* comm_ = nullptr;
  int tp_ = 1, rank_ = 0;

  // dimensions
  int D_ = 0, L_ = 0, vocab_ = 0, inter_ = 0, qh_ = 0, kvh_ = 0;
  int vocab_local_ = 0, vocab_off_ = 0;
  int nswa_ = 0, nglobal_ = 0;
  float eps_ = 1e-5f, post_eps_ = 1e-8f, theta_ = 500000.f;
  float qk_scale_ = 3.87f, out_mult_ = 1.f, softcap_ = 20.f;
  int mr_ = MAX_ROWS;

  std::vector<Layer> layers_;
  const float* final_norm_ = nullptr;
  Fp4Matrix lm_head_, lm_head_nv_;
  fp4_lt::LtMatrix lm_head_lt_;
  const __nv_bfloat16* embed_ = nullptr;

  // CUDA graphs (separate decode & prefill tables so shared row counts like 64/128/256 never alias)
  bool use_graphs_ = true;
  cudaGraphExec_t graph_dec_[MAX_DEC + 1] = {};
  cudaGraphExec_t graph_dec_tree_[MAX_DEC + 1] = {};
  cudaGraphExec_t graph_pf_[MAX_ROWS + 1] = {};
  bool attrs_set_[MAX_ROWS + 1] = {};

  // step input staging
  int* in_host_ = nullptr;
  int* in_dev_ = nullptr;
  const int* pend_ = nullptr;
  int cur_trace_R_ = 0;
  int nslots_ = 1, slot_ = 0;
  std::vector<SlotHost> sh_;
  std::vector<int> last_slots_;
  int logits_rows_ = 0, logits_pos_off_ = 0;
  int pick_pos_ = -1;
  int* pick_pos_dev_ = nullptr;
  int max_pos_ = 0;

  // KV caches:
  //   SWA layers: [nswa][nslots+1][SWA_RING][kvh][128] f16 (+ optional pre-packed FP8 shadow for TC prefill/C16)
  //   Global layers: paged pool [nglobal][page][KV_PG][kvh][128] f16 (+ optional pre-packed FP8 shadow)
  size_t swa_layer_stride_ = 0, swa_slot_bytes_ = 0;
  __half *swa_k_ = nullptr, *swa_v_ = nullptr;
  uint8_t *swa_k8_ = nullptr, *swa_vt8_ = nullptr;
  size_t kv_ps_ = 0, kv_ls_ = 0;
  int kv_pages_ = 0, kv_maxpg_ = 0;
  int *kv_pt_host_ = nullptr, *kv_pt_dev_ = nullptr;
  __half *kcache_ = nullptr, *vcache_ = nullptr;
  uint8_t *k8_ = nullptr, *vt8_ = nullptr;
  KvPages kv_;
  std::vector<std::pair<int, int>> kv_evicted_;
  float* rope_inv_freq_ = nullptr;
  float* att_part_ = nullptr;
  bool att_tc_ = true;
  bool kv_fp8_only_ = false;
  bool prefill_a4_ = true;
  bool prefill_fp8_ = true;
  bool ar16_ = true;
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;
  uint8_t *xq4_ = nullptr, *xs4_ = nullptr;
  float* xs2_ = nullptr;
  __nv_bfloat16* logits_bf_ = nullptr;
  bool logits_bf_valid_ = false;
  int logits_bf_rows_ = 0;
  void* lt_ws_ = nullptr;
  fp4_lt::Runner lt_;

  // prefix-cache snapshots: [id] holds all 39 SWA K/V rings for the slot + last logits row + optional DFlash2 ctx
  int nsnap_ = 0;
  size_t snap_bytes_ = 0;
  uint8_t* snaps_ = nullptr;
  struct SnapHost { int slot = -1; SlotHost x; };
  std::vector<SnapHost> snap_host_;

  // disk prefix cache
  static constexpr size_t PST_BYTES = 16ull << 20;
  std::string pdir_;
  uint8_t *pst_ = nullptr, *pwst_ = nullptr;
  uint8_t *psnap_h_ = nullptr, *psnap_ld_ = nullptr;
  float* pok_ = nullptr;
  cudaStream_t pw_st_ = nullptr;
  std::thread pw_;
  std::atomic<bool> pw_done_{true};
  bool pw_ok_ = false;
  int pw_seq_ = -1;

  // scratch
  float *h_ = nullptr, *f_a = nullptr, *f_q = nullptr, *f_g = nullptr, *y_ = nullptr, *logits_ = nullptr;
  __half *x16_ = nullptr, *t16_ = nullptr, *x16_last_ = nullptr;
  int* argmax_dev_ = nullptr;
  float *cand_local_ = nullptr, *cand_remote_ = nullptr;
  ops::RowSample* rs_dev_ = nullptr;
  uint32_t* mask_bits_dev_ = nullptr;
  size_t mask_cap_ = 0;
  void* pen_dev_ = nullptr;
  size_t pen_cap_ = 0;
  bool all_logits_ = false;
  float *logits_all_ = nullptr, *nll_dev_ = nullptr;
  int *top1_dev_ = nullptr, *tgt_dev_ = nullptr;

  steer::State steer_;

  // Vision encoder (VE_VISION, ViT-G/14 + 3-stage projector)
  std::unique_ptr<VisionTower> vis_;
  __nv_bfloat16* img_stage_ = nullptr;
  int* img_rows_ = nullptr;
  int n_img_ = 0;

  // DFlash2 block drafter (VE_DFLASH) + Tree-Speculation state (VE_DF_TREE=1)
  std::unique_ptr<Dflash2> df_;
  __nv_bfloat16* taps_ = nullptr;
  int taps_cap_ = 0, taps_n_ = 0, taps_pos0_ = 0;
  bool tree_active_ = false;
  std::vector<DraftTree> next_trees_;
  std::vector<DraftTree> last_trees_;
  std::vector<std::vector<int>> last_acc_toks_;
  int *tree_rope_dev_ = nullptr, *tree_base_dev_ = nullptr, *tree_end_dev_ = nullptr;
  uint16_t* tree_mask_dev_ = nullptr;
  void* tree_compact_dev_ = nullptr;
};

}  // namespace ve
