#pragma once
// Native Slipstream model for thinkingmachines/Inkling-2-Mini (model_type `inkling2_loop`).
// TP1 on a single DGX Spark GB10 (~19.6 GB weights, 40 SWA visits with fixed ring=2048 + 8 Full visits).
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "runtime/model.h"

namespace ve {

class Comm;

class Inkling2 : public Model {
 public:
  static constexpr int MAX_R = 16;               // decode / speculative verify window per sequence
  static constexpr int MAX_ROWS = 2048;          // prefill chunk cap
  static constexpr int MAX_DEC = 64;             // batched decode rows across slots (up to 8 slots x 8 MTP)
  static constexpr int FULL_NSPLIT = 8;          // flash-decoding splits for full-attention layers
  static constexpr int N_VISITS = 48;            // 6 + 12*3 + 6 effective layer visits
  static constexpr int UNPADDED_VOCAB = 200058;
  static constexpr int PADDED_VOCAB = 200064;
  static constexpr bool dec_rows(int R) {
    return R <= MAX_R || R == 20 || R == 24 || R == 28 || R == 32 || R == 36 || R == 40 || R == 48 || R == 56 ||
           R == 64;
  }

  Inkling2(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  ~Inkling2() override;

  int max_rows() const override { return mr_; }
  int max_r() const override { return MAX_R; }
  int max_dec() const override { return MAX_DEC; }
  int max_pos() const override { return max_pos_; }
  int prefill_fit(int pos0, int n) const override;
  void serve_follower() override {}
  void stop_follower() override {}

  const float* step(const std::vector<int>& tokens, int pos0) override;
  void accept(int n) override;
  int slots() const override { return nslots_; }
  int slot() const override { return slot_; }
  void select_slot(int s) override;
  const float* step_multi(const std::vector<SeqRows>& segs) override;
  void accept_multi(const std::vector<int>& n) override;
  int logits_rows() const override { return logits_rows_; }
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override;

  bool has_mtp() const override { return false; }
  int mtp_run(const std::vector<int>&, int, bool, int = 0, const ops::RowSample* = nullptr) override { return -1; }
  float mtp_conf() const override { return 0.f; }
  void mtp_run_multi(const std::vector<MtpSeg>&, std::vector<int>&, std::vector<float>&) override {}

  bool has_block_drafter() const override { return has_mtp_; }
  int block_draft(int tok, int pos, int* out, float* conf) override;
  void block_absorb(int n) override;
  int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                   const ops::RowSample* rs = nullptr) override;
  int block_draft_max_seqs() const override { return has_mtp_ && nslots_ > 1 ? nslots_ : 0; }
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
  std::string persist_dir() const override { return pdir_; }
  bool persist_save(int snap_id, int entry) override;
  bool persist_load(int entry, const std::vector<int>& tokens) override;
  void persist_drop(int entry) override;
  int vocab() const override { return unpadded_vocab_; }

  void set_graphs(bool on) { use_graphs_ = on; }
  void set_moe_topk_thresh(float thresh) override {
    if (thresh == moe_topk_thresh_) return;
    moe_topk_thresh_ = thresh;
    for (int i = 0; i <= MAX_ROWS; i++)
      if (graph_[i]) { cudaGraphExecDestroy(graph_[i]); graph_[i] = nullptr; }
  }
  int argmax_last(int R);

  // Debug trace hook (disables graphs): (name, device fp32 ptr, count) for row trace_row.
  std::function<void(const std::string&, const float*, size_t)> trace;
  int trace_row = 0;

 private:
  struct F16W {
    __half* w = nullptr;
    float oscale = 1.f;
    int n = 0, k = 0;
  };
  enum DenseKind { DENSE_F16 = 0, DENSE_MX8 = 1, DENSE_FP4 = 2 };
  struct DenseMat {
    F16W f16;
    Mx8Matrix mx8{nullptr, nullptr, 0, 0};
    Fp4Matrix fp4{nullptr, nullptr, 1.f, 0, 0};
    Fp4Matrix fp4_nat{nullptr, nullptr, 1.f, 0, 0};  // native W4A4 layout for 497 TFLOPS prefill
    int kind = DENSE_F16;
  };
  struct Ctrl {
    F16W down;
    const float* forget = nullptr;
    const float* gain = nullptr;
  };
  struct Layer {
    bool is_swa = true;
    bool is_loop = false;
    bool is_boundary = false;
    bool exp_mx8 = false;
    const float* attn_query = nullptr;
    const float* mlp_query = nullptr;
    const float* attn_norm = nullptr;
    const float* q_input_norm = nullptr;
    const float* k_input_norm = nullptr;
    const float* v_input_norm = nullptr;
    const float* mlp_norm = nullptr;
    DenseMat qgr, wk, wv, wo;
    const float* q_l2_scale = nullptr;
    const float* rel_l2_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* sink_proj = nullptr;
    const float* attn_sconv = nullptr;
    const float* mlp_sconv = nullptr;
    const float* k_sconv = nullptr;
    const float* v_sconv = nullptr;
    const float* k_sconv_proj = nullptr;
    const float* v_sconv_proj = nullptr;
    Ctrl ctrl[4];  // 0=attn(q), 1=k, 2=v, 3=mlp
    const float* router_w = nullptr;
    const float* router_b = nullptr;
    const Fp4Matrix* exp_nv4_w13 = nullptr;
    const Fp4Matrix* exp_nv4_w2 = nullptr;
    const Mx8Matrix* exp_mx8_w13 = nullptr;
    const Mx8Matrix* exp_mx8_w2 = nullptr;
  };
  struct Visit {
    int phys = 0;
    int pass = 0;
    bool is_swa = true;
    int kv_idx = 0;  // index in swa KV (0..39) or full KV (0..7)
  };
  struct MtpLayer {
    bool is_swa = true;
    int kv_idx = 0;  // 0,1 for SWA (L0, L2); 0 for Full (L1)
    const float *dflare_norm = nullptr, *in_norm = nullptr, *post_norm = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr, *k_norm_ctx = nullptr;
    DenseMat qkv, kv_ctx, o, gate_up, down;
  };

  F16W pack_f16w(const std::string& name, int n, int k);
  Mx8Matrix pack_mx8(const std::string& name, int n, int k);
  Fp4Matrix pack_fp4(const std::string& name, int n, int k);
  DenseMat pack_dense(const std::string& name, int n, int k, int kind);
  void mtp_init();
  void mtp_absorb_range(int sl, int pos0, int n, int tap_row0 = 0);
  void mtp_draft_kernels();
  void mtp_draft_multi(int nseg, const int* toks, const int* pos, const int* slots, int* out, float* conf);
  template <int R> void f16w_gemm(const F16W& m, const __half* x, float* y);
  template <int R> void dense_gemm(const DenseMat& m, const __half* x, bool reuse_q8, float* y);
  template <int R> void run_msg_gate(const Ctrl& c, const float* x, const float* msg, float* out);
  template <int R> void run_layer_visit(int v, int n_blocks, const float* msg_buf, const int* pos, const int* ctl);
  template <int R> void device_step();
  template <int R> void set_attrs();
  void run_step(int R);
  void flush_pending(int sl);
  void fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens);
  void fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots);
  void emit(const std::string& name, const float* p, size_t n);
  void pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev = nullptr);

  Arena arena_;
  Loader loader_;
  VBin vb_;
  cudaStream_t st_ = nullptr;

  int nL_ = 0;
  int unpadded_vocab_ = UNPADDED_VOCAB;
  int padded_vocab_ = PADDED_VOCAB;
  int mr_ = MAX_ROWS;
  int max_pos_ = 0;
  int nslots_ = 1;
  int slot_ = 0;
  int nsnap_ = 0;
  int logits_rows_ = 0;
  int logits_pos_off_ = 0;
  int pick_pos_ = -1;
  bool use_graphs_ = true;
  bool use_fp8_dense_ = true;
  bool use_a4_moe_ = true;
  int fp8_mode_ = 1;
  int fp4_mode_ = 2;  // VE_INK2_FP4: 0=off (MXFP8), 1=all dense+head+MTP NVFP4, 2=head+MTP NVFP4 (default), 3=MTP NVFP4
  unsigned* d_pack_aux_ = nullptr;

  std::vector<Layer> layers_;
  Visit visits_[N_VISITS];
  int n_swa_visits_ = 0;
  int n_full_visits_ = 0;

  const __nv_bfloat16* embed_ = nullptr;
  const float* embed_norm_ = nullptr;
  const float* final_norm_ = nullptr;
  const float* output_query_ = nullptr;
  const float* msg_queries_ = nullptr;
  DenseMat unembed_;

  // CUDA graphs per padded row count
  cudaGraphExec_t graph_[MAX_ROWS + 1] = {};
  bool attrs_set_[MAX_ROWS + 1] = {};

  // Host/device step staging
  int* in_host_ = nullptr;
  int* in_dev_ = nullptr;
  int* pick_pos_dev_ = nullptr;
  std::vector<int> last_slots_;
  std::vector<int> cur_R_;
  std::vector<int> slot_pos0_;
  std::vector<int> slot_end_;

  // Per-slot KV caches & sconv state
  size_t swa_kv_sl_ = 0;    // SWA_RING * NKV * HD halves per (visit, slot)
  size_t full_kv_sl_ = 0;   // max_pos_ * NKV * HD halves per (visit, slot)
  __half *swa_kc_ = nullptr, *swa_vc_ = nullptr;
  __half *full_kc_ = nullptr, *full_vc_ = nullptr;
  // sconv_ring_: [N_VISITS][nslots+1][CONV_PAST][SCONV_TOT]
  // sconv_stage_: [N_VISITS][nslots+1][MAX_R+CONV_PAST][SCONV_TOT]
  float *sconv_ring_ = nullptr, *sconv_stage_ = nullptr;
  size_t sconv_visit_ring_ = 0, sconv_visit_stage_ = 0;

  // Prefix-cache snapshots: [id][N_VISITS * CONV_PAST * SCONV_TOT | padded_vocab_ | optional mtp_frnn]
  size_t snap_ring_floats_ = 0;
  size_t snap_sz_ = 0;
  float* snaps_ = nullptr;
  std::vector<int> snap_slot_;
  std::vector<int> snap_n_;
  // Prefix cache on disk (VE_PREFIX_DISK)
  static constexpr size_t PST_BYTES = 16ull << 20;
  std::string pdir_;
  uint8_t* pst_ = nullptr;
  std::string persist_path(int entry) const { return pdir_ + "/" + std::to_string(entry) + ".r0"; }

  // Scratch buffers
  float *cur_ = nullptr, *res_ = nullptr, *pre_cur_ = nullptr, *prev_b2_ = nullptr, *prev_cur_ = nullptr;
  float *blk_[4] = {};
  float *mix_out_ = nullptr, *msg_out_ = nullptr, *gated_ = nullptr;
  float *ctrl_z_ = nullptr, *ctrl_z_part_ = nullptr;
  float *qgr_ = nullptr, *q_prep_ = nullptr, *r_prep_ = nullptr, *rel_logits_ = nullptr, *sinks_ = nullptr;
  float *k_raw_ = nullptr, *v_raw_ = nullptr, *k_conv_ = nullptr, *v_conv_ = nullptr, *dyn_w_ = nullptr;
  float *att_part_ = nullptr, *ao_raw_ = nullptr, *ao_conv_ = nullptr;
  float *mlp_in32_ = nullptr, *router_logits_ = nullptr, *moe_ypair_ = nullptr, *moe_out_ = nullptr, *mlp_conv_ = nullptr;
  float *logits_ = nullptr;
  __half *x16_ = nullptr, *xcat16_ = nullptr, *att_h16_ = nullptr, *moe_hpair_ = nullptr, *x16_last_ = nullptr;
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;
  uint8_t *a4_q_ = nullptr, *a4_qs_ = nullptr;
  float* a4_s2_ = nullptr;

  // MoE routing & grouping scratch
  float moe_topk_thresh_ = 0.f;
  int *pair_expert_ = nullptr, *n_groups_ = nullptr, *group_expert_ = nullptr, *group_off_ = nullptr, *group_cnt_ = nullptr,
      *pair_list_ = nullptr;
  float* pair_w_ = nullptr;

  // Sampling / masking / penalties / logprobs scratch
  int* argmax_dev_ = nullptr;
  float* cand_local_ = nullptr;
  ops::RowSample* rs_dev_ = nullptr;
  uint32_t* mask_bits_dev_ = nullptr;
  size_t mask_cap_ = 0;
  void* pen_dev_ = nullptr;
  size_t pen_cap_ = 0;

  // 8-token MTP block drafter (inkling2_mtp.cu)
  bool has_mtp_ = false;
  bool mtp_absorbed_last_ = true;
  int mtp_max_b_ = 1;
  int last_step_pos0_ = 0;
  int last_step_R_ = 0;
  MtpLayer mtp_layers_[3];
  const float* mtp_fuse_alpha_ = nullptr;
  const float* mtp_mask_embed_ = nullptr;
  const float* mtp_norm_ = nullptr;
  const float* mtp_mk_dflare_norm_ = nullptr;
  const __nv_bfloat16* mtp_mk_w1_ = nullptr;
  DenseMat mtp_mk_rnn_, mtp_mk_w2_;
  const float* mtp_mk_rnn_b_ = nullptr;
  const float* mtp_mk_w2_b_ = nullptr;
  cudaGraphExec_t mtp_draft_graph_ = nullptr;
  int* mtp_args_dev_ = nullptr;
  float* mtp_rope_inv_freq_ = nullptr;
  __half *mtp_swa_kc_ = nullptr, *mtp_swa_vc_ = nullptr;
  __half *mtp_full_kc_ = nullptr, *mtp_full_vc_ = nullptr;
  float *mtp_taps_ = nullptr;       // [4][mr_][D]
  float *mtp_frnn_ = nullptr;       // [nslots+1][D]
  float *mtp_ctx_kv_ = nullptr;     // [mr_][2048]
  float *mtp_h_ = nullptr, *mtp_qkv_ = nullptr, *mtp_q_ = nullptr, *mtp_gu_ = nullptr, *mtp_cur_ = nullptr;
  float *mtp_base_logits_ = nullptr, *mtp_bias_logits_ = nullptr, *mtp_col_logits_ = nullptr;
  float *mtp_rnn_state_ = nullptr, *mtp_joint_out_ = nullptr;
  __half *mtp_k_blk_ = nullptr, *mtp_v_blk_ = nullptr, *mtp_swi_ = nullptr;
  __half *mtp_joint_in_ = nullptr, *mtp_m16_ = nullptr, *mtp_cur16_ = nullptr;
  int* mtp_prev_tok_ = nullptr;
  float* mtp_conf_dev_ = nullptr;
};

}  // namespace ve
