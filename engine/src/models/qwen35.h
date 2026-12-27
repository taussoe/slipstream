#pragma once
// Qwen3.5-family dense hybrid models (model_type `qwen3_5`, e.g. Qwen3.8-27B; research/22): one residual stream,
// Gated DeltaNet layers with every 4th layer full gated attention, dense SwiGLU MLP, one MTP layer.
// Dimensions come from the weight file's config (nothing assumes a model size); weights are our own NVFP4
// (tools/convert_qwen35.py). Same step model as Qwen4Exp: a host part stages tokens / positions / control, a device
// part (one stream, no host syncs) is captured once per row count as a CUDA graph; GDN uses lazy commit; several
// sequences live in slots; with two ranks the leader mirrors every call to the follower.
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
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "kernels/steer.cuh"
#include "models/dflash2.h"
#include "models/vision_tower.h"
#include "runtime/model.h"

namespace ve {

struct GdnToken;
class Comm;

class Qwen35 : public Model {
 public:
  static constexpr int MAX_R = 16;         // decode / speculative verify window of one sequence (up to 16 for copy-verify)
  static constexpr int MAX_ROWS = 4096;    // largest prefill chunk
  static constexpr int MAX_DEC = 32;       // rows of a batched decode step (several sequences)
  static constexpr bool dec_rows(int R) {
    return R <= MAX_R || R == 20 || R == 24 || R == 28 || R == 32;
  }
  static constexpr int DENSE_MAX = 16;     // decode GEMMs above this many rows use the wide (staged) kernel
  static constexpr int PAD_POS = MAX_DEC;  // positions of the pad slot (padding rows of batched decode steps)

  Qwen35(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  ~Qwen35();
  int max_r() const override { return MAX_R; }
  int max_rows() const override { return mr_; }
  int max_dec() const override { return MAX_DEC; }
  int max_pos() const override { return max_pos_; }
  void serve_follower();
  void stop_follower();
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
  int prefill_fit(int pos0, int n) const override;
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
  void set_rope_grids(const std::vector<int>& grids) override;
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override;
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
  bool has_mtp() const override { return has_mtp_; }
  // draw (temp > 0): the draft sampled by the main rows' rule with u = Philox(seed, pos0 + rows) (coupled drafts:
  // drafted == serial, higher acceptance at temperature > 0); else the greedy draft
  int mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0 = 0,
              const ops::RowSample* draw = nullptr) override;
  int mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) override;
  float mtp_conf() const override { return mtp_conf_; }
  void mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) override;
  bool has_block_drafter() const override { return df_ != nullptr; }
  int block_draft(int tok, int pos, int* out, float* conf) override;
  void block_absorb(int n) override;
  int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                   const ops::RowSample* rs = nullptr) override;
  int block_draft_max_seqs() const override;
  bool block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                          const std::vector<ops::RowSample>* rs = nullptr) override;
  void set_graphs(bool on) { use_graphs_ = on; }
  // perplexity mode (tp = 1): prefill chunks of <= ALL_LOGITS_ROWS rows keep every row's logits
  static constexpr int ALL_LOGITS_ROWS = 512;
  void set_all_logits(bool on);
  void rows_nll(const int* targets, float* nll, int* top1);
  int argmax_last(int R);

  // Debug hook (disables graphs): (name, device fp32 ptr, count) for intermediates of row trace_row.
  std::function<void(const std::string&, const float*, size_t)> trace;
  int trace_row = 0;

 private:
  struct Layer {
    bool gdn;
    int gi, qi;   // index among the GDN / attention layers (the MTP layer: qi = number of main attention layers)
    const float *in_norm, *post_norm;
    // GDN: in_all = [qkv | z | a | b] fused (one GEMM, one input read)
    Fp4Matrix in_all, out;
    const float *conv, *A_log, *dt_bias, *gnorm;
    // attention: q = per head [q | gate]
    Fp4Matrix q, k, v, o;
    const float *q_norm, *k_norm;
    // MLP: gate_up = [gate | up] of this rank's intermediate slice
    Fp4Matrix gate_up, down;
    // MXFP8 copies for the prefill path (W8A8 on FP8 tensor cores); n == 0 when absent
    Mx8Matrix in_all8, out8, q8, k8, v8, o8, gate_up8, down8;
  };
  struct Scratch;   // (unused: one view of the buffers)
  void fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens);
  void fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots, int pend);
  void stage_in(int R);
  void run_step(int R);
  template <int R> void device_step();
  template <int R> void mixer_block(const Layer& y, const int* pos, const int* ctl);
  template <int R> void mlp_block(const Layer& y);
  template <int R> void add_norm(float* h, const float* norm, __half* xn, const std::string& name);
  template <int R> void layer_forward(const Layer& y, float* h, const int* pos, const int* ctl, const std::string& tag,
                                      const float* next_norm, int steer_layer = -1);
  void clear_graphs();
  steer::State steer_;
  template <int R> void mtp_device_step(bool multi);
  template <int R> void gemm(const Fp4Matrix& m, const __half* x, float* y);
  // a layer GEMM: prefill chunks (not decode sizes) with an MXFP8 copy run W8A8 (x quantized per 32), else gemm()
  template <int R> void gemm_l(const Fp4Matrix& m, const Mx8Matrix& m8, const __half* x, float* y);
  bool fast_pf(int R) const { return !dec_rows(R) && prefill_fp8_; }
  template <int R> void set_attrs();
  void size_context(int nq);
  void emit(const std::string& name, const float* p, size_t n);
  int draw_local(float temperature, int top_k, float top_p, unsigned long long seed, int pos);
  void pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev = nullptr);
  bool leader() const { return tp_ > 1 && rank_ == 0; }
  void capture_taps(int layer, int R, const int* pos);
  struct SlotHost { int gdn_buf = 0, gdn_pending = 0, cur_R = 0, pos0 = 0, end = 0; };
  void kv_reserve(const std::vector<KvPages::Need>& need);
  void kv_upload(const std::vector<char>& dirty);
  void kv_copy(const std::vector<KvPages::Copy>& cp);
  void snap_apply(const float* p, const SlotHost& x, int pos);
  void persist_init(const std::string& dir);
  bool persist_agree(bool ok);
  bool persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x, uint8_t* st);
  std::string persist_path(int entry, char kind) const {
    return pdir_ + "/" + std::to_string(entry) + "." + kind + std::to_string(rank_);
  }
  enum { CMD_STOP, CMD_STEP, CMD_ACCEPT, CMD_ARGMAX, CMD_SAMPLE, CMD_RESET, CMD_MTP, CMD_SLOT, CMD_STEP_MULTI,
         CMD_ACCEPT_MULTI, CMD_SAMPLE_MULTI, CMD_MTP_MULTI, CMD_MASK, CMD_SNAP_SAVE, CMD_SNAP_RESTORE, CMD_PENALIZE,
         CMD_LOGPROBS, CMD_MTP_DRAW, CMD_DF_DRAFT, CMD_DF_ABSORB, CMD_DF_VERIFY, CMD_DF_VERIFY_MULTI,
         CMD_PERSIST_SAVE, CMD_PERSIST_SEQ, CMD_PERSIST_WAIT, CMD_PERSIST_LOAD, CMD_PERSIST_DROP,
         CMD_SEQ_PARK, CMD_SEQ_MAP, CMD_SEQ_CUT, CMD_SEQ_ORDER, CMD_SEQ_CLEAR, CMD_IMG, CMD_GRIDS,
         CMD_STEER, CMD_STEER_LOAD, CMD_STEER_CAP };
  void stage_images_local(const std::vector<int>& rows, const uint16_t* emb);
  void send_cmd(int op, const std::vector<int>& tokens, int pos0, int a = 0, float temp = 0, int top_k = 0, float top_p = 1,
                unsigned long long seed = 0);

  Arena arena_;
  Loader loader_;
  VBin vb_;
  cudaStream_t st_ = nullptr;
  Comm* comm_ = nullptr;
  int tp_ = 1, rank_ = 0;
  // dimensions (config; per rank where split)
  int D_ = 0, L_ = 0, vocab_ = 0, inter_ = 0;            // inter_: this rank's MLP intermediate width
  int gdn_nk_ = 0, gdn_nv_ = 0, qh_ = 0, kvh_ = 0;      // heads owned by this rank
  int gdn_all_ = 0, gdn_z_ = 0, gdn_a_ = 0, gdn_b_ = 0; // offsets inside the fused GDN projection
  int vocab_local_ = 0, vocab_off_ = 0;
  float eps_ = 1e-6f, theta_ = 1e7f;
  int mr_ = MAX_ROWS;
  std::vector<Layer> layers_;
  const float* final_norm_ = nullptr;
  Fp4Matrix lm_head_;
  const __nv_bfloat16* embed_ = nullptr;

  // graphs, one per row count
  bool use_graphs_ = true;
  cudaGraphExec_t graph_[MAX_ROWS + 1] = {};
  cudaGraphExec_t mtp_graph_[MAX_ROWS + 1] = {};
  cudaGraphExec_t mtp_graph_m_[MAX_DEC + 1] = {};
  bool attrs_set_[MAX_ROWS + 1] = {};

  // step input staging (pinned) and its device mirror (kernels/seq.cuh layout)
  int* in_host_ = nullptr;
  int* in_dev_ = nullptr;
  const int* pend_ = nullptr;
  int cur_trace_R_ = 0;
  int nslots_ = 1, slot_ = 0, nq_tot_ = 0;
  std::vector<SlotHost> sh_;
  std::vector<std::vector<int>> rope_grids_;
  std::unique_ptr<VisionTower> vis_;
  __nv_bfloat16* img_stage_ = nullptr;
  int* img_rows_ = nullptr;
  int n_img_ = 0;
  std::vector<int> last_slots_;
  int logits_rows_ = 0, logits_pos_off_ = 0;
  int pick_pos_ = -1;
  int* pick_pos_dev_ = nullptr;
  int max_pos_ = 0;

  // per-slot state & paged KV pool ([layer][page][KV_PG][kvh][256])
  size_t sl_S_ = 0, sl_ring_ = 0, sl_tok_ = 0, sl_tab_ = 0, kv_ps_ = 0, kv_ls_ = 0;
  size_t kv_sc_ps_ = 0, kv_sc_ls_ = 0;
  int kv_pages_ = 0, kv_maxpg_ = 0;
  bool kv_fp8_ = false;   // VE_KV_QUANT=fp8: FP8 E4M3 paged KV cache (~2x context capacity)
  int *kv_pt_host_ = nullptr, *kv_pt_dev_ = nullptr;
  KvPages kv_;
  std::vector<std::pair<int, int>> kv_evicted_;
  float *gdn_S_ = nullptr, *gdn_conv_ring_ = nullptr, *gdn_tok_ = nullptr, *gdn_tok_pf_ = nullptr;
  GdnToken *gdn_tables_ = nullptr, *gdn_tables_pf_ = nullptr;
  __half *kcache_ = nullptr, *vcache_ = nullptr;   // [attention layer][page][KV_PG][kvh][256] (FP16 mode)
  uint8_t *kcache8_ = nullptr, *vcache8_ = nullptr;   // [attention layer][page][KV_PG][kvh][256] (FP8 mode)
  __half *kscale_ = nullptr, *vscale_ = nullptr;      // [attention layer][page][KV_PG][kvh] (FP8 scales)
  __half *ksink_ = nullptr, *vsink_ = nullptr;        // [attention layer][slots+1][KV_SINK_N][kvh][256] (lossless FP16 sinks)
  size_t kv_sink_ls_ = 0;
  float* rope_inv_freq_ = nullptr;
  float* att_part_ = nullptr;
  bool att_tc_ = true;
  bool prefill_fp8_ = true;   // VE_PREFILL_FP8=0: prefill GEMMs as decode (NVFP4 W4A16)
  bool ar16_ = true;          // VE_AR16=0: fp32 partials in the fast-prefill all-reduces (default f16)
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;   // MXFP8 activations of the current prefill GEMM input   // prefill chunks (> 64 rows): tensor-core attention (VE_ATT_TC=0: the fp32 split kernel)
  // prefix-cache snapshots [id][GDN S | conv ring | GDN records | logits row | hidden row]
  int nsnap_ = 0;
  size_t snap_sz_ = 0;
  float* snaps_ = nullptr;
  struct SnapHost { int slot = -1; SlotHost x; };
  std::vector<SnapHost> snap_host_;
  // prefix cache on disk (VE_PREFIX_DISK): <entry>.p<rank> (pages) + <entry>.r<rank> (header + snapshot)
  static constexpr size_t PST_BYTES = 16ull << 20;
  std::string pdir_;
  uint8_t *pst_ = nullptr, *pwst_ = nullptr;
  float *psnap_h_ = nullptr, *psnap_ld_ = nullptr;
  float* pok_ = nullptr;
  cudaStream_t pw_st_ = nullptr;
  std::thread pw_;
  std::atomic<bool> pw_done_{true};
  bool pw_ok_ = false;
  int pw_seq_ = -1;

  // scratch
  float *h_ = nullptr, *f_a = nullptr, *f_b = nullptr, *f_c = nullptr, *f_d = nullptr, *y_ = nullptr, *logits_ = nullptr;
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

  // MTP: fc over [norm_E(embed(next token)) | norm_H(hidden)], one attention decoder layer, its norm, shared lm_head
  bool has_mtp_ = false;
  // the hidden branch reads the final-normed hidden rows (main: norm, chained drafts: mtp.norm of the MTP layer's
  // output); VE_MTP_HIDDEN=pre: the raw residuals. research/22: post drafts better (top-1 0.866 vs 0.850)
  bool mtp_post_ = true;
  float *h_post_ = nullptr, *hmtp_post_ = nullptr;   // [mr_][D] normed rows (mtp_post_)
  const float* hid_src() const { return mtp_post_ ? h_post_ : h_; }   // the main step's hidden rows for the MTP head
  Layer mtp_layer_{};
  Fp4Matrix mtp_fc_{};
  Mx8Matrix mtp_fc8_{};
  const float *mtp_wE_ = nullptr, *mtp_wH_ = nullptr, *mtp_norm_ = nullptr;
  float *h_mtp_ = nullptr, *mtp_in_ = nullptr, *mtp_chain_ = nullptr, *mtp_logits_ = nullptr, *mtp_logits_m_ = nullptr;
  __half *xcat16_ = nullptr, *x16_lastm_ = nullptr;
  int *mtp_draft_dev_ = nullptr, *mtp_dm_ = nullptr;
  float* mtp_cm_ = nullptr;
  float mtp_conf_ = 0.f;

  // DFlash2 block drafter (VE_DFLASH=<snapshot>): taps of the last step's rows ([taps_n_][5][D] bf16 at positions
  // taps_pos0_..): the post-layer residual after target layers df_->tap_layers()
  std::unique_ptr<Dflash2> df_;
  __nv_bfloat16* taps_ = nullptr;
  int taps_cap_ = 0, taps_n_ = 0, taps_pos0_ = 0;
};

}  // namespace ve
