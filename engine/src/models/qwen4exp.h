#pragma once
// Qwen3.8-Flash-Next (qwen4_exp) decode engine, batch 1, verify windows of R <= 8 rows.
//
// A step is split into a host part (n-gram hash + row gather, token/pos/control staging into pinned
// memory) and a device part (one stream, no host syncs, all per-step values read from device memory),
// so the device part is captured once per R as a CUDA graph and replayed every step.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "kernels/steer.cuh"
#include "models/vision_tower.h"
#include "runtime/model.h"

namespace ve {

struct GdnToken;
struct CommFinish;
class Comm;

class Qwen4Exp : public Model {
 public:
  static constexpr int MAX_R = 8;       // decode / speculative verify window (direct GEMM path)
  static constexpr int MAX_ROWS = 16384; // largest prefill chunk (grouped MoE path): expert weights are read once per chunk
  int max_rows() const override { return mr_; }  // this instance's chunk cap (16384 with two ranks, 4096 on one Spark)
  int max_dec() const override { return MAX_DEC; }
  // batched decode / verify steps of several sequences: up to MAX_DEC rows (each sequence <= MAX_R), padded to
  // one of the decode sizes below (prefill chunks use other sizes, so the row count also tells the step kind)
  static constexpr int MAX_DEC = 32;
  static constexpr bool dec_rows(int R) {
    return R <= MAX_R || R == 12 || R == 16 || R == 20 || R == 24 || R == 28 || R == 32;
  }
  static constexpr int DENSE_MAX = 16;   // decode GEMMs above this many rows use the wide (staged) kernel
  static constexpr int GEMM_SLICE = 64; // dense GEMMs run in slices of <= 64 rows (register-resident tiles)
  // KV / indexer cache capacity (sparse QSA beyond 2050 tokens): set at load (size_context), the model's native window
  // (or VE_MAX_POS when smaller) reduced to what fits in memory for the slots
  int max_pos() const override { return max_pos_; }
  static constexpr int PAD_POS = MAX_DEC;   // positions of the pad slot (padding rows start at 0, < MAX_DEC per step)

  // comm: two-node tensor parallelism (weights converted with --tp 2 --rank r). Rank 0 is the leader: every public
  // model call is mirrored to rank 1 (serve_follower) so both ranks run identical steps in lockstep.
  Qwen4Exp(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  void serve_follower();   // rank 1: execute the leader's calls until it stops
  void stop_follower();    // rank 0: release rank 1
  int tp() const { return tp_; }
  bool has_steer() const override { return steer_.loaded(); }
  uint32_t steer_hash() const override { return steer_.hash(); }
  int steer_layers() const override { return L_; }
  int steer_dim() const override { return d_; }
  void set_steer(float alpha) override;
  void set_moe_topk_thresh(float thresh) override {
    if (thresh == moe_topk_thresh_) return;
    moe_topk_thresh_ = thresh;
    for (int r = 0; r <= MAX_ROWS; r++)
      if (graph_[r]) { cudaGraphExecDestroy(graph_[r]); graph_[r] = nullptr; }
  }
  bool load_steer(const std::string& path) override;
  void set_hidden_capture(bool on) override;
  bool get_hidden_last(std::vector<float>& out) override;

  // Runs R rows (tokens[r] at absolute position pos0 + r). Returns device logits [R][vocab].
  // GDN uses lazy commit: call accept(n) before the next step to say how many rows were accepted
  // (default: all R).
  const float* step(const std::vector<int>& tokens, int pos0);   // one sequence: the selected slot
  int prefill_fit(int pos0, int n) const override;
  void accept(int n);   // rows [n, R) of the last step were rejected: forget them
  // several sequences (slots) at once: each sequence state lives in its own slot; select_slot() picks the slot the
  // single-sequence calls (step / accept / reset / mtp_run) act on
  int slots() const { return nslots_; }
  int slot() const { return slot_; }
  void select_slot(int s);
  // one batched decode / verify step over several sequences (total rows <= MAX_R): logits rows follow the order
  // of segs; then accept_multi(n per segment, same order)
  const float* step_multi(const std::vector<SeqRows>& segs);
  void accept_multi(const std::vector<int>& n);
  int argmax_last(int R);
  bool mask_logits(int R, const uint32_t* bits, int words, const char* on);
  bool can_mask() const override { return true; }
  bool can_penalize() const override { return true; }
  bool can_logprobs() const override { return true; }
  bool penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) override;
  bool row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) override;
  // vision (VE_VISION=<dir>, tools/convert_qwen_vision.py; rank 0 encodes, the follower only takes the rows)
  int vision_max_tokens() const override { return vis_ ? vis_->max_tokens() : 0; }
  int image_dim() const override { return vis_ ? vis_->out_dim() : 0; }
  bool vision_encode(const float* patches, int t, int gh, int gw, uint16_t* out) override {
    return vis_ && vis_->encode(patches, t, gh, gw, out);
  }
  void stage_images(const std::vector<int>& rows, const uint16_t* emb) override;
  void set_rope_grids(const std::vector<int>& grids) override;
  void argmax_all(int R, int* out);   // greedy token per row
  // seeded sampling of every row of the last step (see ops::sample_rows); temperature > 0
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out);
  // rows of different requests: own sampling parameters per row (temp <= 0: greedy)
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out);
  void reset();                       // start a new sequence in the selected slot (positions restart at 0)
  // prefix cache (Model): snapshots of the selected slot (VE_PREFIX_SNAPS, default 2 per slot; 0: off)
  int snap_count() const { return nsnap_; }
  void snap_save(int id);
  void snap_restore(int id, int pos);
  std::string persist_dir() const override { return pdir_; }
  bool persist_save(int snap_id, int entry) override;
  bool persist_load(int entry, const std::vector<int>& tokens) override;
  void persist_drop(int entry) override;
  int vocab() const { return vocab_; }   // full vocabulary (logits buffers hold this rank's slice when tp > 1)
  const float* last_logits_row() const { return logits_ + (size_t)(logits_rows_ - 1) * vocab_local_; }
  int vocab_local() const { return vocab_local_; }   // logits row stride (this rank's vocab slice)
  int logits_rows() const { return logits_rows_; }
  void set_graphs(bool on) { use_graphs_ = on; }
  float mtp_conf() const { return mtp_conf_; }   // the MTP head's probability of its last draft (mtp_run)
  // perplexity mode (tp = 1): prefill chunks of <= ALL_LOGITS_ROWS rows keep all rows' logits; rows_nll gives
  // -log p(target) and the argmax for every row of the last step
  static constexpr int ALL_LOGITS_ROWS = 512;
  void set_all_logits(bool on);
  void rows_nll(const int* targets, float* nll, int* top1);
  // VE_CALIB_EXPERTS=<file>: the prefill (W4A16 experts) records per layer and expert the amax of the gate_up input and
  // the down input; dump_calib writes them as JSON {"amax": [layer][expert][2]} (expert n_exp: the shared expert)
  void dump_calib();

  // ---- MTP drafter (research/09). Runs the MTP layer on R rows: row r pairs the residual streams of
  // position pos0 + r with the NEXT token tokens[r]. src_main: streams come from the last main step's rows
  // 0..R-1 (catch-up after verification / prefill); otherwise from the last row of the previous MTP call
  // (chained drafting, R == 1). Returns the greedy draft for position pos0 + R + 1.
  bool has_mtp() const { return has_mtp_; }
  void wait_host_prefetch() { vb_.wait_prefetch(); }   // n-gram table fully in page cache
  double host_prep_ms_total = 0;   // time spent in host_prep (n-gram hash + row reads), for profiling
  int host_prep_calls = 0;
  double host_sync_ms_total = 0;   // part of host_prep spent waiting for the previous graph
  // h_row0: first row of the main step's h_ that pairs with tokens[0] (segments of a batched step)
  // draw (temp > 0): the draft sampled by the main rows' rule with u = Philox(seed, pos0 + rows) (coupled drafts:
  // drafted == serial, higher acceptance at temperature > 0); else the greedy draft
  int mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0 = 0,
              const ops::RowSample* draw = nullptr);
  int mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) override;
  // several sequences in one MTP step (total rows <= MAX_R): per segment its slot, positions, tokens and input
  // streams (src_main: rows h_row0.. of the last main step, else the slot's chain streams; 1 row)
  void mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs);

  // Debug hook (disables graphs): (name, device fp32 ptr, count) for intermediates of row 0.
  std::function<void(const std::string&, const float*, size_t)> trace;
  int trace_row = 0;   // which row of the step the trace hook sees (clamped to R-1)

 private:
  // gated residual: down (320 rows) and inject (4 rows, padded) fused into one split-K GEMM (down_inject)
  struct GR {
    const float* norm;
    Fp4Matrix down_inject, up;
    bool has_inject;
    // prefill path: bf16 originals (down + inject padded to GR_DINJ_ROWS rows, up) and their f16 fragment copies
    const __nv_bfloat16 *dinj_bf = nullptr, *up_bf = nullptr;
    const __half *dinj16 = nullptr, *up16 = nullptr;
    float dinj16_os = 1.f, up16_os = 1.f;
  };
  static constexpr int GR_DINJ_ROWS = 384;
  static constexpr int GR_KBLOCKS = 16;   // split-K blocks for the 336 x 10240 down_inject projection
  struct Layer {
    bool gdn;
    int gi, qi;
    GR attn_gr, mlp_gr;
    // GDN: in_all = [qkv 10240 | z 6144 | a 48 | b 48] fused (one GEMM, one input read)
    Fp4Matrix in_all, out;
    const float *conv, *A_log, *dt_bias, *gnorm;
    // QSA
    Fp4Matrix q, k, v, o, idx_qk;
    // MXFP8 originals for the prefill path (W8A8 on FP8 tensor cores); n == 0 when absent
    Mx8Matrix in_all8, out8, q8, k8, v8, o8, idx8;
    const float *q_norm, *k_norm, *idx_qn, *idx_kn;
    // MoE
    const __nv_bfloat16* router;
    const __half* router16 = nullptr;   // f16 fragment-layout copy (prefill tensor-core GEMM), x 2^e
    float router16_os = 1.f;
    const float* shared_gate;
    const Fp4Matrix* experts;   // device [2][n_exp+1]: gate_up then down; index n_exp = shared expert
    Fp4Matrix sh_gate_up{}, sh_down{};   // host copies of the shared expert matrices (loop LoRA path)
    std::vector<int> gi_pass, qi_pass;   // per-pass GDN / QSA state indices (pass 0 = gi / qi)
    const float* exp_iscale = nullptr;   // device [n_exp+1][2] NVFP4 activation input scales (W4A4); shared: 0
    unsigned* calib = nullptr;           // VE_CALIB_EXPERTS: device [n_exp+1][2] amax of the expert inputs (float bits)
  };
  struct LoraPair {
    const __nv_bfloat16 *a = nullptr, *b = nullptr;
    int r = 0, in = 0, out = 0;
  };
  struct LoopLayerLora {
    LoraPair gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    LoraPair qsa_q, qsa_k, qsa_v, qsa_o;
    LoraPair router, sh_gate, sh_up, sh_down;
    bool any_attn = false, any_moe = false, any_sh = false;
  };
  struct LoopMixer {
    const float* norm = nullptr;
    const __nv_bfloat16 *a = nullptr, *b = nullptr;
    int r = 0;
    std::vector<const float*> gamma, one_plus_dk;
  };
  struct LoopEntry {
    const float *norm_s = nullptr, *norm_a = nullptr;
    const __nv_bfloat16 *a = nullptr, *b = nullptr;
    int r = 0;
    std::vector<const float*> gs_tanh, gm;
  };
  struct LoopusGate {
    const float *norm_a = nullptr, *norm_b = nullptr;
    const __nv_bfloat16 *fc1_w = nullptr, *fc2_w = nullptr;
    const float *fc1_b = nullptr, *fc2_b = nullptr;
    int bottleneck = 0;
  };
  struct Ple {
    int64_t mult[3], sizes[16], offs[16], shard_rows;
    std::vector<std::string> shard_w;   // tensor names per shard
    std::vector<const uint8_t*> shard_codes, shard_scales;   // mapped row data
    bool on_device = true;
    const uint8_t** dev_shards = nullptr;   // device [n_shards][2]: codes, scales
    float s2;
    const __nv_bfloat16 *key, *value;
    const __half *key16 = nullptr, *value16 = nullptr;   // f16 fragment layout (kernels/f16w_gemm.cuh), w * 2^e
    float key16_os = 1.f, value16_os = 1.f;              // 2^-e: undoes the pack scale in the GEMM epilogue
    const float *norm_key, *norm_query, *norm_conv, *conv;
  };

  // Per-call scratch views: every row-indexed buffer offset to a row range, so that two halves of a prefill chunk
  // can be in flight at once (pipelined tensor-parallel prefill) without sharing any intermediate.
  struct Scratch {
    float *f_a, *f_b, *f_c, *f_d, *f_e, *y, *gate, *gr_part, *pair_w, *ypair, *gdn_tok_pf;
    __half *x16, *hn16, *m16, *t16, *hpair;
    int* pair_expert;
    GdnToken* gdn_tables_pf;
  };
  Scratch scratch(int r0, int rows) const;
  void host_prep(const std::vector<int>& tokens, int pos0, int n_real);
  void ple_prep(int r0, int slot, const std::vector<int>& tokens, int n_real);
  void stage_in(int R);
  void run_step(int R);   // the step graph of R rows (staged input)
  template <int R> void device_step();
  template <int R> void layer_forward(const Layer& y, float* h, const int* pos, const int* ctl, const std::string& tag,
                                      bool hn_ready, const float* next_norm, int gi_ov = -1, int qi_ov = -1,
                                      const LoopLayerLora* ll = nullptr, int steer_layer = -1);
  void steer_after_write(float* h, int r0, int rows, const float* norm, __half* hn16, int l, int sub);
  void clear_graphs();
  steer::State steer_;
  template <int R> void attn_block(const Scratch& sc, const Layer& y, float* h, const int* pos, const int* ctl, bool hn_ready,
                                   bool x16_ready = false, int gi_ov = -1, int qi_ov = -1, const LoopLayerLora* ll = nullptr);
  template <int R> bool moe_block(const Scratch& sc, const Layer& y, float* h, bool x16_ready = false,
                                  const LoopLayerLora* ll = nullptr);
  template <int R> void apply_lora(const LoraPair& lp, const __half* x, float* out, int out_stride, int out_off,
                                   float* tmp, bool add = true);
  template <int R> void shared_expert_lora(const Scratch& sc, const Layer& y, const LoopLayerLora& ll);
  void load_loop_adapter(const std::string& path);
  void launch_gr_write_norm(dim3 grid, float* h, const float* gate, const float* y, const CommFinish& cf,
                            const float* norm, __half* hn, float* y_sum, int spb);
  template <int R> void run_loopus_gate(const LoopusGate& g, const float* a, const float* b,
                                        const float* step_embed, float* out);
  template <int R> void block_write(const Scratch& sc, float* h, const float* norm, bool posted, const std::string& name);
  template <int R> void ple_block(const int* pos);
  template <int R> void device_step_pipelined();
  template <int R, int NH> void device_step_sp();
  template <int R> void mtp_device_step(bool pre_normed = false, bool multi = false);
  template <int R> void gr_read(const Scratch& sc, const GR& g, const float* h, __half* x16, float* gate, bool hn_ready = false);
  template <int R> void gemm(const Fp4Matrix& m, const __half* x, float* y);
  template <int R> void set_attrs();
  void emit(const std::string& name, const float* p, size_t n);

  uint32_t* mask_bits_dev_ = nullptr;   // grammar masks [MAX_R][words] + on flags
  size_t mask_cap_ = 0;
  void* pen_dev_ = nullptr;   // penalties: prm | off | tok | cnt (penalize_logits)
  size_t pen_cap_ = 0;
  Arena arena_;
  Loader loader_;
  VBin vb_;
  cudaStream_t st_ = nullptr;
  int L_ = 0, vocab_ = 0, n_exp_ = 0, topk_ = 0, inter_ = 0, eos_ = 0;
  int d_ = 2560, w_ = 10240, hc_lowrank_ = 320, gqa_ = 12;
  int ple_hd_ = 160, ple_cb_ = 80, ple_sb_ = 10, ple_rb_ = 90;
  // tensor parallelism
  Comm* comm_ = nullptr;
  int tp_ = 1, rank_ = 0;
  int mr_ = MAX_ROWS / 2;   // prefill chunk cap (buffers are sized for it)
  int gdn_nk_ = 16, gdn_nv_ = 48, qsa_h_ = 24, qsa_kv_ = 2;   // heads owned by this rank
  int gdn_all_ = 0, gdn_z_ = 0, gdn_a_ = 0, gdn_b_ = 0;      // offsets inside the fused GDN projection
  int vocab_local_ = 0, vocab_off_ = 0;
  float *cand_local_ = nullptr, *cand_remote_ = nullptr;
  bool leader() const { return tp_ > 1 && rank_ == 0; }
  enum { CMD_STOP, CMD_STEP, CMD_ACCEPT, CMD_ARGMAX, CMD_SAMPLE, CMD_RESET, CMD_MTP, CMD_SLOT, CMD_STEP_MULTI,
         CMD_ACCEPT_MULTI, CMD_SAMPLE_MULTI, CMD_MTP_MULTI, CMD_MASK, CMD_SNAP_SAVE, CMD_SNAP_RESTORE, CMD_PENALIZE, CMD_LOGPROBS,
         CMD_IMG, CMD_GRIDS, CMD_MTP_DRAW, CMD_PERSIST_SAVE, CMD_PERSIST_LOAD, CMD_PERSIST_DROP,
         CMD_STEER, CMD_STEER_LOAD, CMD_STEER_CAP };
  bool persist_agree(bool ok);
  bool persist_save_local(int snap_id, int entry);
  bool persist_load_local(int entry, const std::vector<int>& tokens);
  std::string persist_path(int entry) const { return pdir_ + "/" + std::to_string(entry) + ".r" + std::to_string(rank_); }
  void send_cmd(int op, const std::vector<int>& tokens, int pos0, int a = 0, float temp = 0, int top_k = 0, float top_p = 1,
                unsigned long long seed = 0);
  int draw_local(float temperature, int top_k, float top_p, unsigned long long seed, int pos);
  void pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_dev,
            const ops::RowSample* rs_dev = nullptr);   // greedy (temperature <= 0) or seeded sampling, TP-aware
  ops::RowSample* rs_dev_ = nullptr;   // per-row sampling parameters of sample_rows_multi [MAX_R]
  float eps_ = 1e-6f, theta_ = 1e7f;
  std::vector<Layer> layers_;
  std::string calib_path_;
  GR mixer_;
  Ple ple_;
  Fp4Matrix lm_head_;
  const __nv_bfloat16* embed_ = nullptr;

  // graphs, one per R (index R)
  bool use_graphs_ = true;
  cudaGraphExec_t graph_[MAX_ROWS + 1] = {};
  float moe_topk_thresh_ = 0.f;
  bool attrs_set_[4 * MAX_ROWS + 1] = {};   // also indexed by 4R (MTP fc_hidden over 4 streams)

  // per-step host staging (pinned) and its device mirror: [tok MAX_R][pos MAX_R][ctl 2] ints + PLE rows
  int* in_host_ = nullptr;
  int* in_dev_ = nullptr;
  uint8_t *ple_rows_host_ = nullptr, *ple_rows_dev_ = nullptr;
  int cur_trace_R_ = 0;
  // per-sequence host state (one per slot); device state arrays are [slot][...] with the sl_* strides
  struct SlotHost {
    int gdn_buf = 0, gdn_pending = 0, cur_R = 0;   // lazy-commit buffer / pending rows, rows of the last step
    std::vector<int> ple_hist;                    // n-gram history
  };
  int nslots_ = 1, slot_ = 0;
  std::vector<SlotHost> sh_;
  // per slot: the sequence's image grids (set_rope_grids; outside SlotHost: a prefix-cache restore keeps the new
  // request's grids) -> the rows' 3D rope offsets (fill_rows, kernels/seq.cuh row_rope)
  std::vector<std::vector<int>> rope_grids_;
  std::unique_ptr<VisionTower> vis_;
  __nv_bfloat16* img_stage_ = nullptr;   // the next prefill step's image rows: embeddings [mr_][D], row indices
  int* img_rows_ = nullptr;
  int n_img_ = 0;
  void stage_images_local(const std::vector<int>& rows, const uint16_t* emb);
  // prefix-cache snapshots [id][GDN S | conv ring | GDN records | indexer ring | PLE ring | logits row | MTP input row]
  int nsnap_ = 0;
  size_t snap_sz_ = 0;
  float* snaps_ = nullptr;
  struct SnapHost { int slot = -1; SlotHost x; bool hn = false; };   // hn: the MTP input row is mtp_hn_ (f16, normed)
  std::vector<SnapHost> snap_host_;
  int nq_tot_ = 0;
  // prefix cache on disk (VE_PREFIX_DISK)
  static constexpr size_t PST_BYTES = 16ull << 20;
  std::string pdir_;
  uint8_t* pst_ = nullptr;
  float* pok_ = nullptr;
  int pick_pos_ = -1;            // >= 0: logits row 0 is a restored snapshot's row of this position
  int* pick_pos_dev_ = nullptr;
  std::vector<int> last_slots_;   // slots of the last step's segments (accept / accept_multi)
  size_t sl_S_ = 0, sl_ring_ = 0, sl_tok_ = 0, sl_tab_ = 0, sl_kv_ = 0, sl_ik_ = 0, sl_kblk_ = 0, sl_ple_ = 0;
  // KV and pooled-key caches are layer-major: layer l of slot s at l * kv_ls_ + s * sl_kv_ (kblk_ls_ / sl_kblk_); the pad
  // slot (index nslots_) holds only PAD_POS positions at the end of each layer
  size_t kv_ls_ = 0, kblk_ls_ = 0;
  int max_pos_ = 0;
  void size_context(int nq);   // max_pos_ and the KV / pooled-key / block-score buffers (end of the constructor)
  float* mtp_chain_ = nullptr;    // [slot][W]: the MTP streams a chain step of that slot starts from
  void fill_rows(int r0, int slot, int pos0, int R, const std::vector<int>& tokens);
  void fill_ctl(const std::vector<int>& first, const std::vector<int>& len, const std::vector<int>& slots, int pend);

  // state
  float* gdn_S_ = nullptr;
  float* gdn_conv_ring_ = nullptr;
  float* gdn_tok_ = nullptr;
  GdnToken* gdn_tables_ = nullptr;   // [n_gdn][2][MAX_R] decode (lazy commit)
  float* gdn_tok_pf_ = nullptr;      // [MAX_ROWS][TOK] prefill rows, shared by all layers (committed in-layer)
  GdnToken* gdn_tables_pf_ = nullptr;
  int logits_rows_ = 0, logits_pos_off_ = 0;   // rows of logits_ valid after the last step; pos index of row 0
  __half *kcache_ = nullptr, *vcache_ = nullptr;
  float* ple_ring_ = nullptr;
  // sparse QSA (indexer + selected-token attention), see kernels/qsa_sparse.cuh
  float* rope_inv_freq_ = nullptr;   // [32]
  float* ik_ring_ = nullptr;         // [n_qsa][IK_RING][128]
  __half* kblk_ = nullptr;           // [n_qsa][MAX_POS/4][128]
  float *iqn_ = nullptr, *idx_scores_ = nullptr, *att_part_ = nullptr, *f_e = nullptr;
  int *tok_cnt_ = nullptr, *tok_idx_ = nullptr;
  int *u_cnt_ = nullptr, *u_idx_ = nullptr;   // fast-prefill attention: union token lists per group of 4 rows
  uint8_t* u_msk_ = nullptr;

  // scratch
  float* ysum_ = nullptr;
  unsigned* union_cnt_ = nullptr;
  float* ple_gates_ = nullptr;
  int* ctl_b_ = nullptr;          // device ctl block B (second half of a pipelined prefill: nothing pending)
  const int* pend_ = nullptr;     // device: position after the last real row of the step (padded prefill chunks)
  __half* x16_last_ = nullptr;    // lm_head input of the last real row
  bool experts_native_ = false;   // expert matrices in the native block-scaled-mma layout
  bool fq_dense_ = false;
  bool prefill_fp8_ = true;    // VE_PREFILL_FP8=0: exact prefill (NVFP4 W4A16 projections, bit-identical to decode)
  bool prefill_a4_ = true;     // VE_PREFILL_A4=0: routed experts W4A16 in fast prefill (W4A4 needs native experts)
  bool attn8_ = true;          // VE_ATTN8=0: attention projections in NVFP4 (W4A16) instead of the checkpoint MXFP8
                               // W8A8 in decode and exact prefill (fast prefill: VE_FAST_MASK bit 2)
  int fast_mask_ = 63;         // VE_FAST_MASK: which fast-prefill parts are on (1 GDN proj, 2 attention proj, 4 GR, 8 router,
                               // 16 tensor-core sparse attention, 32 its 4-row groups)
  bool ar16_ = true;           // VE_AR16=0: fp32 partials in the fast-prefill all-reduces (default f16)
  bool emu_ar16_ = false;      // VE_EMU_AR16: single-rank emulation of the f16 all-reduce (quality tests)
  uint8_t *aq_ = nullptr, *aqs_ = nullptr;   // packed NVFP4 activations per (row, expert) pair (W4A4)
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;   // MXFP8-quantized activations of the current projection input
  template <int R> void gemm8(const Mx8Matrix& m, float* y);   // y = W8A8(m, xq8_/xs8_)
  template <int R> void quant8(const __half* x, int k);   // VE_FQ_DENSE: MXFP8 activations for the attention/GDN projections in prefill
  int fq_experts_ = 0;   // VE_FQ_EXPERTS: W4A4 expert emulation in prefill (bit 0 gate_up input, bit 1 down input)
  __half* xq_ = nullptr;
  bool all_logits_ = false;
  float *logits_all_ = nullptr, *nll_dev_ = nullptr;
  int *top1_dev_ = nullptr, *tgt_dev_ = nullptr;   // device {0, 0}: GDN control for the second half of a pipelined chunk (nothing pending)
  float *h_, *f_a, *f_b, *f_c, *f_d, *logits_, *gate_, *slot_w_, *partial_, *y_, *gr_part_;
  __half *x16_, *hn16_, *m16_, *t16_, *moe_h_;
  int *n_slots_, *slot_expert_, *row_slot_, *argmax_dev_;
  // MTP
  bool has_mtp_ = false;
  Layer mtp_layer_{};
  GR mtp_mixer_{};
  Fp4Matrix mtp_fc_e_{}, mtp_fc_h_{};
  const float *mtp_wE_ = nullptr, *mtp_wH_ = nullptr;
  float *h_mtp_ = nullptr, *mtp_in_ = nullptr, *mtp_logits_ = nullptr;
  int* mtp_draft_dev_ = nullptr;
  float mtp_conf_ = 0.f;   // top-1 probability of the last MTP draft

  cudaGraphExec_t mtp_graph_[MAX_ROWS + 1] = {};
  cudaGraphExec_t mtp_graph_pn_[MAX_ROWS + 1] = {};   // variant fed by mtp_hn_ (rows normed by a row-split prefill)
  cudaGraphExec_t mtp_graph_m_[MAX_DEC + 1] = {};     // several sequences: a draft per segment
  __half* x16_lastm_ = nullptr;   // [MAX_SEG][D] the segments' last rows
  float* mtp_logits_m_ = nullptr; // [MAX_SEG][vocab_local]
  int* mtp_dm_ = nullptr;         // [MAX_SEG] drafts
  float* mtp_cm_ = nullptr;       // [MAX_SEG] top-1 probabilities
  __half* mtp_hn_ = nullptr;     // [mr_][W] MTP input streams already normed (mtp_wH_) by device_step_sp
  bool mtp_hn_ready_ = false;    // the last step was row-split: h_ is stale for the peer's rows, use mtp_hn_
  bool sp_ = true;               // VE_SP=0: no row split of the residual work in two-rank prefill
  // grouped MoE (R > MAX_R)
  int *pair_expert_, *n_groups_, *group_expert_, *group_off_, *group_cnt_, *pair_list_;
  float *pair_w_, *ypair_;
  __half* hpair_;

  // opt-in recurrent-depth loop (VE_Q4_LOOP): loop_kind_ 0=off, 1=v3 (qwen4_exp.loop), 2=LoopUS (qwen4_exp.loopus)
  std::unique_ptr<VBin> loop_vb_;
  int loop_kind_ = 0;
  int loop_depth_ = 1, loop_core_start_ = 0, loop_core_end_ = 0, loop_coda_end_ = 0;
  float loop_omega_ = 0.f;
  bool loop_zero_ = false;
  bool loopus_share_lora_k1_ = true;
  bool loopus_k1_on_ = false;
  LoopEntry loop_entry_{};
  std::vector<LoopMixer> loop_mixers_;
  LoopusGate loopus_in_{}, loopus_out_{};
  const float* loopus_step_embed_ = nullptr;   // [max_loops][w_]
  std::vector<std::vector<LoopLayerLora>> loop_core_lora_;
  std::vector<LoopLayerLora> loop_coda_lora_;
  float *h_anchor_ = nullptr, *h_prev_ = nullptr;
};

}  // namespace ve
