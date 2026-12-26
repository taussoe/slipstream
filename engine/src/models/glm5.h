#pragma once
// GLM-5.3-Flash (glm5_next) engine: decode / verify steps of R <= MAX_R rows per sequence (research/10).
// Weights: engine/tools/convert_glm5.py (tp = 1 for truncated test models, tp = 2 for the full model on two Sparks).
//
// Layer: mHC collapse (+ RMSNorm) -> KDA or absorbed NoPE-MLA (+ DSA indexer) -> mHC write -> mHC collapse ->
// dense MLP (layers 0-2) or MoE (288 routed + 1 shared, top-8, sigmoid router) -> mHC write.
// KDA uses lazy commit (kernels/kda.cuh): a step's rows are committed to the recurrent state at the next step, after
// accept(n) told how many survived verification. MLA / indexer caches are position-indexed (rejected rows are simply
// overwritten later).
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/kv_pages.h"
#include "core/memory.h"
#include "models/dflash2.h"
#include "models/vision_tower.h"
#include "core/vbin.h"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "kernels/steer.cuh"
#include "runtime/model.h"

namespace ve {

namespace mega { struct Op; struct Barrier; }
namespace exl3 { struct Mat; }
namespace glm { struct KvMap; }
struct KdaToken;
class Comm;

class Glm5 : public Model {
 public:
  static constexpr int MAX_R = 16;         // rows per step (decode / verify; prefill runs in steps of <= MAX_R rows)
  static_assert(MAX_R <= Model::MAX_R, "the generator's window bound");
  static constexpr int MAX_STEP = 32;      // rows of a decode / verify step over several sequences (step_multi)
  static constexpr int DENSE_TOPK = 2051;  // positions <= 2050 attend densely (§6.4); beyond: top-512 pools + tail

  Glm5(const std::string& weights_dir, double arena_gb, Comm* comm = nullptr);
  ~Glm5() override { if (pw_.joinable()) pw_.join(); }
  void serve_follower();
  void stop_follower();
  int tp() const { return tp_; }

  // R rows (tokens[r] at position pos0 + r) of the selected slot. Returns device logits [R][vocab_local].
  const float* step(const std::vector<int>& tokens, int pos0);
  void accept(int n);                       // rows [n, R) of the last step were rejected
  void reset();                             // new sequence in the selected slot
  void select_slot(int s);
  int slots() const { return nslots_; }
  int slot() const { return slot_; }
  int max_rows() const { return pf_max_; }   // prefill chunk cap (VE_PF_ROWS)
  int max_r() const override { return MAX_R; }
  int max_dec() const override { return MAX_STEP; }   // batched decode: rows over all sequences
  int logits_rows() const { return logits_rows_; }   // a prefill chunk keeps only its last row's logits
  // several sequences in one step (segments of consecutive positions, total rows <= MAX_R); logits rows follow segs
  const float* step_multi(const std::vector<SeqRows>& segs);
  void accept_multi(const std::vector<int>& n);
  bool mask_logits(int R, const uint32_t* bits, int words, const char* on);
  bool can_mask() const override { return true; }
  bool can_penalize() const override { return true; }
  bool can_logprobs() const override { return true; }
  bool penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) override;
  bool row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) override;
  void argmax_all(int R, int* out);
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out);
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out);
  int argmax_last(int R);
  // appends the last step's R logits rows (this rank's vocab slice, f16) to <VE_DUMP>.r<rank>.f16 (quality eval)
  void dump_logits(int R);
  int vocab() const { return vocab_; }
  int vocab_local() const { return vocab_local_; }
  int max_pos() const { return max_pos_; }
  int layers() const { return L_; }

  // ---- MTP drafter (checkpoint layer 45, research/10 §9). Runs R rows: row r pairs the hidden state of position
  // pos0 + r with tokens[r] (the token at pos0 + r + 1) and writes the MTP cache entry of position pos0 + r. src_main:
  // hidden rows h_row0.. of the last main step; else the previous MTP call's last output (chained drafting, R == 1).
  // Returns the greedy draft for position pos0 + R + 1 (from the last row). Wiring variant: VE_MTP_WIRING.
  bool has_mtp() const { return has_mtp_; }
  int mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0 = 0,
              const ops::RowSample* draw = nullptr);
  float mtp_conf() const { return mtp_conf_; }   // MTP head's top-1 probability of its last draft
  // one MTP step over several sequences: a draft (+ confidence) per segment from its last row
  void mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs);
  void mtp_argmax_all(int R, int* out);   // drafts of every row of the last mtp_run
  bool cand_main(int R, int K, std::vector<float>& vals, std::vector<int>& ids);
  bool cand_mtp(int K, std::vector<float>& vals, std::vector<int>& ids);
  bool mtp_run_cands(const std::vector<int>& tokens, int pos0, bool src_main, int K, std::vector<float>& vals,
                     std::vector<int>& ids);
  int mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos);
  // prefix cache (Model): snapshots of the selected slot (VE_PREFIX_SNAPS, default 2 per slot; 0: off)
  int vision_max_tokens() const override { return vis_ ? vis_->max_tokens() : 0; }
  int image_dim() const override { return vis_ ? vis_->out_dim() : 0; }
  bool vision_encode(const float* patches, int t, int gh, int gw, uint16_t* out) override {
    return vis_ && vis_->encode(patches, t, gh, gw, out);
  }
  void stage_images(const std::vector<int>& rows, const uint16_t* emb) override;
  bool has_block_drafter() const override { return df_ != nullptr; }
  int block_draft(int tok, int pos, int* out, float* conf) override;
  void block_absorb(int n) override;
  int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                   const ops::RowSample* rs = nullptr) override;
  int snap_count() const { return nsnap_; }
  int kv_resident(int slot) const override;
  int block_draft_max_seqs() const override;
  bool block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                          const std::vector<ops::RowSample>* rs = nullptr) override;   // leading positions of the slot still in the KV pool
  void snap_save(int id);
  void snap_restore(int id, int pos);
  // pool-owned prefix cache (Model): on unless VE_PREFIX_POOL=0
  bool seq_pages() const override { return kv_.pool; }
  void seq_park(int seq, int n) override;
  void seq_map(int seq, int n, bool move, int src_slot = -1) override;
  void seq_cut(int seq, int n) override;
  void seq_order(const std::vector<std::pair<int, int>>& steps) override;
  std::vector<std::pair<int, int>> seq_evicted() override;
  void seq_clear() override;
  // pool mode on disk (VE_PREFIX_DISK=<dir>): entry files per rank on its own node, <entry>.p<rank> (pages: page i at
  // i x page bytes, every MLA layer's latent then indexer-key block, appended to as the sequence grows) and
  // <entry>.r<rank> (header + snapshot, replaced whole); O_DIRECT through pinned staging buffers
  std::string persist_dir() const override { return pdir_; }
  bool persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) override;
  bool persist_busy() const override { return !pw_done_; }
  bool persist_wait() override;
  bool persist_load(int entry, const std::vector<int>& tokens) override;
  void persist_drop(int entry) override;

  bool has_steer() const override { return steer_.loaded(); }
  uint32_t steer_hash() const override { return steer_.hash(); }
  int steer_layers() const override { return L_; }
  int steer_dim() const override { return 4096; }
  void set_steer(float alpha) override;
  bool load_steer(const std::string& path) override;
  void set_hidden_capture(bool on) override;
  bool get_hidden_last(std::vector<float>& out) override;

  // Debug hook (eager steps): (name, device fp32 ptr, count) for intermediates of row trace_row.
  std::function<void(const std::string&, const float*, size_t)> trace;
  int trace_row = 0;

 private:
  struct Hc { const __nv_bfloat16* fn; const float *base, *scale; };
  // a dense projection in one of the stored formats (convert_glm5.py --fmt): NVFP4 (W4A16), MXFP8 (W8A8, activations
  // quantized per call) or the BF16 original (W16A16); kind picked per group with VE_GLM_FMT (default: fp4)
  struct DMat {
    Fp4Matrix f4;
    Mx8Matrix m8;
    const __nv_bfloat16* bf = nullptr;
    int n = 0, k = 0;
    char kind = 0;   // '4' | '8' | 'b'
  };
  DMat dmat(const std::string& name, const std::string& group);
  struct Layer {
    bool kda = false, dense = false;
    int ki = -1, mi = -1;                  // index among KDA / MLA layers
    Hc hc_attn, hc_ffn;
    const float *in_norm, *post_norm;
    // KDA
    DMat in_all, f_b, g_b, o_proj;
    const float *conv, *dt_bias, *A_log, *o_norm;
    // MLA
    DMat x_all, q_all, mo_proj;
    const __nv_bfloat16 *wkT, *wv;
    const float *qa_norm, *kv_norm, *kn_w, *kn_b, *ape;
    // MLP / MoE: expert table [2][n] (gate_up then down); MoE: n = 289 (shared last), dense: n = 1
    const Fp4Matrix* experts = nullptr;
    const float* iscale = nullptr;
    // prefill tensor-core copies (f16 fragment layout x 2^e, f16w): router padded to 320 rows; absorbed MLA per head
    const __half* router16 = nullptr;
    float router16_os = 1.f;
    std::vector<const __half*> wk16, wv16;   // [H] heads: WkT_h [512][256], Wv_h [256][512]
    float wk16_os = 1.f, wv16_os = 1.f;   // [n][2] NVFP4 activation input scales (gate_up, down) for W4A4 prefill; shared: 0
    const __nv_bfloat16* router = nullptr;
    const float* bias = nullptr;
    bool shared_dense = false;   // shared expert as dense matrices (non-fp4 formats); MoE slot n_exp is a zero-weight dummy
    DMat sh_gu, sh_down;
    const exl3::Mat* x3 = nullptr;   // EXL3 routed experts (VE_EXL3 overlay): [gate | up | down][n_exp + 1], shared dense
  };

  template <int R> void device_step();
  template <int R> void mtp_device_step();
  template <int R> void kda_block(const Layer& y);
  template <int R> void mla_block(const Layer& y);
  template <int R> void mlp_block(const Layer& y);
  template <int R> void mm8_rows(const DMat& m, float* y, int r0);
  void union_collect();   // VE_UNION_STATS
  Layer load_mla(const std::string& a, Layer y);
  Layer load_moe(const std::string& m, Layer y);
  void hc_pre(int R, const Hc& hc, const float* norm, const std::string& tag);
  void hc_post(int R, const std::string& tag, const __nv_bfloat16* fn_next);
  void steer_post(int R, int layer, int sub, const __nv_bfloat16* fn_next);
  void clear_graphs();
  steer::State steer_;
  int steer_row_off_ = 0;
  // prefill chunks (R > MAX_R rows of one sequence, eager): wide GEMMs, grouped MoE, KDA committed in the layer
  void device_step_pf(int R);
  void device_step_pf_pipe(int R);   // two-rank prefill: halves A / B interleaved, A's all-reduce overlaps B's compute
  struct PfView { float *h, *part, *coef, *y, *rec, *idx_sc, *olat, *wgt; KdaToken* tab; int *tok, *pos, *ctl, *tok_cnt, *tok_idx; __nv_bfloat16 *qt, *h16; };
  PfView view_save() const;
  void view_set(const PfView& v);
  void view_rows(int r0, bool ctl_b);   // offset every row-indexed buffer by r0 rows (ctl_b: nothing pending)
  void pf_attn(const Layer& y, int R, const std::string& tag);   // hc_pre + attention block -> y_ (unreduced)
  void pf_mlp(const Layer& y, int R, const std::string& tag);
  void pf_write(int R, const std::string& tag, const __nv_bfloat16* fn_next, bool finish);   // AR finish + mHC write
  int *tok_dev_ = nullptr, *pos_dev_ = nullptr, *ctl_dev_ = nullptr;
  int pipe_min_ = 0;   // VE_PIPE_MIN: pipelined halves from this many rows (0: off; measured no gain at 16k, slower at 2k)
  int a4_rows_ = 64;
  bool fp8_v2_ = true;   // VE_FP8_V2=0: the 64-row W8A8 prefill GEMM (bit-identical to the decode kernel)
  bool pf_bf16_ = true;   // VE_PF_BF16=0: prefill streams in fp32 (default bf16, as the model was trained: half the traffic)
  bool pf16_ = false;     // the current step runs on bf16 streams
  // prefill steps (device_step_pf*, mtp_step_pf) run the prefill variants of the shared helpers (hc_pre / hc_post);
  // decode / verify steps of up to MAX_STEP rows the decode ones
  bool pf_mode_ = false;
  struct PfMode {
    bool& f;
    explicit PfMode(bool& x) : f(x) { f = true; }
    ~PfMode() { f = false; }
  };
  __nv_bfloat16* h16_ = nullptr;
  void mtp_step_pf(int R);
  void mm_pf(const DMat& m, const __half* x, float* y, int R);
  void kda_block_pf(const Layer& y, int R);
  void mla_block_pf(const Layer& y, int R);
  void mlp_block_pf(const Layer& y, int R);
  void moe_grouped(const Fp4Matrix* experts, const float* iscale, int shared_id, int n_tot, int K1, int inter, int R);
  void moe_exl3_pf(const Layer& y, int R);
  void router_logits(const Layer& y, int R);
  void set_pf_attrs();
  void allreduce_pf(float* y, size_t n);
  size_t pf_piece() const;   // values per prefill all-reduce message (row multiple of D)
  void pack_prefill_weights();
  __half* pack16(const __nv_bfloat16* w, int N, int K, float& oscale, int n_pad = 0, int amax_n = 0, size_t off = 0);
  int pf_max_ = 8192, logits_rows_ = 0;   // VE_PF_ROWS; 8192: 1877 tok/s prefill vs 1537 at 2048 (16k prompt, 2026-10-07)
  bool pf_attrs_ = false;
  bool ar16_ = true;   // VE_AR16=0: fp32 partials in the prefill all-reduces
  bool prefill_fp8_ = true;   // VE_PREFILL_FP8=0: prefill projections in the decode format (else MXFP8 W8A8 when stored)
  int att_tc_ = 2;           // VE_ATT_TC: prefill MLA attention 0 = CUDA cores (fp32), 1 = tensor cores, 2 = tensor cores v2
  bool tc_proj_ = true;       // VE_TC_PROJ=0: prefill router / absorbed MLA on CUDA cores        // VE_ATT_TC=0: prefill MLA attention on CUDA cores (fp32) instead of bf16 tensor cores
  bool prefill_a4_ = true;    // VE_PREFILL_A4=0: routed experts W4A16 in prefill (else W4A4, checkpoint input scales)
  uint8_t *aq_ = nullptr, *aqs_ = nullptr;   // NVFP4 activations per (row, expert) pair
  float *rec_pf_ = nullptr, *ypair_ = nullptr;
  KdaToken* tab_pf_ = nullptr;
  int *n_groups_ = nullptr, *group_expert_ = nullptr, *group_off_ = nullptr, *group_cnt_ = nullptr, *pair_list_ = nullptr;
  __half* hpair_ = nullptr;
  template <int R> void gemm(const Fp4Matrix& m, const __half* x, float* y);
  template <int R> void mm(const DMat& m, const __half* x, float* y);
  template <int R> void set_attrs();
  void emit(const std::string& name, const float* p, size_t n);
  void stage(const std::vector<SeqRows>& segs, int max_rows = MAX_R);
  void run_graph(int R, bool mtp);
  // decode megakernel (VE_MEGA=1, research/12): the R = 1 step as one persistent kernel over an op list
  bool mega_ = false;
  int mega_blocks_ = 0, mega_n_ = 0;
  mega::Op* mega_ops_ = nullptr;
  mega::Barrier* mega_bar_ = nullptr;
  bool build_mega();
  void run_mega();
  void mtp_exec(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs, int cand_k = 0,
                std::vector<float>* cvals = nullptr, std::vector<int>* cids = nullptr, const ops::RowSample* draw = nullptr);
  void pick(const float* logits, int R, const int* pos_dev, float temperature, int top_k, float top_p,
            unsigned long long seed, int* out_dev, const ops::RowSample* rs_dev = nullptr, int V = 0,
            const int* idmap = nullptr);
  void pick_argmax(const float* logits, int R, int* out_dev) { pick(logits, R, nullptr, 0.f, 0, 1.f, 0, out_dev); }
  std::vector<int> last_slots_;
  float mtp_conf_ = 0.f;
  float* conf_dev_ = nullptr;
  ops::RowSample* rs_dev_ = nullptr;
  int* draw_pos_dev_ = nullptr;   // position of the mtp_draw row (its Philox subsequence)
  int pf_pick_pos_ = -1;   // >= 0: logits row 0 belongs to this position (a prefill chunk's last row, a snapshot)
  const float* hid_src() const { return mtp_pre_ ? hid_ : hidn_; }   // the hidden rows the MTP layer reads

  uint32_t* mask_bits_dev_ = nullptr;   // grammar masks [MAX_R][words] + on flags
  size_t mask_cap_ = 0;
  void* pen_dev_ = nullptr;   // penalties: prm | off | tok | cnt (penalize_logits)
  size_t pen_cap_ = 0;
  Arena arena_;
  Loader loader_;
  VBin vb_;
  std::unique_ptr<VBin> vbx_;   // VE_EXL3 overlay (tools/exl3_overlay.py): EXL3 experts + dense shared expert per layer
  __half* x3_xh_ = nullptr;     // EXL3: transformed gate / up inputs per (slot | pair)
  void* x3_z_ = nullptr;        // EXL3: gate / up outputs (decode fp32 [slot][2][R][I], prefill f16 [pair][2][I])
  float* x3_s_ = nullptr;       // EXL3 FP8 prefill (x3_fp8_min_): row scales of the e4m3 gate / up and down inputs
  std::unique_ptr<VisionTower> vis_;   // VE_VISION=<dir> (tools/convert_glm5_vision.py), rank 0
  __nv_bfloat16* img_stage_ = nullptr;   // the next prefill step's image rows: embeddings [pf_max_][D], row indices
  int* img_rows_ = nullptr;
  int n_img_ = 0;
  void stage_images_local(const std::vector<int>& rows, const uint16_t* emb);
  int x3_fp8_min_ = 0;          // EXL3 prefill experts on FP8 MMAs for chunks of >= this many rows (0: never; VE_X3_FP8_MIN)
  int n_exl3_ = 0;              // EXL3 layers
  int x3_bits_[2][9] = {};      // EXL3 matrices by [down][bits_x2] (4=2b, 5=2.5b, 6=3b, 7=3.5b, 8=4b)
  bool x3_mixed() const {
    return x3_bits_[0][4] + x3_bits_[0][5] + x3_bits_[0][6] + x3_bits_[0][7] +
           x3_bits_[1][4] + x3_bits_[1][5] + x3_bits_[1][6] + x3_bits_[1][7] > 0;
  }   // any non-4b matrix
  int *x3_cnt_ = nullptr, *x3_rows_ = nullptr, *x3_jpos_ = nullptr;   // decode: compact rows per slot (exl3::slot_rows)
  cudaStream_t st_ = nullptr;
  Comm* comm_ = nullptr;
  int tp_ = 1, rank_ = 0;
  bool leader() const { return tp_ > 1 && rank_ == 0; }
  int L_ = 0, vocab_ = 0, vocab_local_ = 0, vocab_off_ = 0, H_ = 64, IE_ = 2048, ID_ = 12288, n_exp_ = 288, topk_ = 8;
  int nk_ = 0, nm_ = 0, max_pos_ = 32768, nch_ = 0;
  float eps_ = 1e-5f, hc_eps_ = 1e-6f, limit_ = 10.f, rscale_ = 2.5f;
  std::vector<Layer> layers_;
  const __nv_bfloat16* embed_ = nullptr;
  const float* final_norm_ = nullptr;
  DMat lm_head_;
  // DFlash2 block drafter (VE_DFLASH=<snapshot>, leader only): taps of the last step's rows ([taps_n_][5][D] bf16 at
  // positions taps_pos0_..): the stream mean after target layers 5/14/24/33/42
  std::unique_ptr<Dflash2> df_;
  __nv_bfloat16* taps_ = nullptr;
  int taps_cap_ = 0, taps_n_ = 0, taps_pos0_ = 0;
  void capture_taps(int layer, int R);
  // VE_TAP_DUMP=<dir> (rank 0): the same 5 taps of every row of each step(), [pf_max_][5][D] bf16, written as fp8
  // e4m3 with a scale per row and tap, and each row's final-normed hidden (drafter training data, research/13)
  __nv_bfloat16* tapd_ = nullptr;
  uint8_t* tapd8_ = nullptr;
  float* tapd_sc_ = nullptr;
  void tap_dump(int R, int pos0);
  void calib_dump(int layer, int R);
  std::string fmt_;               // VE_GLM_FMT: group=fp4|mx8|bf16,...
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;   // MXFP8-quantized GEMM input
  bool attrs_set_[MAX_STEP + 1] = {};
  bool use_graphs_ = true;
  cudaGraphExec_t graph_[MAX_STEP + 1] = {};

  // step input (device): tok | pos | rslot | spos (seq.cuh layout, STEP_MR stride) | ctl
  int *in_host_ = nullptr, *in_dev_ = nullptr;
  const int* pend_ = nullptr;
  int cur_R_ = 0;

  // per-slot state ([slot][...] with strides; slot nslots_ = padding slot)
  struct SlotHost { int buf = 0, pending = 0, cur_R = 0, pos0 = 0; };   // pos0: the first position of the last step
  // the position of the slot's last accepted row (a prefill chunk keeps every row; a decode step its accepted ones)
  static int last_pos(const SlotHost& x) { return x.pos0 + (x.pending > 0 ? x.pending : x.cur_R) - 1; }
  int nslots_ = 1, slot_ = 0;
  std::vector<SlotHost> sh_;
  // prefix-cache snapshots [id][S | the conv-ring rows of the last 3 positions | the pending KDA records | indexer ring |
  // logits row | hidden row | the drafter's context ring (DFlash2)]: only what the next step reads
  int nsnap_ = 0;
  size_t snap_sz_ = 0;
  float* snaps_ = nullptr;
  std::vector<int> snap_slot_;
  std::vector<SlotHost> snap_sh_;
  size_t sl_S_ = 0, sl_ring_ = 0, sl_rec_ = 0, sl_tab_ = 0, sl_lat_ = 0, sl_ikr_ = 0, sl_kp_ = 0;
  float *kda_S_ = nullptr, *kda_ring_ = nullptr, *kda_rec_ = nullptr;
  KdaToken* kda_tab_ = nullptr;
  __nv_bfloat16* lat_ = nullptr;   // paged MLA caches (glm::KvMap): latent pool [page][layer][KV_PG][LAT]
  // KV pool: pages of glm::KV_PG positions of every MLA layer, one page table per slot. Pages are taken as a slot's
  // steps reach them (stage); when the pool runs dry, surplus pages past the slots' written extents and then the least
  // recently used idle slots are released (the generator's prefix cache asks kv_resident). Same decisions on both
  // ranks: same command sequence, same pool size (the minimum of the ranks).
  int idx_rb_ = 0, pf_hi_ = 0;   // pf_hi_: the prefill chunk's end position (indexer grid)
  int idx_tc_ = 2;              // VE_IDX_TC: prefill indexer 2 tiled tensor cores (bf16 q copy), 1 v1, 0 fp32 cores
  __nv_bfloat16* idx_q16_ = nullptr;   // [idx_rb_][IH * ID] bf16 indexer queries (idx_tc_ 2)   // prefill indexer row block (idx_sc_ rows per view): 256 MB of scores, at most a chunk
  glm::KvMap* kvmap_ = nullptr;        // device
  int* kv_pt_dev_ = nullptr;           // [nal][kv_maxpg_]
  int* kv_pt_host_ = nullptr;          // pinned mirror
  int kv_pages_ = 0, kv_maxpg_ = 0;
  KvPages kv_;   // which pages each slot's table maps and (pool mode) each cached sequence holds
  void kv_alloc_pool();
  void kv_reserve(const std::vector<SeqRows>& segs);
  void kv_upload(const std::vector<char>& dirty);           // the changed slots' page tables to the device
  void kv_copy(const std::vector<KvPages::Copy>& cp);       // whole pages (every MLA layer's latent + indexer keys)
  std::vector<std::pair<int, int>> kv_evicted_;             // eviction-order steps taken (the leader reports them)
  void snap_apply(const float* p, const SlotHost& x, int pos);   // a snapshot's parts (device or pinned host) into the slot
  // disk tier
  std::string pdir_;
  static constexpr size_t PST_BYTES = (size_t)32 << 20;
  uint8_t *pst_ = nullptr, *pwst_ = nullptr;   // staging: the scheduler thread's (loads, sync writes), the writer's
  float* psnap_h_ = nullptr;                   // pinned copy of the snapshot being written (the writer's)
  float* psnap_ld_ = nullptr;                  // pinned snapshot of an entry being read (loads run beside a write)
  float* pok_ = nullptr;                       // device word for the ranks' agreement
  cudaStream_t pw_st_ = nullptr;
  std::thread pw_;
  std::atomic<bool> pw_done_{true};
  bool pw_ok_ = false;
  int pw_seq_ = -1;
  void persist_init(const std::string& weights_dir);
  std::string persist_path(int entry, char kind) const;
  bool persist_agree(bool ok);
  bool persist_write(const std::vector<int>& pages, int first, int entry, int n, bool trunc, const SlotHost& x, uint8_t* st);
  float* ikr_ = nullptr;           // indexer key / pooling-logit ring (incomplete pools)
  __nv_bfloat16* kpool_ = nullptr;   // pooled indexer keys (paged, bf16)
  float *ikc_ = nullptr, *gatec_ = nullptr;     // a step's rows: indexer keys / pooling logits (scratch)

  // scratch
  float *h_ = nullptr, *part_ = nullptr, *coef_ = nullptr, *f_a = nullptr, *f_b = nullptr, *f_c = nullptr, *f_g = nullptr;
  float *y_ = nullptr, *ysum_ = nullptr, *xdbg_ = nullptr, *wgt_ = nullptr, *att_ = nullptr, *ml_ = nullptr, *olat_ = nullptr;
  float *logits_ = nullptr, *moe_part_ = nullptr, *pair_w_ = nullptr, *slot_w_ = nullptr, *dense_w_ = nullptr;
  float *cand_local_ = nullptr, *cand_remote_ = nullptr, *idx_sc_ = nullptr;
  int *tok_cnt_ = nullptr, *tok_idx_ = nullptr;
  __half *x16_ = nullptr, *t16_ = nullptr, *q16_ = nullptr, *fa16_ = nullptr, *ga16_ = nullptr, *moe_h_ = nullptr;
  __nv_bfloat16* qt_ = nullptr;
  int *pair_e_ = nullptr, *n_slots_ = nullptr, *slot_expert_ = nullptr, *row_slot_ = nullptr, *argmax_dev_ = nullptr;
  int *dense_n_ = nullptr, *dense_e_ = nullptr;
  unsigned* union_cnt_ = nullptr;
  unsigned* ustat_ = nullptr;   // VE_UNION_STATS: per R (sum of expert slots, MoE layers)

  enum { CMD_STOP, CMD_STEP, CMD_ACCEPT, CMD_ARGMAX, CMD_RESET, CMD_SLOT, CMD_DUMP, CMD_MTP, CMD_MTP_ARGMAX, CMD_STEP_MULTI,
         CMD_ACCEPT_MULTI, CMD_SAMPLE, CMD_SAMPLE_MULTI, CMD_MTP_MULTI, CMD_CAND_MAIN, CMD_CAND_MTP, CMD_MTP_CANDS, CMD_MTP_DRAW,
         CMD_SNAP_SAVE, CMD_SNAP_RESTORE, CMD_MASK, CMD_DF_DRAFT, CMD_DF_ABSORB, CMD_DF_VERIFY, CMD_DF_VERIFY_MULTI, CMD_PENALIZE, CMD_LOGPROBS, CMD_IMG,
         CMD_SEQ_PARK, CMD_SEQ_MAP, CMD_SEQ_CUT, CMD_SEQ_ORDER, CMD_SEQ_CLEAR, CMD_PERSIST_SEQ, CMD_PERSIST_WAIT,
         CMD_PERSIST_LOAD, CMD_PERSIST_DROP, CMD_STEER, CMD_STEER_LOAD, CMD_STEER_CAP };
  void cands(const float* logits, int R, int K, std::vector<float>& vals, std::vector<int>& ids, int V = 0,
             const int* idmap = nullptr);
  // MTP drafter head: lm_head, or its row subset for the most frequent tokens (VE_DRAFT_VOCAB, draft_vocab.txt next to
  // the weights): mtp_v_ logits per row, mtp_ids_ subset index -> token id (nullptr: the full vocab slice)
  DMat mtp_head_;
  int mtp_v_ = 0;
  int* mtp_ids_ = nullptr;
  void build_draft_head(const std::string& weights_dir);
  int mtp_last_row_ = 0;   // row of mtp_logits_ holding the last MTP call's last row
  // MTP
  bool has_mtp_ = false, mtp_pre_ = false, mtp_eh_ = true, mtp_res_ = true;   // measured best: post, eh, res
  Layer mtp_;
  DMat mtp_eh_proj_;
  const float *mtp_enorm_ = nullptr, *mtp_hnorm_ = nullptr, *mtp_head_norm_ = nullptr;
  float *hid_ = nullptr, *hidn_ = nullptr, *mtp_u_ = nullptr, *mtp_chain_ = nullptr, *mtp_logits_ = nullptr, *mtp_hsrc_ = nullptr;
  int mtp_R_ = 0;
  cudaGraphExec_t mtp_graph_[MAX_STEP + 1] = {};
  void send_cmd(int op, const std::vector<int>& tokens, int pos0, int a = 0, float temp = 0, int top_k = 0, float top_p = 1,
                unsigned long long seed = 0);
};

}  // namespace ve
