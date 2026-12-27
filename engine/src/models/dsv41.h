#pragma once
// DeepSeek-V4.1-Flash engine, first version (research/21): eager R-row steps of one sequence (prefill chunks and
// decode alike), tensor parallel over 2 ranks, checked against the CPU reference (engine/ref/dsv41_ref.py).
// Weights: tools/convert_dsv41.py (--part dense: weights.vbin; --part experts: the EXL3 routed experts overlay;
// --part engram: engram_L<i>.rows, this rank's hash columns' rows).
//
// Block: Engram add (layers 1, 14) -> mHC collapse (lagged pre) + RMSNorm -> attention (window 128 + compressed KV
// chosen by the indexer, attention sink) -> mHC write -> collapse + RMSNorm -> MoE (384 EXL3 routed top-6 + MXFP8 shared)
// -> mHC write.
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <atomic>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/memory.h"
#include "core/vbin.h"
#include "kernels/fp4_types.h"
#include "kernels/row_sample.h"
#include "kernels/steer.cuh"
#include "runtime/model.h"
#include "models/vision_tower.h"

namespace ve {

namespace exl3 { struct Mat; }
class Comm;

// Serving (Model): one sequence (slot); prefix reuse through snapshots of the state that is not position-indexed (window
// rings, the ratio-2 compressors' pending rows, the last logits row). With TP2 rank 0 mirrors every call to rank 1
// (serve_follower).
// fn's kernels captured on st into an instantiated CUDA graph (dsv41.cu: programmatic edges as for the steps)
cudaGraphExec_t ds_capture(cudaStream_t st, const std::function<void()>& fn);

class Dsv41 : public Model {
 public:
  // dense_dir / x3_dir: this rank's converted weights; max_pos: context capacity; pf_max: rows per step
  Dsv41(const std::string& dense_dir, const std::string& x3_dir, double arena_gb, Comm* comm, int max_pos = 16384,
        int pf_max = 512);
  ~Dsv41();
  // the EXL3 overlay of a dense weight dir: VE_EXL3 (a prefix) + the dir's _r<k> suffix, or <dir>/../x3_r<k>
  static std::string overlay_dir(const std::string& dense_dir);
  void reset() override;   // nothing: a step at position 0 starts a new sequence
  // R = tokens.size() <= pf_max rows at positions pos0 .. (consecutive with the previous step; pos0 == 0 starts a new
  // sequence). Returns device logits [logits_rows()][vocab_local()] fp32 (this rank's vocabulary half): every row with
  // all_logits (dsrun) or R == 1, else the last row only
  const float* step(const std::vector<int>& tokens, int pos0) override;
  void set_all_logits(bool on);   // the R-row logits buffer is allocated on first use (otherwise DEC_R rows)
  // dsrun VE_DS_FORCE: block_verify takes picks[i] = forced[i] (a given text's next tokens) instead of the target's
  // greedy picks, so the drafter's acceptance is measured on that text; nullptr: the target's picks
  void set_forced(const int* forced) { forced_ = forced; }
  // the next prompt chunk (> DEC_R rows): its Engram rows are read while the current step runs
  void step_hint(const std::vector<int>& next, int pos0) override;
  // both ranks make the same calls themselves (dsrun): rank 0 sends no commands (with nobody reading them its TCP
  // send buffer filled after ~90 steps and the ranks deadlocked)
  void set_lockstep(bool on) { lockstep_ = on; }
  int vocab_local() const { return vocab_local_; }
  int vocab() const override { return vocab_; }
  // ---- Model
  int max_rows() const override { return pf_max_; }
  // a drafter's verify (the pending row + its block) keeps every row's logits; no graphs past that size are captured
  int max_r() const override { return dsp_ ? std::min(DEC_R, 1 + dsp_->block) : 1; }
  int max_dec() const override { return DEC_R; }             // rows of a multi-sequence step (step_multi)
  int max_pos() const override { return max_pos_; }
  int slots() const override { return nslots_; }
  int slot_capacity(int s) const override { return nslots_ > 1 ? (s == slot_ ? cap_ : slot_st_[s].cap) : 0; }
  int slot() const override { return slot_; }
  void select_slot(int s) override;
  void accept(int n) override;
  const float* step_multi(const std::vector<SeqRows>& segs) override;
  void accept_multi(const std::vector<int>& n) override;
  int logits_rows() const override { return logits_rows_; }
  // vision (VE_VISION=<dir>, tools/convert_dsv41_vision.py; rank 0 encodes): vision_encode returns an image's whole
  // prompt span (VisionTower::out_rows); stage_images: the next prefill step's span rows (both ranks), which also take
  // the VL routing bias and a shut Engram gate. The image token (every span position's id) is DEAD in the n-gram hash
  int vision_max_tokens() const override { return vis_ ? vis_->max_tokens() : 0; }
  int image_dim() const override { return vis_ ? vis_->out_dim() : 0; }
  bool vision_encode(const float* patches, int t, int gh, int gw, uint16_t* out) override {
    return vis_ && vis_->encode(patches, t, gh, gw, out);
  }
  void stage_images(const std::vector<int>& rows, const uint16_t* emb) override;
  // bounded prefill (VE_DS_BOUNDED, default on): layers j0_ .. 39 keep no state of their own beyond their 128-position
  // window ring (layer j0_ is the last compressed-KV / index-key source, Engram lies before it), so for sequence ends E
  // layer j computes rows from E - 128 (40 - j) only (+ 128 rows before them: window KV alone); layer j0_ adds every
  // row's window KV, compressed KV and index keys. Exact: every computed row has its whole window (the drafter's taps,
  // the rings and the last row's logits at E as a full prefill)
  void prefill_ends(const std::vector<int>& ends) override;
  // layer j's full rows from P - WIN (L - j), WIN rows before them for window KV only: layer 0 from P - WIN (L + 1)
  int replay_rows() const override;
  void rewind(int pos) override;
  void argmax_all(int R, int* out) override;
  void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) override;
  void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) override;
  // DSpark block drafter (VE_DS_DSPARK: a prefix + _r<k>, convert_dsv41.py --part dspark; models/dsv41_dspark.cu)
  bool has_block_drafter() const override { return dsp_ != nullptr; }
  // debug (tools/dsrun VE_DS_DRAFT_DUMP): the last step's drafter context rows [R][3][D] bf16 on the device
  const __nv_bfloat16* dspark_mh() const;
  int block_draft(int tok, int pos, int* out, float* conf) override;
  void block_absorb(int n) override;
  int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                   const ops::RowSample* rs = nullptr) override;
  // prefix cache (VE_PREFIX_SNAPS, default 4): pinned host copies, ~6.5 MB each
  int snap_count() const override { return nsnap_; }
  void snap_save(int id) override;
  void snap_restore(int id, int pos) override;
  std::string persist_dir() const override { return pdir_; }
  bool persist_save(int snap_id, int entry) override;
  bool persist_load(int entry, const std::vector<int>& tokens) override;
  void persist_drop(int entry) override;
  int slot_cap(int slot) const override { return slot == slot_ ? cap_ : slot_st_[slot].cap; }
  // several sequences' verify (after a step_multi): accept, absorb, every sequence's next block (greedy or sampled)
  int block_draft_max_seqs() const override { return dsp_ && nslots_ > 1 ? nslots_ : 0; }
  bool block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                          const std::vector<ops::RowSample>* rs = nullptr) override;
  bool has_mtp() const override { return false; }
  int mtp_run(const std::vector<int>&, int, bool, int = 0, const ops::RowSample* = nullptr) override { return -1; }
  float mtp_conf() const override { return 0.f; }
  void mtp_run_multi(const std::vector<MtpSeg>&, std::vector<int>&, std::vector<float>&) override {}
  void serve_follower() override;
  void stop_follower() override;
  bool has_steer() const override { return steer_.loaded(); }
  uint32_t steer_hash() const override { return steer_.hash(); }
  int steer_layers() const override { return L_; }
  int steer_dim() const override { return 5120; }
  void set_steer(float alpha) override;
  void set_moe_topk_thresh(float thresh) override {
    if (thresh == moe_topk_thresh_) return;
    moe_topk_thresh_ = thresh;
    for (int a = 0; a < 2; a++)
      for (int r = 0; r <= 16; r++)
        if (graph_[a][r]) { cudaGraphExecDestroy(graph_[a][r]); graph_[a][r] = nullptr; }
  }
  bool load_steer(const std::string& path) override;
  void set_hidden_capture(bool on) override;
  bool get_hidden_last(std::vector<float>& out) override;
  int tp() const { return tp_; }
  int rank() const { return rank_; }
  int pf_max() const { return pf_max_; }
  int groups_local() const { return G_; }   // wo_a groups of this rank
  int inter_local() const { return I_; }    // shared-expert intermediate of this rank
  cudaStream_t stream() const { return st_; }
  // debug: called after every block with the stream h [R][4][5120] bf16 (device)
  std::function<void(int layer, const __nv_bfloat16* h, int R)> on_layer;
  // debug: sub-block tensors of layer `layer` (device): "ax" attention input f16 [R][D], "ay" attention output fp32 [R][D]
  // (all-reduced), "fx" / "fy" the same for the MoE; dense-matrix inputs (f16): "aq" [R][1280] (wq_b, idx_wq_b), "ag"
  // [groups_local][R][4096] (wo_a), "ah" [R][groups_local * 1024] (wo_b), "sm" [R][inter_local] (shared w2)
  std::function<void(const char* what, int layer, const void* p, int R)> on_sub;

 private:
  struct Hc { const float *fn, *base, *scale; };
  struct LoraPair { const float *a_t = nullptr, *b = nullptr; };
  struct LayerLora {
    LoraPair wq_a, wq_b, wkv, wo_a, wo_b, w1, w3, w2;   // wo_a: [G_][r][4096] and [G_][r][1024]
    bool any() const { return wq_a.a_t || wq_b.a_t || wkv.a_t || wo_a.a_t || wo_b.a_t || w1.a_t || w3.a_t || w2.a_t; }
  };
  struct LoopEntry {
    const float *gs = nullptr, *gm = nullptr, *a_t = nullptr, *b = nullptr;
    bool is_zero = false;
  };
  struct Layer {
    int ratio = 0, src = -1;           // compress ratio; index of its KV source (0..3) or -1
    bool kv_src = false, idx_src = false, cand_src = false, uses_cand = false;
    int eng = -1;                      // Engram layer index (0, 1) or -1
    Hc hc_attn, hc_ffn;
    const float *attn_norm, *ffn_norm, *q_norm, *kv_norm, *sink, *cmp_norm = nullptr, *idx_knorm = nullptr;
    Mx8Matrix wq_a, wq_b, wkv, wo_a, wo_b, idx_wq_b, sh13, sh2, eng_wkv;
    const __nv_bfloat16 *cmp_wkv = nullptr, *cmp_wgate = nullptr, *idx_wk = nullptr, *idx_wproj = nullptr, *gate = nullptr;
    const float *bias = nullptr, *eng_qk = nullptr;
    const float* bias_vl = nullptr;   // the routing bias of image-span rows
    exl3::Mat* x3 = nullptr;           // device [gate | up | down][XS]: the 384 routed experts (+ the shared one at NE
                                       // with a dense EXL3 overlay: the decode MoE's extra slot)
    exl3::Mat* dx = nullptr;           // device [DX_N]: dense EXL3 decode copies (VE_DS_DX3), null without
    LayerLora lora;                    // recurrent-depth stem LoRA (VE_DS_LOOP; core: pass >= 1, coda: depth > 1)
  };
  static constexpr int XS = 385;      // x3 table stride per role: NE routed + the shared expert
  enum { DX_QA, DX_KV, DX_QB, DX_IQB, DX_OA, DX_OB = DX_OA + 4, DX_N };   // wq_a, wkv, wq_b, idx wq_b, wo_a x 4, wo_b
  Mx8Matrix mx8(const std::string& name) const;
  // accum: y += (long steps); yb: bf16 outputs there instead of y (long steps)
  void mm8(const Mx8Matrix& m, const __half* x, int R, float* y, bool accum = false, __nv_bfloat16* yb = nullptr);
  void mm8q(const Mx8Matrix& m, const uint8_t* xq, const uint8_t* xs, int R, float* y, bool accum = false,
            __nv_bfloat16* yb = nullptr);
  void mmbf(const __nv_bfloat16* W, int N, int K, const __half* x, int R, float* y);
  // y[s][r] = x[s][r] . W_s^T for ns dense EXL3 matrices m[0 .. ns) (x slot s at s * xslot), R <= DEC_R
  void dmm(const exl3::Mat* m, int ns, const __half* x, size_t xslot, int R, int K, int N, float* y);
  template <int R> void dgemv(const exl3::Mat* m, int ns, int K, int N, int kparts);
  void dgemv_r(const exl3::Mat* m, int ns, int R, int K, int N, int kparts);
  int dkparts(int N, int ns) const;
  void allreduce(float* y, size_t n);
  void ar_post(float* y, size_t n);
  void ar_finish(float* y, size_t n);
  // decode (R <= DEC_R, no debug hooks): the sub-block output's all-reduce posted only; the next hc_post_mix finishes
  // it (fin_pending_), any other consumer finishes it first (fin_now). VE_DS_FUSE_FIN=0: allreduce as before
  void allreduce_defer(float* y, size_t n);
  void fin_now();
  bool fin_pending_ = false;
  float* fin_y_ = nullptr;
  size_t fin_n_ = 0;
  int ar_pieces(int R) const;
  void hc_post_mix(int R, const float* y, __nv_bfloat16* h, const float* fn);
  void attention(int i, int R, int pos0);
  void moe(const Layer& y, int R, int ne, int k1, bool defer = false);   // defer: allreduce_defer (main layers)
  template <int R> void moe_dec(const Layer& y, int k1, bool use_shared_dx);   // R <= DEC_R rows: exl3::gemv over the rows' expert union
  void lora_add(const LoraPair& lp, const __half* x, int R, int K, int N, float* y, int ldy = 0);
  void lora_add_bf16(const LoraPair& lp, const __half* x, int R, int K, int N, __nv_bfloat16* y);
  __nv_bfloat16* layer_ring(int i) const;
  void run_layer(int i, int R, int pos0, int base, bool& mixed, bool allow_fuse_next, bool emit_on_layer);
  void loop_load(const std::string& prefix);
  struct EngRead;
  // host: the reads of Engram layer li's rows for R rows at pos0 into staging set `set` (tokens before pos0 from
  // hist_, from pos0 on from next, or all from hist_ with next null)
  void engram_rows(int li, int R, int pos0, int set, const int* next, std::vector<EngRead>& out, int r0 = 0);
  void step_hint_local(const std::vector<int>& next, int pos0);
  void pf_join();   // waits for the Engram reads behind the last step (its own rows and the hinted chunk's)
  void engram(int i, int R, int rb = 0);   // the step's rows [rb, rb + R) (h_ shifted to rb)
  void device_step(int R, int r0, int pos0);
  const float* step_local(const std::vector<int>& tokens, int pos0);
  void reset_local();
  void pick(int R, float temperature, int top_k, float top_p, unsigned long long seed, const ops::RowSample* rs_dev, int* out);
  void send_cmd(int op, const std::vector<int>& data, int pos0 = 0, int a = 0, float temp = 0.f, int top_k = 0,
                float top_p = 1.f, unsigned long long seed = 0);
  bool leader() const { return tp_ > 1 && rank_ == 0 && !lockstep_; }
  enum { CMD_STOP, CMD_STEP, CMD_RESET, CMD_ARGMAX, CMD_SAMPLE, CMD_SAMPLE_MULTI, CMD_DF_DRAFT, CMD_DF_ABSORB, CMD_DF_VERIFY,
         CMD_SNAP_SAVE, CMD_SNAP_RESTORE, CMD_HINT, CMD_SELECT, CMD_STEP_MULTI, CMD_ACCEPT_MULTI, CMD_DF_VERIFY_MULTI,
         CMD_ENDS, CMD_IMG, CMD_REWIND, CMD_PERSIST_SAVE, CMD_PERSIST_LOAD, CMD_PERSIST_DROP,
         CMD_STEER, CMD_STEER_LOAD, CMD_STEER_CAP };
  steer::State steer_;
  void clear_graphs();
  // vision: the tower (rank 0), the next step's span rows (stage_images), the step's image-row flags ([pf_max]: set by
  // inject_rows, img_cur_ while a step with images runs; shifted with the rows by rebase_rows)
  std::unique_ptr<VisionTower> vis_;
  __nv_bfloat16* img_stage_ = nullptr;
  int* img_rows_ = nullptr;
  uint8_t* img_flag_ = nullptr;
  uint8_t* img_cur_ = nullptr;
  int n_img_ = 0;
  void stage_images_local(const std::vector<int>& rows, const uint16_t* emb);
  // bounded prefill (prefill_ends): the next step's ends; its first full row per layer (empty: all rows); the
  // attention's leading rows that add only their window KV; the step's row-indexed buffers shifted by d rows
  // jb_: the step's first bounded layer (j0_, or 0 for a replay: ends hold REPLAY)
  std::vector<int> ends_, row0_;
  int j0_ = -1, jb_ = -1, qskip_ = 0;
  bool replay_ = false;
  void rewind_local(int pos);
  void rebase_rows(int d);
  // ---- DSpark drafter (models/dsv41_dspark.cu)
  struct Dspark {
    std::vector<Layer> st;              // its stages: window attention only, ne routed experts top-k + the shared one
    Mx8Matrix main_proj;                // [D][3 D]: the target's hiddens -> the stages' window KV input
    const float *main_norm = nullptr, *norm = nullptr, *conf = nullptr;
    const __nv_bfloat16 *mk_embed = nullptr, *mk_head = nullptr;   // Markov bias: embed [vocab][rank], head (vocab half)
    int ne = 128, topk = 3, block = 5, noise = 0, mrank = 256, tgt[3] = {37, 38, 39};
    exl3::Mat* x3 = nullptr;
    exl3::Mat* dx = nullptr;            // [stages][DX_N] EXL3 wq_a, wq_b, wo_a, wo_b (VE_DS_DSPX3; wkv stays MXFP8)
    __nv_bfloat16* ring = nullptr;      // [stages][RING][LAT] window KV of the target's rows
    __nv_bfloat16* mh = nullptr;        // [pf_max][3][D] the last step's target hiddens (mean over hc)
    __nv_bfloat16* xc = nullptr;        // [block][D] the drafter's collapsed output (confidence input)
    float *lg = nullptr, *bias = nullptr, *cf = nullptr;
    __half* memb = nullptr;             // [rank] one Markov embedding as f16
    int* ids = nullptr;                 // [block + 1] the block's chain o_0 .. o_block
    const __nv_bfloat16** ring_ptrs = nullptr;   // [DSP_KMAX] per-sequence ring base pointers for multi-draft graph
    const float2** rope_ptrs = nullptr;          // [DSP_KMAX] per-sequence RoPE ring pointers for multi-draft graph
    uint8_t *xq = nullptr, *xs = nullptr;
    int last = -1;                      // newest absorbed position
  };
  std::unique_ptr<VBin> vbs_, vbsx_;   // the drafter; its dense EXL3 overlay (VE_DS_DSPX3, optional)
  std::unique_ptr<Dspark> dsp_;
  int step_pos0_ = 0, step_R_ = 0;      // the last step (accept / absorb)
  float* cmp_save_[4] = {};             // per ratio-2 source: the last small step's compressor rows [DEC_R][2][LAT]
  // prefix cache: per snapshot [ring_ | the drafter's ring | cst_kv_, cst_g_ of the ratio-2 sources | logits row]
  int nsnap_ = 0;
  size_t snap_sz_ = 0;
  uint8_t* snap_h_ = nullptr;
  struct SnapHost { int n = 0, last = -1, slot = -1; };   // positions held, the drafter's newest absorbed position
  std::vector<SnapHost> snap_host_;
  // prefix cache on disk (VE_PREFIX_DISK): this rank's entry directory (<dir>/<configuration key>), a pinned staging
  // buffer, a device word for the ranks' agreement
  std::string pdir_;
  static constexpr size_t PST_BYTES = (size_t)32 << 20;
  uint8_t* pst_ = nullptr;
  float* pok_ = nullptr;
  std::string persist_path(int entry) const;
  bool persist_agree(bool ok);   // every rank's ok, through an all-reduce
  bool persist_save_local(int snap_id, int entry);
  bool persist_load_local(int entry, const std::vector<int>& tokens);
  // ---- slots (VE_SLOTS, default 1; slot 0 holds max_pos positions, the others VE_SLOT_POS, or per slot from a list
  // VE_SLOT_POS=a,b,...): the sequence state below
  // marked [slot] is the selected slot's; select_slot exchanges it with slot_st_ (slot_st_[slot_] is an empty
  // placeholder while slot_ is selected). CUDA graphs bake the slot's buffers in, so they are per slot too
  struct SlotState {
    __nv_bfloat16* ring = nullptr;
    __nv_bfloat16* ring_loop = nullptr;   // per extra core pass [(loop_depth_-1) * core_len][RING][LAT]
    uint8_t *ckv[4] = {}, *ikq[4] = {}, *iks[4] = {};
    float *cst_kv[4] = {}, *cst_g[4] = {}, *cmp_save[4] = {};
    std::vector<int64_t> hist;
    int step_pos0 = 0, step_R = 0, cap = 0, rope_lo = 0, rope_hi = 0, dsp_last = -1;
    float2 *rope0 = nullptr, *rope1 = nullptr, *rope_h = nullptr;
    __nv_bfloat16* dsp_ring = nullptr;
    cudaGraphExec_t graph[2][17] = {}, dsp_graph = nullptr, abs_graph[17] = {};
  };
  std::vector<SlotState> slot_st_;
  int nslots_ = 1, slot_ = 0, cap_ = 0;   // cap_ [slot]: the selected slot's positions
  void slot_xchg(SlotState& st);
  void alloc_seq(int cap);                // the selected slot's caches, rings and RoPE rings
  void select_local(int s);
  void use_slot_dev(int s);               // a slot's state into the members mid-step (no sync)
  void capture_slot_graphs();
  struct Seg { int slot, pos0, n, a; std::vector<int> tok; };   // a multi step's segment: rows a .. a + n at pos0 ..
  void block_verify_multi_local(const ops::RowSample* rs, int* picks, std::vector<int>& acc, int* drafts, float* conf);
  std::vector<Seg> segs_;                 // the last step's segments (empty: a one-sequence step)
  template <class F> void snap_parts(F&& f);    // f(device pointer, bytes) for each part, in snapshot order
  void dspark_load(const std::string& dir);
  void dspark_absorb(int n);
  int dspark_draft(int tok, int pos, int* out, float* conf);
  void dspark_attention(const Layer& y, int s, int B);
  void dspark_absorb_dev(int n, int a = 0);
  void dspark_draft_dev();
  void dspark_draft_multi_dev(int k);
  void dspark_draft_multi(const std::vector<std::array<int, 3>>& req, int* out, float* conf);
  void accept_local(int n);
  const float* step_multi_local(const std::vector<SeqRows>& segs);
  void accept_multi_local(const std::vector<int>& n);
  bool all_logits_ = false, lockstep_ = false;
  int logits_rows_ = 0, vocab_off_ = 0;
  int *lpos_ = nullptr, *pick_dev_ = nullptr;   // positions of the logits rows (sampling u), picks
  float *cand_local_ = nullptr, *cand_remote_ = nullptr;
  ops::RowSample* rs_dev_ = nullptr;

  Arena arena_;
  Loader loader_;
  VBin vb_;
  std::unique_ptr<VBin> vbh_;           // EXL3 head (VE_DS_HEAD3): the drafter's; the target's too with VE_DS_HEAD3_MAIN
  exl3::Mat* head3_ = nullptr;
  exl3::Mat* mk3_ = nullptr;             // the drafter's Markov head in EXL3 (same overlay, optional)
  void argmax_dev(const float* row, int* out);   // global argmax of a row into *out (device; DSpark's Markov chain)
  bool head3_main_ = false;
  std::unique_ptr<VBin> vbx_, vbd_;   // EXL3 overlays: routed experts; dense decode copies (optional)
  bool dx_ = false;
  exl3::Mat* dx_all_ = nullptr;
  int *dslot_ = nullptr, *dns_ = nullptr;   // dense GEMV slots {0, 1, 2, 3}, slot counts {1, G_}
  Comm* comm_ = nullptr;
  cudaStream_t st_ = nullptr;
  int tp_ = 1, rank_ = 0, L_ = 40, vocab_ = 129280, vocab_local_ = 129280, max_pos_ = 16384, pf_max_ = 512, I_ = 1152;
  int H_ = 64, G_ = 8;                 // this rank's attention heads / wo_a groups
  float eps_ = 1e-20f, hc_eps_ = 1e-6f, route_scale_ = 1.5f, limit_ = 10.f;
  std::vector<Layer> layers_;
  const __nv_bfloat16 *embed_ = nullptr, *head_ = nullptr;
  const float* norm_ = nullptr;
  // RoPE rings [rope_n_][32] (cos, sin): theta 10000 / 160000 + YaRN (dsv41_ops.cuh rope_row); positions
  // [rope_lo_, rope_hi_) are in them; rope_f_: the frequencies, rope_h_: the pinned mirror [2][rope_n_][32]
  float2 *rope0_ = nullptr, *rope1_ = nullptr, *rope_h_ = nullptr;
  std::vector<float> rope_f_[2];
  int rope_n_ = 0, rope_lo_ = 0, rope_hi_ = 0;
  void rope_fill(int a, int b);
  exl3::Mat* x3_all_ = nullptr;

  // caches (one sequence)
  __nv_bfloat16* ring_ = nullptr;                 // [L][128][512] window KV
  __nv_bfloat16* ring_loop_ = nullptr;            // [(loop_depth_-1) * core_len][RING][LAT] isolated per-pass SWA KV
  // recurrent-depth loop adapter (VE_DS_LOOP, VE_DS_LOOP_DEPTH, VE_DS_LOOP_OMEGA, VE_DS_LOOP_REF, VE_DS_LOOP_ZERO)
  std::unique_ptr<VBin> vbl_;
  int loop_depth_ = 1, loop_core_start_ = 0, loop_core_end_ = 0, loop_trained_passes_ = 1;
  int loop_entry_rank_ = 0, loop_lora_rank_ = 0;
  float loop_lora_scale_ = 0.f, loop_omega_ = 0.f;
  bool loop_control_ = false, loop_ref_first_ = false, loop_zero_ = false;
  std::vector<LoopEntry> loop_entries_;
  int cur_pass_ = 0;
  bool cur_lora_ = false;
  __nv_bfloat16 *anchor_h_ = nullptr, *loop_ref_ = nullptr;
  float *anchor_pre_ = nullptr, *loop_rms_ = nullptr, *loop_mid_ = nullptr;
  // per KV source, packed FP4 (dsv41_ops.cuh): compressed KV [T][CKV_B], index keys [T][IKQ_B] + their scales [T][IKS_B]
  uint8_t *ckv_[4] = {}, *ikq_[4] = {}, *iks_[4] = {};
  int src_ratio_[4] = {}, nsrc_ = 0;   // KV sources: their compress ratio, count
  float *cst_kv_[4] = {}, *cst_g_[4] = {};        // ratio-2 compressor state: the pending even position [512]
  // Engram (host): hashing constants, this rank's hash columns, row files, the sequence's compressed ids
  std::vector<int64_t> tmap_, mult_, prime_, offset_;
  int ecol0_ = 0, ecol1_ = 0, ncol_ = 24, eng_pad_ = 0;
  std::vector<int> eng_layers_;
  std::vector<std::pair<void*, size_t>> poison_;   // VE_DS_POISON: the step buffers
  void poison();
  int eng_fd_[2] = {-1, -1};
  // the Engram rows' hot pages (their page-cache residency at shutdown, <rows>.hot) read ahead in the background after
  // the load: a model switch or a big download evicts them, and cold rows cost decode ~12 % until read back
  std::string eng_path_[2];
  std::thread eng_warm_;
  std::atomic<bool> eng_warm_stop_{false};
  void engram_warm();
  void engram_hot_save();
  struct EngRead { int fd; int64_t off; uint8_t* q; uint8_t* s; };
  std::vector<EngRead> eng_reads_;    // the step's Engram row reads (random 264 B reads of the 50 GB row files)
  struct IoPool;
  struct Uring;
  std::unique_ptr<Uring> uring_;      // a decode step's reads (io_uring)
  std::unique_ptr<IoPool> io_, io_dec_;   // run them concurrently (NVMe latency once, not per row): long / short batches
  int64_t eng_row0_[2] = {};
  std::vector<int64_t> hist_;
  // pinned row staging [set][Engram layer]: a step's host fill of layer 14 must not overwrite layer 1's rows while
  // their asynchronous copy is still queued; set 1 - eng_set_ receives the hinted next chunk's rows during the step
  // (CUDA-graph steps always use set 0)
  uint8_t *exq_h_[2][2] = {}, *exs_h_[2][2] = {}, *exq_ = nullptr, *exs_ = nullptr;
  int eng_set_ = 0;
  std::thread pf_th_;                   // this step's row reads (eager steps), then the hinted chunk's
  std::vector<EngRead> pf_reads_;       // the hinted chunk's reads
  std::vector<int> hint_tok_, pf_tok_;  // the hint; the chunk whose rows pf_reads_ fetch(ed)
  int hint_pos_ = -1, pf_pos_ = -1, pf_set_ = 1;
  // the host's count of each Engram layer's finished row reads (mapped pinned) and the device's count of its waits:
  // a graph step starts before its reads (ds::host_wait in front of the rows' copy)
  int *eng_flag_h_ = nullptr, *eng_flag_d_ = nullptr, *eng_wseq_ = nullptr;
  size_t eng_split_ = 0;                 // eng_reads_[0 .. eng_split_): the first Engram layer's

  // step buffers (pf_max_ rows)
  int *tok_ = nullptr, *pos_ = nullptr, *sv_ = nullptr;   // sv_: step_scalars (visible compressed positions, blocks)
  cudaGraphExec_t graph_[2][17] = {};                      // [all_logits][R <= DEC_R]
  cudaGraphExec_t dsp_graph_ = nullptr, abs_graph_[17] = {};   // the drafter's block draft, absorb of n <= DEC_R rows
  cudaGraphExec_t dsp_multi_graph_[5] = {};                    // batched multi-sequence DSpark draft graphs [1..DSP_KMAX]
  std::vector<int> pos_h_;
  __nv_bfloat16 *h_ = nullptr, *q_ = nullptr, *kvw_ = nullptr, *lat_ = nullptr, *o_ = nullptr, *qi_ = nullptr;
  float* sa_part_ = nullptr;   // decode sparse attention: [DEC_R][H][chunks][LAT] partial sums, [..][chunks] (m, l)
  float2* sa_ml_ = nullptr;
  float *mix_ = nullptr, *pre_prev_ = nullptr, *pre_a_ = nullptr, *pre_f_ = nullptr, *post_ = nullptr, *comb_ = nullptr;
  __half *x16_ = nullptr, *qr16_ = nullptr, *g16_ = nullptr, *h16_ = nullptr;
  float *t32_ = nullptr, *t32b_ = nullptr, *y_ = nullptr, *ysh_ = nullptr, *wh_ = nullptr, *sc_ = nullptr, *cbs_ = nullptr;
  float *logits_ = nullptr, *lg_ = nullptr, *pair_w_ = nullptr;
  const int* forced_ = nullptr;   // set_forced
  float *logits_few_ = nullptr, *logits_all_ = nullptr;   // logits_ is one of them (set_all_logits)
  int *topk_ = nullptr, *ckeep_ = nullptr, *pair_e_ = nullptr;
  uint8_t *qc_ = nullptr, *qe_ = nullptr;   // indexer queries as e4m3 codes + exponents (index_scores_tc)
  uint8_t *xq8_ = nullptr, *xs8_ = nullptr;
  // MoE pairs
  float moe_topk_thresh_ = 0.f;
  int *n_groups_ = nullptr, *group_expert_ = nullptr, *group_off_ = nullptr, *group_cnt_ = nullptr, *pair_list_ = nullptr;
  __half *xh_ = nullptr, *z_ = nullptr, *hp_ = nullptr, *zd_ = nullptr;
  size_t t32n_ = 0;   // floats in t32_
  int ipr_ = 0;       // rows per indexer piece (sc_, cbs_, ckeep_)
  // MoE decode (R <= DEC_R): slots = the rows' expert union (exl3::gemv layout)
  static constexpr int DEC_R = 16;
  static constexpr int IMAGE_TOKEN = 129264;   // <｜deepseek_image｜>: every position of an image span
  static constexpr int DSP_KMAX = 4;   // sequences per batched drafter pass (dspark_draft_multi)
  int *n_slots_ = nullptr, *slot_expert_ = nullptr, *row_slot_ = nullptr, *x3_cnt_ = nullptr, *x3_rows_ = nullptr,
      *x3_jpos_ = nullptr;
  float *slot_w_ = nullptr, *x3_z_ = nullptr, *x3_part_ = nullptr;
  __half *x3_xh_ = nullptr, *x3_h_ = nullptr;
};

}  // namespace ve
