#pragma once
// The model interface the generation runtime (Generator / Scheduler / C API) drives: Qwen4Exp and Glm5 implement it.
// A model holds several sequences (slots); steps run rows of one sequence (step) or of several (step_multi), with
// speculative rows verified and accepted afterwards (accept / accept_multi). With tensor parallelism the leader
// mirrors every call to the follower rank, so callers only talk to rank 0.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "kernels/row_sample.h"

namespace ve {

class Model {
 public:
  static constexpr int MAX_R = 16;        // upper bound of rows of one sequence per step (decode / verify window);
                                          // each model's own window: max_r()
  static constexpr int MAX_DEC = 256;     // upper bound of rows in a batched decode step across all models
  static constexpr int MAX_ROWS = 16384;  // largest prefill chunk of any model (host buffers)
  struct SeqRows { int slot, pos0; std::vector<int> tokens; };
  struct MtpSeg { int slot, pos0; std::vector<int> tokens; bool src_main; int h_row0; };

  virtual ~Model() = default;
  virtual int max_rows() const = 0;              // prefill chunk cap
  virtual int max_dec() const { return 32; }     // rows of a batched decode step (override for >32)
  virtual double extra_row_cost() const { return 0.03; }   // unmeasured batch-cost slope per extra row (MoE vs dense)
  virtual int max_r() const { return 8; }           // rows of one sequence per step (<= MAX_R)
  virtual int max_pos() const { return 0; }        // context window in positions (0: not reported; the server's VE_MAX_POS)
  // the largest prompt chunk <= n at position pos0 whose step stays inside the window: a model that pads a chunk's rows
  // up to a kernel size writes the padding's KV too (a 9500-row tail at 252000 padded to 10240 passes 262144)
  virtual int prefill_fit(int pos0, int n) const { (void)pos0; return n; }
  // the tokens of the next step at pos0 when they are known (a prompt's next chunk), given before the current step:
  // a model may prepare their host-side inputs while the current step runs
  virtual void step_hint(const std::vector<int>& next, int pos0) { (void)next; (void)pos0; }
  // block drafter (DFlash2, opt-in): drafts for positions pos+1.. from the pending token at pos (conf: per draft
  // confidence for truncation); block_absorb: the first n rows of the last step become drafter context (n < 0: every
  // row the step kept, e.g. a prefill chunk's tail)
  // vision (multimodal prompts): vision_max_tokens() > 0 when the model has a vision tower (the largest image, in its
  // tokens); vision_encode: patches [t * gh * gw][patch dim] (ref/*_vision.py) -> bf16 rows [t * gh * gw / 4][image_dim()]
  // (thread-safe, own stream; a video: t temporal pairs of gh x gw patches); stage_images: the next step's rows `rows` (indices into its tokens) take these bf16
  // embeddings instead of their tokens' (a prefill step: more than MAX_R rows)
  virtual int vision_max_tokens() const { return 0; }
  virtual int image_dim() const { return 0; }
  virtual bool vision_encode(const float* patches, int t, int gh, int gw, uint16_t* out) {
    (void)patches; (void)t; (void)gh; (void)gw; (void)out;
    return false;
  }
  virtual void stage_images(const std::vector<int>& rows, const uint16_t* emb) { (void)rows; (void)emb; }
  // 3D rope positions (Qwen's MRoPE) of the selected slot's sequence: (pos, gh, gw) triples, ascending: positions
  // pos .. pos + gh * gw - 1 are a gh x gw grid of merged patches (an image, a video frame pair); empty: text only.
  // Set per request (Generator::begin), before its prefill
  virtual void set_rope_grids(const std::vector<int>& grids) { (void)grids; }
  struct DraftTree {
    int parent[16] = {};
    int depth[16] = {};
    uint16_t mask[16] = {};
    bool valid = false;
  };
  virtual bool has_block_drafter() const { return false; }
  virtual bool has_tree_spec() const { return false; }
  virtual void set_next_trees(const std::vector<DraftTree>& trees) { (void)trees; }
  virtual void get_last_trees(int nseg, DraftTree* out) const { (void)nseg; (void)out; }
  virtual void get_last_accepted_tokens(std::vector<std::vector<int>>& out) const { out.clear(); }
  virtual int block_draft_len() const { return 7; }
  virtual int block_draft(int tok, int pos, int* out, float* conf) { (void)tok; (void)pos; (void)out; (void)conf; return 0; }
  virtual void block_absorb(int n) { (void)n; }
  // verify of a block-drafter window in one command: picks (argmax of every row, or rs: the position-keyed sample of
  // every row with the request's sampling rule, as sample_all; exact: drafted == serial), accepted drafts a, then
  // accept(1 + a) and block_absorb(1 + a) on every rank (a follower decides a itself: no further commands, so the
  // next draft command's latency hides behind the absorb). Returns a; < 0: not supported
  // ... and directly the next block's drafts from the bonus token picks[a] at pos + 1 + a (drafts / conf, *nd of them;
  // the caller may discard them: a copy round, the end of the sequence)
  virtual int block_verify(const std::vector<int>& rows, int pos, int* picks, int* drafts, float* conf, int* nd,
                           const ops::RowSample* rs = nullptr) {
    (void)rows; (void)pos; (void)picks; (void)drafts; (void)conf; (void)nd; (void)rs; return -1;
  }
  // block drafter over several sequences after a step_multi (rs: one sampling rule per row, else greedy): per segment
  // the picks, the accepted drafts
  // acc[i] (accept 1 + acc[i]), the absorbed context and the next block's drafts [nseg][7] / conf. false: unsupported
  virtual int block_draft_max_seqs() const { return 0; }
  virtual bool block_verify_multi(const std::vector<SeqRows>& segs, int* picks, std::vector<int>& acc, int* drafts, float* conf,
                                  const std::vector<ops::RowSample>* rs = nullptr) {
    (void)segs; (void)picks; (void)acc; (void)drafts; (void)conf; (void)rs; return false;
  }
  // the next prefill step's exact positions (bounded prefill): only the state at these sequence ends (a snapshot point,
  // the prompt's end) is needed; a model may skip work no later position depends on. Applies to the next step only
  virtual void prefill_ends(const std::vector<int>& ends) { (void)ends; }
  // exact restore at any resident position P without a snapshot: replay_rows() positions before P go through prefill
  // steps again with ends {P, REPLAY}, which rebuilds every state there that is not position-indexed (window rings,
  // pending groups, drafter context, the last logits row) and only that (0: not supported); rewind(pos) first cuts the
  // slot's sequence back to its first pos positions (its position-indexed caches stay)
  static constexpr int REPLAY = -1;
  virtual int replay_rows() const { return 0; }
  virtual void rewind(int pos) { (void)pos; }
  // positions [0, n) of the slot's position-indexed caches are still resident (paged caches may release them)
  virtual int kv_resident(int slot) const { (void)slot; return 1 << 30; }
  // positions slot s holds (0: every slot the model's max_pos): the scheduler admits a request to a slot that fits
  // its prompt and max_new
  virtual int slot_capacity(int slot) const { (void)slot; return 0; }
  virtual int slots() const = 0;
  virtual int slot() const = 0;
  virtual void select_slot(int s) = 0;
  virtual void reset() = 0;
  virtual int vocab() const = 0;
  virtual const float* step(const std::vector<int>& tokens, int pos0) = 0;
  virtual void accept(int n) = 0;
  virtual const float* step_multi(const std::vector<SeqRows>& segs) = 0;
  virtual void accept_multi(const std::vector<int>& n) = 0;
  virtual int logits_rows() const = 0;
  virtual void argmax_all(int R, int* out) = 0;
  virtual void sample_all(int R, float temperature, int top_k, float top_p, unsigned long long seed, int* out) = 0;
  virtual void sample_rows_multi(int R, const std::vector<ops::RowSample>& rs, int* out) = 0;
  virtual bool has_mtp() const = 0;
  // draw (temp > 0): the last row's draft sampled by the main rows' rule with u = Philox(seed, pos0 + rows) -- the u
  // the serial decoder uses for the drafted position (coupled drafts, see mtp_draw); models without it draft greedily
  virtual int mtp_run(const std::vector<int>& tokens, int pos0, bool src_main, int h_row0 = 0,
                      const ops::RowSample* draw = nullptr) = 0;
  virtual float mtp_conf() const = 0;
  virtual void mtp_run_multi(const std::vector<MtpSeg>& segs, std::vector<int>& drafts, std::vector<float>& confs) = 0;
  // top-K candidates (logit, token id; descending, ties -> lower id) of the last step's logits rows (main) or of the
  // last MTP call's last row (mtp): vals / ids [rows][K]. Speculative sampling (Generator) uses them; false: unsupported
  virtual bool cand_main(int R, int K, std::vector<float>& vals, std::vector<int>& ids) { return false; }
  virtual bool cand_mtp(int K, std::vector<float>& vals, std::vector<int>& ids) { return false; }
  // mtp_run that also returns the last row's top-K candidates (one device sync); false: unsupported
  virtual bool mtp_run_cands(const std::vector<int>& tokens, int pos0, bool src_main, int K, std::vector<float>& vals,
                             std::vector<int>& ids) { return false; }
  // coupled draft: the last MTP call's last row sampled with the main rows' sampling rule and Philox(seed, pos) (pos:
  // the draft's position - 1, the u the serial decoder uses there) -- drafted output stays identical to serial; -1:
  // unsupported
  virtual int mtp_draw(float temperature, int top_k, float top_p, unsigned long long seed, int pos) { return -1; }
  // grammar-constrained decoding: before the next pick, rows r with on[r] of the last step's logits keep only the tokens
  // set in bits[r][words] (Constraint masks over the whole vocabulary); false: unsupported
  virtual bool mask_logits(int R, const uint32_t* bits, int words, const char* on) { return false; }
  // which of mask_logits / penalize_logits / row_logprobs the model has, asked before a request is admitted: one that
  // needs a missing hook fails alone (C API) instead of aborting the server from the scheduler thread
  virtual bool can_mask() const { return false; }
  virtual bool can_penalize() const { return false; }
  virtual bool can_logprobs() const { return false; }
  // presence / frequency / repetition penalties on the last step's logits rows (ops::penalize_rows): prm[3 R] (pres,
  // freq, rep per row), row r's history tokens tok[off[r] .. off[r + 1]) with output counts cnt. false: unsupported
  virtual bool penalize_logits(int R, const float* prm, const int* off, const int* tok, const float* cnt) {
    (void)R; (void)prm; (void)off; (void)tok; (void)cnt; return false;
  }
  // log-probabilities of the last step's rows (temperature 1, after penalties): lp[r] of picks[r], and the top `top`
  // tokens of each row (top_ids / top_lp [R][top]); exact over the whole vocabulary (both ranks). false: unsupported
  virtual bool row_logprobs(int R, const int* picks, int top, float* lp, int* top_ids, float* top_lp) {
    (void)R; (void)picks; (void)top; (void)lp; (void)top_ids; (void)top_lp; return false;
  }
  // host side of row_logprobs: rank buffers [max, sum exp (x - max)][R] | picked logit [R] | K candidates (value, id
  // bits) [R]; b: the other rank's buffer (null with one rank)
  static void combine_logprobs(int R, int K, int top, const float* a, const float* b, float* lp, int* top_ids, float* top_lp);
  // ---- prefix cache: a snapshot of the selected slot's state that is not position-indexed (recurrent / ring state,
  // the last logits row and hidden row), taken after a prompt and restored later into the same slot, whose
  // position-indexed caches still hold that prompt. snap_count() == 0: unsupported
  virtual int snap_count() const { return 0; }
  virtual void snap_save(int id) {}
  virtual void snap_restore(int id, int pos) {}   // pos: the position of the restored logits row (its sampling u)
  // ---- prefix cache on disk (VE_PREFIX_DISK=<dir>, every rank its own dir on its own node): snapshot `snap_id`'s
  // whole state (the slot's position-indexed caches of its n positions + what snap_save holds) written as entry
  // `entry`; persist_load reads an entry back into the selected slot as snap_restore would (tokens: its n prompt
  // tokens). Both return the same on every rank (false: some rank failed; nothing usable was loaded).
  // persist_dir(): the leader's entry directory for this configuration ("": unsupported or off)
  virtual std::string persist_dir() const { return ""; }
  virtual bool persist_save(int snap_id, int entry) { (void)snap_id; (void)entry; return false; }
  virtual bool persist_load(int entry, const std::vector<int>& tokens) { (void)entry; (void)tokens; return false; }
  virtual void persist_drop(int entry) { (void)entry; }
  // ---- pool-owned prefix cache (seq_pages() true: the slots' position-indexed caches are paged, and pages can be held by
  // sequences -- ids chosen by the caller -- instead of a slot). Every call acts on every rank alike
  virtual bool seq_pages() const { return false; }
  // the selected slot's pages covering [0, n) become sequence seq's (pages past n are released); the slot holds none after
  virtual void seq_park(int seq, int n) { (void)seq; (void)n; }
  // the selected slot's page table := seq's pages covering [0, n): shared with seq (move: handed over, seq is gone); the
  // pages holding positions n - 1 and n are copied when seq keeps them (the slot writes there). src_slot >= 0: from that
  // slot's pages instead (seq runs there; it writes only past n - 1)
  virtual void seq_map(int seq, int n, bool move, int src_slot = -1) { (void)seq; (void)n; (void)move; (void)src_slot; }
  virtual void seq_cut(int seq, int n) { (void)seq; (void)n; }   // seq keeps its pages covering [0, n); 0: dropped
  // eviction order: (seq, cut to n) steps taken from the front while a step finds no free page; seq_evicted: the steps
  // taken since the last call
  virtual void seq_order(const std::vector<std::pair<int, int>>& steps) { (void)steps; }
  virtual std::vector<std::pair<int, int>> seq_evicted() { return {}; }
  virtual void seq_clear() {}   // every sequence and every slot's pages released (after a model error)
  // pool mode on disk (persist_dir() non-empty): sequence seq's positions [from, n) and snapshot snap_id (taken at n)
  // written to entry `entry`, whose positions [0, from) are there already (from = 0: a new entry). async: every rank
  // writes on a thread of its own (the snapshot is copied before this returns; seq's pages are pinned -- never evicted
  // -- until persist_wait); else done before returning. false: refused or failed. persist_load reads such an entry
  // into the selected slot (its pages for tokens.size() positions + its snapshot, as snap_restore)
  virtual bool persist_seq(int seq, int snap_id, int entry, int from, int n, bool async) {
    (void)seq; (void)snap_id; (void)entry; (void)from; (void)n; (void)async; return false;
  }
  virtual bool persist_busy() const { return false; }   // this rank's async write still runs (the leader polls it)
  virtual bool persist_wait() { return true; }          // every rank joins its writer; true: every rank wrote the entry
  virtual int slot_cap(int slot) const { (void)slot; return 1 << 30; }   // positions the slot can hold
  virtual void wait_host_prefetch() {}
  // ---- runtime residual-stream steering / directional ablation (kernels/steer.cuh) ----
  virtual bool has_steer() const { return false; }
  virtual uint32_t steer_hash() const { return 0; }
  virtual int steer_layers() const { return 0; }
  virtual int steer_dim() const { return 0; }
  virtual void set_steer(float alpha) { (void)alpha; }
  virtual bool load_steer(const std::string& path) { (void)path; return false; }
  // calibration activation capture (last real row's post-MLP stream-mean hidden state per layer, [L][D] float32)
  virtual void set_hidden_capture(bool on) { (void)on; }
  virtual bool get_hidden_last(std::vector<float>& out) { (void)out; return false; }
  // ---- telemetry & idle keep-alive (DGX Spark slow-state guard) ----
  // approximate bytes read from DRAM per R=1 decode step on this rank (0: unknown, fall back to VE_DECODE_GB)
  virtual size_t decode_bytes() const { return 0; }
  // lightweight non-destructive GPU keep-alive pulse called when idle (must never alter any slot's KV or prefix state)
  virtual void keepalive() {}
  // ---- Fase 2: Tree speculation & dynamic MoE top-k hooks ----
  struct TreeNode { int token; int parent; };   // parent < 0 for root (position pos0); depth = depth(parent) + 1
  virtual bool supports_tree() const { return false; }
  virtual const float* step_tree(const std::vector<TreeNode>& nodes, int pos0) {
    (void)nodes; (void)pos0; return nullptr;
  }
  virtual void accept_tree(const std::vector<int>& path_indices) { (void)path_indices; }
  // Optional dynamic MoE top-k threshold (0 = off / exact fixed top-k; e.g. 0.94 skips tail experts past 94% router weight)
  virtual void set_moe_topk_thresh(float thresh) { (void)thresh; }
  virtual void serve_follower() = 0;
  virtual void stop_follower() = 0;
};

}  // namespace ve
