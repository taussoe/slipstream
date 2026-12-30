#pragma once
// Generation loop on top of the model: chunked prefill, speculative decoding with prompt-lookup drafts,
// greedy or seeded sampling. Sampling is position-keyed (ops::sample_rows), so the output with drafting
// is identical to the output without it, for greedy and sampled requests alike.
#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/radix_cache.h"
#include "runtime/constraint.h"
#include "runtime/model.h"
#include "runtime/ngram_draft.h"

namespace ve {

struct GenParams {
  int max_new = 64;
  // max_new is "up to the context" (the client set no limit; the C API's negative max_new): the scheduler may admit
  // the request to a smaller slot (a model with slots of different capacities) and cut max_new to that slot's room
  bool max_open = false;
  float temperature = 0.f;   // 0 = greedy
  int top_k = 0;
  float top_p = 1.f;
  float min_p = 0.f;         // 0 = off; keeps tokens with P(tok) >= min_p * P(top1) before top_p
  unsigned long long seed = 0;
  bool draft = true;         // speculative decoding on/off ("draft": false = serial)
  int max_draft = Model::MAX_R - 1;   // copy drafts; also capped by the model's window (max_r() - 1)
  int max_mtp = 7;   // MTP chain length (its confidence collapses after 5-9 chained drafts; rows beyond 8 cost ~10 ms each)
  bool use_mtp = true;       // MTP drafter when the model has one (else / additionally prompt-lookup)
  // sampled requests with MTP: speculative sampling (drafts sampled from the MTP head, accepted with min(1, p/q), else
  // the residual) -- the output distribution is exactly the sampling rule's, but the sampled path differs from serial
  // decoding. false (default): coupled drafts -- the MTP head sampled with the u the main rows use at that position
  // (Model::mtp_draw), verified by position-keyed sampling, so drafted == serial
  bool spec_sampling = false;
  bool ignore_eos = false;
  // penalties on the picked rows' logits (OpenAI's presence / frequency over the generated tokens, the multiplicative
  // repetition penalty over prompt + generated); exact with drafts: a window row's history includes the window's tokens before it
  float presence_penalty = 0.f, frequency_penalty = 0.f, repetition_penalty = 1.f;
  bool penalized() const { return presence_penalty != 0.f || frequency_penalty != 0.f || repetition_penalty != 1.f; }
  int logprobs = -1;   // >= 0: each emitted token's log-probability and this many top alternatives (<= 20); -1: off
  std::vector<int> stop_ids;
  // grammar-constrained output (Generator::set_grammars): json_mode -> the answer is JSON (json_schema, or any JSON
  // when empty), from the token after constraint_after (< 0: from the first token); constraint_escape (e.g. the
  // <tool_call> token) is also allowed at the first answer token and lifts the constraint
  bool json_mode = false;
  std::string json_schema;
  int constraint_after = -1, constraint_escape = -1;
  std::shared_ptr<Constraint> con;   // compiled by Generator::make_constraint before submission (null: compiled in begin)
  // images: prompt positions pos .. pos + n - 1 take these bf16 embeddings ([n][Model::image_dim()], the vision tower's
  // rows) instead of their tokens' (the server gives those rows token ids derived from the image's hash, so the prefix
  // cache tells different images apart)
  struct Image { int pos = 0, n = 0; std::shared_ptr<const std::vector<uint16_t>> emb; };
  std::vector<Image> images;
  // cache_key: empty, or one id per prompt token that the prefix cache compares instead of the prompt (models whose
  // image rows keep the placeholder token, e.g. Qwen's PLE reads it: the key carries the image's hash-derived ids)
  std::vector<int> cache_key;
  // 3D rope positions (Model::set_rope_grids): (pos, gh, gw) triples, the prompt's merged-patch grids
  std::vector<int> rope_grids;
  // snap_at (0: the prompt's end): where the prefix cache snapshots this prompt (a prefill chunk ends there). The server
  // passes the chat template's generation prompt, so a retry that replaces it with another message (a client's nudge
  // after cutting a reply off, an edited last turn) still restores everything before it
  int snap_at = 0;
  // runtime residual-stream steering / directional ablation strength (0 = off / stock, 1.0 = default abliterated)
  float steer = 0.f;
  // Opt-in tolerant draft verification threshold (0.0 = strict/exact default; e.g. 0.25 accepts drafts with
  // P_target(draft) >= tolerant_p). Automatically forced to 0.0 (strict) whenever json_mode or grammar is active.
  float tolerant_p = 0.f;
  // Tree speculation branching factor (1 = linear chain, 2 = top-2 speculative tree when Model::supports_tree()).
  int tree_width = 1;
};

struct GenStats {
  int prompt_tokens = 0, new_tokens = 0, steps = 0, drafted = 0, accepted = 0;
  double prefill_s = 0, decode_s = 0;
  double main_ms = 0, catchup_ms = 0, chain_ms = 0;   // decode time split (host wall time between syncs)
  int chain_steps = 0;
  int ext_rounds = 0, ext_rows = 0, ext_acc = 0;
  int df_rounds = 0, df_drafted = 0, df_acc = 0, df_copy = 0;   // block drafter rounds, drafts, accepted; copy rounds
  double df_ms = 0, df_fused_ms = 0;   // drafting outside / inside the fused verify (incl. its argmax + absorb)   // copy extensions after the MTP chain: rounds, rows, accepted
  double r_ms[Model::MAX_R + 1] = {};   // verify step time per window size R, and how many
  int r_n[Model::MAX_R + 1] = {};
  int cached_tokens = 0;   // prompt tokens restored from the prefix cache (not prefilled)
  int max_new = 0;         // the request's max_new as admitted (an open one cut to its slot's room)
  int slow_steps = 0;      // decode steps in this request that exceeded VE_SLOW_RATIO * fast baseline
  double eff_gb_s = 0.0;   // mean R=1-normalized effective bandwidth (GB/s) during this request (0 if bytes unknown)
};

// Live engine-wide decode bandwidth & DGX Spark slow-state telemetry (updated on every decode step and idle pulse).
struct Telemetry {
  double best_r1_ms = 0.0;        // lowest observed / calibrated R=1 step latency (ms; fast-state reference)
  double last_step_ms = 0.0;      // most recent decode step latency (ms)
  int last_step_r = 0;            // row count R of most recent decode step
  double ema_r1_ms = 0.0;         // EMA of R=1-normalized step latency (ms)
  bool slow_state = false;        // true while live step latency exceeds slow_ratio * fast baseline
  unsigned long long slow_episodes = 0;
  unsigned long long slow_steps = 0;
  unsigned long long total_decode_steps = 0;
  unsigned long long keepalive_pulses = 0;
  size_t decode_bytes = 0;        // bytes read per R=1 decode step on this rank (model or VE_DECODE_GB)
  double eff_gb_s = 0.0;          // latest R=1-normalized effective memory bandwidth (GB/s; 0 if decode_bytes == 0)
  double peak_gb_s = 0.0;         // peak observed R=1 effective memory bandwidth (GB/s; 0 if decode_bytes == 0)
};

// Byte-economy draft planner (first version): picks the draft length d that maximises expected tokens
// per unit of time, E[tokens | d] / T(1 + d), from (a) the measured step time per window size and (b) a
// running estimate of the conditional acceptance probability for each draft source bucket. A draft is
// only issued when it is expected to pay for the extra rows (mostly extra MoE experts).
struct DraftPlanner {
  // measured on chip (vrun --step-cost, Qwen3.8-Flash-Next, R = 1..8), ms per step
  // R = 9..16 (models with a 16-row window): extrapolated +3.5 ms per row, learned online like the rest
  double step_ms[Model::MAX_R + 1] = {0, 21.33, 24.74, 27.98, 31.72, 34.96, 37.75, 40.01, 45.34,
                                      48.8, 52.3, 55.8, 59.3, 62.8, 66.3, 69.8, 73.3};
  static constexpr int MATCH_MAX = 8;   // copy drafts: longest suffix matched
  double p_accept[MATCH_MAX + 1] = {0.0, 0.25, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9};   // acceptance by match length
  double ema = 0.25;   // acceptance adapts quickly: it depends on the content (prose vs code vs JSON)
  // acceptance estimates are content-dependent -> reset to the prior at every request; step costs (hardware)
  // are kept across requests
  void reset_acceptance() {
    const DraftPlanner prior;
    for (int i = 0; i <= MATCH_MAX; i++) p_accept[i] = prior.p_accept[i];
    for (int i = 0; i < Model::MAX_R; i++) p_mtp[i] = prior.p_mtp[i];
  }
  int choose(int match_len, int max_d) const;
  void update(int match_len, int examined, int accepted);
  // expected tokens per ms for a lookup draft of length d (0 if no match)
  double rate_lookup(int match_len, int d) const;

  // MTP: conditional acceptance of draft depth j (given depths < j accepted), from the numpy reference
  // (research/09: 0.845 / 0.767 / 0.691) and extrapolated; updated online
  double p_mtp[Model::MAX_R] = {0.85, 0.77, 0.69, 0.62, 0.56, 0.5, 0.45, 0.4,
                                 0.36, 0.33, 0.3, 0.27, 0.25, 0.23, 0.21, 0.2};
  double mtp_step_ms = 2.5;   // one MTP draft step (catch-up rows or chain), measured at startup if possible
  // confidence chain: extend the MTP chain while the MTP head's top-1 probability of the next draft is >= mtp_conf
  // (VE_MTP_CONF; < 0: fixed depth from choose_mtp, the earlier policy)
  double mtp_conf = 0.7;   // measured best of 0.3 / 0.5 / 0.7 / 0.85 on prose, code, JSON (2026-10-04)
  double mtp_conf1 = 0.0;   // VE_MTP_CONF1: minimum confidence of the first MTP draft of a round (else lookup / none)
  bool cost_aware = true;   // VE_MTP_COST=0: confidence threshold only (no expected-rate check of each extension)
  int choose_mtp(int max_d, double* rate) const;
  void observe_step(int R, double ms);
  void update_mtp(int examined, int accepted);
  double relax = 0.1;   // per round in which choose_mtp declined MTP: p_mtp moves this far back toward the prior (VE_MTP_RELAX)
  void relax_mtp();
};

// prefix-cache value: seconds to prefill positions [a, b) (fitted to GLM-5.3-Flash's cold prefills of 2026-10-22: 25k
// 15 s, 94k 58 s, 298k 217 s, 598k 537 s; only the order of values matters), to read them from a disk entry (~13 KB per
// position at ~13 GB/s), and the weight of a cache last used idle_s seconds ago
double rebuild_s(int a, int b);
double disk_s(int a, int b);
double recency_w(double idle_s);

// prefill chunk size for `left` remaining prompt tokens (512 / 64 / <= 8 rows)
size_t prefill_chunk(size_t left, size_t cap = 4096);

// one emitted token's log-probability (temperature 1, after penalties) and the top alternatives (GenParams::logprobs)
struct LpEntry {
  float lp = 0.f;
  std::vector<int> ids;
  std::vector<float> lps;
};
using LogprobsFn = std::function<void(const std::vector<LpEntry>&)>;

// One request's generation state (the Generator advances it a chunk / a round at a time).
struct GenState {
  std::vector<int> prompt;
  GenParams p;
  const std::vector<int>& key() const { return p.cache_key.empty() ? prompt : p.cache_key; }   // prefix-cache ids
  GenStats st;
  std::function<bool(const std::vector<int>&)> on_tokens;
  LogprobsFn on_logprobs;        // called before on_tokens with one entry per token (GenParams::logprobs >= 0)
  std::deque<LpEntry> lpq;       // entries of picked tokens not yet emitted, in order
  int slot = 0;                 // the model slot holding this sequence
  size_t prefill_i = 0;         // prompt tokens prefilled so far
  bool prefilled = false, done = false, mtp = false;
  bool dflash = false;           // block drafter (DFlash2 / DSpark) for this request (exact greedy & coupled sampled)
  std::vector<int> df_next;       // drafts the fused verify already made for the coming round (empty: none)
  std::vector<float> df_next_conf;
  Model::DraftTree df_next_tree;
  int pos = 0, next = -1, mtp_draft = -1;
  float mtp_conf = 0.f;
  bool spec = false;            // speculative sampling (sampled request, model with candidate lists)
  bool coupled = false;         // sampled request, MTP drafts drawn by Model::mtp_draw (exact: drafted == serial)
  bool q_valid = false;         // q_vals / q_ids describe the distribution the pending draft was sampled from
  std::vector<float> q_vals;    // MTP head candidates of the pending draft (speculative sampling)
  std::vector<int> q_ids;
  std::vector<int> hist;        // prompt + emitted tokens (prompt-lookup drafts)
  std::unordered_map<int, int> out_cnt;   // penalties: emitted tokens -> count
  std::vector<int> prompt_uniq;           // penalties (repetition): the prompt's distinct tokens
  // O(1) incremental multi-order N-gram drafter (0 bytes GPU RAM) for fast code/RAG/prompt lookup
  NgramDrafter ngram;
  // copy drafts (block-drafter requests): hash of every MATCH_MAX-token run of hist -> the index after its latest
  // occurrence (an O(1) lookup instead of a scan of the whole history each round), and this request's record of
  // copied tokens kept / copy rounds cut short, for the per-token acceptance estimate copy_p()
  std::unordered_map<uint64_t, int> idx8;
  size_t idx8_upto = 0;
  int copy_kept = 0, copy_cut = 0;
  double copy_p() const { return (copy_kept + 9.0) / (copy_kept + copy_cut + 10.0); }   // prior 0.9 over 10 tokens
  std::vector<int> rows_done;   // committed rows after the prompt (their caches are resident, stop tokens included)
  int restored = 0;             // prompt tokens restored from a prefix-cache snapshot (0: none)
  bool snapped = false;         // the prompt's snapshot point (p.snap_at) is saved or was restored
  // a second snapshot point: the start of the prompt's last image when it lies between the restored part and snap_at.
  // Agent clients that keep one screenshot drop the previous one from the history when they send the next, so the
  // next prompt parts from this one right where that image began (before snap_at): it restores from here
  int snap_img = 0;
  static constexpr int SNAP_IMG_BACK = 32;
  // where this prompt parts from the cached sequence it shares most with, when that lies more than VE_SNAP_MIN tokens
  // past what it restores: a snapshot there lets the next prompt that parts at the same point (an edited history,
  // another sub-agent on the same transcript, a client that rewrites the tail each turn) restore exactly (0: none).
  // Non-pool mode: the prompts cached on disk and in the slots; a replay's resume point too (to disk at release)
  int snap_branch = 0;
  int seq = -1;                 // pool mode: the sequence this request's slot runs
  bool next_shown = false;      // `next` was already passed to on_tokens (streamed right after the prefill)
  bool stop_asked = false;      // on_tokens returned false outside a commit
  std::shared_ptr<Constraint> con;   // grammar-constrained output (json_mode), null: unconstrained
  DraftPlanner planner;         // acceptance estimates of this request; step costs from the calibration
  std::chrono::steady_clock::time_point t0, t1;
};

class Generator {
 public:
  explicit Generator(Model& m);
  // Measures the decode step time for R = 1..8 and the MTP step time on a dummy sequence and stores them in
  // the planner (also captures every CUDA graph). Leaves the model reset. ~2 s.
  void calibrate();
  const DraftPlanner& planner() const { return planner_; }
  Telemetry telemetry() const;
  void record_keepalive();
  RadixCache::Stats radix_stats() const { return radix_.stats(); }
  // Optional recovery callback fired (throttled) when GB10 enters slow state
  void set_slow_recover(std::function<void()> fn) { on_slow_recover_ = std::move(fn); }
  // on_tokens is called with each batch of newly committed tokens, and with none between prompt chunks; return false to
  // stop early (between prompt chunks: no reply)
  GenStats generate(const std::vector<int>& prompt, const GenParams& p,
                    const std::function<bool(const std::vector<int>&)>& on_tokens);
  // incremental use (Scheduler): begin, prefill_step until prefilled, then decode_round (one sequence) or
  // decode_batched (several sequences in one step) until done. chunk_cap > 0 caps prompt chunk size for interleaving.
  void begin(GenState& g);
  void prefill_step(GenState& g, int chunk_cap = 0);
  void decode_round(GenState& g);
  void decode_batched(const std::vector<GenState*>& gs);
  void decode_batched_df(const std::vector<GenState*>& gs);
  // the request is over and its slot is about to be free (Scheduler; generate): in pool mode its sequence is parked
  void release(GenState& g);
  // grammar-constrained decoding: the tokenizer the grammars are compiled against (tokenizer.json of the model)
  void set_grammars(const std::string& tokenizer_json);
  // compile the request's grammar (thread-safe; throws on an invalid schema), null when unconstrained / no tokenizer
  std::shared_ptr<Constraint> make_constraint(const GenParams& p);
  bool constrained(const GenState& g) const { return g.con != nullptr; }
  // prefix cache: prompt tokens a request in slot s could restore (Scheduler slot choice); drop all (model error)
  int prefix_hit(int slot, const std::vector<int>& prompt) const;
  unsigned long long slot_last_use(int slot) const {   // ordering stamp of the slot's last request (0: never used)
    return slot >= 0 && slot < (int)slot_use_.size() ? slot_use_[slot] : 0;
  }
  // what giving slot s to a prompt with this key costs: the slot's longest restorable prefix past their common prefix,
  // as rebuild_s (or disk_s when a disk entry holds it) weighted by recency_w (0: the slot loses nothing)
  double slot_loss(int slot, const std::vector<int>& key) const;
  bool pooled() const { return pool_; }   // pool mode: the cache belongs to the KV pool (every free slot is alike)
  void prefix_clear();
  // prefix cache on disk: every slot's longest snapshot written as an entry (shutdown; the scheduler stopped); pool
  // mode: every parked sequence that is behind its disk entry
  void prefix_flush();
  // pool mode on disk, between scheduler iterations: a finished background write is recorded; else a parked sequence
  // idle for VE_PREFIX_DISK_IDLE seconds (default 60) whose positions past VE_PREFIX_DISK_MIN are not all on disk
  // starts one (appended to its entry). wants_tick: the scheduler should wake for it while idle
  void prefix_tick();
  bool wants_tick() const;

 private:
  // prefix cache (models with Model::snap_count() > 0; VE_PREFIX=0: off): per slot the tokens whose position-indexed
  // caches are resident, and snapshots of the non-positional state at prompt ends (valid while their tokens are a
  // prefix of the slot's resident tokens). A request restores the longest one that prefixes its prompt.
  struct Snap { int slot = -1, n = 0; unsigned long long used = 0; int seq = -1; };   // pool mode: seq, not slot
  std::vector<Snap> snaps_;
  std::vector<std::vector<int>> resident_;
  unsigned long long snap_clock_ = 0;
  std::vector<unsigned long long> slot_use_;   // per slot: snap_clock_ at its last request
  std::vector<double> slot_used_s_;            // per slot: steady-clock seconds at its last request
  // prefix cache on disk (VE_PREFIX_DISK=<dir>, models with Model::persist_dir()): whole snapshots of long prompts
  // (>= VE_PREFIX_DISK_MIN tokens, default 16384) written when a slot is about to lose them (another prompt takes the
  // slot; shutdown) and read back into a slot when one prefixes a prompt by more than the slot itself restores. They
  // outlive the server (an idle model stopped by the router, a restart). Index: <id>.tok (key tokens) here, the
  // model's state per rank beside it; least recently used out past VE_PREFIX_DISK_GB (default 64)
  static constexpr int DISK_GAIN = 4096;   // a disk entry is read when it restores this much more than the slot
  struct DiskEnt { int id = 0; std::vector<int> key; unsigned long long used = 0; size_t bytes = 0; bool ckpt = false; };
  std::vector<DiskEnt> disk_;
  std::string disk_dir_;
  size_t disk_cap_ = 0;
  int disk_min_ = 0, disk_next_ = 0;
  void disk_init();
  int disk_best(const std::vector<int>& key, int slot) const;   // index into disk_ or -1
  void disk_spill(int slot, size_t keep);   // the slot's longest snapshot past keep tokens, unless on disk already
  void disk_write(int slot, int id);        // snapshot id of the slot as a new entry
  // after a request (non-pool mode): its snap_branch snapshot to disk unless an entry that prefixes it ends less than
  // VE_PREFIX_DISK_STEP tokens before it -- the next prompt that parts there finds it after the slot went to another
  void disk_branch(const GenState& g);
  // after a request (non-pool mode): the slot's longest snapshot to disk once it is VE_PREFIX_DISK_STEP (default 8192)
  // tokens past the longest entry that prefixes it, so a conversation that only grows in its slot (an agent session)
  // survives a crash or a kill (no prefix_flush) with at most that much to prefill again; the checkpoints it supersedes
  // (this run's, prefixes of the new one) are dropped
  void disk_checkpoint(int slot);
  int disk_step_ = 8192;
  bool disk_load(GenState& g, int e);
  void disk_drop(int e);
  void disk_cap(int keep);   // least recently used entries out past VE_PREFIX_DISK_GB (never entry `keep`)
  double disk_idle_s_ = 60;
  int writing_ = -1, writing_entry_ = -1, writing_n_ = 0;   // pool mode: the sequence being written (-1: none)
  std::vector<int> writing_key_;
  double writing_t0_ = 0;

  int prefix_best(int slot, const std::vector<int>& prompt) const;   // snapshot id or -1
  void prefix_begin(GenState& g);
  void prefix_save(GenState& g, int n);
  bool prefix_replay(GenState& g, int got);   // Model::replay_rows: restore at the common prefix itself
  void prefix_branch(GenState& g);            // non-pool mode: GenState::snap_branch
  // pool mode (Model::seq_pages() with the prefix cache on): the cache belongs to the KV pool, not to a slot. Every
  // sequence of cached positions -- running in a slot or parked after its request -- is indexed here with its key
  // tokens; snapshots belong to sequences; a prompt restores from any of them in whatever slot it runs in. Parked
  // sequences are evicted only when the pool runs dry, in the order seq_send_order gives the model (cheapest to lose
  // per position first: rebuild_s or disk_s weighted by recency_w, a sequence's tail before its head)
  struct Seq { int id; std::vector<int> key; int slot = -1; double used_s = 0; int disk = -1, disk_n = 0; };
  std::vector<Seq> seqs_;
  RadixCache radix_{512};   // Cross-request Radix-Tree index for O(depth) shared prefix matching
  int seq_next_ = 1;
  bool pool_ = false;
  Seq* seq_find(int id);
  int seq_top(int id) const;                  // the sequence's highest snapshot point (0: none)
  void seq_sync();                            // what the model evicted since the last call
  void seq_drop_snaps(int id, int above);     // the sequence's snapshots past `above` are freed
  void seq_trim(Seq& s, int n);               // its positions past n are gone (and its disk entry if that held more)
  void seq_erase(int id);                     // out of the index (the model holds nothing of it)
  void seq_send_order();
  void pool_begin(GenState& g);
  void pool_save(GenState& g, int n);
  void pool_finish(GenState& g);
  bool pool_write(Seq& s, bool async);   // sequence s's positions past its entry's (a new entry: all) to disk
  void pool_disk_done(bool ok);
  void stage_chunk_images(const GenState& g, size_t i, size_t n);   // a prompt chunk's image rows (Model::stage_images)
  void prefill_done(GenState& g);
  void mask_last_row(GenState& g, int rows);
  // penalties of the requests that ask for them on the last step's logits rows: segs = (state, its rows in step order,
  // or null: one row with no window tokens, the first pick after a prefill)
  void penalize(const std::vector<std::pair<GenState*, const std::vector<int>*>>& segs, int prefill_rows = 1);
  // logprobs of the requests that ask for them: segs = (state, its first row in the step, rows to queue from there);
  // picks: every row's pick (R rows in all)
  struct LpSeg { GenState* g; int first, n; };
  void queue_logprobs(const std::vector<LpSeg>& segs, int R, const int* picks);   // constrained request: mask the next token's logits row
  std::unique_ptr<Grammars> grammars_;
  void pick(int R, const GenParams& p, int* out);
  void use_slot(int s);
  bool stops(const GenState& g, int t) const;
  void commit(GenState& g, const std::vector<int>& rows, int acc, int next);
  void spec_draft(GenState& g, int pos);   // sample the pending MTP draft (for position pos) from the MTP candidates
  void spec_draft_from(GenState& g, int pos, const std::vector<float>& v, const std::vector<int>& id);
  void decode_round_spec(GenState& g);
  void decode_round_tree(GenState& g);     // multi-branch tree verification when Model::supports_tree()
  static ops::RowSample draw_rs(const GenState& g);   // Model::mtp_run draw rule (coupled drafts)
  void finish(GenState& g);
  void record_decode_step(int R, double ms, GenStats* req_st = nullptr);
  static int pad_dec_rows(int n);
  double batch_cost(int Rp) const;
  double batch_ms_[Model::MAX_DEC + 1] = {};   // measured batched step time per padded row count (EMA)
  double batch_chain_ms_ = 3.0;                  // one batched MTP chain step (EMA)
  int batch_seen_[Model::MAX_DEC + 1] = {};   // steps seen per size (the first one captures the graph)
  int batch_chain_seen_ = 0;
  Model& m_;
  DraftPlanner planner_;
  mutable std::mutex telem_mu_;
  Telemetry telem_;
  double best_step_ms_[Model::MAX_DEC + 1] = {};   // fast-state reference latency (ms) per row count R
  unsigned long long r_obs_[Model::MAX_DEC + 1] = {};   // observed decode steps per row count R
  int consec_slow_ = 0;                            // consecutive slow steps (suppresses MoE R>1 single-step jitter)
  double last_recover_s_ = -1e9;                   // steady-clock timestamp of last GB10 slow-state recovery burst
  std::function<void()> on_slow_recover_;
  double slow_ratio_ = 2.1;                        // VE_SLOW_RATIO: step > slow_ratio_ * best -> slow-state flag (GB10 slow state is 2.8-3.4x)
  bool spec_supported_ = false;   // the model provides candidate lists (speculative sampling)
  bool draw_supported_ = false;   // the model provides Model::mtp_draw (coupled drafts)
  int pick_buf_[Model::MAX_ROWS];
};

// Concurrent requests: submit() is thread-safe and blocks until the request is done. One worker thread drives the
// model: every iteration runs one prompt chunk of each prefilling request, then (no prompt pending) one decode round
// of the decoding ones (a speculative round when one sequence decodes, a batched step over all of them otherwise); a
// long prompt gets a decode round between its chunks once the decoding sequences have waited VE_DECODE_STARVE_MS.
// Requests beyond the model's slots wait in a queue.
class Scheduler {
 public:
  Scheduler(Model& m, Generator& g);
  ~Scheduler();
  GenStats submit(const std::vector<int>& prompt, const GenParams& p,
                  const std::function<bool(const std::vector<int>&)>& on_tokens, LogprobsFn on_logprobs = nullptr);
  // Run fn exclusively on the scheduler thread once all active requests have drained (used for hot-reloading
  // steering vectors and calibration hidden-state extraction without racing with GPU steps).
  void run_exclusive(const std::function<void()>& fn);
  // Override the idle keep-alive callback (default calls Model::keepalive()) for non-destructive GPU fabric warmup.
  void set_keepalive(std::function<void()> fn);

 private:
  struct Job {
    GenState g;
    bool started = false, finished = false;
    std::string error;
    std::condition_variable cv;
  };
  struct Maint {
    std::function<void()> fn;
    bool done = false;
    std::string error;
    std::condition_variable cv;
  };
  void loop();
  Model& m_;
  Generator& gen_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job*> queue_;
  std::deque<Maint*> maint_q_;
  std::vector<bool> slot_used_;
  bool stop_ = false;
  // VE_DECODE_STARVE_MS (default 2000): between prompt chunks, a decode round once the decoding sequences have waited
  // this long (< 0: every pending prompt chunk first, the policy before 2026-10-11)
  double starve_ms_ = 2000;
  // VE_INTERLEAVE_CHUNK (default 0 = uncapped; e.g. 1024): max prompt chunk rows while another slot is actively
  // decoding, preventing multi-second prefill stalls in interactive agent sessions
  int interleave_chunk_ = 0;
  // VE_KEEPALIVE_IDLE_S (default 600 = 10 min; <= 0: off): idle seconds before running a non-destructive keep-alive
  // pulse to prevent GB10's 13-minute hidden slow state (~70 GB/s vs ~230 GB/s)
  double keepalive_idle_s_ = 600.0;
  std::function<void()> keepalive_fn_;
  std::thread th_;
};

}  // namespace ve
