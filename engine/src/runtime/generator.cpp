#include "runtime/generator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "core/check.h"

namespace ve {

int DraftPlanner::choose(int match_len, int max_d) const {
  if (match_len <= 0) return 0;
  const double a = p_accept[std::min(match_len, DraftPlanner::MATCH_MAX)];
  double best = 1.0 / step_ms[1], e = 0, pa = 1;   // d = 0: one token per R=1 step
  int best_d = 0;
  for (int d = 1; d <= max_d && d + 1 <= Model::MAX_R; d++) {
    pa *= a; e += pa;                               // E[accepted drafts] = sum_{i<=d} a^i
    const double rate = (1.0 + e) / step_ms[d + 1];
    if (rate > best) { best = rate; best_d = d; }
  }
  return best_d;
}

void DraftPlanner::update(int match_len, int examined, int accepted) {
  // positions 1..accepted were accepted; position accepted+1 (if examined) was the first rejection
  double& a = p_accept[std::min(match_len, DraftPlanner::MATCH_MAX)];
  for (int i = 0; i < examined; i++) a += ema * ((i < accepted ? 1.0 : 0.0) - a);
}

double DraftPlanner::rate_lookup(int match_len, int d) const {
  if (match_len <= 0 || d <= 0) return 0.0;
  const double a = p_accept[std::min(match_len, DraftPlanner::MATCH_MAX)];
  double e = 0, pa = 1;
  for (int i = 0; i < d; i++) { pa *= a; e += pa; }
  return (1.0 + e) / step_ms[d + 1];
}

// MTP drafts cost one MTP step each (the catch-up step runs every round anyway and yields draft 1)
int DraftPlanner::choose_mtp(int max_d, double* rate) const {
  double best = 1.0 / (step_ms[1] + mtp_step_ms), e = 0, pa = 1;
  int best_d = 0;
  for (int d = 1; d <= max_d && d + 1 <= Model::MAX_R; d++) {
    pa *= p_mtp[d - 1]; e += pa;
    const double r = (1.0 + e) / (step_ms[d + 1] + mtp_step_ms * d);
    if (r > best) { best = r; best_d = d; }
  }
  if (rate) *rate = best;
  return best_d;
}

void DraftPlanner::observe_step(int R, double ms) {
  if (R >= 1 && R <= Model::MAX_R) step_ms[R] += 0.2 * (ms - step_ms[R]);
}

void DraftPlanner::update_mtp(int examined, int accepted) {
  for (int i = 0; i < examined; i++) p_mtp[i] += ema * ((i < accepted ? 1.0 : 0.0) - p_mtp[i]);
}

// a round in which the estimate ruled MTP out learns nothing about it: drift back toward the prior, so a run of
// rejections (sampled text, a hard passage) does not switch MTP off for the rest of the request. Rounds that chose
// prompt-lookup drafts instead leave the estimate alone (inflating it would displace better lookup drafts)
void DraftPlanner::relax_mtp() {
  static const DraftPlanner prior;
  for (int i = 0; i < Model::MAX_R; i++) p_mtp[i] += relax * (prior.p_mtp[i] - p_mtp[i]);
}

// Fast O(1) N-gram drafter lookup with short-suffix fallback (n = 2..1) for very short histories
static std::vector<int> lookup_draft(GenState& g, int k, int* match_len = nullptr) {
  std::vector<int> d = g.ngram.draft(g.hist, k, match_len);
  if (!d.empty()) return d;
  const std::vector<int>& hist = g.hist;
  const int n_hist = (int)hist.size();
  const int scan_lo = std::max(0, n_hist - 4096);
  for (int n = std::min(2, n_hist - 1); n >= 1; n--) {
    for (int j = n_hist - n - 1; j >= scan_lo; j--) {
      bool match = true;
      for (int i = 0; i < n && match; i++) match = hist[j + i] == hist[n_hist - n + i];
      if (!match) continue;
      std::vector<int> out;
      for (int i = j + n; i < n_hist && (int)out.size() < k; i++) out.push_back(hist[i]);
      if (!out.empty()) { if (match_len) *match_len = n; return out; }
    }
  }
  return {};
}

// copy drafts of block-drafter requests: the continuation (up to k tokens) after the latest earlier occurrence of the
// last MATCH_MAX tokens of hist + next, from the request's run index (hist indexed incrementally); empty: no match
static std::vector<int> copy_lookup(GenState& g, int next, int k) {
  constexpr int N = DraftPlanner::MATCH_MAX;
  const std::vector<int>& h = g.hist;
  auto hash = [](const int* t) {
    uint64_t x = 1469598103934665603ull;
    for (int i = 0; i < N; i++) x = (x ^ (uint32_t)t[i]) * 1099511628211ull;
    return x;
  };
  for (; g.idx8_upto + N <= h.size(); g.idx8_upto++) g.idx8[hash(h.data() + g.idx8_upto)] = (int)(g.idx8_upto + N);
  if (h.size() < (size_t)N) return {};
  int q[N];
  std::copy(h.end() - (N - 1), h.end(), q);
  q[N - 1] = next;
  auto it = g.idx8.find(hash(q));
  if (it == g.idx8.end()) return {};
  const int e = it->second;   // the run ended at e: verify it (hash collisions), then copy what followed
  for (int i = 0; i < N; i++)
    if (h[e - N + i] != q[i]) return {};
  std::vector<int> d;
  for (int i = e; i < (int)h.size() && (int)d.size() < k; i++) d.push_back(h[i]);
  if ((int)d.size() < k) d.push_back(next);   // the run ended right before the current suffix: next follows it
  return d;
}

void Model::combine_logprobs(int R, int K, int top, const float* a, const float* b, float* lp, int* top_ids, float* top_lp) {
  const float* bufs[2] = {a, b};
  std::vector<std::pair<float, int>> c;
  for (int r = 0; r < R; r++) {
    double M = -INFINITY, S = 0;
    float pv = -INFINITY;
    for (const float* x : bufs)
      if (x) { M = std::max(M, (double)x[2 * r]); pv = std::max(pv, x[2 * R + r]); }
    for (const float* x : bufs)
      if (x && x[2 * r + 1] > 0) S += x[2 * r + 1] * std::exp(x[2 * r] - M);
    const double lse = M + std::log(S);
    lp[r] = (float)(pv - lse);
    if (top <= 0) continue;
    c.clear();
    for (const float* x : bufs) {
      if (!x) continue;
      for (int k = 0; k < K; k++) {
        const float v = x[3 * R + ((size_t)r * K + k) * 2];
        int id;
        std::memcpy(&id, &x[3 * R + ((size_t)r * K + k) * 2 + 1], 4);
        if (id != 0x7fffffff && v > -INFINITY) c.push_back({v, id});
      }
    }
    std::sort(c.begin(), c.end(), [](const auto& u, const auto& w) { return u.first > w.first || (u.first == w.first && u.second < w.second); });
    for (int k = 0; k < top; k++) {
      top_ids[(size_t)r * top + k] = k < (int)c.size() ? c[k].second : -1;
      top_lp[(size_t)r * top + k] = k < (int)c.size() ? (float)(c[k].first - lse) : -INFINITY;
    }
  }
}

size_t prefill_chunk(size_t left, size_t cap) {
  if (left >= cap) return cap;   // the model's chunk cap (16384 rows with two ranks): expert weights once per chunk
  // one step per MAX_ROWS rows: the model pads a shorter chunk to the next instantiated size, so the expert weights are
  // read once per chunk instead of once per power-of-two piece
  return left;
}

Generator::Generator(Model& m) : m_(m) {
  telem_.decode_bytes = m_.decode_bytes();
  if (const char* e = std::getenv("VE_DECODE_GB")) {
    const double gb = std::atof(e);
    if (gb > 0.0) telem_.decode_bytes = (size_t)(gb * 1e9);
  }
  if (const char* e = std::getenv("VE_SLOW_RATIO")) {
    const double r = std::atof(e);
    slow_ratio_ = r > 0.0 ? r : 0.0;
  }
  if (const char* e = std::getenv("VE_MOE_TOPK_THRESH")) {
    const float th = (float)std::atof(e);
    if (th > 0.f && th <= 1.f) m_.set_moe_topk_thresh(th);
  }
}

Telemetry Generator::telemetry() const {
  std::lock_guard<std::mutex> lk(telem_mu_);
  return telem_;
}

void Generator::record_keepalive() {
  std::lock_guard<std::mutex> lk(telem_mu_);
  telem_.keepalive_pulses++;
}

void Generator::record_decode_step(int R, double ms, GenStats* req_st) {
  if (R < 1 || R > Model::MAX_DEC || !(ms > 0.0)) return;
  bool fire_recover = false;
  {
    std::lock_guard<std::mutex> lk(telem_mu_);
    telem_.total_decode_steps++;
    telem_.last_step_ms = ms;
    telem_.last_step_r = R;
    r_obs_[R]++;
    double& best = best_step_ms_[R];
    if (best <= 0.0 || ms < best) best = ms;
    if (R == 1) telem_.best_r1_ms = best;
    else if (telem_.best_r1_ms <= 0.0 && best_step_ms_[1] > 0.0) telem_.best_r1_ms = best_step_ms_[1];

    // Slow-state detection against fast-state baseline for this R (GB10 drops ~2.8-3.4x in slow state).
    // For R > 1 on MoE models, batched steps vary with expert union size, so require >= 4 observations at R
    // and 2 consecutive slow steps before tripping slow_state; R == 1 trips immediately.
    if (slow_ratio_ > 1.0 && best > 0.05) {
      const bool eligible = (R == 1) || (r_obs_[R] >= 4);
      if (eligible && ms > slow_ratio_ * best) {
        telem_.slow_steps++;
        if (req_st) req_st->slow_steps++;
        consec_slow_++;
        const int need_consec = (R == 1) ? 1 : 2;
        if (!telem_.slow_state && consec_slow_ >= need_consec) {
          telem_.slow_state = true;
          telem_.slow_episodes++;
          std::fprintf(stderr, "[telemetry] slow state detected: R=%d step %.1f ms vs fast baseline %.1f ms (%.2fx)\n",
                       R, ms, best, ms / best);
          const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
          if (on_slow_recover_ && (now_s - last_recover_s_) >= 30.0) {
            last_recover_s_ = now_s;
            fire_recover = true;
          }
        }
      } else if (ms <= (1.0 + 0.5 * (slow_ratio_ - 1.0)) * best) {
        consec_slow_ = 0;
        if (telem_.slow_state) {
          telem_.slow_state = false;
          std::fprintf(stderr, "[telemetry] recovered from slow state: R=%d step %.1f ms (baseline %.1f ms)\n",
                       R, ms, best);
        }
      }
    }

    // R=1-normalized latency and effective DRAM bandwidth (GB/s)
    const double norm_r1_ms = (R == 1 || best_step_ms_[1] <= 0.0 || best <= 0.0) ? ms : ms * (best_step_ms_[1] / best);
    telem_.ema_r1_ms = telem_.ema_r1_ms > 0.0 ? telem_.ema_r1_ms + 0.2 * (norm_r1_ms - telem_.ema_r1_ms) : norm_r1_ms;
    if (telem_.decode_bytes > 0 && norm_r1_ms > 0.0) {
      const double gb_s = (telem_.decode_bytes / 1e9) / (norm_r1_ms * 1e-3);
      telem_.eff_gb_s = gb_s;
      if (gb_s > telem_.peak_gb_s) telem_.peak_gb_s = gb_s;
      if (req_st) req_st->eff_gb_s = req_st->eff_gb_s > 0.0 ? req_st->eff_gb_s + 0.2 * (gb_s - req_st->eff_gb_s) : gb_s;
    }
  }
  if (fire_recover) {
    try { on_slow_recover_(); } catch (...) {}
  }
}

void Generator::pick(int R, const GenParams& p, int* out) {
  if (p.temperature <= 0.f) m_.argmax_all(R, out);
  else if (p.min_p > 0.f) {
    std::vector<ops::RowSample> rs(R, {p.temperature, p.top_k, p.top_p, p.min_p, p.seed});
    m_.sample_rows_multi(R, rs, out);
  } else m_.sample_all(R, p.temperature, p.top_k, p.top_p, p.seed, out);
}

void Generator::calibrate() {
  using clk = std::chrono::steady_clock;
  {
    std::vector<float> v; std::vector<int> id;
    m_.reset();
    m_.step({1000}, 0);
    spec_supported_ = m_.has_mtp() && m_.cand_main(1, 32, v, id);
    if (m_.has_mtp()) { m_.mtp_run({1000}, 0, true); draw_supported_ = m_.mtp_draw(1.f, 0, 1.f, 0, 0) >= 0; }
  }
  if (const char* e = std::getenv("VE_COUPLED"); e && std::atoi(e) == 0) draw_supported_ = false;   // A/B: greedy drafts
  if (const char* e = std::getenv("VE_MTP_CONF")) planner_.mtp_conf = std::atof(e);
  if (const char* e = std::getenv("VE_MTP_CONF1")) planner_.mtp_conf1 = std::atof(e);
  if (const char* e = std::getenv("VE_MTP_COST")) planner_.cost_aware = std::atoi(e) != 0;
  if (const char* e = std::getenv("VE_MTP_RELAX")) planner_.relax = std::atof(e);
  m_.reset();
  std::vector<int> warm(16, 1000);
  m_.step(std::vector<int>(warm.begin(), warm.begin() + 8), 0);
  m_.step(std::vector<int>(warm.begin() + 8, warm.end()), 8);
  int pos = 16, buf[Model::MAX_ROWS];
  // identical ids give an optimistic prior (small expert union); the planner then learns the real cost of
  // each window size online from measured verify steps (DraftPlanner::observe_step)
  // VE_CAL_DISTINCT=1: distinct ids instead (DeepSeek-V4.1: a verify step's rows route to ~6 R experts per layer, and
  // identical ids priced 6 rows at 27.8 ms against 48.7 measured, so the planner verified every draft)
  static const bool distinct = [] { const char* e = std::getenv("VE_CAL_DISTINCT"); return e && std::atoi(e) != 0; }();
  for (int R = 1; R <= m_.max_r(); R++) {
    std::vector<int> rows(R, 1000);
    if (distinct)
      for (int i = 0; i < R; i++) rows[i] = 1000 + 4099 * i % 90000;
    double best = 1e30;
    for (int rep = 0; rep < 4; rep++) {   // rep 0 captures the graph
      const auto t = clk::now();
      m_.step(rows, pos);
      m_.argmax_all(R, buf);
      m_.accept(1);
      pos++;
      if (rep) best = std::min(best, std::chrono::duration<double, std::milli>(clk::now() - t).count());
    }
    planner_.step_ms[R] = best;
    {
      std::lock_guard<std::mutex> lk(telem_mu_);
      // For MoE models without VE_CAL_DISTINCT, identical dummy tokens at R > 1 under-count expert unions;
      // only seed fast-state baseline from calibration for R == 1 (or when distinct tokens were used).
      if (best > 0.0 && (R == 1 || distinct) && (best_step_ms_[R] <= 0.0 || best < best_step_ms_[R]))
        best_step_ms_[R] = best;
      if (R == 1 && best > 0.0) {
        telem_.best_r1_ms = best_step_ms_[1];
        telem_.ema_r1_ms = best_step_ms_[1];
        if (telem_.decode_bytes > 0) {
          const double gb_s = (telem_.decode_bytes / 1e9) / (best_step_ms_[1] * 1e-3);
          telem_.eff_gb_s = gb_s;
          if (gb_s > telem_.peak_gb_s) telem_.peak_gb_s = gb_s;
        }
      }
    }
  }
  if (m_.has_mtp()) {
    double best = 1e30;
    for (int R : {1, 2, 3}) m_.mtp_run(std::vector<int>(R, 1000), pos - R, true);   // capture catch-up graphs
    for (int rep = 0; rep < 4; rep++) {
      const auto t = clk::now();
      m_.mtp_run({1000}, pos, false);
      if (rep) best = std::min(best, std::chrono::duration<double, std::milli>(clk::now() - t).count());
    }
    planner_.mtp_step_ms = best;
  }
  if (const char* e = std::getenv("VE_STEP_MS")) {   // tests: a measured table "ms1,ms2,..." (window sizes 1, 2, ...)
    int R = 1;
    for (const char* q = e; *q && R <= m_.max_r(); R++) {
      planner_.step_ms[R] = std::strtod(q, (char**)&q);
      if (*q == ',') q++;
    }
  }
  if (std::getenv("VE_PLAN_DEBUG")) {
    std::fprintf(stderr, "[planner] calibrated step ms:");
    for (int R = 1; R <= m_.max_r(); R++) std::fprintf(stderr, " %d:%.1f", R, planner_.step_ms[R]);
    std::fprintf(stderr, "; mtp step %.2f ms\n", planner_.mtp_step_ms);
  }
  m_.reset();
  static const bool prefix_env = [] { const char* e = std::getenv("VE_PREFIX"); return !(e && std::atoi(e) == 0); }();
  snaps_.assign(prefix_env ? m_.snap_count() : 0, Snap{});
  resident_.assign(m_.slots(), {});
  slot_use_.assign(m_.slots(), 0);
  slot_used_s_.assign(m_.slots(), 0.0);
  pool_ = !snaps_.empty() && m_.seq_pages();
  if (!snaps_.empty()) disk_init();
}

GenStats Generator::generate(const std::vector<int>& prompt, const GenParams& p,
                             const std::function<bool(const std::vector<int>&)>& on_tokens) {
  GenState g;
  g.prompt = prompt; g.p = p; g.on_tokens = on_tokens; g.slot = m_.slot();
  begin(g);
  while (!g.prefilled) prefill_step(g);
  while (!g.done) decode_round(g);
  release(g);
  return g.st;
}

void Generator::use_slot(int s) {
  if (m_.slot() != s) m_.select_slot(s);
}

void Generator::begin(GenState& g) {
  VE_CHECK(!g.prompt.empty(), "empty prompt");
  use_slot(g.slot);
  m_.reset();
  VE_CHECK(g.p.cache_key.empty() || g.p.cache_key.size() == g.prompt.size(), "cache_key: %zu ids for %zu prompt tokens",
           g.p.cache_key.size(), g.prompt.size());
  m_.set_rope_grids(g.p.rope_grids);
  m_.set_steer(g.p.steer);
  g.st = GenStats{};
  g.st.prompt_tokens = (int)g.prompt.size();
  g.planner = planner_;            // calibrated step costs
  g.planner.reset_acceptance();    // acceptance is content-dependent: per request
  // DFlash2 (opt-in, the model has one): requests draft with it instead of MTP. Exact for greedy and sampled requests
  // alike (drafted == serial): a window's picks are the position-keyed samples of the request's rule, and a draft is
  // kept when it equals its row's sample
  g.dflash = g.p.draft && m_.has_block_drafter();
  g.mtp = g.p.use_mtp && g.p.draft && m_.has_mtp() && !g.dflash;
  {   // speculative sampling needs candidate lists from the model
    std::vector<float> v; std::vector<int> id;
    // VE_SPEC_SAMPLING=1: speculative sampling for every sampled request (not drafted == serial); =0: never
    static const int spec_env = [] { const char* e = std::getenv("VE_SPEC_SAMPLING"); return e ? std::atoi(e) : -1; }();
    const bool want_spec = spec_env < 0 ? g.p.spec_sampling : spec_env != 0;
    // speculative sampling does not take masks (constrained requests: coupled drafts + masked verification), nor
    // logprobs (coupled); g.con must be known before g.coupled is chosen
    g.con = g.p.con ? g.p.con : make_constraint(g.p);
    g.p.con.reset();   // one matcher per request
    g.spec = g.mtp && g.p.temperature > 0.f && want_spec && spec_supported_ && g.p.logprobs < 0 && !g.con;
    g.coupled = g.mtp && g.p.temperature > 0.f && !g.spec && draw_supported_;
  }
  g.prefill_i = 0; g.prefilled = false; g.done = false;
  g.rows_done.clear();
  g.restored = 0;
  g.snapped = false;
  if (g.p.snap_at < 0 || g.p.snap_at >= (int)g.prompt.size()) g.p.snap_at = 0;
  g.next_shown = g.stop_asked = false;
  g.t0 = std::chrono::steady_clock::now();
  g.snap_branch = 0;
  g.seq = -1;
  prefix_begin(g);
  prefix_branch(g);
  // the second snapshot point a few tokens before the last image: the text a client puts in its place may merge with
  // the token before it (DeepSeek's "<tool_result>" + "[": ">[" is one token)
  g.snap_img = 0;
  if (!snaps_.empty() && g.p.snap_at > 0)
    for (const auto& im : g.p.images) {
      const int at = im.pos - GenState::SNAP_IMG_BACK;
      if (at > g.restored && at < g.p.snap_at && at > g.snap_img) g.snap_img = at;
    }
}

void Generator::set_grammars(const std::string& tokenizer_json) {
  grammars_ = std::make_unique<Grammars>(tokenizer_json, m_.vocab());
}

std::shared_ptr<Constraint> Generator::make_constraint(const GenParams& p) {
  if (!p.json_mode || !grammars_) return nullptr;
  return grammars_->json(p.json_schema, p.constraint_after, p.constraint_escape, p.stop_ids);
}

// constrained request: the next token is picked from the last of the step's `rows` logits rows
void Generator::mask_last_row(GenState& g, int rows) {
  if (!g.con || !g.con->masking()) return;
  const int w = g.con->words();
  std::vector<uint32_t> bits((size_t)rows * w, ~0u);
  std::vector<char> on(rows, 0);
  on[rows - 1] = g.con->fill_next(bits.data() + (size_t)(rows - 1) * w) ? 1 : 0;
  VE_CHECK(m_.mask_logits(rows, bits.data(), w, on.data()), "constrained decoding: the model cannot mask logits");
}

// penalties of the requests that ask for them: per logits row (segments in step order) its history token counts.
// A window row's history is the request's emitted tokens plus the window's tokens up to and including its own (the
// token it continues), exactly what a serial step at that position sees.
void Generator::penalize(const std::vector<std::pair<GenState*, const std::vector<int>*>>& segs, int prefill_rows) {
  bool any = false;
  for (const auto& sg : segs) any |= sg.first->p.penalized();
  if (!any) return;
  std::vector<float> prm, cnt;
  std::vector<int> off{0}, tok;
  for (const auto& [g, rows] : segs) {
    const GenParams& p = g->p;
    const int R = rows ? (int)rows->size() : prefill_rows;
    if (!p.penalized()) {
      for (int j = 0; j < R; j++) { prm.insert(prm.end(), {0.f, 0.f, 1.f}); off.push_back((int)tok.size()); }
      continue;
    }
    if (p.repetition_penalty != 1.f && g->prompt_uniq.empty() && !g->prompt.empty()) {
      g->prompt_uniq = g->prompt;
      std::sort(g->prompt_uniq.begin(), g->prompt_uniq.end());
      g->prompt_uniq.erase(std::unique(g->prompt_uniq.begin(), g->prompt_uniq.end()), g->prompt_uniq.end());
    }
    std::unordered_map<int, int> c = g->out_cnt;
    for (int j = 0; j < R; j++) {
      if (rows) c[(*rows)[j]]++;
      for (const auto& [t, n] : c) { tok.push_back(t); cnt.push_back((float)n); }
      if (p.repetition_penalty != 1.f)
        for (int t : g->prompt_uniq)
          if (!c.count(t)) { tok.push_back(t); cnt.push_back(0.f); }
      prm.insert(prm.end(), {p.presence_penalty, p.frequency_penalty, p.repetition_penalty});
      off.push_back((int)tok.size());
    }
  }
  VE_CHECK(m_.penalize_logits((int)off.size() - 1, prm.data(), off.data(), tok.data(), cnt.data()),
           "penalties: this model cannot penalize logits");
}

void Generator::queue_logprobs(const std::vector<LpSeg>& segs, int R, const int* picks) {
  int top = -1;
  for (const LpSeg& sg : segs) top = std::max(top, sg.g->p.logprobs);
  if (top < 0) return;
  top = std::min(top, 20);
  std::vector<float> lp(R), tlp((size_t)R * std::max(top, 1));
  std::vector<int> ids((size_t)R * std::max(top, 1));
  VE_CHECK(m_.row_logprobs(R, picks, top, lp.data(), ids.data(), tlp.data()), "logprobs: this model cannot compute them");
  for (const LpSeg& sg : segs) {
    const int k = sg.g->p.logprobs;
    if (k < 0) continue;
    for (int r = sg.first; r < sg.first + sg.n; r++) {
      LpEntry e;
      e.lp = lp[r];
      for (int j = 0; j < std::min(k, top); j++) {
        if (ids[(size_t)r * top + j] < 0) break;
        e.ids.push_back(ids[(size_t)r * top + j]);
        e.lps.push_back(tlp[(size_t)r * top + j]);
      }
      sg.g->lpq.push_back(std::move(e));
    }
  }
}

// ---- prefix cache ----
namespace {
size_t common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
  size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) n++;
  return n;
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr char TOK_MAGIC[8] = {'V', 'E', 'P', 'C', 'T', 'O', 'K', '1'};   // a disk entry's key file
int snap_min() {   // a branch snapshot lies more than this past what the prompt restores
  static const int n = [] { const char* e = std::getenv("VE_SNAP_MIN"); return e ? std::atoi(e) : 8192; }();
  return n;
}
}  // namespace

double rebuild_s(int a, int b) {
  auto t = [](double n) { return 5.87e-4 * n + 5.2e-10 * n * n; };
  return b > a ? t(b) - t(a) : 0.0;
}
double disk_s(int a, int b) { return b > a ? (b - a) * 1.0e-6 : 0.0; }
double recency_w(double idle_s) { return 1.0 / (1.0 + std::max(0.0, idle_s) / 900.0); }

double Generator::slot_loss(int slot, const std::vector<int>& key) const {
  if (pool_ || snaps_.empty() || slot < 0 || slot >= (int)resident_.size() || resident_[slot].empty()) return 0.0;
  const std::vector<int>& res = resident_[slot];
  const int R = std::min((int)res.size(), std::max(0, m_.kv_resident(slot)));
  const int common = std::min((int)common_prefix(res, key), R);
  int lost = 0;   // the longest prefix the slot could restore that this prompt would not
  for (const Snap& s : snaps_)
    if (s.slot == slot && s.n > common && s.n <= R) lost = std::max(lost, s.n);
  if (m_.replay_rows() > 0 && (R & ~1) > common) lost = std::max(lost, R & ~1);
  if (lost <= 0) return 0.0;
  bool on_disk = false;
  for (const auto& e : disk_)
    on_disk = on_disk || ((int)e.key.size() >= lost && std::equal(res.begin(), res.begin() + lost, e.key.begin()));
  return (on_disk ? disk_s(common, lost) : rebuild_s(common, lost)) * recency_w(now_s() - slot_used_s_[slot]);
}

int Generator::prefix_best(int slot, const std::vector<int>& prompt) const {
  if (snaps_.empty() || slot < 0 || slot >= (int)resident_.size()) return -1;
  const int L = std::min((int)common_prefix(resident_[slot], prompt), m_.kv_resident(slot));   // pages may be gone
  int best = -1;
  for (int id = 0; id < (int)snaps_.size(); id++) {
    const Snap& s = snaps_[id];
    if (s.slot == slot && s.n <= L && (best < 0 || s.n > snaps_[best].n)) best = id;
  }
  return best;
}

int Generator::prefix_hit(int slot, const std::vector<int>& prompt) const {
  if (pool_) return 0;   // every slot restores alike
  const int id = prefix_best(slot, prompt);
  const int got = id < 0 ? 0 : snaps_[id].n, W = m_.replay_rows();
  if (W > 0 && slot >= 0 && slot < (int)resident_.size()) {   // what prefix_replay would restore there
    const int P = (int)std::min(common_prefix(resident_[slot], prompt), (size_t)std::max(0, m_.kv_resident(slot))) & ~1;
    if (P - W > 0 && P - got > W) return P;
  }
  return got;
}

void Generator::prefix_clear() {
  for (auto& s : snaps_) s = Snap{};
  for (auto& r : resident_) r.clear();
  if (pool_) {   // after a model error: nothing cached is trusted
    if (writing_ >= 0) {
      m_.persist_wait();
      pool_disk_done(false);
    }
    m_.seq_clear();
    seqs_.clear();
  }
}

// restore the longest snapshot that prefixes the prompt; positions past the common prefix will be overwritten, so
// the slot's snapshots beyond it are dropped
void Generator::prefix_begin(GenState& g) {
  if (snaps_.empty()) return;
  slot_use_[g.slot] = ++snap_clock_;
  slot_used_s_[g.slot] = now_s();
  if (pool_) { pool_begin(g); return; }
  const int id = prefix_best(g.slot, g.key());
  std::vector<int>& res = resident_[g.slot];
  const size_t held = res.size(), common = common_prefix(res, g.key());
  // a long prompt that restores less than all but its last 4096 tokens from a slot that held another prompt: where
  // the two part and which snapshots the slot had (no content), to tell a client that rewrites earlier messages from a
  // slot taken over by another conversation
  const int got = id < 0 ? 0 : snaps_[id].n;
  if (held > 0 && g.key().size() > (size_t)got + 4096) {
    std::string at;
    for (const Snap& s : snaps_)
      if (s.slot == g.slot) at += " " + std::to_string(s.n);
    std::fprintf(stderr, "[prefix] slot %d: prompt %zu, the slot held %zu, common %zu, restores %d; snapshots at%s\n",
                 g.slot, g.key().size(), held, common, got, at.empty() ? " none" : at.c_str());
  }
  // the disk: an entry that restores more than this slot can (its snapshot or a replay) by DISK_GAIN tokens; the
  // slot's longest snapshot that this request drops goes to disk first
  int de = -1;
  if (!disk_dir_.empty()) {
    de = disk_best(g.key(), g.slot);
    const int W = m_.replay_rows();
    const int P = (int)std::min(common, (size_t)std::max(0, m_.kv_resident(g.slot))) & ~1;
    const int here = W > 0 && !g.mtp && P - W > 0 && P - got > W ? P : got;
    if (de >= 0 && (int)disk_[de].key.size() < here + DISK_GAIN) de = -1;
    disk_spill(g.slot, de >= 0 ? 0 : std::min(common, (size_t)std::max(0, m_.kv_resident(g.slot))));
  }
  if (de >= 0 && disk_load(g, de)) return;
  res.resize(std::min(common, (size_t)std::max(0, m_.kv_resident(g.slot))));
  for (auto& s : snaps_)
    if (s.slot == g.slot && s.n > (int)res.size()) s = Snap{};
  if (prefix_replay(g, got)) return;
  if (id < 0) return;
  const int n = snaps_[id].n;
  m_.snap_restore(id, n - 1);
  snaps_[id].used = ++snap_clock_;
  g.restored = n;
  g.prefill_i = n;
  g.st.cached_tokens = n;
  g.snapped = n == g.p.snap_at;   // that snapshot exists already
}

// where the prompt parts from a prompt cached on disk or in a slot (one that it does not wholly extend: those restore
// as a prefix). Context-folding agent clients send each new turn of a 289K session with the same history and a rewritten tail; with
// snapshots only at prompt ends, a turn after another conversation had taken the slot re-prefilled all of it
void Generator::prefix_branch(GenState& g) {
  if (pool_ || snaps_.empty()) return;
  const std::vector<int>& key = g.key();
  size_t far = 0;
  for (const auto& e : disk_)
    if (const size_t c = common_prefix(e.key, key); c < e.key.size()) far = std::max(far, c);
  for (const auto& r : resident_)
    if (const size_t c = common_prefix(r, key); c < r.size()) far = std::max(far, c);
  const int P = (int)far & ~1;
  if (P - g.restored <= snap_min() || P >= (int)g.prompt.size() || P == g.p.snap_at || P > m_.slot_cap(g.slot)) return;
  for (const auto& im : g.p.images)
    if (im.pos < P && im.pos + im.n > P) return;
  g.snap_branch = P;
}

// ---- pool mode: the cache belongs to the KV pool ----
Generator::Seq* Generator::seq_find(int id) {
  for (auto& s : seqs_) if (s.id == id) return &s;
  return nullptr;
}

int Generator::seq_top(int id) const {
  int top = 0;
  for (const Snap& x : snaps_) if (x.seq == id) top = std::max(top, x.n);
  return top;
}

// the sequence's positions past n are gone; a disk entry it was writing to that held more of them is no longer its
// (another branch would be appended there): it starts a new one
void Generator::seq_trim(Seq& s, int n) {
  if ((int)s.key.size() > n) s.key.resize(n);
  if (s.disk >= 0 && s.disk_n > n) { s.disk = -1; s.disk_n = 0; }
}

void Generator::seq_drop_snaps(int id, int above) {
  for (auto& x : snaps_) if (x.seq == id && x.n > above) x = Snap{};
}

void Generator::seq_erase(int id) {
  seq_drop_snaps(id, 0);
  for (size_t i = 0; i < seqs_.size(); i++)
    if (seqs_[i].id == id) { seqs_.erase(seqs_.begin() + i); break; }
}

void Generator::seq_sync() {
  for (const auto& [id, n] : m_.seq_evicted()) {
    Seq* s = seq_find(id);
    if (!s) continue;
    if (n <= 0) { seq_erase(id); continue; }
    seq_drop_snaps(id, n);
    seq_trim(*s, n);
  }
}

// the eviction order: per parked sequence its steps down from the top (cut to the next lower snapshot, ..., drop),
// each worth what losing those positions costs per position (rebuild_s, or disk_s for positions a disk entry holds,
// weighted by recency_w); merged cheapest first, a sequence's tail always before its head
void Generator::seq_send_order() {
  const double now = now_s();
  struct Cur { int id; std::vector<int> pts; double w; int disk_n; };
  std::vector<Cur> cur;
  for (const Seq& s : seqs_) {
    if (s.slot >= 0) continue;
    Cur c{s.id, {0}, recency_w(now - s.used_s), s.disk_n};
    for (const Snap& x : snaps_) if (x.seq == s.id) c.pts.push_back(x.n);
    std::sort(c.pts.begin(), c.pts.end());
    c.pts.erase(std::unique(c.pts.begin(), c.pts.end()), c.pts.end());
    if (c.pts.size() > 1) cur.push_back(std::move(c));
  }
  std::vector<std::pair<int, int>> order;
  for (;;) {
    int best = -1;
    double bv = 0;
    for (int i = 0; i < (int)cur.size(); i++) {
      const auto& p = cur[i].pts;
      if (p.size() < 2) continue;
      const int a = p[p.size() - 2], b = p.back();
      const double v = (cur[i].disk_n >= b ? disk_s(a, b) : rebuild_s(a, b)) * cur[i].w / std::max(1, b - a);
      if (best < 0 || v < bv) { best = i; bv = v; }
    }
    if (best < 0) break;
    cur[best].pts.pop_back();
    order.push_back({cur[best].id, cur[best].pts.back()});
  }
  m_.seq_order(order);
}

void Generator::pool_begin(GenState& g) {
  seq_sync();
  const std::vector<int>& key = g.key();
  int best = -1, far = 0;   // the longest snapshot of any sequence that prefixes the prompt; the furthest common prefix
  auto search = [&] {
    best = -1;
    far = 0;
    for (const Seq& s : seqs_) {
      const int L = (int)common_prefix(s.key, key);
      far = std::max(far, L);
      for (int i = 0; i < (int)snaps_.size(); i++)
        if (snaps_[i].seq == s.id && snaps_[i].n <= L && (best < 0 || snaps_[i].n > snaps_[best].n)) best = i;
    }
  };
  search();
  int got = 0;
  // a disk entry that restores DISK_GAIN more than memory: read into the empty slot as a new sequence
  if (!disk_dir_.empty()) {
    const int de = disk_best(key, g.slot);
    if (de >= 0 && (int)disk_[de].key.size() >= (best >= 0 ? snaps_[best].n : 0) + DISK_GAIN) {
      const auto t = std::chrono::steady_clock::now();
      const int n = (int)disk_[de].key.size(), entry = disk_[de].id;
      m_.seq_map(-1, 0, false);
      if (m_.persist_load(entry, std::vector<int>(g.prompt.begin(), g.prompt.begin() + n))) {
        seq_sync();
        g.seq = seq_next_++;
        for (Seq& o : seqs_) if (o.disk == entry) { o.disk = -1; o.disk_n = 0; }
        seqs_.push_back({g.seq, std::vector<int>(key.begin(), key.begin() + n), g.slot, now_s(), entry, n});
        pool_save(g, n);   // its snapshot in memory (a retry restores from there)
        disk_[de].used = (unsigned long long)std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch()).count();
        std::error_code ec;
        std::filesystem::last_write_time(disk_dir_ + "/" + std::to_string(entry) + ".tok",
                                         std::filesystem::file_time_type::clock::now(), ec);
        g.restored = n;
        g.prefill_i = n;
        g.st.cached_tokens = n;
        g.snapped = n == g.p.snap_at;
        std::fprintf(stderr, "[prefix] slot %d: %d positions from disk (entry %d) for a prompt of %zu, %.2f s\n", g.slot, n,
                     entry, key.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        seq_send_order();
        return;
      }
      std::fprintf(stderr, "[prefix] slot %d: disk entry %d (%d positions) did not load; dropped\n", g.slot, entry, n);
      disk_drop(de);
      seq_sync();
      search();   // the load may have evicted what memory held
    }
  }
  if (best >= 0) {
    got = snaps_[best].n;
    const int src = snaps_[best].seq;
    Seq* s = seq_find(src);
    // a parked sequence with nothing past this point is handed over (a conversation's next turn); otherwise shared
    const bool move = s->slot < 0 && seq_top(src) == got && src != writing_;
    m_.seq_map(src, got, move, s->slot);   // a running sequence: from its slot's pages
    m_.snap_restore(best, got - 1);
    snaps_[best].used = ++snap_clock_;
    if (move) {
      s->slot = g.slot;
      seq_trim(*s, got);
      s->used_s = now_s();
      g.seq = src;
    }
    g.restored = got;
    g.prefill_i = got;
    g.st.cached_tokens = got;
    g.snapped = got == g.p.snap_at;
  } else {
    m_.seq_map(-1, 0, false);   // the slot starts empty
  }
  seq_sync();   // a copied page may have taken an eviction step
  if (g.seq < 0) {
    g.seq = seq_next_++;
    seqs_.push_back({g.seq, std::vector<int>(key.begin(), key.begin() + got), g.slot, now_s()});
  }
  const int P = far & ~1;
  if (P - got > snap_min() && P < (int)key.size() && P != g.p.snap_at) {
    bool in_img = false;
    for (const auto& im : g.p.images) in_img = in_img || (im.pos < P && im.pos + im.n > P);
    if (!in_img) g.snap_branch = P;
  }
  if (got > 0 || g.snap_branch > 0)
    std::fprintf(stderr, "[prefix] slot %d: prompt %zu, restores %d%s; branch snapshot at %d\n", g.slot, key.size(), got,
                 best >= 0 ? (seq_find(g.seq) && g.seq == snaps_[best].seq ? " (handed over)" : " (shared)") : "",
                 g.snap_branch);
  seq_send_order();
}

void Generator::pool_save(GenState& g, int n) {
  Seq* r = seq_find(g.seq);
  if (!r) return;
  r->key.assign(g.key().begin(), g.key().begin() + n);
  r->used_s = now_s();
  if (g.restored == n) return;   // the restored snapshot covers it
  // a free snapshot, else the least valuable one: what losing it costs (rebuild_s or disk_s of the positions back to
  // the sequence's next lower snapshot, weighted by recency_w; an inner one only matters to a prompt that parts
  // between it and the next: a quarter); never one of another running sequence, nor this one's top (its pages end
  // there). This sequence's own inner ones may go: a long agent session filled every snapshot with its own turns and,
  // running, could drop none, so no new one was saved and each turn re-prefilled everything since the last one
  // (2026-11-15, omp on GLM: from the 24th turn on, up to 4.7k tokens a turn at 175k)
  const double now = now_s();
  int id = -1;
  double bv = 0;
  for (int i = 0; i < (int)snaps_.size() && id < 0; i++)
    if (snaps_[i].seq < 0 || !seq_find(snaps_[i].seq)) id = i;
  if (id < 0) {
    for (int i = 0; i < (int)snaps_.size(); i++) {
      const Snap& x = snaps_[i];
      const Seq* s = seq_find(x.seq);
      if ((s->slot >= 0 && x.seq != g.seq) || x.seq == writing_) continue;
      int lower = 0;
      bool top = true;
      for (const Snap& y : snaps_)
        if (y.seq == x.seq) {
          if (y.n < x.n) lower = std::max(lower, y.n);
          if (y.n > x.n) top = false;
        }
      if (top && x.seq == g.seq) continue;
      const double v = (s->disk_n >= x.n ? disk_s(lower, x.n) : rebuild_s(lower, x.n)) * recency_w(now - s->used_s) *
                       (top ? 1.0 : 0.25);
      if (id < 0 || v < bv) { id = i; bv = v; }
    }
    if (id < 0) return;   // every snapshot belongs to another running sequence or is this one's top
    const int victim = snaps_[id].seq;
    if (seq_top(victim) == snaps_[id].n) {   // its top: the positions past the next lower snapshot are of no use
      int lower = 0;
      for (const Snap& y : snaps_) if (y.seq == victim && y.n < snaps_[id].n) lower = std::max(lower, y.n);
      snaps_[id] = Snap{};
      m_.seq_cut(victim, lower);
      if (lower == 0) seq_erase(victim);
      else if (Seq* s = seq_find(victim)) seq_trim(*s, lower);
    }
  }
  m_.snap_save(id);
  snaps_[id] = {g.slot, n, ++snap_clock_, g.seq};
}

void Generator::pool_finish(GenState& g) {
  Seq* r = seq_find(g.seq);
  const int top = r ? seq_top(g.seq) : 0;
  use_slot(g.slot);
  m_.seq_park(g.seq, top);   // the pages past its last snapshot are of no use (no restore point there)
  if (top == 0) seq_erase(g.seq);
  else {
    r->slot = -1;
    seq_trim(*r, top);
    r->used_s = now_s();
  }
  seq_send_order();
}

bool Generator::wants_tick() const {
  if (!pool_ || disk_dir_.empty()) return false;
  if (writing_ >= 0) return true;
  for (const Seq& s : seqs_) {
    const int top = seq_top(s.id);
    if (s.slot < 0 && top >= disk_min_ && s.disk_n < top) return true;
  }
  return false;
}

void Generator::prefix_tick() {
  if (!pool_ || disk_dir_.empty()) return;
  if (writing_ >= 0) {
    if (!m_.persist_busy()) pool_disk_done(m_.persist_wait());
    return;
  }
  const double now = now_s();
  for (Seq& s : seqs_) {
    const int top = seq_top(s.id);
    if (s.slot >= 0 || top < disk_min_ || s.disk_n >= top || now - s.used_s < disk_idle_s_) continue;
    pool_write(s, true);
    return;
  }
}

bool Generator::pool_write(Seq& s, bool async) {
  const int top = seq_top(s.id);
  int snap = -1;
  for (int i = 0; i < (int)snaps_.size(); i++)
    if (snaps_[i].seq == s.id && snaps_[i].n == top) snap = i;
  if (snap < 0 || (int)s.key.size() < top) return false;
  writing_ = s.id;
  writing_entry_ = s.disk >= 0 ? s.disk : disk_next_++;
  writing_n_ = top;
  writing_key_.assign(s.key.begin(), s.key.begin() + top);
  writing_t0_ = now_s();
  const int from = s.disk >= 0 ? s.disk_n : 0;
  const bool ok = m_.persist_seq(s.id, snap, writing_entry_, from, top, async);
  if (!async || !ok) pool_disk_done(ok);
  return ok;
}

// a write ended: the entry's key file and index (failed: the entry is dropped, the sequence is tried again after
// another idle period)
void Generator::pool_disk_done(bool ok) {
  const int id = writing_, entry = writing_entry_, n = writing_n_;
  writing_ = -1;
  Seq* s = seq_find(id);
  int e = -1;
  for (int i = 0; i < (int)disk_.size(); i++) if (disk_[i].id == entry) e = i;
  if (!ok) {
    std::fprintf(stderr, "[prefix] writing %d positions to disk entry %d failed; dropped\n", n, entry);
    if (e >= 0) disk_drop(e);
    else m_.persist_drop(entry);
    if (s) { s->disk = -1; s->disk_n = 0; s->used_s = now_s(); }
    return;
  }
  const std::string tok = disk_dir_ + "/" + std::to_string(entry) + ".tok";
  {
    std::ofstream f(tok + ".tmp", std::ios::binary);
    f.write(TOK_MAGIC, 8);
    f.write(reinterpret_cast<const char*>(&n), 4);
    f.write(reinterpret_cast<const char*>(writing_key_.data()), (std::streamsize)n * 4);
  }
  std::error_code ec;
  std::filesystem::rename(tok + ".tmp", tok, ec);
  size_t bytes = (size_t)n * 4;
  for (const char* x : {".r0", ".p0"})
    if (std::filesystem::exists(disk_dir_ + "/" + std::to_string(entry) + x, ec))
      bytes += (size_t)std::filesystem::file_size(disk_dir_ + "/" + std::to_string(entry) + x, ec);
  if (e < 0) { disk_.push_back(DiskEnt{}); e = (int)disk_.size() - 1; }
  disk_[e].id = entry;
  disk_[e].key = std::move(writing_key_);
  disk_[e].bytes = bytes;
  disk_[e].used = (unsigned long long)std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
  for (Seq& o : seqs_)   // an entry belongs to one sequence
    if (o.disk == entry && o.id != id) { o.disk = -1; o.disk_n = 0; }
  if (s) { s->disk = entry; s->disk_n = n; }
  std::fprintf(stderr, "[prefix] %d positions on disk (entry %d, %.0f MB), %.2f s\n", n, entry, bytes / 1e6,
               now_s() - writing_t0_);
  disk_cap(entry);
  seq_send_order();
}

// ---- prefix cache on disk ----

void Generator::disk_init() {
  disk_dir_ = m_.persist_dir();
  if (disk_dir_.empty()) return;
  const char* gb = std::getenv("VE_PREFIX_DISK_GB");
  const char* mn = std::getenv("VE_PREFIX_DISK_MIN");
  disk_cap_ = (size_t)((gb ? std::atof(gb) : 64.0) * 1e9);
  disk_min_ = mn ? std::atoi(mn) : 16384;
  if (const char* e = std::getenv("VE_PREFIX_DISK_IDLE")) disk_idle_s_ = std::atof(e);
  if (const char* e = std::getenv("VE_PREFIX_DISK_STEP")) disk_step_ = std::atoi(e);
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const auto& de : fs::directory_iterator(disk_dir_, ec)) {
    const std::string name = de.path().filename().string();
    if (de.path().extension() != ".tok") continue;
    const int id = std::atoi(name.c_str());
    disk_next_ = std::max(disk_next_, id + 1);
    std::ifstream f(de.path(), std::ios::binary);
    char mg[8] = {};
    int n = 0;
    f.read(mg, 8);
    f.read(reinterpret_cast<char*>(&n), 4);
    DiskEnt e;
    e.id = id;
    if (f && !std::memcmp(mg, TOK_MAGIC, 8) && n > 0) {
      e.key.resize(n);
      f.read(reinterpret_cast<char*>(e.key.data()), (std::streamsize)n * 4);
    }
    const fs::path state = fs::path(disk_dir_) / (std::to_string(id) + ".r0");
    if (!f || e.key.empty() || !fs::exists(state, ec)) {   // half written or its state gone: dropped
      fs::remove(de.path(), ec);
      continue;
    }
    e.bytes = (size_t)fs::file_size(state, ec) + e.key.size() * 4;
    if (const fs::path pg = fs::path(disk_dir_) / (std::to_string(id) + ".p0"); fs::exists(pg, ec))
      e.bytes += (size_t)fs::file_size(pg, ec);   // pool mode: the pages beside the snapshot
    // the system clock's seconds, as every later use: libstdc++'s file clock counts from another epoch (2174), which
    // made every entry found here look newer than any written after -- the cap then evicted this run's entries first
    const auto ft = fs::last_write_time(de.path(), ec);
    e.used = (unsigned long long)std::chrono::duration_cast<std::chrono::seconds>(
                 (std::chrono::system_clock::now() + std::chrono::duration_cast<std::chrono::system_clock::duration>(
                                                         ft - fs::file_time_type::clock::now())).time_since_epoch()).count();
    disk_.push_back(std::move(e));
  }
  size_t tot = 0;
  for (const auto& e : disk_) tot += e.bytes;
  std::fprintf(stderr, "[prefix] disk %s: %zu entries, %.2f GB (cap %.0f GB, from %d tokens)\n", disk_dir_.c_str(),
               disk_.size(), tot / 1e9, disk_cap_ / 1e9, disk_min_);
}

int Generator::disk_best(const std::vector<int>& key, int slot) const {
  int best = -1;
  for (int i = 0; i < (int)disk_.size(); i++) {
    const auto& k = disk_[i].key;
    if (k.size() > key.size() || (int)k.size() > m_.slot_cap(slot) || (best >= 0 && k.size() <= disk_[best].key.size()))
      continue;
    if (std::equal(k.begin(), k.end(), key.begin())) best = i;
  }
  return best;
}

void Generator::disk_drop(int e) {
  for (Seq& s : seqs_)
    if (s.disk == disk_[e].id) { s.disk = -1; s.disk_n = 0; }
  m_.persist_drop(disk_[e].id);
  std::error_code ec;
  std::filesystem::remove(disk_dir_ + "/" + std::to_string(disk_[e].id) + ".tok", ec);
  disk_.erase(disk_.begin() + e);
}

void Generator::disk_spill(int slot, size_t keep) {
  if (disk_dir_.empty() || slot < 0 || slot >= (int)resident_.size()) return;
  int id = -1;
  for (int i = 0; i < (int)snaps_.size(); i++) {
    const Snap& s = snaps_[i];
    if (s.slot == slot && s.n > (int)keep && s.n >= disk_min_ && s.n <= (int)resident_[slot].size() &&
        (id < 0 || s.n > snaps_[id].n))
      id = i;
  }
  if (id < 0) return;
  const int n = snaps_[id].n;
  const std::vector<int>& res = resident_[slot];
  for (const auto& e : disk_)
    if ((int)e.key.size() == n && std::equal(e.key.begin(), e.key.end(), res.begin())) return;   // there already
  disk_write(slot, id);
}

void Generator::disk_write(int slot, int id) {
  const int n = snaps_[id].n;
  const std::vector<int>& res = resident_[slot];
  const auto t = std::chrono::steady_clock::now();
  if (m_.slot() != slot) use_slot(slot);
  const int entry = disk_next_++;
  if (!m_.persist_save(id, entry)) {
    m_.persist_drop(entry);
    std::fprintf(stderr, "[prefix] slot %d: writing %d positions to disk failed\n", slot, n);
    return;
  }
  DiskEnt e;
  e.id = entry;
  e.key.assign(res.begin(), res.begin() + n);
  const std::string tok = disk_dir_ + "/" + std::to_string(entry) + ".tok";
  {
    std::ofstream f(tok + ".tmp", std::ios::binary);
    f.write(TOK_MAGIC, 8);
    f.write(reinterpret_cast<const char*>(&n), 4);
    f.write(reinterpret_cast<const char*>(e.key.data()), (std::streamsize)n * 4);
    if (!f) { m_.persist_drop(entry); return; }
  }
  std::error_code ec;
  std::filesystem::rename(tok + ".tmp", tok, ec);
  e.bytes = (size_t)std::filesystem::file_size(disk_dir_ + "/" + std::to_string(entry) + ".r0", ec) + (size_t)n * 4;
  e.used = (unsigned long long)std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
  disk_.push_back(std::move(e));
  disk_cap(entry);
  std::fprintf(stderr, "[prefix] slot %d: %d positions to disk (entry %d, %.0f MB), %.2f s\n", slot, n, entry,
               disk_.back().bytes / 1e6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
}

void Generator::disk_branch(const GenState& g) {
  const int n = g.snap_branch;
  if (disk_dir_.empty() || n < disk_min_ || n > (int)resident_[g.slot].size()) return;
  const std::vector<int>& res = resident_[g.slot];
  int id = -1;
  for (int i = 0; i < (int)snaps_.size(); i++)
    if (snaps_[i].slot == g.slot && snaps_[i].n == n) id = i;
  if (id < 0) return;   // evicted by the request's later snapshots
  for (const auto& e : disk_)
    if ((int)e.key.size() <= n && (int)e.key.size() > n - std::max(1, disk_step_) &&
        std::equal(e.key.begin(), e.key.end(), res.begin()))
      return;
  disk_write(g.slot, id);
}

void Generator::disk_checkpoint(int slot) {
  if (disk_dir_.empty() || disk_step_ <= 0 || slot < 0 || slot >= (int)resident_.size()) return;
  const std::vector<int>& res = resident_[slot];
  int n = 0;
  for (const Snap& s : snaps_)
    if (s.slot == slot && s.n <= (int)res.size()) n = std::max(n, s.n);
  if (n < disk_min_) return;
  int have = 0;   // the longest entry that prefixes the snapshot
  for (const auto& e : disk_)
    if ((int)e.key.size() > have && (int)e.key.size() <= n && std::equal(e.key.begin(), e.key.end(), res.begin()))
      have = (int)e.key.size();
  if (n - have < disk_step_) return;
  const int next = disk_next_;
  disk_spill(slot, have);
  const int id = disk_next_ - 1;   // the new entry (disk_cap may have dropped others)
  int k = -1;
  for (int i = 0; disk_next_ != next && i < (int)disk_.size(); i++) if (disk_[i].id == id) k = i;
  if (k < 0) return;   // not written
  disk_[k].ckpt = true;
  for (int i = (int)disk_.size() - 1; i >= 0; i--)
    if (disk_[i].ckpt && disk_[i].id != id && (int)disk_[i].key.size() < n &&
        std::equal(disk_[i].key.begin(), disk_[i].key.end(), res.begin()))
      disk_drop(i);
}

bool Generator::disk_load(GenState& g, int e) {
  const auto t = std::chrono::steady_clock::now();
  const int n = (int)disk_[e].key.size();
  for (auto& s : snaps_)   // the slot's state is replaced
    if (s.slot == g.slot) s = Snap{};
  resident_[g.slot].clear();
  if (!m_.persist_load(disk_[e].id, std::vector<int>(g.prompt.begin(), g.prompt.begin() + n))) {
    std::fprintf(stderr, "[prefix] slot %d: disk entry %d (%d positions) did not load; dropped\n", g.slot, disk_[e].id, n);
    disk_drop(e);
    return false;
  }
  disk_[e].used = (unsigned long long)std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
  std::error_code ec;
  std::filesystem::last_write_time(disk_dir_ + "/" + std::to_string(disk_[e].id) + ".tok",
                                   std::filesystem::file_time_type::clock::now(), ec);
  prefix_save(g, n);   // the slot's own snapshot of it (a retry restores from memory)
  g.restored = n;
  g.prefill_i = n;
  g.st.cached_tokens = n;
  g.snapped = n == g.p.snap_at;
  std::fprintf(stderr, "[prefix] slot %d: %d positions from disk (entry %d) for a prompt of %zu, %.2f s\n", g.slot, n,
               disk_[e].id, g.prompt.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
  return true;
}

void Generator::disk_cap(int keep) {
  size_t tot = 0;
  for (const auto& x : disk_) tot += x.bytes;
  while (tot > disk_cap_ && disk_.size() > 1) {   // least recently used out (never `keep`)
    int lru = -1;
    for (int i = 0; i < (int)disk_.size(); i++)
      if (disk_[i].id != keep && (lru < 0 || disk_[i].used < disk_[lru].used)) lru = i;
    if (lru < 0) break;
    tot -= disk_[lru].bytes;
    disk_drop(lru);
  }
}

void Generator::prefix_flush() {
  if (disk_dir_.empty()) return;
  if (pool_) {
    if (writing_ >= 0) pool_disk_done(m_.persist_wait());
    for (size_t i = 0; i < seqs_.size(); i++) {
      const int top = seq_top(seqs_[i].id);
      if (seqs_[i].slot < 0 && top >= disk_min_ && seqs_[i].disk_n < top) pool_write(seqs_[i], false);
    }
    return;
  }
  for (int s = 0; s < (int)resident_.size(); s++) disk_spill(s, 0);
}

// no snapshot close below the common prefix P with the slot's resident tokens (a client that edited or dropped an
// earlier part of the conversation, further back than the slot's snapshots reach): instead of prefilling everything
// after the best snapshot, replay the Model::replay_rows() positions before P (the model rebuilds the state there that
// is not position-indexed; its position-indexed caches of [0, P) are resident) and resume at P. P is even (a ratio-2
// compressor has no pending group there); the replay pays off when the snapshot is more than that far below P
bool Generator::prefix_replay(GenState& g, int got) {
  const int W = m_.replay_rows();
  const int P = (int)resident_[g.slot].size() & ~1;
  if (W <= 0 || g.mtp || P - W <= 0 || P - got <= W || P > (int)g.prompt.size()) return false;
  for (const auto& im : g.p.images)
    if (im.pos < P && im.pos + im.n > P) return false;   // the resumed prefill would start inside an image
  const auto t = std::chrono::steady_clock::now();
  const int a = P - W, nch = (W + m_.max_rows() - 1) / m_.max_rows();
  m_.rewind(a);
  for (int k = 0, i = a; k < nch; k++) {   // equal chunks (all > MAX_R: image rows take prefill steps)
    const int n = (P - i) / (nch - k);
    stage_chunk_images(g, i, n);
    m_.prefill_ends({P, Model::REPLAY});
    m_.step(std::vector<int>(g.prompt.begin() + i, g.prompt.begin() + i + n), i);
    if (g.dflash) m_.block_absorb(-1);
    i += n;
  }
  prefix_save(g, P);   // a retry of this prompt restores here
  g.restored = P;
  g.prefill_i = P;
  g.st.cached_tokens = P;
  g.snap_branch = P;   // to disk at release: the next prompt may part here again after the slot is gone
  std::fprintf(stderr, "[prefix] slot %d: replayed %d positions to resume at %d of %zu (best snapshot %d), %.2f s\n", g.slot, W,
               P, g.prompt.size(), got, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
  return true;
}

void Generator::stage_chunk_images(const GenState& g, size_t i, size_t n) {
  std::vector<int> rows;
  std::vector<uint16_t> emb;
  const size_t dim = m_.image_dim();
  for (const auto& im : g.p.images) {
    const size_t a = std::max(i, (size_t)im.pos), b = std::min(i + n, (size_t)(im.pos + im.n));
    for (size_t r = a; r < b; r++) {
      rows.push_back((int)(r - i));
      emb.insert(emb.end(), im.emb->begin() + (r - im.pos) * dim, im.emb->begin() + (r - im.pos + 1) * dim);
    }
  }
  if (!rows.empty()) m_.stage_images(rows, emb.data());
}

// after the prompt's first n tokens (and their MTP pass; n: the prompt's end or its snap_at): snapshot the slot unless
// a restored snapshot already covers them
void Generator::prefix_save(GenState& g, int n) {
  if (snaps_.empty()) return;
  if (pool_) { pool_save(g, n); return; }
  resident_[g.slot].assign(g.key().begin(), g.key().begin() + n);
  if (g.restored == n) return;
  // a free snapshot; else, when this slot holds its share (snapshots / slots), its own least recently used; else the
  // least recently used of a slot over its share, else of any slot. A global LRU let a busy conversation evict the
  // others' snapshots: an agent session waiting on a long reply or a tool came back to a full re-prefill after ~8
  // requests of the other conversations (3 review sessions + main session: 13 of 150 requests, 30-96k tokens each)
  const int share = std::max(1, (int)snaps_.size() / std::max(1, (int)resident_.size()));
  std::vector<int> held(resident_.size(), 0);
  for (const Snap& s : snaps_)
    if (s.slot >= 0) held[s.slot]++;
  auto rank = [&](const Snap& s) {   // lower: evicted first
    if (s.slot < 0) return 0;
    if (held[g.slot] >= share) return s.slot == g.slot ? 1 : 3;
    return held[s.slot] > share ? 2 : 3;
  };
  int id = 0;
  for (int i = 1; i < (int)snaps_.size(); i++) {
    const Snap& a = snaps_[i];
    const Snap& b = snaps_[id];
    if (rank(a) != rank(b) ? rank(a) < rank(b) : a.used < b.used) id = i;
  }
  if (snaps_[id].slot == g.slot) {
    // one of this slot's own: they all lie on its resident prompt, so keep them spread out (roughly geometric back
    // from the newest) instead of the most recent few. A client that edits a turn further back than the last few
    // snapshots (an agent's compaction, a stripped tool output) then re-prefills about as much as it changed, not the
    // whole conversation. Evicted: the one whose removal leaves the smallest gap relative to its distance from n
    std::vector<int> own;
    for (int i = 0; i < (int)snaps_.size(); i++)
      if (snaps_[i].slot == g.slot) own.push_back(i);
    std::sort(own.begin(), own.end(), [&](int x, int y) { return snaps_[x].n < snaps_[y].n; });
    double best = 1e30;
    for (size_t k = 0; k < own.size(); k++) {
      const int lo = k ? snaps_[own[k - 1]].n : 0;
      const int hi = k + 1 < own.size() ? snaps_[own[k + 1]].n : n;
      const double score = double(hi - lo) / double(std::max(1, n - snaps_[own[k]].n));
      if (score < best) { best = score; id = own[k]; }
    }
  }
  m_.snap_save(id);
  snaps_[id] = {g.slot, n, ++snap_clock_};
}

// one prompt chunk; after the last one the first token is picked. chunk_cap > 0 caps chunk size for interleaving.
void Generator::prefill_step(GenState& g, int chunk_cap) {
  use_slot(g.slot);
  const std::vector<int>& prompt = g.prompt;
  if (g.restored > 0 && g.prefill_i == (size_t)g.restored) {
    const int n = g.restored;
    if (n == (int)prompt.size()) {   // the whole prompt restored: the first token from the snapshot's logits row
      mask_last_row(g, 1);
      penalize({{&g, nullptr}}, 1);
      pick(1, g.p, pick_buf_);
      queue_logprobs({{&g, 0, 1}}, 1, pick_buf_);
      g.next = pick_buf_[0];
      if (g.con) g.con->observe(g.next);
      if (g.mtp) {
        const ops::RowSample rs = draw_rs(g);
        g.mtp_draft = m_.mtp_run({g.next}, n - 1, true, 0, g.coupled ? &rs : nullptr);
        g.mtp_conf = m_.mtp_conf();
        if (g.spec) spec_draft(g, n + 1);
      }
      prefill_done(g);
      return;
    }
    // the MTP entry of the snapshot's last position pairs its hidden row with this prompt's next token
    if (g.mtp) m_.mtp_run({prompt[n]}, n - 1, true, 0);
  }
  const size_t i = g.prefill_i;
  const size_t eff_cap = (chunk_cap > 0 && g.p.images.empty()) ? (size_t)std::min(m_.max_rows(), chunk_cap) : (size_t)m_.max_rows();
  size_t n = prefill_chunk(prompt.size() - i, eff_cap);
  n = (size_t)std::max(1, m_.prefill_fit((int)i, (int)n));   // a padded chunk stays inside the window (the cuts below only shorten it)
  auto has_img = [&](size_t a, size_t b) {
    for (const auto& im : g.p.images) if ((size_t)im.pos < b && (size_t)(im.pos + im.n) > a) return true;
    return false;
  };
  // a chunk ends at the snapshot point (not when that makes a short chunk of image rows: then the prompt's end), and
  // at the last image's start (the rows before it hold no image)
  const size_t sa = g.p.snap_at, si = g.snap_img, sb = g.snap_branch;
  if (!snaps_.empty() && si > i && si < i + n) n = si - i;
  if (!snaps_.empty() && sb > i && sb < i + n) n = sb - i;
  if (!snaps_.empty() && sa > i && sa < i + n && (sa - i > (size_t)Model::MAX_R || !has_img(i, sa))) n = sa - i;
  if (!g.p.images.empty()) {   // image rows go through prefill steps (> MAX_R rows): never leave a short tail with any
    const size_t rest = prompt.size() - i - n;
    if (rest > 0 && rest <= (size_t)Model::MAX_R && n > 2 * (size_t)Model::MAX_R && has_img(i + n, prompt.size())) n -= Model::MAX_R + 1;
    VE_CHECK(n > (size_t)Model::MAX_R || !has_img(i, i + n), "a %zu-row prompt chunk holds image rows", n);
    stage_chunk_images(g, i, n);
  }
  if (i + n < prompt.size() && g.p.images.empty()) {   // the next chunk (as the next call will cut it)
    const size_t ni = i + n;
    size_t n2 = prefill_chunk(prompt.size() - ni, eff_cap);
    if (!snaps_.empty() && si > ni && si < ni + n2) n2 = si - ni;
    if (!snaps_.empty() && sb > ni && sb < ni + n2) n2 = sb - ni;
    if (!snaps_.empty() && sa > ni && sa < ni + n2) n2 = sa - ni;
    m_.step_hint(std::vector<int>(prompt.begin() + ni, prompt.begin() + ni + n2), (int)ni);
  }
  {   // bounded prefill: the positions whose state this request keeps (its snapshot point, the prompt's end)
    std::vector<int> ends{(int)prompt.size()};
    if (!snaps_.empty() && sa > i) ends.push_back((int)sa);
    if (!snaps_.empty() && si > i) ends.push_back((int)si);
    if (!snaps_.empty() && sb > i) ends.push_back((int)sb);
    m_.prefill_ends(ends);
  }
  m_.step(std::vector<int>(prompt.begin() + i, prompt.begin() + i + n), (int)i);
  if (g.dflash) m_.block_absorb(-1);   // the chunk's tail (its last 2047+ rows) becomes drafter context
  const bool last = i + n == prompt.size();
  if (last) {
    const int rows = m_.logits_rows();
    mask_last_row(g, rows);
    penalize({{&g, nullptr}}, rows);
    pick(rows, g.p, pick_buf_);
    queue_logprobs({{&g, rows - 1, 1}}, rows, pick_buf_);
    g.next = pick_buf_[rows - 1];
    if (g.con) g.con->observe(g.next);
  }
  if (g.mtp) {   // MTP sees every prompt position: pairs (h_q, token_{q+1}); the last pair uses the picked token
    std::vector<int> nt(prompt.begin() + i + 1, prompt.begin() + i + n);
    nt.push_back(last ? g.next : prompt[i + n]);
    const ops::RowSample rs = draw_rs(g);
    g.mtp_draft = m_.mtp_run(nt, (int)i, true, 0, g.coupled && last ? &rs : nullptr);
    g.mtp_conf = m_.mtp_conf();
    if (g.spec && last) spec_draft(g, (int)prompt.size() + 1);
  }
  g.prefill_i += n;
  if (!last && si > 0 && g.prefill_i == si) prefix_save(g, (int)si);
  if (!last && sb > 0 && g.prefill_i == sb) prefix_save(g, (int)sb);
  if (!last && sa > 0 && g.prefill_i == sa) {
    prefix_save(g, (int)sa);
    g.snapped = true;
  }
  // between chunks the client is asked whether it still wants the reply (on_tokens with no tokens; false: it left), so
  // a long prompt it abandoned does not hold the GPU to its end
  if (!last && g.on_tokens && !g.on_tokens({})) {
    g.st.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g.t0).count();
    g.t1 = std::chrono::steady_clock::now();
    g.prefilled = true;
    finish(g);
    return;
  }
  if (last) {
    if (g.snapped && pool_) { if (Seq* r = seq_find(g.seq)) r->key = g.key(); }
    else if (g.snapped && !snaps_.empty()) resident_[g.slot] = g.key();   // the whole prompt's caches are in the slot
    else prefix_save(g, (int)prompt.size());
    prefill_done(g);
  }
}

void Generator::prefill_done(GenState& g) {
  g.prefill_i = g.prompt.size();
  g.prefilled = true;
  g.st.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g.t0).count();
  g.t1 = std::chrono::steady_clock::now();
  g.hist = g.prompt;
  g.pos = (int)g.prompt.size();
  if (g.p.max_new <= 0) { finish(g); return; }
  // stream the first token now (TTFT) instead of with the first decode round; commit() skips it later
  g.next_shown = g.stop_asked = false;
  if (!stops(g, g.next)) {
    g.next_shown = true;
    if (g.on_logprobs && !g.lpq.empty()) {
      g.on_logprobs({g.lpq.front()});
      g.lpq.pop_front();
    }
    if (!g.on_tokens({g.next})) g.stop_asked = true;
  }
}

void Generator::release(GenState& g) {
  if (pool_) { pool_finish(g); return; }
  if (!snaps_.empty()) disk_branch(g);   // first: the checkpoint counts from it
  disk_checkpoint(g.slot);
  if (m_.seq_pages()) {   // a pooled model without the prefix cache: the slot's pages go back to the pool
    use_slot(g.slot);
    m_.seq_park(0, 0);
  }
}

void Generator::finish(GenState& g) {
  g.done = true;
  if (!pool_ && !snaps_.empty() && resident_[g.slot].size() == g.prompt.size())   // the committed rows' caches are resident too
    resident_[g.slot].insert(resident_[g.slot].end(), g.rows_done.begin(), g.rows_done.end());
  g.st.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g.t1).count();
}

bool Generator::stops(const GenState& g, int t) const {
  return !g.p.ignore_eos && std::find(g.p.stop_ids.begin(), g.p.stop_ids.end(), t) != g.p.stop_ids.end();
}


// ---- speculative sampling helpers (host, double precision) ----
namespace {
constexpr int SPEC_K = 32;   // candidate list length (ops::SAMPLE_K): top-k is applied within it
enum : unsigned long long { RNG_DRAFT = 1, RNG_ACCEPT = 2, RNG_RESID = 3, RNG_BONUS = 4 };
double rng01(unsigned long long seed, long long pos, unsigned long long purpose) {
  unsigned long long z = seed ^ (0x9E3779B97F4A7C15ull * (unsigned long long)(pos + 1)) ^ (0xD1B54A32D192ED03ull * purpose);
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
// the request's sampling distribution over a candidate row (descending logits): temperature, top-k, min-p, top-p
// (the min-p / top-p rule of ops::merge_pick: min-p drops tokens with P(i) < min_p * P(0), then top-p keeps while cum < top_p)
std::vector<std::pair<int, double>> row_dist(const float* v, const int* id, int K, const GenParams& p) {
  const int kk = (p.top_k <= 0 || p.top_k > K) ? K : p.top_k;
  std::vector<double> e(kk);
  for (int i = 0; i < kk; i++) e[i] = v[i] > -INFINITY ? std::exp((v[i] - v[0]) / p.temperature) : 0.0;
  int n_keep = kk;
  if (p.min_p > 0.f) {
    for (int i = 1; i < kk; i++) { if (e[i] < p.min_p) { n_keep = i; break; } }
  }
  double z = 0;
  for (int i = 0; i < n_keep; i++) z += e[i];
  int keep = n_keep;
  double cum = 0;
  for (int i = 0; i < n_keep; i++) { if (cum >= p.top_p * z) { keep = i; break; } cum += e[i]; }
  if (keep < 1) keep = 1;
  double zk = 0;
  for (int i = 0; i < keep; i++) zk += e[i];
  std::vector<std::pair<int, double>> d;
  for (int i = 0; i < keep; i++) if (e[i] > 0) d.push_back({id[i], e[i] / zk});
  return d;
}
double prob_of(const std::vector<std::pair<int, double>>& d, int tok) {
  for (auto& x : d) if (x.first == tok) return x.second;
  return 0.0;
}
int sample_from(const std::vector<std::pair<int, double>>& d, double u) {
  double c = 0;
  for (auto& x : d) { c += x.second; if (u < c) return x.first; }
  return d.back().first;
}
}  // namespace

// replaces the greedy pending draft of the last MTP call by one sampled from the MTP head's distribution
void Generator::spec_draft(GenState& g, int pos) {
  std::vector<float> v; std::vector<int> id;
  m_.cand_mtp(SPEC_K, v, id);
  spec_draft_from(g, pos, v, id);
}

void Generator::spec_draft_from(GenState& g, int pos, const std::vector<float>& v, const std::vector<int>& id) {
  const auto q = row_dist(v.data(), id.data(), SPEC_K, g.p);
  g.q_vals.assign(v.begin(), v.end()); g.q_ids.assign(id.begin(), id.end());
  g.mtp_draft = sample_from(q, rng01(g.p.seed, pos, RNG_DRAFT));
  g.q_valid = true;
}

// one round of speculative sampling: MTP drafts sampled from q, one verify step, accept draft d with probability
// min(1, p(d)/q(d)); the first rejection samples the residual max(0, p - q); all accepted: a bonus token from p.
void Generator::decode_round_spec(GenState& g) {
  using clk = std::chrono::steady_clock;
  use_slot(g.slot);
  const GenParams& p = g.p;
  GenStats& st = g.st;
  DraftPlanner& pl = g.planner;
  const int pos = g.pos;
  const int room = p.max_new - st.new_tokens - 1;
  std::vector<int> rows = {g.next};
  std::vector<std::vector<std::pair<int, double>>> qd;
  if (room > 0) {
    const int cap = std::min({p.max_draft, m_.max_r() - 1, room});
    rows.push_back(g.mtp_draft);
    // the pending draft's proposal: the MTP distribution it was sampled from, or (after a batched round, whose
    // catch-up drafts greedily) a point mass on it -- both keep the acceptance rule exact
    if (g.q_valid) qd.push_back(row_dist(g.q_vals.data(), g.q_ids.data(), SPEC_K, p));
    else qd.push_back({{g.mtp_draft, 1.0}});
    // extend like the greedy chain: while the MTP head is confident (top-1 probability >= mtp_conf) and the expected
    // tokens per ms grow -- the confidence estimates the acceptance of a sampled draft conservatively
    double E = 1.0 + g.mtp_conf, P = g.mtp_conf;
    const auto tc = clk::now();
    for (int j = 2; j <= cap; j++) {
      std::vector<float> v; std::vector<int> id;
      m_.mtp_run_cands({rows.back()}, pos + j - 2, false, SPEC_K, v, id);
      st.chain_steps++;
      const double c = m_.mtp_conf();
      if (c < pl.mtp_conf) break;
      const double sunk = pl.mtp_step_ms * (j - 1);
      if (pl.cost_aware && (E + P * c) / (pl.step_ms[j + 1] + sunk) <= E / (pl.step_ms[j] + sunk)) break;
      qd.push_back(row_dist(v.data(), id.data(), SPEC_K, p));
      rows.push_back(sample_from(qd.back(), rng01(p.seed, pos + j, RNG_DRAFT)));
      P *= c; E += P;
    }
    st.chain_ms += std::chrono::duration<double, std::milli>(clk::now() - tc).count();
  }
  const int R = (int)rows.size();
  const auto tm = clk::now();
  m_.step(rows, pos);
  penalize({{&g, &rows}});
  std::vector<float> v; std::vector<int> id;
  m_.cand_main(R, SPEC_K, v, id);
  const double step_ms = std::chrono::duration<double, std::milli>(clk::now() - tm).count();
  st.main_ms += step_ms;
  if (R <= Model::MAX_R) { st.r_ms[R] += step_ms; st.r_n[R]++; }
  planner_.observe_step(R, step_ms);
  pl.step_ms[R] = planner_.step_ms[R];
  record_decode_step(R, step_ms, &st);
  int acc = 0, next = -1;
  for (int i = 0; i + 1 < R; i++) {   // row i predicts position pos + i + 1, where draft rows[i + 1] sits
    const auto pd = row_dist(v.data() + (size_t)i * SPEC_K, id.data() + (size_t)i * SPEC_K, SPEC_K, p);
    const int d = rows[i + 1];
    const double pp = prob_of(pd, d), qq = prob_of(qd[i], d);
    if (qq > 0 && rng01(p.seed, pos + i + 1, RNG_ACCEPT) * qq < pp) { acc++; continue; }
    std::vector<std::pair<int, double>> res;   // residual max(0, p - q), normalized
    double z = 0;
    for (auto& x : pd) { const double r = std::max(0.0, x.second - prob_of(qd[i], x.first)); if (r > 0) { res.push_back({x.first, r}); z += r; } }
    if (z <= 0) res = pd; else for (auto& x : res) x.second /= z;
    next = sample_from(res, rng01(p.seed, pos + i + 1, RNG_RESID));
    break;
  }
  if (next < 0) {   // every draft accepted: the bonus token from the last row
    const auto pd = row_dist(v.data() + (size_t)(R - 1) * SPEC_K, id.data() + (size_t)(R - 1) * SPEC_K, SPEC_K, p);
    next = sample_from(pd, rng01(p.seed, pos + R, RNG_BONUS));
  }
  m_.accept(1 + acc);
  if (R > 1) pl.update_mtp(std::min(acc + 1, R - 1), acc);
  commit(g, rows, acc, next);
  if (!g.done) {   // catch-up over the accepted rows, the new token last; then sample the next round's first draft
    std::vector<int> nt(rows.begin() + 1, rows.begin() + 1 + acc);
    nt.push_back(g.next);
    const auto tu = clk::now();
    std::vector<float> v; std::vector<int> id;
    m_.mtp_run_cands(nt, pos, true, SPEC_K, v, id);
    g.mtp_conf = m_.mtp_conf();
    spec_draft_from(g, g.pos + 1, v, id);
    st.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tu).count();
  }
}

// coupled drafts: the request's sampling rule for Model::mtp_run (temp 0: greedy drafts)
ops::RowSample Generator::draw_rs(const GenState& g) {
  return {g.coupled ? g.p.temperature : 0.f, g.p.top_k, g.p.top_p, g.p.min_p, g.p.seed};
}

// one verify round of one sequence: prompt-lookup or MTP drafts, step, pick, accept, emit, MTP catch-up
void Generator::decode_round(GenState& g) {
  if (g.spec) { decode_round_spec(g); return; }
  if (g.mtp && g.p.tree_width > 1 && m_.supports_tree() && !g.con) { decode_round_tree(g); return; }
  using clk = std::chrono::steady_clock;
  use_slot(g.slot);
  const GenParams& p = g.p;
  GenStats& st = g.st;
  DraftPlanner& pl = g.planner;
  std::vector<int> rows = {g.next};
  const int room = p.max_new - st.new_tokens - 1;   // never draft beyond max_new
  int match_len = 0;
  bool used_mtp = false, mtp_declined = false;   // declined: the planner's MTP estimate ruled MTP out
  std::vector<int> mtp_drafts, ext;   // ext: copy extension after the MTP chain
  int ext_match = 0;
  const int pos = g.pos;
  const ops::RowSample rs = draw_rs(g);
  bool used_df = false, df_copy = false;
  std::vector<float> dump_cf;   // VE_DF_DUMP: the block's confidences (offline fit of the draft policy)
  if (g.dflash && room > 0) {
    // per round, exclusively: a long prompt-lookup match (>= MATCH_MAX tokens) proposes copied
    // drafts, else the block drafter's 7, truncated by expected tokens per ms (below)
    static const double thr = [] { const char* e = std::getenv("VE_DF_CONF"); return e ? std::atof(e) : 0.0; }();
    const int cap = std::min({p.max_draft, m_.max_r() - 1, room});
    const std::vector<int> d = copy_lookup(g, g.next, cap);
    if (!d.empty()) match_len = DraftPlanner::MATCH_MAX;
    // a copy is worth its rows if its expected tokens per ms (per-token acceptance copy_p, learned per request) beat
    // the block drafter's best window; without a drafted block yet the copy is taken (drafting costs a command)
    int wc = 0;
    double best_c = 0;
    if (!d.empty()) {
      const double pc = g.copy_p();
      double P = 1, E = 1;
      for (int w = 1; w <= (int)d.size(); w++) {
        P *= pc; E += P;
        const double r = E / pl.step_ms[1 + w];
        if (r > best_c) { best_c = r; wc = w; }
      }
    }
    int out[Model::MAX_R];
    float cf[Model::MAX_R];
    int n = 0, k = 0;
    double best_df = 1.0 / pl.step_ms[1];
    if (!g.df_next.empty()) {
      n = std::min((int)g.df_next.size(), cap);
      std::copy(g.df_next.begin(), g.df_next.begin() + n, out);
      std::copy(g.df_next_conf.begin(), g.df_next_conf.begin() + n, cf);
    }
    if (wc > 0 && n > 0) {   // the block's own best rate (as below)
      static const double alpha = [] { const char* e = std::getenv("VE_DF_ALPHA"); return e ? std::atof(e) : 2.0; }();
      const bool is_tree = m_.has_tree_spec() && g.df_next_tree.valid;
      double P = 1.0, E = 1.0;
      for (int i = 1; i <= n; i++) {
        if (is_tree) E += std::pow((double)cf[i - 1], alpha);
        else { P *= std::pow((double)cf[i - 1], alpha); E += P; }
        best_df = std::max(best_df, E / pl.step_ms[1 + i]);
      }
    }
    if (wc > 0 && (n == 0 || best_c > best_df)) {
      rows.insert(rows.end(), d.begin(), d.begin() + wc);
      df_copy = true;
      st.df_copy++;
    } else {
      if (n == 0) {   // no block from the previous round's fused verify (both ranks, no command): draft one now
        const auto td = clk::now();
        n = std::min(m_.block_draft(g.next, pos, out, cf), cap);
        if (m_.has_tree_spec()) m_.get_last_trees(1, &g.df_next_tree);
        st.df_ms += std::chrono::duration<double, std::milli>(clk::now() - td).count();
      }
      const bool is_tree = m_.has_tree_spec() && g.df_next_tree.valid && !g.con;
      if (thr > 0) {
        double prod = 1.0;
        for (; k < n; k++) {
          prod = is_tree ? cf[k] : (prod * cf[k]);
          if (k > 0 && prod < thr) break;
        }
      } else {
        static const double alpha = [] { const char* e = std::getenv("VE_DF_ALPHA"); return e ? std::atof(e) : 2.0; }();
        double P = 1.0, E = 1.0, best = 1.0 / pl.step_ms[1];
        for (int i = 1; i <= n; i++) {
          if (is_tree) E += std::pow((double)cf[i - 1], alpha);
          else { P *= std::pow((double)cf[i - 1], alpha); E += P; }
          const double r = E / pl.step_ms[1 + i];
          if (r > best) { best = r; k = i; }
        }
      }
      rows.insert(rows.end(), out, out + k);
      if (is_tree && k > 0) m_.set_next_trees({g.df_next_tree});
      dump_cf.assign(cf, cf + n);
      used_df = true;
      st.df_rounds++; st.df_drafted += k;
    }
  } else if (p.draft && room > 0) {
    const int cap = std::min({p.max_draft, m_.max_r() - 1, room});
    g.hist.push_back(g.next);
    std::vector<int> d = lookup_draft(g, cap, &match_len);
    g.hist.pop_back();
    const int dl = std::min((int)d.size(), pl.choose(match_len, (int)d.size()));
    double r_mtp = 0;
    const int cap_m = std::min(cap, p.max_mtp);   // MTP chain; copy drafts may use the whole window
    const int dm = g.mtp ? pl.choose_mtp(cap_m, &r_mtp) : 0;
    mtp_declined = g.mtp && dm == 0;
    const bool conf1 = pl.mtp_conf < 0 || g.mtp_conf >= pl.mtp_conf1;   // first draft's confidence
    if (g.mtp && dm > 0 && conf1 && r_mtp >= pl.rate_lookup(match_len, dl)) {
      // MTP chain: draft 1 came from the previous catch-up step (whose last pair was (h_{pos-1}, next));
      // chain step j pairs the MTP's own streams of position pos+j-3 with draft j-1 -> MTP position pos+j-2
      mtp_drafts.push_back(g.mtp_draft);
      const auto tc = clk::now();
      double E = 1.0, P = 1.0;   // expected tokens of the window so far, probability that every draft is accepted
      if (pl.mtp_conf < 0) {
        for (int j = 2; j <= dm; j++) mtp_drafts.push_back(m_.mtp_run({mtp_drafts.back()}, pos + j - 2, false, 0, &rs));
        st.chain_steps += dm - 1;
        for (int i = 0; i < (int)mtp_drafts.size(); i++) { P *= pl.p_mtp[i]; E += P; }
      } else {
        // extend while the MTP head is confident about its next draft (that draft is dropped otherwise) and the
        // expected tokens per ms still grow: P = product of the drafts' confidences estimates the chance that the
        // whole chain is accepted; the verify step of 1 + d rows costs step_ms[1 + d] (measured, grows with the
        // expert union of MoE models) plus the chain steps spent so far
        E = 1.0 + g.mtp_conf; P = g.mtp_conf;
        static const bool dbg = std::getenv("VE_PLAN_DEBUG") != nullptr;
        const char* why = "cap";
        double c_last = 0;
        for (int j = 2; j <= cap_m; j++) {
          const int dj = m_.mtp_run({mtp_drafts.back()}, pos + j - 2, false, 0, &rs);
          st.chain_steps++;
          const double c = m_.mtp_conf();
          c_last = c;
          if (c < pl.mtp_conf) { why = "conf"; break; }
          const double sunk = pl.mtp_step_ms * (j - 1);
          const double keep = E / (pl.step_ms[j] + sunk), ext = (E + P * c) / (pl.step_ms[j + 1] + sunk);
          if (pl.cost_aware && ext <= keep) { why = "cost"; break; }
          P *= c; E += P;
          mtp_drafts.push_back(dj);
        }
        if (dbg && st.steps < 40)
          std::fprintf(stderr, "[chain] cap %d drafts %zu stop %s (c %.2f)\n", cap_m, mtp_drafts.size(), why, c_last);
      }
      st.chain_ms += std::chrono::duration<double, std::milli>(clk::now() - tc).count();
      rows.insert(rows.end(), mtp_drafts.begin(), mtp_drafts.end());
      used_mtp = true;
      // copy extension: where the MTP chain stopped, continue with prompt lookup over the history including the MTP
      // drafts (repeated code / JSON structure). Its length maximises the expected tokens per ms of the window, with
      // the extension's acceptance from the lookup buckets (given that every MTP draft is accepted: P)
      static const int ext_min = [] { const char* e = std::getenv("VE_COPY_EXT"); return e ? std::atoi(e) : 0; }();   // off: measured no gain
      const int m = (int)mtp_drafts.size();
      if (ext_min > 0 && m < cap) {
        const size_t h0 = g.hist.size();
        g.hist.push_back(g.next);
        g.hist.insert(g.hist.end(), mtp_drafts.begin(), mtp_drafts.end());
        std::vector<int> c = lookup_draft(g, cap - m, &ext_match);
        g.hist.resize(h0);
        if (ext_match >= ext_min) {
          const double a = pl.p_accept[std::min(ext_match, DraftPlanner::MATCH_MAX)], sunk = pl.mtp_step_ms * (m - 1);
          double best = E / (pl.step_ms[1 + m] + sunk), e = 0, pa = 1;
          int best_l = 0;
          for (int l = 1; l <= (int)c.size(); l++) {
            pa *= a; e += pa;
            const double r = (E + P * e) / (pl.step_ms[1 + m + l] + sunk);
            if (r > best) { best = r; best_l = l; }
          }
          ext.assign(c.begin(), c.begin() + best_l);
          rows.insert(rows.end(), ext.begin(), ext.end());
          if (best_l) { st.ext_rounds++; st.ext_rows += best_l; }
        }
      }
    } else {
      d.resize(dl);
      rows.insert(rows.end(), d.begin(), d.end());
    }
  }
  std::vector<uint32_t> cbits;
  std::vector<char> con_on;
  if (g.con) {   // per-row masks; a draft the grammar rejects ends the window
    rows.resize(g.con->fill_rows(rows, cbits, con_on));
    if (used_mtp) {
      const size_t m = std::min(mtp_drafts.size(), rows.size() - 1);
      ext.resize(rows.size() - 1 - m);
      mtp_drafts.resize(m);
    }
  }
  const int R = (int)rows.size();
  const auto tm = clk::now();
  m_.step(rows, pos);
  if (g.con && std::find(con_on.begin(), con_on.end(), 1) != con_on.end())
    VE_CHECK(m_.mask_logits(R, cbits.data(), g.con->words(), con_on.data()), "constrained decoding: the model cannot mask logits");
  penalize({{&g, &rows}});
  // DFlash2 rounds: picks + accept + absorb in one model command (the follower needs no further commands)
  static const bool fuse_on = [] { const char* e = std::getenv("VE_DF_FUSE"); return !e || std::atoi(e); }();
  const bool fused = fuse_on && g.dflash && !g.con && p.min_p <= 0.f;
  const ops::RowSample rule{p.temperature, p.top_k, p.top_p, p.min_p, p.seed};
  int acc_fused = -1;
  g.df_next.clear();
  if (fused) {
    int dn[Model::MAX_R], nd = 0;
    float dc[Model::MAX_R];
    const auto td = clk::now();
    acc_fused = m_.block_verify(rows, pos, pick_buf_, dn, dc, &nd, p.temperature > 0.f ? &rule : nullptr);
    if (acc_fused >= 0) {
      g.df_next.assign(dn, dn + nd);
      g.df_next_conf.assign(dc, dc + nd);
      if (m_.has_tree_spec()) m_.get_last_trees(1, &g.df_next_tree);
      else g.df_next_tree.valid = false;
      st.df_fused_ms += std::chrono::duration<double, std::milli>(clk::now() - td).count();
    }
  }
  if (acc_fused < 0) pick(R, p, pick_buf_);
  const auto t_pick = clk::now();
  const double step_ms = std::chrono::duration<double, std::milli>(clk::now() - tm).count();
  st.main_ms += step_ms;
  if (R <= Model::MAX_R) { st.r_ms[R] += step_ms; st.r_n[R]++; }
  planner_.observe_step(R, step_ms);   // learn the real cost of this window size (shared: hardware)
  pl.step_ms[R] = planner_.step_ms[R];
  record_decode_step(R, step_ms, &st);
  int acc = 0;
  // Opt-in tolerant verification (never used under grammar/json_mode): accepts a draft when P_target(draft) >= tol_p
  const float env_tol = [] { const char* e = std::getenv("VE_TOLERANT_DRAFT"); return e ? (float)std::atof(e) : 0.f; }();
  const float tol_p = (!g.con && !p.json_mode) ? (p.tolerant_p > 0.f ? p.tolerant_p : env_tol) : 0.f;
  if (tol_p > 0.f && R > 1 && acc_fused < 0) {
    std::vector<float> cv;
    std::vector<int> ci;
    if (m_.cand_main(R, 16, cv, ci)) {
      while (acc + 1 < R) {
        if (pick_buf_[acc] == rows[acc + 1]) { acc++; continue; }
        const int d = rows[acc + 1];
        const float* vr = cv.data() + (size_t)acc * 16;
        const int* ir = ci.data() + (size_t)acc * 16;
        double mx = -INFINITY, sum = 0.0, dp = 0.0;
        for (int k = 0; k < 16; k++) if (ir[k] >= 0) mx = std::max(mx, (double)vr[k]);
        for (int k = 0; k < 16; k++) if (ir[k] >= 0) {
          const double e = std::exp((double)vr[k] - mx);
          sum += e;
          if (ir[k] == d) dp = e;
        }
        if (sum > 0.0 && (dp / sum) >= tol_p) {
          pick_buf_[acc] = d;   // accept tolerant draft token consistently
          acc++;
        } else {
          break;
        }
      }
    } else {
      while (acc + 1 < R && pick_buf_[acc] == rows[acc + 1]) acc++;
    }
  } else if (acc_fused >= 0 && m_.has_tree_spec()) {
    acc = acc_fused;
    std::vector<std::vector<int>> at;
    m_.get_last_accepted_tokens(at);
    if (!at.empty() && (int)at[0].size() == 1 + acc) {
      std::copy(at[0].begin(), at[0].end(), rows.begin());   // keep rows.size() == R so st.drafted stays exact
    }
  } else {
    while (acc + 1 < R && pick_buf_[acc] == rows[acc + 1]) acc++;
  }
  queue_logprobs({{&g, 0, 1 + acc}}, R, pick_buf_);
  if (g.con) {   // the accepted drafts, then the new token
    for (int i = 1; i <= acc; i++) g.con->observe(rows[i]);
    g.con->observe(pick_buf_[acc]);
  }
  const auto t_acc0 = clk::now();
  if (acc_fused < 0) m_.accept(1 + acc);
  const auto t_acc1 = clk::now();
  if (g.dflash && acc_fused < 0) m_.block_absorb(1 + acc);   // the pending row and the accepted drafts: drafter context
  const auto t_abs = clk::now();
  if (std::getenv("VE_CMD_TRACE")) {
    static double a = 0, b = 0, c = 0; static int n = 0;
    auto us = [](auto x, auto y) { return std::chrono::duration<double, std::micro>(y - x).count(); };
    a += us(t_pick, t_acc0); b += us(t_acc0, t_acc1); c += us(t_acc1, t_abs);
    if (++n % 100 == 0) std::fprintf(stderr, "[gen] pick->accept %.1f us, accept %.1f us, absorb %.1f us (mean of %d)\n", a / n, b / n, c / n, n);
  }
  if (used_df) st.df_acc += acc;
  static FILE* df_dump = [] { const char* e = std::getenv("VE_DF_DUMP"); return e ? std::fopen(e, "a") : nullptr; }();
  if (df_dump && used_df) {   // k acc step_ms conf_1..conf_n
    std::fprintf(df_dump, "%d %d %.3f", R - 1, acc, step_ms);
    for (float c : dump_cf) std::fprintf(df_dump, " %.4f", c);
    std::fprintf(df_dump, "\n");
    std::fflush(df_dump);
  }
  if (df_copy) {   // per-token copy acceptance: kept tokens, rounds cut short
    g.copy_kept += acc;
    if (acc < R - 1) g.copy_cut++;
  }
  if (R > 1) {
    if (used_mtp) {
      const int m = (int)mtp_drafts.size(), l = (int)ext.size();
      pl.update_mtp(std::min(acc + 1, m), std::min(acc, m));
      if (l && acc >= m) {   // the extension was reached: its rows examined / accepted
        pl.update(ext_match, std::min(acc - m + 1, l), acc - m);
        st.ext_acc += acc - m;
      }
    } else if (!used_df) {
      pl.update(match_len, std::min(acc + 1, R - 1), acc);
    }
  }
  if (mtp_declined) pl.relax_mtp();
  commit(g, rows, acc, pick_buf_[acc]);
  if (g.mtp && !g.done) {
    // catch-up: MTP over the accepted rows (pairs (h_q, token_{q+1})), the last pair uses the new token
    std::vector<int> nt(rows.begin() + 1, rows.begin() + 1 + acc);
    nt.push_back(g.next);
    const auto tu = clk::now();
    g.mtp_draft = m_.mtp_run(nt, pos, true, 0, &rs);
    g.mtp_conf = m_.mtp_conf();
    st.catchup_ms += std::chrono::duration<double, std::milli>(clk::now() - tu).count();
  }
}

// Tree speculation round: builds a top-2 branching draft tree from MTP candidates, verifies in one step_tree() call,
// and commits the longest accepted path (strict greedy or coupled sampling).
void Generator::decode_round_tree(GenState& g) {
  using clk = std::chrono::steady_clock;
  use_slot(g.slot);
  const GenParams& p = g.p;
  GenStats& st = g.st;
  const int pos = g.pos;
  std::vector<Model::TreeNode> nodes;
  nodes.push_back({g.next, -1});   // node 0: root
  std::vector<float> cv;
  std::vector<int> ci;
  if (g.mtp_draft >= 0) {
    const int width = std::max(1, std::min(4, p.tree_width));
    int n_br = 0;
    if (m_.cand_mtp(width, cv, ci) && !ci.empty() && ci[0] >= 0) {
      for (int b = 0; b < (int)ci.size() && n_br < width && (int)nodes.size() < m_.max_r(); b++) {
        if (ci[b] < 0) continue;
        bool dup = false;
        for (size_t j = 1; j < nodes.size(); j++)
          if (nodes[j].token == ci[b]) { dup = true; break; }
        if (!dup) { nodes.push_back({ci[b], 0}); n_br++; }
      }
    }
    if (n_br == 0) { nodes.push_back({g.mtp_draft, 0}); n_br = 1; }
    // Extend primary branch with chained MTP depth-2 draft, plus optional N-gram sibling branch
    if ((int)nodes.size() + 1 <= m_.max_r() && n_br >= 1) {
      const int d2 = m_.mtp_run({nodes[1].token}, pos, false);
      if (d2 >= 0) nodes.push_back({d2, 1});
    }
    if ((int)nodes.size() + 1 <= m_.max_r()) {
      int ml = 0;
      const std::vector<int> ng = g.ngram.draft(g.hist, 2, &ml);
      if (ml >= 5 && !ng.empty()) {
        bool dup = false;
        for (size_t j = 1; j < nodes.size(); j++)
          if (nodes[j].parent == 0 && nodes[j].token == ng[0]) { dup = true; break; }
        if (!dup) nodes.push_back({ng[0], 0});
      }
    }
  }
  const int R = (int)nodes.size();
  const auto tm = clk::now();
  m_.step_tree(nodes, pos);
  pick(R, p, pick_buf_);
  const double step_ms = std::chrono::duration<double, std::milli>(clk::now() - tm).count();
  st.main_ms += step_ms;
  record_decode_step(R, step_ms, &st);
  std::vector<int> path_idx{0};
  std::vector<int> rows{nodes[0].token};
  int cur = 0;
  for (;;) {
    const int wanted = pick_buf_[cur];
    int nxt = -1;
    for (int i = 1; i < R; i++) {
      if (nodes[i].parent == cur && nodes[i].token == wanted) { nxt = i; break; }
    }
    if (nxt < 0) break;
    path_idx.push_back(nxt);
    rows.push_back(nodes[nxt].token);
    cur = nxt;
  }
  m_.accept_tree(path_idx);
  const int acc = (int)path_idx.size() - 1;
  commit(g, rows, acc, pick_buf_[cur]);
  if (!g.done && g.mtp) {
    std::vector<int> nt(rows.begin() + 1, rows.end());
    nt.push_back(g.next);
    const ops::RowSample rs = draw_rs(g);
    g.mtp_draft = m_.mtp_run(nt, pos, true, 0, g.coupled ? &rs : nullptr);
    g.mtp_conf = m_.mtp_conf();
  }
}

// rows[0..acc] were accepted (rows[0] = the previous next token); emits them (until a stop token), advances
void Generator::commit(GenState& g, const std::vector<int>& rows, int acc, int next) {
  GenStats& st = g.st;
  std::vector<int> emitted;
  bool stop = false;
  g.rows_done.insert(g.rows_done.end(), rows.begin(), rows.begin() + 1 + acc);
  for (int i = 0; i <= acc; i++) {
    if (stops(g, rows[i])) { stop = true; break; }   // stop tokens end the sequence and are not emitted
    emitted.push_back(rows[i]);
    g.hist.push_back(rows[i]);
    if (g.p.penalized()) g.out_cnt[rows[i]]++;
  }
  st.new_tokens += (int)emitted.size();
  g.next = next;
  g.pos += 1 + acc;
  st.steps++; st.drafted += (int)rows.size() - 1; st.accepted += acc;
  const size_t shown = g.next_shown && !emitted.empty() ? 1 : 0;   // rows[0] went out right after the prefill
  if (g.on_logprobs) {   // the entries of rows[0 .. acc] not delivered yet (rows[0]'s went with it after the prefill)
    std::vector<LpEntry> lps;
    for (int i = g.next_shown ? 1 : 0; i <= acc && !g.lpq.empty(); i++) {
      lps.push_back(std::move(g.lpq.front()));
      g.lpq.pop_front();
    }
    lps.resize(std::min(lps.size(), emitted.size() - shown));
    if (!lps.empty()) g.on_logprobs(lps);
  }
  g.next_shown = false;
  if (emitted.size() > shown && !g.on_tokens(std::vector<int>(emitted.begin() + shown, emitted.end()))) stop = true;
  if (g.stop_asked) stop = true;
  if (stop || st.new_tokens >= g.p.max_new) finish(g);
}

// one batched round over several decoding sequences: one segment each (the next token + drafts, at most MAX_R rows
// in all), one step, per-row picks, per-sequence accept. Drafts: MTP chains extended together (one batched MTP step
// per chain depth, a sequence stops when its next draft's probability is below mtp_conf) or prompt lookup; then one
// batched MTP catch-up over all sequences. A step holds up to MAX_DEC rows (each sequence <= MAX_R).
void Generator::decode_batched(const std::vector<GenState*>& gs) {
  using clk = std::chrono::steady_clock;
  const int n = (int)gs.size();
  VE_CHECK(n >= 2 && n <= m_.max_dec() / 2, "decode_batched: %d sequences", n);
  {   // every sequence greedy with the block drafter: batched DFlash2 rounds
    static const bool df_batch = [] { const char* e = std::getenv("VE_DF_BATCH"); return !e || std::atoi(e) != 0; }();
    bool all = df_batch && n <= m_.block_draft_max_seqs();
    for (const GenState* g : gs) all = all && g->dflash && g->p.draft;
    if (all) { decode_batched_df(gs); return; }
  }
  // draft depth: every draft row can bring more experts into the step (rows of different positions or contents
  // route differently), so the depth d of this round maximises expected tokens / time from the measured cost of
  // each padded step size (batch_ms_, EMA) and of a batched MTP chain step, and each sequence's MTP acceptance.
  // VE_BATCH_DRAFTS caps d, VE_BATCH_CONF overrides the chain confidence threshold.
  static const int max_bd = [] { const char* e = std::getenv("VE_BATCH_DRAFTS"); return e ? std::atoi(e) : 7; }();
  static const double bconf = [] { const char* e = std::getenv("VE_BATCH_CONF"); return e ? std::atof(e) : -1.0; }();
  int per = std::min({m_.max_r() - 1, (m_.max_dec() - n) / n, max_bd});
  {
    double best = -1;
    int best_d = 0;
    for (int d = 0; d <= per; d++) {
      double tok = 0;
      for (int i = 0; i < n; i++) {
        const GenState& g = *gs[i];
        double e = 1, pa = 1;
        if (g.mtp && g.p.draft)
          for (int j = 0; j < d; j++) { pa *= g.planner.p_mtp[j]; e += pa; }
        tok += e;
      }
      const double ms = batch_cost(pad_dec_rows(n * (1 + d))) + d * batch_chain_ms_;
      if (tok / ms > best) { best = tok / ms; best_d = d; }
    }
    per = best_d;
    static const bool dbg = std::getenv("VE_BATCH_DEBUG") != nullptr;
    if (dbg) std::fprintf(stderr, "[batch] n=%d depth=%d cost(%d)=%.1f chain=%.1f p_mtp0=%.2f\n", n, per,
                          pad_dec_rows(n * (1 + per)), batch_cost(pad_dec_rows(n * (1 + per))), batch_chain_ms_,
                          gs[0]->planner.p_mtp[0]);
  }
  std::vector<std::vector<int>> rows(n);
  std::vector<int> match(n, 0), first(n), cap(n, 0), pos(n);
  std::vector<bool> by_mtp(n, false);
  for (int i = 0; i < n; i++) {
    GenState& g = *gs[i];
    rows[i] = {g.next};
    pos[i] = g.pos;
    const int room = g.p.max_new - g.st.new_tokens - 1;
    if (!g.p.draft || per == 0 || room <= 0) continue;
    cap[i] = std::min({g.p.max_draft, per, room});
    const double c1 = bconf >= 0 ? bconf : g.planner.mtp_conf1;
    if (g.mtp && g.mtp_conf >= c1) {   // draft 1: from the last catch-up
      rows[i].push_back(g.mtp_draft);
      by_mtp[i] = true;
    } else {
      g.hist.push_back(g.next);
      std::vector<int> d = lookup_draft(g, cap[i], &match[i]);
      g.hist.pop_back();
      d.resize(std::min((int)d.size(), g.planner.choose(match[i], (int)d.size())));
      rows[i].insert(rows[i].end(), d.begin(), d.end());
    }
  }
  // MTP chains, all sequences one depth per batched MTP step
  const auto tc = clk::now();
  for (;;) {
    std::vector<Model::MtpSeg> segs;
    std::vector<int> who;
    for (int i = 0; i < n; i++)
      if (by_mtp[i] && (int)rows[i].size() - 1 < cap[i]) {
        const int k = (int)rows[i].size() - 1;   // drafts so far
        segs.push_back({gs[i]->slot, pos[i] + k - 1, {rows[i].back()}, false, 0});
        who.push_back(i);
      }
    if (segs.empty()) break;
    std::vector<int> d; std::vector<float> cf;
    m_.mtp_run_multi(segs, d, cf);
    for (size_t s = 0; s < who.size(); s++) {
      const int i = who[s];
      gs[i]->st.chain_steps++;
      if (cf[s] < (bconf >= 0 ? bconf : gs[i]->planner.mtp_conf)) cap[i] = (int)rows[i].size() - 1;   // stop: dropped
      else rows[i].push_back(d[s]);
    }
  }
  const double chain_ms = std::chrono::duration<double, std::milli>(clk::now() - tc).count();
  {
    int depth = 0;
    for (int i = 0; i < n; i++) depth = std::max(depth, (int)rows[i].size() - 1);
    if (depth > 1 && batch_chain_seen_++ > 0)
      batch_chain_ms_ += 0.2 * (std::min(chain_ms / (depth - 1), 3 * batch_chain_ms_) - batch_chain_ms_);
  }
  // the batched verify step
  std::vector<Model::SeqRows> segs;
  std::vector<ops::RowSample> rs;
  bool sampled = false;
  int R = 0;
  for (int i = 0; i < n; i++) {
    const GenState& g = *gs[i];
    segs.push_back({g.slot, pos[i], rows[i]});
    first[i] = R;
    R += (int)rows[i].size();
    for (size_t k = 0; k < rows[i].size(); k++) rs.push_back({g.p.temperature, g.p.top_k, g.p.top_p, g.p.min_p, g.p.seed});
    sampled |= g.p.temperature > 0.f;
  }
  const auto tm = clk::now();
  m_.step_multi(segs);
  {
    std::vector<std::pair<GenState*, const std::vector<int>*>> ps;
    for (int i = 0; i < n; i++) ps.push_back({gs[i], &rows[i]});
    penalize(ps);
  }
  const auto tm2 = clk::now();
  if (sampled) m_.sample_rows_multi(R, rs, pick_buf_);
  else m_.argmax_all(R, pick_buf_);
  const double ms = std::chrono::duration<double, std::milli>(clk::now() - tm).count();
  static const bool dbg2 = std::getenv("VE_BATCH_DEBUG") != nullptr;
  if (dbg2) std::fprintf(stderr, "[batch] R=%d step_multi %.1f ms (host part) + pick %.1f ms\n", R,
                         std::chrono::duration<double, std::milli>(tm2 - tm).count(),
                         std::chrono::duration<double, std::milli>(clk::now() - tm2).count());
  {
    // the first step of a size includes its graph capture: not a cost sample; later samples are clamped (outliers)
    const int Rp = pad_dec_rows(R);
    if (batch_seen_[Rp]++ > 0) {
      batch_ms_[Rp] = batch_ms_[Rp] > 0 ? batch_ms_[Rp] + 0.2 * (std::min(ms, 2 * batch_ms_[Rp]) - batch_ms_[Rp]) : ms;
      record_decode_step(Rp, ms, n > 0 ? &gs[0]->st : nullptr);
    }
  }
  std::vector<int> nacc(n);
  for (int i = 0; i < n; i++) {
    const int Ri = (int)rows[i].size(), f = first[i];
    int acc = 0;
    while (acc + 1 < Ri && pick_buf_[f + acc] == rows[i][acc + 1]) acc++;
    nacc[i] = 1 + acc;
    if (Ri > 1) {
      if (by_mtp[i]) gs[i]->planner.update_mtp(std::min(acc + 1, Ri - 1), acc);
      else gs[i]->planner.update(match[i], std::min(acc + 1, Ri - 1), acc);
    }
    gs[i]->st.main_ms += ms;
    gs[i]->st.chain_ms += chain_ms;
  }
  m_.accept_multi(nacc);
  {
    std::vector<LpSeg> ls;
    for (int i = 0; i < n; i++) ls.push_back({gs[i], first[i], nacc[i]});
    queue_logprobs(ls, R, pick_buf_);
  }
  for (int i = 0; i < n; i++) commit(*gs[i], rows[i], nacc[i] - 1, pick_buf_[first[i] + nacc[i] - 1]);
  // batched MTP catch-up: per sequence the accepted rows (pairs (h_q, token_{q+1})), the last pair the new token
  std::vector<Model::MtpSeg> cu;
  std::vector<int> who;
  for (int i = 0; i < n; i++) {
    GenState& g = *gs[i];
    if (!g.mtp || g.done) continue;
    std::vector<int> nt(rows[i].begin() + 1, rows[i].begin() + nacc[i]);
    nt.push_back(g.next);
    cu.push_back({g.slot, pos[i], nt, true, first[i]});
    who.push_back(i);
  }
  if (!cu.empty()) {
    const auto tu = clk::now();
    std::vector<int> d; std::vector<float> cf;
    m_.mtp_run_multi(cu, d, cf);
    const double cu_ms = std::chrono::duration<double, std::milli>(clk::now() - tu).count();
    for (size_t s = 0; s < who.size(); s++) {
      GenState& g = *gs[who[s]];
      g.mtp_draft = d[s]; g.mtp_conf = cf[s];
      g.q_valid = false;   // a greedy draft (speculative sampling treats it as a point mass)
      g.st.catchup_ms += cu_ms;
    }
  }
}

// batched round with the block drafter (all sequences greedy): per sequence the next token + its drafts (a long
// prompt-lookup match: copied drafts, else the drafter's block from the previous round), one step_multi, then one
// fused command: picks, accepts, the accepted rows into each drafter context and the next blocks of all sequences
// drafted together. The common draft depth maximises expected tokens per ms of the batched step (measured sizes).
void Generator::decode_batched_df(const std::vector<GenState*>& gs) {
  using clk = std::chrono::steady_clock;
  const int n = (int)gs.size();
  static const double alpha = [] { const char* e = std::getenv("VE_DF_ALPHA"); return e ? std::atof(e) : 2.0; }();
  static const int max_rows = [] { const char* e = std::getenv("VE_BATCH_ROWS"); return e ? std::atoi(e) : 0; }();   // cap (tests)
  const int dec = max_rows > 0 ? std::min(max_rows, m_.max_dec()) : m_.max_dec();
  const int df_len = m_.block_draft_len();
  const int per = std::min({m_.max_r() - 1, (dec - n) / n, df_len});   // block drafts per sequence
  const int per_copy = std::min(m_.max_r() - 1, dec - n);           // copies: up to the window (the row budget decides)
  std::vector<std::vector<int>> cand(n);
  std::vector<std::vector<double>> pacc(n);   // P(first j drafts accepted), j = 1..
  std::vector<bool> copy(n, false);
  for (int i = 0; i < n; i++) {
    GenState& g = *gs[i];
    const int room = g.p.max_new - g.st.new_tokens - 1;
    const int cap = std::min({g.p.max_draft, per, std::max(0, room)});
    const std::vector<int> d = copy_lookup(g, g.next, std::min({g.p.max_draft, per_copy, std::max(0, room)}));
    if (!d.empty()) {   // copied drafts: P(first j kept) = copy_p^j (learned per request)
      cand[i] = d;
      copy[i] = true;
      double P = 1.0;
      for (size_t j = 0; j < d.size(); j++) { P *= g.copy_p(); pacc[i].push_back(P); }
      g.st.df_copy++;
    } else {
      const int k = std::min((int)g.df_next.size(), cap);
      cand[i].assign(g.df_next.begin(), g.df_next.begin() + k);
      const bool is_tree = m_.has_tree_spec() && g.df_next_tree.valid;
      double P = 1.0;
      for (int j = 0; j < k; j++) {
        if (is_tree) pacc[i].push_back(std::pow((double)g.df_next_conf[j], alpha));
        else { P *= std::pow((double)g.df_next_conf[j], alpha); pacc[i].push_back(P); }
      }
    }
  }
  // per-sequence draft counts: draft rows are added in order of their acceptance probability (each sequence's next
  // draft only; P(first j accepted) falls with j), and the step size with the most expected tokens per ms is kept
  // (VE_DF_COMMON=1: one common depth for all sequences)
  static const bool common = std::getenv("VE_DF_COMMON") != nullptr;
  std::vector<int> kk(n, 0);
  int best_d = 0;
  if (common) {
    double best = -1;
    for (int d = 0; d <= per; d++) {
      double tok = 0;
      int rows = 0;
      for (int i = 0; i < n; i++) {
        const int k = std::min(d, (int)cand[i].size());
        tok += 1;
        for (int j = 0; j < k; j++) tok += pacc[i][j];
        rows += 1 + k;
      }
      const double r = tok / batch_cost(pad_dec_rows(rows));
      if (r > best) { best = r; best_d = d; }
    }
    for (int i = 0; i < n; i++) kk[i] = std::min(best_d, (int)cand[i].size());
  } else {
    std::vector<int> k(n, 0);
    double tok = n;
    int rows = n;
    double best = tok / batch_cost(pad_dec_rows(rows));
    for (;;) {
      int bi = -1;
      double bp = 0;
      for (int i = 0; i < n; i++)
        if (k[i] < (int)cand[i].size()) {
          const double p = pacc[i][k[i]];
          if (bi < 0 || p > bp) { bi = i; bp = p; }
        }
      if (bi < 0 || rows + 1 > dec) break;
      k[bi]++; rows++; tok += bp;
      const double r = tok / batch_cost(pad_dec_rows(rows));
      if (r > best) { best = r; kk = k; }
    }
    for (int i = 0; i < n; i++) best_d = std::max(best_d, kk[i]);
  }
  std::vector<Model::SeqRows> segs;
  std::vector<std::vector<int>> rows(n);
  std::vector<int> first(n);
  int R = 0;
  for (int i = 0; i < n; i++) {
    GenState& g = *gs[i];
    rows[i] = {g.next};
    const int k = kk[i];
    rows[i].insert(rows[i].end(), cand[i].begin(), cand[i].begin() + k);
    if (k && !copy[i]) { g.st.df_rounds++; g.st.df_drafted += k; }
    segs.push_back({g.slot, g.pos, rows[i]});
    first[i] = R;
    R += (int)rows[i].size();
  }
  VE_CHECK(R <= m_.max_dec(), "decode_batched_df: %d rows", R);
  if (m_.has_tree_spec()) {
    std::vector<Model::DraftTree> trees(n);
    bool any_tree = false;
    for (int i = 0; i < n; i++) {
      if (!copy[i] && kk[i] > 0 && gs[i]->df_next_tree.valid) {
        trees[i] = gs[i]->df_next_tree;
        any_tree = true;
      }
    }
    if (any_tree) m_.set_next_trees(trees);
  }
  const auto tm = clk::now();
  m_.step_multi(segs);
  {
    std::vector<std::pair<GenState*, const std::vector<int>*>> ps;
    for (int i = 0; i < n; i++) ps.push_back({gs[i], &rows[i]});
    penalize(ps);
  }
  std::vector<int> acc;
  std::vector<int> dr(n * df_len);
  std::vector<float> cf(n * df_len);
  std::vector<ops::RowSample> rs;   // sampled requests: every row's rule (position-keyed samples, as serial)
  bool sampled = false;
  for (int i = 0; i < n; i++) {
    const GenParams& q = gs[i]->p;
    sampled |= q.temperature > 0.f;
    for (size_t k = 0; k < rows[i].size(); k++) rs.push_back({q.temperature, q.top_k, q.top_p, q.min_p, q.seed});
  }
  m_.block_verify_multi(segs, pick_buf_, acc, dr.data(), cf.data(), sampled ? &rs : nullptr);
  const double ms = std::chrono::duration<double, std::milli>(clk::now() - tm).count();
  {
    const int Rp = pad_dec_rows(R);
    if (batch_seen_[Rp]++ > 0) {
      batch_ms_[Rp] = batch_ms_[Rp] > 0 ? batch_ms_[Rp] + 0.2 * (std::min(ms, 2 * batch_ms_[Rp]) - batch_ms_[Rp]) : ms;
      record_decode_step(Rp, ms, n > 0 ? &gs[0]->st : nullptr);
    }
  }
  static const bool dbg = std::getenv("VE_BATCH_DEBUG") != nullptr;
  if (dbg) {
    std::fprintf(stderr, "[dfbatch] n=%d depth=%d R=%d %.1f ms acc", n, best_d, R, ms);
    for (int i = 0; i < n; i++) std::fprintf(stderr, " %d/%zu%s", acc[i], rows[i].size() - 1, copy[i] ? "c" : "");
    std::fprintf(stderr, "\n");
  }
  {
    std::vector<LpSeg> ls;
    for (int i = 0; i < n; i++) ls.push_back({gs[i], first[i], acc[i] + 1});
    queue_logprobs(ls, R, pick_buf_);
  }
  std::vector<Model::DraftTree> next_trees;
  std::vector<std::vector<int>> acc_toks;
  if (m_.has_tree_spec()) {
    next_trees.resize(n);
    m_.get_last_trees(n, next_trees.data());
    m_.get_last_accepted_tokens(acc_toks);
  }
  for (int i = 0; i < n; i++) {
    GenState& g = *gs[i];
    g.st.main_ms += ms;
    if (rows[i].size() > 1 && !copy[i]) g.st.df_acc += acc[i];
    if (copy[i] && rows[i].size() > 1) {   // per-token copy acceptance
      g.copy_kept += acc[i];
      if (acc[i] < (int)rows[i].size() - 1) g.copy_cut++;
    }
    g.df_next.assign(dr.begin() + df_len * i, dr.begin() + df_len * i + df_len);
    g.df_next_conf.assign(cf.begin() + df_len * i, cf.begin() + df_len * i + df_len);
    if (!next_trees.empty()) g.df_next_tree = next_trees[i];
    else g.df_next_tree.valid = false;
    const std::vector<int>& r_commit = (i < (int)acc_toks.size() && (int)acc_toks[i].size() == 1 + acc[i]) ? acc_toks[i] : rows[i];
    commit(g, r_commit, acc[i], pick_buf_[first[i] + acc[i]]);
  }
}

// padded row count of a batched step
int Generator::pad_dec_rows(int n) {
  if (n <= 8) return n;   // Qwen4Exp::MAX_R
  for (int r : {12, 16, 20, 24, 28, 32, 48, 64, 96, 128, 160, 192, 256})
    if (n <= r) return r;
  return n;
}

// measured time of a batched step of Rp rows; unmeasured sizes interpolate monotonically from measured neighbors
double Generator::batch_cost(int Rp) const {
  if (batch_ms_[Rp] > 0) return batch_ms_[Rp];
  const double slope = m_.extra_row_cost();
  int r_lo = -1, r_hi = -1;
  for (int r = Rp - 1; r >= 1; r--) if (batch_ms_[r] > 0) { r_lo = r; break; }
  for (int r = Rp + 1; r <= Model::MAX_DEC; r++) if (batch_ms_[r] > 0) { r_hi = r; break; }
  if (r_lo > 0 && r_hi > 0) {
    const double t = (double)(Rp - r_lo) / (double)(r_hi - r_lo);
    return batch_ms_[r_lo] + t * (batch_ms_[r_hi] - batch_ms_[r_lo]);
  }
  double est = r_lo > 0
      ? batch_ms_[r_lo] * (1.0 + slope * (Rp - r_lo))
      : planner_.step_ms[std::min(Rp, m_.max_r())] * (1.0 + slope * std::max(0, Rp - m_.max_r()));
  if (r_hi > 0) est = std::min(est, batch_ms_[r_hi] / (1.0 + slope * (r_hi - Rp)));
  return est;
}

// ---- Scheduler ----

Scheduler::Scheduler(Model& m, Generator& g) : m_(m), gen_(g), slot_used_(m.slots(), false) {
  if (const char* e = std::getenv("VE_DECODE_STARVE_MS")) starve_ms_ = std::atof(e);
  if (const char* e = std::getenv("VE_INTERLEAVE_CHUNK")) interleave_chunk_ = std::atoi(e);
  if (const char* e = std::getenv("VE_KEEPALIVE_IDLE_S")) keepalive_idle_s_ = std::atof(e);
  th_ = std::thread([this] { loop(); });
}

void Scheduler::set_keepalive(std::function<void()> fn) {
  std::lock_guard<std::mutex> lk(mu_);
  keepalive_fn_ = std::move(fn);
}

Scheduler::~Scheduler() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

GenStats Scheduler::submit(const std::vector<int>& prompt, const GenParams& p,
                           const std::function<bool(const std::vector<int>&)>& on_tokens, LogprobsFn on_logprobs) {
  Job job;
  job.g.prompt = prompt; job.g.p = p; job.g.on_tokens = on_tokens; job.g.on_logprobs = std::move(on_logprobs);
  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back(&job);
  }
  cv_.notify_all();
  std::unique_lock<std::mutex> lk(mu_);
  job.cv.wait(lk, [&] { return job.finished; });
  if (!job.error.empty()) throw std::runtime_error(job.error);
  return job.g.st;
}

void Scheduler::run_exclusive(const std::function<void()>& fn) {
  Maint m;
  m.fn = fn;
  {
    std::lock_guard<std::mutex> lk(mu_);
    maint_q_.push_back(&m);
  }
  cv_.notify_all();
  std::unique_lock<std::mutex> lk(mu_);
  m.cv.wait(lk, [&] { return m.done; });
  if (!m.error.empty()) throw std::runtime_error(m.error);
}

void Scheduler::loop() {
  using clk = std::chrono::steady_clock;
  std::vector<Job*> active;
  clk::time_point last_decode = clk::now();   // the last decode round, or the last time no sequence was decoding
  clk::time_point last_active = clk::now();   // last request work or keep-alive pulse (for idle slow-state guard)
  for (;;) {
    Maint* maint = nullptr;
    bool run_keepalive = false;
    std::function<void()> ka_fn;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto ready = [&] { return stop_ || !queue_.empty() || !active.empty() || !maint_q_.empty(); };
      if (!ready()) {
        if (gen_.wants_tick() && keepalive_idle_s_ > 0.0) {
          const auto rem = std::chrono::duration<double>(keepalive_idle_s_) - (clk::now() - last_active);
          const auto wait_ms = std::min<long long>(200, std::max<long long>(1, std::chrono::duration_cast<std::chrono::milliseconds>(rem).count()));
          cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), ready);
        } else if (gen_.wants_tick()) {
          cv_.wait_for(lk, std::chrono::milliseconds(200), ready);   // a disk write to start or end
        } else if (keepalive_idle_s_ > 0.0) {
          const auto rem = std::chrono::duration<double>(keepalive_idle_s_) - (clk::now() - last_active);
          if (rem.count() > 0.0)
            cv_.wait_for(lk, std::chrono::duration_cast<std::chrono::milliseconds>(rem) + std::chrono::milliseconds(1), ready);
        } else {
          cv_.wait(lk, ready);
        }
      }
      if (stop_ && queue_.empty() && active.empty() && maint_q_.empty()) return;
      if (active.empty() && queue_.empty() && maint_q_.empty()) {
        if (keepalive_idle_s_ > 0.0 && std::chrono::duration<double>(clk::now() - last_active).count() >= keepalive_idle_s_) {
          run_keepalive = true;
          ka_fn = keepalive_fn_;
        }
      }
      if (active.empty() && !maint_q_.empty()) {
        maint = maint_q_.front();
        maint_q_.pop_front();
      } else while (maint_q_.empty() && !queue_.empty()) {   // admit while slots are free: the one with the longest cached prefix of the prompt,
        int s = -1, best = -1;      // else the smallest that fits, else the one whose cache costs least to rebuild, else
        double loss = 0;            // the least recently used one; slots too small for the request are skipped
        const GenState& q = queue_.front()->g;
        // an open request (no client limit) needs its prompt + OPEN_ROOM there (its reply is then cut to the slot)
        constexpr long OPEN_ROOM = 32768;
        const long need = (long)q.prompt.size() + (q.p.max_open ? std::min<long>(q.p.max_new, OPEN_ROOM) : q.p.max_new);
        for (int t = 0; t < (int)slot_used_.size(); t++) {
          if (slot_used_[t]) continue;
          const int cap = m_.slot_capacity(t);
          if (cap > 0 && need > cap) continue;
          const int h = gen_.prefix_hit(t, q.key());
          const int cs = s < 0 ? 0 : m_.slot_capacity(s);
          const double l = gen_.slot_loss(t, q.key());
          if (h > best || (h == best && (cap < cs || (cap == cs && (l < loss || (l == loss &&
                                                                     gen_.slot_last_use(t) < gen_.slot_last_use(s))))))) {
            best = h;
            s = t;
            loss = l;
          }
        }
        if (s < 0) break;
        Job* j = queue_.front();
        queue_.pop_front();
        slot_used_[s] = true;
        j->g.slot = s;
        if (const int cap = m_.slot_capacity(s); j->g.p.max_open && cap > 0)
          j->g.p.max_new = std::min(j->g.p.max_new, cap - (int)j->g.prompt.size());
        j->g.st.max_new = j->g.p.max_new;
        j->started = false;
        active.push_back(j);
      }
    }
    if (maint) {
      try {
        maint->fn();
      } catch (const std::exception& e) {
        maint->error = e.what();
      }
      last_active = clk::now();
      std::lock_guard<std::mutex> lk(mu_);
      maint->done = true;
      maint->cv.notify_all();
      continue;
    }
    if (run_keepalive) {
      try {
        if (ka_fn) ka_fn();
        else m_.keepalive();
        gen_.record_keepalive();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[telemetry] keepalive pulse failed: %s\n", e.what());
      }
      last_active = clk::now();
      continue;
    }
    if (active.empty()) {
      gen_.prefix_tick();
      continue;
    }
    last_active = clk::now();
    try {
      gen_.prefix_tick();
      // one decode round of every sequence past its prompt
      auto decode = [&] {
        std::vector<GenState*> dec;
        for (Job* j : active)
          if (j->g.prefilled && !j->g.done) dec.push_back(&j->g);
        // constrained requests take single-sequence rounds (per-row grammar masks)
        for (size_t i = 0; i < dec.size();)
          if (gen_.constrained(*dec[i]) && dec.size() > 1) { gen_.decode_round(*dec[i]); dec.erase(dec.begin() + i); }
          else i++;
        if (dec.size() == 1) gen_.decode_round(*dec[0]);
        else if (dec.size() > 1) {
          if (dec.size() > (size_t)m_.max_dec() / 2) dec.resize(m_.max_dec() / 2);
          gen_.decode_batched(dec);
        }
        last_decode = clk::now();
      };
      auto starved = [&] {   // sequences past their prompt have waited starve_ms_ for a decode round
        if (starve_ms_ < 0) return false;
        bool any = false;
        for (Job* j : active) any = any || (j->g.prefilled && !j->g.done);
        return any && std::chrono::duration<double, std::milli>(clk::now() - last_decode).count() >= starve_ms_;
      };
      // prefill first: a prompt chunk of every sequence still prefilling (newly admitted requests get their first
      // token soon, and sequences that start together decode in step: same-step rows share expert reads), and
      // decode rounds once no prompt is pending -- or, between chunks, once the decoding sequences have waited
      // starve_ms_: a long uncached prompt (70k tokens, ~44 s on GLM-5.3) must not silence every other stream for its
      // whole prefill (the idea of interleaving chunked prefill with decode: Agrawal et al., Sarathi-Serve, 2024)
      bool decoding = false;
      for (Job* j : active) decoding = decoding || (j->g.prefilled && !j->g.done);
      if (!decoding) last_decode = clk::now();
      bool prefilling = false;
      for (Job* j : active) {
        if (j->g.prefilled) continue;
        if (!j->started) { gen_.begin(j->g); j->started = true; }
        gen_.prefill_step(j->g, decoding ? interleave_chunk_ : 0);
        prefilling = true;
        if (starved()) decode();
      }
      if (!prefilling) decode();
    } catch (const std::exception& e) {   // fail every active request (the model state may be inconsistent)
      gen_.prefix_clear();
      std::lock_guard<std::mutex> lk(mu_);
      for (Job* j : active) { j->error = e.what(); j->g.done = true; j->g.prefilled = true; }
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < active.size();) {
      Job* j = active[i];
      if (j->g.prefilled && j->g.done) {
        if (j->error.empty()) {
          try {
            gen_.release(j->g);
          } catch (const std::exception& e) {
            j->error = e.what();
            gen_.prefix_clear();
          }
        }
        slot_used_[j->g.slot] = false;
        j->finished = true;
        j->cv.notify_all();
        active.erase(active.begin() + i);
      } else {
        i++;
      }
    }
  }
}

}  // namespace ve
