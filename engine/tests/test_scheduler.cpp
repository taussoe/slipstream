// Scheduler policy on a fake model (host only, no GPU): a long prompt arriving while another request decodes must not
// silence that request for its whole prefill (VE_DECODE_STARVE_MS), and short prompts keep prefill-first scheduling.
//   test_scheduler    (exit 0: pass)
// The fake model sleeps per step (PREFILL_ROW_US per prompt row, DECODE_MS per decode step) and always picks token 7.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/engram_store.h"
#include "core/expert_cache.h"
#include "core/radix_cache.h"
#include "fake_model.h"
#include "models/universal.h"
#include "runtime/ngram_draft.h"
#include "server/bpe_tokenizer.h"

using namespace ve;
using clk = std::chrono::steady_clock;

namespace {

using namespace ve_test;
constexpr int CHUNK = 1000;   // the fake model's default chunk (200 ms at its default 200 us per row)

GenParams params(int max_new) {
  GenParams p;
  p.max_new = max_new;
  p.draft = false;        // serial rounds: one token per decode step
  p.ignore_eos = true;
  return p;
}

struct Stream {   // a request's token callbacks: arrival times
  std::mutex mu;
  std::vector<clk::time_point> at;
  std::atomic<int> n{0};
  std::function<bool(const std::vector<int>&)> cb() {
    return [this](const std::vector<int>& t) {
      if (!t.empty()) {
        std::lock_guard<std::mutex> lk(mu);
        at.push_back(clk::now());
        n += (int)t.size();
      }
      return true;
    };
  }
  double longest_gap_ms(clk::time_point a, clk::time_point b) {   // within [a, b]
    std::lock_guard<std::mutex> lk(mu);
    double g = 0;
    clk::time_point prev = a;
    for (auto t : at) {
      if (t < a) continue;
      if (t > b) { g = std::max(g, std::chrono::duration<double, std::milli>(t - prev).count()); break; }
      g = std::max(g, std::chrono::duration<double, std::milli>(t - prev).count());
      prev = t;
    }
    return g;
  }
};

int fails = 0;
void expect(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) fails++;
}

// request A decodes; request B arrives with a prompt of `chunks` chunks. Returns A's longest silence during B's
// prefill (ms), B's time to first token (ms), and the model's call log.
struct Result { double gap_ms, ttft_ms; std::vector<std::string> log; };
Result long_prompt_during_decode(int chunks) {
  FakeModel m;
  Generator gen(m);
  Scheduler sch(m, gen);
  Stream a, b;
  std::thread ta([&] { sch.submit(std::vector<int>(10, 1), params(60 + chunks * 200 / DECODE_MS), a.cb()); });
  while (a.n < 20) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const clk::time_point t0 = clk::now();
  sch.submit(std::vector<int>(chunks * CHUNK, 2), params(1), b.cb());
  const clk::time_point t1 = b.at.empty() ? clk::now() : b.at.front();
  ta.join();
  Result r;
  r.gap_ms = a.longest_gap_ms(t0, t1);
  r.ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::lock_guard<std::mutex> lk(m.mu);
  r.log = m.log;
  return r;
}

// the slot a request was prefilled in (the last prompt chunk in the log)
int last_prefill_slot(FakeModel& m) {
  std::lock_guard<std::mutex> lk(m.mu);
  for (auto it = m.log.rbegin(); it != m.log.rend(); ++it)
    if ((*it)[0] == 'p') return std::atoi(it->c_str() + 1);
  return -1;
}

// four slots hold cached prompts of 60k (the least recently used), 4k, 8k and 6k tokens; a new 5k prompt shares none
// of them: it must take the 4k slot (the cheapest to rebuild), not the 60k one (the Glyph log of 2026-10-22: a 4,983-token
// request took the slot of a 76k conversation because that slot was the least recently used)
void slot_choice_by_rebuild_cost() {
  FakeModel m;
  m.chunk = 4096; m.row_us = 0; m.snaps = 8;
  Generator gen(m);
  gen.calibrate();
  Scheduler sch(m, gen);
  Stream s;
  const int sizes[4] = {60000, 4000, 8000, 6000};
  for (int i = 0; i < 4; i++) sch.submit(std::vector<int>(sizes[i], 100 + i), params(1), s.cb());
  sch.submit(std::vector<int>(5000, 200), params(1), s.cb());
  const int slot = last_prefill_slot(m);
  std::printf("rebuild cost: the 5k prompt took slot %d\n", slot);
  expect(slot == 1, "slot_choice_by_rebuild_cost: the slot that is cheapest to rebuild is given away");
}

// a model whose chunk must stop short of its window (Qwen pads a chunk's rows: Model::prefill_fit) gets prompt chunks
// no longer than it allows, and the whole prompt still goes through
void prefill_fit_shortens_chunks() {
  FakeModel m;
  m.row_us = 0; m.fit_rows = 300;
  Generator gen(m);
  Scheduler sch(m, gen);
  Stream s;
  sch.submit(std::vector<int>(2000, 3), params(1), s.cb());
  std::lock_guard<std::mutex> lk(m.mu);
  int total = 0, longest = 0;
  for (int r : m.prompt_rows) { total += r; longest = std::max(longest, r); }
  std::printf("prefill_fit 300: %zu chunks, longest %d, %d rows\n", m.prompt_rows.size(), longest, total);
  expect(longest <= 300 && total == 2000 && s.n == 1, "prefill_fit: chunks fit, the prompt is complete");
}

// Slow-state telemetry + GB/s accounting + idle keep-alive pulse on a fake model (no GPU).
struct SlowFakeModel : FakeModel {
  std::atomic<int> decode_ms{10};
  std::atomic<int> ka_count{0};
  size_t decode_bytes() const override { return 2000000000ULL; }   // 2.0 GB/step -> 200 GB/s at 10 ms
  void keepalive() override { ka_count++; }
  const float* step(const std::vector<int>& tokens, int pos0) override {
    const int d = decode_ms.load();
    if (tokens.size() <= (size_t)max_r() && d > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(d));
    const int saved = row_us;
    row_us = 0;
    const float* r = FakeModel::step(tokens, pos0);
    row_us = saved;
    return r;
  }
};

void telemetry_slow_state_and_keepalive() {
  setenv("VE_SLOW_RATIO", "1.6", 1);
  setenv("VE_KEEPALIVE_IDLE_S", "0.08", 1);
  SlowFakeModel m;
  m.row_us = 0;
  Generator gen(m);
  gen.calibrate();
  Telemetry t0 = gen.telemetry();
  expect(t0.best_r1_ms > 5.0 && t0.eff_gb_s > 50.0 && !t0.slow_state,
         "telemetry: calibrate records fast baseline and eff_gb_s");

  Scheduler sch(m, gen);
  Stream s;
  // Fast decode request
  m.decode_ms = 10;
  GenStats st_fast = sch.submit(std::vector<int>(8, 1), params(4), s.cb());
  Telemetry t_fast = gen.telemetry();
  expect(st_fast.slow_steps == 0 && !t_fast.slow_state && t_fast.total_decode_steps >= 3,
         "telemetry: fast steps do not trigger slow_state");

  // Simulate GB10 hidden slow state (~3x slower: 30 ms vs 10 ms baseline)
  m.decode_ms = 30;
  GenStats st_slow = sch.submit(std::vector<int>(8, 2), params(4), s.cb());
  Telemetry t_slow = gen.telemetry();
  expect(st_slow.slow_steps >= 2 && t_slow.slow_state && t_slow.slow_episodes >= 1,
         "telemetry: 3x slower steps flag slow_state and count slow_episodes");

  // Recover back to fast state
  m.decode_ms = 10;
  sch.submit(std::vector<int>(8, 3), params(4), s.cb());
  Telemetry t_rec = gen.telemetry();
  expect(!t_rec.slow_state && t_rec.eff_gb_s > t_slow.eff_gb_s,
         "telemetry: returning to fast steps clears slow_state and restores eff_gb_s");

  // Idle keep-alive pulse fires after VE_KEEPALIVE_IDLE_S without active requests
  std::this_thread::sleep_for(std::chrono::milliseconds(160));
  Telemetry t_ka = gen.telemetry();
  expect(m.ka_count.load() >= 1 && t_ka.keepalive_pulses >= 1,
         "keepalive: idle pulse fires when scheduler is idle");
  unsetenv("VE_KEEPALIVE_IDLE_S");
  unsetenv("VE_SLOW_RATIO");
}

// Adaptive prefill/decode interleaving: VE_INTERLEAVE_CHUNK caps incoming prompt chunks while another slot decodes.
void interleave_chunk_caps_long_prefill_gap() {
  setenv("VE_DECODE_STARVE_MS", "20", 1);
  setenv("VE_INTERLEAVE_CHUNK", "250", 1);
  FakeModel m;
  m.chunk = 2000;   // without interleaving cap, 1 chunk = 400 ms stall
  Generator gen(m);
  Scheduler sch(m, gen);
  Stream a, b;
  std::thread ta([&] { sch.submit(std::vector<int>(10, 1), params(50), a.cb()); });
  while (a.n < 15) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const clk::time_point t0 = clk::now();
  sch.submit(std::vector<int>(1000, 2), params(1), b.cb());
  const clk::time_point t1 = b.at.empty() ? clk::now() : b.at.front();
  ta.join();
  const double gap = a.longest_gap_ms(t0, t1);
  std::lock_guard<std::mutex> lk(m.mu);
  int max_chunk = 0;
  for (int r : m.prompt_rows) max_chunk = std::max(max_chunk, r);
  std::printf("interleave chunk 250: max chunk %d rows, A's longest silence %.0f ms\n", max_chunk, gap);
  expect(max_chunk <= 250 && gap < 220.0, "interleave_chunk: caps prefill chunk and keeps decode latency low");
  unsetenv("VE_INTERLEAVE_CHUNK");
  unsetenv("VE_DECODE_STARVE_MS");
}

// Fase 9: 0-byte O(1) N-gram drafter + Cross-Request Radix-Tree KV-Cache (split, pin, LRU eviction).
void ngram_drafter_and_radix_cache() {
  NgramDrafter ng;
  std::vector<int> hist = {10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40, 50};
  int mlen = 0;
  std::vector<int> d = ng.draft(hist, 4, &mlen);
  expect(mlen == 5 && d.size() == 4 && d[0] == 60 && d[1] == 70 && d[2] == 80 && d[3] == 90,
         "ngram_draft: matches 5-gram suffix in O(1) and returns continuation");

  // Shared corpus fallback when active history has no match
  ng.seed_corpus({101, 102, 103, 104, 105, 106, 107});
  std::vector<int> h2 = {999, 101, 102, 103};
  std::vector<int> d2 = ng.draft(h2, 3, &mlen);
  expect(mlen == 3 && d2.size() == 3 && d2[0] == 104 && d2[2] == 106,
         "ngram_draft: falls back to shared repo corpus cleanly");

  // RadixCache: 4-token pages, split on divergence, pin protection, LRU eviction
  RadixCache rc(4);
  const std::vector<int> pA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const int nA = rc.insert(pA, {10, 11, 12});
  const std::vector<int> pB = {1, 2, 3, 4, 5, 6, 7, 8, 99, 98, 97, 96};
  const int nB = rc.insert(pB, {10, 11, 22});
  auto mA = rc.match_prefix(pA);
  auto mB = rc.match_prefix(pB);
  expect(mA.matched_tokens == 12 && mA.pages == std::vector<int>({10, 11, 12}), "radix: full match A after edge split");
  expect(mB.matched_tokens == 12 && mB.pages == std::vector<int>({10, 11, 22}), "radix: full match B after edge split");

  // Pin branch B -> evict_pages must evict leaf A (page 12) and never touch pinned pages 10, 11, 22
  rc.pin(nB);
  auto freed = rc.evict_pages(1);
  expect(freed.size() == 1 && freed[0] == 12, "radix: LRU evicts unpinned leaf A and preserves pinned shared prefix");
  (void)nA;
  rc.unpin(nB);
}

// Fase 10: Generalized EngramStore (NVMe async pread + .hot warm) + Hot/Cold MoE ExpertCache + lookahead prefetch.
void engram_and_nvme_expert_cache() {
  const std::string eng_path = "/tmp/ve_test_engram.bin";
  const std::string exp_path = "/tmp/ve_test_experts.bin";
  {
    std::ofstream f(eng_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> row(64);
    for (int r = 0; r < 64; r++) {
      std::fill(row.begin(), row.end(), (uint8_t)(r + 1));
      f.write(reinterpret_cast<const char*>(row.data()), row.size());
    }
  }
  EngramStore es;
  EngramStore::Config ec{eng_path, 64, 64, 3, 2, 2};
  expect(es.open(ec), "engram: opens flat NVMe backing table");
  std::vector<int> toks = {11, 22, 33, 44};
  std::vector<uint64_t> ids;
  es.hash_tokens(toks.data(), (int)toks.size(), ids);
  std::vector<uint8_t> buf(ids.size() * 64, 0);
  es.prefetch_async(toks, buf.data());
  es.wait();
  bool rows_ok = ids.size() == 8;
  for (size_t i = 0; i < ids.size() && rows_ok; i++) rows_ok = buf[i * 64] == (uint8_t)(ids[i] + 1);
  expect(rows_ok && es.save_hot_pages() && es.warm_hot_pages() > 0,
         "engram: async parallel pread matches exact rows and persists/warms .hot pages");
  es.close();

  // ExpertCache: 8 experts on NVMe (each 128 B), only 3 hot slots in unified memory
  {
    std::ofstream f(exp_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> ebuf(128);
    for (int e = 0; e < 8; e++) {
      std::fill(ebuf.begin(), ebuf.end(), (uint8_t)(0xA0 + e));
      f.write(reinterpret_cast<const char*>(ebuf.data()), ebuf.size());
    }
  }
  ExpertCache xc;
  expect(xc.init(exp_path, 3, 128), "expert_cache: initializes 3-slot hot pool");
  for (int e = 0; e < 8; e++) xc.register_expert(0, e, {(uint64_t)e * 128, 128, e < 3 ? 35 : 25});

  int bits = 0;
  const uint8_t* p0 = xc.acquire(0, 0, &bits);
  expect(p0 && p0[0] == 0xA0 && bits == 35, "expert_cache: streams expert 0 (3.5 bpw) on miss");
  xc.unpin(0, 0);
  // Lookahead prefetch expert 5 in background, then acquire -> should count as a prefetch hit!
  xc.prefetch_async(0, {5});
  const uint8_t* p5 = xc.acquire(0, 5, &bits);
  expect(p5 && p5[0] == 0xA5 && bits == 25 && xc.stats().prefetch_hits >= 1,
         "expert_cache: lookahead prefetch turns cold expert 5 (2.5 bpw) into a cache hit");
  xc.unpin(0, 5);
  xc.close();
  std::remove(eng_path.c_str());
  std::remove((eng_path + ".hot").c_str());
  std::remove(exp_path.c_str());
}

// Fase 12: UniversalSpec HF parser + 64 GB / 128 GB Spark deployment planner (auto-enabling NVMe ExpertCache).
void universal_spec_and_spark_planner() {
  const Json cfg = Json::parse(
      "{\"model_type\":\"mixtral\",\"num_hidden_layers\":64,\"hidden_size\":4096,\"vocab_size\":32000,"
      "\"num_attention_heads\":32,\"num_key_value_heads\":8,\"intermediate_size\":14336,"
      "\"num_local_experts\":128,\"num_experts_per_tok\":4,\"moe_intermediate_size\":4096}");
  const auto spec = ve::models::parse_hf_config(cfg, 1);
  expect(spec.model_type == "mixtral" && spec.moe_experts == 128 && spec.moe_topk == 4,
         "universal: parses HF MoE config.json accurately");
  // On 1x 64 GB Spark, this ~155 GB MoE must auto-activate Hot/Cold NVMe ExpertCache without OOM
  const auto p64 = ve::models::plan_spark_deployment(spec, 64.0, 1, 65536);
  expect(p64.use_nvme_expert_cache && p64.hot_experts_per_layer >= 4 && p64.cold_experts_per_layer > 0 &&
         p64.est_weights_gb < 59.0,
         "universal: 64 GB Spark planner auto-enables NVMe Hot/Cold ExpertCache for >64 GB MoE");
  // On 2x 128 GB Spark, the same model fits fully in LPDDR5x without NVMe offloading
  const auto p256 = ve::models::plan_spark_deployment(spec, 128.0, 2, 65536);
  expect(!p256.use_nvme_expert_cache && p256.max_context == 65536,
         "universal: 2x128 GB Spark planner keeps entire MoE resident with 64k context");
}

// Fase 7: Slow-state recovery callback fires when GB10 enters slow state.
void slow_state_recovery_callback() {
  setenv("VE_SLOW_RATIO", "1.6", 1);
  SlowFakeModel m;
  m.row_us = 0;
  m.decode_ms = 10;
  Generator gen(m);
  gen.calibrate();
  std::atomic<int> recoveries{0};
  gen.set_slow_recover([&] { recoveries++; });
  Scheduler sch(m, gen);
  Stream s;
  sch.submit(std::vector<int>(8, 1), params(3), s.cb());
  m.decode_ms = 30;
  sch.submit(std::vector<int>(8, 2), params(3), s.cb());
  expect(recoveries.load() == 1, "slow_state: fires throttled GB10 wake-up recovery burst exactly once");
  unsetenv("VE_SLOW_RATIO");
}

// Tier 6: Pure C++17 Hugging Face tokenizer.json BPE encoder/decoder + special tokens + ChatML formatting.
void cpp17_bpe_tokenizer_roundtrip() {
  ve::server::BpeTokenizer tok;
  const std::string mini_tok = R"({
    "model": {
      "vocab": {
        "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6,
        "\u0120": 7, "w": 8, "r": 9, "d": 10, "\u0120w": 11, "\u0120world": 12, "!": 13
      },
      "merges": ["h e", "l l", "he ll", "hell o", ["\u0120", "w"], ["\u0120w", "orld"]]
    },
    "added_tokens": [
      {"id": 14, "content": "<|im_start|>", "special": true},
      {"id": 15, "content": "<|im_end|>", "special": true}
    ]
  })";
  expect(tok.load_from_json_string(mini_tok) && tok.vocab_size() == 16 && tok.eos_id() == 15,
         "bpe_tokenizer: parses HF tokenizer.json vocab, string+array merges, and special tokens");
  const auto ids = tok.encode("<|im_start|>he ll!<|im_end|>");
  expect(!ids.empty() && ids.front() == 14 && ids.back() == 15,
         "bpe_tokenizer: preserves special tokens during encoding");
  const std::string dec = tok.decode(ids, true);
  expect(dec == "he ll!", "bpe_tokenizer: byte-level decode round-trips cleanly without special tokens");
  const std::string chat = tok.format_chat({{"user", "hi"}});
  expect(chat.find("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n") == 0,
         "bpe_tokenizer: formats ChatML template natively");
}

}  // namespace

int main() {
  slot_choice_by_rebuild_cost();
  prefill_fit_shortens_chunks();
  telemetry_slow_state_and_keepalive();
  interleave_chunk_caps_long_prefill_gap();
  ngram_drafter_and_radix_cache();
  engram_and_nvme_expert_cache();
  universal_spec_and_spark_planner();
  slow_state_recovery_callback();
  cpp17_bpe_tokenizer_roundtrip();
  // a 10-chunk prompt (2 s) while A decodes: A hears something at least once per chunk (+ the starvation bound)
  setenv("VE_DECODE_STARVE_MS", "100", 1);
  {
    const Result r = long_prompt_during_decode(10);
    std::printf("long prompt, starve bound 100 ms: A's longest silence %.0f ms, B's first token after %.0f ms\n",
                r.gap_ms, r.ttft_ms);
    expect(r.gap_ms < 450, "a decoding request is not silent for a whole long prefill");
    expect(r.ttft_ms < 2000 * 1.15, "the long prompt's first token is late by at most 15%");
  }
  // the default bound (2 s) keeps prefill-first for short prompts: a 3-chunk (600 ms) prompt runs its chunks back to back
  unsetenv("VE_DECODE_STARVE_MS");
  {
    const Result r = long_prompt_during_decode(3);
    std::string seq;
    for (const auto& s : r.log) if (seq.empty() || seq.back() != s[0]) seq += s[0];
    std::printf("short prompt, default bound: call pattern %s\n", seq.c_str());
    int first = -1, last = -1;
    for (int i = 0; i < (int)r.log.size(); i++)
      if (r.log[i][0] == 'p' && r.log[i] != r.log[0]) { if (first < 0) first = i; last = i; }
    bool contiguous = first >= 0;
    for (int i = first; contiguous && i <= last; i++) contiguous = r.log[i][0] == 'p';
    expect(contiguous && last - first == 2, "a short prompt's chunks run back to back (prefill-first)");
  }
  // VE_DECODE_STARVE_MS=-1: the old policy, every prompt chunk before any decode round
  setenv("VE_DECODE_STARVE_MS", "-1", 1);
  {
    const Result r = long_prompt_during_decode(10);
    std::printf("long prompt, prefill-first (-1): A's longest silence %.0f ms\n", r.gap_ms);
    expect(r.gap_ms > 1800, "-1 keeps prefill-first: A waits for the whole prefill");
  }
  std::printf(fails ? "test_scheduler: %d FAILED\n" : "test_scheduler: all tests pass\n", fails);
  return fails ? 1 : 0;
}
