// Pool-owned prefix cache (host only, no GPU): the KV page bookkeeping (core/kv_pages.h) that Glm5 and the fake model
// share, and the generator's sequence index on the fake model.
//   test_prefix_pool    (exit 0: pass)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/kv_pages.h"
#include "fake_model.h"

using namespace ve;
using namespace ve_test;

namespace {

constexpr int PG = 512;
std::atomic<int> fails{0};
void expect(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) fails++;
}

// a slot that wrote positions [0, end) in one step
void fill(KvPages& kv, int slot, int end) {
  std::vector<char> d(8, 0);
  kv.reserve({{slot, 0, end}}, d);
}

void park_releases_past_n() {
  KvPages kv;
  kv.init(64, 5, PG);
  kv.pool = true;
  fill(kv, 0, 5000);   // 10 pages
  const int before = kv.free_pages();
  std::vector<char> d(5, 0);
  kv.park(0, 1, 3000, d);
  expect(kv.seq_pages(1) == 6 && kv.free_pages() == before + 4 && kv.table(0).empty() && d[0],
         "park_releases_past_n: the sequence keeps the pages of [0, n), the rest are free, the slot is empty");
}

void map_shares_and_copies_edges() {
  KvPages kv;
  kv.init(64, 5, PG);
  kv.pool = true;
  fill(kv, 0, 5000);
  std::vector<char> d(5, 0);
  kv.park(0, 1, 3000, d);
  const std::vector<int> src = kv.seq_table(1);
  const auto cp = kv.map(2, 1, 3000, false, d);
  const auto& t = kv.table(2);
  bool shared = t.size() == 6;
  for (int i = 0; shared && i < 5; i++) shared = t[i] == src[i] && kv.ref(t[i]) == 2;
  expect(shared, "map_shares_and_copies_edges: full pages below the page of n - 1 are shared (ref 2)");
  expect(cp.size() == 1 && cp[0].src == src[5] && cp[0].dst == t[5] && kv.ref(t[5]) == 1 && kv.ref(src[5]) == 1,
         "map_shares_and_copies_edges: the page holding n - 1 and n is copied");
  expect(kv.writable(2, 2999, 3200) && !kv.writable(2, 2000, 2100), "map_shares_and_copies_edges: writable from n - 1");
  expect(kv.ext(2) == 3000 && d[2], "map_shares_and_copies_edges: the slot's extent is n");
  // page-aligned n: the page of n - 1 is the last mapped one, the page of n is a fresh one (no copy needed for it)
  fill(kv, 3, 2048);
  kv.park(3, 2, 2048, d);
  const auto cp2 = kv.map(4, 2, 2048, false, d);
  expect(cp2.size() == 1 && kv.table(4).size() == 4 && kv.ref(kv.table(4)[3]) == 1 && kv.ref(kv.table(4)[2]) == 2,
         "map_shares_and_copies_edges: page-aligned n copies the page of n - 1 (the MTP row writes there)");
}

void map_move_hands_over() {
  KvPages kv;
  kv.init(64, 5, PG);
  kv.pool = true;
  fill(kv, 0, 5000);
  std::vector<char> d(5, 0);
  kv.park(0, 1, 5000, d);
  const std::vector<int> src = kv.seq_table(1);
  const int fr = kv.free_pages();
  const auto cp = kv.map(1, 1, 3000, true, d);
  expect(cp.empty() && !kv.has(1) && kv.table(1).size() == 6 && kv.table(1)[5] == src[5] && kv.free_pages() == fr + 4,
         "map_move_hands_over: a moved sequence's pages go to the slot without copies; its pages past n are freed");
}

void cut_drops_refs() {
  KvPages kv;
  kv.init(64, 5, PG);
  kv.pool = true;
  fill(kv, 0, 5000);
  std::vector<char> d(5, 0);
  kv.park(0, 1, 5000, d);
  kv.map(1, 1, 3000, false, d);   // slot 1 shares pages 0..4
  const int fr = kv.free_pages();
  kv.cut(1, 0);
  expect(!kv.has(1) && kv.free_pages() == fr + 5 && kv.ref(kv.table(1)[0]) == 1,
         "cut_drops_refs: shared pages only lose a ref, the sequence's own pages are freed");
}

void order_taken_when_dry() {
  KvPages kv;
  kv.init(20, 5, PG);
  kv.pool = true;
  std::vector<char> d(5, 0);
  fill(kv, 0, 4096);   // 8 pages
  kv.park(0, 1, 4096, d);
  fill(kv, 1, 4096);   // 8 pages
  kv.park(1, 2, 4096, d);
  kv.set_order({{2, 0}, {1, 1024}, {1, 0}});
  fill(kv, 2, 7680);   // 15 pages: 4 free + seq 2's 8 + 3 of seq 1's
  const auto ev = kv.take_evicted();
  expect(ev.size() == 2 && ev[0] == std::make_pair(2, 0) && ev[1] == std::make_pair(1, 1024) && !kv.has(2) &&
             kv.seq_pages(1) == 2,
         "order_taken_when_dry: order steps are taken from the front until the step fits");
}

void running_slot_never_evicted() {
  KvPages kv;
  kv.init(20, 5, PG);
  kv.pool = true;
  fill(kv, 0, 5120);   // slot 0 runs (between prompt chunks): 10 pages
  const std::vector<int> t0 = kv.table(0);
  bool threw = false;
  try {
    fill(kv, 1, 6144);   // 12 pages: only 10 are free
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("KV pool full") != std::string::npos;
  }
  expect(threw && kv.table(0) == t0, "running_slot_never_evicted: a full pool fails the step, the other slot keeps its pages");
}

void pinned_not_evicted() {
  KvPages kv;
  kv.init(20, 5, PG);
  kv.pool = true;
  std::vector<char> d(5, 0);
  fill(kv, 0, 4096);
  kv.park(0, 1, 4096, d);
  fill(kv, 1, 4096);
  kv.park(1, 2, 4096, d);
  kv.pin(2, true);
  kv.set_order({{2, 0}, {1, 0}});
  fill(kv, 2, 6144);   // 12 pages: 4 free + seq 1's 8
  expect(kv.has(2) && !kv.has(1), "pinned_not_evicted: a pinned sequence is skipped by the eviction order");
}

void old_mode_lru_slot() {
  KvPages kv;
  kv.init(20, 5, PG);
  fill(kv, 0, 4096);
  fill(kv, 1, 4096);
  fill(kv, 2, 6144);   // 12 pages: 4 free + the least recently used slot 0's 8
  expect(kv.table(0).empty() && kv.ext(0) == 0 && kv.table(1).size() == 8,
         "old_mode_lru_slot: without pool mode the least recently used slot outside the step is released (as before)");
}

void clear_releases_all() {
  KvPages kv;
  kv.init(20, 5, PG);
  kv.pool = true;
  std::vector<char> d(5, 0);
  fill(kv, 0, 4096);
  kv.park(0, 1, 4096, d);
  fill(kv, 1, 1024);
  kv.clear(d);
  expect(kv.free_pages() == 20 && !kv.has(1) && kv.table(1).empty(), "clear_releases_all");
}


// ---- the generator's sequence index (pool mode) on the fake model
std::vector<int> conv(int seed, int n) {   // a conversation's tokens (distinct per seed)
  std::vector<int> v(n);
  for (int i = 0; i < n; i++) v[i] = seed * 1000003 + i;
  return v;
}
std::vector<int> head(const std::vector<int>& v, int n) { return std::vector<int>(v.begin(), v.begin() + n); }
std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

struct Rig {   // a fake model in pool mode (or not), its generator and scheduler; disk: a prefix cache directory
  FakeModel m;
  Generator gen;
  std::unique_ptr<Scheduler> sch;
  explicit Rig(bool pool, int pages = 8192, const std::string& disk = "") : m(pages), gen(m) {
    m.chunk = 4096; m.row_us = 0; m.snaps = 24; m.kv.pool = pool; m.disk_dir = disk;
    gen.calibrate();
    sch = std::make_unique<Scheduler>(m, gen);
  }
  void stop() { sch.reset(); gen.prefix_flush(); }   // as the C API's shutdown
  GenStats run(const std::vector<int>& prompt, GenParams p = GenParams{}) {
    p.max_new = 1; p.draft = false; p.ignore_eos = true;
    return sch->submit(prompt, p, [](const std::vector<int>&) { return true; });
  }
  void parallel(const std::vector<std::vector<int>>& prompts) {   // a request that fails fails the test
    std::vector<std::thread> th;
    for (const auto& q : prompts)
      th.emplace_back([this, q] {
        try { run(q); } catch (const std::exception& e) { std::printf("FAIL: a parallel request threw: %s\n", e.what()); fails++; }
      });
    for (auto& t : th) t.join();
  }
};

// the Glyph log of 2026-10-22: a conversation grows, other requests use every slot, the conversation comes back
int churn(bool pool) {
  Rig r(pool);
  const std::vector<int> a = conv(1, 61000);
  r.run(head(a, 20000));
  r.run(head(a, 40000));
  r.run(head(a, 60000));
  r.run(conv(2, 5000));
  r.m.row_us = 50;   // 0.37 s per prompt: the four run at the same time, one in each slot
  r.parallel({conv(3, 7400), conv(4, 7400), conv(5, 7400), conv(6, 7400)});
  r.m.row_us = 0;
  return r.run(a).cached_tokens;
}

void churn_restores() {
  const int c = churn(true);
  std::printf("churn, pool mode: the conversation's next turn restores %d of 61000\n", c);
  expect(c == 60000, "churn_restores: a conversation whose slot was used by others restores its last prompt");
}

void pool_off_is_old_path() {
  setenv("VE_PREFIX_POOL", "0", 1);
  const int c = churn(false);
  unsetenv("VE_PREFIX_POOL");
  std::printf("churn, pool off: the conversation's next turn restores %d of 61000\n", c);
  expect(c == 0, "pool_off_is_old_path: without pool mode four parallel requests take its slot (as before)");
}

void branch_snapshot() {
  Rig r(true);
  const std::vector<int> a = conv(1, 60000);
  r.run(a);
  r.run(cat(head(a, 40000), conv(2, 5000)));   // parts from a at 40000: a snapshot is taken there
  const int c = r.run(cat(head(a, 40000), conv(3, 3000))).cached_tokens;
  std::printf("branch: a second prompt that parts at 40000 restores %d\n", c);
  expect(c == 40000, "branch_snapshot: the next prompt that parts at a branch point restores exactly there");
}

void share_two_at_once() {
  Rig r(true);
  const std::vector<int> a = conv(1, 30000);
  r.run(a);
  std::vector<GenStats> st(2);
  std::string err;
  auto one = [&](int k, int seed) {
    try { st[k] = r.run(cat(a, conv(seed, 2000))); } catch (const std::exception& e) { err = e.what(); }
  };
  r.m.row_us = 100;   // 0.2 s per 2000-row tail: the second starts while the first runs
  std::thread t0(one, 0, 2), t1(one, 1, 3);
  t0.join(); t1.join();
  r.m.row_us = 0;
  const int c = r.run(cat(a, conv(4, 1000))).cached_tokens;
  std::printf("share: two at once restore %d / %d, a third %d%s%s\n", st[0].cached_tokens, st[1].cached_tokens, c,
              err.empty() ? "" : "; threw: ", err.c_str());
  expect(err.empty() && st[0].cached_tokens == 30000 && st[1].cached_tokens == 30000 && c == 30000,
         "share_two_at_once: requests share a sequence's pages (no shared page is written)");
}

void evicted_then_begin() {
  Rig r(true, 200);   // 102,400 positions
  const std::vector<int> a = conv(1, 60000);
  r.run(a);
  r.run(conv(2, 80000));   // needs most of the pool: a's pages go
  const int c = r.run(cat(a, conv(3, 1000))).cached_tokens;
  std::printf("evicted: the conversation restores %d after its pages were taken\n", c);
  expect(c == 0, "evicted_then_begin: an evicted sequence is not mapped");
}

void clear_after_error() {
  Rig r(true);
  const std::vector<int> a = conv(1, 20000);
  r.run(a);
  r.m.throw_steps = 1;
  bool threw = false;
  try { r.run(conv(2, 5000)); } catch (const std::exception&) { threw = true; }
  const int c = r.run(cat(a, conv(3, 1000))).cached_tokens;
  bool cleared = false;
  for (const auto& k : r.m.calls) cleared = cleared || k.first == "clear";
  expect(threw && cleared && c == 0, "clear_after_error: a model error drops every sequence on the model");
}

void client_gone_mid_prefill() {
  Rig r(true);
  const std::vector<int> a = conv(1, 50000);
  GenParams p;
  p.max_new = 1; p.draft = false; p.ignore_eos = true; p.snap_at = 20000;
  int empties = 0;
  r.sch->submit(a, p, [&](const std::vector<int>& t) { return !t.empty() || ++empties < 6; });   // gone after 24096
  const int c = r.run(a).cached_tokens;
  std::printf("client gone: the prompt again restores %d\n", c);
  expect(c == 20000, "client_gone_mid_prefill: an abandoned prompt parks up to its last snapshot");
}

// ---- the disk tier (pool mode)
std::string temp_dir() {
  char t[] = "/tmp/vepc_test_XXXXXX";
  return mkdtemp(t);
}
void disk_env() { setenv("VE_PREFIX_DISK_MIN", "1000", 1); setenv("VE_PREFIX_DISK_IDLE", "1", 1); }

void idle_seq_written() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 8192, dir);
  const std::vector<int> a = conv(1, 26000);
  r.run(head(a, 20000));
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));
  r.run(head(a, 25000));
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));
  std::vector<std::vector<int>> w;
  { std::lock_guard<std::mutex> lk(r.m.mu); w = r.m.writes; }
  for (const auto& x : w) std::printf("write: seq %d entry %d from %d n %d async %d\n", x[0], x[1], x[2], x[3], x[4]);
  expect(w.size() == 2 && w[0][2] == 0 && w[0][3] == 20000 && w[1][1] == w[0][1] && w[1][2] == 20000 &&
             w[1][3] == 25000 && w[0][4] == 1,
         "idle_seq_written: an idle sequence is written in the background, and appended to as it grows");
  r.stop();
}

void restart_loads() {
  disk_env();
  const std::string dir = temp_dir();
  const std::vector<int> a = conv(1, 26000);
  {
    Rig r(true, 8192, dir);
    r.run(head(a, 25000));
    r.stop();   // shutdown writes it
  }
  Rig r(true, 8192, dir);
  const int c = r.run(a).cached_tokens;
  std::printf("restart: the conversation restores %d from disk\n", c);
  expect(c == 25000, "restart_loads: after a restart the next turn restores from disk");
  r.stop();
}

void flush_on_shutdown() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 8192, dir);
  r.run(conv(1, 20000));   // not idle long enough to be written
  r.stop();
  bool sync = false;
  for (const auto& x : r.m.writes) sync = sync || (x[3] == 20000 && x[4] == 0);
  expect(sync, "flush_on_shutdown: shutdown writes a sequence that is behind");
}

void evict_on_disk_first() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 200, dir);   // 102,400 positions
  const std::vector<int> a = conv(1, 31000), b = conv(2, 31000);
  r.run(head(a, 30000));
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));   // a is written
  r.run(head(b, 30000));                                          // b is not
  r.run(conv(3, 50000));   // needs part of a's or b's pages
  const int cb = r.run(b).cached_tokens, ca = r.run(a).cached_tokens;
  bool loaded = false;
  for (const auto& k : r.m.calls) loaded = loaded || k.first == "load";
  std::printf("evict on disk first: b restores %d from memory, a %d (from disk: %d)\n", cb, ca, (int)loaded);
  expect(cb == 30000 && ca == 30000 && loaded, "evict_on_disk_first: a sequence that is on disk gives way first");
  r.stop();
}

// a sequence on disk is cut back (pool pressure) and a prompt that parts below its old end takes it over: the entry
// must not be appended to from the old end (its pages there belong to the old branch)
void disk_append_after_cut() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 200, dir);   // 102,400 positions
  const std::vector<int> a = conv(1, 40000);
  r.run(head(a, 30000));
  r.run(a);                                                        // snapshots at 30000 and 40000
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));   // written: positions [0, 40000)
  r.run(conv(5, 70000));                                           // the pool cuts a back to 30000
  r.run(cat(head(a, 35000), conv(6, 15000)));                      // parts at 35000, takes a over, grows to 50000
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));
  std::vector<std::vector<int>> w;
  { std::lock_guard<std::mutex> lk(r.m.mu); w = r.m.writes; }
  for (const auto& x : w) std::printf("write: seq %d entry %d from %d n %d\n", x[0], x[1], x[2], x[3]);
  const std::vector<int>* g = nullptr;   // the write of the grown branch
  for (const auto& x : w) if (x[3] == 50000) g = &x;
  expect(!w.empty() && g && ((*g)[2] <= 30000 || (*g)[1] != w[0][1]),
         "disk_append_after_cut: a sequence cut below its disk extent does not append another branch to its entry");
  r.stop();
}

// a disk load that evicts the memory snapshot it was preferred over, then fails: the prompt still runs
void failed_load_after_eviction() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 200, dir);
  const std::vector<int> a = conv(1, 31000);
  r.run(head(a, 30000));
  std::this_thread::sleep_for(std::chrono::milliseconds(1600));   // a on disk
  r.run(head(a, 20000));                                           // b: a prefix of a, its own snapshot at 20000
  r.run(conv(5, 55000));                                           // evicts a (on disk) from memory
  r.m.fail_load = true;
  const int c = r.run(a).cached_tokens;                            // prefers a's entry; its load evicts b, then fails
  std::printf("failed load: restores %d\n", c);
  expect(c == 0, "failed_load_after_eviction: a failed disk load falls back to a prefill");
  r.stop();
}

// pool pressure while the only evictable sequence is being written: the write is waited for, not the server stopped
void pressure_during_write() {
  disk_env();
  const std::string dir = temp_dir();
  Rig r(true, 200, dir);
  r.m.writer_ms = 1500;
  r.run(conv(1, 60000));
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // its write runs now
  const int n = r.run(conv(2, 80000)).prompt_tokens;
  expect(n == 80000, "pressure_during_write: a prompt that needs a sequence being written waits for the write");
  r.stop();
}
// ---- the disk tier without pool mode (DeepSeek-V4.1): snapshots go to disk per slot
int count_entries(const std::string& dir) {
  int n = 0;
  std::error_code ec;
  for (const auto& de : std::filesystem::directory_iterator(dir, ec)) n += de.path().extension() == ".tok";
  return n;
}

// the router log of 2026-11-02: an agent session grew in slot 0 to 116k tokens, only ever appending (never written:
// no other prompt took the slot), then the server died (no flush); after the restart it prefilled all of it again
void crash_recovers_from_checkpoint() {
  disk_env();
  setenv("VE_PREFIX_DISK_STEP", "5000", 1);
  const std::string dir = temp_dir();
  const std::vector<int> a = conv(1, 31000);
  {
    Rig r(false, 8192, dir);
    for (int n : {20000, 22000, 26000, 30000}) r.run(head(a, n));
    for (const auto& x : r.m.saves) std::printf("checkpoint: snapshot %d entry %d n %d\n", x[0], x[1], x[2]);
    expect(r.m.saves.size() == 2 && r.m.saves[0][2] == 20000 && r.m.saves[1][2] == 26000 && count_entries(dir) == 1,
           "crash_recovers_from_checkpoint: a growing conversation is written every VE_PREFIX_DISK_STEP tokens, "
           "the checkpoint it supersedes dropped");
  }   // gone without prefix_flush (a crash)
  Rig r(false, 8192, dir);
  const int c = r.run(a).cached_tokens;
  std::printf("crash: the conversation restores %d from disk\n", c);
  expect(c == 26000, "crash_recovers_from_checkpoint: after a crash the next turn restores the last checkpoint");
  unsetenv("VE_PREFIX_DISK_STEP");
}

// entries found at start count by their files' times on the system clock: a cap that is reached evicts the oldest
// entry, not the ones this run wrote (libstdc++'s file clock has another epoch: every entry found looked newest)
void restart_lru_keeps_new() {
  disk_env();
  setenv("VE_PREFIX_DISK_STEP", "0", 1);       // written at shutdown only
  setenv("VE_PREFIX_DISK_GB", "0.0002", 1);   // 200 kB: two entries of 20000 tokens (80 kB of key each)
  const std::string dir = temp_dir();
  const std::vector<int> x = conv(1, 20000), y = conv(2, 20000), z = conv(3, 20000);
  {
    Rig r(false, 8192, dir);
    r.run(x);
    r.stop();
  }
  std::error_code ec;
  for (const auto& de : std::filesystem::directory_iterator(dir, ec))   // x: written an hour ago
    std::filesystem::last_write_time(de.path(), std::filesystem::file_time_type::clock::now() - std::chrono::hours(1), ec);
  {
    Rig r(false, 8192, dir);
    r.run(y);
    r.run(z);
    r.stop();   // y, then z: past the cap, one entry goes
  }
  Rig r(false, 8192, dir);
  const int cy = r.run(cat(y, conv(4, 1000))).cached_tokens, cx = r.run(cat(x, conv(5, 1000))).cached_tokens;
  std::printf("restart lru: y restores %d, x %d\n", cy, cx);
  expect(cy == 20000 && cx == 0, "restart_lru_keeps_new: the cap evicts the old entry, not the one this run wrote");
  unsetenv("VE_PREFIX_DISK_STEP");
  unsetenv("VE_PREFIX_DISK_GB");
}

// the Glyph log of 2026-11-02 (no pool): each new turn of a 289K session sent the same history up to 286504 and a
// rewritten tail (its fold), while another conversation took the slot in between: with snapshots only at prompt ends
// (in memory and on disk) none prefixed the next prompt, which re-prefilled everything. The point where a prompt parts
// from a cached one is a snapshot, on disk too: the next prompt that parts there restores it after the slot is gone
void fold_branch_on_disk() {
  disk_env();
  const std::string dir = temp_dir();
  const std::vector<int> a = conv(1, 30000);
  {
    Rig r(false, 8192, dir);
    r.run(a);
    r.run(cat(head(a, 24000), conv(2, 4000)));   // parts from a at 24000
    std::printf("fold: saves at");
    for (const auto& x : r.m.saves) std::printf(" %d", x[2]);
    std::printf("\n");
  }   // gone without prefix_flush (the slot taken, a crash): disk only
  Rig r(false, 8192, dir);
  const int c = r.run(cat(head(a, 24000), conv(3, 3000))).cached_tokens;
  std::printf("fold: the next prompt that parts at 24000 restores %d from disk\n", c);
  expect(c == 24000, "fold_branch_on_disk: the branch point of a rewritten tail is on disk");
}
}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  auto run = [](const char* name, void (*f)()) {   // a test that throws fails (the others still run)
    try { f(); } catch (const std::exception& e) { std::printf("FAIL: %s threw: %s\n", name, e.what()); fails++; }
  };
  run("park_releases_past_n", park_releases_past_n);
  run("map_shares_and_copies_edges", map_shares_and_copies_edges);
  run("map_move_hands_over", map_move_hands_over);
  run("cut_drops_refs", cut_drops_refs);
  run("order_taken_when_dry", order_taken_when_dry);
  run("running_slot_never_evicted", running_slot_never_evicted);
  run("pinned_not_evicted", pinned_not_evicted);
  run("old_mode_lru_slot", old_mode_lru_slot);
  run("clear_releases_all", clear_releases_all);
  run("churn_restores", churn_restores);
  run("pool_off_is_old_path", pool_off_is_old_path);
  run("branch_snapshot", branch_snapshot);
  run("share_two_at_once", share_two_at_once);
  run("evicted_then_begin", evicted_then_begin);
  run("clear_after_error", clear_after_error);
  run("client_gone_mid_prefill", client_gone_mid_prefill);
  run("idle_seq_written", idle_seq_written);
  run("restart_loads", restart_loads);
  run("flush_on_shutdown", flush_on_shutdown);
  run("evict_on_disk_first", evict_on_disk_first);
  run("disk_append_after_cut", disk_append_after_cut);
  run("failed_load_after_eviction", failed_load_after_eviction);
  run("pressure_during_write", pressure_during_write);
  run("crash_recovers_from_checkpoint", crash_recovers_from_checkpoint);
  run("restart_lru_keeps_new", restart_lru_keeps_new);
  run("fold_branch_on_disk", fold_branch_on_disk);
  std::printf(fails ? "test_prefix_pool: %d FAILED\n" : "test_prefix_pool: all tests pass\n", fails.load());
  return fails.load() ? 1 : 0;
}
