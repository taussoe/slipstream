#pragma once
// A host-only fake model for the scheduler / prefix-cache tests (no GPU): it sleeps per step (row_us per prompt row,
// DECODE_MS per decode step), always picks token 7, and records each prompt chunk ("p<slot>") and decode step ("d").
// Its KV pages hold the token of each position written there: a step after a restore checks that the slot's pages hold
// exactly what the restored snapshot saw (a restore over missing or stale pages throws).
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include "core/kv_pages.h"
#include "runtime/generator.h"

namespace ve_test {
using namespace ve;

constexpr int VOCAB = 64, DECODE_MS = 5;

class FakeModel : public Model {
 public:
  std::mutex mu;
  std::vector<std::string> log;   // "p<slot>" per prompt chunk, "d" per decode step
  std::vector<int> selected;      // every select_slot
  int chunk = 1000, row_us = 200;  // prefill chunk cap; sleep per prompt row (a 1000-row chunk: 200 ms)
  int snaps = 0;                  // prefix-cache snapshots (0: no prefix cache)
  KvPages kv;                     // pages of 512 positions; pool mode (kv.pool) with snapshots: sequences hold pages
  int throw_steps = 0;            // > 0: the next step throws (a model error), this many times
  std::vector<std::pair<std::string, int>> calls;   // seq_* calls: ("park" | "map" | "move" | "cut" | "clear", seq)
  bool fail_load = false;         // persist_load takes its pages, then fails (a short pages file)
  int writer_ms = 20;             // how long an async disk write takes
  int fit_rows = 0;               // > 0: prefill_fit caps a prompt chunk at this many rows (padding near the window's end)
  std::vector<int> prompt_rows;   // rows of every prompt chunk (steps of more than MAX_R rows)
  explicit FakeModel(int pages = 8192) : page_tok_((size_t)pages * 512, -1) {
    kv.init(pages, 5, 512);
    kv.on_dry = [this] {   // a disk write holds the only evictable sequence: wait for it
      if (pinned_ < 0) return false;
      if (writer_.joinable()) writer_.join();
      kv.pin(pinned_, false);
      pinned_ = -1;
      return true;
    };
  }
  int max_rows() const override { return chunk; }
  int prefill_fit(int, int n) const override { return fit_rows > 0 ? std::min(n, fit_rows) : n; }
  int slots() const override { return 4; }
  int slot() const override { return slot_; }
  void select_slot(int s) override { slot_ = s; std::lock_guard<std::mutex> lk(mu); selected.push_back(s); }
  void reset() override {}
  int vocab() const override { return VOCAB; }
  const float* step(const std::vector<int>& tokens, int pos0) override {
    if (throw_steps > 0) { throw_steps--; throw std::runtime_error("fake model error"); }
    rows_ = (int)tokens.size();
    std::vector<char> d;
    kv.reserve({{slot_, pos0, pos0 + rows_}}, d);
    write_rows(slot_, pos0, tokens);
    const bool prompt = rows_ > Model::MAX_R;
    record(prompt ? "p" + std::to_string(slot_) : "d");
    if (prompt) { std::lock_guard<std::mutex> lk(mu); prompt_rows.push_back(rows_); }
    std::this_thread::sleep_for(prompt ? std::chrono::microseconds((long long)row_us * rows_)
                                       : std::chrono::microseconds(DECODE_MS * 1000));
    return logits_.data();
  }
  void accept(int) override {}
  const float* step_multi(const std::vector<SeqRows>& segs) override {
    std::vector<KvPages::Need> need;
    for (auto& g : segs) need.push_back({g.slot, g.pos0, g.pos0 + (int)g.tokens.size()});
    std::vector<char> d;
    kv.reserve(need, d);
    for (auto& g : segs) write_rows(g.slot, g.pos0, g.tokens);
    rows_ = 0;
    for (auto& s : segs) rows_ += (int)s.tokens.size();
    record("d");
    std::this_thread::sleep_for(std::chrono::milliseconds(DECODE_MS));
    return logits_.data();
  }
  void accept_multi(const std::vector<int>&) override {}
  int logits_rows() const override { return std::min(rows_, Model::MAX_DEC); }
  void argmax_all(int R, int* out) override { std::fill(out, out + R, 7); }
  void sample_all(int R, float, int, float, unsigned long long, int* out) override { std::fill(out, out + R, 7); }
  void sample_rows_multi(int R, const std::vector<ops::RowSample>&, int* out) override { std::fill(out, out + R, 7); }
  bool has_mtp() const override { return false; }
  int mtp_run(const std::vector<int>&, int, bool, int, const ops::RowSample*) override { return -1; }
  float mtp_conf() const override { return 0.f; }
  void mtp_run_multi(const std::vector<MtpSeg>&, std::vector<int>&, std::vector<float>&) override {}
  int snap_count() const override { return snaps; }
  void snap_save(int id) override {   // what the slot's pages hold up to its last step
    if ((int)snap_tok_.size() <= id) snap_tok_.resize(id + 1);
    snap_tok_[id] = content(slot_, end_[slot_]);
  }
  void snap_restore(int id, int pos) override { expect_[slot_].assign(snap_tok_[id].begin(), snap_tok_[id].begin() + pos + 1); }
  int kv_resident(int slot) const override { return kv.ext(slot); }
  bool seq_pages() const override { return kv.pool && snaps > 0; }
  void seq_park(int seq, int n) override { std::vector<char> d; kv.park(slot_, seq, n, d); note("park", seq); }
  void seq_map(int seq, int n, bool move, int src_slot) override {
    std::vector<char> d;
    for (const auto& c : kv.map(slot_, seq, n, move, d, src_slot))
      std::copy(page_tok_.begin() + (size_t)c.src * 512, page_tok_.begin() + (size_t)c.src * 512 + 512,
                page_tok_.begin() + (size_t)c.dst * 512);
    note(move ? "move" : "map", seq);
  }
  void seq_cut(int seq, int n) override { kv.cut(seq, n); note("cut", seq); }
  void seq_order(const std::vector<std::pair<int, int>>& steps) override { kv.set_order(steps); }
  std::vector<std::pair<int, int>> seq_evicted() override { return kv.take_evicted(); }
  void seq_clear() override { std::vector<char> d; kv.clear(d); note("clear", 0); }
  // disk tier: entries as small files in disk_dir (<entry>.r0 holds n; written by a thread when async)
  std::string disk_dir;
  std::vector<std::vector<int>> writes;   // persist_seq calls: {seq, entry, from, n, async}
  std::string persist_dir() const override { return disk_dir; }
  bool persist_seq(int seq, int, int entry, int from, int n, bool async) override {
    { std::lock_guard<std::mutex> lk(mu); writes.push_back({seq, entry, from, n, async ? 1 : 0}); }
    kv.pin(seq, true);
    pinned_ = seq;
    auto w = [this, entry, n] {
      std::this_thread::sleep_for(std::chrono::milliseconds(writer_ms));
      if (std::FILE* f = std::fopen((disk_dir + "/" + std::to_string(entry) + ".r0").c_str(), "w")) {
        std::fprintf(f, "%d\n", n);
        std::fclose(f);
      }
      done_ = true;
    };
    done_ = false;
    if (async) writer_ = std::thread(w);
    else { w(); persist_wait(); }
    return true;
  }
  std::vector<std::vector<int>> saves;   // persist_save calls (non-pool mode): {snapshot, entry, n}
  bool persist_save(int snap_id, int entry) override {
    const int n = (int)snap_tok_[snap_id].size();
    { std::lock_guard<std::mutex> lk(mu); saves.push_back({snap_id, entry, n}); }
    std::FILE* f = std::fopen((disk_dir + "/" + std::to_string(entry) + ".r0").c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "%d\n", n);
    std::fclose(f);
    return true;
  }
  bool persist_busy() const override { return !done_; }
  bool persist_wait() override {
    if (writer_.joinable()) writer_.join();
    if (pinned_ >= 0) kv.pin(pinned_, false);
    pinned_ = -1;
    return true;
  }
  bool persist_load(int entry, const std::vector<int>& tokens) override {
    int n = -1;
    if (std::FILE* f = std::fopen((disk_dir + "/" + std::to_string(entry) + ".r0").c_str(), "r")) {
      if (std::fscanf(f, "%d", &n) != 1) n = -1;
      std::fclose(f);
    }
    if (n != (int)tokens.size()) return false;
    std::vector<char> d;
    kv.map(slot_, -1, 0, false, d);
    kv.reserve({{slot_, n, n}}, d);
    if (fail_load) { kv.map(slot_, -1, 0, false, d); return false; }
    write_rows(slot_, 0, tokens);
    end_[slot_] = n;
    note("load", entry);
    return true;
  }
  void persist_drop(int entry) override { std::remove((disk_dir + "/" + std::to_string(entry) + ".r0").c_str()); }
  ~FakeModel() override { if (writer_.joinable()) writer_.join(); }
  void serve_follower() override {}
  void stop_follower() override {}

 private:
  void record(const std::string& s) { std::lock_guard<std::mutex> lk(mu); log.push_back(s); }
  void note(const char* what, int seq) { std::lock_guard<std::mutex> lk(mu); calls.push_back({what, seq}); }
  int slot_ = 0, rows_ = 1, pinned_ = -1;
  std::vector<int> page_tok_;                 // [page][512]: the token written at each position (-1: never)
  std::vector<std::vector<int>> snap_tok_;    // per snapshot: the slot's positions' tokens when it was taken
  std::vector<int> expect_[5];                // per slot: what its pages must hold at its next step (a restore)
  int end_[5] = {};                           // per slot: the end of its last step
  std::vector<int> content(int slot, int n) const {
    std::vector<int> v(n, -1);
    const auto& t = kv.table(slot);
    for (int p = 0; p < n && p / 512 < (int)t.size(); p++) v[p] = page_tok_[(size_t)t[p / 512] * 512 + p % 512];
    return v;
  }
  void write_rows(int slot, int pos0, const std::vector<int>& tokens) {
    if (!expect_[slot].empty()) {
      const std::vector<int> e = std::move(expect_[slot]);
      expect_[slot].clear();
      if (content(slot, (int)e.size()) != e)
        throw std::runtime_error("fake: slot " + std::to_string(slot) + "'s pages do not hold the restored positions");
    }
    const auto& t = kv.table(slot);
    for (size_t i = 0; i < tokens.size(); i++) {
      const int p = pos0 + (int)i;
      page_tok_[(size_t)t[p / 512] * 512 + p % 512] = tokens[i];
    }
    end_[slot] = pos0 + (int)tokens.size();
  }
  std::thread writer_;
  std::atomic<bool> done_{true};
  std::vector<float> logits_ = std::vector<float>(Model::MAX_DEC * VOCAB, 0.f);
};

}  // namespace ve_test
