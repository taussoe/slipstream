#include "core/kv_pages.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ve {

void KvPages::init(int pages, int slots, int page_pos) {
  page_pos_ = page_pos;
  ref_.assign(pages, 0);
  free_.clear();
  for (int i = pages - 1; i >= 0; i--) free_.push_back(i);
  slot_.assign(slots, {});
  ext_.assign(slots, 0);
  used_.assign(slots, 0);
  clock_ = 0;
  seqs_.clear();
  order_.clear();
  evicted_.clear();
}

void KvPages::unref(int page) {
  if (--ref_[page] == 0) free_.push_back(page);
}

KvPages::Seq* KvPages::find(int seq) {
  for (auto& s : seqs_) if (s.id == seq) return &s;
  return nullptr;
}
const KvPages::Seq* KvPages::find(int seq) const {
  for (const auto& s : seqs_) if (s.id == seq) return &s;
  return nullptr;
}
bool KvPages::has(int seq) const { return find(seq) != nullptr; }
int KvPages::seq_pages(int seq) const {
  const Seq* s = find(seq);
  return s ? (int)s->pg.size() : 0;
}
const std::vector<int>& KvPages::seq_table(int seq) const {
  static const std::vector<int> none;
  const Seq* s = find(seq);
  return s ? s->pg : none;
}

bool KvPages::writable(int slot, int pos0, int end) const {
  const auto& v = slot_[slot];
  for (int p = pos0 / page_pos_; p < (int)v.size() && p * page_pos_ < end; p++)
    if (ref_[v[p]] != 1) return false;
  return true;
}

void KvPages::cut(int seq, int n) {
  Seq* s = find(seq);
  if (!s) return;
  const int keep = (n + page_pos_ - 1) / page_pos_;
  while ((int)s->pg.size() > keep) { unref(s->pg.back()); s->pg.pop_back(); }
  if (n <= 0) seqs_.erase(seqs_.begin() + (s - seqs_.data()));
}

void KvPages::pin(int seq, bool on) {
  if (Seq* s = find(seq)) s->pinned = on;
}

void KvPages::set_order(std::vector<std::pair<int, int>> steps) { order_ = std::move(steps); }

std::vector<std::pair<int, int>> KvPages::take_evicted() {
  std::vector<std::pair<int, int>> r;
  r.swap(evicted_);
  return r;
}

bool KvPages::evict_one() {
  for (size_t i = 0; i < order_.size();) {
    const auto st = order_[i];
    Seq* s = find(st.first);
    if (s && s->pinned) { i++; continue; }   // kept: its write may end (on_dry)
    order_.erase(order_.begin() + i);
    if (!s || (int)s->pg.size() <= (st.second + page_pos_ - 1) / page_pos_) continue;
    const int before = (int)free_.size();
    cut(st.first, st.second);
    evicted_.push_back(st);
    if ((int)free_.size() > before) return true;
  }
  return false;
}

int KvPages::take_page() {
  while (free_.empty() && pool && (evict_one() || (on_dry && on_dry()))) {}
  if (free_.empty())
    throw std::runtime_error("KV pool full: all " + std::to_string(pages()) + " pages (" +
                             std::to_string((long long)pages() * page_pos_) + " tokens) are held");
  const int p = free_.back();
  free_.pop_back();
  ref_[p] = 1;
  return p;
}

// pages for every segment's positions [0, end); a dry pool first gives back surplus pages past the slots' extents, then
// the least recently used slot outside this step (old mode) or the eviction order's steps (pool mode)
void KvPages::reserve(const std::vector<Need>& segs, std::vector<char>& dirty) {
  const int ns = (int)slot_.size();
  if ((int)dirty.size() < ns) dirty.resize(ns, 0);
  std::vector<char> in_step(ns, 0);
  for (const auto& g : segs) { in_step[g.slot] = 1; used_[g.slot] = ++clock_; }
  auto release = [&](int s, int keep) {
    auto& v = slot_[s];
    while ((int)v.size() > keep) { unref(v.back()); v.pop_back(); dirty[s] = 1; }
  };
  for (const auto& g : segs) {
    const int need = (g.end + page_pos_ - 1) / page_pos_;
    auto& v = slot_[g.slot];
    while ((int)v.size() < need) {
      if (free_.empty())
        for (int s = 0; s < ns; s++) {
          int ext = ext_[s];
          for (const auto& h : segs) if (h.slot == s) ext = std::max(ext, h.end);
          release(s, (ext + page_pos_ - 1) / page_pos_);
        }
      if (free_.empty() && !pool) {
        int victim = -1;
        for (int s = 0; s < ns; s++)
          if (!in_step[s] && !slot_[s].empty() && (victim < 0 || used_[s] < used_[victim])) victim = s;
        if (victim >= 0) {
          release(victim, 0);
          ext_[victim] = 0;
        }
      }
      v.push_back(take_page());
      dirty[g.slot] = 1;
    }
  }
  for (const auto& g : segs) ext_[g.slot] = g.end;
  if (pool)
    for (const auto& g : segs)
      if (!writable(g.slot, g.pos0, g.end))
        throw std::runtime_error("KV pages: slot " + std::to_string(g.slot) + " writes positions " +
                                 std::to_string(g.pos0) + ".." + std::to_string(g.end) + " into a shared page");
}

void KvPages::park(int slot, int seq, int n, std::vector<char>& dirty) {
  if ((int)dirty.size() < (int)slot_.size()) dirty.resize(slot_.size(), 0);
  cut(seq, 0);
  auto& v = slot_[slot];
  const int keep = std::min((int)v.size(), (n + page_pos_ - 1) / page_pos_);
  Seq s;
  s.id = seq;
  s.pg.assign(v.begin(), v.begin() + keep);   // the slot's refs pass to the sequence
  for (int i = keep; i < (int)v.size(); i++) unref(v[i]);
  v.clear();
  ext_[slot] = 0;
  dirty[slot] = 1;
  if (!s.pg.empty()) seqs_.push_back(std::move(s));
}

std::vector<KvPages::Copy> KvPages::map(int slot, int seq, int n, bool move, std::vector<char>& dirty, int src_slot) {
  if ((int)dirty.size() < (int)slot_.size()) dirty.resize(slot_.size(), 0);
  auto& v = slot_[slot];
  for (int p : v) unref(p);
  v.clear();
  dirty[slot] = 1;
  ext_[slot] = 0;
  std::vector<Copy> cp;
  Seq* s = src_slot >= 0 ? nullptr : find(seq);
  if ((src_slot < 0 && !s) || n <= 0) return cp;
  const std::vector<int> src = src_slot >= 0 ? slot_[src_slot] : s->pg;
  const int k = std::min((int)src.size(), (n + page_pos_ - 1) / page_pos_);
  for (int i = 0; i < k; i++) { v.push_back(src[i]); ref_[src[i]]++; }
  if (move && s) cut(seq, 0);   // the sequence's refs go; the slot keeps its own
  // the running request writes positions >= n (and the MTP row at n - 1): those pages must be the slot's alone
  for (int i = (n - 1) / page_pos_; i < k; i++)
    if (ref_[v[i]] > 1) {
      const int dst = take_page();
      cp.push_back({v[i], dst});
      unref(v[i]);
      v[i] = dst;
    }
  ext_[slot] = std::min(n, k * page_pos_);
  used_[slot] = ++clock_;
  return cp;
}

void KvPages::clear(std::vector<char>& dirty) {
  if ((int)dirty.size() < (int)slot_.size()) dirty.resize(slot_.size(), 0);
  while (!seqs_.empty()) cut(seqs_.back().id, 0);
  for (int s = 0; s < (int)slot_.size(); s++) {
    for (int p : slot_[s]) unref(p);
    if (!slot_[s].empty()) dirty[s] = 1;
    slot_[s].clear();
    ext_[s] = 0;
  }
  order_.clear();
}

}  // namespace ve
