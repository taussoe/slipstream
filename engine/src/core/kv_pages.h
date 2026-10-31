#pragma once
// Host bookkeeping of a paged KV pool (Glm5's MLA latent + indexer-key pages; the tests' fake model): which pages each
// slot's page table maps, and -- in pool mode -- which pages each cached sequence owns. A page is free, or held by one or
// more holders (slot tables and sequences; ref = their number). Holders share a page only below the position where they
// part, so a page a step writes into must be held once (writable). Every decision here is deterministic: the tensor-
// parallel ranks run the same calls and keep the same tables.
#include <functional>
#include <utility>
#include <vector>

namespace ve {

class KvPages {
 public:
  struct Need { int slot, pos0, end; };   // a step's segment: it writes positions [pos0, end) of slot's sequence
  struct Copy { int src, dst; };          // a page the caller copies on the device (every layer) before the next step

  // pages of page_pos positions each; slots page tables (the caller's padding slot included)
  void init(int pages, int slots, int page_pos);
  bool pool = false;   // pool mode: finished requests park their pages as sequences; a slot's pages are never taken

  int pages() const { return (int)ref_.size(); }
  int free_pages() const { return (int)free_.size(); }
  int ref(int page) const { return ref_[page]; }
  const std::vector<int>& table(int slot) const { return slot_[slot]; }
  int ext(int slot) const { return ext_[slot]; }   // positions the slot's latest step reached (its resident extent)
  bool writable(int slot, int pos0, int end) const;   // every page of [pos0, end) in slot's table is held once

  // pages for every segment's positions [0, end). A dry pool first gives back surplus pages past the slots' extents;
  // then (old mode) the least recently used slot outside the step loses its pages, or (pool mode) steps of the
  // eviction order are taken. Fails (VE_CHECK, "KV pool full") when nothing more can be freed. dirty[s]: slot s's
  // table changed (the caller uploads it)
  void reserve(const std::vector<Need>& segs, std::vector<char>& dirty);

  // ---- pool mode: sequences (ids chosen by the caller)
  // slot's pages covering [0, n) become sequence seq's (a sequence seq held before is replaced); the rest are released
  // and the slot's table is empty
  void park(int slot, int seq, int n, std::vector<char>& dirty);
  // slot's table (its pages released first) := seq's pages covering [0, n): shared, or handed over (move: seq is gone
  // afterwards); the pages holding positions n - 1 and n are copied when another holder keeps them (the running
  // request writes there). The slot's extent becomes n. Returns the copies to make
  // src_slot >= 0: the pages of that slot's table instead (a running request whose snapshot at n another one restores:
  // it only writes positions past n - 1, so the pages below the page of n - 1 can be shared)
  std::vector<Copy> map(int slot, int seq, int n, bool move, std::vector<char>& dirty, int src_slot = -1);
  void cut(int seq, int n);   // seq keeps its pages covering [0, n); n = 0: dropped
  bool has(int seq) const;
  int seq_pages(int seq) const;   // pages seq holds (0: none)
  const std::vector<int>& seq_table(int seq) const;
  void pin(int seq, bool on);     // a pinned sequence is never cut by the eviction order (a disk write reads it)
  // eviction order: (seq, cut to n) steps taken from the front while reserve or map finds no free page
  void set_order(std::vector<std::pair<int, int>> steps);
  std::vector<std::pair<int, int>> take_evicted();   // steps taken since the last call, in order
  void clear(std::vector<char>& dirty);   // every sequence and every slot's pages released (a model error)
  // called when no free page is left and the eviction order has nothing more to take: true if it made something
  // evictable (e.g. waited for a disk write and unpinned its sequence), and the search goes on
  std::function<bool()> on_dry;

 private:
  struct Seq { int id; std::vector<int> pg; bool pinned = false; };
  int page_pos_ = 512;
  std::vector<int> ref_, free_, ext_;
  std::vector<std::vector<int>> slot_;
  std::vector<unsigned long long> used_;
  unsigned long long clock_ = 0;
  std::vector<Seq> seqs_;
  std::vector<std::pair<int, int>> order_, evicted_;
  void unref(int page);
  int take_page();   // a free page, evicting by the order when none is free (VE_CHECK when nothing more can go)
  bool evict_one();  // the next order step that frees something; false: none left
  Seq* find(int seq);
  const Seq* find(int seq) const;
};

}  // namespace ve
