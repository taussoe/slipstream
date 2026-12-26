#pragma once
// Cross-Request Radix-Tree KV-Cache for Slipstream (DGX Spark 64/128 GB & Multi-Spark).
// Maps arbitrary token-ID prefixes to shared physical KV page IDs (page-aligned chunks of `page_pos`
// tokens) with:
//   * Automatic edge splitting when two agent requests diverge mid-edge
//   * Reference-counted pinning (`pin` / `unpin`) so active slots never lose shared prefix pages
//   * Deterministic LRU leaf eviction (`evict_pages`) returning freed physical pages when memory is tight
//   * Live hit-rate & shared-page telemetry
#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ve {

class RadixCache {
 public:
  struct Match {
    int matched_tokens = 0;        // page-aligned prefix tokens matched
    std::vector<int> pages;        // physical KV page IDs covering [0, matched_tokens)
    int node_id = 0;               // deepest matched radix node handle (pass to pin/unpin)
  };

  struct Stats {
    size_t nodes = 1;
    size_t cached_pages = 0;
    unsigned long long queries = 0;
    unsigned long long matched_tokens = 0;
    unsigned long long queried_tokens = 0;
    unsigned long long evicted_pages = 0;
  };

  explicit RadixCache(int page_pos = 512) : page_pos_(page_pos > 0 ? page_pos : 512) {
    nodes_.push_back(Node{});   // node 0 = root
    nodes_[0].alive = true;
  }

  int page_pos() const { return page_pos_; }
  Stats stats() const { return stats_; }

  // Match the longest page-aligned prefix of `tokens` stored in the radix tree.
  Match match_prefix(const std::vector<int>& tokens) {
    stats_.queries++;
    stats_.queried_tokens += tokens.size();
    Match res;
    const int n_pages = (int)tokens.size() / page_pos_;
    if (n_pages <= 0) return res;

    int cur = 0;
    int p_idx = 0;
    clock_++;
    nodes_[0].last_used = clock_;

    while (p_idx < n_pages) {
      const uint64_t key = page_hash(tokens.data() + (size_t)p_idx * page_pos_, page_pos_);
      auto it = nodes_[cur].children.find(key);
      if (it == nodes_[cur].children.end()) break;
      const int child_id = it->second;
      Node& ch = nodes_[child_id];
      const int edge_pages = (int)ch.pages.size();
      int matched_edge = 0;
      while (matched_edge < edge_pages && p_idx + matched_edge < n_pages) {
        const size_t off = (size_t)(p_idx + matched_edge) * page_pos_;
        if (!equal_page(ch.tokens.data() + (size_t)matched_edge * page_pos_, tokens.data() + off, page_pos_)) break;
        matched_edge++;
      }
      if (matched_edge == 0) break;
      for (int i = 0; i < matched_edge; i++) res.pages.push_back(ch.pages[i]);
      p_idx += matched_edge;
      ch.last_used = clock_;
      res.node_id = child_id;
      if (matched_edge < edge_pages) break;   // partial edge match: stop at exact divergence page
      cur = child_id;
    }
    res.matched_tokens = p_idx * page_pos_;
    stats_.matched_tokens += (unsigned long long)res.matched_tokens;
    return res;
  }

  // Insert page-aligned prefix `tokens[0 .. pages.size()*page_pos)` with physical `pages` into the tree.
  // Returns the leaf node handle (can be pinned while a request runs).
  int insert(const std::vector<int>& tokens, const std::vector<int>& pages) {
    const int n_pages = std::min((int)pages.size(), (int)tokens.size() / page_pos_);
    if (n_pages <= 0) return 0;

    clock_++;
    int cur = 0;
    int p_idx = 0;
    nodes_[0].last_used = clock_;

    while (p_idx < n_pages) {
      const uint64_t key = page_hash(tokens.data() + (size_t)p_idx * page_pos_, page_pos_);
      auto it = nodes_[cur].children.find(key);
      if (it == nodes_[cur].children.end()) {
        // Attach new leaf holding the remaining pages
        const int nid = alloc_node();
        Node& leaf = nodes_[nid];
        leaf.parent = cur;
        leaf.parent_key = key;
        leaf.last_used = clock_;
        const int rem = n_pages - p_idx;
        leaf.pages.assign(pages.begin() + p_idx, pages.begin() + n_pages);
        leaf.tokens.assign(tokens.begin() + (size_t)p_idx * page_pos_, tokens.begin() + (size_t)n_pages * page_pos_);
        nodes_[cur].children[key] = nid;
        stats_.cached_pages += (size_t)rem;
        return nid;
      }

      const int child_id = it->second;
      Node& ch = nodes_[child_id];
      const int edge_pages = (int)ch.pages.size();
      int common = 0;
      while (common < edge_pages && p_idx + common < n_pages) {
        const size_t off = (size_t)(p_idx + common) * page_pos_;
        if (!equal_page(ch.tokens.data() + (size_t)common * page_pos_, tokens.data() + off, page_pos_)) break;
        common++;
      }

      if (common == edge_pages) {
        // Full edge match: descend
        ch.last_used = clock_;
        p_idx += common;
        cur = child_id;
        continue;
      }

      if (common == 0) {
        // Rare 64-bit hash collision: replace unpinned leaf or stop
        return cur;
      }

      // Split child edge at `common` pages: cur -> mid (common pages) -> old_tail (edge_pages - common)
      const int mid_id = alloc_node();
      // Re-fetch references after alloc_node (vector may reallocate)
      Node& mid = nodes_[mid_id];
      Node& old = nodes_[child_id];
      mid.parent = cur;
      mid.parent_key = key;
      mid.last_used = clock_;
      mid.pins = old.pins;   // inherit ancestor pin count
      mid.pages.assign(old.pages.begin(), old.pages.begin() + common);
      mid.tokens.assign(old.tokens.begin(), old.tokens.begin() + (size_t)common * page_pos_);

      // Trim `old` to suffix [common .. edge_pages)
      old.pages.erase(old.pages.begin(), old.pages.begin() + common);
      old.tokens.erase(old.tokens.begin(), old.tokens.begin() + (size_t)common * page_pos_);
      const uint64_t old_tail_key = page_hash(old.tokens.data(), page_pos_);
      old.parent = mid_id;
      old.parent_key = old_tail_key;
      mid.children[old_tail_key] = child_id;
      nodes_[cur].children[key] = mid_id;

      p_idx += common;
      cur = mid_id;
    }
    return cur;
  }

  // Pin/unpin every node along the path from `node_id` up to root so active slots' shared pages cannot be evicted.
  void pin(int node_id, int delta = 1) {
    int cur = node_id;
    while (cur > 0 && cur < (int)nodes_.size() && nodes_[cur].alive) {
      nodes_[cur].pins = std::max(0, nodes_[cur].pins + delta);
      cur = nodes_[cur].parent;
    }
  }
  void unpin(int node_id) { pin(node_id, -1); }

  // Evict least-recently-used unpinned leaves until at least `need_pages` physical pages are freed.
  // Returns the freed physical page IDs.
  std::vector<int> evict_pages(int need_pages) {
    std::vector<int> freed;
    while ((int)freed.size() < need_pages) {
      int victim = -1;
      unsigned long long oldest = ~0ull;
      for (int i = 1; i < (int)nodes_.size(); i++) {
        const Node& nd = nodes_[i];
        if (!nd.alive || nd.pins > 0 || !nd.children.empty()) continue;
        if (nd.last_used < oldest) {
          oldest = nd.last_used;
          victim = i;
        }
      }
      if (victim < 0) break;
      Node& v = nodes_[victim];
      for (int pg : v.pages) freed.push_back(pg);
      stats_.cached_pages -= v.pages.size();
      stats_.evicted_pages += v.pages.size();
      nodes_[v.parent].children.erase(v.parent_key);
      v.pages.clear();
      v.tokens.clear();
      v.alive = false;
      stats_.nodes--;
    }
    return freed;
  }

  void clear() {
    nodes_.clear();
    nodes_.push_back(Node{});
    nodes_[0].alive = true;
    stats_ = Stats{};
    clock_ = 0;
  }

 private:
  struct Node {
    int parent = -1;
    uint64_t parent_key = 0;
    std::vector<int> tokens;
    std::vector<int> pages;
    std::unordered_map<uint64_t, int> children;
    unsigned long long last_used = 0;
    int pins = 0;
    bool alive = false;
  };

  int alloc_node() {
    const int id = (int)nodes_.size();
    nodes_.push_back(Node{});
    nodes_[id].alive = true;
    stats_.nodes++;
    return id;
  }

  static inline uint64_t page_hash(const int* p, int n) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)p[i]) * 1099511628211ull;
    return h;
  }
  static inline bool equal_page(const int* a, const int* b, int n) {
    for (int i = 0; i < n; i++)
      if (a[i] != b[i]) return false;
    return true;
  }

  int page_pos_;
  unsigned long long clock_ = 0;
  std::vector<Node> nodes_;
  Stats stats_;
};

}  // namespace ve
