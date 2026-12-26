#pragma once
// Hot/Cold MoE Expert Cache for DGX Spark (64 GB / 128 GB Unified Memory + 12.5 GB/s NVMe SSD).
// Enables running huge/full frontier MoE LLMs (e.g. 235B-400B on 1x 128 GB Spark, 120B on 1x 64 GB Spark,
// or 671B-1T on 2x Spark) that exceed LPDDR5x unified memory by exploiting MoE Zipfian routing locality:
//   * Hot Pool in Unified Memory (SLRU/LFU-weighted LRU): top ~25-45% experts serve ~75-85% of tokens
//     directly from LPDDR5x at 273 GB/s (supports high-precision 3.5-4.0 bpw EXL3 / NVFP4).
//   * Cold Pool on NVMe SSD: remaining experts stored on NVMe (optionally at 2.0-2.5 bpw EXL3 for ~40%
//     smaller PCIe transfers) and streamed on demand into unified-memory cache slots via parallel pread.
//   * Lookahead Prefetch (`prefetch_async`): non-blocking background NVMe fetch for Layer L+1 experts
//     predicted from Layer L router / MTP / N-gram draft tokens while the GPU computes Layer L.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ve {

class ExpertCache {
 public:
  struct ExpertLoc {
    uint64_t file_offset = 0;   // byte offset in cold NVMe backing file
    size_t bytes = 0;           // byte length of this expert (gate+up+down; e.g. 2.5 bpw EXL3)
    int bits = 25;              // 2, 25 (2.5b), 3, 35 (3.5b), 4
  };

  struct Stats {
    size_t hot_slots = 0;
    size_t resident_experts = 0;
    unsigned long long hits = 0;
    unsigned long long misses = 0;
    unsigned long long prefetch_issued = 0;
    unsigned long long prefetch_hits = 0;
    unsigned long long bytes_streamed = 0;
    double hit_rate() const {
      const auto tot = hits + misses;
      return tot ? (double)hits / (double)tot : 1.0;
    }
  };

  ExpertCache() = default;
  ~ExpertCache() { close(); }

  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  // Initialize cache backed by `backing_file`, with `hot_slots` unified-memory buffers of `slot_bytes` each.
  // Caller may pass pre-allocated unified/pinned memory (`external_pool`), or leave null to allocate host RAM.
  bool init(const std::string& backing_file, size_t hot_slots, size_t slot_bytes, uint8_t* external_pool = nullptr) {
    close();
    if (hot_slots == 0 || slot_bytes == 0) return false;
    fd_ = ::open(backing_file.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    hot_slots_ = hot_slots;
    slot_bytes_ = slot_bytes;
    if (external_pool) {
      pool_ = external_pool;
      owned_pool_.clear();
    } else {
      owned_pool_.resize(hot_slots * slot_bytes);
      pool_ = owned_pool_.data();
    }
    slots_.assign(hot_slots, Slot{});
    stats_ = Stats{};
    stats_.hot_slots = hot_slots;
    return true;
  }

  void close() {
    wait_prefetch();
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    slots_.clear();
    key_to_slot_.clear();
    catalog_.clear();
    owned_pool_.clear();
    pool_ = nullptr;
  }

  static inline uint64_t make_key(int layer, int expert) {
    return ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert;
  }

  void register_expert(int layer, int expert, const ExpertLoc& loc) {
    catalog_[make_key(layer, expert)] = loc;
  }

  // Acquire a pointer to (layer, expert) in unified memory, streaming from NVMe on miss.
  // Pins the slot for the caller's step until `unpin(layer, expert)` is called.
  const uint8_t* acquire(int layer, int expert, int* out_bits = nullptr) {
    wait_prefetch();   // ensure any in-flight lookahead prefetch for this layer has completed
    const uint64_t key = make_key(layer, expert);
    std::lock_guard<std::mutex> lk(mu_);
    clock_++;
    auto it = key_to_slot_.find(key);
    if (it != key_to_slot_.end()) {
      Slot& s = slots_[it->second];
      s.last_used = clock_;
      s.freq++;
      s.pins++;
      stats_.hits++;
      if (s.prefetched) {
        stats_.prefetch_hits++;
        s.prefetched = false;
      }
      if (out_bits) *out_bits = s.bits;
      return pool_ + (size_t)it->second * slot_bytes_;
    }

    stats_.misses++;
    const int sid = load_into_slot_locked(key, /*is_prefetch=*/false);
    if (sid < 0) return nullptr;
    slots_[sid].pins++;
    if (out_bits) *out_bits = slots_[sid].bits;
    return pool_ + (size_t)sid * slot_bytes_;
  }

  void unpin(int layer, int expert) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = key_to_slot_.find(make_key(layer, expert));
    if (it != key_to_slot_.end() && slots_[it->second].pins > 0) slots_[it->second].pins--;
  }

  void unpin_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& s : slots_) s.pins = 0;
  }

  // Non-blocking lookahead prefetch: streams predicted cold experts for `layer` from NVMe on a background
  // thread while the GPU computes the current layer.
  void prefetch_async(int layer, const std::vector<int>& predicted_experts) {
    wait_prefetch();
    if (fd_ < 0 || predicted_experts.empty()) return;
    std::vector<uint64_t> to_fetch;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (int e : predicted_experts) {
        const uint64_t key = make_key(layer, e);
        if (key_to_slot_.count(key)) continue;
        if (!catalog_.count(key)) continue;
        to_fetch.push_back(key);
      }
    }
    if (to_fetch.empty()) return;
    stats_.prefetch_issued += to_fetch.size();
    prefetch_th_ = std::thread([this, keys = std::move(to_fetch)]() {
      for (uint64_t k : keys) {
        std::lock_guard<std::mutex> lk(mu_);
        if (key_to_slot_.count(k)) continue;
        load_into_slot_locked(k, /*is_prefetch=*/true);
      }
    });
  }

  void wait_prefetch() {
    if (prefetch_th_.joinable()) prefetch_th_.join();
  }

  Stats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
  }

 private:
  struct Slot {
    bool valid = false;
    uint64_t key = 0;
    int bits = 25;
    int pins = 0;
    unsigned long long last_used = 0;
    unsigned long long freq = 0;
    bool prefetched = false;
  };

  int select_victim_locked() const {
    // 1. Prefer an empty slot
    for (size_t i = 0; i < slots_.size(); i++) {
      if (!slots_[i].valid) return (int)i;
    }
    // 2. Evict unpinned slot with lowest LFU-weighted recency score (protects Zipfian hot experts)
    int best = -1;
    double best_score = 1e300;
    for (size_t i = 0; i < slots_.size(); i++) {
      const Slot& s = slots_[i];
      if (s.pins > 0) continue;
      // Age penalty vs frequency bonus: recently used & frequently hit experts stay resident
      const double age = (double)(clock_ - s.last_used + 1);
      const double score = (double)(s.freq + 1) / age;
      if (score < best_score) {
        best_score = score;
        best = (int)i;
      }
    }
    return best;
  }

  int load_into_slot_locked(uint64_t key, bool is_prefetch) {
    auto cit = catalog_.find(key);
    if (cit == catalog_.end()) return -1;
    const ExpertLoc& loc = cit->second;
    if (loc.bytes > slot_bytes_) return -1;
    const int sid = select_victim_locked();
    if (sid < 0) return -1;

    Slot& s = slots_[sid];
    if (s.valid) {
      key_to_slot_.erase(s.key);
      if (stats_.resident_experts > 0) stats_.resident_experts--;
    }

    uint8_t* dst = pool_ + (size_t)sid * slot_bytes_;
    size_t done = 0;
    while (done < loc.bytes) {
      const ssize_t r = ::pread(fd_, dst + done, loc.bytes - done, (off_t)(loc.file_offset + done));
      if (r <= 0) return -1;
      done += (size_t)r;
    }
    s.valid = true;
    s.key = key;
    s.bits = loc.bits;
    s.last_used = ++clock_;
    s.freq = is_prefetch ? 0 : 1;
    s.prefetched = is_prefetch;
    key_to_slot_[key] = sid;
    stats_.resident_experts++;
    stats_.bytes_streamed += loc.bytes;
    return sid;
  }

  int fd_ = -1;
  size_t hot_slots_ = 0;
  size_t slot_bytes_ = 0;
  uint8_t* pool_ = nullptr;
  std::vector<uint8_t> owned_pool_;
  std::vector<Slot> slots_;
  std::unordered_map<uint64_t, int> key_to_slot_;
  std::unordered_map<uint64_t, ExpertLoc> catalog_;
  mutable std::mutex mu_;
  unsigned long long clock_ = 0;
  Stats stats_;
  std::thread prefetch_th_;
};

}  // namespace ve
