#pragma once
// Generalized Engram / N-gram Conditional Memory NVMe Offloader for DGX Spark.
// Lifted from Slipstream's proven DeepSeek-V4.1 Engram streaming architecture (28.8 GB kept on NVMe,
// ~12.5 GB/s parallel pread while GPU runs earlier layers -> ~0 ms stall and 0 GB unified memory).
//
// Any model with sparse N-gram / conditional memory tables or massive embedding tables can attach
// an EngramStore, issue `prefetch_async(token_ids, ...)` before Layer 0, and call `wait()` right
// before the target layer consumes the rows.
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace ve {

class EngramStore {
 public:
  struct Config {
    std::string file_path;      // flat binary table: [num_rows][row_bytes]
    size_t num_rows = 0;
    size_t row_bytes = 0;
    int ngram_order = 3;        // 2 = bigram, 3 = trigram, etc.
    int n_hashes = 4;           // independent hash heads per token
    int io_threads = 4;         // parallel pread workers (GB10 NVMe saturates at ~4-8 threads)
  };

  struct Stats {
    unsigned long long lookups = 0;
    unsigned long long rows_read = 0;
    unsigned long long bytes_read = 0;
  };

  EngramStore() = default;
  ~EngramStore() { close(); }

  EngramStore(const EngramStore&) = delete;
  EngramStore& operator=(const EngramStore&) = delete;

  bool open(const Config& cfg) {
    close();
    cfg_ = cfg;
    if (cfg_.file_path.empty() || cfg_.num_rows == 0 || cfg_.row_bytes == 0) return false;
    fd_ = ::open(cfg_.file_path.c_str(), O_RDONLY);
    return fd_ >= 0;
  }

  void close() {
    wait();
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool is_open() const { return fd_ >= 0; }
  const Config& config() const { return cfg_; }
  Stats stats() const { return stats_; }

  // Deterministic multi-head N-gram hash -> row indices in [0, num_rows).
  void hash_tokens(const int* tokens, int n_tokens, std::vector<uint64_t>& row_ids) const {
    row_ids.clear();
    if (n_tokens <= 0 || cfg_.num_rows == 0) return;
    row_ids.reserve((size_t)n_tokens * cfg_.n_hashes);
    static constexpr uint64_t SEEDS[8] = {
        0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull, 0xd6e8feb86659fd93ull,
        0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull, 0x589965cc75374cc3ull,
    };
    for (int i = 0; i < n_tokens; i++) {
      for (int h = 0; h < cfg_.n_hashes; h++) {
        uint64_t acc = SEEDS[h & 7] ^ (uint64_t)(h + 1) * 0x517cc1b727220a95ull;
        for (int g = 0; g < cfg_.ngram_order; g++) {
          const int tid = (i - g >= 0) ? tokens[i - g] : 0;
          acc ^= (uint64_t)(uint32_t)tid + 0x9e3779b97f4a7c15ull + (acc << 6) + (acc >> 2);
        }
        row_ids.push_back(acc % cfg_.num_rows);
      }
    }
  }

  // Launch asynchronous background pread of all Engram rows for `tokens` into `dst` (size >= n_tokens * n_hashes * row_bytes).
  void prefetch_async(const std::vector<int>& tokens, uint8_t* dst) {
    wait();
    if (fd_ < 0 || tokens.empty() || !dst) return;
    hash_tokens(tokens.data(), (int)tokens.size(), pending_ids_);
    const size_t total_rows = pending_ids_.size();
    const size_t rb = cfg_.row_bytes;
    const int fd = fd_;
    const int nt = std::max(1, std::min<int>(cfg_.io_threads, (int)total_rows));
    stats_.lookups++;
    stats_.rows_read += total_rows;
    stats_.bytes_read += total_rows * rb;

    // Record hot rows (capped) for optional `.hot` page-cache warming across restarts
    for (uint64_t id : pending_ids_) {
      if (hot_rows_.size() < 65536) hot_rows_.insert(id);
    }

    if (nt == 1 || total_rows <= 4) {
      for (size_t i = 0; i < total_rows; i++) {
        pread_exact(fd, dst + i * rb, rb, (off_t)(pending_ids_[i] * rb));
      }
      return;
    }

    workers_.reserve(nt);
    const size_t chunk = (total_rows + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
      const size_t a = (size_t)t * chunk;
      const size_t b = std::min(total_rows, a + chunk);
      if (a >= b) break;
      workers_.emplace_back([this, fd, dst, rb, a, b]() {
        for (size_t i = a; i < b; i++) {
          pread_exact(fd, dst + i * rb, rb, (off_t)(pending_ids_[i] * rb));
        }
      });
    }
  }

  void wait() {
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
    workers_.clear();
  }

  // Persist hot row indices to `<file_path>.hot` so restarts warm the Linux page cache in background.
  bool save_hot_pages() const {
    if (cfg_.file_path.empty() || hot_rows_.empty()) return false;
    std::ofstream f(cfg_.file_path + ".hot", std::ios::binary | std::ios::trunc);
    if (!f) return false;
    for (uint64_t id : hot_rows_) f.write(reinterpret_cast<const char*>(&id), sizeof(id));
    return f.good();
  }

  // Read previously recorded hot rows into OS page cache.
  size_t warm_hot_pages() {
    if (fd_ < 0 || cfg_.file_path.empty()) return 0;
    std::ifstream f(cfg_.file_path + ".hot", std::ios::binary);
    if (!f) return 0;
    std::vector<uint8_t> scratch(cfg_.row_bytes);
    uint64_t id = 0;
    size_t count = 0;
    while (f.read(reinterpret_cast<char*>(&id), sizeof(id))) {
      if (id < cfg_.num_rows) {
        pread_exact(fd_, scratch.data(), cfg_.row_bytes, (off_t)(id * cfg_.row_bytes));
        count++;
      }
    }
    return count;
  }

 private:
  static void pread_exact(int fd, uint8_t* dst, size_t n, off_t off) {
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::pread(fd, dst + done, n - done, off + (off_t)done);
      if (r <= 0) break;
      done += (size_t)r;
    }
  }

  Config cfg_;
  int fd_ = -1;
  std::vector<uint64_t> pending_ids_;
  std::vector<std::thread> workers_;
  std::unordered_set<uint64_t> hot_rows_;
  Stats stats_;
};

}  // namespace ve
