#pragma once
// Device memory for weights and state.
//
// GB10 facts that shape this (research/04, bench/phase0):
//  * plain cudaMalloc streams at ~240 GB/s; cudaMallocManaged only ~162 GB/s -> never managed.
//  * cudaMemGetInfo under-reports free memory (page cache counts as used), so we size the
//    arena explicitly instead of "take what is free".
//  * pageable host copies are ~50x slower than pinned -> loads go through a pinned staging ring.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ve {

class Arena {
 public:
  // Grows on demand in chunks of chunk_bytes (or one exact chunk for bigger requests). On GB10 GPU memory and
  // host RAM are the same LPDDR5x, so reserving more than needed starves the page cache (the host-resident
  // n-gram table then thrashes from NVMe). max_bytes is only a safety cap.
  explicit Arena(size_t max_bytes, size_t chunk_bytes = 1ull << 30);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  void* alloc(size_t bytes, size_t align = 256);
  size_t used() const { return used_; }
  size_t reserved() const { return reserved_; }
  size_t cap() const { return max_; }
  std::vector<size_t> tails() const {   // the chunks' free ends (what alloc fits in before it opens a new chunk)
    std::vector<size_t> t;
    for (const Chunk& c : chunks_) t.push_back(c.cap - c.off);
    return t;
  }

 private:
  struct Chunk { uint8_t* base; size_t cap, off; };
  std::vector<Chunk> chunks_;
  size_t max_, chunk_, used_ = 0, reserved_ = 0;
};

// Streams byte ranges of files into device memory through a pinned double-buffered ring,
// then drops the file pages from the page cache so weights are not resident twice in the
// 128 GB of unified memory.
class Loader {
 public:
  explicit Loader(size_t chunk_bytes = 64ull << 20);
  ~Loader();
  void read_to_device(const std::string& file, uint64_t offset, uint64_t nbytes, void* dst);
  // Many ranges of one file at once: the file is read in large O_DIRECT chunks by several threads (each with its own
  // pinned buffers and stream) and every range is copied to its destination from the chunks that hold it. NVMe on
  // GB10 reads ~12.5 GB/s this way; one buffered pread per tensor reaches ~2 GB/s. VE_LOAD_THREADS (default 8).
  struct Range { uint64_t off, bytes; void* dst; };
  void read_batch_to_device(const std::string& file, std::vector<Range> ranges);
  void read_to_host(const std::string& file, uint64_t offset, uint64_t nbytes, void* dst);
  uint64_t bytes_loaded() const { return total_; }

 private:
  int fd_for(const std::string& file);
  std::vector<std::pair<std::string, int>> fds_;
  void* pinned_[2] = {nullptr, nullptr};
  void* stream_ = nullptr;   // cudaStream_t
  void* events_[2] = {nullptr, nullptr};
  size_t chunk_;
  uint64_t total_ = 0;
};

}  // namespace ve
