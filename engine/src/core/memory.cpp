#include "memory.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

#include <cuda_runtime.h>

#include "check.h"

namespace ve {

Arena::Arena(size_t max_bytes, size_t chunk_bytes) : max_(max_bytes), chunk_(chunk_bytes) {}

Arena::~Arena() {
  for (auto& c : chunks_) cudaFree(c.base);
}

void* Arena::alloc(size_t bytes, size_t align) {
  for (Chunk& c : chunks_) {   // first fit: a large request that opened a new chunk leaves the older ones' tails usable
    const size_t off = (c.off + align - 1) / align * align;
    if (off + bytes <= c.cap) { c.off = off + bytes; used_ += bytes; return c.base + off; }
  }
  size_t cap = std::max(bytes, chunk_);
  if (reserved_ + cap > max_ && reserved_ + bytes <= max_) cap = max_ - reserved_;   // the last chunk: what the cap leaves
  VE_CHECK(reserved_ + cap <= max_, "arena cap exceeded: %zu + %zu > %zu", reserved_, cap, max_);
  Chunk c{nullptr, cap, bytes};
  VE_CUDA(cudaMalloc(&c.base, cap));
  chunks_.push_back(c);
  reserved_ += cap; used_ += bytes;
  return c.base;
}

Loader::Loader(size_t chunk_bytes) : chunk_(chunk_bytes) {
  for (int i = 0; i < 2; i++) {
    VE_CUDA(cudaHostAlloc(&pinned_[i], chunk_, cudaHostAllocDefault));
    VE_CUDA(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(&events_[i]), cudaEventDisableTiming));
  }
  VE_CUDA(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t*>(&stream_), cudaStreamNonBlocking));
}

Loader::~Loader() {
  for (auto& f : fds_) ::close(f.second);
  for (int i = 0; i < 2; i++) {
    cudaFreeHost(pinned_[i]);
    cudaEventDestroy(static_cast<cudaEvent_t>(events_[i]));
  }
  cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

int Loader::fd_for(const std::string& file) {
  for (auto& f : fds_) if (f.first == file) return f.second;
  int fd = ::open(file.c_str(), O_RDONLY);
  VE_CHECK(fd >= 0, "open %s", file.c_str());
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
  fds_.emplace_back(file, fd);
  return fd;
}

static void pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  while (n) {
    ssize_t r = ::pread(fd, p, n, off);
    VE_CHECK(r > 0, "pread failed");
    p += r; n -= r; off += r;
  }
}

void Loader::read_to_device(const std::string& file, uint64_t offset, uint64_t nbytes, void* dst) {
  const int fd = fd_for(file);
  auto stream = static_cast<cudaStream_t>(stream_);
  uint64_t done = 0;
  int slot = 0;
  while (done < nbytes) {
    const uint64_t n = std::min<uint64_t>(chunk_, nbytes - done);
    auto ev = static_cast<cudaEvent_t>(events_[slot]);
    VE_CUDA(cudaEventSynchronize(ev));  // slot's previous copy finished -> buffer reusable
    pread_all(fd, pinned_[slot], n, offset + done);
    VE_CUDA(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + done, pinned_[slot], n, cudaMemcpyHostToDevice, stream));
    VE_CUDA(cudaEventRecord(ev, stream));
    done += n;
    slot ^= 1;
  }
  VE_CUDA(cudaStreamSynchronize(stream));
  ::posix_fadvise(fd, offset, nbytes, POSIX_FADV_DONTNEED);  // don't keep a second copy in page cache
  total_ += nbytes;
}

void Loader::read_batch_to_device(const std::string& file, std::vector<Range> ranges) {
  ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const Range& r) { return r.bytes == 0; }), ranges.end());
  if (ranges.empty()) return;
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.off < b.off; });
  constexpr uint64_t AL = 4096, CH = 64ull << 20, GAP = 8ull << 20;
  // chunks: [start, end) file spans covering the ranges (gaps below GAP are read through), at most CH long, aligned
  struct Chunk { uint64_t a, b; size_t r0; };   // r0: first range that may intersect
  std::vector<Chunk> chunks;
  {
    size_t i = 0;
    while (i < ranges.size()) {
      uint64_t a = ranges[i].off / AL * AL, end = ranges[i].off + ranges[i].bytes;
      size_t j = i + 1;
      while (j < ranges.size() && ranges[j].off <= end + GAP) { end = std::max(end, ranges[j].off + ranges[j].bytes); j++; }
      const uint64_t b = (end + AL - 1) / AL * AL;
      for (uint64_t c = a; c < b; c += CH) {
        size_t r0 = i;   // ranges are sorted by offset; the first one ending after c
        while (r0 < j && ranges[r0].off + ranges[r0].bytes <= c) r0++;
        chunks.push_back({c, std::min(b, c + CH), r0});
      }
      i = j;
    }
  }
  int fd = ::open(file.c_str(), O_RDONLY | O_DIRECT);
  const bool direct = fd >= 0;
  if (!direct) fd = ::open(file.c_str(), O_RDONLY);
  VE_CHECK(fd >= 0, "open %s", file.c_str());
  const char* e = std::getenv("VE_LOAD_THREADS");
  const int nt = std::max(1, std::min<int>(e ? std::atoi(e) : 8, (int)chunks.size()));
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> total{0};
  auto worker = [&]() {
    cudaStream_t st;
    VE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    void* buf[2];
    cudaEvent_t ev[2];
    for (int k = 0; k < 2; k++) {
      VE_CUDA(cudaHostAlloc(&buf[k], CH, cudaHostAllocDefault));
      VE_CUDA(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming));
    }
    for (int slot = 0;; slot ^= 1) {
      const size_t ci = next.fetch_add(1);
      if (ci >= chunks.size()) break;
      const Chunk& c = chunks[ci];
      VE_CUDA(cudaEventSynchronize(ev[slot]));   // this buffer's previous copies are done
      uint8_t* p = static_cast<uint8_t*>(buf[slot]);
      uint64_t got = 0;
      while (got < c.b - c.a) {
        const ssize_t r = ::pread(fd, p + got, c.b - c.a - got, c.a + got);
        VE_CHECK(r >= 0, "pread %s", file.c_str());
        if (r == 0) break;   // end of file (the last chunk is rounded up to the alignment)
        got += r;
      }
      for (size_t i = c.r0; i < ranges.size() && ranges[i].off < c.b; i++) {
        const Range& r = ranges[i];
        const uint64_t lo = std::max(r.off, c.a), hi = std::min(r.off + r.bytes, c.b);
        if (lo >= hi) continue;
        VE_CHECK(hi - c.a <= got, "vbin: short read of %s at %llu", file.c_str(), (unsigned long long)c.a);
        VE_CUDA(cudaMemcpyAsync(static_cast<uint8_t*>(r.dst) + (lo - r.off), p + (lo - c.a), hi - lo, cudaMemcpyHostToDevice, st));
        total += hi - lo;
      }
      VE_CUDA(cudaEventRecord(ev[slot], st));
    }
    VE_CUDA(cudaStreamSynchronize(st));
    for (int k = 0; k < 2; k++) { cudaFreeHost(buf[k]); cudaEventDestroy(ev[k]); }
    cudaStreamDestroy(st);
  };
  std::vector<std::thread> th;
  for (int i = 0; i < nt; i++) th.emplace_back(worker);
  for (auto& t : th) t.join();
  if (!direct) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  total_ += total.load();
}

void Loader::read_to_host(const std::string& file, uint64_t offset, uint64_t nbytes, void* dst) {
  pread_all(fd_for(file), dst, nbytes, offset);
  total_ += nbytes;
}

}  // namespace ve
