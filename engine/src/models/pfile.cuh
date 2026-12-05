#pragma once
// Sequential O_DIRECT files through a pinned staging buffer: the prefix cache's entries on disk (dsv41, glm5). Parts are
// padded to PALIGN; writes go through put / align_w / finish_w, reads through get / align_r. Falls back to buffered I/O
// where O_DIRECT is refused.
#include <cstdint>
#include <cstring>
#include <string>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include "core/check.h"

namespace ve::pfile {

constexpr size_t PALIGN = 4096;

// sequential O_DIRECT file through a pinned staging buffer (falls back to buffered I/O where O_DIRECT is refused)
struct PFile {
  int fd = -1;
  uint8_t* buf;
  size_t cap, used = 0, avail = 0;
  off_t off = 0, size = 0;
  bool ok = true;
  // trunc = false (writing): the file keeps its contents; seek() to where the write continues
  PFile(const std::string& path, bool wr, uint8_t* b, size_t c, bool trunc = true) : buf(b), cap(c) {
    const int fl = wr ? O_WRONLY | O_CREAT | (trunc ? O_TRUNC : 0) : O_RDONLY;
    fd = ::open(path.c_str(), fl | O_DIRECT, 0600);
    if (fd < 0) fd = ::open(path.c_str(), fl, 0600);
    ok = fd >= 0;
    if (ok && !wr) size = ::lseek(fd, 0, SEEK_END);
  }
  ~PFile() { if (fd >= 0) ::close(fd); }
  bool io(bool wr, size_t n) {   // n: a multiple of PALIGN (the file's parts are padded to it)
    size_t d = 0;
    while (ok && d < n) {
      const ssize_t r = wr ? ::pwrite(fd, buf + d, n - d, off + d) : ::pread(fd, buf + d, n - d, off + d);
      if (r <= 0) ok = false;
      else d += (size_t)r;
    }
    off += n;
    return ok;
  }
  // writing: bytes from host (dev = false) or device memory; align_w() pads the part to PALIGN
  void put(const void* p, size_t n, bool dev, cudaStream_t st) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    while (ok && n) {
      const size_t k = std::min(n, cap - used);
      if (dev) {
        VE_CUDA(cudaMemcpyAsync(buf + used, q, k, cudaMemcpyDeviceToHost, st));
        VE_CUDA(cudaStreamSynchronize(st));
      } else {
        std::memcpy(buf + used, q, k);
      }
      used += k; q += k; n -= k;
      if (used == cap) { io(true, cap); used = 0; }
    }
  }
  void align_w() {
    const size_t pad = (PALIGN - used % PALIGN) % PALIGN;
    std::memset(buf + used, 0, pad);
    used += pad;
    if (used == cap) { io(true, cap); used = 0; }
  }
  bool finish_w() {
    align_w();
    if (used) io(true, used);
    used = 0;
    return ok && ::fsync(fd) == 0;
  }
  // reading: the next n bytes into host or device memory; align_r() skips the part's padding
  void get(void* p, size_t n, bool dev, cudaStream_t st) {
    uint8_t* q = static_cast<uint8_t*>(p);
    while (ok && n) {
      if (used == avail) {
        const size_t k = (size_t)std::min<off_t>((off_t)cap, size - off);
        if (k == 0 || k % PALIGN || !io(false, k)) { ok = false; break; }
        avail = k; used = 0;
      }
      const size_t k = std::min(n, avail - used);
      if (dev) {
        VE_CUDA(cudaMemcpyAsync(q, buf + used, k, cudaMemcpyHostToDevice, st));
        VE_CUDA(cudaStreamSynchronize(st));
      } else {
        std::memcpy(q, buf + used, k);
      }
      used += k; q += k; n -= k;
    }
  }
  // continue at `at` (a multiple of PALIGN): writing flushes what the buffer holds first (padded), reading drops it
  bool seek(off_t at, bool wr) {
    if (wr && used) { align_w(); if (used) io(true, used); }
    used = avail = 0;
    off = at;
    return ok;
  }
  void align_r() { used = std::min(avail, used + (PALIGN - used % PALIGN) % PALIGN); }
};

inline std::string base_dir_name(std::string d) {
  while (!d.empty() && d.back() == '/') d.pop_back();
  d = d.substr(d.find_last_of('/') + 1);
  const size_t u = d.rfind("_r");
  return u != std::string::npos && u + 2 < d.size() && d.find_first_not_of("0123456789", u + 2) == std::string::npos
             ? d.substr(0, u)
             : d;
}

// Create per-configuration subdirectory <env_dir>/<fnv1a64(key)> (expanding leading ~/), writing KEY.txt.
inline std::string make_dir(const char* env_dir, const std::string& key) {
  if (!env_dir || !*env_dir) return "";
  std::string root(env_dir);
  if (root.size() >= 2 && root[0] == '~' && root[1] == '/') {
    if (const char* home = std::getenv("HOME")) root = std::string(home) + root.substr(1);
  }
  unsigned long long h = 1469598103934665603ull;
  for (unsigned char ch : key) h = (h ^ ch) * 1099511628211ull;
  char hx[24];
  std::snprintf(hx, sizeof hx, "%016llx", h);
  const std::string pdir = root + "/" + hx;
  const std::string mk = "mkdir -p '" + pdir + "'";
  if (std::system(mk.c_str()) != 0) return "";
  if (std::FILE* f = std::fopen((pdir + "/KEY.txt").c_str(), "w")) {
    std::fprintf(f, "%s\n", key.c_str());
    std::fclose(f);
  }
  return pdir;
}

}  // namespace ve::pfile
