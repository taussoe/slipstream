#include "core/vbin.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/check.h"

namespace ve {

VBin::VBin(const std::string& dir, Arena& arena, Loader& loader, const std::vector<std::string>& host_only)
    : file_(dir + "/weights.vbin") {
  index_ = Json::parse_file(dir + "/index.json");
  fd_ = ::open(file_.c_str(), O_RDONLY);
  VE_CHECK(fd_ >= 0, "open %s", file_.c_str());

  // load in file order: sequential reads are much faster on NVMe than index (name) order
  std::vector<std::pair<uint64_t, std::string>> order;
  for (auto& [name, j] : index_["tensors"].obj) {
    VTensor t;
    t.kind = j["kind"].as_str();
    if (t.kind == "group" || t.kind == "mx8") continue;   // metadata only (row parts / mx8 group stored as .mx8 / .mx8s)
    if (t.kind == "fp4") {
      t.n = (int)j["n"].as_int(); t.n_logical = (int)j["n_logical"].as_int(); t.k = (int)j["k"].as_int();
      t.scale2 = (float)j["scale2"].as_double();
      t.native = j.has("layout") && j["layout"].as_str() == "nvf4";
      t.w_off = j["w"].as_int(); t.s_off = j["s"].as_int();
      t.bytes = (uint64_t)t.n * t.k / 2 + (uint64_t)t.n * t.k / 16;
      t.off = t.w_off;
    } else {
      for (auto& d : j["shape"].arr) t.shape.push_back(d.as_int());
      t.off = j["off"].as_int(); t.bytes = j["bytes"].as_int();
    }
    order.emplace_back(t.off, name);
    t_.emplace(name, std::move(t));
  }
  std::sort(order.begin(), order.end());

  auto t0 = std::chrono::steady_clock::now();
  std::vector<Loader::Range> ranges;   // read together (parallel O_DIRECT chunks), after every allocation
  for (auto& [off, name] : order) {
    VTensor& t = t_.at(name);
    bool host = false;
    for (auto& h : host_only)   // substring, or a prefix when it starts with '^'
      host |= h[0] == '^' ? name.compare(0, h.size() - 1, h, 1) == 0 : name.find(h) != std::string::npos;
    if (host) continue;
    if (t.kind == "fp4") {
      const uint64_t wb = (uint64_t)t.n * t.k / 2, sb = (uint64_t)t.n * t.k / 16;
      void* w = arena.alloc(wb);
      void* s = arena.alloc(sb);
      ranges.push_back({t.w_off, wb, w});
      ranges.push_back({t.s_off, sb, s});
      t.fp4 = {static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(s), t.scale2, t.n, t.k};
      dev_bytes_ += wb + sb;
    } else {
      t.dev = arena.alloc(t.bytes);
      ranges.push_back({t.off, t.bytes, t.dev});
      dev_bytes_ += t.bytes;
    }
  }
  loader.read_batch_to_device(file_, std::move(ranges));
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[vbin] %zu tensors, %.2f GB on device in %.1f s (%.2f GB/s)\n", t_.size(), dev_bytes_ / 1e9, s,
               dev_bytes_ / 1e9 / s);
}

const VTensor& VBin::get(const std::string& name) const {
  auto it = t_.find(name);
  VE_CHECK(it != t_.end(), "vbin: missing tensor %s", name.c_str());
  return it->second;
}

const Fp4Matrix& VBin::fp4(const std::string& name) const {
  const VTensor& t = get(name);
  VE_CHECK(t.kind == "fp4" && t.fp4.w, "vbin: %s is not a device fp4 tensor", name.c_str());
  return t.fp4;
}

void VBin::read_host(const std::string& name, uint64_t off, uint64_t n, void* dst) const {
  const VTensor& t = get(name);
  VE_CHECK(off + n <= t.bytes, "vbin: read past end of %s", name.c_str());
  uint8_t* p = static_cast<uint8_t*>(dst);
  uint64_t pos = t.off + off;
  while (n) {
    ssize_t r = ::pread(fd_, p, n, pos);
    VE_CHECK(r > 0, "vbin: pread failed");
    p += r; n -= r; pos += r;
  }
}

}  // namespace ve

namespace ve {

VBin::~VBin() {
  if (prefetch_.joinable()) prefetch_.join();
}

void VBin::prefetch_host_async(const std::vector<std::string>& names) {
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (auto& n : names) ranges.emplace_back(get(n).off, get(n).bytes);
  std::sort(ranges.begin(), ranges.end());
  const std::string file = file_;
  prefetch_ = std::thread([ranges, file] {
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) return;
    std::vector<uint8_t> buf(16 << 20);
    uint64_t total = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& [off, len] : ranges)
      for (uint64_t o = 0; o < len; o += buf.size()) {
        const ssize_t r = ::pread(fd, buf.data(), std::min<uint64_t>(buf.size(), len - o), off + o);
        if (r <= 0) break;
        total += r;
      }
    ::close(fd);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[vbin] host tensors prefetched into page cache: %.1f GB in %.1f s\n", total / 1e9, s);
  });
}

const uint8_t* VBin::host_ptr(const std::string& name) const {
  if (!map_) {
    struct stat st;
    VE_CHECK(fstat(fd_, &st) == 0, "fstat %s", file_.c_str());
    map_len_ = (size_t)st.st_size;
    void* p = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd_, 0);
    VE_CHECK(p != MAP_FAILED, "mmap %s", file_.c_str());
    madvise(p, map_len_, MADV_RANDOM);   // row gathers: no readahead
    map_ = static_cast<const uint8_t*>(p);
  }
  return map_ + get(name).off;
}

}  // namespace ve
