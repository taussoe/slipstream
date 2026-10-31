#pragma once
// slipstream weight file (written by engine/tools/convert_qwen4exp.py): weights.vbin + index.json.
// Device tensors are streamed into one Arena; host-side tensors (the n-gram table) stay in the file and
// are read per token by row (pread), so 28.8 GB of rarely touched rows never occupy unified memory.
#include <cstdint>
#include <map>
#include <thread>
#include <string>
#include <vector>

#include "core/json.h"
#include "core/memory.h"
#include "kernels/fp4_types.h"

namespace ve {

struct VTensor {
  std::string kind;              // fp4 | bf16 | f32 | u8 | i64
  std::vector<int64_t> shape;    // raw kinds
  int n = 0, n_logical = 0, k = 0;
  float scale2 = 1.f;
  uint64_t off = 0, w_off = 0, s_off = 0, bytes = 0;
  void* dev = nullptr;           // raw kinds on device
  Fp4Matrix fp4;                 // fp4 kind on device
  bool native = false;           // fp4 in the native block-scaled-mma layout ("layout": "nvf4")
};

class VBin {
 public:
  // Loads every tensor whose name does not match one of `host_only` substrings ("^prefix": a name prefix) into `arena`.
  VBin(const std::string& dir, Arena& arena, Loader& loader, const std::vector<std::string>& host_only);
  const VTensor& get(const std::string& name) const;
  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const Fp4Matrix& fp4(const std::string& name) const;
  template <class T> const T* dev(const std::string& name) const { return static_cast<const T*>(get(name).dev); }
  // Host read of raw bytes [off, off+n) of a host-only tensor (pread from weights.vbin).
  void read_host(const std::string& name, uint64_t off, uint64_t n, void* dst) const;
  // Read-only mapping of a host-only tensor (whole weights.vbin is mapped once): row gathers become memcpy
  // from page cache instead of one pread syscall per row.
  const uint8_t* host_ptr(const std::string& name) const;
  // Pulls the byte ranges of the given host-only tensors into the page cache with sequential reads on a
  // background thread (non-blocking). Random row gathers from NVMe cost ~90 us per row otherwise.
  void prefetch_host_async(const std::vector<std::string>& names);
  void wait_prefetch() { if (prefetch_.joinable()) prefetch_.join(); }
  ~VBin();
  const Json& config() const { return index_["config"]; }
  const Json& index() const { return index_; }
  uint64_t device_bytes() const { return dev_bytes_; }

 private:
  std::string file_;
  Json index_;
  std::map<std::string, VTensor> t_;
  uint64_t dev_bytes_ = 0;
  int fd_ = -1;
  mutable const uint8_t* map_ = nullptr;
  mutable size_t map_len_ = 0;
  std::thread prefetch_;
};

}  // namespace ve
