#pragma once
// GB10 Zero-Copy Mapped Unified-Memory GPU Wrapper for ve::ExpertCache (Tier 4).
// Allocates the Hot-Expert Pool via `cudaHostAlloc(..., cudaHostAllocMapped)` so Grace Arm cores
// stream cold experts from NVMe (~12.5 GB/s parallel pread) straight into LPDDR5x while Blackwell
// SM kernels read the exact same physical pages over NVLink-C2C via `dev_ptr()` with ZERO cudaMemcpy!
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/expert_cache.h"

namespace ve {

class GpuExpertCache {
 public:
  GpuExpertCache() = default;
  ~GpuExpertCache() { close(); }

  GpuExpertCache(const GpuExpertCache&) = delete;
  GpuExpertCache& operator=(const GpuExpertCache&) = delete;

  bool init(const std::string& backing_file, size_t hot_slots, size_t slot_bytes) {
    close();
    if (hot_slots == 0 || slot_bytes == 0) return false;
    const size_t total = hot_slots * slot_bytes;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, total, cudaHostAllocMapped) != cudaSuccess) return false;
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
      cudaFreeHost(hp);
      return false;
    }
    host_pool_ = static_cast<uint8_t*>(hp);
    dev_pool_ = static_cast<uint8_t*>(dp);
    slot_bytes_ = slot_bytes;
    if (!cache_.init(backing_file, hot_slots, slot_bytes, host_pool_)) {
      close();
      return false;
    }
    return true;
  }

  void close() {
    cache_.close();
    if (host_pool_) {
      cudaFreeHost(host_pool_);
      host_pool_ = nullptr;
      dev_pool_ = nullptr;
    }
    slot_bytes_ = 0;
  }

  void register_expert(int layer, int expert, const ExpertCache::ExpertLoc& loc) {
    cache_.register_expert(layer, expert, loc);
  }

  // Acquire device-accessible zero-copy pointer for (layer, expert) in GB10 unified memory.
  const uint8_t* acquire_device(int layer, int expert, int* out_bits = nullptr) {
    const uint8_t* hp = cache_.acquire(layer, expert, out_bits);
    if (!hp || !host_pool_) return nullptr;
    const size_t off = (size_t)(hp - host_pool_);
    return dev_pool_ + off;
  }

  void unpin(int layer, int expert) { cache_.unpin(layer, expert); }
  void unpin_all() { cache_.unpin_all(); }
  void prefetch_async(int layer, const std::vector<int>& predicted_experts) {
    cache_.prefetch_async(layer, predicted_experts);
  }
  void wait_prefetch() { cache_.wait_prefetch(); }
  ExpertCache::Stats stats() const { return cache_.stats(); }

 private:
  ExpertCache cache_;
  uint8_t* host_pool_ = nullptr;
  uint8_t* dev_pool_ = nullptr;
  size_t slot_bytes_ = 0;
};

}  // namespace ve
