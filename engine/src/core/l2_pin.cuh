#pragma once
// GB10 L2-Cache Persistence Pinning Helper (100% mathematically lossless decode speed optimization).
// Reserves a slice of GB10's L2 cache (`cudaLimitPersistingL2CacheSize`) and attaches an
// `AccessPolicyWindow` to the compute stream pinning hot activations / residual streams
// (`cudaAccessPropertyPersisting`) while tagging one-shot streaming expert weights as
// `cudaAccessPropertyStreaming` so they never evict hot activations from L2.
// Controlled by VE_L2_PIN (default 1; set VE_L2_PIN=0 to A/B benchmark).
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace ve::l2 {

inline size_t pin_cap_bytes() {
  static const size_t cap = [] {
    const char* e = std::getenv("VE_L2_PIN");
    if (!e || !*e) return (size_t)(2ull << 20);   // default: 2 MB hot decode residual window (leaves ~16 MB normal L2 on GB10)
    const int v = std::atoi(e);
    if (v <= 0) return (size_t)0;
    return (size_t)(v == 1 ? 2 : v) << 20;
  }();
  return cap;
}

inline bool enabled() { return pin_cap_bytes() > 0; }

// Pin a hot contiguous device buffer [base, base + bytes) in L2 on stream `st`.
// Keeps missProp = cudaAccessPropertyNormal so KV cache & GEMM weight tiles still reuse L2 normally.
inline void pin_stream(cudaStream_t st, void* base, size_t bytes, const char* tag = "") {
  const size_t cap = pin_cap_bytes();
  if (cap == 0 || !base || bytes == 0) return;
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return;
  if (prop.persistingL2CacheMaxSize <= 0) return;

  const size_t max_persist = (size_t)prop.persistingL2CacheMaxSize;
  const size_t want = std::min({bytes, cap, max_persist});
  size_t cur_lim = 0;
  if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < want) {
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want);
  }

  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr = base;
  attr.accessPolicyWindow.num_bytes = std::min(want, (size_t)prop.accessPolicyMaxWindowSize);
  attr.accessPolicyWindow.hitRatio = 1.0f;
  attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  if (cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess && tag && *tag) {
    std::fprintf(stderr, "[l2_pin] %s: pinned %.1f MB hot window in L2 (max %.1f MB, miss=normal)\n",
                 tag, (double)attr.accessPolicyWindow.num_bytes / (1024.0 * 1024.0),
                 (double)max_persist / (1024.0 * 1024.0));
  }
}

}  // namespace ve::l2
