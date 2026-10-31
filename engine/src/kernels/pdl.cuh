#pragma once
#include <cstdio>
// Programmatic dependent launch (PDL, sm_90+). A kernel launched with launch_pdl may start while its predecessor in
// the stream is still running: it must call pdl_wait() before reading anything the predecessor (or earlier work)
// writes -- static weights may be fetched before. Predecessors call pdl_trigger() early so that such a successor
// can launch; pdl_wait() still waits for the predecessor's completion and memory flush. Both instructions are
// no-ops for kernels launched without the attribute. In CUDA graphs the dependency becomes a programmatic edge.
#include <cstdlib>
#include <utility>

#include <cuda_runtime.h>

#include "core/check.h"

namespace ve {

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

inline bool pdl_enabled() {
  static const bool on = [] { const char* e = std::getenv("VE_PDL"); return !(e && std::atoi(e) == 0); }();
  return on;
}

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl_enabled() ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
  if (e != cudaSuccess) {   // name the kernel and its configuration
    const char* name = "?";
    cudaFuncGetName(&name, reinterpret_cast<const void*>(kernel));
    std::fprintf(stderr, "launch_pdl: %s grid (%u,%u,%u) block (%u,%u,%u) smem %zu\n", name, grid.x, grid.y, grid.z, block.x,
                 block.y, block.z, smem);
  }
  VE_CUDA(e);
}

}  // namespace ve
