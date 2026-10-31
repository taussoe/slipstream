#pragma once
// Decode megakernel infrastructure (research/12-glm-megakernel.md): one persistent kernel walks a static list of ops;
// every op is the __device__ body of an existing kernel, run over its virtual blocks by the resident blocks
// (block b takes virtual blocks b, b + gridDim.x, ...). A grid barrier separates dependent ops.
//
// Blocks are MEGA_THREADS (128) threads; bodies get their virtual block index and grid shape as arguments and use a
// dynamic shared-memory buffer (MegaCtx::smem) instead of static __shared__ arrays.
#include <cstdint>

#include <cuda_runtime.h>

namespace ve::mega {

constexpr int MEGA_THREADS = 128;
constexpr int MAX_ARGS = 24;

// grid barrier state (device memory, zero-initialized): arrival counter + generation
struct Barrier {
  unsigned count;
  unsigned gen;
};

// one op: kind (dispatch id), virtual grid, barrier after it, raw argument words (pointers / ints / floats)
struct Op {
  int kind;
  int gx, gy, gz;        // virtual grid
  int barrier_after;     // 1: all blocks wait here before the next op starts
  int pad[3];
  unsigned long long a[MAX_ARGS];
};

struct Ctx {
  unsigned char* smem;   // dynamic shared memory of the block
  int nblocks;           // resident blocks (gridDim.x)
};

// sense-reversing grid barrier over all resident blocks (requires every block to be resident: cooperative launch)
__device__ __forceinline__ void grid_barrier(Barrier* b, unsigned nblocks) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* vgen = &b->gen;
    const unsigned g = *vgen;
    __threadfence();
    if (atomicAdd(&b->count, 1u) == nblocks - 1) {
      b->count = 0;
      __threadfence();
      atomicAdd(&b->gen, 1u);
    } else {
      while (*vgen == g) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
}

// 128-thread kernel bodies: run as one block of 128 threads (kernel path) or as one half of a 256-thread megakernel
// block (two virtual blocks side by side); thread id within the body, its barrier (named barrier per half: never 0,
// which __syncthreads uses) and its half of the shared memory
__device__ __forceinline__ int t128() { return threadIdx.x & 127; }
// (constant barrier ids: a register id makes ptxas reserve all 16 named barriers -> one block per SM)
__device__ __forceinline__ void sync128() {
  if ((threadIdx.x >> 7) & 1) asm volatile("bar.sync 2, 128;" ::: "memory");
  else asm volatile("bar.sync 1, 128;" ::: "memory");
}
__device__ __forceinline__ unsigned char* half_smem(unsigned char* smem, size_t half_bytes) {
  return smem + ((threadIdx.x >> 7) & 1) * half_bytes;
}

// typed access to an op's raw argument words
template <typename T>
__device__ __forceinline__ T arg(const Op& op, int i) {
  static_assert(sizeof(T) <= 8, "op args are 64-bit words");
  T v;
  memcpy(&v, &op.a[i], sizeof(T));
  return v;
}

}  // namespace ve::mega
