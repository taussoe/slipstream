#pragma once
// Device side of ve::Comm, shared with kernels that consume an all-reduce directly (fused finish): the control
// block layout and the descriptor a consumer needs to wait for the peer's partial and advance the sequence.
#include <cstddef>
#include <cstdint>
#include <cuda/atomic>

namespace ve {

constexpr int COMM_SLOTS = 8;   // a slot is reused only after COMM_SLOTS later collectives completed on both ranks

// (fields polled by different agents sit in separate 128-byte lines: the GPU's finishing blocks spin on recv_seq while
// the CPU proxy polls send_seq and writes recv_seq; sharing one line made them fight over it)
struct CommCtrl {
  alignas(128) uint32_t seq;        // finished collectives (advanced by the finishing kernel)
  alignas(128) uint32_t send_seq;   // published by the GPU after the slot is filled
  alignas(128) uint32_t recv_seq;   // published by the proxy when the peer's message for that sequence arrived
  alignas(128) uint32_t stop;
  uint32_t bytes[COMM_SLOTS];   // message size per slot
  unsigned long long* gtrace;   // VE_COMM_TRACE: [3][COMM_TRACE_N] GPU globaltimer: publish, peer's data seen, consumer start
  uint32_t post_seq;     // posted collectives (advanced by the posting kernel): several posts may precede their
                         // finishes (pipelined prefill), as long as fewer than COMM_SLOTS are in flight
};

// What a fused consumer needs to finish an all-reduce posted with Comm::allreduce_post. ctrl == nullptr: no
// collective (single node), the local buffer already holds the full sum.
struct CommFinish {
  CommCtrl* ctrl = nullptr;
  const uint8_t* recv = nullptr;   // device alias of the pinned receive slots
  size_t slot_bytes = 0;
  int rank = 0;
  unsigned* done = nullptr;        // zero-initialised block counter (reset by the last block)
  unsigned* seen = nullptr;        // device word: the last sequence the polling block saw arrive (nullptr: every block polls)
  int f16 = 0;                     // the message carries f16 partials (allreduce_post_f16): sum f16(p0) + f16(p1)
};

// What a fused producer needs to post its output (instead of a separate copy kernel): it writes the values into
// the send slot of the next sequence number and the last block publishes it to the proxy.
struct CommPost {
  CommCtrl* ctrl = nullptr;
  uint8_t* send = nullptr;   // device alias of the pinned send slots
  size_t slot_bytes = 0;
  unsigned* done = nullptr;  // zero-initialised block counter (reset by the last block)
};

constexpr int COMM_TRACE_N = 4096;

#ifdef __CUDACC__
__device__ __forceinline__ void comm_trace(const CommCtrl* c, int which, uint32_t seq) {
  unsigned long long* t = c->gtrace;
  if (!t) return;
  unsigned long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  t[which * COMM_TRACE_N + (seq % COMM_TRACE_N)] = g;
}
// Every block calls begin (thread 0 spins until the peer's data of this sequence arrived) and end (the last
// block advances ctrl->seq). Returns the peer's partial for this sequence.
// Every block calls begin (one block polls the peer's arrival in host memory and relays it through a device word; the
// others wait on that word in L2) and end (the last block advances ctrl->seq). Only thread 0 reads the host-side
// sequence: thousands of threads reading pinned host memory, or hundreds of blocks polling it, slow the C2C path and
// with it the peer's message (measured: 128 KB all-reduce 75 us inside the step vs 27 us alone). Returns the peer's
// partial for this sequence.
// Waits for the peer's message of the next sequence and returns that sequence to every thread of the block. Only
// thread 0 reads the host-side sequence, and only block (0,0,0) polls recv_seq in host memory: it relays the arrival
// through the device word `seen` (nullptr: every block polls). Thousands of threads reading pinned host memory, or
// hundreds of blocks polling it, slowed the C2C path and with it the peer's message (128 KB all-reduce inside a step:
// 75 us vs 27 us alone). The other blocks also check the host word every 1024 tries (no scheduling dependence).
__device__ __forceinline__ uint32_t comm_wait_seq(CommCtrl* ctrl, unsigned* seen) {
  __shared__ uint32_t s_seq;
  if (threadIdx.x == 0) {
    const uint32_t q = ctrl->seq + 1;
    const bool poller = !seen || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0);
    if (poller) {
      comm_trace(ctrl, 2, q);   // consumer started
      while (cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->recv_seq).load(cuda::memory_order_acquire) < q) { }
      if (seen) cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*seen).store(q, cuda::memory_order_release);
      comm_trace(ctrl, 1, q);
    } else {
      for (unsigned it = 0;; it++) {
        if (cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*seen).load(cuda::memory_order_acquire) >= q) break;
        if ((it & 1023) == 1023 &&
            cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->recv_seq).load(cuda::memory_order_acquire) >= q) break;
      }
    }
    s_seq = q;
  }
  __syncthreads();
  return s_seq;
}

// Every block calls begin and end (the last block advances ctrl->seq). Returns the peer's partial for this sequence.
__device__ __forceinline__ const float* comm_finish_begin(const CommFinish& cf, uint32_t& seq) {
  seq = comm_wait_seq(cf.ctrl, cf.seen);
  return reinterpret_cast<const float*>(cf.recv + (size_t)(seq % COMM_SLOTS) * cf.slot_bytes);
}
__device__ __forceinline__ void comm_finish_end(const CommFinish& cf, uint32_t seq) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(cf.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) { *cf.done = 0; cf.ctrl->seq = seq; }
  }
}
__device__ __forceinline__ float* comm_post_slot(const CommPost& cp, uint32_t& seq) {
  seq = cp.ctrl->post_seq + 1;
  return reinterpret_cast<float*>(cp.send + (size_t)(seq % COMM_SLOTS) * cp.slot_bytes);
}
__device__ __forceinline__ void comm_post_end(const CommPost& cp, uint32_t seq, size_t n_bytes) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(cp.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
      *cp.done = 0;
      cp.ctrl->post_seq = seq;
      cp.ctrl->bytes[seq % COMM_SLOTS] = (uint32_t)n_bytes;
      __threadfence_system();
      cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(cp.ctrl->send_seq).store(seq, cuda::memory_order_release);
      comm_trace(cp.ctrl, 0, seq);
    }
  }
}
// fixed rank order -> both ranks compute bit-identical sums
__device__ __forceinline__ float comm_sum(const CommFinish& cf, float local, float remote) {
  return cf.rank == 0 ? local + remote : remote + local;
}
#endif

}  // namespace ve
