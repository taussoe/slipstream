#pragma once
// Two-node collectives for DGX Spark pairs (GB10 + ConnectX-7, no GPUDirect RDMA).
//
// "C2C proxy" design (bench/phase0/c2c_allreduce.cu, 6 us GPU-to-GPU for 8 KB): GPU kernels write the local
// partial into a pinned host slot (coherent over NVLink-C2C) and publish a sequence number; a pinned Grace core
// posts one RDMA WRITE_WITH_IMM of the slot into the peer's receive slot; the peer's proxy polls its completion
// queue and publishes the sequence number to its GPU, whose kernels spin on it and combine the data.
//
// Everything the kernels need (sequence counter, slot index, message size) lives in device-visible memory, so
// collectives are CUDA-graph capturable and replay correctly: both ranks issue the same sequence of calls.
// all-reduce sums in fixed rank order (rank 0 partial + rank 1 partial) -> bit-identical results on both ranks.
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

namespace ve {

struct CommCtrl;   // pinned, mapped control block (sequence numbers, sizes), see comm_dev.cuh
struct CommFinish;
struct CommPost;

class Comm {
 public:
  // rank 0 listens on tcp `port` for the bootstrap; rank 1 connects to `peer_ip`. ib_dev e.g. "rocep1s0f1".
  Comm(int rank, const std::string& ib_dev, const std::string& peer_ip, int port, size_t max_bytes);
  ~Comm();
  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;

  int rank() const { return rank_; }
  // In-place sum of n floats across both ranks (fixed order r0 + r1). Graph-capturable.
  void allreduce(float* buf, size_t n, cudaStream_t st);
  // Split all-reduce: post the local partial now; a consumer kernel finishes it (comm_finish_begin/end with
  // finish_desc()) and combines local + remote itself. Graph-capturable.
  void allreduce_post(const float* buf, size_t n, cudaStream_t st);
  // same with f16 partials on the wire (half the bytes); the consumer must use finish_desc(true)
  void allreduce_post_f16(const float* buf, size_t n, cudaStream_t st);
  // in-place all-reduce with f16 partials: buf = f16(p0) + f16(p1) in fp32, rank order. Graph-capturable.
  void allreduce_f16(float* buf, size_t n, cudaStream_t st);
  // bf16 partials on the wire (fp32's range): post now, finish later (in post order), or both
  void allreduce_post_bf16(const float* buf, size_t n, cudaStream_t st);
  void allreduce_finish_bf16(float* buf, size_t n, cudaStream_t st);
  void allreduce_bf16(float* buf, size_t n, cudaStream_t st);
  size_t slot_bytes() const { return max_bytes_; }   // the largest message
  // the slot size a process uses: VE_COMM_SLOT_MB (both ranks must agree; ctl.sh forwards it), else dflt
  static size_t slot_size(size_t dflt) {
    const char* e = std::getenv("VE_COMM_SLOT_MB");
    return e && std::atoi(e) > 0 ? (size_t)std::atoi(e) << 20 : dflt;
  }
  // finish of the oldest posted all-reduce (allreduce_post / allreduce_post_f16) into buf (in place, rank order) by a
  // separate bounded-grid kernel: posts and finishes may interleave with other work (pipelined prefill halves)
  void allreduce_finish(float* buf, size_t n, cudaStream_t st);
  void allreduce_finish_f16(float* buf, size_t n, cudaStream_t st);
  // waits for the peer's next message and advances the sequence; the caller combines the slot (finish_desc) itself
  void wait_next(cudaStream_t st);
  CommFinish finish_desc(bool f16 = false);
  CommPost post_desc(size_t n_bytes);   // for a producer kernel that posts its own output (comm_post_slot/end)
  // Sends n floats from `local` and receives the peer's n floats into `remote`. Graph-capturable.
  void exchange(const float* local, float* remote, size_t n, cudaStream_t st);
  // Split exchange (all-gather of two halves): post n_bytes (multiple of 4) now, copy the peer's message of the
  // same size into `remote` later. Finishes must come in the order of their posts (like allreduce_post).
  void gather_post(const void* local, size_t n_bytes, cudaStream_t st);
  void gather_finish(void* remote, size_t n_bytes, cudaStream_t st);
  // Host-side barrier over the bootstrap socket (setup / teardown only).
  void barrier();
  // Small host messages (leader -> follower step commands), over the bootstrap TCP socket.
  void send_host(const void* p, size_t n);
  void recv_host(void* p, size_t n);

 private:
  void post(const void* local, size_t n_bytes, cudaStream_t st);   // copy into send slot + publish
  void proxy_loop();

  int rank_;
  int sock_ = -1;
  size_t max_bytes_;
  CommCtrl* ctrl_ = nullptr;   // host pointer; dctrl_ = device alias
  CommCtrl* dctrl_ = nullptr;
  uint8_t *send_ = nullptr, *recv_ = nullptr;      // pinned slots [SLOTS][max_bytes]
  uint8_t *dsend_ = nullptr, *drecv_ = nullptr;    // device aliases
  void* ib_ = nullptr;   // verbs state (opaque)
  std::thread proxy_;
  // VE_COMM_TRACE: per sequence (mod COMM_TRACE_N) proxy times (CLOCK_REALTIME ns): send seen, posted, peer message
  // completed, recv published; GPU times (globaltimer) in gtrace_ [publish][seen]; gt_off_ = globaltimer - realtime
  bool trace_ = false;
  std::vector<unsigned long long> ct_[4];
  unsigned long long* gtrace_ = nullptr;
  long long gt_off_ = 0;
  void trace_dump();
};

}  // namespace ve
