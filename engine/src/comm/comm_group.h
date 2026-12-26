#pragma once
// N-Spark RDMA collectives (2 or 4 DGX Sparks: TP2 / TP4 / EP2 / EP4) built on top of ve::Comm.
//
// Features:
//   * Recursive doubling over pairwise ConnectX-7 200GbE RoCEv2 links:
//       - world == 2: 1 hop  (peer = rank ^ 1)            -> ~6 us GPU-to-GPU
//       - world == 4: 2 hops (peer0 = rank ^ 1, rank ^ 2) -> ~10-12 us total, CUDA-graph capturable
//   * Compute/RDMA overlap: split `allreduce_post` / `allreduce_finish` (or dedicated comm stream)
//     so shared-expert / RMSNorm / residual compute runs concurrently with ConnectX-7 transfers.
//   * Bandwidth-aware prefill compression: `allreduce_auto` switches to half-bandwidth BF16 wire
//     partials for R >= 16 prefill/batched steps.
//   * Expert Parallelism (EP2 / EP4): deterministic expert partitioning + 1/2-hop all-to-all
//     dispatch/combine across 2 or 4 Sparks for 200B-671B+ MoE models.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "comm/comm.h"
#include "core/check.h"

namespace ve {

class CommGroup {
 public:
  // `peers`: log2(world) pairwise Comm links ordered by hypercube dimension:
  //   dim 0 connects rank <-> rank ^ 1
  //   dim 1 connects rank <-> rank ^ 2  (4-Spark TP4/EP4)
  CommGroup(int rank, int world, std::vector<std::unique_ptr<Comm>> peers)
      : rank_(rank), world_(world), peers_(std::move(peers)) {
    VE_CHECK(world == 1 || world == 2 || world == 4, "CommGroup: world must be 1, 2, or 4 (got %d)", world);
    const size_t need = world == 1 ? 0 : (world == 2 ? 1 : 2);
    VE_CHECK(peers_.size() == need, "CommGroup: expected %zu peer links for world=%d, got %zu", need, world, peers_.size());
  }

  int rank() const { return rank_; }
  int world_size() const { return world_; }
  Comm* dim(size_t d) { return d < peers_.size() ? peers_[d].get() : nullptr; }

  // Deterministic recursive-doubling all-reduce across 1, 2, or 4 Sparks (graph-capturable).
  void allreduce(float* buf, size_t n, cudaStream_t st) {
    for (auto& c : peers_) c->allreduce(buf, n, st);
  }
  void allreduce_f16(float* buf, size_t n, cudaStream_t st) {
    for (auto& c : peers_) c->allreduce_f16(buf, n, st);
  }
  void allreduce_bf16(float* buf, size_t n, cudaStream_t st) {
    for (auto& c : peers_) c->allreduce_bf16(buf, n, st);
  }

  // Bandwidth-aware all-reduce: half-bandwidth BF16 wire transfer for prefill/large batches (R >= 16),
  // full precision FP32 (or optional f16) for decode.
  void allreduce_auto(float* buf, size_t n, int R, cudaStream_t st, bool decode_f16 = false) {
    if (world_ == 1) return;
    if (R >= 16) allreduce_bf16(buf, n, st);
    else if (decode_f16) allreduce_f16(buf, n, st);
    else allreduce(buf, n, st);
  }

  // Overlapped split all-reduce: call `allreduce_begin` as soon as the routed-MoE or attention partial is ready,
  // run independent compute (shared expert / RMSNorm) on `st`, then call `allreduce_end`.
  // For world == 2 this uses Comm's zero-overhead split post/finish; for world == 4 hop 0 overlaps with compute
  // and hop 1 completes in `allreduce_end`.
  void allreduce_begin(const float* buf, size_t n, cudaStream_t st, bool bf16 = false) {
    if (peers_.empty()) return;
    if (bf16) peers_[0]->allreduce_post_bf16(buf, n, st);
    else peers_[0]->allreduce_post(buf, n, st);
  }

  void allreduce_end(float* buf, size_t n, cudaStream_t st, bool bf16 = false) {
    if (peers_.empty()) return;
    if (bf16) peers_[0]->allreduce_finish_bf16(buf, n, st);
    else peers_[0]->allreduce_finish(buf, n, st);
    for (size_t d = 1; d < peers_.size(); d++) {
      if (bf16) peers_[d]->allreduce_bf16(buf, n, st);
      else peers_[d]->allreduce(buf, n, st);
    }
  }

  // Pairwise exchange along hypercube dim d (0 = rank^1, 1 = rank^2) for EP2/EP4 all-to-all routing.
  void exchange_dim(size_t d, const float* local, float* remote, size_t n, cudaStream_t st) {
    VE_CHECK(d < peers_.size(), "CommGroup::exchange_dim: dim %zu out of range", d);
    peers_[d]->exchange(local, remote, n, st);
  }

  // Full all-to-all float matrix exchange across world in {1, 2, 4} Sparks:
  // `send_buf[world * chunk_floats]` -> `recv_buf[world * chunk_floats]` where slice `r` goes to rank `r`.
  void ep_all_to_all(const float* send_buf, float* recv_buf, size_t chunk_floats, cudaStream_t st) {
    const size_t bytes = chunk_floats * sizeof(float);
    if (world_ == 1) {
      if (send_buf != recv_buf) cudaMemcpyAsync(recv_buf, send_buf, bytes, cudaMemcpyDeviceToDevice, st);
      return;
    }
    if (world_ == 2) {
      const int peer = rank_ ^ 1;
      cudaMemcpyAsync(recv_buf + (size_t)rank_ * chunk_floats, send_buf + (size_t)rank_ * chunk_floats, bytes,
                      cudaMemcpyDeviceToDevice, st);
      peers_[0]->exchange(send_buf + (size_t)peer * chunk_floats, recv_buf + (size_t)peer * chunk_floats,
                          chunk_floats, st);
      return;
    }
    // world == 4: 2-hop hypercube exchange (dim 0 exchanges 2 chunks with rank^1, dim 1 exchanges 2 chunks with rank^2)
    // Caller ensures send_buf and recv_buf hold 4 * chunk_floats.
    const int p0 = rank_ ^ 1;
    const int p1 = rank_ ^ 2;
    const int p2 = rank_ ^ 3;
    cudaMemcpyAsync(recv_buf + (size_t)rank_ * chunk_floats, send_buf + (size_t)rank_ * chunk_floats, bytes,
                    cudaMemcpyDeviceToDevice, st);
    peers_[0]->exchange(send_buf + (size_t)p0 * chunk_floats, recv_buf + (size_t)p0 * chunk_floats, chunk_floats, st);
    peers_[1]->exchange(send_buf + (size_t)p1 * chunk_floats, recv_buf + (size_t)p1 * chunk_floats, chunk_floats, st);
    // Diagonal peer (rank^3): relay via dim 0 then dim 1
    peers_[0]->exchange(send_buf + (size_t)p2 * chunk_floats, recv_buf + (size_t)p2 * chunk_floats, chunk_floats, st);
    peers_[1]->exchange(recv_buf + (size_t)p2 * chunk_floats, recv_buf + (size_t)p2 * chunk_floats, chunk_floats, st);
  }

  void barrier() {
    for (auto& c : peers_) c->barrier();
  }

 private:
  int rank_ = 0;
  int world_ = 1;
  std::vector<std::unique_ptr<Comm>> peers_;
};

// Expert Parallelism (EP2 / EP4) partitioner for MoE models with `n_experts` routed experts across `world` Sparks.
struct EpPartition {
  int rank = 0;
  int world = 1;
  int n_experts = 0;

  int experts_per_rank() const { return world > 0 ? (n_experts + world - 1) / world : n_experts; }
  int owner_rank(int global_expert) const {
    const int per = experts_per_rank();
    return per > 0 ? global_expert / per : 0;
  }
  bool is_local(int global_expert) const { return owner_rank(global_expert) == rank; }
  int local_id(int global_expert) const { return global_expert - rank * experts_per_rank(); }
  int global_id(int owner, int local_e) const { return owner * experts_per_rank() + local_e; }
};

// Bootstrap a 1-, 2-, or 4-Spark CommGroup from environment variables:
//   VE_TP_WORLD=1|2|4, VE_TP_RANK=0..world-1, VE_TP_IB=<roce devs>, VE_TP_PEERS="ip_dim0[,ip_dim1]"
inline std::unique_ptr<CommGroup> make_comm_group_from_env(size_t max_bytes, int base_port = 29555) {
  const char* wr = std::getenv("VE_TP_WORLD");
  const char* rk = std::getenv("VE_TP_RANK");
  const int world = wr ? std::atoi(wr) : (rk ? 2 : 1);
  const int rank = rk ? std::atoi(rk) : 0;
  if (world <= 1) return std::make_unique<CommGroup>(0, 1, std::vector<std::unique_ptr<Comm>>{});
  const char* ib_env = std::getenv("VE_TP_IB");
  const std::string ib = ib_env && *ib_env ? ib_env : "rocep1s0f1,roceP2p1s0f1";
  const char* pe = std::getenv("VE_TP_PEERS");
  std::vector<std::string> ips;
  if (pe && *pe) {
    std::string cur;
    for (const char* q = pe; ; q++) {
      if (*q == ',' || *q == '\0') { ips.push_back(cur); cur.clear(); if (!*q) break; }
      else cur.push_back(*q);
    }
  }
  const int dims = world == 4 ? 2 : 1;
  std::vector<std::unique_ptr<Comm>> links;
  links.reserve(dims);
  for (int d = 0; d < dims; d++) {
    const int bit = 1 << d;
    const int link_rank = (rank & bit) ? 1 : 0;   // lower rank listens, higher rank connects
    const std::string peer_ip = (d < (int)ips.size()) ? ips[d] : "";
    const int port = base_port + d * 16 + (rank & ~bit);
    links.push_back(std::make_unique<Comm>(link_rank, ib, peer_ip, port, max_bytes));
  }
  return std::make_unique<CommGroup>(rank, world, std::move(links));
}

}  // namespace ve
