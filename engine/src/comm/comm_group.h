#pragma once
// N-Spark RDMA collectives (2 or 4 DGX Sparks: TP2 / TP4 / EP4) built on top of ve::Comm.
//
// Uses recursive doubling over pairwise C2C RoCEv2 links:
//   * world == 2: 1 hop  (peer = rank ^ 1)            -> zero overhead vs ve::Comm
//   * world == 4: 2 hops (peer0 = rank ^ 1, rank ^ 2) -> ~10-12 us total all-reduce, CUDA-graph capturable
// Also provides a 2-hop all-to-all exchange for 4-Spark Expert Parallelism (EP4).
#include <cstddef>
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

  // Pairwise exchange along hypercube dim d (0 = rank^1, 1 = rank^2) for EP4 all-to-all routing.
  void exchange_dim(size_t d, const float* local, float* remote, size_t n, cudaStream_t st) {
    VE_CHECK(d < peers_.size(), "CommGroup::exchange_dim: dim %zu out of range", d);
    peers_[d]->exchange(local, remote, n, st);
  }

  void barrier() {
    for (auto& c : peers_) c->barrier();
  }

 private:
  int rank_ = 0;
  int world_ = 1;
  std::vector<std::unique_ptr<Comm>> peers_;
};

}  // namespace ve
