#include "comm/comm.h"
#include "comm/comm_dev.cuh"
#include "source_id.h"   // generated (cmake/source_id.cmake)

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <string>
#include <vector>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <infiniband/verbs.h>

#include "core/check.h"

namespace ve {

constexpr int SLOTS = COMM_SLOTS;
constexpr int GID_INDEX = 3;        // RoCE v2, IPv4-mapped
constexpr int PROXY_CORE = 19;      // Cortex-X925 core on GB10

// One RDMA rail = one ConnectX-7 function (GB10 Sparks expose the NIC as two PCIe functions, each ~13 GB/s for
// RDMA writes; both together ~22 GB/s). Large messages are striped over all rails, small ones use rail 0.
struct Rail {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_mr *smr = nullptr, *rmr = nullptr;
  ibv_cq *scq = nullptr, *rcq = nullptr;
  ibv_qp* qp = nullptr;
  uint64_t raddr = 0;
  uint32_t rkey = 0;
};
constexpr int MAX_RAILS = 2;
// bytes: below this a message goes over rail 0 only (latency). VE_COMM_STRIPE_KB overrides (the receiver reads the
// split from the immediate, so the ranks need not agree)
static uint32_t stripe_min() {
  static const uint32_t v = [] { const char* e = std::getenv("VE_COMM_STRIPE_KB"); return e ? (uint32_t)std::atoi(e) << 10 : 32u << 10; }();
  return v;
}
constexpr uint32_t IMM_STRIPED = 0x80000000u;  // rail-0 immediate flag: the rest of this sequence comes on rail 1
struct IbState {
  int n = 0;
  Rail r[MAX_RAILS];
};

struct ConnInfo { uint32_t qpn, psn, rkey; uint64_t addr; uint8_t gid[16]; uint64_t slot; };   // slot: both ranks' slot size

// ---------------- kernels ----------------
using sys_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;

// Copies n_bytes into the slot of the next sequence number; the last block to finish publishes it.
__global__ void comm_post(CommCtrl* ctrl, uint8_t* send, const uint8_t* __restrict__ src, size_t n_bytes, size_t slot_bytes,
                          unsigned* done_blocks) {
  __shared__ uint32_t s_seq;   // one host read per block (see comm_wait_seq)
  if (threadIdx.x == 0) s_seq = ctrl->post_seq + 1;
  __syncthreads();
  const uint32_t seq = s_seq;
  uint8_t* dst = send + (size_t)(seq % SLOTS) * slot_bytes;
  const size_t n16 = n_bytes / 16;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x)
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
  for (size_t i = n16 * 16 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_bytes; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) {     // last block: everything is in the slot
      *done_blocks = 0;
      ctrl->post_seq = seq;
      ctrl->bytes[seq % SLOTS] = (uint32_t)n_bytes;
      __threadfence_system();
      sys_ref(ctrl->send_seq).store(seq, cuda::memory_order_release);
      comm_trace(ctrl, 0, seq);
    }
  }
}

// Like comm_post, but the slot receives the fp32 values rounded to f16 (half the bytes on the wire).
__global__ void comm_post_f16(CommCtrl* ctrl, uint8_t* send, const float* __restrict__ src, size_t n, size_t slot_bytes,
                              unsigned* done_blocks) {
  __shared__ uint32_t s_seq;
  if (threadIdx.x == 0) s_seq = ctrl->post_seq + 1;
  __syncthreads();
  const uint32_t seq = s_seq;
  __half2* dst = reinterpret_cast<__half2*>(send + (size_t)(seq % SLOTS) * slot_bytes);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 2; i += (size_t)gridDim.x * blockDim.x) {
    const float2 v = reinterpret_cast<const float2*>(src)[i];
    dst[i] = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) {
      *done_blocks = 0;
      ctrl->post_seq = seq;
      ctrl->bytes[seq % SLOTS] = (uint32_t)(n * 2);
      __threadfence_system();
      sys_ref(ctrl->send_seq).store(seq, cuda::memory_order_release);
      comm_trace(ctrl, 0, seq);
    }
  }
}

// Like comm_post_bf16 with bf16 (fp32's range: activations past f16's).
__global__ void comm_post_bf16(CommCtrl* ctrl, uint8_t* send, const float* __restrict__ src, size_t n, size_t slot_bytes,
                              unsigned* done_blocks) {
  __shared__ uint32_t s_seq;
  if (threadIdx.x == 0) s_seq = ctrl->post_seq + 1;
  __syncthreads();
  const uint32_t seq = s_seq;
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(send + (size_t)(seq % SLOTS) * slot_bytes);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 2; i += (size_t)gridDim.x * blockDim.x) {
    const float2 v = reinterpret_cast<const float2*>(src)[i];
    dst[i] = __floats2bfloat162_rn(v.x, v.y);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) {
      *done_blocks = 0;
      ctrl->post_seq = seq;
      ctrl->bytes[seq % SLOTS] = (uint32_t)(n * 2);
      __threadfence_system();
      sys_ref(ctrl->send_seq).store(seq, cuda::memory_order_release);
      comm_trace(ctrl, 0, seq);
    }
  }
}

// Waits for the peer's message of the current sequence and combines: mode 0 = sum (fixed rank order) into buf,
// mode 1 = copy the peer's data into out. The last block advances ctrl->seq.
__global__ void comm_finish(CommCtrl* ctrl, const uint8_t* recv, size_t slot_bytes, int rank, int mode, float* buf,
                            float* out, size_t n, unsigned* done_blocks) {
  const uint32_t seq = comm_wait_seq(ctrl, done_blocks + 1);   // done_blocks + 1: the `seen` word
  const float* r = reinterpret_cast<const float*>(recv + (size_t)(seq % SLOTS) * slot_bytes);
  const size_t n4 = (((uintptr_t)r | (uintptr_t)(mode == 0 ? buf : out)) & 15u) == 0 ? (n >> 2) : 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    const float4 rv = reinterpret_cast<const float4*>(r)[i];
    if (mode == 0) {
      const float4 lv = reinterpret_cast<const float4*>(buf)[i];
      float4 sv;
      if (rank == 0) { sv.x = lv.x + rv.x; sv.y = lv.y + rv.y; sv.z = lv.z + rv.z; sv.w = lv.w + rv.w; }
      else { sv.x = rv.x + lv.x; sv.y = rv.y + lv.y; sv.z = rv.z + lv.z; sv.w = rv.w + lv.w; }
      reinterpret_cast<float4*>(buf)[i] = sv;
    } else {
      reinterpret_cast<float4*>(out)[i] = rv;
    }
  }
  for (size_t i = n4 * 4 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float remote = r[i];
    if (mode == 0) { const float local = buf[i]; buf[i] = rank == 0 ? local + remote : remote + local; }
    else out[i] = remote;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) { *done_blocks = 0; ctrl->seq = seq; }
  }
}

// f16 variant of mode 0: buf[i] = f16(local) + f16(remote) summed in fp32 in rank order
__global__ void comm_finish_f16(CommCtrl* ctrl, const uint8_t* recv, size_t slot_bytes, int rank, float* buf, size_t n,
                                unsigned* done_blocks) {
  const uint32_t seq = comm_wait_seq(ctrl, done_blocks + 1);
  const __half* r = reinterpret_cast<const __half*>(recv + (size_t)(seq % SLOTS) * slot_bytes);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float remote = __half2float(r[i]), local = __half2float(__float2half_rn(buf[i]));
    buf[i] = rank == 0 ? local + remote : remote + local;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) { *done_blocks = 0; ctrl->seq = seq; }
  }
}

// bf16 variant: buf[i] = bf16(local) + bf16(remote) summed in fp32 in rank order
__global__ void comm_finish_bf16(CommCtrl* ctrl, const uint8_t* recv, size_t slot_bytes, int rank, float* buf, size_t n,
                                unsigned* done_blocks) {
  const uint32_t seq = comm_wait_seq(ctrl, done_blocks + 1);
  const __nv_bfloat16* r = reinterpret_cast<const __nv_bfloat16*>(recv + (size_t)(seq % SLOTS) * slot_bytes);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float remote = __bfloat162float(r[i]), local = __bfloat162float(__float2bfloat16(buf[i]));
    buf[i] = rank == 0 ? local + remote : remote + local;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(done_blocks, 1u) == gridDim.x - 1) { *done_blocks = 0; ctrl->seq = seq; }
  }
}

// Waits for the peer's message of the next sequence and advances ctrl->seq without touching the data: a consumer that
// combines the slot itself follows on the stream (finish_desc: the slot of ctrl->seq). grid 1, block 32
__global__ void comm_wait_next(CommCtrl* ctrl) {
  if (threadIdx.x != 0) return;
  const uint32_t q = ctrl->seq + 1;
  comm_trace(ctrl, 2, q);
  while (cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->recv_seq).load(cuda::memory_order_acquire) < q) { }
  comm_trace(ctrl, 1, q);
  ctrl->seq = q;
  __threadfence();
}

// ---------------- setup ----------------
static void xfer(int fd, const void* mine, void* theirs, size_t n) {
  VE_CHECK(::write(fd, mine, n) == (ssize_t)n, "comm: tcp write");
  size_t got = 0;
  while (got < n) { ssize_t r = ::read(fd, (char*)theirs + got, n - got); VE_CHECK(r > 0, "comm: tcp read"); got += r; }
}

static unsigned* done_counter();

static unsigned long long now_ns() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (unsigned long long)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
__global__ void comm_gt_probe(volatile unsigned long long* p) {
  unsigned long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  p[0] = g;
  __threadfence_system();
  p[1] = 1;
}

Comm::Comm(int rank, const std::string& ib_dev, const std::string& peer_ip, int port, size_t max_bytes)
    : rank_(rank), max_bytes_((max_bytes + 255) / 256 * 256) {
  // bootstrap socket
  sock_ = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(sock_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
  if (rank == 0) {
    setsockopt(sock_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    a.sin_addr.s_addr = INADDR_ANY;
    VE_CHECK(bind(sock_, (sockaddr*)&a, sizeof a) == 0, "comm: bind %d", port);
    VE_CHECK(listen(sock_, 1) == 0, "comm: listen");
    int c = accept(sock_, nullptr, nullptr);
    ::close(sock_); sock_ = c;
    setsockopt(sock_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  } else {
    inet_pton(AF_INET, peer_ip.c_str(), &a.sin_addr);
    for (int t = 0; connect(sock_, (sockaddr*)&a, sizeof a); t++) { VE_CHECK(t < 600, "comm: connect %s", peer_ip.c_str()); usleep(100000); }
  }
  // both ranks must run binaries built from the same source: checked here, before either loads its weights (a
  // follower left on old source once picked greedily while the leader sampled, and died a step later).
  // VE_SOURCE_CHECK=0 on a rank: report a mismatch there but go on (the exchange itself always happens).
  {
    char mine[32] = {}, theirs[32] = {};
    std::snprintf(mine, sizeof mine, "src %s", VE_SOURCE_ID);
    xfer(sock_, mine, theirs, sizeof mine);
    theirs[sizeof theirs - 1] = 0;
    if (std::strcmp(mine, theirs)) {
      const char* e = std::getenv("VE_SOURCE_CHECK");
      const bool strict = !(e && *e == '0');
      std::fprintf(stderr, "[comm] rank %d: source mismatch: this rank '%s', peer '%s'%s\n", rank, mine, theirs,
                   strict ? "" : " (VE_SOURCE_CHECK=0: going on)");
      VE_CHECK(!strict, "comm: the ranks were built from different source (sync + rebuild both nodes)");
    }
  }

  VE_CUDA(cudaHostAlloc(&ctrl_, sizeof(CommCtrl), cudaHostAllocMapped));
  VE_CUDA(cudaHostAlloc(&send_, SLOTS * max_bytes_, cudaHostAllocMapped));
  VE_CUDA(cudaHostAlloc(&recv_, SLOTS * max_bytes_, cudaHostAllocMapped));
  std::memset(ctrl_, 0, sizeof(CommCtrl));
  if (const char* e = std::getenv("VE_COMM_TRACE"); e && std::atoi(e)) {
    trace_ = true;
    for (auto& v : ct_) v.assign(COMM_TRACE_N, 0);
    unsigned long long* h;
    VE_CUDA(cudaHostAlloc(&h, 3 * COMM_TRACE_N * 8, cudaHostAllocMapped));
    std::memset(h, 0, 3 * COMM_TRACE_N * 8);
    gtrace_ = h;
    unsigned long long* d;
    VE_CUDA(cudaHostGetDevicePointer(&d, h, 0));
    ctrl_->gtrace = d;
    // globaltimer vs CLOCK_REALTIME: the GPU writes its time, the host notes when it sees it (smallest of 50 tries)
    unsigned long long* p;
    VE_CUDA(cudaHostAlloc(&p, 16, cudaHostAllocMapped));
    unsigned long long* dp;
    VE_CUDA(cudaHostGetDevicePointer(&dp, p, 0));
    long long best = 0;
    bool first = true;
    for (int i = 0; i < 50; i++) {
      p[1] = 0;
      comm_gt_probe<<<1, 1>>>(dp);
      volatile unsigned long long* vp = p;
      while (vp[1] == 0) {}
      const long long off = (long long)vp[0] - (long long)now_ns();   // host sees it a little later: off is a max
      if (first || off > best) { best = off; first = false; }
    }
    VE_CUDA(cudaDeviceSynchronize());
    VE_CUDA(cudaFreeHost(p));
    gt_off_ = best;
  }
  VE_CUDA(cudaHostGetDevicePointer(&dctrl_, ctrl_, 0));
  VE_CUDA(cudaHostGetDevicePointer(&dsend_, send_, 0));
  VE_CUDA(cudaHostGetDevicePointer(&drecv_, recv_, 0));

  auto* ib = new IbState;
  ib_ = ib;
  std::vector<std::string> devs;
  for (size_t b = 0, e; b <= ib_dev.size(); b = e + 1) {
    e = ib_dev.find(',', b); if (e == std::string::npos) e = ib_dev.size();
    if (e > b) devs.push_back(ib_dev.substr(b, e - b));
  }
  VE_CHECK(!devs.empty() && devs.size() <= (size_t)MAX_RAILS, "comm: 1..%d ib devices expected", MAX_RAILS);
  int peer_n = 0, my_n = (int)devs.size();
  xfer(sock_, &my_n, &peer_n, sizeof my_n);
  VE_CHECK(peer_n == my_n, "comm: rail count mismatch (%d here, %d on the peer)", my_n, peer_n);
  ib->n = my_n;
  for (int ri = 0; ri < ib->n; ri++) {
    Rail* rl = &ib->r[ri];
    int ndev = 0;
    ibv_device** list = ibv_get_device_list(&ndev);
    for (int i = 0; i < ndev; i++) if (devs[ri] == ibv_get_device_name(list[i])) rl->ctx = ibv_open_device(list[i]);
    ibv_free_device_list(list);
    VE_CHECK(rl->ctx, "comm: ib device %s not found", devs[ri].c_str());
    rl->pd = ibv_alloc_pd(rl->ctx);
    rl->smr = ibv_reg_mr(rl->pd, send_, SLOTS * max_bytes_, IBV_ACCESS_LOCAL_WRITE);
    rl->rmr = ibv_reg_mr(rl->pd, recv_, SLOTS * max_bytes_, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    rl->scq = ibv_create_cq(rl->ctx, 256, nullptr, nullptr, 0);
    rl->rcq = ibv_create_cq(rl->ctx, 1024, nullptr, nullptr, 0);
    VE_CHECK(rl->pd && rl->smr && rl->rmr && rl->scq && rl->rcq, "comm: verbs setup (%s)", devs[ri].c_str());
    ibv_qp_init_attr qia{}; qia.send_cq = rl->scq; qia.recv_cq = rl->rcq; qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128; qia.cap.max_recv_wr = 1024; qia.cap.max_send_sge = 1; qia.cap.max_recv_sge = 1;
    rl->qp = ibv_create_qp(rl->pd, &qia);
    VE_CHECK(rl->qp, "comm: create qp");
    ibv_port_attr pa; VE_CHECK(ibv_query_port(rl->ctx, 1, &pa) == 0, "comm: query port");

    ConnInfo me{}, them{};
    me.qpn = rl->qp->qp_num; me.psn = 1000 + rank; me.rkey = rl->rmr->rkey; me.addr = (uint64_t)recv_;
    ibv_gid gid; VE_CHECK(ibv_query_gid(rl->ctx, 1, GID_INDEX, &gid) == 0, "comm: query gid");
    std::memcpy(me.gid, gid.raw, 16);
    me.slot = max_bytes_;
    xfer(sock_, &me, &them, sizeof me);
    VE_CHECK(them.slot == me.slot, "comm: slot size %llu here, %llu on the peer (VE_COMM_SLOT_MB must match)",
             (unsigned long long)me.slot, (unsigned long long)them.slot);
    rl->raddr = them.addr; rl->rkey = them.rkey;

    ibv_qp_attr at{};
    at.qp_state = IBV_QPS_INIT; at.port_num = 1; at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    VE_CHECK(!ibv_modify_qp(rl->qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "qp init");
    at = {}; at.qp_state = IBV_QPS_RTR; at.path_mtu = pa.active_mtu; at.dest_qp_num = them.qpn; at.rq_psn = them.psn;
    at.max_dest_rd_atomic = 1; at.min_rnr_timer = 12; at.ah_attr.is_global = 1;
    std::memcpy(at.ah_attr.grh.dgid.raw, them.gid, 16);
    at.ah_attr.grh.sgid_index = GID_INDEX; at.ah_attr.grh.hop_limit = 64; at.ah_attr.port_num = 1;
    VE_CHECK(!ibv_modify_qp(rl->qp, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "qp rtr");
    at = {}; at.qp_state = IBV_QPS_RTS; at.timeout = 14; at.retry_cnt = 7; at.rnr_retry = 7; at.sq_psn = me.psn; at.max_rd_atomic = 1;
    VE_CHECK(!ibv_modify_qp(rl->qp, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                          IBV_QP_MAX_QP_RD_ATOMIC), "qp rts");
    for (int i = 0; i < 1000; i++) { ibv_recv_wr wr{}, *bad; VE_CHECK(!ibv_post_recv(rl->qp, &wr, &bad), "post recv"); }
  }
  done_counter();   // allocate before any CUDA-graph capture can reach post()
  barrier();
  {   // the proxy spins alone on PROXY_CORE: this thread and every thread it starts later (the engine's scheduler, a
      // server's request threads) leave that core (measured: one busy thread on it halves decode, 113 -> 63 tok/s)
    cpu_set_t cs;
    if (sched_getaffinity(0, sizeof cs, &cs) == 0 && CPU_ISSET(PROXY_CORE, &cs) && CPU_COUNT(&cs) > 1) {
      CPU_CLR(PROXY_CORE, &cs);
      sched_setaffinity(0, sizeof cs, &cs);
    }
  }
  proxy_ = std::thread([this] { proxy_loop(); });
}

// VE_COMM_TRACE: /tmp/comm_trace.r<rank>.txt, one line per sequence with every time in CLOCK_REALTIME ns (GPU times
// shifted by the calibrated offset): seq gpu_pub proxy_seen proxy_posted peer_cqe proxy_pub gpu_seen
void Comm::trace_dump() {
  const uint32_t last = ctrl_->post_seq;
  const std::string f = "/tmp/comm_trace.r" + std::to_string(rank_) + ".txt";
  FILE* o = std::fopen(f.c_str(), "w");
  if (!o) return;
  std::fprintf(o, "# gt_off %lld\n", gt_off_);
  const uint32_t first = last > (uint32_t)COMM_TRACE_N ? last - COMM_TRACE_N + 1 : 1;
  for (uint32_t q = first; q <= last; q++) {
    const int i = q % COMM_TRACE_N;
    auto g = [&](int w) { const unsigned long long v = gtrace_[w * COMM_TRACE_N + i]; return v ? (long long)v - gt_off_ : 0ll; };
    std::fprintf(o, "%u %lld %llu %llu %llu %llu %lld %lld\n", q, g(0), ct_[0][i], ct_[1][i], ct_[2][i], ct_[3][i], g(1), g(2));
  }
  std::fclose(o);
  std::fprintf(stderr, "[comm] trace of %u sequences in %s\n", last - first + 1, f.c_str());
}

void Comm::proxy_loop() {
  cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(PROXY_CORE, &cs);
  pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
  auto* ib = static_cast<IbState*>(ib_);
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system> sseq(ctrl_->send_seq), rseq(ctrl_->recv_seq), stop(ctrl_->stop);
  uint32_t sent = 0;
  int unsignaled[MAX_RAILS] = {}, outstanding[MAX_RAILS] = {}, consumed[MAX_RAILS] = {};
  // receive side: rail-0 arrivals in order (seq, striped?) waiting for their rail-1 part; last seq seen on rail 1
  uint32_t pend_seq[SLOTS * 4]; bool pend_striped[SLOTS * 4]; int pend_head = 0, pend_n = 0;
  uint32_t r1_last = 0;
  ibv_wc wc[32];
  auto post = [&](int ri, uint32_t slot, uint32_t off, uint32_t len, uint32_t imm) {
    Rail& rl = ib->r[ri];
    ibv_sge sge{(uint64_t)(send_ + (size_t)slot * max_bytes_ + off), len, rl.smr->lkey};
    ibv_send_wr wr{}, *bad;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM; wr.imm_data = htonl(imm);
    wr.sg_list = &sge; wr.num_sge = 1;
    wr.wr.rdma.remote_addr = rl.raddr + (size_t)slot * max_bytes_ + off; wr.wr.rdma.rkey = rl.rkey;
    if (++unsignaled[ri] == 16) { wr.send_flags = IBV_SEND_SIGNALED; unsignaled[ri] = 0; outstanding[ri]++; }
    VE_CHECK(!ibv_post_send(rl.qp, &wr, &bad), "comm: post send");
  };
  while (!stop.load(cuda::memory_order_acquire)) {
    const uint32_t want = sseq.load(cuda::memory_order_acquire);
    if (trace_ && sent < want) ct_[0][(sent + 1) % COMM_TRACE_N] = now_ns();
    while (sent < want) {
      const uint32_t q = ++sent, slot = q % SLOTS, bytes = ctrl_->bytes[slot];
      if (ib->n > 1 && bytes >= stripe_min()) {   // two halves, 256-byte aligned split
        const uint32_t h = (bytes / 2 + 255) / 256 * 256;
        post(0, slot, 0, h, q | IMM_STRIPED);
        post(1, slot, h, bytes - h, q);
      } else {
        post(0, slot, 0, bytes, q);
      }
      if (trace_) ct_[1][q % COMM_TRACE_N] = now_ns();
    }
    for (int ri = 0; ri < ib->n; ri++) {
      if (outstanding[ri]) {
        const int k = ibv_poll_cq(ib->r[ri].scq, 32, wc);
        for (int i = 0; i < k; i++) { VE_CHECK(wc[i].status == IBV_WC_SUCCESS, "comm: send wc %d (rail %d)", wc[i].status, ri); outstanding[ri]--; }
      }
      const int k = ibv_poll_cq(ib->r[ri].rcq, 32, wc);
      for (int i = 0; i < k; i++) {
        VE_CHECK(wc[i].status == IBV_WC_SUCCESS, "comm: recv wc %d (rail %d)", wc[i].status, ri);
        const uint32_t imm = ntohl(wc[i].imm_data);
        if (ri == 0) {
          VE_CHECK(pend_n < SLOTS * 4, "comm: receive queue overflow");
          const int at = (pend_head + pend_n++) % (SLOTS * 4);
          pend_seq[at] = imm & ~IMM_STRIPED; pend_striped[at] = (imm & IMM_STRIPED) != 0;
          if (trace_) ct_[2][(imm & ~IMM_STRIPED) % COMM_TRACE_N] = now_ns();
        } else {
          r1_last = imm;
        }
      }
      if ((consumed[ri] += k) >= 512) {
        for (int i = 0; i < consumed[ri]; i++) { ibv_recv_wr wr{}, *bad; ibv_post_recv(ib->r[ri].qp, &wr, &bad); }
        consumed[ri] = 0;
      }
    }
    // publish in order: a striped sequence is complete once rail 1 delivered it as well
    while (pend_n && (!pend_striped[pend_head] || r1_last >= pend_seq[pend_head])) {
      rseq.store(pend_seq[pend_head], cuda::memory_order_release);
      if (trace_) ct_[3][pend_seq[pend_head] % COMM_TRACE_N] = now_ns();
      pend_head = (pend_head + 1) % (SLOTS * 4); pend_n--;
    }
  }
}

Comm::~Comm() {
  if (proxy_.joinable()) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl_->stop).store(1, cuda::memory_order_release);
    proxy_.join();
  }
  if (trace_) trace_dump();
  auto* ib = static_cast<IbState*>(ib_);
  if (ib) {
    for (int ri = 0; ri < ib->n; ri++) {
      Rail& rl = ib->r[ri];
      if (rl.qp) ibv_destroy_qp(rl.qp);
      if (rl.scq) ibv_destroy_cq(rl.scq);
      if (rl.rcq) ibv_destroy_cq(rl.rcq);
      if (rl.smr) ibv_dereg_mr(rl.smr);
      if (rl.rmr) ibv_dereg_mr(rl.rmr);
      if (rl.pd) ibv_dealloc_pd(rl.pd);
      if (rl.ctx) ibv_close_device(rl.ctx);
    }
    delete ib;
  }
  if (ctrl_) cudaFreeHost(ctrl_);
  if (send_) cudaFreeHost(send_);
  if (recv_) cudaFreeHost(recv_);
  if (sock_ >= 0) ::close(sock_);
}

void Comm::barrier() { char a = 1, b; xfer(sock_, &a, &b, 1); }
void Comm::send_host(const void* p, size_t n) { VE_CHECK(::write(sock_, p, n) == (ssize_t)n, "comm: send_host"); }
// Busy-polls (no blocking read): the follower's next step starts as soon as the command is on the wire instead of
// after a scheduler wake-up; the leader's first collective of every step waits for exactly this.
void Comm::recv_host(void* p, size_t n) {
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(sock_, (char*)p + got, n - got, MSG_DONTWAIT);
    if (r > 0) { got += r; continue; }
    VE_CHECK(r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK), "comm: recv_host (peer closed)");
  }
}

static unsigned* done_counter() {   // one zero-initialised device counter per kernel kind (reset by the last block)
  static unsigned* c = nullptr;
  if (!c) { VE_CUDA(cudaMalloc(&c, 4 * sizeof(unsigned))); VE_CUDA(cudaMemset(c, 0, 4 * sizeof(unsigned))); }   // [2]: seen
  return c;
}

static int blocks_for(size_t n_bytes) { return (int)std::max<size_t>(1, std::min<size_t>(96, (n_bytes + 16383) / 16384)); }

void Comm::post(const void* local, size_t n_bytes, cudaStream_t st) {
  VE_CHECK(n_bytes <= max_bytes_, "comm: message %zu > slot %zu", n_bytes, max_bytes_);
  comm_post<<<blocks_for(n_bytes), 256, 0, st>>>(dctrl_, dsend_, static_cast<const uint8_t*>(local), n_bytes, max_bytes_,
                                                  done_counter());
}

void Comm::allreduce(float* buf, size_t n, cudaStream_t st) {
  post(buf, n * 4, st);
  comm_finish<<<blocks_for(n * 4), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, 0, buf, nullptr, n, done_counter() + 1);
}

void Comm::allreduce_post(const float* buf, size_t n, cudaStream_t st) { post(buf, n * 4, st); }

void Comm::allreduce_post_f16(const float* buf, size_t n, cudaStream_t st) {
  VE_CHECK(n % 2 == 0 && n * 2 <= max_bytes_, "comm: f16 message of %zu values", n);
  comm_post_f16<<<blocks_for(n * 2), 256, 0, st>>>(dctrl_, dsend_, buf, n, max_bytes_, done_counter());
}

void Comm::allreduce_post_bf16(const float* buf, size_t n, cudaStream_t st) {
  VE_CHECK(n % 2 == 0 && n * 2 <= max_bytes_, "comm: bf16 message of %zu values", n);
  comm_post_bf16<<<blocks_for(n * 2), 256, 0, st>>>(dctrl_, dsend_, buf, n, max_bytes_, done_counter());
}

void Comm::allreduce_finish_bf16(float* buf, size_t n, cudaStream_t st) {
  comm_finish_bf16<<<blocks_for(n * 2), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, buf, n, done_counter() + 1);
}

void Comm::allreduce_bf16(float* buf, size_t n, cudaStream_t st) {
  allreduce_post_bf16(buf, n, st);
  allreduce_finish_bf16(buf, n, st);
}

void Comm::allreduce_finish(float* buf, size_t n, cudaStream_t st) {
  comm_finish<<<blocks_for(n * 4), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, 0, buf, nullptr, n, done_counter() + 1);
}

void Comm::allreduce_finish_f16(float* buf, size_t n, cudaStream_t st) {
  comm_finish_f16<<<blocks_for(n * 2), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, buf, n, done_counter() + 1);
}

void Comm::wait_next(cudaStream_t st) { comm_wait_next<<<1, 32, 0, st>>>(dctrl_); }

void Comm::allreduce_f16(float* buf, size_t n, cudaStream_t st) {
  allreduce_post_f16(buf, n, st);
  comm_finish_f16<<<blocks_for(n * 2), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, buf, n, done_counter() + 1);
}

CommPost Comm::post_desc(size_t n_bytes) {
  VE_CHECK(n_bytes <= max_bytes_, "comm: message %zu > slot %zu", n_bytes, max_bytes_);
  CommPost p;
  p.ctrl = dctrl_; p.send = dsend_; p.slot_bytes = max_bytes_; p.done = done_counter();
  return p;
}

CommFinish Comm::finish_desc(bool f16) {
  CommFinish f;
  f.ctrl = dctrl_; f.recv = drecv_; f.slot_bytes = max_bytes_; f.rank = rank_; f.done = done_counter() + 1;
  f.seen = done_counter() + 2;
  f.f16 = f16;
  return f;
}

void Comm::gather_post(const void* local, size_t n_bytes, cudaStream_t st) {
  VE_CHECK(n_bytes % 4 == 0, "comm: gather of %zu bytes", n_bytes);
  post(local, n_bytes, st);
}

void Comm::gather_finish(void* remote, size_t n_bytes, cudaStream_t st) {
  comm_finish<<<blocks_for(n_bytes), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, 1, nullptr, static_cast<float*>(remote),
                                                    n_bytes / 4, done_counter() + 1);
}

void Comm::exchange(const float* local, float* remote, size_t n, cudaStream_t st) {
  post(local, n * 4, st);
  comm_finish<<<blocks_for(n * 4), 256, 0, st>>>(dctrl_, drecv_, max_bytes_, rank_, 1, nullptr, remote, n, done_counter() + 1);
}

}  // namespace ve
