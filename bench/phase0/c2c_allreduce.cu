// Phase 0d: "C2C-proxy" two-node all-reduce for DGX Spark, measured GPU-to-GPU.
//
// GB10 has no GPUDirect RDMA, but CPU and GPU share coherent memory over NVLink-C2C. So:
//   GPU writes its partial into a pinned host slot, fences, bumps send_seq
//   -> a pinned Grace core (proxy) sees it and posts one RDMA WRITE_WITH_IMM into the peer's slot
//   -> the peer's proxy polls its recv CQ and bumps recv_seq
//   -> the peer GPU (spinning on recv_seq) sums local + remote in fixed rank order.
// One persistent kernel runs N back-to-back all-reduces; time/N = end-to-end latency per
// all-reduce, i.e. exactly what a TP2 decode step pays per synchronisation.
//
// usage (rank 0 first):  c2c_allreduce 0 <dev> <peer_ip>   /   c2c_allreduce 1 <dev> <peer_ip>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <cuda/atomic>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define VK(x) do { if (x) { perror(#x); exit(1); } } while (0)
#define NZ(p) do { if (!(p)) { fprintf(stderr, "%s:%d %s failed\n", __FILE__, __LINE__, #p); exit(1); } } while (0)

constexpr int SLOTS = 8;             // send/recv ring; slot reuse is safe after SLOTS rounds (see below)
constexpr size_t MAXB = 256 << 10;   // max message bytes per slot
constexpr int TCP_PORT = 18515;
constexpr int GID_INDEX = 3;         // RoCE v2, IPv4-mapped (show_gids)
constexpr int PROXY_CORE = 19;       // Cortex-X925 core on GB10 (CPU part 0xd85)

struct Ctrl {                        // pinned host memory, visible to GPU and proxy
  uint32_t send_seq;                 // written by GPU, read by proxy
  uint32_t recv_seq;                 // written by proxy, read by GPU
  uint32_t msg_bytes;
  uint32_t stop;
};

struct ConnInfo { uint32_t qpn, psn, rkey; uint64_t addr; uint8_t gid[16]; };

// ---------------- GPU side ----------------
__device__ __forceinline__ uint32_t payload(uint32_t it, uint32_t j, uint32_t rank) {
  return (it * 2654435761u) ^ (j * 40503u) ^ (rank << 28);
}

__global__ void allreduce_loop(Ctrl* ctrl, uint32_t* send, const uint32_t* recv, uint32_t* out,
                               uint32_t base, int iters, uint32_t n, uint32_t rank,
                               unsigned long long* errors) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system> sseq(ctrl->send_seq), rseq(ctrl->recv_seq);
  const size_t slot_words = MAXB / 4;
  for (int i = 1; i <= iters; i++) {
    const uint32_t it = base + i, slot = it % SLOTS;
    uint32_t* s = send + slot * slot_words;
    // 16-byte stores: GPU access to pinned sysmem over C2C is transaction-bound, not byte-bound
    for (uint32_t v = threadIdx.x; v < n / 4; v += blockDim.x) {
      const uint32_t j = v * 4;
      reinterpret_cast<uint4*>(s)[v] = make_uint4(payload(it, j, rank), payload(it, j + 1, rank),
                                                  payload(it, j + 2, rank), payload(it, j + 3, rank));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      sseq.store(it, cuda::memory_order_release);
      while (rseq.load(cuda::memory_order_acquire) < it) { }
    }
    __syncthreads();
    const uint32_t* r = recv + slot * slot_words;
    unsigned long long bad = 0;
    for (uint32_t v = threadIdx.x; v < n / 4; v += blockDim.x) {
      const uint4 rv = reinterpret_cast<const uint4*>(r)[v], lv = reinterpret_cast<const uint4*>(s)[v];
      const uint32_t* rr = &rv.x; const uint32_t* ll = &lv.x; uint4 o; uint32_t* oo = &o.x;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if (rr[e] != payload(it, v * 4 + e, rank ^ 1)) bad++;
        // fixed rank order keeps the sum bit-identical on both ranks (row-invariance contract)
        oo[e] = rank == 0 ? ll[e] + rr[e] : rr[e] + ll[e];
      }
      reinterpret_cast<uint4*>(out)[v] = o;
    }
    if (bad) atomicAdd(errors, bad);
  }
}

// ---------------- verbs setup ----------------
static int tcp_connect(int rank, const char* peer) {
  int fd = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(TCP_PORT);
  if (rank == 0) {
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    a.sin_addr.s_addr = INADDR_ANY;
    VK(bind(fd, (sockaddr*)&a, sizeof a)); VK(listen(fd, 1));
    int c = accept(fd, nullptr, nullptr); close(fd);
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return c;
  }
  inet_pton(AF_INET, peer, &a.sin_addr);
  for (int t = 0; connect(fd, (sockaddr*)&a, sizeof a); t++) {
    if (t > 100) { perror("connect"); exit(1); }
    usleep(100000);
  }
  return fd;
}
static void xchg(int fd, const void* mine, void* theirs, size_t n) {
  VK(write(fd, mine, n) != (ssize_t)n);
  size_t got = 0;
  while (got < n) { ssize_t r = read(fd, (char*)theirs + got, n - got); VK(r <= 0); got += r; }
}
static void barrier(int fd) { char a = 1, b; xchg(fd, &a, &b, 1); }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s rank ibdev peer_ip\n", argv[0]); return 1; }
  const uint32_t rank = atoi(argv[1]); const char* devname = argv[2]; const char* peer = argv[3];

  // pinned host buffers: GPU-mapped and NIC-registered (NVIDIA's guidance for GB10: no GDR)
  Ctrl* ctrl; uint32_t *send, *recv;
  CK(cudaHostAlloc(&ctrl, sizeof(Ctrl), cudaHostAllocMapped));
  CK(cudaHostAlloc(&send, SLOTS * MAXB, cudaHostAllocMapped));
  CK(cudaHostAlloc(&recv, SLOTS * MAXB, cudaHostAllocMapped));
  memset(ctrl, 0, sizeof(Ctrl)); memset(recv, 0, SLOTS * MAXB);

  int ndev; ibv_device** list = ibv_get_device_list(&ndev); ibv_context* ctx = nullptr;
  for (int i = 0; i < ndev; i++) if (!strcmp(ibv_get_device_name(list[i]), devname)) ctx = ibv_open_device(list[i]);
  NZ(ctx);
  ibv_pd* pd = ibv_alloc_pd(ctx); NZ(pd);
  ibv_mr* smr = ibv_reg_mr(pd, send, SLOTS * MAXB, IBV_ACCESS_LOCAL_WRITE); NZ(smr);
  ibv_mr* rmr = ibv_reg_mr(pd, recv, SLOTS * MAXB, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE); NZ(rmr);
  ibv_cq* scq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0); NZ(scq);
  ibv_cq* rcq = ibv_create_cq(ctx, 1024, nullptr, nullptr, 0); NZ(rcq);
  ibv_qp_init_attr qia{}; qia.send_cq = scq; qia.recv_cq = rcq; qia.qp_type = IBV_QPT_RC;
  qia.cap.max_send_wr = 128; qia.cap.max_recv_wr = 1024; qia.cap.max_send_sge = 1; qia.cap.max_recv_sge = 1;
  ibv_qp* qp = ibv_create_qp(pd, &qia); NZ(qp);
  ibv_port_attr pa; VK(ibv_query_port(ctx, 1, &pa));

  ConnInfo me{}, them{};
  me.qpn = qp->qp_num; me.psn = 1000 + rank; me.rkey = rmr->rkey; me.addr = (uint64_t)recv;
  ibv_gid gid; VK(ibv_query_gid(ctx, 1, GID_INDEX, &gid)); memcpy(me.gid, gid.raw, 16);
  int fd = tcp_connect(rank, peer);
  xchg(fd, &me, &them, sizeof me);

  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT; at.port_num = 1; at.pkey_index = 0; at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
  VK(ibv_modify_qp(qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
  at = {}; at.qp_state = IBV_QPS_RTR; at.path_mtu = pa.active_mtu; at.dest_qp_num = them.qpn;
  at.rq_psn = them.psn; at.max_dest_rd_atomic = 1; at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1; memcpy(at.ah_attr.grh.dgid.raw, them.gid, 16);
  at.ah_attr.grh.sgid_index = GID_INDEX; at.ah_attr.grh.hop_limit = 64; at.ah_attr.port_num = 1;
  VK(ibv_modify_qp(qp, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
  at = {}; at.qp_state = IBV_QPS_RTS; at.timeout = 14; at.retry_cnt = 7; at.rnr_retry = 7;
  at.sq_psn = me.psn; at.max_rd_atomic = 1;
  VK(ibv_modify_qp(qp, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                            IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));

  auto post_recv = [&](int k) {  // WRITE_WITH_IMM consumes a recv WR (no SGE needed)
    for (int i = 0; i < k; i++) {
      ibv_recv_wr wr{}, *bad; wr.wr_id = 0; wr.num_sge = 0;
      VK(ibv_post_recv(qp, &wr, &bad));
    }
  };
  post_recv(1000);
  barrier(fd);

  // ---------------- proxy thread on a pinned X925 core ----------------
  std::thread proxy([&] {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(PROXY_CORE, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    using ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
    ref sseq(ctrl->send_seq), rseq(ctrl->recv_seq), stop(ctrl->stop);
    uint32_t sent = 0; int unsignaled = 0, outstanding = 0, consumed = 0;
    ibv_wc wc[32];
    while (!stop.load(cuda::memory_order_acquire)) {
      const uint32_t want = sseq.load(cuda::memory_order_acquire);
      while (sent < want) {
        const uint32_t it = ++sent, slot = it % SLOTS, bytes = ctrl->msg_bytes;
        ibv_sge sge{(uint64_t)((char*)send + slot * MAXB), bytes, smr->lkey};
        ibv_send_wr wr{}, *bad;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM; wr.imm_data = htonl(it);
        wr.sg_list = &sge; wr.num_sge = 1;
        wr.wr.rdma.remote_addr = them.addr + slot * MAXB; wr.wr.rdma.rkey = them.rkey;
        if (++unsignaled == 16) { wr.send_flags = IBV_SEND_SIGNALED; unsignaled = 0; outstanding++; }
        VK(ibv_post_send(qp, &wr, &bad));
      }
      if (outstanding) {
        int k = ibv_poll_cq(scq, 32, wc);
        for (int i = 0; i < k; i++) { NZ(wc[i].status == IBV_WC_SUCCESS); outstanding--; }
      }
      int k = ibv_poll_cq(rcq, 32, wc);
      for (int i = 0; i < k; i++) {
        NZ(wc[i].status == IBV_WC_SUCCESS);
        rseq.store(ntohl(wc[i].imm_data), cuda::memory_order_release);
      }
      if ((consumed += k) >= 512) { post_recv(consumed); consumed = 0; }
    }
  });

  uint32_t *dsend, *drecv; Ctrl* dctrl;
  CK(cudaHostGetDevicePointer(&dsend, send, 0)); CK(cudaHostGetDevicePointer(&drecv, recv, 0));
  CK(cudaHostGetDevicePointer(&dctrl, ctrl, 0));
  uint32_t* dout; unsigned long long* derr;
  CK(cudaMalloc(&dout, MAXB)); CK(cudaMalloc(&derr, 8)); CK(cudaMemset(derr, 0, 8));
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

  // message sizes that matter: Qwen hidden 2560 / GLM 4096 / DeepSeek 5120, bf16 or fp32, R=1..8 rows
  const std::vector<uint32_t> sizes = {64, 1024, 5120, 8192, 10240, 16384, 40960, 65536, 131072, 262144};
  uint32_t base = 0;
  if (rank == 0) printf("%10s %12s %12s %10s\n", "bytes", "us/allreduce", "GB/s (1 dir)", "errors");
  for (uint32_t bytes : sizes) {
    ctrl->msg_bytes = bytes;
    const int warm = 200, iters = 2000;
    barrier(fd);
    allreduce_loop<<<1, 1024>>>(dctrl, dsend, drecv, dout, base, warm, bytes / 4, rank, derr);
    CK(cudaDeviceSynchronize()); base += warm;
    barrier(fd);
    CK(cudaEventRecord(a));
    allreduce_loop<<<1, 1024>>>(dctrl, dsend, drecv, dout, base, iters, bytes / 4, rank, derr);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); base += iters;
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    unsigned long long errs; CK(cudaMemcpy(&errs, derr, 8, cudaMemcpyDeviceToHost));
    const double us = ms * 1e3 / iters;
    if (rank == 0) printf("%10u %12.2f %12.2f %10llu\n", bytes, us, bytes / us / 1e3, errs);
  }
  barrier(fd);
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(ctrl->stop).store(1, cuda::memory_order_release);
  proxy.join();
  return 0;
}
