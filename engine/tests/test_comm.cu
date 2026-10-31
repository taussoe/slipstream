// Two-node test of ve::Comm: correctness of allreduce/exchange and latency of graph-captured sequences.
//   rank 0: test_comm 0 <ib_dev> 0.0.0.0      rank 1: test_comm 1 <ib_dev> <rank0_ip>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "comm/comm.h"
#include "core/check.h"

using namespace ve;

__global__ void fill(float* p, size_t n, int rank, int iter) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (float)((i * 7 + iter * 13) % 1000) * 0.001f + rank * 1.5f;
}

// a DRAM-streaming kernel (the engine's GEMVs between two all-reduces): reads n floats, writes one value per block
__global__ void stream_read(const float4* __restrict__ p, size_t n4, float* __restrict__ sink) {
  float a = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    const float4 v = __ldcs(p + i);
    a += v.x + v.y + v.z + v.w;
  }
  if (a == 12345.f) sink[blockIdx.x] = a;
}

int main(int argc, char** argv) {
  VE_CHECK(argc == 4, "usage: test_comm rank ib_dev peer_ip");
  const int rank = std::atoi(argv[1]);
  // TC_SLOT_MB: slot size (the engine: 84 MB); TC_LOAD_MB: stream this many MB from DRAM before each all-reduce
  const size_t slot_mb = std::getenv("TC_SLOT_MB") ? std::atoi(std::getenv("TC_SLOT_MB")) : 32;
  const size_t load_mb = std::getenv("TC_LOAD_MB") ? std::atoi(std::getenv("TC_LOAD_MB")) : 0;
  Comm comm(rank, argv[2], argv[3], 18600, slot_mb << 20);
  float4* big = nullptr;
  float* sink = nullptr;
  if (load_mb) { VE_CUDA(cudaMalloc(&big, load_mb << 20)); VE_CUDA(cudaMemset(big, 0, load_mb << 20)); VE_CUDA(cudaMalloc(&sink, 1 << 16)); }
  cudaStream_t st; VE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  float *buf, *other; VE_CUDA(cudaMalloc(&buf, 32 << 20)); VE_CUDA(cudaMalloc(&other, 32 << 20));
  int fails = 0;
  // correctness: allreduce then exchange, several sizes (floats)
  for (size_t n : {1ul, 1000ul, 2560ul, 20480ul, 8ul * 1024 * 1024}) {
    fill<<<64, 256, 0, st>>>(buf, n, rank, (int)n);
    comm.allreduce(buf, n, st);
    std::vector<float> h(n);
    VE_CUDA(cudaMemcpyAsync(h.data(), buf, n * 4, cudaMemcpyDeviceToHost, st)); VE_CUDA(cudaStreamSynchronize(st));
    for (size_t i = 0; i < n; i++) {
      const float a = (float)((i * 7 + n * 13) % 1000) * 0.001f, expect = (a + 0.f) + (a + 1.5f);
      if (h[i] != expect) { if (fails++ < 5) std::printf("allreduce n=%zu i=%zu got %f want %f\n", n, i, h[i], expect); }
    }
    fill<<<64, 256, 0, st>>>(buf, n, rank, 3);
    comm.exchange(buf, other, n, st);
    VE_CUDA(cudaMemcpyAsync(h.data(), other, n * 4, cudaMemcpyDeviceToHost, st)); VE_CUDA(cudaStreamSynchronize(st));
    for (size_t i = 0; i < n; i++) {
      const float expect = (float)((i * 7 + 3 * 13) % 1000) * 0.001f + (1 - rank) * 1.5f;
      if (h[i] != expect) { if (fails++ < 10) std::printf("exchange n=%zu i=%zu got %f want %f\n", n, i, h[i], expect); }
    }
  }
  comm.barrier();
  // latency: a graph of 200 back-to-back allreduces per size (decode: R rows x 2560 floats)
  for (size_t n : {4096ul, 4096ul * 4, 4096ul * 8, 4096ul * 16, 2560ul * 64, 2560ul * 2048}) {
    const int iters = n > 1000000 ? 20 : 200;
    cudaGraph_t g; cudaGraphExec_t ge;
    VE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < iters; i++) {
      if (big) stream_read<<<96, 512, 0, st>>>(big, (load_mb << 20) / 16, sink);
      comm.allreduce(buf, n, st);
    }
    VE_CUDA(cudaStreamEndCapture(st, &g)); VE_CUDA(cudaGraphInstantiate(&ge, g, 0));
    VE_CUDA(cudaGraphLaunch(ge, st)); VE_CUDA(cudaStreamSynchronize(st));   // warm
    comm.barrier();
    cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
    VE_CUDA(cudaEventRecord(a, st)); VE_CUDA(cudaGraphLaunch(ge, st)); VE_CUDA(cudaEventRecord(b, st));
    VE_CUDA(cudaEventSynchronize(b));
    float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b));
    float load_ms = 0.f;
    if (big) {   // the same streaming alone (subtracted)
      cudaGraph_t g2; cudaGraphExec_t ge2;
      VE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < iters; i++) stream_read<<<96, 512, 0, st>>>(big, (load_mb << 20) / 16, sink);
      VE_CUDA(cudaStreamEndCapture(st, &g2)); VE_CUDA(cudaGraphInstantiate(&ge2, g2, 0));
      VE_CUDA(cudaGraphLaunch(ge2, st)); VE_CUDA(cudaStreamSynchronize(st));
      VE_CUDA(cudaEventRecord(a, st)); VE_CUDA(cudaGraphLaunch(ge2, st)); VE_CUDA(cudaEventRecord(b, st));
      VE_CUDA(cudaEventSynchronize(b));
      VE_CUDA(cudaEventElapsedTime(&load_ms, a, b));
    }
    if (rank == 0) std::printf("allreduce %8zu floats (%7.1f KB): %8.2f us each (in a CUDA graph%s)\n", n, n * 4 / 1024.0,
                               (ms - load_ms) * 1e3 / iters, big ? ", minus the streaming alone" : "");
    comm.barrier();
  }
  std::printf("rank %d: %s\n", rank, fails ? "FAILURES" : "all checks passed");
  return fails != 0;
}
