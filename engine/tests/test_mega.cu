// Megakernel milestone 1 (research/12-glm-megakernel.md): a chain of dense FP4 GEMVs (R = 1) as a CUDA graph of PDL
// kernels (today's decode path) vs one persistent kernel with a grid barrier after every GEMV. Checks bit-identical
// outputs and reports the achieved weight bandwidth of both.
//   test_mega [n_ops=300] [rows=4096] [k=4096]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"
#include "kernels/mega.cuh"
#include "kernels/pdl.cuh"

using namespace ve;

enum { OP_FP4_DENSE = 1 };

constexpr int BLOCK = 256;   // two 128-thread GEMV bodies per block

template <int R>
__global__ void __launch_bounds__(BLOCK) mega_kernel(const mega::Op* __restrict__ ops, int nops,
                                                                 mega::Barrier* bar, int prefetch) {
  extern __shared__ __align__(16) unsigned char smem[];
  for (int i = 0; i < nops; i++) {
    const mega::Op& op = ops[i];
    const int nv = op.gx * op.gy * op.gz, half = threadIdx.x >> 7;
    for (int v = blockIdx.x * 2 + half; v < nv; v += gridDim.x * 2) {   // each half runs its own virtual blocks
      switch (op.kind) {
        case OP_FP4_DENSE: {
          Fp4Matrix W;
          W.w = mega::arg<const uint8_t*>(op, 0); W.s = mega::arg<const uint8_t*>(op, 1);
          W.scale2 = mega::arg<float>(op, 2); W.n = mega::arg<int>(op, 3); W.k = mega::arg<int>(op, 4);
          fp4_dense_body<R>(W, mega::arg<const __half*>(op, 5), mega::arg<float*>(op, 6), v,
                            mega::half_smem(smem, fp4_smem<R>()));
          break;
        }
      }
      mega::sync128();
    }
    if (op.barrier_after) {
      // before waiting: pull this block's share of the next op's weights into L2 (they do not depend on this op's
      // output), so the wait overlaps DRAM traffic the way PDL overlaps kernel tails
      if (prefetch && i + 1 < nops && ops[i + 1].kind == OP_FP4_DENSE) {
        const mega::Op& nx = ops[i + 1];
        const uint8_t* w = mega::arg<const uint8_t*>(nx, 0);
        const uint8_t* sc = mega::arg<const uint8_t*>(nx, 1);
        const int k = mega::arg<int>(nx, 4), wrow = 16 * k / 2, srow = 16 * k / 16;   // bytes per m16 tile row
        for (int v = blockIdx.x * 2 + (threadIdx.x >> 7); v < nx.gx; v += gridDim.x * 2) {
          for (int o = (threadIdx.x & 127) * 128; o < wrow; o += 128 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (size_t)v * wrow + o));
          for (int o = (threadIdx.x & 127) * 128; o < srow; o += 128 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(sc + (size_t)v * srow + o));
        }
      }
      mega::grid_barrier(bar, gridDim.x);
    }
  }
}

template <typename T>
static void set_arg(mega::Op& op, int i, T v) {
  static_assert(sizeof(T) <= 8, "64-bit words");
  op.a[i] = 0;
  std::memcpy(&op.a[i], &v, sizeof(T));
}

int main(int argc, char** argv) {
  const int nops = argc > 1 ? std::atoi(argv[1]) : 300, n = argc > 2 ? std::atoi(argv[2]) : 4096,
            k = argc > 3 ? std::atoi(argv[3]) : 4096;
  constexpr int R = 1;
  const size_t wb = (size_t)n * k / 2, sb = (size_t)n * k / 16;
  std::vector<uint8_t> hw(wb), hs(sb);
  uint8_t *dw, *ds;
  VE_CUDA(cudaMalloc(&dw, wb * nops));
  VE_CUDA(cudaMalloc(&ds, sb * nops));
  srand(1);
  for (int o = 0; o < nops; o++) {   // random codes; scales 0x30..0x3f (e4m3 ~0.25-0.5)
    for (auto& b : hw) b = rand() & 0xff;
    for (auto& b : hs) b = 0x30 | (rand() & 0xf);
    VE_CUDA(cudaMemcpy(dw + wb * o, hw.data(), wb, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(ds + sb * o, hs.data(), sb, cudaMemcpyHostToDevice));
  }
  std::vector<__half> hx(k);
  for (int i = 0; i < k; i++) hx[i] = __float2half(0.01f * (float)((i * 37) % 23 - 11));
  __half* dx;
  float *y1, *y2;
  VE_CUDA(cudaMalloc(&dx, k * 2));
  VE_CUDA(cudaMemcpy(dx, hx.data(), k * 2, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&y1, (size_t)nops * n * 4));
  VE_CUDA(cudaMalloc(&y2, (size_t)nops * n * 4));
  auto mat = [&](int o) { Fp4Matrix W; W.w = dw + wb * o; W.s = ds + sb * o; W.scale2 = 1.f; W.n = n; W.k = k; return W; };
  cudaStream_t st;
  VE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t sm = fp4_smem<R>();
  VE_CUDA(cudaFuncSetAttribute(fp4_gemm_dense<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));

  // kernel path: one graph of nops PDL launches
  cudaGraph_t g;
  cudaGraphExec_t ge;
  VE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int o = 0; o < nops; o++)
    launch_pdl(fp4_gemm_dense<R>, dim3(n / 16), dim3(FP4_THREADS), sm, st, mat(o), (const __half*)dx, y1 + (size_t)o * n);
  VE_CUDA(cudaStreamEndCapture(st, &g));
  VE_CUDA(cudaGraphInstantiate(&ge, g, 0));

  // megakernel path
  std::vector<mega::Op> ops(nops);
  for (int o = 0; o < nops; o++) {
    mega::Op& op = ops[o];
    std::memset(&op, 0, sizeof op);
    op.kind = OP_FP4_DENSE; op.gx = n / 16; op.gy = op.gz = 1; op.barrier_after = 1;
    const Fp4Matrix W = mat(o);
    set_arg(op, 0, W.w); set_arg(op, 1, W.s); set_arg(op, 2, W.scale2); set_arg(op, 3, W.n); set_arg(op, 4, W.k);
    set_arg(op, 5, (const __half*)dx); set_arg(op, 6, y2 + (size_t)o * n);
  }
  mega::Op* dops;
  mega::Barrier* bar;
  VE_CUDA(cudaMalloc(&dops, sizeof(mega::Op) * nops));
  VE_CUDA(cudaMemcpy(dops, ops.data(), sizeof(mega::Op) * nops, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&bar, sizeof(mega::Barrier)));
  VE_CUDA(cudaMemset(bar, 0, sizeof(mega::Barrier)));
  VE_CUDA(cudaFuncSetAttribute(mega_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(2 * sm)));
  int per_sm = 0, sms = 0;
  VE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mega_kernel<R>, BLOCK, 2 * sm));
  VE_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  cudaFuncAttributes fa;
  VE_CUDA(cudaFuncGetAttributes(&fa, mega_kernel<R>));
  const int occ = std::getenv("MEGA_PER_SM") ? std::atoi(std::getenv("MEGA_PER_SM")) : per_sm;
  const int blocks = sms * occ;
  printf("ops %d of %d x %d (%.1f MB each), SMs %d, megakernel %d regs/thread, %d blocks/SM (using %d) -> %d blocks\n",
         nops, n, k, (wb + sb) / 1e6, sms, fa.numRegs, per_sm, occ, blocks);
  int pf = 0;
  auto run_mega = [&] {
    int np = nops;
    void* args[] = {(void*)&dops, (void*)&np, (void*)&bar, (void*)&pf};
    VE_CUDA(cudaLaunchCooperativeKernel((void*)mega_kernel<R>, dim3(blocks), dim3(BLOCK), args, 2 * sm, st));
  };

  cudaEvent_t e0, e1;
  VE_CUDA(cudaEventCreate(&e0));
  VE_CUDA(cudaEventCreate(&e1));
  auto timeit = [&](auto fn, const char* name) {
    fn();
    VE_CUDA(cudaStreamSynchronize(st));
    float best = 1e30f;
    for (int rep = 0; rep < 10; rep++) {
      VE_CUDA(cudaEventRecord(e0, st));
      fn();
      VE_CUDA(cudaEventRecord(e1, st));
      VE_CUDA(cudaEventSynchronize(e1));
      float ms;
      VE_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      best = std::min(best, ms);
    }
    printf("%-10s %8.3f ms  %6.1f GB/s  %6.2f us/op\n", name, best, (wb + sb) * nops / best / 1e6, best * 1e3 / nops);
  };
  timeit([&] { VE_CUDA(cudaGraphLaunch(ge, st)); }, "graph+PDL");
  timeit(run_mega, "megakernel");
  pf = 1;
  timeit(run_mega, "mega+L2pf");
  std::vector<float> a((size_t)nops * n), b((size_t)nops * n);
  VE_CUDA(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
  VE_CUDA(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
  printf("outputs %s\n", std::memcmp(a.data(), b.data(), a.size() * 4) == 0 ? "bit-identical" : "DIFFER");
  return 0;
}
