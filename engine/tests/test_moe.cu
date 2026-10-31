// Real-weight test of the FP4 MoE kernels: loads a case built by make_moe_case.py, runs
// gate_up(+SwiGLU) -> down(weighted partials) -> fixed-order slot reduction, compares with numpy,
// and times the MoE block.   usage: test_moe <case_dir>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "core/check.h"
#include "kernels/fp4_gemm.cuh"

using namespace ve;

static std::vector<char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  VE_CHECK(f.good(), "open %s", p.c_str());
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// read-only cache flush: leaves L2/SLC full of *clean* lines, so the timed kernel doesn't share DRAM
// bandwidth with write-backs (a memset flush cost us ~10-15% in the first measurements)
__global__ void flush_read(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= p[i].x;
  if (a == 0x9e3779b9u) *sink = a;
}

__global__ void reduce_slots(const float* __restrict__ partial, float* __restrict__ y, int S, int RN) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < RN; i += gridDim.x * blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < S; s++) acc += partial[(size_t)s * RN + i];  // fixed slot order
    y[i] = acc;
  }
}

template <int R>
static int run(const std::string& dir, int S, int H, int I, const std::vector<std::array<double, 6>>& m) {
  auto gu = slurp(dir + "/gate_up.bin"), dn = slurp(dir + "/down.bin");
  auto xb = slurp(dir + "/x.bin"), wb = slurp(dir + "/slot_w.bin"), yb = slurp(dir + "/y_ref.bin");
  uint8_t *dgu, *ddn; __half *dx, *dh; float *dw, *dp, *dy; int* dslot; Fp4Matrix *dmg, *dmd;
  VE_CUDA(cudaMalloc(&dgu, gu.size())); VE_CUDA(cudaMalloc(&ddn, dn.size()));
  VE_CUDA(cudaMemcpy(dgu, gu.data(), gu.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(ddn, dn.data(), dn.size(), cudaMemcpyHostToDevice));
  std::vector<Fp4Matrix> mg(S), md(S);
  std::vector<int> slot(S);
  for (int s = 0; s < S; s++) {
    mg[s] = {dgu + (size_t)m[s][0], dgu + (size_t)m[s][1], (float)m[s][2], 2 * I, H};
    md[s] = {ddn + (size_t)m[s][3], ddn + (size_t)m[s][4], (float)m[s][5], H, I};
    slot[s] = s;
  }
  VE_CUDA(cudaMalloc(&dmg, S * sizeof(Fp4Matrix))); VE_CUDA(cudaMalloc(&dmd, S * sizeof(Fp4Matrix)));
  VE_CUDA(cudaMemcpy(dmg, mg.data(), S * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(dmd, md.data(), S * sizeof(Fp4Matrix), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dslot, S * 4)); int* dnslots; VE_CUDA(cudaMalloc(&dnslots, 4)); VE_CUDA(cudaMemcpy(dnslots, &S, 4, cudaMemcpyHostToDevice)); VE_CUDA(cudaMemcpy(dslot, slot.data(), S * 4, cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dx, xb.size())); VE_CUDA(cudaMemcpy(dx, xb.data(), xb.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dw, wb.size())); VE_CUDA(cudaMemcpy(dw, wb.data(), wb.size(), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&dh, (size_t)S * R * I * 2)); VE_CUDA(cudaMalloc(&dp, (size_t)S * R * H * 4));
  VE_CUDA(cudaMalloc(&dy, (size_t)R * H * 4));

  const size_t smem = fp4_smem<R>();
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_gate_up<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  VE_CUDA(cudaFuncSetAttribute(fp4_moe_down<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  auto launch = [&] {
    fp4_moe_gate_up<R><<<dim3(2 * I / 16, S), FP4_THREADS, smem>>>(dmg, dslot, dnslots, dx, dh, I);
    fp4_moe_down<R><<<dim3(H / 16, S), FP4_THREADS, smem>>>(dmd, dslot, dnslots, dh, dw, dp);
    reduce_slots<<<(R * H + 255) / 256, 256>>>(dp, dy, S, R * H);
  };
  launch();
  VE_CUDA(cudaGetLastError()); VE_CUDA(cudaDeviceSynchronize());

  std::vector<float> y(R * H);
  VE_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
  const float* yr = reinterpret_cast<const float*>(yb.data());
  double num = 0, den = 0, maxabs = 0;
  for (int i = 0; i < R * H; i++) {
    num += (y[i] - yr[i]) * (y[i] - yr[i]); den += yr[i] * yr[i];
    maxabs = fmax(maxabs, fabs(y[i] - yr[i]));
  }
  const double rel = sqrt(num / den);

  cudaEvent_t a, b; VE_CUDA(cudaEventCreate(&a)); VE_CUDA(cudaEventCreate(&b));
  // flush L2 (24 MB) + system-level cache (16 MB) before every timed run: in a real decode step each
  // layer's experts are cold, so a warm-cache number would be fiction
  void* flush; const size_t flush_bytes = 128ull << 20; VE_CUDA(cudaMalloc(&flush, flush_bytes));
  VE_CUDA(cudaMemset(flush, 1, flush_bytes)); unsigned* sink; VE_CUDA(cudaMalloc(&sink, 4));
  VE_CUDA(cudaDeviceSynchronize());
  float best = 1e30f;
  for (int i = 0; i < 50; i++) {
    flush_read<<<48 * 8, 512>>>(static_cast<const uint4*>(flush), flush_bytes / 16, sink);
    VE_CUDA(cudaEventRecord(a)); launch(); VE_CUDA(cudaEventRecord(b)); VE_CUDA(cudaEventSynchronize(b));
    float ms; VE_CUDA(cudaEventElapsedTime(&ms, a, b)); best = fminf(best, ms);
  }
  const double bytes = (double)gu.size() + dn.size();
  std::printf("R=%d experts(union)=%d  rel_err=%.2e max_abs=%.2e %s | MoE block %.1f us, %.1f GB/s weights (%.0f%% of 273)\n",
              R, S, rel, maxabs, rel < 3e-3 ? "OK" : "MISMATCH", best * 1e3, bytes / (best * 1e-3) / 1e9,
              100 * bytes / (best * 1e-3) / 1e9 / 273);
  return rel < 3e-3 ? 0 : 1;
}

int main(int argc, char** argv) {
  VE_CHECK(argc == 2, "usage: test_moe <case_dir>");
  std::string dir = argv[1];
  std::ifstream mf(dir + "/meta.txt");
  int R, S, H, I; mf >> R >> S >> H >> I;
  std::vector<std::array<double, 6>> m(S);
  for (auto& e : m) for (auto& v : e) mf >> v;
  switch (R) {
    case 1: return run<1>(dir, S, H, I, m);
    case 4: return run<4>(dir, S, H, I, m);
    case 8: return run<8>(dir, S, H, I, m);
    case 16: return run<16>(dir, S, H, I, m);
    default: VE_CHECK(false, "R=%d not instantiated", R);
  }
}
