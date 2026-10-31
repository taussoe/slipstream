// DeepSeek-V4.1-Flash decode MoE GEMV in isolation (research/21): exl3::gemv on the TP2 shapes (D 5120, inter 1152 per
// rank, 385 experts incl. the shared one), random trellis words (weights >> L2), a fresh random expert union per
// iteration. Prints us and GB/s per variant (NTB, U) for gate/up and down at R rows with S active slots.
//   bench_dsgemv [bits=3] [iters=200]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/check.h"
#include "kernels/exl3.cuh"

using namespace ve;

constexpr int D = 5120, I = 1152, E = 385;
static int g_bits = 3;

struct Bufs {
  exl3::Mat *gate, *up, *down;
  int *se, *ns, *cnt;
  __half* xh;
  float* z;
};


// the same bytes as gemv's gate/up launch, read only: per (slot, block) the block's NTB-tile column strip, XOR-summed
template <int NTB>
static __global__ void read_only(const exl3::Mat* __restrict__ g, const exl3::Mat* __restrict__ u, const int* __restrict__ se,
                                 const int* __restrict__ ns, int K, int N, int tw, uint32_t* __restrict__ out) {
  const int slot = blockIdx.y;
  if (slot >= *ns) return;
  const int NT = N / 16, KT = K / 16, NB = NT / NTB, m = blockIdx.x / NB, nt0 = (blockIdx.x % NB) * NTB;
  const uint32_t* tr = (m ? u : g)[se[slot]].tr;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  uint32_t acc = 0;
  for (int kt = w; kt < KT; kt += 4)
    for (int j = 0; j < NTB; j++)
      if (lane < tw) acc ^= __ldcs(tr + ((size_t)kt * NT + nt0 + j) * tw + lane);
  if (acc == 0x12345678u) out[0] = acc;
}

// CL-like: each block's strip contiguous (KT * NTB tiles); warps read CH-byte chunks (uint4 per lane, CH / 512 per lane)
template <int CH>
static __global__ void read_cl(const exl3::Mat* __restrict__ g, const exl3::Mat* __restrict__ u, const int* __restrict__ se,
                               const int* __restrict__ ns, size_t strip_bytes, int nb, uint32_t* __restrict__ out) {
  const int slot = blockIdx.y;
  if (slot >= *ns) return;
  const int m = blockIdx.x / nb, b = blockIdx.x % nb;
  const uint4* p = reinterpret_cast<const uint4*>((m ? u : g)[se[slot]].tr) + (size_t)b * strip_bytes / 16;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const size_t n = strip_bytes / 16;
  uint32_t acc = 0;
  for (size_t c = (size_t)w * (CH / 16); c < n; c += 4 * (CH / 16))
#pragma unroll
    for (int j = 0; j < CH / 512; j++) {
      const size_t i = c + j * 32 + lane;
      if (i < n) { const uint4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
  if (acc == 0x12345678u) out[0] = acc;
}

__device__ __forceinline__ uint32_t ld_cs_256(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_nc_256(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
// read_only with the L2 256 B prefetch qualifier; CLL: the block's strip contiguous (kt-major inside the strip)
template <int NTB, int MODE, bool CLL>
static __global__ void read_pf(const exl3::Mat* __restrict__ g, const exl3::Mat* __restrict__ u, const int* __restrict__ se,
                               const int* __restrict__ ns, int K, int N, int tw, uint32_t* __restrict__ out) {
  const int slot = blockIdx.y;
  if (slot >= *ns) return;
  const int NT = N / 16, KT = K / 16, NB = NT / NTB, m = blockIdx.x / NB, nt0 = (blockIdx.x % NB) * NTB;
  const uint32_t* tr = (m ? u : g)[se[slot]].tr;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  uint32_t acc = 0;
  for (int kt = w; kt < KT; kt += 4)
    for (int j = 0; j < NTB; j++)
      if (lane < tw) {
        const uint32_t* p = tr + (CLL ? (((size_t)(nt0 / NTB) * KT + kt) * NTB + j) : ((size_t)kt * NT + nt0 + j)) * tw + lane;
        acc ^= MODE == 0 ? __ldcs(p) : MODE == 1 ? ld_cs_256(p) : ld_nc_256(p);
      }
  if (acc == 0x12345678u) out[0] = acc;
}

// current layout, wide loads: per kt the block's NTB tiles (NTB * tw words contiguous) as uint4 by the first lanes
template <int NTB>
static __global__ void read_wide(const exl3::Mat* __restrict__ g, const exl3::Mat* __restrict__ u, const int* __restrict__ se,
                                 const int* __restrict__ ns, int K, int N, int tw, uint32_t* __restrict__ out) {
  const int slot = blockIdx.y;
  if (slot >= *ns) return;
  const int NT = N / 16, KT = K / 16, NB = NT / NTB, m = blockIdx.x / NB, nt0 = (blockIdx.x % NB) * NTB;
  const uint32_t* tr = (m ? u : g)[se[slot]].tr;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nv = NTB * tw / 4;   // uint4 per kt row piece
  uint32_t acc = 0;
  for (int kt = w; kt < KT; kt += 4) {
    const uint4* p = reinterpret_cast<const uint4*>(tr + ((size_t)kt * NT + nt0) * tw);
    for (int i = lane; i < nv; i += 32) { const uint4 v = __ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
// one flat contiguous read of the same byte count
static __global__ void read_flat(const uint4* __restrict__ p, size_t n, uint32_t* __restrict__ out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = __ldcs(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}

template <int R, int NTB, int U, bool CL = false, bool WL = false>
static void bench(const char* what, bool gu, int S, int iters, Bufs& b, std::mt19937& rng) {
  const int max_slots = R * 6 + 1, K = gu ? D : I, N = gu ? I : D, M = gu ? 2 : 1;
  std::vector<int> se(max_slots), cnt(max_slots, R);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  float tot = 0.f;
  for (int it = 0; it < iters; it++) {
    std::vector<int> perm(E - 1);
    for (int i = 0; i < E - 1; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int s = 0; s < max_slots; s++) se[s] = perm[s];
    if (std::getenv("REAL_CNT")) {   // the step's R * 6 pairs over the S slots (each slot >= 1 row, <= R)
      std::fill(cnt.begin(), cnt.end(), 1);
      for (int p = S; p < R * 6 && S > 0; p++) {
        int s = (int)(rng() % S);
        while (cnt[s] >= R) s = (s + 1) % S;
        cnt[s]++;
      }
    }
    VE_CUDA(cudaMemcpy(b.se, se.data(), max_slots * 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(b.ns, &S, 4, cudaMemcpyHostToDevice));
    VE_CUDA(cudaMemcpy(b.cnt, cnt.data(), max_slots * 4, cudaMemcpyHostToDevice));
    const dim3 grid(M * (N / 16) / NTB, max_slots);
    cudaEventRecord(e0);
    if (gu) exl3::gemv<R, NTB, U, CL, false, WL><<<grid, exl3::KW * 32>>>(b.gate, b.up, b.se, b.ns, -1, b.xh, b.z, K, N, b.cnt);
    else exl3::gemv<R, NTB, U, CL, false, WL><<<grid, exl3::KW * 32>>>(b.down, nullptr, b.se, b.ns, -1, b.xh, b.z, K, N, b.cnt);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    if (it >= 5) tot += ms;
  }
  VE_CUDA(cudaGetLastError());
  const double us = 1000.0 * tot / (iters - 5);
  const double bytes = (double)S * M * K * N * g_bits / 8;
  std::printf("%-8s R=%-2d S=%-2d NTB=%d U=%-2d CL=%d WL=%d %7.1f us  %6.1f GB/s\n", what, R, S, NTB, U, (int)CL, (int)WL, us, bytes / us / 1e3);
}

int main(int argc, char** argv) {
  g_bits = argc > 1 ? std::atoi(argv[1]) : 3;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  std::mt19937 rng(1);
  const size_t tw = 8 * g_bits;   // words per 16 x 16 tile
  const size_t gu_words = (size_t)(D / 16) * (I / 16) * tw, dn_words = gu_words;
  uint32_t* tr;
  VE_CUDA(cudaMalloc(&tr, (size_t)E * (2 * gu_words + dn_words) * 4));
  {
    std::vector<uint32_t> h(1 << 24);
    for (auto& v : h) v = rng();
    const size_t n = (size_t)E * (2 * gu_words + dn_words);
    for (size_t o = 0; o < n; o += h.size())
      VE_CUDA(cudaMemcpy(tr + o, h.data(), std::min(h.size(), n - o) * 4, cudaMemcpyHostToDevice));
  }
  float *su, *sv;
  VE_CUDA(cudaMalloc(&su, D * 4)); VE_CUDA(cudaMalloc(&sv, D * 4));
  std::vector<exl3::Mat> g(E), u(E), d(E);
  for (int e = 0; e < E; e++) {
    g[e] = {tr + (size_t)e * (2 * gu_words + dn_words), su, sv, g_bits};
    u[e] = {g[e].tr + gu_words, su, sv, g_bits};
    d[e] = {u[e].tr + gu_words, su, sv, g_bits};
  }
  Bufs b;
  VE_CUDA(cudaMalloc(&b.gate, E * sizeof(exl3::Mat))); VE_CUDA(cudaMalloc(&b.up, E * sizeof(exl3::Mat)));
  VE_CUDA(cudaMalloc(&b.down, E * sizeof(exl3::Mat)));
  VE_CUDA(cudaMemcpy(b.gate, g.data(), E * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(b.up, u.data(), E * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMemcpy(b.down, d.data(), E * sizeof(exl3::Mat), cudaMemcpyHostToDevice));
  VE_CUDA(cudaMalloc(&b.se, 128 * 4)); VE_CUDA(cudaMalloc(&b.ns, 4)); VE_CUDA(cudaMalloc(&b.cnt, 128 * 4));
  VE_CUDA(cudaMalloc(&b.xh, (size_t)128 * 2 * 16 * D * 2));
  VE_CUDA(cudaMemset(b.xh, 0, (size_t)128 * 2 * 16 * D * 2));
  VE_CUDA(cudaMalloc(&b.z, (size_t)128 * 2 * 16 * D * 4));
  std::printf("bits %d\n", g_bits);
  bench<1, 2, 4>("gate/up", true, 6, iters, b, rng);
  bench<1, 2, 4, false, true>("gate/up", true, 6, iters, b, rng);
  bench<1, 4, 2>("down", false, 6, iters, b, rng);
  bench<1, 2, 4>("down", false, 6, iters, b, rng);
  bench<1, 2, 4, false, true>("down", false, 6, iters, b, rng);
  bench<6, 4, 2, false, true>("gate/up", true, 22, iters, b, rng);
  bench<6, 2, 4>("gate/up", true, 22, iters, b, rng);
  bench<6, 2, 4, false, true>("gate/up", true, 22, iters, b, rng);
  bench<6, 4, 2>("down", false, 22, iters, b, rng);
  bench<6, 2, 4>("down", false, 22, iters, b, rng);
  bench<6, 2, 4, false, true>("down", false, 22, iters, b, rng);
  bench<6, 1, 8, false, true>("down", false, 22, iters, b, rng);
  bench<6, 4, 2, false, true>("down", false, 22, iters, b, rng);
  bench<6, 2, 8, false, true>("down", false, 22, iters, b, rng);
  bench<6, 1, 4, false, true>("down", false, 22, iters, b, rng);
  bench<6, 2, 2, false, true>("down", false, 22, iters, b, rng);
  bench<16, 4, 2, false, true>("gate/up", true, 64, iters, b, rng);
  bench<16, 2, 4>("gate/up", true, 64, iters, b, rng);
  bench<16, 2, 4, false, true>("gate/up", true, 64, iters, b, rng);
  bench<16, 4, 2>("down", false, 64, iters, b, rng);
  bench<16, 2, 4, false, true>("down", false, 64, iters, b, rng);
  if (std::getenv("READ_TESTS"))
  {
    uint32_t* o;
    VE_CUDA(cudaMalloc(&o, 4));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int S : {6, 22}) {
      std::vector<int> se(128);
      float tro = 0.f, trf = 0.f;
      for (int it = 0; it < iters; it++) {
        std::vector<int> perm(E - 1);
        for (int i = 0; i < E - 1; i++) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s2 = 0; s2 < 128 && s2 < E - 1; s2++) se[s2] = perm[s2];
        VE_CUDA(cudaMemcpy(b.se, se.data(), 128 * 4, cudaMemcpyHostToDevice));
        VE_CUDA(cudaMemcpy(b.ns, &S, 4, cudaMemcpyHostToDevice));
        cudaEventRecord(e0);
        read_only<2><<<dim3(2 * (I / 16) / 2, 37), 128>>>(b.gate, b.up, b.se, b.ns, D, I, 8 * g_bits, o);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (it >= 5) tro += ms;
        const size_t n16 = (size_t)S * 2 * D * I * g_bits / 8 / 16;
        const uint4* base = reinterpret_cast<const uint4*>(g[se[0] % (E - 64)].tr);
        cudaEventRecord(e0);
        read_flat<<<48 * 16, 256>>>(base, n16, o);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); if (it >= 5) trf += ms;
      }
      float tc[3] = {0, 0, 0};
      for (int it = 0; it < iters; it++) {
        std::vector<int> perm(E - 1);
        for (int i = 0; i < E - 1; i++) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s2 = 0; s2 < 128 && s2 < E - 1; s2++) se[s2] = perm[s2];
        VE_CUDA(cudaMemcpy(b.se, se.data(), 128 * 4, cudaMemcpyHostToDevice));
        const size_t strip = (size_t)(D / 16) * 2 * 8 * g_bits * 4;   // KT x NTB=2 tiles
        for (int v = 0; v < 3; v++) {
          cudaEventRecord(e0);
          if (v == 0) read_cl<512><<<dim3(2 * (I / 16) / 2, 37), 128>>>(b.gate, b.up, b.se, b.ns, strip, I / 16 / 2, o);
          if (v == 1) read_cl<1024><<<dim3(2 * (I / 16) / 2, 37), 128>>>(b.gate, b.up, b.se, b.ns, strip, I / 16 / 2, o);
          if (v == 2) read_cl<2048><<<dim3(2 * (I / 16) / 2, 37), 128>>>(b.gate, b.up, b.se, b.ns, strip, I / 16 / 2, o);
          cudaEventRecord(e1);
          cudaEventSynchronize(e1);
          float ms; cudaEventElapsedTime(&ms, e0, e1); if (it >= 5) tc[v] += ms;
        }
      }
      float tp[6] = {};
      for (int it = 0; it < iters; it++) {
        std::vector<int> perm(E - 1);
        for (int i = 0; i < E - 1; i++) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s2 = 0; s2 < 128 && s2 < E - 1; s2++) se[s2] = perm[s2];
        VE_CUDA(cudaMemcpy(b.se, se.data(), 128 * 4, cudaMemcpyHostToDevice));
        const dim3 gr(2 * (I / 16) / 2, 37);
        for (int v = 0; v < 6; v++) {
          if (v) {   // a fresh union for every variant (no L2 reuse)
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s2 = 0; s2 < 128 && s2 < E - 1; s2++) se[s2] = perm[s2];
            VE_CUDA(cudaMemcpy(b.se, se.data(), 128 * 4, cudaMemcpyHostToDevice));
          }
          cudaEventRecord(e0);
          const int tw = 8 * g_bits;
          if (v == 0) read_pf<2, 0, false><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 1) read_pf<2, 1, false><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 2) read_pf<2, 2, false><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 3) read_pf<2, 0, true><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 4) read_pf<2, 1, true><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 5) read_pf<2, 2, true><<<gr, 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          cudaEventRecord(e1);
          cudaEventSynchronize(e1);
          float ms; cudaEventElapsedTime(&ms, e0, e1); if (it >= 5) tp[v] += ms;
        }
      }
      float tw3[3] = {};
      for (int it = 0; it < iters; it++) {
        std::vector<int> perm(E - 1);
        for (int i = 0; i < E - 1; i++) perm[i] = i;
        for (int v = 0; v < 3; v++) {
          std::shuffle(perm.begin(), perm.end(), rng);
          for (int s2 = 0; s2 < 128 && s2 < E - 1; s2++) se[s2] = perm[s2];
          VE_CUDA(cudaMemcpy(b.se, se.data(), 128 * 4, cudaMemcpyHostToDevice));
          cudaEventRecord(e0);
          const int tw = 8 * g_bits;
          if (v == 0) read_wide<2><<<dim3(2 * (I / 16) / 2, 37), 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 1) read_wide<4><<<dim3(2 * (I / 16) / 4, 37), 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          if (v == 2) read_wide<8><<<dim3(2 * (I / 16) / 8, 37), 128>>>(b.gate, b.up, b.se, b.ns, D, I, tw, o);
          cudaEventRecord(e1);
          cudaEventSynchronize(e1);
          float ms; cudaEventElapsedTime(&ms, e0, e1); if (it >= 5) tw3[v] += ms;
        }
      }
      const double bytes = (double)S * 2 * D * I * g_bits / 8;
      for (int v = 0; v < 3; v++)
        std::printf("read-only S=%d wide loads NTB=%d %.1f us %.1f GB/s\n", S, 2 << v, 1000 * tw3[v] / (iters - 5), bytes / (1000 * tw3[v] / (iters - 5)) / 1e3);
      const char* nm[6] = {"cs", "cs+L2:256", "nc+L2:256", "CL cs", "CL cs+L2:256", "CL nc+L2:256"};
      for (int v = 0; v < 6; v++)
        std::printf("read-only S=%d %-14s %.1f us %.1f GB/s\n", S, nm[v], 1000 * tp[v] / (iters - 5), bytes / (1000 * tp[v] / (iters - 5)) / 1e3);
      for (int v = 0; v < 3; v++)
        std::printf("read-only S=%d CL strips, %d B per warp load round: %.1f us %.1f GB/s\n", S, 512 << v,
                    1000 * tc[v] / (iters - 5), bytes / (1000 * tc[v] / (iters - 5)) / 1e3);
      std::printf("read-only S=%d: strip pattern %.1f us %.1f GB/s, flat %.1f us %.1f GB/s\n", S, 1000 * tro / (iters - 5),
                  bytes / (1000 * tro / (iters - 5)) / 1e3, 1000 * trf / (iters - 5), bytes / (1000 * trf / (iters - 5)) / 1e3);
    }
  }
  return 0;
}
