"""Our own EXL3-format quantizer (research/15-exl3-spec.md sections 4.6 and 6): 4 bpw, mcg codebook.

quantize(W [N_out, K_in] fp32 (HF layout), H [K, K] input Hessian or None) -> dict(trellis int16 [K/16, N/16, 64],
suh f16 [K], svh f16 [N], mcg int32 [1]) plus the reconstruction, so that y = x W^T == Had(x * suh) Q Had * svh.

Differences from exllamav3 v0.0.43 (quality levers, research/15 section 11):
  * fp32 Viterbi costs (upstream: fp16);
  * the LDLQ metric is the exact rotated Hessian P_K diag(u) H diag(u) P_K with the input scales u
    (upstream: signs only; HEAD has it as the experimental --scaled_hessian);
  * the Hessian comes from the caller (ours: per-expert, routed tokens; see exl3_calib.py).
Runs on the GPU inside an image with torch + nvcc (the Viterbi kernel is compiled with load_inline).
"""
import math
import os

import torch

BITS = 4
CB_SCALE = 1.24371088
_EXT = None

_CUDA = r"""
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

__device__ __forceinline__ float mcg_val(uint32_t state) {
  uint32_t x = state * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const __half lo = __ushort_as_half((unsigned short)(x & 0xFFFF)), hi = __ushort_as_half((unsigned short)(x >> 16));
  return __half2float(__hadd(lo, hi));
}

// codebook value of a state; F8: rounded to e4m3 as the FP8 prefill GEMM reads it (E4M3 inside the search, so the
// chosen states are the best ones for the rounded values)
template <bool F8>
__device__ __forceinline__ float cb_val(uint32_t state) {
  const float v = mcg_val(state);
  if (!F8) return v;
  return __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
}

// One block per tile: Viterbi over the K bpw bitshift trellis (node = low 16-K bits of the state, 2^K predecessors
// (t << (16-2K)) | (node >> K), state = (t << (16-K)) | node), squared error in fp32, tail-biting by two passes
// (spec 6.8). targets [T][256] fp32 in code order; states out [T][256] int32; bp_all [T][256][NN / BP_PER_WORD] uint32
// (bit-packed: 2 bits/entry for K=2, 4 bits/entry for K=3,4). Pass 0 skips dead bp writes for i < 128 and uses a
// 512-thread parallel argmin reduction (strict `<`, lower node index wins ties: bit-identical to serial).
// Costs live in dynamic shared memory for K >= 3 (32 KB for K=4, 64 KB for K=3) and in L2-resident global scratch
// `cost_g` [T][2][NN] for K=2 (128 KB/tile > 99 KB smem cap on sm_121a).
template <int K, bool F8>
__global__ void __launch_bounds__(512) viterbi_k(const float* __restrict__ targets, int* __restrict__ states,
                                                 float* __restrict__ out_vals, uint32_t* __restrict__ bp_all,
                                                 float* __restrict__ cost_g) {
  constexpr int NN = 1 << (16 - K), NT = 1 << K;
  constexpr int BP_BITS = (K == 2) ? 2 : 4;
  constexpr int BP_SHIFT = (K == 2) ? 4 : 3;   // log2(32 / BP_BITS): 16 entries/word (K=2), 8 entries/word (K=3,4)
  constexpr int BP_MASK = (1 << BP_SHIFT) - 1;
  constexpr uint32_t VAL_MASK = (1u << BP_BITS) - 1u;
  constexpr int BP_WORDS = NN >> BP_SHIFT;
  extern __shared__ float smem[];
  float* cost0 = (K >= 3) ? smem : (cost_g + (size_t)blockIdx.x * 2 * NN);
  float* cost1 = (K >= 3) ? (smem + NN) : (cost0 + NN);
  __shared__ float w[256];
  __shared__ float sh_c[16];
  __shared__ int sh_n[16];
  __shared__ int s_end;
  const int tile = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint32_t* bp = bp_all + (size_t)tile * 256 * BP_WORDS;
  if (tid < 256) w[tid] = targets[(size_t)tile * 256 + tid];
  for (int pass = 0; pass < 2; pass++) {
    // pass 0: positions 128..255,0..127 with a free start; pass 1: 0..255, predecessor of position 0 = s_end
    __syncthreads();
    for (int n = tid; n < NN; n += 512) cost0[n] = (pass == 0 || n == s_end) ? 0.f : INFINITY;
    __syncthreads();
    float* cur = cost0;
    float* nxt = cost1;
    for (int i = 0; i < 256; i++) {
      const int p = pass == 0 ? (128 + i) & 255 : i;
      const float wp = w[p];
      const bool write_bp = (pass == 1) || (i >= 128);
      for (int n = tid; n < NN; n += 512) {
        const int n_shr = n >> K;
        float best = INFINITY;
        int bt = 0;
        #pragma unroll
        for (int t = 0; t < NT; t++) {
          const float d = cb_val<F8>((uint32_t)((t << (16 - K)) | n)) - wp;
          const float c = fmaf(d, d, cur[(t << (16 - 2 * K)) | n_shr]);
          if (c < best) { best = c; bt = t; }
        }
        nxt[n] = best;
        if (write_bp) {
          uint32_t word = ((uint32_t)bt) << ((lane & BP_MASK) * BP_BITS);
          word |= __shfl_xor_sync(0xffffffffu, word, 1);
          word |= __shfl_xor_sync(0xffffffffu, word, 2);
          word |= __shfl_xor_sync(0xffffffffu, word, 4);
          if constexpr (K == 2) word |= __shfl_xor_sync(0xffffffffu, word, 8);
          if ((lane & BP_MASK) == 0) bp[(size_t)i * BP_WORDS + (n >> BP_SHIFT)] = word;
        }
      }
      __syncthreads();
      float* tmp = cur; cur = nxt; nxt = tmp;
    }
    if (pass == 0) {
      // parallel argmin over NN nodes (deterministic tie-break: lower node index wins)
      float bc = INFINITY;
      int bn = NN;
      for (int n = tid; n < NN; n += 512) {
        const float c = cur[n];
        if (c < bc || (c == bc && n < bn)) { bc = c; bn = n; }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_down_sync(0xffffffffu, bc, off);
        const int on = __shfl_down_sync(0xffffffffu, bn, off);
        if (oc < bc || (oc == bc && on < bn)) { bc = oc; bn = on; }
      }
      if (lane == 0) { sh_c[warp] = bc; sh_n[warp] = bn; }
      __syncthreads();
      if (warp == 0) {
        bc = (lane < 16) ? sh_c[lane] : INFINITY;
        bn = (lane < 16) ? sh_n[lane] : NN;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float oc = __shfl_down_sync(0xffffffffu, bc, off);
          const int on = __shfl_down_sync(0xffffffffu, bn, off);
          if (oc < bc || (oc == bc && on < bn)) { bc = oc; bn = on; }
        }
        if (lane == 0) {
          int node = (bn < NN) ? bn : 0;
          for (int i = 255; i > 127; i--) {
            const uint32_t word = bp[(size_t)i * BP_WORDS + (node >> BP_SHIFT)];
            const int t = (int)((word >> ((node & BP_MASK) * BP_BITS)) & VAL_MASK);
            node = (t << (16 - 2 * K)) | (node >> K);
          }
          s_end = node;
        }
      }
    } else if (tid == 0) {
      int node = s_end;
      for (int i = 255; i >= 0; i--) {
        const uint32_t word = bp[(size_t)i * BP_WORDS + (node >> BP_SHIFT)];
        const int t = (int)((word >> ((node & BP_MASK) * BP_BITS)) & VAL_MASK);
        const int st = (t << (16 - K)) | node;
        states[(size_t)tile * 256 + i] = st;
        out_vals[(size_t)tile * 256 + i] = cb_val<F8>((uint32_t)st);
        node = (t << (16 - 2 * K)) | (node >> K);
      }
    }
    __syncthreads();
  }
}

template <int K, bool F8>
void launch(torch::Tensor targets, torch::Tensor states, torch::Tensor out_vals, torch::Tensor bp, torch::Tensor cost_g) {
  const int T = targets.size(0);
  const int sm = (K >= 3) ? (2 * (1 << (16 - K)) * 4) : 0;
  if (sm > 48 * 1024)
    cudaFuncSetAttribute(viterbi_k<K, F8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  viterbi_k<K, F8><<<T, 512, sm>>>(
      targets.data_ptr<float>(), states.data_ptr<int>(), out_vals.data_ptr<float>(),
      reinterpret_cast<uint32_t*>(bp.data_ptr<int32_t>()),
      cost_g.numel() ? cost_g.data_ptr<float>() : nullptr);
}

// Half-integer bitshift trellis Viterbi on mcg codebook: KA.5 bpw (KA = 2 -> 2.5 bpw, KA = 3 -> 3.5 bpw).
// Even code positions p consume KA bits (state has 16-KA node bits after emission); odd code positions consume KA+1
// bits (node has 16-(KA+1) bits after emission, so state = (t << (16 - d)) | node, predecessor node has 16 - d_prev bits).
// Uses unified 15-bit/14-bit state table (max NN = 1 << (16 - KA)) and stores 4-bit backpointers (t in 0..(1<<(KA+1))-1).
template <int KA, bool F8>
__global__ void __launch_bounds__(512) viterbi_half_k(const float* __restrict__ targets, int* __restrict__ states,
                                                      float* __restrict__ out_vals, uint32_t* __restrict__ bp_all,
                                                      float* __restrict__ cost_g) {
  constexpr int N_EVEN = 1 << (16 - KA);         // node states after even position p (consumed KA bits)
  constexpr int N_ODD  = 1 << (16 - KA - 1);     // node states after odd position p (consumed KA+1 bits)
  constexpr int BP_WORDS = N_EVEN >> 3;          // 8 x 4-bit entries per uint32
  float* cost0 = cost_g + (size_t)blockIdx.x * 2 * N_EVEN;
  float* cost1 = cost0 + N_EVEN;
  __shared__ float w[256];
  __shared__ float sh_c[16];
  __shared__ int sh_n[16];
  __shared__ int s_end;
  const int tile = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint32_t* bp = bp_all + (size_t)tile * 256 * BP_WORDS;
  if (tid < 256) w[tid] = targets[(size_t)tile * 256 + tid];
  for (int pass = 0; pass < 2; pass++) {
    // pass 0: p = 128..255, 0..127 with free start over all N_EVEN nodes
    // pass 1: p = 0..255 with predecessor of p=0 constrained to s_end
    __syncthreads();
    for (int n = tid; n < N_EVEN; n += 512) cost0[n] = (pass == 0 || n == s_end) ? 0.f : INFINITY;
    __syncthreads();
    float* cur = cost0;
    float* nxt = cost1;
    for (int i = 0; i < 256; i++) {
      const int p = pass == 0 ? (128 + i) & 255 : i;
      const float wp = w[p];
      const bool write_bp = (pass == 1) || (i >= 128);
      if ((p & 1) == 0) {
        // Even p: emits KA new bits (low KA bits of state). Next node n in [0, N_EVEN) = low 16-KA bits of state.
        // State = (t << (16 - KA)) | n, t in [0, 1 << KA). Predecessor (odd p-1) had node = low (16-KA-1) bits of (state >> KA),
        // wait: state(p) = ((state(p-1) << KA) | v_p) & 0xFFFF => high (16-KA) bits of state(p) == low (16-KA) bits of state(p-1).
        // Since p-1 was odd, its node had (16 - KA - 1) bits = low (16-KA-1) bits of state(p-1); the extra 1 bit is bit (16-KA-1) of state(p-1)!
        // Equivalently: represent EVERY position's node as low (16 - KA - 1) bits of state (N_ODD states for all p!).
        // Wait: when p is even (consumes KA bits), state(p) has 16 bits = [prev_low_(16-KA) | v_p(KA)].
        // So node(p) = low (16 - KA) bits of state(p) (N_EVEN states) has predecessor node(p-1) = state(p) >> KA (high 16-KA bits of state(p)),
        // which fits in [0, N_EVEN)!Wait: at odd p-1, state(p-1) -> node(p-1) keeps low (16 - KA) bits if we ALSO keep N_EVEN at odd p!
        // YES! Keeping NN = N_EVEN = 1 << (16 - KA) at EVERY step works cleanly:
        //   At even p (d = KA):      state = (t << (16 - KA)) | n  (t in 0..(1<<KA)-1, n in 0..N_EVEN-1), pred = state >> KA (in 0..N_EVEN-1)!
        //   At odd  p (d = KA + 1):  state(p) = ((state(p-1) << (KA+1)) | v_p) & 0xFFFF.
        //     Low (16 - KA) bits of state(p) are n (in 0..N_EVEN-1), high KA bits are t (in 0..(1<<KA)-1).
        //     Predecessor state(p-1)'s low (16 - KA - 1) bits equal state(p) >> (KA + 1). Since node(p-1) has (16 - KA) bits,
        //     the top 1 bit of node(p-1) is free (b in {0, 1}): pred = (b << (16 - KA - 1)) | (state >> (KA + 1))!
        constexpr int NT = 1 << KA;
        for (int n = tid; n < N_EVEN; n += 512) {
          float best = INFINITY;
          int bt = 0;
          #pragma unroll
          for (int t = 0; t < NT; t++) {
            const uint32_t st = ((uint32_t)t << (16 - KA)) | (uint32_t)n;
            const float d = cb_val<F8>(st) - wp;
            const float c = fmaf(d, d, cur[st >> KA]);
            if (c < best) { best = c; bt = t; }
          }
          nxt[n] = best;
          if (write_bp) {
            uint32_t word = ((uint32_t)bt) << ((lane & 7) * 4);
            word |= __shfl_xor_sync(0xffffffffu, word, 1);
            word |= __shfl_xor_sync(0xffffffffu, word, 2);
            word |= __shfl_xor_sync(0xffffffffu, word, 4);
            if ((lane & 7) == 0) bp[(size_t)i * BP_WORDS + (n >> 3)] = word;
          }
        }
      } else {
        // Odd p (d = KA + 1): state = (t << (16 - KA)) | n, t in 0..(1<<KA)-1, plus free bit b in {0,1} for pred's MSB
        constexpr int NT = 1 << KA;
        for (int n = tid; n < N_EVEN; n += 512) {
          float best = INFINITY;
          int bt = 0;
          #pragma unroll
          for (int t = 0; t < NT; t++) {
            const uint32_t st = ((uint32_t)t << (16 - KA)) | (uint32_t)n;
            const float d = cb_val<F8>(st) - wp;
            const float d2 = d * d;
            const uint32_t lo_pred = st >> (KA + 1);
            const float c0 = cur[lo_pred] + d2;
            const float c1 = cur[lo_pred | N_ODD] + d2;
            if (c0 < best) { best = c0; bt = t; }
            if (c1 < best) { best = c1; bt = t | NT; }
          }
          nxt[n] = best;
          if (write_bp) {
            uint32_t word = ((uint32_t)bt) << ((lane & 7) * 4);
            word |= __shfl_xor_sync(0xffffffffu, word, 1);
            word |= __shfl_xor_sync(0xffffffffu, word, 2);
            word |= __shfl_xor_sync(0xffffffffu, word, 4);
            if ((lane & 7) == 0) bp[(size_t)i * BP_WORDS + (n >> 3)] = word;
          }
        }
      }
      __syncthreads();
      float* tmp = cur; cur = nxt; nxt = tmp;
    }
    if (pass == 0) {
      float bc = INFINITY;
      int bn = N_EVEN;
      for (int n = tid; n < N_EVEN; n += 512) {
        const float c = cur[n];
        if (c < bc || (c == bc && n < bn)) { bc = c; bn = n; }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_down_sync(0xffffffffu, bc, off);
        const int on = __shfl_down_sync(0xffffffffu, bn, off);
        if (oc < bc || (oc == bc && on < bn)) { bc = oc; bn = on; }
      }
      if (lane == 0) { sh_c[warp] = bc; sh_n[warp] = bn; }
      __syncthreads();
      if (warp == 0) {
        bc = (lane < 16) ? sh_c[lane] : INFINITY;
        bn = (lane < 16) ? sh_n[lane] : N_EVEN;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float oc = __shfl_down_sync(0xffffffffu, bc, off);
          const int on = __shfl_down_sync(0xffffffffu, bn, off);
          if (oc < bc || (oc == bc && on < bn)) { bc = oc; bn = on; }
        }
        if (lane == 0) {
          constexpr int NT = 1 << KA;
          int node = (bn < N_EVEN) ? bn : 0;
          for (int i = 255; i > 127; i--) {
            const int p = (128 + i) & 255;
            const uint32_t word = bp[(size_t)i * BP_WORDS + (node >> 3)];
            const int bt = (int)((word >> ((node & 7) * 4)) & 0xFu);
            const int t = bt & (NT - 1);
            const uint32_t st = ((uint32_t)t << (16 - KA)) | (uint32_t)node;
            node = (p & 1) ? (int)((st >> (KA + 1)) | ((bt >= NT) ? N_ODD : 0)) : (int)(st >> KA);
          }
          s_end = node;
        }
      }
    } else if (tid == 0) {
      constexpr int NT = 1 << KA;
      int node = s_end;
      for (int i = 255; i >= 0; i--) {
        const uint32_t word = bp[(size_t)i * BP_WORDS + (node >> 3)];
        const int bt = (int)((word >> ((node & 7) * 4)) & 0xFu);
        const int t = bt & (NT - 1);
        const uint32_t st = ((uint32_t)t << (16 - KA)) | (uint32_t)node;
        states[(size_t)tile * 256 + i] = (int)st;
        out_vals[(size_t)tile * 256 + i] = cb_val<F8>(st);
        node = (i & 1) ? (int)((st >> (KA + 1)) | ((bt >= NT) ? N_ODD : 0)) : (int)(st >> KA);
      }
    }
    __syncthreads();
  }
}

template <int KA, bool F8>
void launch_half(torch::Tensor targets, torch::Tensor states, torch::Tensor out_vals, torch::Tensor bp, torch::Tensor cost_g) {
  const int T = targets.size(0);
  viterbi_half_k<KA, F8><<<T, 512>>>(
      targets.data_ptr<float>(), states.data_ptr<int>(), out_vals.data_ptr<float>(),
      reinterpret_cast<uint32_t*>(bp.data_ptr<int32_t>()), cost_g.data_ptr<float>());
}

void viterbi(torch::Tensor targets, torch::Tensor states, torch::Tensor out_vals, torch::Tensor bp, torch::Tensor cost_g,
             int64_t bits, bool f8) {
  if (bits == 4) f8 ? launch<4, true>(targets, states, out_vals, bp, cost_g) : launch<4, false>(targets, states, out_vals, bp, cost_g);
  else if (bits == 3) f8 ? launch<3, true>(targets, states, out_vals, bp, cost_g) : launch<3, false>(targets, states, out_vals, bp, cost_g);
  else if (bits == 2) f8 ? launch<2, true>(targets, states, out_vals, bp, cost_g) : launch<2, false>(targets, states, out_vals, bp, cost_g);
  else if (bits == 25) f8 ? launch_half<2, true>(targets, states, out_vals, bp, cost_g) : launch_half<2, false>(targets, states, out_vals, bp, cost_g);
  else if (bits == 35) f8 ? launch_half<3, true>(targets, states, out_vals, bp, cost_g) : launch_half<3, false>(targets, states, out_vals, bp, cost_g);
  else TORCH_CHECK(false, "viterbi: bits must be 2, 25 (2.5), 3, 35 (3.5), or 4");
}

// codebook values of states [n] -> float (f8: rounded to e4m3)
__global__ void mcg_k(const int* __restrict__ s, float* __restrict__ v, int n, bool f8) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) v[i] = f8 ? cb_val<true>((uint32_t)s[i]) : cb_val<false>((uint32_t)s[i]);
}
void mcg(torch::Tensor s, torch::Tensor v, bool f8) {
  const int n = s.numel();
  mcg_k<<<(n + 255) / 256, 256>>>(s.data_ptr<int>(), v.data_ptr<float>(), n, f8);
}
"""
_CPP = ("void viterbi(torch::Tensor targets, torch::Tensor states, torch::Tensor out_vals, torch::Tensor bp, torch::Tensor cost_g, int64_t bits, bool f8);\n"
        "void mcg(torch::Tensor s, torch::Tensor v, bool f8);")


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline("exl3q_ext_v4", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["viterbi", "mcg"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _EXT


_ORDER_CACHE = {}
_SCRATCH_CACHE = {}


def tc_order(device):
    key = str(device)
    if key not in _ORDER_CACHE:
        p = torch.arange(256, device=device)
        L, j = p // 8, p % 8
        _ORDER_CACHE[key] = (2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1)) * 16 + (L // 4 + 8 * (j >> 2))
    return _ORDER_CACHE[key]


def exl3lib():
    """exllamav3's compiled extension: installed, or JIT-built from its sources (~/vquant/build_x3.py) in torch's
    extension cache"""
    try:
        import exllamav3_ext
    except ImportError:
        import sys
        from torch.utils.cpp_extension import _get_build_directory
        sys.path.insert(0, _get_build_directory("exllamav3_ext", False))
        import exllamav3_ext
    return exllamav3_ext


BACKEND = os.environ.get("EXL3_BACKEND", "ours")   # "ours": bit-packed fp32 viterbi_k (faster & cleaner on GB10); "exl3lib": exllamav3 fp16 encoder


def _bits_code(bits):
    """Normalize bitrate (2, 2.5, 3, 3.5, 4 or 25, 35) -> (code: int, bits_x2: int)."""
    if bits in (25, 35):
        return int(bits), (5 if bits == 25 else 7)
    bx2 = int(round(float(bits) * 2))
    assert bx2 in (4, 5, 6, 7, 8), f"unsupported bits={bits}"
    code = {4: 2, 5: 25, 6: 3, 7: 35, 8: 4}[bx2]
    return code, bx2


def trellis_quant(tiles, bits=BITS, f8=False, batch=256):
    """tiles [T, 16, 16] fp32 (row = k, col = n) -> (states [T, 256] int32 in code order, values [T, 16, 16]);
    bits: 2, 2.5, 3, 3.5, or 4 (or 25/35);
    f8: the codebook values rounded to e4m3 inside the search (our kernel only; exllamav3's encoder has no such mode)"""
    code, bx2 = _bits_code(bits)
    is_half = (bx2 & 1) == 1
    dev = tiles.device
    order = tc_order(dev)
    T = tiles.shape[0]
    tg = tiles.reshape(T, 256)[:, order].contiguous()
    if BACKEND == "exl3lib" and not f8 and not is_half:
        x3 = exl3lib()
        q = torch.zeros_like(tg)
        idx = torch.zeros_like(tg, dtype=torch.short)
        costs = torch.zeros((256, 2, 65536 >> code), dtype=torch.half, device=dev)
        edges = torch.zeros((256, 256, 65536 >> code), dtype=torch.short, device=dev)
        x3.quantize_tiles(tg, q, idx, costs, edges, code, True, False)
        states = idx.to(torch.int32) & 0xFFFF
        out = torch.empty_like(q)
        out[:, order] = q
        return states, out.reshape(T, 16, 16)
    e = ext()
    states = torch.empty((T, 256), dtype=torch.int32, device=dev)
    vals = torch.empty((T, 256), dtype=torch.float32, device=dev)
    ka = bx2 // 2
    nn = 65536 >> ka
    bp_shift = 4 if code == 2 else 3
    need_cost_g = (code == 2) or is_half
    b_eff = min(batch if (not need_cost_g) else min(batch, 96), T)
    ckey = (str(dev), code)
    sc = _SCRATCH_CACHE.get(ckey)
    if sc is None or sc[0].shape[0] < b_eff:
        bp = torch.empty((b_eff, 256, nn >> bp_shift), dtype=torch.int32, device=dev)
        cost_g = torch.empty((b_eff, 2, nn), dtype=torch.float32, device=dev) if need_cost_g else torch.empty(0, dtype=torch.float32, device=dev)
        _SCRATCH_CACHE[ckey] = (bp, cost_g)
    else:
        bp, cost_g = sc
    for s in range(0, T, b_eff):
        n = min(b_eff, T - s)
        e.viterbi(tg[s:s + n], states[s:s + n], vals[s:s + n], bp, cost_g, code, f8)
    out = torch.empty_like(vals)
    out[:, order] = vals
    return states, out.reshape(T, 16, 16)


def pack(states, bits=BITS):
    """states [T, 256] (ring-consistent) -> trellis words [T, 8 * bits_x2] int16 (spec 4.2 / 4.6 + half-bit mcg):
    keeps D(p) = floor(K) + (p & 1 if half else 0) low bits per state, MSB-first into uint16, pair-swapped."""
    _, bx2 = _bits_code(bits)
    T = states.shape[0]
    if T > 65536:   # in pieces
        return torch.cat([pack(states[i:i + 65536], bits) for i in range(0, T, 65536)])
    ka, is_half = bx2 // 2, (bx2 & 1) == 1
    nw = 8 * bx2
    if not is_half:
        v = (states & ((1 << ka) - 1)).to(torch.int64)                                  # [T, 256]
        sh = torch.arange(ka - 1, -1, -1, device=states.device)
        stream = ((v[..., None] >> sh) & 1).reshape(T, 128 * bx2)                       # MSB-first bits
    else:
        st = states.to(torch.int64)
        chunks = []
        for p in range(256):
            d = ka + (p & 1)
            sh = torch.arange(d - 1, -1, -1, device=states.device)
            chunks.append(((st[:, p:p + 1] >> sh) & 1))
        stream = torch.cat(chunks, dim=1)                                               # [T, 128 * bx2]
    words = (stream.reshape(T, nw, 16) << torch.arange(15, -1, -1, device=states.device)).sum(-1)
    words = words.reshape(T, -1, 2).flip(-1).reshape(T, nw)                             # swap the halves of each pair
    return words.to(torch.int32).to(torch.int16)


def hadamard(n, device):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def to_tiles(W):   # [K, N] -> [K/16 * N/16, 16, 16] (tile (kt, nt) at kt * NT + nt)
    K, N = W.shape
    return W.reshape(K // 16, 16, N // 16, 16).permute(0, 2, 1, 3).reshape(-1, 16, 16)


def from_tiles(T, K, N):
    return T.reshape(K // 16, N // 16, 16, 16).permute(0, 2, 1, 3).reshape(K, N)


def ldl_factor(C):
    """C (lower Cholesky factor, fp64 [K, K]) -> L = C diag16(C)^-1 with its 16x16 diagonal blocks zeroed (fp32): the
    block-LDL feedback of LDLQ. Block by block (the diagonal blocks' inverses), the same values as C @ inv(block_diag)
    at ~1 % of its cost"""
    K = C.shape[0]
    blk = C.reshape(K // 16, 16, K // 16, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)   # [K/16, 16, 16]
    L = torch.einsum("rbi,bij->rbj", C.reshape(K, K // 16, 16), torch.linalg.inv(blk)).reshape(K, K).float()
    for i in range(0, K, 16):
        L[i:i + 16, i:i + 16] = 0
    return L


def _post_ldlq_susv_refit(W_kn, Q_kn, u, v, hk, hn, H_reg=None, rounds=2, refit_su=True):
    """Alternating closed-form Hessian-optimal svh and suh refit (zero format change, +0 B).
    Each round solves exact per-output-column svh, then (if refit_su) diagonal-regularized input-row suh."""
    K, N = W_kn.shape
    M_base = (hk @ Q_kn.reshape(K // 128, 128, N)).reshape(K, N)
    M_base = (M_base.reshape(K, N // 128, 128) @ hn).reshape(K, N)
    u_cur = u.clone()
    v_cur = v.clone()
    for _ in range(max(1, rounds)):
        # 1. Closed-form optimal svh given u_cur (quantized to fp16 so svh absorbs fp16 rounding)
        u_h = u_cur.half().float()
        A = M_base * u_h[:, None] * v_cur[None, :]
        HA = (H_reg @ A.double()).float() if H_reg is not None else A
        num = (HA * W_kn).sum(0)
        den = (HA * A).sum(0)
        alpha = torch.where(den > 1e-12, num / den, torch.ones_like(den)).clamp(0.5, 2.0)
        v_cur = v_cur * alpha
        if not refit_su:
            break
        # 2. Closed-form input-row scale update for suh given v_cur
        v_h = v_cur.half().float()
        B = M_base * v_h[None, :]                                # [K, N]
        if H_reg is not None:
            # Solve ((B B^T) o H_reg) u_new = rowsum(B o (H_reg W)) in fp64
            BB = (B.double() @ B.double().T)
            A_sys = BB * H_reg
            diag_reg = 1e-4 * A_sys.diagonal().abs().mean().clamp(min=1e-12)
            A_sys = A_sys + diag_reg * torch.eye(K, device=W_kn.device, dtype=torch.float64)
            rhs = (B.double() * (H_reg @ W_kn.double())).sum(1)
            try:
                u_sol = torch.linalg.solve(A_sys, rhs).float()
                ratio = torch.where(u_cur.abs() > 1e-8, u_sol / u_cur, torch.ones_like(u_cur)).clamp(0.5, 2.0)
                u_cur = u_cur * ratio
            except RuntimeError:
                pass
        else:
            num_u = (B * W_kn).sum(1)
            den_u = (B * B).sum(1)
            u_sol = torch.where(den_u > 1e-12, num_u / den_u, u_cur)
            ratio = torch.where(u_cur.abs() > 1e-8, u_sol / u_cur, torch.ones_like(u_cur)).clamp(0.5, 2.0)
            u_cur = u_cur * ratio
    Wh = M_base * u_cur.half().float()[:, None] * v_cur.half().float()[None, :]
    return u_cur, v_cur, Wh


def quantize(W, H=None, seed=0, sigma_reg=0.025, scaled_hessian=True, bits=BITS, f8=False, su=None, block_in=False,
             post_ldlq_sv=True):
    """W [N_out, K_in] fp32 (cuda). Returns (tensors dict, W_hat [N_out, K_in] fp32).
    bits: 2..4 (K); f8: E4M3-rounded codebook values inside the search (prefill on FP8 tensor cores reads the same
    weights); su: input-side signs [K] (+-1) to use instead of the seeded ones (one vector shared by all experts of a
    layer); block_in: input scales constant over each 128-channel Hadamard block (they commute with the block
    Hadamard, so the rotation itself can be shared by every expert reading that input);
    post_ldlq_sv: closed-form Hessian-optimal per-output-channel sv rescaling after LDLQ (folded into svh)."""
    dev = W.device
    g_ = torch.Generator(device="cpu").manual_seed(seed)
    W = W.T.contiguous().float()                                  # [K, N]
    K, N = W.shape
    su_ = (torch.randint(0, 2, (K,), generator=g_) * 2 - 1).float().to(dev)
    sv = (torch.randint(0, 2, (N,), generator=g_) * 2 - 1).float().to(dev)
    su = su_ if su is None else su.float().to(dev)
    hk, hn = hadamard(128, dev), hadamard(128, dev)
    # incoherence processing and scales (spec 6.5)
    sig = W.pow(2).mean(0).sqrt()
    sig = torch.where(sig == 0, torch.full_like(sig, 0.1), sig)
    v = sv * sig / sig.mean()
    Wr = W / v
    Wr = (Wr.reshape(K, N // 128, 128) @ hn).reshape(K, N)
    rho = Wr.pow(2).mean(1).sqrt()
    rho = torch.where(rho == 0, torch.full_like(rho, 0.1), rho)
    if block_in:
        rho = rho.reshape(K // 128, 128).pow(2).mean(1, keepdim=True).sqrt().expand(K // 128, 128).reshape(K)
    u = su * rho / (-CB_SCALE)
    Wr = Wr / u[:, None]
    Wr = (hk @ Wr.reshape(K // 128, 128, N)).reshape(K, N)
    # global scale (golden section on sampled tiles, direct quantization)
    tk, tn = K // 16, N // 16
    idx = torch.tensor([((i % tk) * tn + (i + w) % tn) for i in range(max(tk, tn)) for w in range(3)], device=dev)
    sample = to_tiles(Wr)[idx]

    def err(g):
        _, q = trellis_quant(sample * g, bits, f8)
        return float(((q / g - sample) ** 2).mean())
    a, b = 0.1, 1.9
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = err(c), err(d)
    while b - a > 0.01:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = err(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = err(d)
    g = (a + b) / 2
    Wr = Wr * g
    u = u / g
    # LDLQ with the rotated Hessian (spec 6.4, 6.7)
    H_reg = None
    if H is not None:
        H_reg = H.double().to(dev)
        H_reg = H_reg + sigma_reg * H_reg.diagonal().mean() * torch.eye(K, device=dev, dtype=H_reg.dtype)
        s = (u if scaled_hessian else su).double()
        hk64 = hk.double()
        Hr = H_reg * s[:, None] * s[None, :]
        Hr = (hk64 @ Hr.reshape(K // 128, 128, K)).reshape(K, K)            # P_K from the left (blockwise)
        Hr = (Hr.reshape(K, K // 128, 128) @ hk64).reshape(K, K)            # and the right (symmetric P)
        Hr = (Hr + Hr.T) / 2
        for it in range(10):
            try:
                C = torch.linalg.cholesky(Hr)
                break
            except RuntimeError:
                Hr = Hr + 2 * sigma_reg * Hr.diagonal().mean() * torch.eye(K, device=dev, dtype=Hr.dtype)
        L = ldl_factor(C)
    Q = torch.empty_like(Wr)
    states = torch.empty((K // 16, N // 16, 256), dtype=torch.int32, device=dev)
    target = Wr.clone()
    for i in range(K - 16, -1, -16):   # 16-row blocks, last to first; feedback into the earlier rows
        st, q = trellis_quant(to_tiles(target[i:i + 16]), bits, f8)
        Q[i:i + 16] = from_tiles(q, 16, N)
        states[i // 16] = st.reshape(N // 16, 256)
        if H_reg is not None and i > 0:
            E = Wr[i:i + 16] - Q[i:i + 16]
            target[:i] += L[i:i + 16, :i].T @ E
    _, bx2 = _bits_code(bits)
    tr = pack(states.reshape(-1, 256), bits).reshape(K // 16, N // 16, 8 * bx2)
    # reconstruction: W = diag(u) P_K Q P_N diag(v) (+ optional alternating closed-form su/sv refit)
    if post_ldlq_sv:
        u, v, Wh = _post_ldlq_susv_refit(W, Q, u, v, hk, hn, H_reg, rounds=2, refit_su=not block_in)
    else:
        Wh = (hk @ Q.reshape(K // 128, 128, N)).reshape(K, N) * u[:, None]
        Wh = (Wh.reshape(K, N // 128, 128) @ hn).reshape(K, N) * v[None, :]
    tensors = {"trellis": tr.cpu(), "suh": u.half().cpu(), "svh": v.half().cpu(), "mcg": torch.zeros(1, dtype=torch.int32)}
    return tensors, Wh.T.contiguous()


def quantize_many(Ws, Hs, seeds, bits=BITS, sus=None, block_in=False, sigma_reg=0.025, post_ldlq_sv=True):
    """quantize() for B matrices of one shape at once, the same result per matrix (scaled Hessian, exl3lib or our
    encoder): the per-matrix preprocessing runs in a loop, the golden-section scale search and the LDLQ row blocks
    run the tile encoder on all B matrices' tiles together (B x the tiles per call: small calls leave the GPU idle).
    Ws: B x [N_out, K_in] fp32 cuda; Hs: B x [K, K] (or one tensor for all); seeds: B ints; sus: B x [K] or None.
    Returns a list of (tensors, W_hat) as quantize()."""
    dev = Ws[0].device
    B = len(Ws)
    K, N = Ws[0].shape[1], Ws[0].shape[0]
    hk, hn = hadamard(128, dev), hadamard(128, dev)
    Wrs, us, vs = [], [], []
    for b in range(B):
        g_ = torch.Generator(device="cpu").manual_seed(seeds[b])
        W = Ws[b].T.contiguous().float()
        su_ = (torch.randint(0, 2, (K,), generator=g_) * 2 - 1).float().to(dev)
        sv = (torch.randint(0, 2, (N,), generator=g_) * 2 - 1).float().to(dev)
        su = su_ if sus is None or sus[b] is None else sus[b].float().to(dev)
        sig = W.pow(2).mean(0).sqrt()
        sig = torch.where(sig == 0, torch.full_like(sig, 0.1), sig)
        v = sv * sig / sig.mean()
        Wr = W / v
        Wr = (Wr.reshape(K, N // 128, 128) @ hn).reshape(K, N)
        rho = Wr.pow(2).mean(1).sqrt()
        rho = torch.where(rho == 0, torch.full_like(rho, 0.1), rho)
        if block_in:
            rho = rho.reshape(K // 128, 128).pow(2).mean(1, keepdim=True).sqrt().expand(K // 128, 128).reshape(K)
        u = su * rho / (-CB_SCALE)
        Wr = Wr / u[:, None]
        Wr = (hk @ Wr.reshape(K // 128, 128, N)).reshape(K, N)
        Wrs.append(Wr); us.append(u); vs.append(v)
    # golden section per matrix, all matrices' samples in one encoder call per step (the step count is the same for all)
    tk, tn = K // 16, N // 16
    idx = torch.tensor([((i % tk) * tn + (i + w) % tn) for i in range(max(tk, tn)) for w in range(3)], device=dev)
    samples = torch.stack([to_tiles(Wr)[idx] for Wr in Wrs])          # [B, S, 16, 16]
    S = samples.shape[1]

    def errs(gs):   # gs [B] -> [B]
        g = torch.tensor(gs, device=dev, dtype=torch.float32)[:, None, None, None]
        _, q = trellis_quant((samples * g).reshape(B * S, 16, 16), bits)
        return ((q.reshape(B, S, 16, 16) / g - samples) ** 2).mean((1, 2, 3)).tolist()
    gr = (math.sqrt(5) - 1) / 2
    a, bb = [0.1] * B, [1.9] * B
    c = [bb[i] - gr * (bb[i] - a[i]) for i in range(B)]
    d = [a[i] + gr * (bb[i] - a[i]) for i in range(B)]
    fc, fd = errs(c), errs(d)
    while bb[0] - a[0] > 0.01:   # every bracket shrinks by gr per step
        lo = [fc[i] < fd[i] for i in range(B)]
        for i in range(B):
            if lo[i]:
                bb[i], d[i], fd[i] = d[i], c[i], fc[i]
                c[i] = bb[i] - gr * (bb[i] - a[i])
            else:
                a[i], c[i], fc[i] = c[i], d[i], fd[i]
                d[i] = a[i] + gr * (bb[i] - a[i])
        f = errs([c[i] if lo[i] else d[i] for i in range(B)])
        for i in range(B):
            if lo[i]: fc[i] = f[i]
            else: fd[i] = f[i]
    for i in range(B):
        g = (a[i] + bb[i]) / 2
        Wrs[i] = Wrs[i] * g
        us[i] = us[i] / g
    # LDLQ factors per matrix
    Ls = torch.empty((B, K, K), device=dev, dtype=torch.float32)
    for b in range(B):
        H = (Hs[b] if isinstance(Hs, (list, tuple)) else Hs).double().to(dev)
        H = H + sigma_reg * H.diagonal().mean() * torch.eye(K, device=dev, dtype=H.dtype)
        s = us[b].double()
        hk64 = hk.double()
        Hr = H * s[:, None] * s[None, :]
        Hr = (hk64 @ Hr.reshape(K // 128, 128, K)).reshape(K, K)
        Hr = (Hr.reshape(K, K // 128, 128) @ hk64).reshape(K, K)
        Hr = (Hr + Hr.T) / 2
        for it in range(10):
            try:
                C = torch.linalg.cholesky(Hr)
                break
            except RuntimeError:
                Hr = Hr + 2 * sigma_reg * Hr.diagonal().mean() * torch.eye(K, device=dev, dtype=Hr.dtype)
        Ls[b] = ldl_factor(C)
        del H, Hr, C
    Wr = torch.stack(Wrs)                                                # [B, K, N]
    Q = torch.empty_like(Wr)
    states = torch.empty((B, K // 16, N // 16, 256), dtype=torch.int32, device=dev)
    target = Wr.clone()
    for i in range(K - 16, -1, -16):
        st, q = trellis_quant(target[:, i:i + 16].reshape(B, 1, 16, N // 16, 16).permute(0, 1, 3, 2, 4)
                              .reshape(B * (N // 16), 16, 16), bits)
        Q[:, i:i + 16] = q.reshape(B, N // 16, 16, 16).permute(0, 2, 1, 3).reshape(B, 16, N)
        states[:, i // 16] = st.reshape(B, N // 16, 256)
        if i > 0:
            E = Wr[:, i:i + 16] - Q[:, i:i + 16]
            target[:, :i] += torch.bmm(Ls[:, i:i + 16, :i].transpose(1, 2), E)
    out = []
    shared_H = None
    if post_ldlq_sv and not isinstance(Hs, (list, tuple)):
        shared_H = Hs.double().to(dev)
        shared_H = shared_H + sigma_reg * shared_H.diagonal().mean() * torch.eye(K, device=dev, dtype=shared_H.dtype)
    _, bx2 = _bits_code(bits)
    for b in range(B):
        tr = pack(states[b].reshape(-1, 256), bits).reshape(K // 16, N // 16, 8 * bx2)
        if post_ldlq_sv:
            if shared_H is not None:
                H_reg = shared_H
            else:
                H_reg = Hs[b].double().to(dev)
                H_reg = H_reg + sigma_reg * H_reg.diagonal().mean() * torch.eye(K, device=dev, dtype=H_reg.dtype)
            us[b], vs[b], Wh = _post_ldlq_susv_refit(Ws[b].T.contiguous().float(), Q[b], us[b], vs[b], hk, hn, H_reg,
                                                     rounds=2, refit_su=not block_in)
        else:
            Wh = (hk @ Q[b].reshape(K // 128, 128, N)).reshape(K, N) * us[b][:, None]
            Wh = (Wh.reshape(K, N // 128, 128) @ hn).reshape(K, N) * vs[b][None, :]
        tensors = {"trellis": tr.cpu(), "suh": us[b].half().cpu(), "svh": vs[b].half().cpu(), "mcg": torch.zeros(1, dtype=torch.int32)}
        out.append((tensors, Wh.T.contiguous()))
    return out
