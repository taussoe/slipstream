#pragma once
#include <cstdint>

namespace ve {

// Device-side view of one FP4 matrix in the fragment-native tile layout (engine/tools/vpack.py).
struct Fp4Matrix {
  const uint8_t* w = nullptr;  // N*K/2 bytes, tile order
  const uint8_t* s = nullptr;  // N*K/16 bytes, tile order
  float scale2 = 1.f;
  int n = 0, k = 0;
};

// One MXFP8 matrix (checkpoint codes e4m3 + e8m0 scale per 32 k) in mma.m16n8k32 A-fragment tiles
// (engine/tools/convert_qwen4exp.py mx8, kernels/fp8_gemm.cuh). n == 0: absent.
struct Mx8Matrix {
  const uint8_t* w = nullptr;   // [n/16][k/32] tiles of 512 B
  const uint8_t* s = nullptr;   // [n/16][k/32] tiles of 16 B
  int n = 0, k = 0;
};

}  // namespace ve
