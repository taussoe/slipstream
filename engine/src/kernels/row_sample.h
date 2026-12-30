#pragma once
// Per-row sampling parameters (rows of different requests in one batched step); temp <= 0: greedy.
// Plain header: shared by host code (runtime) and the sampling kernels (ops.cuh).
namespace ve::ops {

struct RowSample {
  float temp; int top_k; float top_p; float min_p; unsigned long long seed;
};

}  // namespace ve::ops
