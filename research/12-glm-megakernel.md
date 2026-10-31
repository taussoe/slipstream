# GLM-5.3 decode megakernel — design (2026-10-05)

Goal: a faster serial decode step at equal precision. A serial decode step today is ~896 kernels
(27.8 ms critical path, R = 1, two Sparks); the bandwidth floor of its weight bytes (~5.2 GB / rank / token at
~240 GB/s) is ~21.7 ms. The gap is per-kernel ramp/tail, small latency-bound kernels (mHC, router, KDA prep, MLA
attention, 90 all-reduces) and DRAM idling while they run.

## Shape

One persistent kernel (`VE_MEGA=1`; the kernel path stays as the fallback and the reference) walks a static op list
built once per R (all per-step values — positions, lazy-commit state, routing — already live in device memory because
the steps are CUDA graphs). Between dependent ops: a grid barrier (sense-reversing, all blocks resident: grid =
SMs x occupancy, cooperative launch). Independent consecutive ops share a phase (no barrier).

Every existing kernel becomes a `__device__` body taking a virtual block index; its `__global__` wrapper calls the same
body, so both paths run identical code and must produce bit-identical outputs (the main correctness test). Bodies:
- see the block size they were written for (128 or 256 threads); the megakernel block is 256 threads and runs two
  128-thread virtual blocks side by side (named barriers per half instead of `__syncthreads`);
- take shared memory from one dynamic buffer sized to the largest op;
- keep `pdl_wait`/`pdl_trigger` as no-ops inside the megakernel.

## Milestones

1. Infrastructure: op list, dispatch, grid barrier, shared memory, half-block barriers; embed + one dense GEMM op,
   bit-identical.
2. Every op of the R = 1 step (mHC pre/post-mix with the all-reduce post/finish, KDA, MLA + indexer, router + MoE,
   final norm + lm_head) -> bit-identical serial decode; first speed measurement.
3. Overlap: blocks without work in latency-bound ops prefetch the next GEMMs' weights into L2 (dense weights are known
   statically; expert weights once routing is done).
4. R <= 8 verify windows, then the MTP step.

## Risks

- Register pressure: the megakernel's registers are the max over all bodies (FP4 GEMV prefetch buffers) -> occupancy.
- Earlier evidence for Qwen: local fusions and L2 prefetch gave <= 3%. The gain estimate is uncertain until
  milestone 2 is measured; measure after every milestone.

## Milestone 1 result (2026-10-05, chap, R = 1, FP4 dense GEMV chains, bit-identical outputs)

| chain | CUDA graph + PDL (today) | megakernel, barrier only | megakernel + L2 prefetch of the next op before the barrier |
|---|---|---|---|
| 300 x 4096x4096 (9.4 MB) | 207 GB/s | 211 GB/s | **232 GB/s (+12%)** |
| 600 x 1024x4096 (2.4 MB) | 182 GB/s | 175 GB/s | **198 GB/s (+9%)** |

A plain barrier loses PDL's overlap of kernel tails; prefetching the next op's weights (independent of the current
op's output) into L2 before waiting recovers and beats it. In the real step the latency-bound ops between GEMMs
(~6 ms) are where DRAM idles today -- the prefetch has more to hide there.

## Milestone 2 result (2026-10-06, TP2 R = 1, kda_o=fp4, 128 tokens greedy)

The whole decode step runs as one persistent kernel (1074 ops) and produces tokens identical to the kernel path
(TP1 4 layers and TP2). Speed: **29.6 tok/s vs 36.6 tok/s** for the kernel path, so the megakernel is still slower.

Bugs found on the way:
- `kda_lazy_commit_body` read the builtin `blockIdx.y`, so the virtual block index never reached it (wrong
  output).
- `sync128` used a register barrier id. That made ptxas reserve all 16 named barriers, which allowed **one block per
  SM** both in the megakernel and in the kernel path's 128-thread kernels.

Profile (`VE_MEGA_PROF`, phase time = slowest block, per step):

| phase | megakernel | kernel path (nsys, VE_PDL=0) |
|---|---|---|
| dense FP4 (170) | 46-50 us, 222 GB/s | 44-50 us |
| MoE gate_up (45) | 190 us | 184 us |
| MoE down (45) | 112-118 us | 88 us |
| KDA commit (34) | 38 us | 18 us |
| hc_post + all-reduce (90) | 35-47 us | 21 us (including the wait) |
| grid barriers | 2.1 ms / step | (kernel boundaries + PDL) |

Measured, not the bottleneck:
- **Pinned receive-slot reads:** 2.4 us (tests/test_sysmem.cu).
- **All-reduce latency:** publish to peer data seen is 24.5 / 17.9 us (leader / follower). That is ~21 us one-way
  plus ~3 us of skew, and the kernel path pays it too.
- **L1 carveout:** costs nothing for the kernel path.
- **Look-ahead L2 prefetch of the next tile:** no gain.
- **L2 prefetch during the all-reduce wait (kernel path):** no gain.

Why the ceiling is low:
- GEMVs run only ~6% faster from warm L2 than from DRAM (bench_l2: 221 vs 208 GB/s).
- The latency-bound ops lose occupancy in the megakernel. The combined kernel needs 255 registers, so it runs one
  block per SM. Capped at 2 blocks per SM (128 registers, no spills), the GEMVs got slower, 25.5 tok/s even with
  noinline bodies.

To beat the kernel path, the megakernel must make every latency-bound op as fast as its standalone kernel and also
cost fewer barriers than PDL's kernel boundaries. Upside estimate: <= 5% (consistent with Qwen).
