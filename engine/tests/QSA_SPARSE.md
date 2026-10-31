# QSA sparse attention (indexer + top-512 blocks), `src/kernels/qsa_sparse.cuh`

Our own design, derived from research/08 §3.6/§4 and the numpy reference `engine/ref/qwen4exp.py` `qsa()`.
Test: `build/test_qsa_sparse` (`--quick` skips the slowest CPU case).

## What it computes
For each of R rows (1..64, consecutive positions `pos[r]`, device array):
1. `idx_prep`: the indexer queries `iq_h = RoPE(RMSNorm(iq_h)·(1+q_layernorm), p)` (4 heads × 128) and the raw key, stored in a ring.
2. `idx_pool`: every row with `(p+1) % 4 == 0` completes block `b = (p+1)/4 - 1`. It computes `kb = RoPE(RMSNorm(mean_fp32(raw[4b..4b+3]))·(1+k_layernorm), 4b)` and stores it in `kblk[b]` as f16.
3. `idx_score`: `score_b = Σ_h relu(iq_h·kb) / √128` in fp32, for every complete block `b < nb = (p+1)/4`.
4. `idx_topk`: when nb ≤ 512, the list is `0..p` (exactly dense). Otherwise it keeps the top 512 blocks (ties go to the lower block id), emits their 4 tokens each in ascending order, then the tail `4nb..p`.
5. `attn_sparse_part` + `attn_sparse_combine`: attention over the list (24 q heads, 2 kv heads with `kv = h/12`, scale 1/16, fp32 softmax), then `· sigmoid(gate)`, written as f16 `[R][6144]`.

## Memory
| buffer | layout | size |
|---|---|---|
| raw-key ring (per layer) | fp32 `[128][128]`, slot `p % 128` | 64 KB fixed |
| pooled keys (per layer) | f16 `[MAX_POS/4][128]` | **64 B / token / layer** (2 MB at 32K) |
| KV cache (existing) | f16 `[MAX_POS][2][256]` × 2 | 2 KB / token / layer |
| iqn | fp32 `[R][4][128]` | 2 KB / row |
| scores | fp32 `[R][blk_ld]`, blk_ld = 8192 | 32 KB / row |
| token list | int `tok_cnt[R]`, `tok_idx[R][tok_ld ≥ 2051]` | 8 KB / row |
| attention partials | fp32 `[R][33][24][258]` | 817 KB / row |

The workspaces can be shared by all 12 QSA layers. A rejected speculative row needs no rollback: the ring slot, the
pooled key and the KV entry are keyed by position. A block completed by a rejected row lies at or beyond the
next call's `pos0`, so no row reads it before a later row completes it again.

## Selection algorithm (`idx_topk`, one 1024-thread CTA per row)
- Each score becomes an order-preserving uint32 key, with +0 and −0 mapped to the same key. Thread t holds keys `[8t, 8t+8)` in registers, so nb ≤ 8192 (MAX_POS ≤ 32768). Longer contexts would need more keys per thread or a multi-CTA select.
- An exact radix select runs 3 passes with 11/11/10-bit digits. Each pass:
  - each thread counts runs of equal digits in its 8 keys, and the warp folds the leader's bin into one atomic on a 2048-bin smem histogram;
  - a block-parallel suffix scan then finds the digit. The result is the exact key T of the 512th largest score and the number of ties at T still needed.
- Two block prefix sums finish the job. The first ranks the ties so that only the lowest block ids among them are kept. The second gives each thread its output slot. The result equals a stable sort (score desc, index asc) and is deterministic.
- Cost per row: O(nb) register work plus about 15 barriers. Measured 8–9 µs at nb = 2000…7500, dominated by barrier and scan latency. CTAs of 256 or 512 threads were measured slower.

## Scoring (`idx_score`)
- One CTA per 64 blocks. The keys are staged in smem as fp32 with padded quarter rows, so float4 reads are conflict-free.
- A lane is (block parity, head, quarter). It keeps 32 query dims of 2 rows in registers, so each key float4 serves 2 rows.
- Each score takes 2 shuffles for the dot, then relu, then 2 shuffles for the head sum.
- The kblk read (n·64 B) is shared by all rows of a call.
- The whole kernel exits while every row is dense.

## Attention (`attn_sparse_part`, grid (R, 33, 2), 64 tokens per CTA)
- The token count and token ids are loaded together. The 64 V rows go to smem with cp.async, while each warp loads its 8 K rows into registers.
- QK uses q in smem plus a butterfly reduce-scatter: 27 shuffles per 2 tokens × 12 heads.
- PV: thread = (2 dims, 6 heads), with float4 reads of the probabilities.
- Partials (o, m, l) are merged by `attn_sparse_combine`, which also applies the gate.
- R = 1 is DRAM-bound: ~4.2 MB in 12.6 µs.
- R > 1 is bound by per-CTA FP32 compute and latency. The next step would be mma.sync for QK/PV, with f16 K/V and hi/lo-split q/P to keep fp32 accuracy.

## Test results (random inputs, CPU double reference)
- The caches are built by R = 64 prefill calls. Before each case, every pooled key and ring slot the call must produce itself is poisoned.
- (a) Dense-equivalent rows (pos 1001–1065): token list = `0..p` exactly. Output max |err| vs double ≤ 4.4e-4, and vs the existing `q4::attn_decode` ≤ 4.9e-4 (f16 output; fp32 order differences only).
- (b) Long context (5000, 30000) and the 2051 boundary (rows 2045..2052):
  - iqn error ≤ 6e-7;
  - pooled keys within 1 f16 ulp;
  - scores rel. err ≤ 1.2e-4;
  - selected block ids identical to the pure double reference in every row (0 differences);
  - token lists identical to a stable top-k of the GPU's own scores (exact);
  - output max |err| ≤ 3.1e-4.
- (c) R = 1, 8 and 64 all pass, including blocks completed by earlier rows of the same call.
- (d) Top-k with heavy ties is exact: 8 score levels, all ±0, few winners, and periodic values.

## Timings (GB10, µs per launch inside a CUDA graph, GPU idle)
| pos | R | idx_prep | idx_pool | idx_score | idx_topk | attn_part | attn_comb | all 6 |
|---|---|---|---|---|---|---|---|---|
| 2000 | 1 | 1.3 | 0.8 | 1.2 | 1.1 | 12.6 | 2.7 | 19.5 |
| 2000 | 8 | 1.3 | 1.6 | 1.2 | 1.2 | 66.5 | 4.8 | 77.5 |
| 8000 | 1 | 1.4 | 0.8 | 4.9 | 8.2 | 14.7 | 2.9 | 31.5 |
| 8000 | 8 | 1.4 | 1.5 | 7.9 | 9.1 | 79.4 | 5.0 | 106.4 |
| 30000 | 1 | 1.4 | 0.8 | 11.4 | 8.8 | 12.8 | 2.9 | 37.6 |
| 30000 | 8 | 1.4 | 1.6 | 21.0 | 9.2 | 187.9 | 6.0 | 233.2 |

For reference, the existing dense `q4::attn_decode` takes 108 µs (R=1) and 188 µs (R=8) at pos 2000. The test's R = 8 rows use
independent random queries, so their selections are disjoint (≈34 MB of K/V). Real consecutive rows overlap and hit L2.
