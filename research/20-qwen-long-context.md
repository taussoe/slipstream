# 20 — Qwen3.8-Flash-Next: context window from the model, not 32k (2026-10-16)

A verification run from Glyph failed: the prompt was 32,778 tokens, Qwen's window 32,768. The limit came from our own
port (`Qwen4Exp::MAX_POS = 32768`, `models.json` max_context 32768), not from the model (config.json
`max_position_embeddings` 262,144) or from memory. Goal: the window is set automatically to the model's maximum,
lowered only as far as the memory for the configured slots on the chosen placement requires. GLM already does this
with `VE_MAX_POS` + KV pool, and it is not changed.

## What assumes <= 32k today

1. `qsa_sparse.cuh` `idx_topk`: exact radix top-512, each of 1024 threads holds 8 block keys in registers
   (`TOPK_MAX_BLOCKS` 8192 blocks of 4 = 32,768 positions). At 262k it is 65,536 blocks.
   `launch_qsa_indexer` rejects `blk_ld > 8192`.
2. `qsa_prefill.cuh` `union_lists`: shared-memory bitmap `bm[4][32768/32]` = 16 KB. At 262k it would take 128 KB,
   more than GB10 gives one block (99 KB).
3. `qwen4exp.h` `MAX_POS` (compile time): KV cache, kblk, `idx_scores_` and the four `VE_CHECK`s. `fill_ctl(...,
   2 * MAX_POS)` is only a sentinel ("nothing pending"), and `32768.f` in `qwen4exp.cu:241` is the f16 packing's
   scaling (2^e, so max|w| <= 32768), not context. Both are independent of the window.
4. `vserve.py` reads the window from `VE_MAX_POS` (default 32768), and the router reports `max_model_len` from the
   stored/default configuration, not from the running server.

Positions up to 262,144 are exact in fp32 (< 2^24), so RoPE and MRoPE are unchanged. The same holds for the token
lists (at most 2051 tokens per row) and the attention kernels (size_t offsets).

## The kernels

**idx_topk.** The register path is kept unchanged for rows with nb <= 8192 (bit-identical to today). Rows with
nb > 8192 run the same algorithm, where thread t owns a contiguous piece of C = ceil(nb / 1024) blocks, and the keys
are re-read from the scores buffer in each pass instead of from registers (3 radix passes + 2 prefix sums = 5 reads
of the row's 256 KB, from L2). Same selection and same tie rule (lowest index first): the stable sort (score
descending, index ascending), emitted in ascending order. The choice is made per row inside the kernel, so one CUDA
graph covers both paths.

**union_lists.** The bitmap goes in windows of 32,768 positions (still 16 KB smem). For each window each of the 4
lists finds its sub-range by binary search (the lists are ascending), sets bits, and the window is counted as today.
The result is the same ascending union and the same 4-bit masks. It depends only on the lists, so determinism across
chunk sizes is unchanged. At <= 32k there is one window, i.e. the same work as today.

## Memory and automatic window

Per token and slot (13 QSA layers incl. the MTP layer, K+V f16, 2 KV heads of 256; kblk 128 f16 per 4 tokens):

| | KV | kblk | total | 32k/slot | 262k/slot |
|---|---|---|---|---|---|
| TP1 | 26,624 B | 832 B | 27,456 B | 0.90 GB | 7.20 GB |
| TP2 (per rank, 1 KV head) | 13,312 B | 832 B | 14,144 B | 0.46 GB | 3.71 GB |

Plus 64 B per position for `idx_scores_` (shared, 17 MB at 262k).

The pad slot (padding rows in batched decode, positions < 32) gets a full slot today. The KV layout becomes
layer-major `[layer][slot][pos]`, with the pad slot as a tail of 32 positions per layer. That saves a whole slot
(7.2 GB on TP1 at 262k).

The engine (Qwen4Exp) computes the window at the end of the constructor, after all other allocations (weights,
scratch, vision tower):

```
budget  = min(arena cap - arena reserved,  MemAvailable now - VE_MEM_RESERVE_GB (default 4))
max_pos = min(VE_MAX_POS (requested; default = native), native, floor_512(budget / (slots * B_tok + 64)))
TP2: min over both ranks (like GLM's KV pool).  max_pos < 4096 -> error with a clear message.
```

`models.json` max_context becomes 262,144 (the requested value), and the engine lowers it itself. The engine logs
`[qwen4exp] context: native 262144, budget X GB for N slots -> max_pos M`. vserve asks the engine for the actual
window (new `ve_max_pos()` in the C API; GLM answers with its `VE_MAX_POS`, so GLM's behaviour is unchanged). The
router reports the running server's `max_model_len` and remembers the last measured value per placement, so Glyph
sees the right number, also before the next load.

### Expected numbers (from the measurements 2026-10-09/16; re-measured in testing)

- **TP2** (4 slots): today 100.6 GB per node, of which 2.3 GB KV (5 slots of 32k). At 262k: 4 × 3.71 = 14.8 GB, so
  ~113 GB per node of 124 idle. **262,144 fits.** Qwen's arena_gb (110) goes up to 118, and the router's mem_gb for
  TP2 from 104 to 115 (estimate, to be measured).
- **TP1** (chip alone, when chap has the video model; 4 slots): non-KV ~91 GB. 262k × 4 slots = 28.8 GB → ~120 GB.
  It fits in memory, but displaces most of the PLE n-gram table (28.8 GB), which on TP1 lives in page cache, so PLE
  lookups go to NVMe. Already today TP1 + PLE take 124 GB. **Decided (2026-10-16):** the TP1 placement runs with
  2 slots (14.4 GB KV, 262k, ~18 GB left for page cache), set as `env` on the placement in router.json; mem_gb 106
  (estimate, to be measured).

Long term: a shared KV pool (like GLM's), so the window is not multiplied by the number of slots. Not part of this
change.

## Tests (TDD)

1. `test_qsa_sparse`: MAX_POS as an argument (32k as today and 262,144). New cases at 40k, 100k and 262k-1 (R 1, 8,
   64), as today against the double reference (iqn, kblk, scores, token list exact against stable top-k, output).
   Tie test with many equal scores at 100k and 262k. Runs first against the old kernel (must fail: rejected shape),
   then the new one.
2. `test_attn_tc`: `union_lists` exact against a CPU union (std::set + masks) with lists spread up to 262k, and the
   grouped tensor-core attention against the row path at positions > 32k.
3. End-to-end (requires GLM to be stopped): `regress.sh` (invariance, spec == serial) + needle-in-a-haystack at
   ~40k, ~120k and ~250k via vserve on TP2 and TP1, plus Glyph's failing 32,778-token prompt.

## Results (2026-10-16)

Kernel tests on chap (GLM loaded, at most 1.9 GB used):

- `test_qsa_sparse` (32k as before and `--max-pos 262144`): all cases pass, also 32765 (above nb = 8192), 40001,
  100002, 99999 × 64 rows and 262136 × 8 (the last row sees every position). The token list is exact against a
  stable top-k of the GPU's own scores, and there are 0 deviating blocks against the double reference. Tie tests at
  20k, 100k and 262k are exact.
- `test_qsa_union` (new): the union is exact against a CPU union in all groups up to position 262142 (padding, empty
  lists). Grouped attention against the fp32 split kernels gives relative error ≤ 4.1e-4.
- Times per layer (µs, CUDA graph). The register path is unchanged: A/B against the old kernel, run back to back,
  gives 8.7–8.9 µs for both at 30k.

  | pos | R | idx_score | idx_topk | all 6 |
  |---|---|---|---|---|
  | 30000 | 1 | 11.0 | 8.7 | 37.4 |
  | 100000 | 1 | 27.6 | 20.4 | 65.8 |
  | 262000 | 1 | 66.0 | 82.5 | 187 |
  | 262000 | 8 | 114 | 83.9 | 464 |

  The first version of the long path (keys in contiguous pieces in all passes) took 172 µs at 262k. With radix
  passes over keys read with a stride (coalesced) and one counting pass fewer it takes 82.5 µs. It is now bound by
  one CTA doing the whole row. A version with several CTAs per row is a possible follow-up. idx_score (66 µs) is
  bandwidth-bound (reads 17 MB of kblk per layer).

End-to-end (2026-10-16, from a separate build on port 18199; the router and `~/slipstream` unchanged, GLM stopped by
the router after idling):

| | slots | window | used per node | needle 40k / 120k / 250k (depth 0.5 and 0.05) | prefill |
|---|---|---|---|---|---|
| TP2 | 4 | 262,144 (both ranks) | chip 113.3 GB, chap 111.5 GB | 6/6 correct | 3,370 / 3,160 / 2,760 tok/s |
| TP1 (chip) | 2 | 262,144 | 104.2 GB | 6/6 correct | 1,950 / 1,950 / 1,780 tok/s |

`/v1/models` shows `max_model_len` 262144 in both. `regress.sh` passes (invariance across chunks, spec == serial,
fast prefill 4096 vs 512). A 43k prompt in fast prefill gives bit-identical logits with chunks of 4096 and 512, so
the union windows are deterministic.

Bug found along the way: the follower (`vrun`) used a fixed arena cap of 110 GB and ignored `VE_ARENA_GB`. It now
reads the variable (like `grun`), and Qwen's `base_env` sets it. The KV block is one allocation, so the arena's chunk
rounding cannot break the cap after the size computation. The arena still wastes ~10 GB in abandoned chunks
(reserved 111.7 vs used 101.5 GB on TP2), which is a possible follow-up.
