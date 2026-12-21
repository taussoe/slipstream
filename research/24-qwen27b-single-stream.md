# Single-stream decode speed for Qwen3.8-27B: lossless levers (design, 2026-11-11)

Status: **design, awaiting the user's approval. Nothing here is built yet.**

Scope (user, 2026-11-11): the levers that need no new hardware and cost no quality. Output must stay identical to
serial decoding (greedy, and seeded sampling through coupled / keyed drafts: drafted == serial). Out of scope: 3-bit
weights (quality), more Sparks (hardware). Model: Qwen3.8-27B (`Qwen35`, research/22), TP2 on chip + chap.

## 1. Where the time goes

Single-stream speed is `tok/s = tokens per round / round time`. A round is one verify step of `1 + d` rows plus the
drafting that produced the `d` drafts.

Known (research/22 §8; 2 Sparks; 400 tokens; NVFP4 W4A16 decode):

| | structured | prose | code | json |
|---|---|---|---|---|
| C1 greedy, MTP drafts, tok/s | 119.1 | 70.5 | 93.1 | 102.6 |
| serial (no drafts), tok/s | 26 | | | |

- The serial step is ~38 ms. Weights are ~15 GB, so ~7.5 GB per rank at ~230 GB/s is ~33 ms: decode is at the
  bandwidth limit, and the only lossless way up is more accepted tokens per round, or less time per round spent
  outside the verify step.
- At T = 0.7, 6 seeds × 300 tokens: code 383 steps, chat 426-452 steps, i.e. 4.0-4.7 tokens per round. Code at
  93 tok/s therefore spends ~50 ms per round: ~40 ms verify (estimate) and ~10 ms of MTP chain (one MTP step per
  draft, each a separate command with a host sync; prior `mtp_step_ms` 2.5 ms).
- What the engine already has: an MTP chain of up to `max_r() - 1` drafts with a confidence stop and a cost model,
  prompt-lookup drafts, copy extension (off: measured no gain), coupled draws.
- Hard limits today: `Qwen35::MAX_R = 8` rows per sequence per step. A single-sequence step of 9-16 rows takes the
  prefill path (`pad_rows` → 64 rows, committed in full), so it cannot verify. Copy rounds therefore stop at 8 tokens.

## 2. Phase 0: measurements (tools only, no engine change)

These numbers decide the phase order below. They need both Sparks idle (router not holding 27B, no video job on
chap).

1. `q35run` prints the `GenStats` time split (main / catch-up / chain ms, `r_ms[R]` per window size, chain steps),
   as `grun` does. This is a print in the tool, not in the engine.
2. Verify cost per window size: R = 1..8 single sequence; 12 and 16 rows as two segments of 6 / 8 on two slots
   (same GEMM rows; a single segment of more than 8 rows would overflow the per-slot GDN token buffers).
3. Fixed prompt set: the sparkDash four (structured, prose, code, json) plus two copy-heavy prompts: a full-file
   rewrite with a few changes, and an agent-style edit whose `old_string` quotes a file from the context. Each
   greedy and at T = 0.7 with seeds 1-3 (single sampled runs are noise, research/22).
4. Per run: rounds by draft source (MTP / lookup), how often a lookup round hit the 8-row cap, mean MTP step time.

## 3. Phase 1: DFlash2 block drafter for Qwen3.8-27B (the main lever)

**Weights.** `z-lab/Qwen3.8-27B-DFlash2` (a mirror of `incoai/Qwen3.8-27B-DFlash2`), 3.85 GB BF16, 1.92 B params.
Both repos are tagged **apache-2.0** (metadata only, no LICENSE file). The GLM drafter from the same publisher is
CC BY-NC-ND 4.0, so the user must decide how to treat this one (§8).

**Architecture** (config.json + safetensors header, read 2026-11-11): the same design as GLM's DFlash2
(research/14), with the same tensor names: 5 non-causal sliding-window layers (window 2048), hidden 5120, 32 query /
8 KV heads × 128 (o_proj [5120, 4096]: H × HD ≠ D, unlike GLM), MLP 17408, two-tap dynamic convs (kernel
projection [1280, 5120] = 2 × 2 × 320 groups of 16), block 8 (7 drafts), mask token 248070, taps after target layers
[5, 19, 33, 47, 61] → fc [5120, 25600] + hidden_norm, selector rank 256 / top-16 with two [248320, 256] codebooks,
RoPE theta 1e7, RMSNorm eps 1e-6. No lm_head or embedding of its own: it uses the target's.

**Published acceptance** (the card's own numbers, one H200, T = 1.0 top-p 0.95 top-k 20, 7 drafts per step; their
MTP baseline is a fixed 7-draft chain): mean 4.80 vs MTP 4.28 tokens per verify (+12 %); per task GSM8K 5.46 / 5.02,
MATH-500 5.28 / 4.72, HumanEval 4.39 / 3.91, MBPP 4.79 / 3.99, MT-Bench 4.10 / 3.74. Speed at concurrency 1:
+27-41 % over that MTP. Our MTP chain is confidence-gated, so our baseline is stronger than theirs. No greedy numbers
are published.

**Expected here** (estimate, to be replaced by Phase 0/1 numbers): one block ≈ 0.92 GB of NVFP4 layers + the
target's NVFP4 lm_head for 7 rows (0.7 GB) ≈ 0.8 GB per rank ≈ 3.5-4 ms, against ~10 ms of MTP chain today. Plus
~10 % more tokens per round: **+15-35 %** on code / structured, less on prose.

**Work:**

1. `Dflash2` becomes model-agnostic: D, F, H × HD, mask id, tap layers, conv groups, RoPE theta, eps and vocab from
   the drafter's config.json, instead of GLM's constants. GLM keeps loading exactly as now; regress.sh proves it.
2. lm_head for candidates: the target's NVFP4 head (`Qwen35::lm_head_`, vocab split like the GLM TP2 path),
   instead of the GLM path's BF16 head from the HF snapshot (no BF16 Qwen snapshot is kept on the Sparks).
3. `Qwen35`: capture the residual rows after layers 5, 19, 33, 47, 61 (dense model: the residual itself, no stream
   mean) in prefill chunks and verify steps; `block_draft` / `block_absorb` / `block_verify` (fused, as in GLM);
   `has_block_drafter()`; the drafter's context ring in prefix-cache snapshots (`ctx_copy`, ~21 MB per rank).
4. Router: a `VE_DFLASH` snapshot path for the 27B entry. Whether it is default or opt-in is the user's decision (§8).
5. The generator's `g.dflash` path is already model-agnostic (copy rounds, truncation by expected tokens per ms,
   fused verify). No change expected beyond measured `step_ms`.

**Tests:** one block against a CPU torch reference built from research/14 §3 with the Qwen dims; `q35run --check`
drafted == serial at T = 0 and 0.7 on 1 and 2 Sparks; regress.sh ALL PASS (GLM's DFlash2 unchanged); acceptance
length and tok/s on the Phase 0 set against MTP, same seeds.

**Gate:** ≥ +10 % C1 tok/s on code and structured, and prose not slower. Otherwise MTP stays the default and
Phase 3 runs instead.

## 4. Phase 2: 16-row verify windows for copy rounds

Copy rounds (lookup drafts from the prompt or history) are accepted almost in full, so the 8-row cap binds there.
Rewriting a file or quoting context gives ≤ 8 tokens per ~40 ms round today; 16 rows could give ~15 per round
(estimate: up to ~1.7-1.9× on such rounds, nothing elsewhere).

Work in `Qwen35`:
- `MAX_R` 8 → 16. Per-slot GDN token buffers double (~32 MB per slot per rank).
- `dec_rows` / `pad_dec` / `pad_rows`: single-sequence steps of 9-16 rows take the decode / verify path (graphs per
  row count, or padded to 12 / 16 with padding rows as batched decode already does), never the prefill path.
- Check the attention decode and GDN prep kernels for any per-segment limit of 8 rows. The lazy-commit GDN kernel
  already tiles 16 tokens.
- MTP catch-up over up to 16 accepted rows (today `pad_rows` sends more than 8 rows to the 64-row path).
- `max_r()` → 16; the planner's `step_ms[9..16]` measured at start-up (the current values are extrapolated from the
  MoE model and far too steep for a dense model).
- Batched decode stays at ≤ 32 rows in total.

**Tests:** drafted == serial (greedy, T = 0.7, 1 and 2 Sparks), accept / accept_multi checks at 16, regress.sh.
**Gate:** copy-heavy prompts faster, Phase 0's normal set not slower.

## 5. Phase 3 (only if MTP stays the default): cheaper MTP drafting

With DFlash2 as default, MTP drafting is not used and this phase is dropped.

- **Balanced draft vocabulary head.** The MTP step reads the full lm_head (~0.34 GB per rank), the largest part of
  each draft step. GLM's version (`VE_DRAFT_VOCAB`, 2026-10-05) was no win for two reasons this design fixes:
  - The frequent ids sat in rank 0's vocab slice, so only 25 % was saved. Here each rank gets half of the chosen rows,
    whichever slice they come from, copied bit-for-bit from the TP1 weight set's NVFP4 lm_head on chip.
  - The frequency table was built from code and docs and missed 6-14 % of prose tokens. Here it is built from model
    replies (the 27B's own outputs in bench/results/parallel_writers plus the self-generated corpora), with a
    coverage gate of ≥ 99.5 % on held-out replies.
- **Fused chain.** If Phase 0 shows more than ~0.5 ms host overhead per chain step: one command runs the whole chain
  on the device with the confidence stop (no host sync per draft).

Expected: +5-12 %. Exactness: drafts from a subset can only be missing, never wrong in the output.

## 6. Phase 4 (gate only): tree verification

DFlash2 already computes 16 candidates per draft row, so alternative branches cost no extra drafting. The value is
measured first: at the first rejected row of each round, how often the target's pick is the drafter's candidate 2-4
(an extra field in `VE_DF_DUMP`). A separate design follows only if a simulated tree of ≤ 16 rows gives ≥ +15 % tokens
per round.

What it would take (kept short, for the size estimate):
- a parent index per row in the step input; GDN conv taps follow the parent chain;
- GDN commits the pending rows once, then one scan per path from the committed state (~75 MB extra state read per
  rank per extra path, ~0.3 ms); the pending table points to the accepted path's rows (GdnToken tables hold
  pointers, so nothing is copied);
- attention: tree rows write K/V to a per-slot scratch of 16 rows and attend to the cache plus their ancestors; the
  accepted path's K/V (16 layers × ≤ 16 rows) is copied to its positions at accept;
- the drafter absorbs the accepted path.

## 7. Expected result and order

| | today | after Phase 1 (+2) (estimate) |
|---|---|---|
| structured | 119 | ~140-160 |
| code | 93 | ~110-125 |
| prose | 70 | ~75-90 |
| copy-heavy rounds | ≤ 8 tokens per round | ≤ 15 tokens per round |

This is below the "100-130 prose" range given in chat earlier the same day; the earlier figure assumed a stronger
drafter gain on prose than the card shows.

Order: Phase 0 → 1 → 2 → (3 if Phase 1 fails its gate) → 4's measurement. Builds in `build-q35dev` on both nodes;
production `build-q35` is untouched until the user approves a deploy. Benchmarks with fixed seeds, never while a
converter or a video job runs.

## 8. Decisions for the user

1. Approve Phases 0-2 (and 3 as the fallback).
2. DFlash2 for the 27B: the weights are tagged Apache-2.0 (incoai and z-lab), but neither repo has a LICENSE file, and
   the same publisher's GLM drafter is non-commercial. Options: treat it as Apache-2.0 and make it the default if it
   passes its gate, or keep it opt-in like GLM's until the licence is confirmed with the publisher.
