# 21 — DeepSeek-V4.1-Flash in Slipstream: specification and build plan

Status: started 2026-10-17. Goal: run DeepSeek-V4.1-Flash (and a refreshed snapshot, e.g. "v4.1-flash-1017", if it
ships with the same architecture) on 2× DGX Spark, TP2, as fast as possible at equal quality.

**Sources.** The official reference `deepseek-ai/DeepSeek-V4.1-Flash` (MIT, rev `314113f8`): `inference/model.py`,
`kernel.py`, `engram.py`, `convert.py`, `inference/config.json`, the tech report, and the safetensors headers. The
reference is vendored in `engine/ref/dsv41/` (tilelang kernels replaced by `kernel_torch.py`). Facts below cite
model.py unless marked.

## 1. Model

| | |
|---|---|
| layers | 40 backbone + 3 DSpark (`mtp.0-2`) |
| hidden D | 5120, vocab 129,280 (BOS 0, EOS 1, pad 2, image 129264) |
| params | 552B backbone + 196B Engram tables; 16B active per decode token |
| norms | RMSNorm, eps 1e-20 (`norm_eps`); fp32 math |
| residual | mHC, 4 streams (`hc_mult`), Sinkhorn 20 iterations, `hc_eps` 1e-6 |
| attention | MQA over a 512-dim latent, K = V, 64 heads, RoPE on the last 64 dims, attention sink per head |
| KV | sliding window 128 (all layers) + compressed KV (layers 2-39) chosen by an indexer (top-512) |
| MoE | 384 routed (top-6) + 1 shared, inter 2304, sqrt(softplus) router, route scale 1.5, SwiGLU clamp 10 |
| Engram | layers 1 and 14: hashed 2/3/4-gram tables, 24 rows of 256 per token, gated add into the streams |
| context | 1M (`original_seq_len` 65536 × YaRN factor 16) |

### 1.1 mHC (Block.forward, hc_mixes, kernel hc_split_sinkhorn)

The stream is `x [S, 4, D]` (bf16 between blocks). Per sublayer (attention, then FFN):
- `mixes = (flatten(x) · fn^T) · rsqrt(mean(flatten(x)²) + norm_eps)`, fn `[24, 4D]` fp32.
- `pre = sigmoid(mixes[0:4]·scale0 + base) + hc_eps`; `post = 2·sigmoid(mixes[4:8]·scale1 + base)`;
  `comb = softmax_row(mixes[8:24]·scale2 + base) + hc_eps`, column-normalised, then 19 × (row, column)
  normalisation (each `/ (sum + hc_eps)`).
- **Lag:** the collapse of a sublayer's input uses the pre coefficients computed one sublayer earlier: attention of
  block i uses the FFN `pre` of block i-1 (block 0: one-hot on stream 0), the FFN uses the attention `pre` of the same
  block (computed from the block's input). post / comb are the sublayer's own.
- write: `out[k] = post[k]·y + Σ_j comb[j, k]·x[j]`.
- final: `hc_pre(h, last ffn pre)` → `norm` → `head` (fp32 head, no hc_head, no stream mean).

### 1.2 Attention (Attention.forward)

- `qr = q_norm(wq_a x)` [1280]; `q = wq_b qr` → 64 × 512; RoPE (interleaved pairs) on q[..., 448:512].
- window KV: `kv = kv_norm(wkv x)` [512], RoPE on the tail, then fp8 quant-dequant (e4m3, UE8M0 scale per 32).
- compressed KV (compress ratio r > 0; r = 2 for layers 2-19, 1 for 20-39): only KV-source layers (2, 8, 14, 20)
  run a Compressor; the layers after a source read its cache.
  - r = 1: `norm(wkv x)` (bf16 projection).
  - r = 2: fp32 `wkv x` and `wgate x` per token; each group of 2 tokens: `Σ kv · softmax_over_group(gate)` per channel;
    an incomplete group waits in `kv_state / score_state`.
  - then RoPE at the group's first position (compress_rope_theta 160000 + YaRN), FP4 e2m1 quant-dequant with E4M3
    scales per 16.
- indexer (index sources 2, 8, 14, 20, 24, 28, 32, 36; the others reuse the source's choice):
  - `q = wq_b(qr)` → 32 heads × 128, RoPE on the last 64, FP4 quant-dequant (UE8M0 per 32);
  - keys (owned by KV sources): `k_norm(wk(latent before RoPE))`, RoPE, FP4 quant-dequant;
  - `score_t = Σ_h relu(q_h · k_t) · w_h`, `w = weights_proj(x) · 128^-0.5 · 32^-0.5`;
  - layer 20 (candidate source): block max over 8 positions, top-2048 blocks, the newest block always kept; layers
    24-36 mask their scores to those blocks;
  - top-512 positions, sorted ascending; invisible ones -1.
- `o = sparse_attn(q, [window ∪ compressed], sink)`: scale 512^-0.5; softmax denominator + exp(sink_h).
- inverse RoPE on o[..., 448:512]; fp8 quant-dequant of o (per 32); `wo_a` block-diagonal (8 groups, 4096 → 1024 each,
  bf16 after dequant), `wo_b` 8192 → 5120.
- RoPE tables: layers with r > 0 use theta 160000 + YaRN (factor 16, orig 65536, β 32 / 1) for window, compressed and
  indexer alike; layers 0-1 and DSpark theta 10000, no YaRN.

### 1.3 MoE (Gate, Expert, MoE)

- scores = sqrt(softplus(x · Wg^T)) (fp32); experts = top-6 of scores + bias (`bias_vl` for image tokens); weights =
  the unbiased scores of those, normalised (+1e-20), × 1.5.
- Expert: `up = clamp(w3 x, ±10)`, `gate = min(w1 x, 10)`, `h = silu(gate)·up·weight`, `y = w2 h`. The routing weight is
  applied before w2. The shared expert has the same clamps and no weight; it is added after the routed sum.
- weights: FP8 activations (UE8M0 per 32) into FP8 (32×32 UE8M0 blocks) or MXFP4 (per 32) weights.

### 1.4 Engram (engram.py, Engram)

- token map: every token decoded alone, normalised (NFKC, NFD, strip accents, lowercase, whitespace runs → " ",
  " " kept via a sentinel, strip); identical strings share an id → 99,092 ids (asserted).
- per position: compressed ids of the token and the 3 before it (pad id where the sequence or an image span is
  passed); rolling XOR of `id · multiplier[layer][lookback]` (odd int64 multipliers from `default_rng(10007·layer)`);
  after lookback i (i = 1..3) the value mod each of 8 primes (distinct, the first primes above 16M in order) plus the
  prime ranges' offsets → 24 row ids per layer.
- rows: FP8 [384M, 256] with UE8M0 per 32 (shards 47 / 48, 101.5 GB per layer).
- `kv = wkv(rows [24·256 = 6144])` → 4 keys (one per stream) + 1 value (5120 each);
  `gate_k = sigmoid(signed_sqrt(Σ h_k · q_w k_w · key_k · rstd(h_k) rstd(key_k) / √5120))`, `h_k += gate_k · value`.

### 1.5 DSpark drafter (DSparkBlock; later)

3 blocks of SWA-only attention + MoE (128 experts, top-3), input `main_norm(main_proj(cat(stream means at the inputs
of layers 37, 38, 39)))`, a block of 5 (last token + 4 noise tokens), Markov head (rank 256) bias per drafted token,
confidence head.

## 2. Weights and memory (TP2)

| part | source | per rank |
|---|---|---|
| routed experts | our EXL3 (mcg) quantization from the original MXFP4, K2-K4 mix, 3.04 bpw (§5, 2026-10-18 / 19) | ~97.3 GiB |
| dense (attention, shared, compressor, indexer, Engram wkv) | original FP8 → MXFP8 (lossless) | ~4 GiB |
| embed / head | bf16, vocab halves | ~1.3 GiB |
| vision (later) | bf16 | 0.8 GiB |
| Engram tables | NVMe, rows on demand (each rank its half of the rows) | 0 |
| KV | ~890 B/token (window rings are per slot, ~2.7 MB) | small |

The 128 GB Spark leaves ~10-15 GiB for KV, workspaces and the OS: fits, tightly. FP8 dense costs ~4 GB of reads per
token (vs ~1.6 GB for 3-bit experts), so dense weights will need a ~4-5 bit format for speed (later).

## 3. Reference (engine/ref/dsv41_ref.py)

CPU, on the Mac, while the Sparks serve: blocks are built on the meta device and materialised one at a time;
non-expert tensors from the original checkpoint (`tools/dsv41_fetch.py`, 10.7 GiB in `~/dsv41/orig`), routed experts
decoded per used expert from the EXL3 expert tree on chip (one ssh pipe), Engram rows read one by one from the original
shards on chip. Dumps the stream after every block and the logits. ~1 min per layer for short prompts (expert reads
over Wi-Fi dominate).

## 4. Build plan

1. **Reference** (done: runs; verify end-to-end ppl / top-1 on real text).
2. **Converter** `tools/convert_dsv41.py`: original FP8 dense → MXFP8 (per-row UE8M0, lossless), TP2 splits (heads,
   wo_a groups, wo_b rows, shared-expert inter, vocab), EXL3 expert overlay; Engram tables split by rows
   (chip rows [0, N/2), chap [N/2, N)).
3. **Kernels new to Slipstream:** mHC at D = 5120 with the lag; sqrtsoftplus router; sparse
   attention with sink over (window ring ∪ selected compressed rows); compressor (r = 1 / 2) with FP4/E4M3 KV;
   indexer with FP4-simulated q/k, reuse and candidate blocks; Engram hash (host) + row fetch + gated add.
4. **Model `models/dsv41.cu`:** eager R-row steps (prefill and decode share the path at first), TP2. Check every
   block against the reference dumps (h_L<i>.pt), then logits.
5. **Server:** chat template / encoding (DSML tool calls, numeric reasoning effort), router entry.
6. **Speed:** CUDA graphs, batched decode, dense in ~4-5 bits, prefill kernels, DSpark drafts.

## 5. Status

**2026-10-17**
- Reference: `ref/dsv41_ref.py` + `ref/dsv41/` (vendored model.py, torch kernels). EXL3 decode in torch matches
  `tools/exl3_ref.py` bit for bit (K2-K4, all three codebooks).
- `tools/dsv41_fetch.py`: the 10.7 GiB of non-expert tensors on the Mac (`~/dsv41/orig`) and on chip.
- `tools/convert_dsv41.py --part dense | experts | engram`: dense 5.7 GiB per rank (made on the Mac: embed / head
  need ~3 GB of RAM, too much beside the router), experts overlay per rank (on chip, 3 GB memory cap), Engram
  rows per rank.
- Engine: `kernels/dsv41_ops.cuh`, `models/dsv41.{h,cu}` (first version: eager, one sequence, any R),
  `tools/dsrun.cpp` (teacher-forced runner), `tests/ds_tp2_run.sh`, `ref/dsv41_compare.py` (per-block stream error,
  logits KL). Builds; first GPU run needs the router stopped (~100 GB per rank).
- First GPU run (TP2, router stopped): MoE was wrong (7-54 % rel err) because `gemm_groups4` computes `NT/16` n-tiles
  per block and the gate/up grid left 8 of 72 uncomputed; fixed with 8 n-tiles per block. Then teacher-forced on the
  reference's two prompts: top-1 agreement 100 %, code KL 0.00035, stream error per block 0.4-2 %.
- Decode (R = 1 steps) first differed from prefill: rank 1's Engram rows for layers 1 and 14 shared one pinned
  staging buffer, so layer 14's host fill overwrote layer 1's rows before their async copy ran. One buffer per Engram
  layer; decode now equals prefill exactly.
- Server: `capi` opens `deepseek_v41` dirs as Dsv41 (one slot, `VE_PF_ROWS`, `VE_MAX_POS`, overlay from `VE_EXL3`);
  `dsrun` is the TP2 follower (ctl.sh picks it from the index); DSML tool calls in `toolcalls.py`; vserve's prompts
  match DeepSeek's five `encoding/` test vectors; `reasoning_effort` turns thinking on; EOS from `tokenizer_config`
  (no `generation_config.json`). Checked through vserve: Danish chat, thinking (17·23 = 391), code, a tool call.
- Speed of this first version: ~13 tok/s decode (decode runs the prefill kernels, eager, no graphs).
- **DeepSeek-V4.1-Flash-1017** (released 2026-10-17): same config, code and tokenizer; new weights (experts and
  Engram tables included). Needs its own expert quantization.

**2026-10-18 / 19: our 1017 experts**
- `tools/dsv41_quant.py`: EXL3 (mcg) routed experts of 1017 from the original MXFP4, calibrated on 1017's own MoE
  inputs (`dsrun` VE_CALIB_DUMP over `tools/dsv41_calib_ids.py`'s corpus + chat sequences). p1 (gate / up K3, down K4,
  errors on held-out rows), measured width ratios (gate K3/K4 4.00, K2/K4 18.1; up 3.95 / 17.3; down 3.86 / 15.5),
  usage (routing share over 5 domains), allocation to a 3.0 bpw storage target, p2 (only the matrices whose width
  moves), slice (per-rank halves), `convert_dsv41.py --part experts` (reads the halves). Final mix 3.04 bpw (alloc
  `--fixed`: one lambda for all layers while later layers were still in p1), 97.3 GiB per rank. Experts gu2/d2 18 %,
  gu2/d3 13 %, gu3/d3 19 %, gu3/d4 26 %, gu4/d4 23 %.
- Allocation lesson: GLM's objective (layer error = sum |err| / sum |ref|) fails on DeepSeek. A few massive-activation
  experts (energy per token up to 10^6 x the layer median) dominate it and starve the rest. Per-expert relative error x
  usage, with those experts forced to K4, works; p2's measured errors match the predictions (down 0.98-1.03, gate / up
  0.92-1.03; layer 0's gate / up K2 18 % worse).
- A third GPU (an RTX 3090 box, `tools/dsv41_quant_steal.sh`: claims a layer on its Spark, streams shard + dump, runs
  p2, copies back) did 24 of the 40 p2 layers at ~3x a Spark.
- Quality against the CPU reference with 1017's ORIGINAL MXFP4 experts (`ref/dsv41_ref.py --orig-experts` on chap
  from the HF snapshot, ~25 min for 5 x 1024 tokens; 2 corpus, 2 chats, 1 code, none in the Hessians): KL 0.007-0.041,
  top-1 90-98 %, perplexity within 0.5 % of the reference's on every sequence. In the router since 2026-10-19 02:40.

**2026-10-19: decode speed (one stream first)**
- Decode kernels for steps of <= 16 rows (`DEC_R`): MXFP8 through `fp8::gemm_dec` (passes of <= 8 rows), routed MoE
  through `exl3::gemv` over the rows' expert union (`ds::pairs_slots` -> glm5.cu's slot layout), bf16 GEMV for all
  rows at once. 14 -> 18 tok/s (dsrun --rows 1, 256 tokens).
- `hc_mix` read the 2 MB fp32 `fn` with one block per row: 137 us x 80 per token. Split over 40 K-blocks (parts summed
  in `hc_coef`, whose Sinkhorn now runs on 16 lanes): 10 us. 18 -> 23 tok/s.
- CUDA graphs per R (positions read on the device: `step_scalars`, upper-bound grids whose surplus blocks return,
  `ring_write`, `keep_pending`, `one_hot_pre`; Engram rows staged on the host before the launch): 26 tok/s; the GPU is
  busy the whole step (38.5 ms of kernels: MXFP8 dense 17, experts 9, bf16 GEMV 4, all-reduce 2, small kernels ~6).
  The window ring holds RING = 144 positions (rejected draft rows overwrite only positions no later window needs).
- Numerical sensitivity: the new `hc_mix` / `hc_coef` match the old ones to 1e-7 on the real tensors, yet a few rows
  diverge completely (sequence 3 rows 11-12: KL 19 against the old engine). fp64 mixes agree with the new kernels,
  so it is the model, not a bug: a 1e-7 change in the mHC coefficients flips a routing decision and the row's stream
  goes its own way. Perplexity is unchanged or better (1.987 / 6.660 / 2.080 / 1.801 / 9.925 vs the reference's
  1.986 / 6.649 / 2.091 / 1.809 / 10.148). KL against the reference has a floor from such rows.
- An MXFP8 head (W8A8) saved nothing measurable (runs vary +-5 %) and cost KL 0.0012: the head stays bf16.
- Dense projections in EXL3 for decode (in progress): `dsrun` VE_CALIB_DENSE dumps their inputs (20k tokens: one
  corpus sequence + 2 chats per domain), `tools/dsv41_dense_quant.py` quantizes wq_a, wkv, wq_b, the indexer's wq_b,
  wo_a (per group), wo_b (per rank's K half) and the shared w1 / w3 / w2 at K4 with their own Hessians (output error
  on the calibration rows ~1e-4 - 1.7e-3, 46 s per layer), `convert_dsv41.py --part dense_x3` makes the per-rank
  overlay (VE_DS_DX3). Decode runs them through the slot GEMV (`had_in_dense` / `had_out_dense`; wo_a's 4 groups as 4
  slots) and the shared expert as slot 0 of the decode MoE; prefill keeps MXFP8 (GLM's 8-bit prefill / 4-bit decode).
- DSpark (the checkpoint's block drafter, 3 mtp stages, 5-token blocks, Markov bias + confidence head) behind the
  Generator's block-drafter API (`block_draft` / `block_absorb` / `block_verify`); its 3 x 128 experts at K4 from
  MXFP4 (`tools/dsv41_mtp_quant.py`). Greedy output equals plain decoding on every test (dsrun VE_DS_SPEC).
- Engram row reads were the biggest single loss: 24 (decode) to 6144 (256-row prefill) random 264 B preads per step
  into 50 GB row files that cannot sit in the page cache beside the arena, one after the other (~100 us each on the
  NVMe). A pool of 15 reader threads + POSIX_FADV_RANDOM: decode 23.7 -> 27.4 tok/s, a 6-row verify step 85 -> 69 ms,
  prefill 120 -> 312 tok/s (bit-identical).
- Decode sparse attention split over the entries (`sa_part` / `sa_combine`: each KV row loaded once for 8 heads, MQA):
  87 -> 12 us per layer at R = 1.
- `hc_coef` + `hc_collapse_norm` fused (the collapse uses the previous sub-block's pre, independent of this coef; 640
  threads, 16 B loads): 13.4 + 4.5 -> 6.3 us. `hc_post` + the next `hc_mix` fused (`hc_post_mix`): fewer launches but
  no faster (it reads the 2 MB fp32 fn either way; fn is F32 in the checkpoint, bf16 would be lossy).
- Dense EXL3 GEMV split over K (gridDim.z, a template flag so the MoE instantiations stay as they were): wkv 34 -> 9 us,
  wq_a 35 -> 18 us. MoE down with 2 n-tiles per block (all bit widths faster), 3-bit tiles through 16 B loads into
  shared memory (`WL`; 3-bit tiles are 96 B, so 32-bit loads straddle 128 B lines): a read-only kernel with the
  GEMV's access pattern reaches exactly the GEMV's 190-198 GB/s (decode is free; the pattern is the limit), 16 B loads
  of the same bytes 218-232, a flat read 240-258. Applied to gate / up at R >= 4 only (the extra registers cost the
  2- / 4-bit experts occupancy at R = 1). L2::256B prefetch hints and the column-group layout gave nothing.
- EXL3 4-bit output head (`tools/dsv41_head_quant.py`, Hessian of the head's input from `VE_CALIB_ONLY=hd`, on the
  RTX 3090: 80 s): 2.9 -> 0.8 ms. Always the drafter's head (VE_DS_HEAD3; acceptance unchanged), the target's only in
  the fast profile (VE_DS_HEAD3_MAIN=1: KL +5 %). The drafter's Markov head likewise (calibrated on the Markov
  embedding table it reads). Restricting the Markov chain to each row's top-64 logits failed (acceptance 1.82 -> 1.47:
  the bias reorders far beyond the logit leaders).
- Now (dsrun, 3 x 400 tokens): plain 32.0 tok/s (R = 1 step ~28 ms GPU + ~2.5 ms gaps), 6-row verify ~60 ms, draft +
  verify bookkeeping 5.3 ms per round. Decode bench (prompts structured / prose / code / json; C1 one stream, C4
  four) C1 (reps 3), fast: structured 103.9 / prose 49.0 / code 64.7 / json 72.1; balanced 88.6 / 40.4 / 56.7 / 62.1
  (morning: fast 55.4 / 32.8 / 51.7 / 52.9). Quality against the reference unchanged (5 x 1024 decode: KL
  0.009-0.046, ppl within noise).
- Later on 2026-10-19: `pairs_slots` a thread per pair (block scan for the first-seen order; 22 -> ~2 us at R = 6,
  bit-identical); one shared-memory buffer for all of `exl3::gemv`'s bit-width branches (each branch's static
  reduction buffer added up and cost occupancy; with it the 3-bit wide loads never lose, so gate / up uses them at
  every R): plain 32.0 -> 33.4 tok/s. CUDA graphs with programmatic edges (`pdl_edges`: after capture, kernel ->
  kernel edges into our ds:: / exl3:: kernels, which all call pdl_wait() first, become launch-completion edges;
  1478 of 1714): the 6-row verify ~2 ms faster, plain unchanged. The attention output path fused (`dsv41_x3.cuh`:
  sa_combine straight into wo_a's input transform; wo_a's output transform + regrouping + wo_b's input transform in
  one kernel): bit-identical, 4 launches per layer fewer, no measurable gain (with programmatic edges the launch count
  no longer costs much). Sampled requests (temperature > 0) draft too (the unfused path): 52.3 tok/s either way.
  Server checks: chat, thinking, a tool call, an 11,919-token prompt (~450 tok/s prefill), sampling.
  Decode bench C1 fast (reps 3): structured 110.0 / prose 49.3 / code 68.6 / json 68.6.
- Where the R = 1 step goes: it reads ~3.7 GB per rank (~17.6 ms at 210 GB/s); the rest of the ~28 ms is ~1900
  small kernels per step and the gaps between them -> kernel fusion next.
- 2026-10-19 evening, decode speed, continued. Before this round (decode bench C1): prose 49.3, code 68.6, one slot,
  ~450 tok/s prefill.
  Measured on sp1 (fast, dsrun VE_DS_SPEC): step cost R = 1 / 2 / 3 / 4 / 6: 27 / 35.7 / 41.8 / 48.0 / 59.7 ms, the
  drafter's round 5.2 ms. Through the server prose drafted 0.72 tokens per round at 76 % acceptance: the planner's
  confidence exponent (VE_DF_ALPHA, 2 from GLM's DFlash) is too cautious for DSpark: 1 -> prose 50.4 -> 52.3, code
  68.9 -> 72.6 (0.5: prose 49.9); DeepSeek's base_env sets 1.
  - DSpark absorb (per n <= 16) and the block draft as CUDA graphs (dspark_attn reads the window end from pos[0]):
    the round's verify + draft 5.2 -> 4.7 ms, bit-identical.
  - Engram reads (VE_DS_HTIME: ~1.0 ms per step before the launch, GPU idle; the NVMe answers a 264 B read in ~200 us
    at QD1, O_DIRECT no better) now run behind the graph's launch, layer 1's first, each layer's completion published
    through a mapped pinned flag that ds::host_wait polls in front of the rows' copy: plain 37.3 -> 38.3 tok/s.
  - Dense EXL3 GEMVs load their first tiles before the PDL wait (exl3::gemv EARLY: weights, slots and counts are
    fixed; VE_DS_EARLY=0 off): step 44.25 -> 43.7 ms at R = 4. Software pipelining of the GEMV loop (next tiles before
    this iteration's decode) gave nothing in bench_dsgemv and was dropped.
  - dsrun sp1 K = 3: drafted 54.1 -> 59.5 tok/s, plain 36.5 -> 38.8. Decode bench C1 fast (reps 3): structured 113.6 /
    prose 54.0 / code 74.5 / json 79.6.
  - Where a 4-row round (now ~48 ms) goes: routed MoE GEMVs ~25 ms at 205-220 GB/s, dense ~11 ms (wq_b and wkv at
    ~150 GB/s: K = 1024 / few tiles per warp), 94 all-reduces 2.2 ms, drafter ~4 ms (its dense MXFP8: ~2.4 ms),
    small kernels ~5 ms. The bandwidth floor for the same bytes at 245 GB/s is ~31 ms.
- 2026-10-19 evening, prefill (8,192-token prompt, dsrun --last = the logits rows a server keeps; fast profile):
  - Profile at 512-row chunks (342 tok/s, 20.4 s GPU): the scalar sparse_attn 6.5 s (a block per (row, head), ~2
    TFLOPS), the expert GEMMs 7.1 s (every chunk streams all 92 GB of expert weights for ~8 rows per expert), bf16
    GEMV 1.5 s, all-reduce 1.7 s. dsrun used to compute and copy every row's logits (1 GB per 8K prompt): --last.
  - `ds::sparse_attn_tc`: one block per row with the rank's 32 heads as two m16 tiles (MQA: each KV row staged once
    per row), entries 32 at a time through cp.async, online softmax, Q fragments in registers, the inverse RoPE in
    registers. tests/test_dsattn.cu: one bf16 ulp from sparse_attn, 38.8 -> 2.1 ms per 2048-row layer. Reference
    eval (5 x 1024, rows 256): KL 0.008-0.047 vs 0.007-0.041 (within the known flip-row floor; ppl better on 3 of 5).
    VE_DS_SA_OLD=1: the old kernel.
  - `ds::bf16_gemm_tc` for Dsv41::mmbf's long steps (router gate, compressor wkv / wgate, indexer weights_proj):
    6e-6 relative to bf16_gemv_shared, 11x faster.
  - Engram reads of eager steps on a helper thread while the kernels launch (the GPU's host_wait gates each layer;
    the host may block in a launch while the GPU waits, so not on the launching thread).
  - Memory: Arena::alloc first-fit over its chunks (only the last chunk was tried; large step buffers wasted the
    tails); logits buffer DEC_R rows unless set_all_logits; g16_ aliases q_, zd_ aliases xh_; Engram's [rows][5 D]
    projection in row pieces (t32_ no longer sized 5 D per row). Bit-identical.
  - 8K prefill: 342 -> 1,066 tok/s at 4096-row chunks (7.7 s; GPU 7.9 s before the last two items: experts 2.4,
    all-reduce 1.1, hc_post_mix 0.8, MXFP8 dense 0.8, index_scores 0.7, attention 0.34). With the drafter loaded
    only 1024-row chunks fit in the 118 GB arena (800 tok/s); the server (VE_PF_ROWS 1024): 11.8K prompt 769 tok/s
    (was ~450).
- 2026-10-19 night, long context (the target: 512K on 2 Sparks) and prefix reuse:
  - Prefix cache: Dsv41 implements snap_save / snap_restore (VE_PREFIX_SNAPS, default 4, pinned host copies ~6.5 MB:
    the window rings of the target and the drafter, the ratio-2 compressors' pending rows, the last logits row; the
    compressed KV and index keys before a snapshot's end are never rewritten by later steps) and leaves its state
    alone in reset() (the generator calls it at every request's start; a step at position 0 starts a sequence). An
    11.8K prompt sent again: 17.5 -> 1.8 s, the reply bit-identical; the conversation's next turn restores 11,772 of
    11,866 tokens (2.0 s).
  - Packed caches: the compressed KV is FP4 e2m1 with an E4M3 scale per 16 and the index keys FP4 with a UE8M0 scale
    per 32 by the model's definition (the reference quant-dequantizes them before they reach its cache), so they are
    stored packed (288 B / entry and 64 + 4 B / entry instead of 1024 / 256 B bf16): 3.2 -> 0.9 KB per token per rank
    (512K: 0.47 GB). Readers decode exactly (the products have at most 6 significant bits); sparse_attn_tc stages
    packed entries through cp.async and decodes them via a byte -> bf16-pair table (2.1 -> 2.5 ms per 2048-row layer).
    tests/test_dsattn.cu: fp4_pack_block decoded == fp4_qdq_block on 3.1M values; reference eval bit-identical.
  - Indexer for long prompts: scores in row pieces (sc_ at most ~128 MB; one piece per decode step); the index sources
    that score every position on tensor cores (index_scores_tc: m16n8k32 e4m3 per 32-wide k block = the exact sum of
    the code products, scaled by both blocks' powers of 2 and summed over the blocks in order; 4 of 33M scores differ
    from index_scores, in the last fp32 bit before the bf16 rounding; 7x faster); layers 24-36 score only their rows'
    2,048 candidate blocks (index_scores_tcc: a warp per row over its slots, then cand_map) instead of every position
    behind a bitmask. Reference eval still bit-identical (1K sequences).
  - Arena: a last chunk may be smaller than 1 GiB (what the cap leaves) instead of failing.
  - Prefill (dsrun --last, 1024-row chunks, no drafter): 64K 603 -> 761 tok/s; 128K 703 tok/s (index_scores_tc 6.6 s,
    candidate scoring 17.8 s before index_scores_tcc, Engram waits 5.6 s, all-reduce 18.8 s of 186 s); 512K 870 s.
  - The e2m1 -> e4m3 staging was what limited both TC indexer kernels: bytewise (__vcmpne4 / __vcmpeq4, __byte_perm)
    instead of per code, and the next tile's bytes in registers during the MMAs: R 1024 x 32K index_scores_tc 9.6 ->
    3.7 ms (index_scores 71.8), the candidate slots 24.9 -> 2.7 ms (index_scores with keep 35.3). 128K prefill 760
    tok/s. Reference eval bit-identical.
  - Server: models.json max_context 524288; the fast profile (drafter, EXL3 head and dense decode copies) fits, 117.85
    of 118 GB. Needle (a code word in our own sources and notes, greedy): 64K at depth 0.5 found (90 s), 200K at 0.25
    found (282 s, ~725 tok/s). The conversation's next turn at 205K: first token 0.7 s (204,673 tokens restored),
    decode 42-44 tok/s, against 44-45 for the same question at 8K.
- 2026-10-19 night 2, prefill (8K prompt, server configuration: drafter, EXL3 head and
  dense decode copies loaded, 512K window; dsrun --last). 684 -> ~1,550 tok/s, every step bit-identical on the
  reference eval (5 x 1024 at rows 256 and 1024) and 4096-row chunks bit-identical to 1024-row chunks:
  - Rank 1's Engram reads stalled both ranks (its host_wait 1.27 s of 11.3 s; rank 0 waited in comm_finish):
    `Model::step_hint` (the generator passes the next prompt chunk; dsrun too) -> Dsv41 reads the hinted chunk's rows
    into a second pinned staging set behind the current step (CMD_HINT to the follower). 726 -> 847. IO threads 15 ->
    32 (the first chunk's reads): +4 %.
  - Memory per row for longer chunks (expert weights stream once per chunk; at 1024 rows the bandwidth floor alone is
    ~2,700 tok/s): attention-only and MoE-only buffers share one region; xq8_ R x D (not 5 D); wq_b and Engram through
    t32_ in equal row pieces (a short last piece took the decode GEMM: not bit-identical); gate and up as separate
    GEMMs (xh_ [np][D]), hp_ / ysh_ / zd_ in dead parts, y_ at the region's start; RoPE tables as a ring of
    pf_max + 64 positions filled on the host per step (kernels index position & mask; rotated keys are cached, so no
    kernel looks back; 268 MB -> 4 MB at 512K); indexer score pieces 64 MB. 1024 -> 4096-row chunks fit (117.97 GB).
  - EXL3 grouped GEMM: empty 16-row chunks skipped; groups5 (chunk count as a template parameter, A fragments before
    the MMAs, partial n-blocks so gate / up N = 72 tiles take 16-tile blocks): bench_dsx3pf 7.0 -> 5.8 ms per
    4096-row gate. The trellis decode is free (VE_X3_NODECODE build: same time); the kernel is latency-bound at
    ~45-50 TFLOPS (ncu: 2 warps per scheduler, an issue every 2.8 cycles; bench_mma_peak: f16 126, e4m3 253 TFLOPS).
  - hc_post_mix 8 rows per block (fn columns in registers): 0.78 -> 0.41 s.
  - All-reduces of the attention output and the shared expert's tail in up to 4 row pieces, each posted while the
    next piece computes: comm 0.91 -> 0.55 s. bf16 on the wire (VE_DS_AR16, off): one row KL 21.5 on the reference
    eval (the ranks' partials cancel; bf16 rounding of large partials swamps the sum).
  - A bug on the way: g16_ aliased q_, which y_ now shares; row pieces overwrote posted rows (KL 3.3). g16_ lives
    behind o_ now.
- 2026-10-20 early morning, continued (all bit-identical on the reference eval unless noted):
  - All-reduce pieces 4 -> 8 (min 512 rows); Engram's all-reduce pieces pipelined over two halves of t32_ (sizes
    balanced so no piece drops to <= 16 rows); the shared expert's add fused into gemm_wide2 (accum); wo_a's 4 groups in
    one launch (grid z: 32 -> 128 blocks per call); the TC attention writes wo_a's grouped f16 input itself (into
    o_'s place: g16_ lies over kvw_, which the attention still reads; the first try wrote g16_ and the router saw NaN).
  - EXL3 expert GEMM: the gate / up / down weights are partly DRAM-bound (bench_dsx3pf: all experts on one expert's
    weights, i.e. L2-resident: 6.6 -> 4.5 ms per 4096-row gate); L2 prefetch of the weight tiles 8 slabs ahead
    (prefetch.global.L2): 6.65 -> 6.11 ms gate, 6.55 -> 6.22 down. Deeper cp.async pipelines and other tile shapes
    (sweep in bench_dsx3pf) did not help; FP8 for the experts rejected (it rounds the decoded weights to e4m3).
  - FP8 dense GEMM per shape (bench_dswide): 60-95 TFLOPS (peak e4m3 253, f16 126: bench_mma_peak); the short-K ones
    (wq_b K 1280, sh2 K 1152) lowest.
  - Server prefill (vserve, fresh prompts, TTFT): 2K 1,377, 4K 1,464, 8K 1,582, 16K 1,616, 32K 1,610 tok/s (was ~770).
  - Decode: Engram reads of decode steps through io_uring (24 READV at once, each layer published when its reads
    completed; the thread pool's wake-ups cost ~1.2 ms per batch), queued before the graph launch; a separate small
    pool for decode (32 workers in the shared pool cost C1 structured 114.6 -> 100.7). Comm slots configurable
    (VE_COMM_SLOT_MB, checked equal on both ranks at connect; DeepSeek 34 MB: the largest message is an Engram piece of
    33.5 MB; -800 MB pinned per node). Decode bench C1 fast: structured 115.5, prose 59.1, code 72.8, json 90.6.
  - Decode anatomy (VE_DS_PDL=0, kernel time = step time): R = 1: 27 ms, GEMVs 17.3 ms at ~220 GB/s (MoE + 4-bit
    dense ~3.8 GB / token), all-reduce 1.0, mHC 1.5, bf16 GEMV 1.0, Engram wkv (MXFP8) 0.7; R = 6: 57 ms, GEMVs 41 ms
    (the 6 rows' expert union: ~25 experts per layer). The planner's online step-cost EMA makes server runs vary
    (same steps / accepted, 30 % slower steps in one run): not yet understood; a 10 % clamp on updates made it worse
    (reverted).
- 2026-10-20 ~03:00, several sequences (VE_SLOTS, default 1; slot 0 max_pos positions, the others VE_SLOT_POS, default
  16384): the sequence state (window ring, compressed KV / index keys, compressor state, Engram history, RoPE rings,
  the drafter's ring, the CUDA graphs) per slot, exchanged into the members by select_slot (single-slot steps are
  unchanged and bit-identical). step_multi: the row-wise GEMMs over all rows, RoPE / window KV / compressor /
  indexer / attention / ring per segment with its slot's state (attention() loops over the segments); accept_multi
  feeds every segment's accepted rows to its slot's drafter window; block_verify_multi (greedy or sampled picks,
  drafts kept when equal) + each slot's next DSpark block; a CUDA graph per segment layout. 4 slots (8K each beside
  the 512K slot 0) fit in the 118 GB arena (117.98).
  - Decode bench C4 (4 streams) fast: structured 86-101, prose 78-79, code 86-96, json 107-118 (one slot: ~= C1, 58-72);
    C1 unchanged.
  - A round of 16 rows (4 sequences x 1 + 3 drafts) costs ~132 ms: ~110 ms step, ~19 ms for 4 sequential DSpark
    blocks. The step is the MoE over the rows' expert union (~60-65 of 384 experts per layer, ~17 GB per step):
    bench_dsgemv R = 16, S = 64: gate/up 1.69 ms + down 0.89 ms per layer (145-167 GB/s, against ~210 at 1-6 rows).
  - Not yet: the generator has no per-slot capacity check (a long prompt in an 8K slot fails), so DeepSeek stays at
    one slot in models.json.
  - Graphs per multi-step segment layout were removed again: no measurable gain, and the instantiated graphs of the
    layouts a C4 run with sampling met took chip's available memory to 0 (server stopped in time). Multi steps run
    eager; the further slots' one-sequence graphs (R <= 1 + the drafter's block: max_r 6) are captured at load.
    Under the full decode bench + sampled + mixed-length load the available memory stayed >= 3.5 GB.
  - Default for DeepSeek since 2026-10-20 ~05:30 (models.json): 4 slots (slot 0 512K, slots 1-3 8K: VE_SLOT_POS 8192;
    the scheduler admits a request only to a slot that holds prompt + max_tokens, preferring the smallest), 8 prefix
    snapshots. Decode bench fast, C1 / C4: structured 114.6 / 98.0, prose 57.3 / 85.2, code 72.1 / 104.7, json 91.8 /
    123.2 (one slot: C4 ~= C1). Server prefill 8K 1,672, 16K 1,640, 32K 1,621 tok/s.
  - The next blocks of a multi round from one drafter pass for up to DEC_R / block = 3 sequences (dspark_draft_multi:
    the row-wise work once, each sequence's window attention against its slot's ring, one Markov-head GEMV per chain
    step for all; VE_DS_DRAFT1=1: one pass per sequence): 16-row rounds 132 -> 113 ms. sa_part32 (decode attention,
    each KV row loaded once for the rank's 32 heads instead of once per 8; bit-identical): a 6-row step -1 ms.
  - State at 2026-10-20 ~06:30 (server, fast profile, 4 slots): decode bench C1 / C4 structured 114.7 / 107.9, prose
    58.0 / 88.5, code 72.1 / 105.5, json 91.6 / 125.8; prefill 8K 1,672, 16K 1,640, 32K 1,621 tok/s; 512K window.
- 2026-10-20 morning (05:00-06:00), decode C1 / C4:
  - Where a round goes (dsrun VE_DS_SPEC, nsys with VE_DS_PDL=0; the decode bench's code prompt, 5 drafts per round): the
    6-row step 54 ms, of it exl3::gemv 40.5 ms (routed MoE gate / up 491 + down 279 us per layer at the 6 rows'
    ~25-expert union, 218 GB/s; dense 4-bit ~7 ms; heads 1.5 ms), the rest ~13 ms in ~1450 small kernels whatever
    the rows (R = 4: 14.5 ms). The drafter's round 4.8 ms: MXFP8 dense 1.65 ms, head + 5 Markov steps ~1.3 ms, its
    MoE ~1.0 ms, dspark_attn 3 x 79 us. Acceptance with every draft verified: prose 3.0 tokens per round, code 4.5
    (46 of 89 rounds take all 5); the bandwidth floor of a
    6-row round (union ~26 experts x 6.8 MB x 40 layers + dense 1.36 GB + head + Engram, 235 GB/s) is ~39 ms + drafter.
  - Decode attention on tensor cores: sparse_attn_tc split over the entries (part / ml outputs, gridDim.y blocks per
    row; sa_combine / sa_combine_x3 finish as for sa_part): test_dsattn R 1 / 4 / 6 / 16: 16 / 16 / 19 / 45 us
    against sa_part32's 33 / 49 / 76 / 216 (sa_part32 wrote 64 KB of partials per (row, 32-entry chunk)). A fixed 8
    splits per row whatever the step's rows: with splits chosen by R, drafted decoding left plain greedy after 195 /
    334 of 400 tokens (summation order per R); fixed, equal on every sequence. Decode-path KL against the prefill
    dumps (ev.ids, 6-row steps): 0.01715 vs sa_part32's 0.01750. 6-row step 54 -> 48.8 ms. VE_DS_SA32=1: old.
  - The server's follower is engine/build/dsrun: building only the library left chap's follower on the old attention
    kernel (the leader waited ~200 us per layer at the attention all-reduce in C4; seen by profiling both ranks with
    ctl.sh's new VE_FOLLOWER_WRAP). Build dsrun AND slipstream in build on both nodes.
  - Comm: one-way RDMA write 1.4 us (64 B), 4.0 (16 KB), 9.7 (80 KB) on one rail (ib_write_lat); our all-reduce adds
    ~11 us (GPU finish -> next post seen by the proxy). Striping from 8 KB instead of 256 KB over both rails
    (VE_COMM_STRIPE_KB, DeepSeek's base_env 8; the receiver reads the split from the immediate): test_comm 64 KB
    20.0 -> 17.9 us, 128 KB 28.7 -> 21.3 us.
  - Tried and dropped: prefetching the next kernels' weights into L2 (prefetch.global.L2) from comm_finish while it
    waits for the peer: slower when the polling warp prefetches too, no gain without it; gemm_wide2 with 3-6 cp.async
    stages (KC 32-128): no gain (8 warps per SM issue-bound); dense GEMV tile / split-K sweeps (bench_dsdense): within
    a few % of the current choice.
  - Small, bit-identical: bf16_gemv issues 4 iterations' weight loads together (router 23.7 -> ~20.6 us at R = 4);
    quant_mx8 16-byte loads and v * 2^-e instead of a division (253 -> 243 ms per 8K prefill; reference eval cmp-equal).
  - Decode bench fast after the attention change (follower fixed): C1 structured 122.0, prose 57.4, code 78.8, json 96.8;
    C4 129.7 / 92.9 / 111.9 / 131.6. Prefill 8K (dsrun) 1,700-1,712 tok/s.
  - The decode all-reduces' finish fused into the next hc_post_mix (VE_DS_FUSE_FIN=0: off): attention's wo_b and the
    MoE's post output are posted only (allreduce_defer), hc_post_mix_rb (now also for decode: a block's fn columns read
    once for its rows; VE_DS_HPM1=1: the row-per-block kernel) waits for the peer itself, sums in rank order (as
    comm_finish) and advances the sequence; its fn columns load before the PDL wait, overlapping the message. The
    peer's rows must be read together (one pinned-memory read per row in turn cost more than the separate finish).
    Decode and prefill reference dumps cmp-equal. dsrun sp: 6-row step 47.8 -> 47.6 ms, plain +1.4 %.
  - Tried and dropped: the producer posting its own output (had_out_dense / exl3::post writing into the send slot,
    the last block publishing): 1.4 ms slower per 6-row step than the separate comm_post copy; the drafter's dense in
    EXL3 4-bit (tools/dsv41_dense_quant.py mtp, identity Hessian, 0.44 % weight error; VE_DS_DSPX3, opt-in, frees
    ~120 MB per rank): draft 4.7 -> 4.0 ms per round, acceptance -1.5 %, decode bench unchanged; the planner's
    VE_DF_ALPHA 0.5 / 0.01: C1 prose 60 -> 55 / 54 (1 stays). Note: start_model.py's profile env overrides the
    caller's environment for keys in base_env (edit models.json to test those).
  - Decode bench fast (2026-10-20 ~06:30): C1 structured 123.7, prose 60.3, code 78.1, json 96.6; C4 133.4 / 91.9 /
    115.7 / 132.6.
  - Tried and dropped: had_in_pairs's input transform on gemm_groups5's staged slabs (raw token rows, x * su and the
    128-point Hadamard in shared memory per 128-wide slab, bit-identical): 10.5 ms per gate / up call against 5.8 +
    1.4 ms (KS 128 with 2 stages, the transform between the slab's arrival and its MMAs). The first A/B looked like a
    win and a 20 % prefill regression at once: VE_DS_HX was not forwarded to the follower (ds_tp2_run.sh forwards a
    fixed list), so the follower always ran the slow variant and the leader waited in comm_finish. New toggles go into
    ds_tp2_run.sh / ctl.sh before an A/B.
  - State at ~07:15 (server, fast, 4 slots): C1 structured 124.3, prose 58.0-60.3, code 76.3-78.1, json 88.6-96.6; C4
    124.7-133.4 / 91.9-92.8 / 115.0-115.7 / 131.6-151.3 (run-to-run spread up to ~8 %); prefill 8K 1,626, 16K 1,637,
    32K 1,606 tok/s (dsrun 8K 1,711).
  - Four sequences per batched drafter pass (DSP_KMAX 4, VE_DS_DRAFT_K; 20 rows: the dense projections over all rows
    through the MXFP8 GEMM, the decode MoE and the EXL3 head in two halves, each row's values as in one call): C4
    prose 94.5 -> 95.3 / 96.1, code and json within noise.
  - State at ~07:50 (server, fast, 4 slots, all of the above): C1 structured 126.1, prose 59.6, code 81.3, json 97.7;
    C4 ~133 / 95-96 / 114-116 / 131-133; prefill 8K 1,626 tok/s (dsrun 1,711).
- 2026-10-20 morning, the drafter's context was one layer off: DSpark reads the INPUT of its target layers 37-39 (the
  hc stream after Engram, before the layer; ref/dsv41/model.py says so), device_step took the mean after each target
  layer (its output). Outputs were exact all along (exact verify); the drafts were worse. Fixed (the tap at the top of
  layer i): dsrun sp, accepted drafts per 5-draft round prose 1.84 -> 2.12, code 3.15 / 3.40 / 3.70 -> 4.13 / 4.35 /
  4.84 (drafted code 78-85 -> 98-108 tok/s). Decode bench fast: C1 structured 127.8, prose 61.8, code 97.7, json 107.4;
  C4 135.6 / 101.3 / 131.2 / 156.7.
  - ref/dsv41_dspark_check.py checks the drafter against the reference's DSpark stages on the same context rows
    (dsrun VE_DS_DRAFT_DUMP; the reference with Slipstream's K4 experts joined from both ranks' drafter dirs, --x3):
    16 cuts of ev.ids sequence 0, 79 of 80 drafts equal (the one difference at confidence 0.33), confidences within
    ~0.01.
  - Acceptance by target precision (fixed tap): code the same with 4-bit dense decode copies and the EXL3 head as
    with MXFP8 / bf16; prose 2.12 -> 2.33 with MXFP8 dense + bf16 head, but the step costs ~20 % more (drafted prose
    56.6 -> 49.9 tok/s): the fast profile stays.
- 2026-10-20 midday, our routed experts' decode traffic:
  - Against the CPU reference with the original MXFP4 experts (ev.ids, 5 x 1024, rows 256; MXFP8 dense, bf16 head):
    KL 0.0158 / 0.0354 / 0.0077 / 0.0087 / 0.0432 (mean 0.022). Plain decode (dsrun VE_DS_SPEC=400, 4 sequences,
    second of two runs; the first ran ~10 % slow, a cold start) 28.2-28.6 tok/s; 6-row verify step 60.0-61.6 ms.
  - Our allocation (dsv41_quant.py alloc) fixes the mean STORAGE width and weights each expert's error by its routing
    share, so the busy experts get K4: per decoded token we read ~3.5 bits per routed weight (usage-weighted).
  - What-if from our p1 errors, ratio table and usage (no GPU): widths under a TRAFFIC budget (usage-weighted bits) as
    well as storage <= 3.04. Predicted routing-weighted relative error: current 0.0110 at traffic 3.50; traffic 3.3
    0.0111; 3.2 0.0124; 3.0 0.0163; 2.875 0.0199; a uniform layout (3 bits, 2 in layers 18-22) with our quantizer
    0.0265 at 2.90. With the measured ~3 % for ~0.6 bit, traffic 3.3 would be ~+1 % at equal quality, 3.0 ~+3 % at
    +50 % error: a small lever.
- 2026-10-20 afternoon, draft policy and prose acceptance:
  - Real step costs (dsrun VE_DS_SPEC_K = 0 .. 4, fast): 1 .. 6 rows 23.5 / 29.8 / 35.3 / 39.5 / 43.5 / 48.7 ms + ~4.5 ms
    draft; the server's startup calibration (identical ids: a 6-row expert union of ~6) said 22.3 / 24.1 / 24.7 / 25.5 /
    26.3 / 27.8. VE_CAL_DISTINCT=1 (models.json, DeepSeek): distinct ids, 22.4 / 27.4 / 34.0 / 39.6 / 44.6 / 48.6. No
    decode bench change (the planner's online average had learned the costs already).
  - The drafter's confidences are calibrated (dumped all-5 rounds, VE_DF_CONF=1e-12 VE_DF_DUMP): P(accept | conf) ~
    conf per position. Offline policy simulation on the dump (prose): fixed 3-4 drafts 61.8, the server's rule 64.7-66.3,
    an oracle 79.4 tok/s. Prose acceptance per position 0.75 / 0.78 / 0.65 / 0.65 / 0.65 (code ~0.9-0.95).
  - Target precision does not move prose acceptance (2.23 with the 4-bit head, 2.23 bf16, 2.10 MXFP8 dense).
  - dsrun VE_DS_GEN_OUT / VE_DS_FORCE (Dsv41::set_forced): the drafter's acceptance on a given text. On our own
    replies: prose 2.39 accepted / round; code 4.06 / 4.33 / 4.80.
- 2026-10-20, bounded prefill, exact (VE_DS_BOUNDED, default on; generator -> Model::prefill_ends; dsrun VE_DS_PF_ENDS=1):
  - From the architecture (§1.2): layers 21-39 have no compressed KV of their own (sources 2, 8, 14, 20) and Engram is in
    layers 1 / 14, so above layer 20 a position's only lasting state is its 128-position window ring. For a sequence
    end E (prompt end, snapshot point) layer j >= 20 needs full rows from E - 128 (40 - j) only, plus 128 rows before
    them for window KV alone; layer 20 adds every row's window KV, compressed KV and index keys. Running layers 20-39
    over the last ~140 tokens from one start would be an approximation; the staggered starts make it exact.
  - Implementation: device_step shifts the row-indexed buffers (h, mixes, pre / post / comb, positions, top-k,
    candidate blocks, drafter taps) to each layer's first live row (rebase_rows); attention() takes qskip_ leading rows
    that only add window KV (+ compressor / index keys at layer 20), writes them to the ring, then runs the queries'
    part as a step of its own. A layer's full rows are none or > DEC_R (the decode kernels differ). Light chunks (no
    row any end needs above layer 20) stop after layer 20's KV and compute no logits.
  - Checks: 8K prompt (dsrun --last, rows 4096): last-row logits bit-identical (both ranks); 200 greedy tokens after an
    8K prompt (rows 2048, four chunks): identical tokens, identical drafted rounds (60 rounds, 2.38 accepted); the
    regression dumps (ev.ids prefill rows 256, decode rows 6) bit-identical.
  - Speed, server (fast, 4 slots; pftest twice each): 8K 2,285 / 2,299, 16K 2,317 / 2,341, 32K 2,328 / 2,330 tok/s
    (before: 1,626 / 1,637 / 1,606). dsrun 8K under load 1,226 -> 2,393. Decode unchanged (decode bench C1
    125.8-126.3 / 61.7-62.7 / 96.7-97.1 / 104.9-106.1, also right after long prompts). One decode bench run right
    after a 400 GB download read 111 / 61 / 91 / 93 on either setting's first try: Engram rows evicted from the page
    cache, gone once they were read back.
- 2026-10-20 late afternoon, where a 6-row round goes (nsys, dsrun code prompt, 35 rounds of ~6 rows; VE_DS_PDL=0
  for clean kernel times): ~53 ms of GPU work per round, the GPU idle 0.57 ms (0.44 of it between the drafter's last
  kernel and the next step). Routed experts' exl3::gemv 31.1 ms (gate / up 19.8, down 11.4; ~22 slots per layer, ~215
  GB/s), the dense EXL3 copies ~7 ms (~240 GB/s), heads 0.77 ms each (target, drafter), mHC kernels ~2.5 ms, all-reduce
  exposure ~2 ms (comm kernels 0.74 + the finishing hc_post_mix), the rest small kernels. bench_dsgemv: down at R = 6
  is as efficient as gate / up in isolation (212 / 219 GB/s 3-bit, 225 / 229 4-bit); the current (NTB 2, U 4, WL) is
  the best of NTB 1-4, U 2-8.
  - The comm slots as cudaHostRegister'ed malloc memory (GPU-cached on GB10) instead of cudaHostAlloc: bit-identical,
    no change (6-row step 47.6 / 46.8 / 47.1 / 48.4 vs 47.5 / 46.7 / 46.9 / 48.3 ms). Removed.
  - So a round is bytes, mostly the routed experts' (~3.5 bits / weight / token).
- 2026-10-20 evening, image input (the checkpoint's vision tower; it was missing):
  - tools/convert_dsv41_vision.py (shards 1-2 of the original: ViT, aligner, image_start / newline / end; 0.97 GB bf16)
    -> ~/dsv41/vision1017; models/vision_tower.cu kind DSV41: one frame, row-major patches, RMSNorm 1e-6, SwiGLU
    without bias / clamp, final RMSNorm, aligner (3x3 unfold c * 9 + k as F.unfold, w1 + exact GELU + w2); encode
    returns the image's whole span [start] + ([cell] * w3 + [newline]) * h3 + [end]. The 2D RoPE is the existing
    qk_prep's (first half of the frequencies rows, second half columns, half-split pairs) -- the same layout.
  - Checked on the RTX 3090 (vision_run vs ref/dsv41 ViT + Aligner in fp32, 1280 x 800 test image, 58 x 92 patches,
    642 span rows): ref/dsv41_vision.py's patches equal the reference's bit for bit; ours rel err 4.6 %, cos min 0.889 /
    mean 0.9989, while the official bf16 run is at 11.8 %, cos min 0.621 / mean 0.9926 from the same fp32 reference.
    192 ms per image on the 3090.
  - LLM side: inject_rows writes the span into all four hc streams and flags the rows; flagged rows take ffn.bias_vl in
    the router and a shut Engram gate; <｜deepseek_image｜> (every span position's id) is DEAD in the n-gram hash and
    the look-back stops at it (engram_rows now carries the reference's "blocked" rule). CMD_IMG ships the rows to the
    follower. Bounded prefill shifts the flags with the rows. Text-only regression dumps bit-identical.
  - Server: the chat template already emits the placeholder; vserve expands it to the span (ds_media_rows; cache key
    from the image's hash). End to end through the router (balanced): the test image described correctly, its small
    white text read exactly; the same request again: 672 of 672 prompt tokens from the prefix cache (0.2 s).
- 2026-10-20 evening, slots and profiles: VE_SLOT_POS 8192 -> 131072 (the compressed caches cost ~890 B / position: 0.35
  GB for three slots); a request without max_tokens is "open" (C API: negative max_new) and may take any slot with
  prompt + 32768 room, its reply cut to the slot (stats_out[8] reports the admitted max_new: finish "length" stays
  right). Three parallel requests without max_tokens now run side by side (before: all in slot 0, each other's prefix
  state evicted every turn). router.json: DeepSeek-V4.1-Flash (balanced) and DeepSeek-V4.1-Flash-Fast (profile
  "fast"); an entry's "profile" wins over saved choices. Arena on chip: balanced + vision + slots 117.8 of 118 GB;
  fast + vision needs ~119.7, so the Fast entry sets VE_ARENA_GB 120 (router.json env; user-approved 2026-10-20).
  Measured with it (router, 400 tokens, temperature 0, no thinking): fast prose 47.6 / code 87.0 tok/s, balanced
  36.5 / 67.8 (same prompts); the image test reads its text exactly on both. MemAvailable while loaded on chip: fast
  2.8 GiB, balanced 4.4 GiB; held (router units) fast 121, balanced 119.4 -> router.json mem_gb 121 / 120.
- 2026-10-21, prefix-cache misses in a long agent session (balanced, router): 98 of 416 requests restored nothing and
  re-prefilled their whole 230-290k-token prompt. The client keeps one screenshot in the history: when it adds a new
  one it strips the previous image, which sits just before the previous request's snapshot point, so the common
  prefix ends `media rows + 1` tokens before it (543 for 542-row images, 183 / 198 / 207 for 182 / 197 / 206). The
  snapshot of the request before that (below the image) would have served, but with VE_PREFIX_SNAPS 8 over 4 slots a
  slot's share is 2 (other slots held snapshots from side requests), so only the last two survived. A DeepSeek
  snapshot is ~5.5 MB of pinned host memory (40 window rings 128 x 512 bf16 + compressor states + a logits row):
  VE_PREFIX_SNAPS 8 -> 32 (8 per slot, ~180 MB per node). Next: a second snapshot point at the start of the prompt's
  last image span, so the restore lands right before a stripped image.
- 2026-10-21 night (user away; user-approved night plan):
  - Snapshot point before the last image (Generator: GenState::snap_img, SNAP_IMG_BACK = 32 tokens before it: the text
    a client puts in the image's place may merge with the token before it, ">[" is one token): a chunk ends there and
    prefix_save runs, besides snap_at. Server test (16.5K prompt, a screenshot replaced by text and a new one
    added): 0 -> 15,851 cached, 7.7 -> 1.6 s.
  - A slot's own snapshots are evicted to stay spread out (roughly geometric back from the newest: the one whose removal
    leaves the smallest gap relative to its distance from the new point) instead of LRU (simulated over 300 turns,
    8 kept: 0 / 2.8K / 4K / 6.3K / 13K / 27K / 69K / 148K back).
  - Exact replay restore: with no snapshot close below the
    common prefix P (even), Generator::prefix_replay rewinds the slot to P - 5248 (Model::rewind) and replays those
    positions in equal chunks with ends {P, Model::REPLAY}: Dsv41 bounds every layer (jb_ = 0; layer j full rows from
    P - 128 (40 - j), 128 KV-only rows below), Engram on the shifted rows (engram(i, R, rb)), and the compressors do
    nothing (the positions' compressed KV and index keys are resident; recomputed they were not bit-identical -- the
    GEMMs' tiling follows the row count -- and a changed fp4 entry moved the indexer's picks: the first try differed
    from the cold run after ~10 tokens). Then a snapshot at P. Scheduler: prefix_hit counts what a replay restores.
    dsrun VE_DS_REPLAY=<P> (whole sequence first, then the replay, then the rows from P): logits bit-identical to a
    plain run at P 6144 / 6000 (rows 1024 / 1000, l8k). Server: A (32.3K) then B (A edited from 21.8K): replay 2.36 s,
    B 9.8 s against 15.4 s cold, 200 greedy tokens identical to the cold run.
  - device_step clears row0_ after use (a multi-sequence step does not recompute it; a stale one from a long prompt
    chunk would have bounded it).
  - Indexer row pieces sized by the layer's actual row length (sc_ / cbs_ hold ipr_ rows of max_pos_ visible
    positions; a 4096-row chunk at 8K went through 16-row pieces): prefill 8K 1,546-1,710 -> 1,780-1,787 tok/s, 128K
    1,510 -> 1,637 tok/s (dsrun --last, rows 4096); logits bit-identical (VE_DS_IPR_OLD=1: the old pieces).
  - vserve, DeepSeek only: an added token's text inside message content is encoded as text (Tok._mark puts
    private-use markers around it, Tok.encode gives it the plain BPE ids: pre-tokenizer + model; equal to encode on
    ordinary text for all three models' tokenizers), as DeepSeek's own serving does: a tool result or source file
    that spells <｜DSML｜ calls> or <｜end▁of▁sentence｜> no longer becomes those control tokens. GLM / Qwen unchanged
    (their templates parse <think> out of assistant content). A request with logprobs gets a 400 for DeepSeek (the
    engine has no row_logprobs: it aborted the server).
  - Fast vs balanced over long thinking generations (3 x 14K tokens generated by balanced at temperature 1, decode
    path --rows 6, KL(balanced || x)): fast 0.0096 (top-1 agree 96.9 %), dense EXL3 4-bit alone 0.0087 (97.1 %),
    4-bit head alone 0.0010 (98.9 %). Per 2K position bucket the KL falls from ~0.02 to ~0.005: no growth with
    length. The dense 4-bit copies are what costs; a fast profile with a bf16 head would keep most of the loss.
  - vserve Tok.encode in pieces between added tokens, each piece's ids cached (LRU, <= 64M chars; pieces under 64
    chars or prompts under 4096 chars encode directly): the tokenizer matches added tokens first and encodes the text
    between them independently, so the ids are the same (checked equal on 270-310K-token tool conversations for all
    three tokenizers). A 300K-token prompt: 0.28-0.36 s -> 0.02-0.04 s once its earlier messages were seen (the
    444K-token one 0.92 s). Every agent turn's TTFT pays this.
  - One-shot "Can you create a super mario game? ... single HTML file" (reasoning_effort high, temperature 1, top_p
    0.95, seeds 7000-7003, 64K cap), 4 runs per profile: balanced 32.6-46.4K tokens (mean 38.6K), 953-1019 code lines,
    a 17-feature grep (canvas, loop, enemies, coins, levels, power-ups, pipes, sound, ...) 15 / 17 / 14 / 16; fast
    36.3-41.4K (39.3K), 928-1108 lines, 14 / 14 / 13 / 16. All 8 finished with a complete file. A small edge to
    balanced on four samples, nothing like the agent-session gap the user saw (one agentic run each); not settled.
  - Router restarted at ~04:00 with all of this (balanced: image, replay through the router checked; GLM-5.3 and
    Qwen with an image snapshot point: 17,180 / 21,034 cached on the screenshot test).
- 2026-10-21 morning: ds::topk_rows16 for the indexer's rows (all bf16 numbers: index_scores bfr, block maxima): keys'
  upper 16 bits, two 8-bit radix passes, the finite count from the first histogram, per-warp histograms, and the
  compaction per warp over a contiguous segment (one block barrier instead of four per 1024 entries). bench_dstopk
  (same picks as topk_rows on normal / near-tied / 5-valued rows, -inf / +inf included): n 16K 47 -> 16 us, 145K
  299 -> 76, 290K 572 -> 137, candidate blocks (36K, k 2048) 90 -> 27. dsrun 128K prompt + 200 greedy tokens
  (balanced): plain 27.1 -> 27.5 tok/s, drafted 52.4 -> 52.5 (equal to plain); prefill 128K 1,637 -> 1,667; logits
  bit-identical (VE_DS_TOPK_OLD=1: the old kernel).
  - Where a balanced round goes at 128K (nsys, 13 drafted rounds, ~65 ms each, VE_DS_PDL=0): routed experts (gemv)
    29 ms, dense MXFP8 (gemm_dec) 18.7 ms (~5 GB per rank: at the bandwidth limit), bf16 heads 3.9 ms, all-reduce
    3.4 ms, the indexer < 1 ms, GPU idle ~2.5 ms. Long context costs little; balanced is bound by its weight bytes.
- 2026-10-21, lossless FP8 weights measured (the 1017 checkpoint's FP8 e4m3 dense tensors, 0.56 G values of the
  three DSpark stages, the same quantization as the backbone's): byte entropy 6.57 bits (an ideal coder: -17.9 %;
  with each 32-run's max exponent as context 6.50, -18.8 %). A GPU-friendly fixed-width form (sign + mantissa + a
  3-bit exponent offset below the run's max, escapes for the 1.07 % further below) is ~7.26 bits: -9 %. On the
  balanced round's 18.7 ms of dense MXFP8 that is ~1.7 ms (~2.5 %), ~3.4 ms (~5 %) only with an entropy decoder at
  memory speed. Not worth a kernel now.
- 2026-10-21, DSpark fine-tuning on the RTX 3090 (in progress):
  - `tools/dsv41_dspark_train.py`: the three stages as a batched, differentiable PyTorch forward (DSparkBlock /
    DSparkAttention / forward_head of ref/dsv41/model.py); the routed experts stay MXFP4 on the device (7.2 GB) and
    are dequantised per use (recomputed in the backward), LoRA on every dense projection, the norms / mHC / sinks /
    routers / confidence head trained in full; loss KL(target || drafter) per block row against the target's own
    distribution (bf16 head on the dumped head input) + BCE of the confidence head. 11.8 GiB loaded.
  - `check` against the engine (dsrun VE_DS_DRAFT_DUMP, 16 cuts of a 1K-token sequence): the drafts equal 80 of
    80, the confidences within ~0.02 (the engine's K4 experts and MXFP8 activations).
  - Data: `r13_gen.py --model deepseek --queries ~/r13/samples.jsonl` answers research/13's 2,926 self-written
    queries through the router (DeepSeek balanced, 4 slots; effort none / high / max / low 25 / 45 / 15 / 15 %);
    `tools/dsv41_dspark_ids.py` renders prompt + reply with vserve's template; `tools/dsv41_dspark_feat.sh` stops the
    router, dumps every row's drafter context (bf16 3 x 5120) and head input (f16 5120) with dsrun
    VE_DS_FEAT_DUMP (40 KB / token) and starts the router again.
  - dsrun VE_DS_FEAT_DUMP sets its hook on both ranks: with a hook on rank 0 only the ranks took different
    all-reduce paths (ar_wide / two-part / fused variants are off under on_sub) and the first pilot dump was out of
    step (rank 1 waiting at the end; its data discarded). Pilot (20 replies, 61K rows): 70 s, 40 KB / row.
  - Baseline on the pilot (2,048 reply anchors, our torch forward = the engine's drafter): greedy 2.52 accepted of
    5 (per position 0.81 / 0.71 / 0.62 / 0.56 / 0.51), sampled at T = 1 2.28, KL 0.55 -> 2.58 over the block rows;
    Danish prose the weakest (1.68), structured the best (2.7-3.3). Training mechanics: 512 anchors per step
    (stages and experts recomputed in the backward) 17.5 GiB, 6.5 s / step on the 3090.
- 2026-10-21, prefix cache on disk (VE_PREFIX_DISK=~/vepc in models.json): a slot's snapshot that a request is about
  to drop (another prompt takes the slot) or that a shutdown would lose is written as an entry: per rank one file on
  its own node (O_DIRECT through a 32 MB pinned buffer, 4 KB-aligned parts: header, each compressed-KV source's
  first n / ratio entries of compressed KV, index key codes and scales, then the snapshot parts), the key tokens in
  <id>.tok on the leader; both ranks agree on success through a one-word all-reduce. A request whose prompt an entry
  prefixes by >= 4096 tokens more than its slot restores (snapshot or replay) loads it into the slot
  (Model::persist_load, as snap_restore) and snapshots it there.
  Entries from 16384 tokens (VE_PREFIX_DISK_MIN), least recently used out past 64 GB (VE_PREFIX_DISK_GB); the
  directory is named by a hash of the configuration (weights / overlays / profile switches). vserve on SIGTERM (ctl.sh
  stop, the router stopping an idle model) ends the running requests at their next token and closes the engine, which
  writes the slots' snapshots (1.2 s). Measured (one slot, 33.8K-token prompts A / B / A, greedy): A's second time
  33,829 cached, TTFT 15.06 -> 0.07 s, the reply equal to the cold one; after a restart A and B 0.10 / 0.12 s, both
  equal. 37 MB per rank for 33.8K positions (~1.1 KB / position: a 290K session ~0.3 GB, read in ~0.1-0.2 s instead
  of ~170 s of prefill).
- 2026-10-21, three more items:
  - Engram hot rows: the Engram pages resident in the page cache at shutdown (mincore over a read-only mapping of
    each rows file; 2.6 GB of the 2 x 50 GB per rank after an hour of serving) are listed in <rows>.hot and read ahead
    (POSIX_FADV_WILLNEED, runs merged, at most MemAvailable - 2 GB) in a background thread after the load
    (VE_DS_ENGRAM_WARM=0: off). The page cache survives a restart by itself; this covers a model switch or a big
    download evicting it (the decode bench read 111 instead of 126 structured on such a cold start). Queued in ~1 s. A
    pinned cache of our own was not built: chip has ~3-4 GB MemAvailable while serving, and pinning more risks the
    Spark OOM hang.
  - VE_DS_POISON=1 (tests): the 41 step buffers (173 MB; all but tokens, positions, step scalars, logits, their
    positions and picks) filled with 0xFF before every step. ev prefill (rows 256) and decode rows 6 bit-identical to
    the references on both ranks, drafted decode equal to plain for 200 / 200 tokens (2 sequences): no step reads a
    buffer it did not write in that step.
  - A fused all-reduce epilogue (residual + mHC post / pre + norm in the reduction): we already fuse post + next
    mixes (hc_post_mix), coefficients + collapse + norm (hc_coef_collapse) and defer the finish (VE_DS_FUSE_FIN); what
    is left is one launch and one pass over R x D floats per sub-block (< 0.5 % of a round). The 3.4 ms of all-reduce
    per round is the link's round trips, which a fusion does not remove. Not done.
- 2026-10-24 night, sampled decoding (what Glyph and the router's default use: generation_config / temperature 1):
  - DSpark drafts are the drafter's greedy chain; at temperature T a draft is kept when it equals the target's
    position-keyed sample (drafted output identical to serial). Its acceptance is p_T(the drafter's argmax).
    Speculative (rejection) sampling with drafts sampled from the drafter's own q_T would keep a draft with
    sum_x min(p_T, q_T) (the output distribution exact, the sample for a seed no longer the serial one).
  - Estimated on the 3090 (dsv41_dspark_train.py eval, now also pa07 / ov07 / pa1 / ov1; the original drafter,
    8192 teacher-forced anchors of the 21 Oct pilot data, 5 drafts): accepted drafts per round greedy 2.53; T = 0.7:
    2.38 now against 2.52 speculative sampling; T = 1: 2.28 against 2.50. Tokens per round +4 % (T 0.7) / +7 % (T 1);
    prose/da 1.58 -> 1.65 at 0.7. Speculative sampling roughly gives back greedy acceptance at T > 0. Not built (it
    gives up drafted == serial; the user's call), noted as a lever.
  - The single-sequence fused verify (block_verify: picks + accept + absorb + next drafts in one command) refused
    sampled rows (the Generator fell back to separate pick / accept / absorb / draft commands). It now takes the
    request's rule (CMD_DF_VERIFY carries temperature, top-k, top-p, seed; pick() as sample_all: the same samples).
    Checked through the router (Fast entry, 3 prompts x T 0.7 / T 1.0 top-p 0.95, fixed seeds, 300 tokens): the text
    equal with VE_DF_FUSE=0 in all 6. Decode bench protocol at T = 0.7 (C1, median of 3) fused against VE_DF_FUSE=0:
    structured 128.8 / 124.9, prose 64.5 / 62.1, code 102.7 / 96.0, json 100.8 / 99.8 tok/s; at T = 1.0 top-p 0.95
    fused 127.3 / 60.4 / 99.1 / 99.8. T = 0 unchanged (124.7 / 62.4 / 97.3 / 104.5; C4 aggregate 135 / 101 / 129 / 156).
    (First try: the follower on chap still had the old source, picked greedily while the leader sampled and died at
    the next step on its shorter sequence; both nodes now built from the same source. Sync chap too.)
- 2026-10-24 night, a fine-tuned drafter into the engine: `convert_dsv41.py --part dspark --override <export.safetensors>`
  (st.Checkpoint.overlay: tensors of the same name / shape / dtype replace the original's); its EXL3 experts can come
  from an earlier dspark output of the rank (VbinDspark: dsv41_mtp_quant.py's files are gone, the experts stay as
  they are). dsv41_dspark_train.py export keeps the checkpoint's UE8M0 block scales wherever a block still fits
  them (the checkpoint's are not always the smallest power of two; with our own the untrained drafter came back with
  every matrix's scales different). Roundtrip on the 3090: converting the original again = dsp_1017_r0 / r1 byte for
  byte (3569 / 3569 tensors); with the exported untrained drafter as override all values equal (the only differing
  bytes are -0 -> +0 FP8 codes).
- 2026-10-24 night, DSpark fine-tune on our own replies (round 1):
  - Data: r13_gen through the router (balanced entry, thinking as each query asks) until 1.0M completion tokens
    (353 replies, 1.09M tokens with prompts; 02:00), dsv41_dspark_feat.sh: 332 train + 21 held-out sequences, 42 GB of
    features (mh 29 GB), dumped in 17 min with the router stopped. On the 3090 (chip -> Mac -> 3090 at ~22 MB/s, 33 min).
  - Run A (KL + 0.1 BCE, LoRA r 64, lr 2e-4, 512 anchors per step, 7.1 s / step): held-out (4096 anchors, 21
    sequences; base greedy 2.094, sampled 1.878, KL 2.157) at step 250 KL 1.994 but greedy 2.055, sampled 1.847,
    every domain down. The pilot (21 Oct, 60 steps) had KL -8 % at flat acceptance too. Forward KL is not what the
    drafts need (the target's argmax and the rows a round reaches). Stopped.
  - The export loses most of a LoRA delta anyway: W + s B A requantized to FP8 e4m3 with the checkpoint's block scales
    (what the engine reads) keeps 45 % of the delta along its direction and adds an error of 82 % of its size (run A
    step 250; |dW| / |W| 0.3-1.3 %, 5-18 % of the elements change; tools: scratchpad fp8keep.py). The engine-side
    pilot (dsp_pilot through the router) ran C1 125.2 / 60.6 / 93.7 / 102.4 against 124.7 / 62.4 / 97.3 / 104.5.
  - dsv41_dspark_train.py: --ce (cross-entropy on the target's argmax), --prefix-w (row i's KL / CE weighted by the
    previous rows' p_target(pick); chunks of whole blocks), --qat (each LoRA projection's forward through
    quant8(W + s B A, checkpoint scales) dequantised, straight-through gradients; at step 0 the held-out numbers are
    the base's exactly), --select greedy, a checkpoint per eval, DSP_DEV=cpu for an export while a run holds the GPU.
  - Run C: --qat --ce 1 --prefix-w --lr 1e-4, 1000 steps, 8.05 s / step.
- 2026-10-24 night, where C4 goes (server, Fast entry, VE_SERVER_TIMING=1 and an nsys wrap of the server, VE_LEADER_WRAP;
  decode bench prose C4):
  - Per request: C1 prose 143 rounds of 2.77 drafts (1.80 kept) at 45 ms; C4 ~160 rounds per sequence of ~2.07 drafts
    (1.48 kept) at ~100 ms (~12 rows); code C1 80 rounds (4.6 drafted, 4.0 kept) at 53 ms, C4 110 rounds (2.86 / 2.64)
    at ~123 ms.
  - nsys (25 s, ~227 rounds, the GPU busy ~97 ms per round): routed experts (exl3::gemv, R 6-16) ~57 ms, dense EXL3
    ~9 ms, FP8 GEMMs (drafter, Engram) ~5.5 ms, hc_post_mix_rb 5.0 ms (64 us x 80: includes the wait for the peer's
    half), sparse_attn_tc 2.6, comm_finish 1.1, kv_window 1.0, the rest small. The experts scale with the rows' union
    at about the C1 rate (6 rows: 31 ms for ~22 slots), so a C4 round is mostly expert bytes: at
    2.875 bits / weight / token instead of our ~3.5 the experts would take ~10 ms less per C4 round (~3.5 ms per C1
    round, measured earlier). The largest lever left on both C1 and C4; a quality trade (see the 20 Oct what-if).
  - nsys --duration ends the profiled server (the router restarts it on the next request).
  - What-if (scratchpad traffic_whatif.py on ~/dsv41/q: p1 errors, ratios, usage; predicted routing-weighted relative
    error): lower decode traffic from matrices that already exist (gate / up K3 and down K4 of p1 for every expert,
    each expert's alloc_3.0 widths of p2), storage held at today's: traffic 3.50 -> 3.42 at error 0.0110 -> 0.0112,
    3.34 at 0.0117 (+6 %), 3.25 at 0.0127 (+15 %); only slice + convert, no new quantization. With new p2 matrices
    (any width): 3.19 at 0.0148, 2.97 at 0.0195 (+77 %). Expert bytes -4.5 % / -7 % for the first two;
    traffic 2.875 is predicted at 0.0199 (the 20 Oct what-if).
- 2026-10-24 night, results:
  - Run C (--qat --ce 1 --prefix-w --lr 1e-4): held-out greedy 2.094 -> 2.077 (step 200) -> 2.061 (400), sampled
    1.878 -> 1.853, KL 2.157 -> 2.031; on the TRAIN part (4096 anchors) base 2.166 / step 400 2.168 greedy, KL
    1.953 -> 1.817. Even on its own data and with a cross-entropy on the argmax the drafter's top-1 does not move:
    the training sharpens the distribution's calibration (KL), not the picks. At ~1M tokens of our replies the
    checkpoint's drafter is at its limit; not a speed lever. Stopped at 400 (kept: r1c_out/trainable.s{200,400}.pt).
    The generator is stopped too (497 replies, 1.40M completion tokens in ~/r13ds).
  - The planner's VE_DF_ALPHA 1 / 1.5 / 2 (Fast, decode bench C1 / C4 prose and code, reps 2): 60.6-61.3 / 95.8-98.8 /
    90.8-97.7 / 128.8-131.0, all within run-to-run noise (code C1 spans ~7 % between identical runs). Stays 1.
