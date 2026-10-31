# Our own DFlash2-style block drafter — idea (2026-10-06, not started)

IncoAI's **DFlash2** is a block drafter for GLM-5.3-Flash. DFlash2 is CC BY-NC-ND 4.0 ("research and evaluation";
commercial licence via contact@inco.ai). Our internal company use counts as commercial, so we cannot run it in
production ourselves.

## What DFlash2 is

Read from incoai/GLM-5.3-Flash-DFlash2 config + model card.
- **Size:** a 2.2 GB bf16 draft model with 5 non-causal transformer layers, Qwen3-style. hidden 4096, 32 heads /
  8 KV heads, intermediate 12288, sliding-window attention.
- **Input:** it reads the target's hidden states from 5 layers (5, 14, 24, 33, 42 of 45).
- **Block drafting:** it drafts a block of **8 tokens in one forward pass**. The positions start as a mask token
  (154856) and are filled in parallel ("block diffusion").
- **Selector:** it keeps the top-16 candidates per position, and a low-rank selector (rank 256) traces one coherent
  path through them. Two-tap dynamic convolutions (kernel 2, groups of 16) keep the end of the block from decaying.
- **Lossless:** the target verifies everything (greedy identical; sampling preserves the distribution).

Versus MTP: MTP drafts sequentially (k drafts = k dependent passes). A block drafter proposes 8 at once, so long
drafts are cheap.

## Option A: DFlash2 as an opt-in (non-commercial users)

- Our own inference code for the architecture.
- The user downloads the weights from HF and accepts the licence; we never ship them.
- Launcher label: "DFlash2 — only for non-commercial use".

Decision pending (the project rule at the time: no non-commercial components in our code).

## Option B: train our own, permissively licensed

1. **Data:** run the target over chat/code prompts and keep its own replies (self-distillation),
   with the hidden states of the 5 tap layers.
   - Storage is ~40 KB/token in bf16 (20 KB in fp8). Generate on the fly or keep ~50-100M tokens (1-4 TB).
2. **Train** the ~1B-parameter drafter.
   - Rough compute: 6 x params x tokens ≈ 6e18 FLOP per 1e9 tokens.
3. **Plug into our verify windows.** We already verify R ≤ 8 rows exactly (coupled drafts, constraint masks).

**Where the time goes:**
- **Data generation, not training, is the bottleneck.** Our replies are decode-bound, ~100-300 tok/s batched on
  2 Sparks, so 100M tokens takes ~4-12 days. A prefill-only variant over existing text runs at ~2,000 tok/s
  (1e9 tokens ≈ 6 days) but matches the target's own distribution less well.
- **Training:**
  - DGX Spark: BF16 dense ~100 TFLOPS measured, so ~1-2 days per 1e9 tokens at ~50% utilisation.
  - RTX 3090: ~35 TFLOPS BF16 with fp32 accumulation, so roughly 2.5-3x slower than a Spark. Its 24 GB also only
    just fits a 1B model with AdamW (~16 GB + activations; needs gradient checkpointing / small micro-batches).
  - Its 936 GB/s does not help: training is compute-bound.
  - It could train while the Sparks generate data (a pipeline), but it is not the faster trainer.
  - Rented datacentre GPUs (H100 class) would do the training in hours to a day or two.

**Payoff:**
- A drafter we own (Apache-2.0), tuned to our numerics, and trainable for GLM, Qwen3.8-Flash-Next and DeepSeek.
- Combine with copy (prompt-lookup) drafts for code/structured output.

**Risk:** DFlash2's training details are unpublished.

**Order:** after MTP depth ≥ 2 and copy drafts are tuned and measured.

## Plan (2026-10-15): option B, our own weights in the DFlash2 architecture

Decided by the speed goal. DFlash2 stays an opt-in for non-commercial users.

**Licences.**
- The target GLM-5.3-Flash is MIT, so training on its own outputs is allowed.
- Our weights are trained **from scratch**, never initialised or distilled from DFlash2's weights (CC BY-NC-ND:
  no derivatives).
- The architecture is the DFlash2 layout as implemented in our `engine/src/models/dflash2.cu`.

**Architecture: the DFlash2 layout, our weights.**
- Same tensor names and shapes as `dflash_config`: 5 non-causal layers (~1.05B parameters), taps 5/14/24/33/42
  (the mean of the 4 mHC streams, `tap_mean`), two-tap convs, top-16 selector with rank-256 codebooks.
- Frozen from the target: the embedding and lm_head.
- Hence the first milestone needs **no engine code**: `VE_DFLASH=<our dir>` loads it as is.
- Block 16 follows only once block 8 has matched DFlash2.

### 1. Data (running)

- Self-instruct nights with `r13_gen_run.sh` (router stopped).
  - Night 1: 550 samples, 2.77M tokens, all at max effort.
  - Night 2: 1290 samples, 3.09M tokens, effort mix max / high / low ≈ 50 / 30 / 20.
  - Together: 1840 samples, ~5.9M tokens; ~21 % Danish; 5 % (night 2) cut at 10,000 tokens.
- Goal: 10-20M tokens.
- `~/r13/dump` (VE_DUMP_PROMPTS) holds the rendered prompt text and the reply text with special tokens kept.
- The training ids are therefore a re-tokenisation:
  - exact for the prompt (the engine tokenised the same text);
  - the reply round-trips except for rare non-canonical BPE splits, which `r13_ids` counts and drops.

### 2. Features: taps from our own engine

- **`VE_TAP_DUMP=<dir>`** (new, small): during prefill of prompt + reply, write the 5 taps per row.
  - Format: fp8 e4m3 with a per-row scale, 20 KB/token, so 5.9M tokens ≈ 120 GB. chap has 1.5 TB free.
  - Hooks into `capture_taps`, which today only runs with a DFlash drafter loaded.
- **Top-16 logits** of the target per row (`r19_topk` tooling, ~100 B/token), for a KL term next to the
  cross-entropy on the sampled token.
- **Use our own numerics:** the taps come from the x3o quant we serve, not BF16. The drafter then learns the
  features it will see.
- **Cost:** prefill at ~1,800 tok/s on 2 Sparks, ~1 h per 6M tokens. It needs the router idle (or a night).

### 3. Training

- **Setup:** PyTorch in `nvcr.io/nvidia/pytorch:26.07-py3`. The recipe:
  - Random anchor positions per sequence. A block is the anchor's true token plus B-1 mask tokens.
  - The block attends to the context features before the anchor (window 2047).
  - Loss: CE + top-16 KL per position, with weights decaying along the block, so early positions count most for
    accept.
  - The selector trains jointly: a CE loss on the path through the top-16 candidates.
- **Compute:** one anchor per 4 positions × B=8 rows ≈ 2 row-passes per token.
  - 6 × 1.05e9 × 12M ≈ 8e16 FLOP per epoch over 6M tokens.
  - That is ~0.5-1 h per epoch on a Spark, so training is cheap; data is the bottleneck.
- **Memory:** ~17 GB for weights + AdamW plus activations. That fits a Spark only when the router has stopped GLM
  (120 GB per node).
- **Where:** decided at milestone 1.
  - Options: a router-idle afternoon on one Spark, a night shared with data generation, or the RTX 3090.
  - The 3090 needs ~120 GB of features moved and gradient checkpointing.

### Tools (2026-10-15)

- `engine/tools/r13_ids.py`: dumps to id lines (train / held-out 5 %, split by prompt hash).
- `engine/tools/r13_taps.sh`: a router-idle run that writes the ids, then `grun --multi --gen 1 --no-draft` with
  `VE_TAP_DUMP` per part.
- `engine/tools/r13_train.py`: the PyTorch drafter in the DFlash2 layout and the training loop.
  - Saves `model.safetensors` + `config.json` loadable with `VE_DFLASH`.
  - `--eval-only <dir>` scores any weights with the same forward on the held-out set. Run on DFlash2 it gives the
    baseline to beat and checks that our forward matches the spec (a wrong forward scores DFlash2 low). It is
    evaluation only and is never trained on.
  - `--selftest` checks shapes and masks on CPU.

### 4. Milestones and gates

1. **Block 8, drop-in.**
   - Train on ~6M tokens and load with `VE_DFLASH`.
   - Measure accept per position and tok/s against DFlash2 and MTP on held-out r13 prompts, per domain
     (prose / code / structured / tools; da / en).
   - **Gate:** prose accept ≥ DFlash2's, structured not worse.
   - If below: more data (10-20M), then longer training, before any engine work.
2. **Block 16.**
   - Make B a runtime parameter in `dflash2.cu` (graphs, rings, 16-row verify; 16 rows cost 98 ms).
   - Retrain at B=16 from milestone 1's weights.
   - **Gate:** faster than block 8 at KL ≤ 0.067.
3. **Retrain loop.** New nights add data, and the drafter retrains on the full set. Later, the router's own
   traffic (with consent) could be used.

### Risks

- **Data volume.** We will have ~5-10k conversations, little for a ~1B-parameter drafter.
  - Self-distillation makes each token count more.
  - If the gate fails on volume, a prefill-only pass over public text (~2,000 tok/s, taps + top-16 logits) can
    pre-train the drafter, then fine-tune on the self-generated replies.
- **Selector details are unpublished.** If our selector trails DFlash2's, the plain top-1 path is the fallback
  (the drafter's own argmax per position).
- **Tap numerics.** The taps come from x3o. A new quant changes them slightly, so retrain
  or fine-tune after a quant switch.

### Night 3 (2026-10-15/16): first training run, block 8

- **Features:**
  - Held-out: 196 sequences, 0.28M tokens, 5.8 GB, 3 min.
  - Training: 3431 sequences, 5.31M tokens, 102 GB, ~65 min.
  - All sequences matched their id lines.
- **Baseline: DFlash2 with our forward** on the held-out set, against the sampled replies:
  - mean accept 2.11;
  - top-1 per row 0.70 0.51 0.40 0.32 0.26 0.23 0.20.
  - A wrong forward would score near 0, so the forward matches the spec.
- **Our drafter from scratch** (1.17B parameters, 256 blocks per step, 1.65 s/step, ~12k steps ≈ 0.6 epoch):
  - Held-out accept: 0.17 (1k steps), 0.31 (3k), 0.45 (5k), 0.56 (7k), 0.66 (9k), 0.68 (10k), 0.697 (final,
    12,085 steps; top-1 per row 0.42 0.27 0.17 0.12 0.09 0.08 0.07). Weights: chip ~/r13/drafter.
  - Still rising, but far below DFlash2.
  - The training batches score ~0.9, the held-out set 0.68. The gap points to too little data for 1.2B parameters
    (or near-duplicate prompts in training).
- **Step profile** on chap (held-out taps; 1.5 s/step):

  | Part | Share |
  |---|---|
  | SDPA's dense-mask math path | ~45 % |
  | Casts / elementwise ops (fp32 → bf16, norms, RoPE, convs) | ~25 % |
  | GEMMs | 13-15 % (~100 TFLOPS while running) |
  | AdamW | ~10 % |

- **Fixes, measured on chap:**

  | Variant | s/step | Share of the start |
  |---|---|---|
  | Start | 1.5 | 100 % |
  | `--flex` (compiled flex_attention with a block mask) | 0.87 | 58 % |
  | + `--compile` (each layer) | 0.68 | 45 % |
  | + `--anchors 512 --seg 4096` (AdamW amortised) | 1.1 per 512 blocks = 0.55 per 256 | 37 % |

  That is ~2.7× faster in total. AdamW is now ~0.2 s per step. A larger batch or a cheaper optimiser state
  (bf16 / 8-bit) is next.

### Night 4 plan (2026-10-16)

- **Teacher distribution.** `VE_TAP_DUMP` also writes each row's final-normed hidden (`hfin.f16`, 8 KB/token).
  - `r13_train.py --kl` rebuilds the target's whole next-token distribution from it with the BF16 lm_head. It then
    trains on KL(target ‖ drafter): the hidden at a+i-1 gives the distribution for row i.
  - More signal per token than CE on the one sampled token, which matters with 5.3M tokens.
  - The held-out eval prints how often the teacher's top-1 equals the sampled token. This is an alignment check:
    it should be high, not ~0.
- **Run.** `r13_night.sh` (parametrised; the night-3 values are in its header):
  - features to `~/r13/feat2` (~160 GB);
  - `--flex --compile --anchors 512 --seg 4096 --kl 1.0 --ce 0.1`;
  - output to `~/r13/drafter2`, which holds the best held-out checkpoint (`last/` holds the latest).
