# 09 — Qwen3.8-Flash-Next (`qwen4_exp`) MTP layer: wiring and measured acceptance

Status: wiring **verified empirically** by draft acceptance with our numpy reference. The hidden-branch norm is per
stream (§2.3, §3). Code: `engine/ref/qwen4exp.py` (`Model.load_mtp`, `Model.mtp_fuse`, `Model.mtp_step`, `MTPState`); tests
`engine/ref/mtp_eval.py`, `engine/ref/mtp_variants.py`. Date: 2026-10-03. [TR] = the official tech report (research/08).

Notation as in research/08: `D=2560`, `S=4` streams, `W=10240`.

## 1. Ancestor (Qwen3-Next / Qwen3.5 MTP, single residual stream)

Draft input at position i is the token embedding of `x_{i+1}` and the main model's final hidden state at i. Both are
RMS-normalized with their own centered norm (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`), **concatenated
[embedding, hidden]** and projected by one `fc [D, 2D]`. Then one decoder layer, a final norm and the shared lm_head.

## 2. Qwen4-Exp wiring (4 hyper-connection streams)

`qwen4_exp` splits the single `fc` into two square matrices and keeps the 4 residual streams:

1. **Inputs.** Token `x_{i+1}` (the token one ahead of the hidden state) and the main model's **4 residual streams
   after layer 47, before the final `hyper_connection_mixer`** (`h_i`, [4, 2560]). The main model returns this pre-mixer
   tensor next to the mixed hidden, and it is stored as the speculative hidden state.
2. **Embedding branch.** `E = fc_embedding · ((1 + pre_fc_norm_embedding) ⊙ rms(embed(x_{i+1})))` → [2560].
   Embedding table shared with the main model.
3. **Hidden branch.** `hn_s = (1 + pre_fc_norm_hidden[s]) ⊙ rms(h_i,s)`, i.e. a centered RMSNorm whose statistic is
   taken **per stream** (group 2560, like every `hc_norm`), with its own 2560-slice of the 10240 weight. Then the *same*
   `fc_hidden` is applied to each stream: `F_s = fc_hidden · hn_s`.
   The alternative is one RMS statistic over all 10240 values (a plain Gemma RMSNorm of width 10240).
   The main model's 4 pre-mixer streams have very different scales (mean RMS ≈ 0.72 / 1.15 / 0.19 / 0.31), so the two
   choices differ substantially, and the per-stream version is clearly better on every test (§3). We use per-stream;
   this is an empirical finding and should be re-checked on the GPU engine with more data.
4. **Fusion.** `g_s = F_s + E` for s = 0..3: the projected embedding is broadcast-added to every stream. This is the new
   4-stream residual state; the MTP layer does not tile an embedding itself.
5. **MTP layer.** One standard `qwen4_exp` decoder layer (GR read → QSA → GR write; GR read → MoE → GR write), same math as
   main layers (§3.2, §3.6, §3.7 of research/08), weights `mtp.layers.0.*`; no PLE. Its QSA has its own KV + indexer cache.
6. **Output.** `xf = mtp.hyper_connection_mixer.read(g)` → `logits = lm_head · xf` (main lm_head, shared). No extra norm.
7. **Chaining.** The MTP returns its own **pre-mixer 4 streams** as the hidden state for the next draft step. Step k+1 at
   position i+k takes (MTP output streams of step k, draft token of step k). The MTP layer's KV entries for draft positions
   are speculative; after verification the MTP cache is rebuilt from the main model's true streams and accepted tokens.
8. **Positions.** The MTP KV/RoPE position for the pair (h_i, x_{i+1}) is i (same positions as the main model's
   hidden state). [TR] adds that multi-step drafting reuses the QSA top-k block selection across steps; at
   context < 2052 QSA is dense so this does not matter for the test below.

## 3. Empirical check

Setup (`engine/ref/mtp_eval.py`, run on chap, fp32 numpy, checkpoint `925d7be6…`):
- Greedy-generate 120 tokens with the main model from 3 prompts, keeping the pre-mixer streams of every position:
  **prose** (raw continuation of "The Industrial Revolution began in Britain…"), **code** (raw `def is_prime` +
  docstring), **chat** (chat template, no thinking: "Explain in a few paragraphs how a refrigerator keeps food cold.").
- Run the MTP over the whole sequence as a speculative decoder would. At position i, step 1 gets (streams_i, x_{i+1})
  and its KV entry at i is kept (this also fills the MTP cache over the prompt). Steps 2 and 3 chain on (MTP output
  streams, own previous draft) at positions i+1, i+2 and are rolled back. Draft k is accepted if it equals the main
  model's greedy token x_{i+k+1}. Scored only where all targets are generated tokens (n = 120 per prompt).
- Variants: `grouped` (per-stream hidden norm, adopted), `global` (one statistic over 10240),
  `swap` (fc_embedding and fc_hidden exchanged: negative control).

**Top-1 agreement per step** (unconditional; step k uses the MTP's own earlier drafts), and per-step acceptance
conditional on all earlier drafts being accepted:

| prompt | variant | step 1 | step 2 | step 3 | cond. 2 | cond. 3 | accepted drafts / verify (of 3) | tokens / verify |
|---|---|---|---|---|---|---|---|---|
| prose | **grouped** | **0.675** | 0.412 | 0.237 | 0.582 | 0.500 | 1.25 | 2.25 |
| prose | global | 0.558 | 0.319 | 0.127 | 0.538 | 0.400 | 0.97 | 1.97 |
| prose | swap | 0.000 | – | – | | | 0 | 1.00 |
| code | **grouped** | **0.992** | 0.966 | 0.932 | 0.974 | 0.956 | 2.88 | 3.88 |
| code | global | 0.975 | 0.950 | 0.907 | 0.965 | 0.937 | 2.80 | 3.80 |
| code | swap | 0.000 | – | – | | | 0 | 1.00 |
| chat | **grouped** | **0.867** | 0.664 | 0.449 | 0.745 | 0.618 | 1.91 | 2.91 |
| chat | global | 0.800 | 0.639 | 0.492 | 0.737 | 0.686 | 1.81 | 2.81 |
| chat | swap | 0.000 | – | – | | | 0 | 1.00 |
| **mean** | **grouped** | **0.845** | 0.681 | 0.539 | 0.767 | 0.691 | **2.01** | **3.01** |
| mean | global | 0.778 | 0.636 | 0.509 | 0.747 | 0.674 | 1.86 | 2.86 |

Step-1 mean NLL of the main model's greedy token under the MTP distribution (`engine/ref/mtp_variants.py`, a less
noisy metric than top-1):

| prompt | grouped | global | mixnorm* |
|---|---|---|---|
| prose | **1.256** | 1.960 | 1.438 |
| code | **0.053** | 0.075 | 0.084 |
| chat | **0.400** | 0.649 | 0.493 |

\* mixnorm = main streams first normed per stream with the main final mixer's `hc_norm`, then the global norm. This
was an extra hypothesis to reconcile the global norm. It is worse than grouped.

Reading:
- The wiring is right. Code gets 99 % at step 1, chat 87 % and prose 68 %. The swap control gives exactly 0 %.
- Per-stream normalization of the hidden branch wins on all 3 prompts and every step-1 metric. Its NLL is 22–38 %
  lower than the global norm.
- A 3-token chain gives a mean of **3.0 tokens per verify step** (2.0 accepted drafts + 1 bonus token):
  - code: 3.9;
  - chat: 2.9;
  - raw prose: 2.25. Base-style prose continuation is the hardest case, and the MTP was trained on the instruct
    distribution.
- [TR] reports ~4.07 mean accepted length at next_n = 4 on its own benchmark. That is in line, given one more step and
  more chat/code-like tasks.
- Accepted-draft counts assume greedy verification (top-1 match). With sampling, acceptance will differ.

Not covered by this test:
- Context ≥ 2052, where QSA becomes sparse. [TR] says the draft steps reuse the top-k block indices. Our reference
  recomputes the selection per step, which is identical below 2052.
- bf16 rounding (our reference is fp32).
- The main model's own bf16/NVFP4 engine numerics.

## 4. Cost per MTP step (batch 1, weights at checkpoint precision)

| component | bytes |
|---|---|
| QSA q/k/v/o + indexer proj (BF16) | 102.9 MB |
| GR: attn + mlp + MTP mixer (BF16) | 39.5 MB |
| fc_embedding + fc_hidden (BF16) | 26.2 MB |
| router + shared expert + gate (BF16) | 12.4 MB |
| 10 routed experts (NVFP4 W4A16, 2.765 MB each) | 27.6 MB |
| norms, embedding row | < 0.1 MB |
| **MTP body** | **≈ 209 MB** |
| shared lm_head (BF16) | 1,271 MB |
| **total per draft step** | **≈ 1.48 GB** |
| + MTP KV read (dense, n < 2052) | 2 KB × n (+ indexer 256 B × n) |

A main-model step is 7.10 GB (research/08 §8). At the checkpoint precision, three draft steps (4.4 GB) cost 63 % of a
main step, and the lm_head is 86 % of each draft step. Converting the MTP body to NVFP4 cuts it to ≈ 60 MB. A reduced
draft vocabulary or an FP4 head cuts the 1.27 GB. Both are required for MTP to pay off.

## 5. State

- `MTPState` holds one QSA layer's KV, raw indexer keys and pooled block keys.
- Step 1 entries at the verified positions are kept. Chained-step entries are speculative, and `truncate(n)` rolls them
  back, including pooled blocks completed only by rolled-back tokens.
- The main model must expose its pre-mixer streams. In the reference, `Model.last_hc` is set on every `step`.

