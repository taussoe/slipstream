# engine/ref — numpy reference for Qwen3.8-Flash-Next: results (2026-10-03, chip)

`qwen4exp.py` is a pure-numpy, float32, batch-1 decode reference built from research/08 (§3 op by op), checked against the
HF `qwen4_exp` code (used as a math reference only). Checkpoint: the NVFP4 checkpoint used at the time.

- **Weights.** Non-expert weights are dequantized to fp32 at load time: 17.2 GB in about 10 s when the page cache is warm.
- **Experts.** Routed experts are dequantized lazily, using 10 threads, into an LRU cache. Pass `--expert-cache-gb`; we used 32.
- **Embedding and n-gram rows.** These are read row by row from the safetensors files (`st.Checkpoint.rows`).
- **Dequantizer self-check.** At load time, the LUT dequantizers are checked bit for bit against `formats.py`.
- **PLE constants.** The hash multipliers and offsets are re-derived and asserted against the checkpoint.
- **Trace.** `--trace f.npz` stores every step, prefill included. Keys are `s{pos}.L{i}.{attn_in, attn_inject, attn_out, h_after_attn, mlp_in, mlp_inject, mlp_out, h_after_mlp, router_ids, router_w, moe_routed, moe_shared, gdn_beta, gdn_g, gdn_core, qsa_q/k/v, idx_score, n_attended, ple_rows, ple_emb, ple_gate, h_after_ple}`, plus `embed`, `final_hidden` and `logits`. A 64-step trace has 48k arrays and takes 0.56 GB.
- **Not implemented (TODO):** MTP (§5 is UNVERIFIED), vision, and 3-D mRoPE.

## Speed
- Decode runs at **0.28–0.34 tok/s** with a cold expert cache and partly cold page cache. With every expert cached, a step takes 0.34 s, so about 3 tok/s.
- The time goes to expert dequantization: about 8 ms per miss when threaded, and 480 experts per token.

## 1. Coherence (greedy)
- EN raw: "The Industrial Revolution began in Britain in the late eighteenth century, and" → "the first factories were built in the north of England. The textile industry was one of the earliest to adopt factory production, with cotton mills being established in towns such as Manchester and Liverpool. These factories used water power initially, but later steam engines"
- DA chat (no thinking; the reply is in Danish, translated here): "The capital of Denmark is **Copenhagen**. The city is known for its architecture, cycling culture, cosy atmosphere (hygge), the Tivoli amusement park and as a green, sustainable city.<|im_end|>"
- Code raw (`def is_prime(n: int) -> bool:` plus a docstring) → a correct 6k±1 trial-division body.

## 2. Perplexity
The passage is `data/ppl_passage.txt`: 447 tokens of original, Wikipedia-style English prose about Copenhagen that we wrote ourselves.

| variant | PPL |
|---|---|
| **correct** | **2.367** |
| `no_ple`: PLE n-gram injection skipped | 2.535 |
| `ple_hash_swap`: the two history tokens swapped in the hash | 2.749 |
| `no_norm_offset`: GR norm uses `w` instead of `1+w` | 757,893 |
| `gdn_decay_sign`: GDN decay uses `+g` | NaN (the state blows up) |

The PLE results show the n-gram rows are informative and our hashing is the right one: a wrong hash is worse than having no PLE at all. The ablations are opt-in flags (`--ablate`), so the default code path is unchanged.

## 3. Router sanity
This is the top-10 overlap between consecutive generated tokens, averaged over 48 layers.

| run | mean | first 12 layers | last 12 layers |
|---|---|---|---|
| EN prose | 0.370 | 0.253 | 0.441 |
| DA chat | 0.444 | 0.354 | 0.591 |
| code | 0.229 | 0.158 | 0.328 |

For comparison, the Phase-0 routing measurements gave prose 0.388/0.282/0.432 and code 0.347/0.271/0.403. Prose and chat match. Our code sample is a short, indentation-heavy function, unlike the Phase-0 code text, which is docstring-heavy. Its lower overlap is plausible, but it is worth re-checking on a longer code generation.

## Spec notes
- Every formula in research/08 §3 agreed with the HF code and the checkpoint. We found no errors.
- Resolved ambiguities:
  - Exact top-k tie order: we use a stable argsort, and `argpartition` + sort for the block top-512.
  - The fp32-vs-bf16 rounding points: we use fp32 everywhere, so HF's bf16 rounding is *not* emulated.
  - The order of the n-gram history update: it shifts after the hash.
- Untested: the sparse QSA path (p ≥ 2051) is implemented but has not been exercised, because all runs were under 500 tokens.
