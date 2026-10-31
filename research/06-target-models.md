# 06 — Target models: GLM-5.3-Flash, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash

Research date: 2026-10-02/03. All three names the user gave exist **exactly** as official releases:

| User wrote | Official name | Repo | Released |
|---|---|---|---|
| "GLM 5.3 Flash" | **GLM-5.3-Flash** (HF arch `Glm5NextForConditionalGeneration`, `model_type: glm5_next`) | https://huggingface.co/zai-org/GLM-5.3-Flash | 2026-08-25 |
| "Qwen3.8 Flash Next" | **Qwen3.8-Flash-Next** (HF arch `Qwen4ExpForConditionalGeneration`, `model_type: qwen4_exp`) | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | 2026-08-24/26 |
| "DeepSeek v4.1 Flash" | **DeepSeek-V4.1-Flash** (HF arch `DeepseekV41ForCausalLM`, `model_type: deepseek_v41`) | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | 2026-09-10 (paper arXiv 2609.19969, 2026-09-17) |

Do not mix up DeepSeek-V4.1-Flash with the older **DeepSeek-V4-Flash** (284B/13B, CSA+HCA hybrid; https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) or its `-0731` refresh. V4.1-Flash is a new architecture (Causal Encoder-Decoder) and about twice as large.

All three are **natively multimodal** (they ship a ViT). All three use a **4-stream widened residual** (mHC for GLM/DeepSeek, "Gated Residual" for Qwen). All three use **sparse attention with a lightning-indexer-style top-k selector**. GLM and Qwen pair it with **3:1 linear-attention hybrids**. Qwen and DeepSeek add **large hashed n-gram embedding tables** (Qwen "N-gram Embedding/PLE" 51B; DeepSeek "Engram" 196B). These tables take a lot of memory but very little bandwidth.

---

## 0. Comparison table

Values come from the config.json files unless marked. "(calc)" means my own arithmetic from the config. "(?)" means uncertain.

| | GLM-5.3-Flash | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash |
|---|---|---|---|
| Total params | 320B (card); HF safetensors count 321.3B | 125B main + 51B n-gram embedding + 4B MTP = **180B** in checkpoint | **552B backbone + 196B Engram** (HF count 763.2B incl. vision/DSpark) |
| Active / token | **18B** | **6B** (plus n-gram lookups) | **16B decode / 8B prefill** (CED) |
| Layers | 45 (+1 MTP) | 48 (+1 MTP) | 40 = 20 encoder + 20 decoder (+3-block DSpark drafter) |
| Hidden | 4096 | 2560 | 5120 |
| Vocab | 154,880 | 248,320 | 129,280 |
| Routed / shared / top-k | 288 / 1 / 8 | 512 / 1 / 10 | 384 / 1 / 6 |
| Expert FFN dim | 2048 (dense FFN 12288) | 640 (shared 640) | 2304 |
| Dense vs MoE layers | first 3 dense, 42 MoE | all 48 MoE (no dense listed) | all 40 MoE |
| Router | sigmoid, `noaux_tc` (aux-loss-free bias), routed scale 2.5, fp32 router | not stated in config (aux coef 0.001; Qwen3-Next lineage = softmax, unverified) | `sqrtsoftplus`, `noaux_tc`, routed scale 1.5, per-modality bias |
| Attention mix | 34 KDA (Kimi Delta Attention, linear) : 11 NoPE-MLA + DSA, pattern 3:1 | 36 Gated DeltaNet : 12 QSA (Qwen Sparse Attention, GQA), pattern 3:1 | SWA-128 in every layer + CSA2 global sparse latent attention (layers 0–1 SWA only) |
| Global-attn geometry | 64 heads, kv_lora 512, q_lora 1536, qk_nope 256, rope 0 (NoPE), v 256 | 24 Q / 2 KV heads, head_dim 256, partial rotary 0.25 (mRoPE), sigmoid output gate | 64 Q heads, 1 latent KV head of dim 512 (rope 64), q_lora 1280, grouped low-rank O (8 groups × 1024) |
| Sparse selector | DSA indexer 32×128, top-2048, K-pool ×4 compressed | indexer 4 Q heads/1 K head ×128, compress ×4, budget 2048 tokens (512 micro-blocks) | indexer 32×128, top-512; hierarchical candidate pool 2048 blocks × 8 = 16,384 positions |
| Linear-attn geometry | KDA 64 heads × 128, conv 4 | GDN 16 QK heads / 48 V heads × 128, conv 4, fp32 state | n/a |
| Residual | mHC ×4, Sinkhorn 20 | Gated Residual 4 branches, low-rank 320 | Single-Pass mHC ×4, Sinkhorn 20 |
| MTP / spec | 1 NextN layer (released) | 1 MTP layer (4B, released, trained multi-step) | DSpark: 3 blocks, 5 draft positions, Markov head; config `num_nextn_predict_layers: 3` |
| Context | card: 300K max (?); config `max_position_embeddings` 1,048,576; Z.ai materials say 1M | 262,144 native; YaRN ×4 → 1M | 1M (YaRN ×16 over 65,536 original) |
| Released precision | FP8 E4M3, 128×128 block (official); BF16 for non-converted modules | BF16 (official) + official FP8 (`Qwen3.8-Flash-Next-FP8`, 172.78 GiB) | routed experts **MXFP4** (E2M1 packed in I8) + rest FP8 E4M3 32×32 block UE8M0; Engram FP8; ~510 GB |
| NVIDIA NVFP4 checkpoint | `nvidia/GLM-5.3-Flash-NVFP4` | — | — |
| Global KV / token | ≈ 11 × 528 B ≈ 5.8 KB (FP8 latent + scale) + indexer ≈ 6 KB (calc) | ≈ 12 × 1 KB ≈ 12 KB FP8 (calc) | **890 B** (official, FP4 main KV), plus SWA FP8 ring buffer |
| Fixed per-seq state | KDA: 34 × 64 × 128 × 128 × 4 B ≈ **142 MB fp32** (calc) | GDN: 36 × 48 × 128 × 128 × 4 B ≈ **113 MB fp32** (calc) | SWA ring: 40 × 128 × ~0.6 KB ≈ 3 MB (calc) |
| Active bytes/token (realistic quant) | ≈ 13.8 GB (NVFP4 experts + FP8 rest) | ≈ 4.9 GB (NVFP4 experts + FP8 rest) | ≈ 11.3 GB native (MXFP4 + FP8); ≈ 7–10 GB at ~3-bit experts |
| Fits 1× Spark (128 GB)? | Only at ~2 bpw (~85 GB) | **Yes** at 4-bit experts (~72 GB), with the n-gram table on NVMe or in memory as FP8 | No |
| Fits 2× Spark (256 GB)? | **Yes** at ~4 bpw experts (~165–190 GB) | Yes, comfortably | **Only at ≤ ~3 bpw experts with Engram on NVMe** (native MXFP4 needs ~300 GB for the backbone) |

---

## 1. GLM-5.3-Flash (Z.ai / Zhipu)

Sources:
- config: https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json
- card: https://huggingface.co/zai-org/GLM-5.3-Flash
- transformers docs: https://huggingface.co/docs/transformers/en/model_doc/glm5_next

### 1.1 Size
- 320B total, 18B active (card). The HF safetensors count is 321.3B: 314.4B F8_E4M3, 6.93B BF16, 0.3M F32. The repo reports 656.7 GB "usedStorage". That is about 2× the FP8 weight size, so it probably includes history or extra files; the FP8 weights alone are ≈ 330 GB (?).
- (calc) Routed-expert params: 42 MoE layers × 288 × (3 × 4096 × 2048 = 25.17M) ≈ **304.5B**. Active routed + shared: 42 × 9 × 25.17M ≈ 9.5B. Non-expert active (attention, KDA, dense FFN in layers 0–2, mHC, lm_head) ≈ 8–8.5B. That gives the 18B.

### 1.2 Layer layout
- `num_hidden_layers: 45`. The `layer_types` pattern is `[linear, linear, linear, deepseek_sparse_attention] × 11 + linear`. That gives **34 KDA layers** (indices 0–2, 4–6, …, 44) and **11 MLA/DSA layers** (3, 7, …, 43).
- `mlp_layer_types`: layers 0–2 dense (`intermediate_size` 12288), layers 3–44 MoE.
- Vision: 24-layer ViT, hidden 1024, patch 14, 448 px, spatial merge 2.

### 1.3 Attention
- **KDA (Kimi Delta Attention, gated delta rule, Kimi-Linear style)**: `linear_attn_config` gives 64 heads, head_dim 128, short conv kernel 4, `gate_lower_bound: -5.0`.
  - (calc) Recurrent state per layer = 64 × 128 × 128 = 1.05M elements. At fp32 that is 4.2 MB/layer and ≈ 142 MB per sequence over 34 layers (71 MB at BF16).
  - Decode reads and writes this whole state every step: ≈ 0.28 GB of traffic per token at fp32. That is about 2% of weight traffic at batch 1, but it scales linearly with batch size.
- **MLA + DSA (DeepSeek Sparse Attention)** on 11 layers: `num_attention_heads: 64`, `kv_lora_rank: 512`, `q_lora_rank: 1536`, `qk_nope_head_dim: 256`, `qk_rope_head_dim: 0`, `v_head_dim: 256`, `mla_use_nope: true`.
  - This is **NoPE MLA**: there is no RoPE component in the latent cache, so the KDA layers supply positional information.
  - FP8 latent cache: ≈ 528 B/token/layer (latent + scale).
  - (calc) Global KV ≈ 11 × 528 B ≈ 5.8 KB/token.
  - Z.ai's claim against GLM-5.3: 3.01× less attention compute and 4.44× smaller KV cache.
- **DSA lightning indexer**: `index_n_heads: 32`, `index_head_dim: 128`, `index_topk: 2048`, `index_kpool: 4` with `index_kpool_compress: true`, `index_kpool_always_select_tail: true`, `indexer_rope_interleave: true`, `index_share_for_mtp_iteration: true`.
  - The K-pool feature compresses indexer keys 4× along the sequence (pooled block selection). This is new compared with GLM-5 and DeepSeek-V3.2 DSA. The exact semantics (?) are only in the reference code.
- No sliding window and no attention sinks in the config.
- **mHC**: `hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-6` (DeepSeek-V4-style Manifold-Constrained Hyper-Connections, 4 residual streams).

### 1.4 MoE
- 288 routed, 1 shared, top-8, `moe_intermediate_size: 2048`.
- `scoring_func: sigmoid`, `topk_method: noaux_tc` (aux-loss-free bias), `n_group: 1`, `topk_group: 1`, `norm_topk_prob: true`, `routed_scaling_factor: 2.5`, `moe_router_dtype: float32`, `swiglu_limit: 10.0` (clamped SwiGLU).

### 1.5 MTP
- `num_nextn_predict_layers: 1`. The weights are released.
- Optional drafter: the **DFlash2** block-diffusion drafter (`incoai/GLM-5.3-DFlash2`, https://huggingface.co/incoai/GLM-5.3-DFlash2; opt-in, non-commercial licence).

### 1.6 Context and position
- Card states "maximum context length of 300,000 tokens". Config `max_position_embeddings: 1048576`.
- Treat **300K as validated and 1M as supported (?)**.
- No RoPE/YaRN block: MLA is NoPE and KDA is position-implicit.

### 1.7 Precision and releases
- The official checkpoint is **FP8 E4M3, dynamic activation, 128×128 weight blocks** (`quant_method: fp8`). `modules_to_not_convert` includes `attn_mha`, `attn_mqa`, `dt_bias`, `hyper_connection`, `lm_head`, `mapping_proj`, `embed_tokens`, and others, which stay BF16.
- No official INT4/NVFP4 from Z.ai. **`nvidia/GLM-5.3-Flash-NVFP4`** (NVIDIA ModelOpt) exists: 43.76 GiB/rank at TP4, so about 175 GiB total.
- Indexer gates, KDA recurrence weights and mHC mixers must stay at source precision, about 1 GB.

### 1.8 Kernels GLM-5.3-Flash needs
1. KDA chunked prefill and fused recurrent decode, including the short causal conv.
2. NoPE sparse-MLA decode over a 512-latent FP8 cache: absorbed weights, 64 heads, head 256.
3. DSA lightning indexer with K-pool compression, plus top-2048 select.
4. Sigmoid noaux_tc router with top-8 of 288.
5. FP8 block-128 or FP4 grouped MoE GEMV/GEMM.
6. Fused mHC: 4-stream mixing plus Sinkhorn-normalized coefficients.
7. NextN/MTP draft loop.

---

## 2. Qwen3.8-Flash-Next (Alibaba Qwen)

Sources:
- config: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json
- card: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- GitHub: https://github.com/QwenLM/Qwen3.8-Flash-Next
- blog: https://qwen.ai/blog?id=qwen3.8-flash-next (JS-rendered; content not retrievable here)

Note: the HF architecture is called **Qwen4Exp**. This model previews the Qwen4 architecture.

### 2.1 Size
- **125B main model + 51B n-gram embedding + 4B MTP = 180B** in the checkpoint. HF counts 179,999,981,424 BF16 params; the BF16 repo is 360 GB (335.28 GiB).
- **6B activated** per token.
- (calc) Routed experts: 48 × 512 × (3 × 2560 × 640 = 4.915M) ≈ **120.8B**. Active routed + shared: 48 × 11 × 4.915M ≈ 2.6B. Non-expert ≈ 3.4B, which includes the lm_head (248,320 × 2560 = 0.64B).

### 2.2 Layer layout
- 48 layers: `12 × (3 × (Gated DeltaNet → MoE) → 1 × (QSA → MoE))`, with `full_attention_interval: 4`. That is **36 GDN + 12 QSA** layers.
- Every layer is MoE.
- Vision: 27-layer ViT, hidden 1152, patch 16.

### 2.3 Attention
- **Gated DeltaNet**: `linear_num_key_heads: 16`, `linear_num_value_heads: 48`, key/value head dim 128, conv kernel 4, `mamba_ssm_dtype: float32`.
  - (calc) State = 48 × 128 × 128 fp32 = 3.1 MB/layer, so ≈ **113 MB per sequence**.
- **QSA (Qwen Sparse Attention)**: GQA with 24 Q heads and 2 KV heads, `head_dim: 256`, `partial_rotary_factor: 0.25`, interleaved mRoPE (sections 11/11/10), `rope_theta: 1e7`, `output_gate_type: sigmoid` (gated attention).
  - Selection works at the micro-block level. Indexer: `indexer_n_heads: 4`, `indexer_kv_heads: 1`, `indexer_head_dim: 128`, `indexer_compress_ratio: 4`, `indexer_budget: 2048` (card: "512 blocks or 2048 tokens").
  - (calc) FP8 KV = 2 heads × 256 × 2 = 1 KB/token/layer, so ≈ 12 KB/token globally.
- No sliding window or sinks listed.
- **Gated Residual**: `hc_count: 4`, `hc_lowrank: 320` (4 residual branches with low-rank gating; similar in spirit to mHC but a different formula).
- **N-gram Embedding ("PLE")**:
  - Config: `ngram_size: 3`, `heads_per_ngram: 8`, `ngram_vocab_size_base: 20,000,000`, `ple_embed_dim: 2560`, `ple_layer_ids: [2]`, `ple_conv_kernel_size: 4`, `split_ngram_parts: 128`.
  - That is 51B params, injected at layer 2 (bigram + trigram hashing).
  - Per-token reads are a few KB (?) — a handful of hashed rows. So the table is a **capacity** problem, not a bandwidth problem.

### 2.4 MoE
- 512 routed, 1 shared, top-10. Expert dim 640, shared dim 640. `router_aux_loss_coef: 0.001`.
- The config has no `scoring_func` field. The routing function is **unverified**; Qwen3-Next used softmax with top-k normalisation.

### 2.5 MTP
- 1 hybrid MTP layer (full attention, 4B params). It is "trained with multi-steps" and released in the checkpoint.

### 2.6 Context
- 262,144 native. YaRN `factor 4.0` with `original_max_position_embeddings 262144` gives 1M.

### 2.7 Precision and releases
- Official: **BF16** and **FP8** (`Qwen/Qwen3.8-Flash-Next-FP8`, 172.78 GiB).
- Slipstream builds its own NVFP4 prequantization from the official BF16 checkpoint (research/08 §2).

### 2.8 Kernels Qwen3.8-Flash-Next needs
1. GDN chunk and fused-recurrent kernels with GQA-style 16 → 48 head expansion and conv1d.
2. QSA: indexer with ×4 compressed keys, micro-block top-k over a 2048-token budget, then sparse GQA attention with head_dim 256 and sigmoid output gate.
3. Partial interleaved mRoPE.
4. Top-10-of-512 MoE with tiny 640-wide experts. Grouped GEMV efficiency is hard here: each expert matrix is only 2560 × 640.
5. Gated-residual fused kernel.
6. Hashed n-gram embedding gather (from host or NVMe).
7. MTP.

---

## 3. DeepSeek-V4.1-Flash

Sources:
- config: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json
- card: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- paper: https://arxiv.org/abs/2609.19969 (I read the full text)
- news: https://api-docs.deepseek.com/news/news260910/

### 3.1 Size
- **552B backbone + 196B Engram**. Active: **16B per token in decode** (all 40 layers) and **8B in prefill** (encoder only, because of CED).
- HF repo: 510.3 GB, 48 shards. Dtype counts: F8_E4M3 204.0B, I8 557.2B (packed FP4; HF's count for packed tensors is ambiguous (?)), BF16 2.0B.
- (calc) Routed experts: 40 × 384 × (3 × 5120 × 2304 = 35.39M) ≈ **543.6B**, which is almost the whole backbone. Active experts: 40 × 7 × 35.39M ≈ 9.9B. Non-expert active ≈ 6B: attention ~125M/layer × 40 plus lm_head 0.66B.

### 3.2 Architecture (paper §2, §4.2.1)
- **Causal Encoder-Decoder (CED)**, YOCO-inspired. Layers 0–19 are the encoder and 20–39 the decoder.
  - Decoder global KV is projected from the final encoder hidden state H_{L/2}, using layer-specific W_KV and W_Z.
  - Prefill only needs the encoder (plus an n_win-token decoder replay), which roughly halves prefill compute.
- **SWA (window 128) in every layer.** Layers 0–1 use SWA only.
- **CSA2** global sparse attention:
  - Encoder layers 2–19 use compression m=2, in 3 groups of 6. Each group has 1 **Full** layer and 5 **Reuse** layers.
  - Decoder layers use m=1 (no compression), in 5 groups of 4. The first group is 1 Full + 3 Reuse. The other four are 1 **Reindex** + 3 Reuse.
  - Config `kv_source_layer_ids: [2, 8, 14, 20]`, `index_source_layer_ids: [2, 8, 14, 20, 24, 28, 32, 36]`.
  - Geometry: 64 Q heads, head_dim 512 (latent, rope 64), 1 KV head (MQA over the latent), q_lora 1280. Output is a grouped low-rank projection with `o_groups: 8` and `o_lora_rank: 1024`.
  - Indexer: 32 heads × 128, top-512, FP4 (MXFP4, trained with QAT) indexer Q/K.
  - **Hierarchical Sparse Indexer** in the decoder: the first Full layer scores everything and builds a candidate pool of 2048 blocks × 8 = 16,384 positions. Reindex layers then score only that pool.
  - There is **no HCA** any more ("pure CSA2").
- **FP4 main KV cache**: E2M1 with one E4M3 scale per 16 channels and no global scale (NVFP4-like), learned with QAT. Global KV is **890 B/token**. The SWA KV stays FP8.
- **Single-Pass mHC**: ×4 streams, 20 Sinkhorn iterations. The deployment kernel "Mega-mHC" in DeepGEMM reaches the (n+1)d read/write lower bound.
- **Engram**: 2 modules at layers 1 and 14. Each uses n-gram orders {2, 3, 4}, 8 hash heads, ~16M-entry prime-sized tables and 2048 dims per order. The tables are FP8.
  - Addressing is deterministic, so lookups can be prefetched from host memory (RDMA in DeepSeek's deployment).
  - (calc) Per-token reads ≈ 2 modules × 3 orders × 2048 B ≈ 12 KB, which is negligible bandwidth. Capacity is ~196 GB.
- **DSpark** speculative decoding replaces MTP in pre-training:
  - 3 transformer blocks with SWA 128.
  - One forward pass produces base logits for 5 draft positions. A Markov head (rank 256) models dependencies between draft tokens, and a confidence head drives dynamic verification length.
  - Config: `dspark_block_size: 5`, `dspark_n_routed_experts: 128`, `dspark_num_experts_per_tok: 3`, `num_nextn_predict_layers: 3`.
  - The weights are in the main repo; a separate `DeepSeek-V4-Flash-DSpark` exists for V4.
- **MoE**: 384 routed + 1 shared, top-6, dim 2304, every layer. `scoring_func: sqrtsoftplus`, `noaux_tc`, separate bias for image and text tokens, `routed_scaling_factor: 1.5`, `swiglu_limit: 10`.
- **Context**: 1M, YaRN factor 16 over 65,536, rope_theta 10,000, `compress_rope_theta` 160,000. Sparse attention was trained from scratch at 64K.

### 3.3 Precision and releases
- Native mixed precision: **routed experts MXFP4** (OCP; two E2M1 values packed per byte, stored as I8). Everything else is FP8 E4M3 with 32×32 blocks and UE8M0 scales (`weight_block_size: [32, 32]`, `scale_fmt: ue8m0`). The Engram tables are FP8.

### 3.4 Kernels DeepSeek-V4.1-Flash needs
1. CSA2 sparse latent MQA decode: 64 heads × 512 latent, FP4 KV dequant, concatenated with a 128-token FP8 SWA window. Full, Reindex and Reuse modes, with cross-layer KV/index sharing.
2. Indexer with MXFP4 Q/K, top-512, and a hierarchical block-max candidate pool.
3. CED plumbing: decoder KV projected from the encoder output, and SWA bounded replay.
4. Grouped low-rank O-projection.
5. MXFP4 (or re-quantized) grouped MoE with sqrtsoftplus router.
6. Single-pass mHC.
7. Engram hash and gather with tokenizer compression.
8. DSpark drafter (MoE 128/top-3, Markov head, confidence-scheduled verify).
9. Vision ViT with 2D-RoPE.

---

## 4. Decode bandwidth math

Assumptions:
- 273 GB/s per Spark at 85% → **232 GB/s usable per node**, or **464 GB/s across 2 nodes** with perfect TP/EP bandwidth aggregation.
- Batch-1 decode is bandwidth-bound: tok/s ≈ usable BW ÷ bytes read per token.
- Comms latency is ignored here; see §5.4.
- Bytes per param: BF16 2, FP8 ≈ 1.0 (block scales ~1–3%), MXFP4 ≈ 0.53, NVFP4 ≈ 0.5625, ~3 bpw ≈ 0.375.

| Model | Active split (calc) | Precision scheme | Weight bytes/token | + state/KV reads (ctx 64K / 256K) | 1 Spark ceiling | 2 Spark ceiling (TP/EP) |
|---|---|---|---|---|---|---|
| GLM-5.3-Flash | 9.5B expert + ~8B other | all FP8 (official) | ~17.5 GB | KDA 0.28 GB (fp32 r+w) + DSA top-2048 × 528 B × 11 ≈ 12 MB + indexer scan ≈ 23 MB / 92 MB | n/a (no fit) | 26 tok/s (does not fit 256 GB anyway) |
| | | NVFP4 experts + FP8 rest | ~13.4 GB | +0.3 GB | (no fit) | **~34 tok/s** |
| | | ~4-bit everything (EXL3/NVFP4 incl. attention) | ~10 GB | +0.3 GB | (no fit) | ~45 tok/s |
| | | ~2 bpw experts + 4-bit rest (fits 1 Spark) | ~6.9 GB | +0.3 GB | ~32 tok/s | — |
| Qwen3.8-Flash-Next | 2.6B expert + ~3.4B other | BF16 | 12 GB | GDN 0.23 GB (fp32 r+w) + QSA 2048 × 1 KB × 12 ≈ 25 MB | 19 | 38 |
| | | FP8 (official) | ~6 GB | +0.25 GB | 37 | 74 |
| | | NVFP4 experts + BF16 rest | ~8.3 GB | +0.25 GB | 27 | 54 |
| | | NVFP4 experts + FP8 rest | ~4.9 GB | +0.25 GB (0.12 with BF16 state) | **~45** | **~90** |
| | | 4-bit everything | ~3.4 GB | +0.15 GB | ~65 | ~130 |
| DeepSeek-V4.1-Flash | 9.9B expert + ~6B other | native MXFP4 experts + FP8 rest | ~11.3 GB | KV: 38 layers × (512 sel × ~300 B + 128 SWA × ~600 B) ≈ 9 MB; indexer full scans ≈ 12 MB (64K) / 50 MB (256K); Engram ~12 KB | (no fit) | (no fit) ~41 |
| | | ~3 bpw experts + FP8 rest | ~9.7 GB | +0.03 GB | (no fit) | **~48 tok/s** |
| | | ~3 bpw experts + ~4.5 bpw rest | ~7.1 GB | +0.03 GB | (no fit) | ~65 tok/s |

Footprints, calc incl. ~3% scales (memory needed, not bandwidth):
- **GLM**:
  - FP8 ≈ 330 GB → no fit.
  - NVFP4 experts + FP8 rest ≈ 304.5 × 0.5625 + 17 ≈ **188 GB** → fits 2× Spark with ~50–60 GB left for KV, state, activations and CUDA. NVIDIA's NVFP4 checkpoint is ≈ 175 GiB.
  - ~2 bpw ≈ 85 GB → 1× Spark.
- **Qwen**:
  - FP8 ≈ 173 GiB.
  - NVFP4 experts + FP8 rest ≈ 68 + 4 + 51 (n-gram FP8) ≈ 123 GB, or **~72 GB with the n-gram table on NVMe/mmap**. That fits 1× Spark.
- **DeepSeek**:
  - Native ≈ 510 GB.
  - Backbone with MXFP4 experts ≈ 288 + 8 ≈ **~296 GB** → no fit in 256 GB even with Engram fully on NVMe.
  - ~3 bpw experts ≈ 204 + 8 ≈ **212 GB** + Engram on NVMe → fits 2× Spark with ~40 GB headroom.
  - Global KV at 890 B/token means 1M context costs only ~0.9 GB.

### Caveat: speculative decoding on MoE at batch 1
Verifying k draft tokens activates up to k × top-k distinct experts per layer. Weight bytes per verify step therefore grow almost linearly with k for routed experts; only the non-expert part is amortised.

Speedup from MTP/DSpark at batch 1 is roughly (accepted+1) × bytes_1 / bytes_verify. It is much less than for dense models, especially for Qwen, where top-10 of 512 tiny experts gives low overlap.

Structured text (high acceptance, shared experts) therefore gains much more than prose.

---

## 5. Implications for Slipstream on 2× DGX Spark serving these three models

### 5.1 Memory budget: the three models cannot be co-resident
- Unified memory is 2 × ~121.7 GiB usable.
- Realistic 4-bit-class footprints: GLM ~165–190 GB, Qwen ~72 GB (+51 GB n-gram if resident), DeepSeek ~200–212 GB (≤3 bpw) + 196 GB Engram on NVMe.
- **Only Qwen + (GLM at ~3.5 bpw) can be co-resident**, and even that is tight once KV/state pools are added.
- The engine needs **fast model hot-swap**: mmap'd, pre-laid-out weight files on each node's NVMe (~100 GB per node per model at a few GB/s gives roughly 15–40 s swaps). Alternatively, pin Qwen permanently and swap GLM or DeepSeek into the remaining space.
- Design the weight format so each node loads only its own TP shard.

### 5.2 Must-have kernels (ranked by how many targets need them)
1. **Block-scaled 4-bit grouped MoE GEMV/GEMM for sm_121** (NVFP4/MXFP4 E2M1 with UE8M0/E4M3 scales, plus ~3-bit codebook/EXL3-style for DeepSeek), with fused SwiGLU-clamp(10), routing-weight scaling and the shared expert.
   - Needs top-k routers for sigmoid (GLM), sqrtsoftplus (DeepSeek) and softmax-or-unknown (Qwen), all with `noaux_tc` bias.
   - This kernel carries 40–70% of the bytes. It has to be built for GB10's mma.sync-class tensor cores. **Verify** the sm_121 FP4 MMA instruction availability against the hardware docs.
2. **Lightning-indexer + top-k selection** (DSA/QSA/CSA2 variants):
   - FP8/FP4 low-dim dot products over all compressed keys, then radix/bitonic top-k (2048 or 512).
   - GLM needs K-pool ×4. DeepSeek needs the hierarchical candidate-pool mode. Qwen selects micro-blocks.
   - At 256K–1M context this scan dominates attention cost, so make it bandwidth-optimal.
3. **Sparse latent / GQA attention decode over gathered indices**:
   - GLM: NoPE MLA, latent 512, 64 heads, absorbed.
   - DeepSeek: MQA latent 512 with FP4 KV dequant plus a 128-token SWA concat, and Reuse/Reindex cross-layer sharing.
   - Qwen: GQA 24/2, head 256, sigmoid gate, partial mRoPE.
   - One templated "gather-then-flash-decode" kernel family can cover all three.
4. **Delta-rule recurrent kernels**:
   - KDA (GLM, 64 heads × 128²) and GDN (Qwen, 48 V heads × 128², 16 QK heads).
   - Needs a chunked prefill (WY/UT transform) and a fused recurrent decode that keeps the state in fp32 (or validated BF16), plus causal conv1d (k=4).
   - With multi-token verify (MTP), the state has to be checkpointed or rolled back per draft position.
5. **Fused hyper-connection kernels**: mHC with Sinkhorn (GLM, DeepSeek single-pass variant) and Qwen's low-rank gated residual. They are small but run every layer; fuse them with RMSNorm and FP8/FP4 activation quantisation.
6. **Hashed n-gram embedding gather** (Qwen PLE, DeepSeek Engram). Addressing is deterministic, so prefetch from NVMe/page cache a layer or two ahead. Keep the tables out of HBM-equivalent memory.
7. **Speculative decoding**: MTP (GLM 1 layer, Qwen 1 layer) and DSpark (DeepSeek: block-parallel 5-token drafter, Markov head, confidence-scheduled verify). Optionally support the DFlash2 drafter for GLM (opt-in).
8. Vision towers (all three) — lower priority unless multimodal serving is required.

### 5.3 Quantization per model (for 256 GB)
- **GLM-5.3-Flash**:
  - Routed experts at NVFP4 (or ~4 bpw codebook).
  - Attention, KDA projections and dense FFN at FP8. Keep KDA gates/`dt_bias`, indexer gates and mHC mixers at source precision.
  - MLA KV in FP8 (~528 B/token/layer); NVFP4 KV is optional for very long contexts.
  - KDA state: fp32 to start; test BF16.
  - About 175–190 GB in total, so it fits on 2 nodes.
- **Qwen3.8-Flash-Next**:
  - NVFP4 experts + FP8 everything else. Not BF16 dense parts: they are bandwidth-worse than official FP8.
  - N-gram table FP8 on NVMe/mmap. FP8 QSA KV. BF16 GDN state is an option.
  - About 72 GB, so it fits on **one** node. For the fastest batch-1 it can still run TP2 across both.
- **DeepSeek-V4.1-Flash**:
  - Native MXFP4 experts do **not** fit, so re-quantise routed experts to ~3 bpw: trellis/codebook (EXL3-like) or a mixed scheme with 2-bit for low-traffic experts.
  - Keep the FP8 32×32 attention path and FP4 KV as trained.
  - Engram FP8 on NVMe with prefetch.
  - About 200–212 GB. Quality impact is uncertain.
  - Alternative: drop vision and DSpark weights to save a few GB.

### 5.4 Parallelism across the two Sparks
- Interconnect: ConnectX-7 200 Gb/s RoCE, ~25 GB/s, with per-collective latency of ~10–30 µs through NCCL (to be verified on our own setup).
- At batch 1, a TP2 all-reduce of one hidden vector (4–10 KB) is latency-bound. That costs ~2 all-reduces per layer, or ≈ 90–100 collectives per token, ≈ 1.5–3 ms/token.
  - Against a ~22–30 ms/token budget for GLM and DeepSeek, that is acceptable.
  - Against ~11 ms for Qwen it is significant (~20%).
  - Slipstream should use a **low-latency one-shot all-reduce over RDMA**, avoid NCCL ring setup, and fuse the attention-out and MoE-out reductions where the math allows (e.g. reduce once after attention plus MoE with a parallel-residual trick — only valid if exact; with mHC it is not trivially valid).
- **Recommendation per model**:
  - **GLM-5.3-Flash: TP2.**
    - Shard MLA by Q heads (64 → 32). Replicate the 512-latent KV cache, which is small.
    - Shard KDA by head (64 → 32, so the state is split too) and the DSA indexer by head (32 → 16, partial scores all-reduced before top-k, or replicate the indexer: ~1.3 GB of weights, cheap).
    - Shard experts TP-style (split each expert's FFN dim 2048 → 1024) so both nodes read exactly half the active bytes. EP2 has random load imbalance at batch 1: 8 experts split 2 ways, so the slower node often reads 5–6 of 8, roughly a 25–40% loss.
    - EP2 can win at large batch (fewer, larger collectives); make TP vs EP for experts a runtime choice.
  - **Qwen3.8-Flash-Next**:
    - Either **single-node (TP1)**, leaving the second Spark free for another model, with a ~45 tok/s ceiling;
    - or **TP2** for latency, with a ~90 tok/s ceiling and ~60–70 realistically after comms.
    - TP by GDN heads (16/48 → 8/24) and QSA heads (24 Q → 12, 2 KV → 1 per node: clean).
    - Experts: TP-split 640 → 320 hurts GEMV efficiency on tiny matrices. EP2 is acceptable here because top-10 of 512 balances better (expected max of 10 split 2 ways ≈ 6.2, about 24% overhead). **Benchmark both.**
  - **DeepSeek-V4.1-Flash: TP2** is required for capacity anyway.
    - Shard 64 Q heads → 32. Replicate the single latent KV head (890 B/token, trivially small).
    - Shard the indexer by heads. Split the grouped O-proj by groups (8 → 4).
    - Experts TP-split (2304 → 1152) to keep batch-1 balance (top-6 under EP2 would be badly imbalanced).
    - Engram tables can be sharded by hash head across the two nodes' NVMe, as DeepSeek does with its "sharded Engram embedding tables".
    - CED allows an interesting option: **PP by encoder/decoder halves** for prefill-heavy agent workloads (node A runs encoder prefill while node B decodes). For batch-1 decode, PP halves the ceiling, so keep TP for decode.
- **PP in general**: use it only to fit capacity, or for throughput with many concurrent streams. At batch 1 a token traverses both nodes serially, so the ceiling is the single-node number (232 GB/s ÷ total bytes). Not recommended for any of the three in the latency-oriented case.

### 5.5 Theoretical batch-1 decode ceilings (no speculation, 85% of 273 GB/s per node, comms ignored)
| Model | Recommended quant | Bytes/token | 1 Spark | 2 Sparks (TP2) | After ~2 ms/token comms (est.) |
|---|---|---|---|---|---|
| GLM-5.3-Flash | NVFP4 experts + FP8 rest | ~13.7 GB | — (no fit) | **~34 tok/s** | ~32 |
| GLM-5.3-Flash | all ~4-bit | ~10.3 GB | — | ~45 | ~41 |
| Qwen3.8-Flash-Next | NVFP4 experts + FP8 rest | ~5.1 GB | **~45 tok/s** | **~90 tok/s** | ~75 |
| DeepSeek-V4.1-Flash | ~3 bpw experts + FP8 rest | ~9.7 GB | — | **~48 tok/s** | ~44 |
| DeepSeek-V4.1-Flash | ~3 bpw experts + ~4.5 bpw rest | ~7.1 GB | — | ~65 | ~58 |

With MTP/DSpark at batch 1, expect roughly 1.3–2× on top of these for prose/code, and more for highly structured output. As explained in §4, routed-expert bytes scale with the number of verified tokens, so speculative gains are smaller than on dense models.

### 5.6 Open questions and uncertainties to resolve before implementation
- GLM-5.3-Flash validated context (300K on the card vs 1M in config and Z.ai materials) and the exact K-pool indexer semantics: read the Z.ai reference modeling code / transformers `glm5_next`.
- Qwen3.8-Flash-Next router scoring function (not in config) and exact PLE lookup byte count: read `modeling_qwen4_exp.py`.
- DeepSeek-V4.1-Flash quality at ≤3 bpw experts. This decides whether 2× Spark is viable for this model at all.
- sm_121 support for block-scaled FP4 MMA. Plan to own every kernel.
- The paper's inference repo (`inference/model.py`, `kernel.py` in the DeepSeek HF repo) is the authoritative reference for CSA2/CED/Engram/DSpark semantics. Port from it.
