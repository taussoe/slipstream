# 08 — Qwen3.8-Flash-Next (`qwen4_exp`): decode forward-pass specification

Status: implementation spec for Slipstream Phase 1 (1 Spark, batch-1 decode; official `Qwen/Qwen3.8-Flash-Next` BF16 checkpoint with our NVFP4 prequantization).
Date: 2026-10-03.

**Sources.** Every fact here comes from one of these:
- **[CFG]** the official `Qwen/Qwen3.8-Flash-Next` `config.json`, `generation_config.json`, `tokenizer_config.json` and `chat_template.jinja`.
- **[CKPT]** safetensors headers and bytes, read and checked with our own numpy scripts.
- **[HF]** the official Hugging Face transformers code `src/transformers/models/qwen4_exp/{modular,modeling,configuration}_qwen4_exp.py` (main branch, fetched 2026-10-03).
- **[CARD]** the official model card.
- **[TR]** the official tech report (`QwenLM/Qwen3.8-Flash-Next/tech_report.pdf`).

Items marked **UNVERIFIED** are not established by these sources.

Notation: `D=2560` (hidden), `S=4` (residual streams), `W=S·D=10240` (wide stream), `p` = 0-indexed position of the current token. `x·Wᵀ` uses the PyTorch `nn.Linear` convention: a weight is `[out, in]`, so `y[n] = Σ_k W[n,k]·x[k]`.

---

## 1. config.json

The official `config.json` has `model_type: "qwen4_exp"` and `architectures: ["Qwen4ExpForConditionalGeneration"]`. The values below are from its `text_config` [CFG].

| field | value | notes |
|---|---|---|
| vocab_size | 248,320 | embed and lm_head both padded to this |
| hidden_size D | 2560 | |
| num_hidden_layers | 48 | `full_attention_interval: 4`: index i is `full_attention` (= QSA, "indexed_attention" in HF) when (i+1)%4==0, i.e. layers 3,7,…,47. That gives 36 GDN + 12 QSA |
| rms_norm_eps | 1e-6 | every RMSNorm |
| hidden_act | silu | MLPs and the GDN conv activation |
| tie_word_embeddings | false | separate `lm_head.weight` |
| num_attention_heads / num_key_value_heads / head_dim | 24 / 2 / 256 | GQA group = 12 |
| attention_bias | false | |
| rope_parameters | theta 1e7, partial_rotary_factor 0.25 → rotary dim 64, `mrope_interleaved: true`, `mrope_section [11,11,10]`, rope_type default | |
| max_position_embeddings | 262,144 | |
| output_gate_type | sigmoid | GDN gated norm. QSA always uses a sigmoid output gate |
| linear_num_key_heads / linear_num_value_heads | 16 / 48 | GDN; V:QK ratio 3 |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 | |
| linear_conv_kernel_dim | 4 | |
| mamba_ssm_dtype | float32 | GDN recurrent state |
| num_experts / num_experts_per_tok | 512 / 10 | `norm_topk_prob` is absent from the config, so the HF default **True** applies |
| moe_intermediate_size / shared_expert_intermediate_size | 640 / 640 | `intermediate_size: 12288` exists but is unused by the text model |
| hc_count / hc_lowrank | 4 / 320 | Gated Residual |
| indexer_n_heads / indexer_kv_heads / indexer_head_dim | 4 / 1 / 128 | |
| indexer_budget / indexer_compress_ratio | 2048 / 4 | block budget 512 |
| ple_layer_ids | [2] | **one-indexed** → decoder layer index 1 (tensor prefix `layers.1.ple`) |
| ple_embed_dim / ple_conv_kernel_size | 2560 / 4 | |
| ngram_size / heads_per_ngram | 3 / 8 | 16 heads (8 bigram + 8 trigram) |
| ngram_vocab_size_base / make_ngram_vocab_size_divisible_by / split_ngram_parts | 20,000,000 / 128 / 128 | `seed` absent → HF default 1234 |
| eos_token_id (text_config) | 248044 (`<|endoftext|>`) | used by the PLE hash. Generation EOS is a separate list (§6) |
| mtp | `{hybrid: true, layer_types: [full_attention], num_hidden_layers: 1, rope_theta: 1e7, mtp_use_hidden_state_from_layer: null}`, `mtp_use_dedicated_embeddings: false` | |

Derived dimensions:

| | value |
|---|---|
| GDN key_dim = value-of-q/k width | 16·128 = 2048 |
| GDN value_dim | 48·128 = 6144 |
| GDN conv_dim (qkv) | 2·2048 + 6144 = 10240 |
| QSA q_proj out | 24·256·2 = 12288 (query + gate) |
| QSA k/v out | 2·256 = 512 |
| QSA o_proj in | 24·256 = 6144 |
| indexer index_qk_proj out | (4+1)·128 = 640 |
| GR wide W | 4·2560 = 10240 |
| n-gram head dim | 2560/16 = 160 |
| n-gram rows | Σ16 primes = 320,001,446 → padded to 320,001,536 = 128 shards × 2,500,012 |
| expert params | 3·640·2560 = 4,915,200 |

---

## 2. Checkpoint inventory (official BF16 + our NVFP4 prequantization)

The official `Qwen/Qwen3.8-Flash-Next` checkpoint is BF16 (360 GB). Our prequantization (`engine/tools/prequant_qwen4exp.py`) quantizes the routed experts (main and MTP) and the n-gram table to NVFP4 and copies everything else as stored (BF16 / I64, the vision tower too). The official checkpoint stores each layer's experts fused (`gate_up_proj [512, 1280, 2560]`, gate rows first; `down_proj [512, 2560, 640]`); the prequantization splits them into per-expert tensors (§2.3).

### 2.1 Size by component (prequantized snapshot) [CKPT]

| component | size | format |
|---|---|---|
| routed experts (48×512) | 67.95 GB | NVFP4 |
| n-gram table (layer 1) | 28.80 GB | NVFP4 |
| GDN projections (36 layers) | 2.087B params | BF16 |
| Gated Residual (97 modules) | 1.281 GB | **BF16** |
| lm_head | 1.271 GB | **BF16** |
| embed_tokens | 1.271 GB | BF16 |
| QSA attn + indexer (12 layers) | 0.617B params | BF16 |
| shared experts | 0.236B params | BF16 |
| routers | 0.126 GB | BF16 |
| PLE dense (key/value proj, norms, conv) | 0.066 GB | BF16 |
| MTP routed experts | 1.416 GB | NVFP4 (W4A16) |
| MTP dense | 0.181 GB | BF16 |

### 2.2 Global / non-layer tensors

| name | dtype | shape |
|---|---|---|
| `model.language_model.embed_tokens.weight` | BF16 | [248320, 2560] |
| `lm_head.weight` | BF16 | [248320, 2560] |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | BF16 | [10240] |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | BF16 | [320, 10240] |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | BF16 | [10240, 320] |

There is no separate final `norm.weight`. The final mixer's group-RMSNorm is the final norm.

### 2.3 Every layer (GR + MoE), shown for layer 0 (identical for all 48)

| name (prefix `model.language_model.layers.0.`) | dtype | shape |
|---|---|---|
| `attn_hyper_connection.hc_norm.weight` | BF16 | [10240] |
| `attn_hyper_connection.input_mix_weight_down.weight` | BF16 | [320, 10240] |
| `attn_hyper_connection.input_mix_weight_up.weight` | BF16 | [10240, 320] |
| `attn_hyper_connection.block_inject_weight.weight` | BF16 | [4, 10240] |
| `mlp_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight` | BF16 | same as above |
| `mlp.gate.weight` (router) | BF16 | [512, 2560] |
| `mlp.shared_expert_gate.weight` | BF16 | [1, 2560] |
| `mlp.shared_expert.gate_proj.weight` | BF16 | [640, 2560] |
| `mlp.shared_expert.up_proj.weight` | BF16 | [640, 2560] |
| `mlp.shared_expert.down_proj.weight` | BF16 | [2560, 640] |
| `mlp.experts.{E}.gate_proj.weight` | U8 | [640, 1280] (K=2560 packed) |
| `mlp.experts.{E}.gate_proj.weight_scale` | F8_E4M3 | [640, 160] |
| `mlp.experts.{E}.gate_proj.weight_scale_2` | F32 | [] (shared by gate and up) |
| `mlp.experts.{E}.up_proj.*` | same as gate_proj | |
| `mlp.experts.{E}.down_proj.weight` / `weight_scale` / `weight_scale_2` | U8 / F8 / F32 | [2560, 320] / [2560, 40] / [] |

E = 0..511. The expert rows are our prequantization; the rest is stored as in the official checkpoint. One expert takes 2,764,812 bytes: 3×(819,200 packed + 102,400 scales) + 3×4 bytes of `weight_scale_2`.

There are **no** `input_layernorm` / `post_attention_layernorm` tensors. The GR read replaces pre-norm ([TR] §2.2: "GR also replaces the block's pre-normalization").

### 2.4 Gated DeltaNet layer (layer 0; all 36 GDN layers alike)

| name (prefix `…layers.0.linear_attn.`) | dtype | shape |
|---|---|---|
| `in_proj_qkv.weight` | BF16 | [10240, 2560] |
| `in_proj_z.weight` | BF16 | [6144, 2560] |
| `in_proj_a.weight` | BF16 | [48, 2560] |
| `in_proj_b.weight` | BF16 | [48, 2560] |
| `out_proj.weight` | BF16 | [2560, 6144] |
| `conv1d.weight` | BF16 | [10240, 1, 4] |
| `A_log` | BF16 | [48] |
| `dt_bias` | BF16 | [48] |
| `norm.weight` | BF16 | [128] |

### 2.5 QSA attention layer (layer 3; layers 3,7,…,47 alike)

| name (prefix `…layers.3.self_attn.`) | dtype | shape |
|---|---|---|
| `q_proj.weight` | BF16 | [12288, 2560] |
| `k_proj.weight` | BF16 | [512, 2560] |
| `v_proj.weight` | BF16 | [512, 2560] |
| `o_proj.weight` | BF16 | [2560, 6144] |
| `q_norm.weight`, `k_norm.weight` | BF16 | [256] |
| `indexer.index_qk_proj.weight` | BF16 | [640, 2560] |
| `indexer.q_layernorm.weight`, `indexer.k_layernorm.weight` | BF16 | [128] |

### 2.6 PLE / n-gram (layer 1 only)

| name (prefix `…layers.1.ple.`) | dtype | shape |
|---|---|---|
| `ple_embedding.ngram_embedding.shard_{0..127}.weight` | U8 | [2500012, 80] (160 FP4 values/row; BF16 [2500012, 160] in the official checkpoint) |
| `ple_embedding.ngram_embedding.shard_{0..127}.weight_scale` | F8_E4M3 | [2500012, 10] |
| `ple_embedding.ngram_embedding.shard_{0..127}.weight_scale_2` | F32 | [] (power of two per shard) |
| `ple_embedding.layer_multipliers` | I64 | [3] |
| `ple_embedding.ngram_heads_vocab_sizes` | I64 | [16] |
| `ple_embedding.ngram_heads_offsets` | I64 | [16] |
| `key_proj.weight` | BF16 | [10240, 2560] |
| `value_proj.weight` | BF16 | [2560, 2560] |
| `norm_key.weight`, `norm_query.weight`, `norm_conv.weight` | BF16 | [10240] each |
| `conv1d.weight` | BF16 | [10240, 1, 4] |

All 128 shards have exactly 2,500,012 rows. Global row r maps to `shard = r // 2500012` and `local = r % 2500012`.

### 2.7 MTP (prefix `mtp.`)

| name | dtype | shape |
|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | BF16 | [2560] |
| `mtp.pre_fc_norm_hidden.weight` | BF16 | [10240] |
| `mtp.fc_embedding.weight` | BF16 | [2560, 2560] |
| `mtp.fc_hidden.weight` | BF16 | [2560, 2560] |
| `mtp.hyper_connection_mixer.{hc_norm [10240], input_mix_weight_down [320,10240], input_mix_weight_up [10240,320]}` | BF16 | |
| `mtp.layers.0.{attn,mlp}_hyper_connection.*` | BF16 | as in §2.3 |
| `mtp.layers.0.self_attn.{q_proj [12288,2560], k_proj [512,2560], v_proj [512,2560], o_proj [2560,6144]}.weight` | **BF16** | |
| `mtp.layers.0.self_attn.{q_norm,k_norm}.weight` | BF16 | [256] |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | BF16 | [640, 2560] |
| `mtp.layers.0.self_attn.indexer.{q,k}_layernorm.weight` | BF16 | [128] |
| `mtp.layers.0.mlp.gate.weight` | BF16 | [512, 2560] |
| `mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj.weight` | BF16 | [640,2560]/[640,2560]/[2560,640] |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | BF16 | [1, 2560] |
| `mtp.layers.0.mlp.experts.{E}.{gate,up,down}_proj.{weight,weight_scale,weight_scale_2}` | NVFP4 (W4A16) | as main experts |

MTP has no embedding or head of its own: `mtp_use_dedicated_embeddings: false`.

### 2.8 Quantization formats

Our prequantization makes the routed experts (main and MTP) and the n-gram table NVFP4. Everything else is BF16 as stored: embed, lm_head, GR, routers, shared experts, shared_expert_gate, norms, conv, A_log/dt_bias, the GDN/QSA projections, PLE projections, the whole MTP dense path. The main routed experts run W4A4 with activation scales from our own calibration (`convert_qwen4exp.py --calib`); the MTP experts run W4A16.

**NVFP4 (experts and n-gram table).** `weight` is U8 `[N, K/2]`, row-major. Byte `j` of row `n` holds element `k=2j` in the **low nibble** (bits 0–3) and `k=2j+1` in the **high nibble**. A nibble is FP4 e2m1 with bit 3 as the sign and magnitude codes 0..7 → {0, 0.5, 1, 1.5, 2, 3, 4, 6}. `weight_scale` is FP8 e4m3 `[N, K/16]`, plain row-major. It is **not swizzled** in the snapshot; any 128×4 tensor-core swizzle is our own repack. `weight_scale_2` is an FP32 scalar per tensor (one per expert projection): `weight_scale_2 = max|W| / (6·448)`.

    W[n,k] = e2m1(nibble[n,k]) · e4m3(weight_scale[n, k//16]) · weight_scale_2

The expert `input_scale` = activation amax · headroom / (6·448). It is the activation global scale for W4A4 and is **not needed for W4A16 decode**.

**MXFP8** (the prefill copies of the main layers' dense projections, quantized from BF16 by `convert_qwen4exp.py`). `weight` is F8_E4M3 `[N, K]`. `weight_scale` is U8 `[N, K/32]` holding a UE8M0 exponent:

    W[n,k] = e4m3(weight[n,k]) · 2^(weight_scale[n, k//32] − 127)

**BF16 norms are stored centered** for every `Qwen4ExpTextRMSNorm`: the HF init is zeros and the forward uses `(1 + w)`. Checkpoint means: GR `hc_norm` −0.06/−0.11, `q_norm` 0.28, indexer norms −0.04, PLE norms −0.11, `mtp.pre_fc_norm_embedding` −0.76. The **exception** is the GDN gated norm `linear_attn.norm.weight` (mean 0.967), which is applied as plain `w` [HF `Qwen4ExpTextRMSNormGated`, init ones] [CKPT].

Other magnitudes (layer 0) [CKPT]:
- `A_log` ∈ [−3.58, 5.06], so A = e^A_log ∈ [0.028, 158].
- `dt_bias` ∈ [−8, 2.53].
- GDN conv weights std 0.025.
- Embedding row RMS ≈ 0.003; lm_head row RMS ≈ 0.017.
- n-gram row RMS ≈ 0.008.

---

## 3. Decode forward pass (one token `t` at position `p`)

Source: [HF] modeling/modular code unless noted. "→bf16" marks where HF rounds to the model dtype (bf16). Everything else listed as fp32 is fp32 in HF.

### 3.0 Common operators

**RMSNorm (centered, optionally grouped)** — `Qwen4ExpTextRMSNorm(dim, group_size)`:

    x32 = float32(x)
    if group: view x32 as [dim/group, group]
    y = x32 · rsqrt(mean(x32², over last axis) + 1e-6)      # per group
    out = bf16( y · (1 + float32(w)) )

Grouped (group=2560) on W=10240 means each of the 4 streams is normalized separately, each with its own 2560-slice of `w`.

**GatedRMSNorm (GDN output only)**:

    o = bf16( float32(x)·rsqrt(mean(x²)+1e-6) ) · w ;  o = bf16( float32(o) · sigmoid(float32(z)) )

The weight is `w` itself, not `1+w`, and the activation is sigmoid (`output_gate_type`).

**SwiGLU MLP**: `down( silu(gate·x) ⊙ (up·x) )`.

**RoPE (text-only)**:
- `inv_freq[j] = 1e7^(−2j/64)` for j = 0..31, so θ_j = p·inv_freq[j]. cos/sin are built in fp32, then →bf16.
- The vector is `cat(θ, θ)` over 64 dims, applied to the **first 64 dims** of a head with `rotate_half`: element i pairs with i+32 (NeoX style, *not* interleaved pairs):

      r[i]    = x[i]·cos θ_i − x[i+32]·sin θ_i
      r[i+32] = x[i+32]·cos θ_i + x[i]·sin θ_i     (i < 32)

- Dims 64..head_dim pass through.
- mRoPE: `recomposition_frequencies` uses the T section for freq index j unless j%3==1 and j<33 (H) or j%3==2 and j<30 (W). For text tokens T=H=W=p, so this **reduces exactly to 1-D RoPE with position p**. Position ids for a text-only sequence are `arange + past_seen_tokens`. With images, positions are 3-D (out of Phase-1 scope).

### 3.1 Embedding

    e = embed_tokens[t]                      # [2560] bf16
    h = [e, e, e, e]                         # [10240]; stream s occupies h[s·2560:(s+1)·2560]

### 3.2 Gated Residual (GR) — read and write ([HF] `Qwen4ExpTextGatedResidual`, [TR] Eq. 30–34)

Each layer has two GR modules (`attn_hyper_connection`, `mlp_hyper_connection`). Each has `hc_norm [10240]`, `Wd = input_mix_weight_down [320, 10240]`, `Wu = input_mix_weight_up [10240, 320]` and `Wi = block_inject_weight [4, 10240]`.

    hn   = GroupRMSNorm_2560(h; hc_norm)                 # [10240] bf16
    m    = silu( (Wd · hn) / 4 )                         # [320]
    G    = sigmoid( Wu · m )                             # [10240] elementwise read gate
    x    = (1/4) Σ_s G_s ⊙ hn_s                          # [2560] block input (mean over streams)
    s    = 2 · sigmoid( (Wi · hn) / 4 )                  # [4] write gates
    y    = Block(x)                                      # attention/GDN or MoE output [2560]
    h_s ← h_s + s_s · y        for s = 0..3              # h is the UN-normalized input

HF runs these linears in bf16, i.e. bf16 outputs from fp32 accumulation. The inject gate `s` is computed from the same `hn` *before* the block runs.

The final mixer (`hyper_connection_mixer`, no `block_inject_weight`) produces only `x`, and that is the final hidden state fed to lm_head.

Per GR module this reads 3.28M + 3.28M + 41K + 10K params. There are 97 modules, about 0.64B params and **1.28 GB BF16 per token**.

[TR] says the residual state "supports FP8 storage" with almost no quality loss. HF keeps it in bf16.

### 3.3 Decoder layer order ([HF] `Qwen4ExpTextDecoderLayer`)

    if layer has PLE (layer index 1):  h = h + PLE(h, tokens)        # §3.4
    x, s = GR_attn.read(h);  y = GDN(x) or QSA(x);  h += s ⊗ y
    x, s = GR_mlp.read(h);   y = MoE(x);            h += s ⊗ y

After layer 47: `xf = GR_mixer.read(h)` → `logits = lm_head · xf` (BF16 [248320, 2560], untied, no softcap, no extra norm).

### 3.4 PLE / n-gram embedding (layer index 1, `ple_layer_index` 0)

**Hashing** ([HF] `Qwen4ExpTextNGramEmbedding`; constants verified against [CKPT]):
- `EOS_ple = 248044` (text_config `eos_token_id`; **not** `<|im_end|>`).
- History is the previous 2 token ids, initialized to `[EOS_ple, EOS_ple]`.
- For the current token, take `x0 = t` and for k = 1,2 take `x_k = token at p−k` if **none** of the tokens at positions p−k..p−1 equals EOS_ple; otherwise `x_k = EOS_ple`. This is an n-gram reset at `<|endoftext|>`.
- Multipliers M = `layer_multipliers` = [23703573157769, 20109073645365, 8052911324071]. These equal `2·(splitmix64((1234 + 0x9E3779B97F4A7C15·(i+1)) mod 2⁶⁴) mod half)+1` with `half = ((2⁶³−1)//248320)//2`.
- `bigram = (x0·M0) XOR (x1·M1)` and `trigram = bigram XOR (x2·M2)`, in int64. No overflow occurs, because M < 2⁶³/vocab by construction, so all values are ≥ 0.
- Head sizes (primes): [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]. Offsets are the prefix sums: [0, 20000003, 40000026, …, 300001275].
- Rows: `row_h = (bigram mod size_h) + off_h` for h = 0..7, and `row_h = (trigram mod size_h) + off_h` for h = 8..15.
- Lookup: `emb = concat_{h=0..15} dequant_nvfp4(table[row_h])` → [2560] (160 per head, head-major). That is 16 rows × 90 B = **1,440 B per token** from the 28.8 GB table.

The hashes depend only on token ids, so the row gather can be issued on the CPU and prefetched before layer 1 runs. [TR] places PLE at layer 2 "allowing host-memory prefetching to overlap with the computation of the first layer".

**PLE layer** ([HF] `Qwen4ExpTextPLELayer`):

    K  = GroupRMSNorm_2560(key_proj · emb; norm_key)      # [10240] = 4 streams
    V  = value_proj · emb                                 # [2560]
    Q  = GroupRMSNorm_2560(h; norm_query)                 # [10240]
    g_s = <K_s, Q_s> / sqrt(2560)                         # one scalar per stream
    g_s = sign(g_s) · sqrt(max(|g_s|, 1e-6))
    gv_s = sigmoid(g_s) · V                               # [10240]
    n   = GroupRMSNorm_2560(gv; norm_conv)                # [10240]
    c   = silu( depthwise_conv(n; conv1d.weight [10240,1,4], dilation=3, causal) )
    h  += gv + c

Causal dilated conv at time t, per channel j: `c_t[j] = Σ_{i=0..3} w[j,0,i] · n_{t−9+3i}[j]`, i.e. taps at t−9, t−6, t−3, t. The state is the last **9** rows of `n` (zeros at the start). The PLE also carries the 2-token id history (§4).

### 3.5 Gated DeltaNet block (input x [2560] from GR read)

([HF] `Qwen4ExpTextGatedDeltaNet`, decode path `causal_conv1d_update` + `torch_recurrent_gated_delta_rule`)

    qkv = in_proj_qkv · x            # [10240] → bf16
    z   = in_proj_z · x              # [6144] = 48 heads × 128
    b   = in_proj_b · x              # [48]
    a   = in_proj_a · x              # [48]
    # short conv, kernel 4, depthwise, no bias, state = previous 3 qkv rows [10240×3]
    u[c] = silu( Σ_{i=0..3} conv1d.weight[c,0,i] · win[c,i] ),  win = [state(3 cols), qkv]   (taps t−3..t)
    state ← last 3 columns of win
    q = u[0:2048] → [16,128];  k = u[2048:4096] → [16,128];  v = u[4096:10240] → [48,128]
    beta = sigmoid(b)                                     # bf16 in HF, then fp32
    g    = −exp(float32(A_log)) · softplus(float32(a) + dt_bias)    # fp32, ≤ 0
    # GQA expansion: V-head h uses QK-head h // 3  (repeat_interleave(3))
    q̂ = q / sqrt(Σq² + 1e-6) · 128^−0.5 ;  k̂ = k / sqrt(Σk² + 1e-6)     # fp32 (eps inside the sum)
    for each V-head h (S_h ∈ R^{128×128} fp32, indexed [k_dim, v_dim]):
        S_h ← exp(g_h) · S_h
        mem = S_hᵀ k̂_h                    # [128]_v : Σ_i S[i,j] k̂[i]
        δ   = (v_h − mem) · beta_h
        S_h ← S_h + k̂_h ⊗ δ               # S[i,j] += k̂[i] δ[j]
        o_h = S_hᵀ q̂_h                     # [128]
    o_h = GatedRMSNorm(o_h, z_h; norm.weight [128] shared across heads)   # per 128-dim head
    y = out_proj · concat(o_0..o_47)       # [2560]

In closed form: `S_t = e^{g}(I − β k kᵀ) S_{t−1} + β k vᵀ` (k ⊗ v convention, S is [dk, dv]) and `o = S_tᵀ q̂`. The qkv channel order is contiguous `[q(16·128) | k(16·128) | v(48·128)]` with no per-head interleave. The conv runs over all 10240 channels including v.

### 3.6 QSA block (input x [2560])

([HF] `Qwen4ExpTextAttention` + `Qwen4ExpTextQSAIndexer`; [TR] Eq. 12–16)

**Main projections:**

    qg = q_proj · x  → view [24, 512]:  q_h = qg[h, 0:256], gate_h = qg[h, 256:512]
    q_h = RMSNorm_256(q_h; 1+q_norm) ; k = RMSNorm_256(k_proj·x → [2,256]; 1+k_norm) ; v = v_proj·x → [2,256]
    q_h, k = RoPE(·, p)   (first 64 of 256 dims)
    append k, v to the KV cache at position p

So the q_proj row layout per head is [256 query rows, 256 gate rows]. Head h occupies rows h·512 … h·512+511.

**Indexer:**

    iq = index_qk_proj · x → [640]:  iq_h = iq[h·128:(h+1)·128] (h=0..3), ik_raw = iq[512:640]
    iq_h = RoPE( RMSNorm_128(iq_h; 1+q_layernorm), p )        # first 64 of 128 dims
    append ik_raw (un-normalized, un-rotated) to the indexer key cache
    n_vis = p + 1 (cache now holds 0..p);  nb = floor(n_vis / 4)    # complete blocks
    for each complete block b (tokens 4b..4b+3):
        kb = bf16(mean_fp32(ik_raw[4b..4b+3]))
        kb = RoPE( RMSNorm_128(kb; 1+k_layernorm), 4b )       # block-start position
    score_b = ( Σ_{h=0..3} relu( <iq_h, kb> ) ) / sqrt(128)    # fp32
    sel = topk(score, min(512, nb))                            # block ids
    tokens = ∪_{b∈sel} {4b..4b+3}  ∪  {4·nb … p}               # tail = incomplete block (0–3 tokens), always kept

**Attention over the selected token set T (|T| ≤ 2048 + 3):**

    for q-head h (kv-head = h // 12):  a = softmax_fp32( (q_h · K_T) / 16 ) ;  o_h = a · V_T
    o = concat(o_h) ⊙ sigmoid(concat(gate_h))                  # [6144]
    y = o_proj · o                                              # [2560]

**Short-context rule.** If nb ≤ 512, i.e. p+1 < 2052, topk selects every complete block and the tail is the rest, so attention is **exactly dense causal**. For decode this holds for every p ≤ 2050. Above that, attention is sparse with ≤ 512 blocks + tail. The pooled key of a block never changes once the block is complete, so it can be computed once at completion and cached (§4). The indexer itself must still score *all* nb blocks each step.

Ties and rounding: HF scores in fp32. Selection is a discrete choice, so we should score in fp32 to match. Topk tie order is UNVERIFIED (irrelevant except at exact ties).

### 3.7 MoE block (input x [2560])

([HF] `Qwen4ExpTextSparseMoeBlock`, `TopKRouter`, `Experts`)

    logits = gate.weight · x                          # [512]; bf16 linear in HF
    P = softmax_fp32(logits)                          # softmax, not sigmoid
    (w_i, e_i) = top10(P);  w_i ← w_i / Σ_10 w        # norm_topk_prob = True; then →bf16
    routed = Σ_i w_i · down_e( silu(gate_e·x) ⊙ up_e·x )      # experts NVFP4, 2560→640→2560
    shared = sigmoid(shared_expert_gate · x) · down_s( silu(gate_s·x) ⊙ up_s·x )   # 640
    y = routed + shared

HF (and the official checkpoint) fuse `gate_proj` and `up_proj` as `gate_up_proj [E, 1280, 2560]` with gate rows first. Our prequantized snapshot stores them per expert as separate tensors.

### 3.8 Head

`xf = GR_mixer.read(h)` [2560] → `logits = lm_head · xf` [248320]. Sampling is in §6.

### 3.9 Where fp32 is required (from HF)

- All RMSNorm statistics and the `(1+w)` multiply.
- GDN: `g` (A_log, softplus), q/k L2 norms, the recurrent state and recurrence, the gated-norm statistics and sigmoid(z).
- Router softmax and top-k renormalization.
- Indexer block-key pooling mean and indexer scores.
- Attention softmax.
- RoPE angles (cos/sin are cast to bf16 afterwards).

Matmul outputs, residual streams, the KV cache and conv states are bf16 in HF.

---

## 4. Per-sequence state

| state | per layer | layers | dtype (HF) | total | update per token |
|---|---|---|---|---|---|
| GDN recurrent S | 48×128×128 | 36 | fp32 (`mamba_ssm_dtype`) | 113.2 MB | read + write in full (§3.5) |
| GDN conv window | 10240×3 | 36 | bf16 | 2.2 MB | shift in the new qkv row |
| PLE conv window | 10240×9 (normed `gv`) | 1 | bf16 | 184 KB | shift |
| PLE token history | 2 ids | 1 | int64 | — | shift |
| QSA KV | K,V: 2 heads×256 per token | 12 | bf16 | 2 KB/token/layer → 24 KB/token | append at p |
| Indexer raw keys | 128 per token | 12 | bf16 | 256 B/token/layer | append; only needed until the block completes (≤ 3 kept) if pooled keys are cached |
| Indexer pooled block keys | 128 per 4 tokens (normed + roped) | 12 | bf16 in HF (fp32 option) | 64 B/token/layer | add 1 entry every 4th token |
| MTP KV + indexer | as one QSA layer | 1 | bf16 | 2.3 KB/token | |

KV at 262K context: 12 × 2 KB × 262,144 = 6.4 GB (bf16). Pooled keys add 0.2 GB.

Per-step attention reads at context n:
- p < 2052: dense, 2 KB × n per layer.
- Otherwise: ≤ 2051 selected tokens × 2 KB = 4.2 MB per layer, plus scoring all n/4 pooled keys (n·64 B per layer; 16.8 MB per layer at 262K).

At long context, **indexer scoring traffic exceeds sparse KV traffic** once n > ~131K.

Speculative/verification rows: the GDN state is a function of the whole prefix, so rejected draft rows must not commit S or the conv windows. The same applies to the KV/indexer appends and the PLE history. That is our own design concern, not covered by HF.

---

## 5. MTP layer

**Status (2026-10-03): wiring VERIFIED.** See research/09-qwen4exp-mtp.md for the wiring and the acceptance test.
It is implemented as `Model.mtp_step` in `engine/ref/qwen4exp.py`.
- Step-1 top-1 agreement: 0.85 (code 0.99, chat 0.87, prose 0.68).
- 3-step chain: 3.0 tokens per verify.
- `pre_fc_norm_hidden` is applied **per stream**, which measured clearly better than a global 10240-wide statistic.
- The "UNVERIFIED wiring" paragraph below is superseded by research/09.

What is verified:
- 1 layer, "hybrid", attention type `full_attention`, which [TR] says is replaced with QSA, matching the checkpoint's `indexer` tensors.
- "Trained with multi-steps" [CARD].
- It reuses the main `embed_tokens` and `lm_head` (`mtp_use_dedicated_embeddings: false`; no MTP head tensors).
- [TR]: MTP attention is QSA, and multi-step MTP **reuses the top-k block indices across speculative steps** (following GLM). Mean accepted length is ~4.07 under 4-step speculation (the report's benchmark, Tab. 4). The decode benchmark uses next_n = 4, i.e. 3 MTP steps.
- HF transformers does **not** implement MTP (`_keys_to_ignore_on_load_unexpected = ["^mtp.*"]`).

Tensor structure (§2.7) is one GR-wrapped QSA + MoE layer, plus:
- an input stage `pre_fc_norm_embedding [2560]`, `pre_fc_norm_hidden [10240]`, `fc_embedding [2560,2560]`, `fc_hidden [2560,2560]`;
- an output `hyper_connection_mixer`.

**UNVERIFIED wiring (no source):** by the naming convention shared with Qwen3-Next/Qwen3.5 MTP, the draft for position p+1 most likely takes:
- `emb = RMSNorm(embed(t_{p+1}); 1+pre_fc_norm_embedding)`;
- `hn = GroupRMSNorm_2560(h_streams(p); 1+pre_fc_norm_hidden)`, where `pre_fc_norm_hidden` has 10240 entries, so it normalizes the main model's **4 residual streams before the final mixer**, not the mixed hidden;
- some combination `fc_embedding·emb + fc_hidden·hn_s` per stream with shared weights, producing 4 streams;
- then the MTP layer → MTP mixer → shared lm_head.

The exact combination must be confirmed by an official source (e.g. an official Qwen release of MTP code) or empirically: pick the variant with the highest draft acceptance against the main model's greedy tokens.

At stored precision (BF16 dense, NVFP4 experts) one MTP step reads about:
- 103 MB of BF16 attention;
- 39 MB of GR;
- 26 MB of fc;
- 12 MB of router + shared expert;
- 27.6 MB of experts;
- **1.27 GB of lm_head**.

A reduced draft vocabulary or a requantized head is therefore essential.

---

## 6. Sampling, tokenizer, chat template

- Tokenizer: `Qwen2Tokenizer` (byte-level BPE, `tokenizer.json`), `add_bos_token: false`, no BOS. Vocab 248,320 (padded; the highest special id seen is 248076).
- Special ids:

  | id | token |
  |---|---|
  | 248044 | `<|endoftext|>` (pad; PLE EOS) |
  | 248045 | `<|im_start|>` |
  | 248046 | `<|im_end|>` (tokenizer `eos_token`) |
  | 248053 / 248054 | `<|vision_start|>` / `<|vision_end|>` |
  | 248056 / 248057 | image / video pad |
  | 248058 / 248059 | `<tool_call>` / `</tool_call>` |
  | 248066 / 248067 | `<tool_response>` / `</tool_response>` |
  | 248068 / 248069 | `<think>` / `</think>` (not marked special) |

- **Stop ids:** `generation_config.eos_token_id = [248046, 248044]`.
- Defaults (generation_config [CFG], card [CARD]): thinking mode uses `temperature 1.0, top_p 0.95, top_k 20, min_p 0`, presence penalty 0. Instruct mode uses `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.
- Chat template: ChatML (`<|im_start|>{role}\n…<|im_end|>\n`). The generation prompt is `<|im_start|>assistant\n<think>\n`, or `…<think>\n\n</think>\n\n` when `enable_thinking=false`.
  - `reasoning_effort ∈ {xhigh (default), medium, low}` injects reasoning instructions.
  - `preserve_thinking` (default true) keeps past `<think>` blocks.
  - Tool calls use XML `<tool_call><function=…><parameter=…>`.
- Gotcha: the PLE n-gram reset uses 248044, not `<|im_end|>`. Within a chat, n-grams span turn boundaries.

---

## 7. Numerics and gotchas, and what we must build ourselves

1. **The non-expert path is larger than the cost model assumes.** It is 4.31B active non-expert params, not 3.4B. GR alone is 0.64B. lm_head is BF16 at 1.27 GB. See §8.
2. **Centered norms** use `(1+w)` everywhere except the GDN gated norm (`w`). Getting this wrong is silent and catastrophic.
3. **The GR write uses the un-normalized streams.** The read normalizes each stream separately. `/4` is applied *before* the SiLU and the inject sigmoid. The inject gate has range (0, 2).
4. **QSA q_proj interleaves the gate per head** ([q 256 | gate 256] × 24). Do not split at 6144.
5. **RoPE is rotate_half on the first 64 dims** (NeoX pairing i↔i+32), θ = 1e7. Indexer heads (128-dim) also rotate their first 64 dims. Pooled block keys rotate at the block **start** position 4b. Indexer raw keys are cached **pre-norm, pre-RoPE**.
6. **Dense below 2052 tokens.** QSA is exactly dense causal while floor((p+1)/4) ≤ 512. The first sparse step is at p = 2051.
7. **GDN:**
   - beta = sigmoid(b) with no scaling.
   - The decay is `exp(−e^{A_log}·softplus(a+dt_bias))`.
   - The L2-norm eps sits *inside* the sum (rsqrt(Σx²+1e-6)), and q gets an extra 1/√128.
   - The head map is v-head h → qk-head ⌊h/3⌋.
   - The conv includes v and uses SiLU.
8. **PLE hashing** is exact integer math in int64. Row = (hash mod prime) + offset. Shards are 2,500,012 rows each. We can cross-check `layer_multipliers`, `ngram_heads_vocab_sizes` and `ngram_heads_offsets` against the checkpoint at load time (done: they match the derivation).
9. **The router is a softmax over all 512**, then top-10 renormalization (not sigmoid, no bias, no grouping).
10. **Quant formats:**
    - NVFP4 uses the low nibble first and a row-major `[N, K/16]` e4m3 scale (repack to our lane layout offline).
    - MXFP8 uses `2^(u8−127)` per 32.
    - Experts have per-expert FP32 `weight_scale_2`, which we fold into the per-expert output scale.
11. **The residual stream can be FP8** per [TR] with almost no quality loss. The format is unspecified, so the e4m3/e5m2 choice is UNVERIFIED. This is an option to halve GR traffic on the 4×2560 stream; the weights still dominate.
12. **Memory fit on one Spark:** experts 67.95 GB + n-gram table 28.8 GB + dense ~6.1 GB (MXFP8 projections, BF16 GR/lm_head) + embed 1.27 GB + MTP 1.6 GB ≈ 105 GB. This is tight against ~115 GB usable. Keeping the n-gram table in host page cache or NVMe is an option, since only 1,440 B/token is touched and the ids are known before layer 1.

Kernels we need:
- fused GR read (group-norm + 10240→320 + SiLU + 320→10240 + sigmoid + stream-mean + inject) and GR write;
- MXFP8 / NVFP4 / BF16 GEMVs;
- GDN conv + gate + delta-rule step (fp32 state, 48 heads);
- QSA: KV append, indexer project/pool/score/top-512, sparse GQA attention with head_dim 256 and sigmoid gate;
- fused router softmax-top10 + 10 NVFP4 experts + shared expert;
- PLE gather (host prefetch) + gate + dilated conv;
- lm_head + sampling.

---

## 8. Per-token byte budget (decode, batch 1; experts NVFP4, dense projections and shared experts MXFP8, the rest BF16)

| component | bytes/step | params | note |
|---|---|---|---|
| Gated Residual (97 modules, BF16) | 1,281 MB | 0.641B | 2 per layer + mixer |
| GDN projections (36 layers, MXFP8 incl. scales) | 2,153 MB | 2.087B | |
| QSA attn (12 layers, MXFP8) | 616 MB | 0.617B (incl. indexer) | |
| QSA indexer proj (12, MXFP8) | 20 MB | | |
| routers (48, BF16) | 126 MB | 0.063B | |
| shared experts (48, MXFP8) | 244 MB | 0.236B | |
| PLE key/value proj + norms + conv (BF16) | 66 MB | 0.033B | |
| lm_head (BF16) | 1,271 MB | 0.636B | |
| routed experts: 10 × 48 × 2.765 MB (NVFP4) | 1,327 MB | 2.36B | 4.9152M params each |
| embedding row + 16 n-gram rows | 6.5 KB | | |
| **weights total** | **7.10 GB** | non-expert **4.31B** + expert 2.36B | 29.0 ms at 245 GB/s → **34 tok/s ceiling** |
| GDN state read + write (fp32) | 226 MB | | +0.9 ms |
| KV (dense, n ≤ 2051) | ≤ 49 MB at n=2048 | | |

Comparison with `model/costmodel.py` (QWEN):
- `p_expert = 4.915e6` is **exact**.
- `p_nonexpert_active = 3.4e9` is **too low**: the actual figure is 4.31B. Of that, 0.64B is the GR low-rank weights and 0.64B is the lm_head (already counted in costmodel's p_lm_head).
- `p_total_nonexpert = 4.2e9` should be about 4.95B, including the embedding.
- `state_bytes = 0.23e9` matches (113 MB × 2).
- With all non-expert weights requantized to NVFP4 (4.5 b), a step is 2.43 GB non-expert + 1.33 GB experts = 3.76 GB → ~65 tok/s weights-only ceiling at 245 GB/s, before speculation. The MXFP8/BF16 non-expert path caps at ~34 tok/s.

**Requantizing GR, lm_head and the dense projections to FP4 (or trellis) is therefore the first-order lever, ahead of any kernel fusion.**
