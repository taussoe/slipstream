# 10 — GLM-5.3-Flash (`glm5_next`): forward-pass specification (decode + prefill, text only)

Status: implementation spec for the Slipstream GLM-5.3-Flash path (2× DGX Spark, TP2, NVIDIA NVFP4 checkpoint).
Date: 2026-10-04.

**Sources.** Every fact here comes from one of these sources:
- **[HF]** the official Hugging Face transformers code `transformers/models/glm5_next/{configuration,modeling,modular}_glm5_next.py` (transformers 5.16.x as installed on chip.local). Where the modeling file and the modular file overlap, the modeling file (generated) is quoted.
- **[HF-gen]** generic transformers helpers that this code imports or that operate on it: `cache_utils.py` (`DynamicIndexedLayer`, `LinearAttentionLayer`), `masking_utils.create_recurrent_attention_mask`, `conversion_mapping.py` (the `glm5_next` checkpoint→module renames), `integrations/moe.py`, and the generic `modeling_layers.MtpLayer` (used **only** as a naming hint for the MTP layer, see §9).
- **[CFG]** `config.json`, `hf_quant_config.json`, `.quant_summary.txt`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json` (added tokens only) and `chat_template.jinja` of `nvidia/GLM-5.3-Flash-NVFP4` (snapshot `da920bb0…`) and `zai-org/GLM-5.3-Flash-BF16` (snapshot `a5b45eb4…`). The two `text_config`s are identical apart from key order and that NVIDIA's also lists the flattened `linear_*` fields.
- **[CKPT]** safetensors headers of both checkpoints (all 147,694 NVFP4 tensors and 38,770 BF16 tensors), plus a few small byte ranges we read ourselves: scalars, norm vectors, and 8 rows of two weights, used to verify the NVFP4 layout against the BF16 checkpoint.
- **[06]** our own `research/06-target-models.md`, for context only.

Items marked **UNVERIFIED** are not established by these sources.

Notation:
- `D=4096` (hidden), `S=4` (mHC streams), `p` = 0-indexed position of the current token, `T` = number of tokens in a prefill chunk.
- `x·Wᵀ` follows the PyTorch `nn.Linear` convention: a weight is `[out, in]` and `y[n] = Σ_k W[n,k]·x[k]`.
- "→bf16" marks a point where HF rounds to the model dtype (bf16). The HF model runs with `dtype: bfloat16`, so every `nn.Linear` takes bf16 in and gives bf16 out (fp32 accumulation inside the GEMM).

---

## 0. Executive summary (what is unusual)

1. **No RoPE anywhere in the text model.** MLA is NoPE (`qk_rope_head_dim = 0`). The DSA indexer has no RoPE either, so `indexer_rope_interleave` is inert. The model is called with `position_embeddings=None`, and `position_ids` are computed but never consumed. Position comes only from the KDA layers (short conv + decaying recurrence) and from causal masking.
2. **mHC with 4 streams** (`hc_mult=4`) wraps both sub-blocks of every main layer. Each wrap has:
   - a per-token dynamic `pre` (collapse weights, sigmoid);
   - a `post` (write weights, 2·sigmoid);
   - a 4×4 `comb` mixing matrix made doubly-stochastic by a softmax followed by 20 column / 19 row Sinkhorn normalizations.

   The final collapse is a **plain mean over the 4 streams**, followed by the final RMSNorm.
3. **KDA** (Kimi Delta Attention) on 34 layers. It is a gated delta rule with **per-channel decay**:

       g = −5·sigmoid(e^{A_log}·(f_b(f_a(x)) + dt_bias)) ∈ (−5, 0)

   - 64 heads of 128 dims; q, k and v each have their own depthwise conv (kernel 4, SiLU);
   - q and k are L2-normalized, with an extra 1/√128 scale on q;
   - output goes through a gated RMSNorm (sigmoid gate from a 4096→128→8192 low-rank projection);
   - fp32 state of 64×128×128 per layer.
4. **MLA + DSA** on 11 layers (3, 7, …, 43):
   - 64 heads, q_lora 1536, kv_lora 512, NoPE head dim 256, v 256, softmax scale 1/16;
   - HF caches the *expanded* per-head K/V. An engine should cache the 512-d normalized latent and absorb `kv_b_proj` (mathematically identical).
5. **DSA indexer with k-pooling.**
   - Pool size 4. Each pooled key is a learned per-channel softmax-weighted average of 4 LayerNorm'd keys.
   - Score per pool: `Σ_h w_h(x)·relu(q_h·k_pool/√128)`.
   - Top-512 pools (= 2048 tokens), always plus the incomplete tail pool (≤ 3 tokens).
   - **Attention is exactly dense causal for p ≤ 2050.**
6. **MoE**:
   - 288 routed experts plus 1 shared, top-8;
   - sigmoid scores; `e_score_correction_bias` is used only for selection;
   - weights are renormalized and then ×2.5;
   - **clamped SwiGLU**: gate ≤ 10, |up| ≤ 10. This applies to all MLPs, including the dense ones and the shared expert.
7. **NVIDIA NVFP4 checkpoint quantizes only the routed experts (layers 3–44) and the dense MLPs (layers 0–2).** Everything else is BF16, including KDA (9.37 GB), MLA, shared experts, lm_head and the **whole MTP layer, whose routed experts are BF16 (14.5 GB)**. The decode weight stream as shipped is **≈ 20.7 GB/token**, and KDA projections are the largest single item.
8. **MTP (layer 45)**:
   - has no mHC tensors;
   - HF ignores it (`_keys_to_ignore_on_load_unexpected = [r"layers\.45\."]`);
   - its wiring is **UNVERIFIED** (§9).

---

## 1. config.json (`text_config`) [CFG] + HF defaults/derivations [HF]

| field | value | used for / notes |
|---|---|---|
| model_type | `glm5_next` (outer), `glm5_next_text` (text) | arch `Glm5NextForConditionalGeneration` |
| vocab_size | 154,880 | embed + lm_head rows. The tokenizer defines ids 0..154855 (154,820 BPE + 36 added); rows 154856..154879 are padding |
| hidden_size D | 4096 | |
| num_hidden_layers | 45 | main layers 0..44. The checkpoint also has layer **45 = MTP** |
| layer_types | `[linear_attention ×3, deepseek_sparse_attention] ×11 + [linear_attention]` | **KDA**: 0,1,2,4,5,6,…,40,41,42,44 (34 layers). **MLA/DSA**: 3,7,11,…,43 (11 layers, i%4==3). Same as `linear_attn_config.kda_layers` / `full_attn_layers` |
| mlp_layer_types | `dense` for 0,1,2; `sparse` for 3..44 | `first_k_dense_replace: 3` |
| rms_norm_eps | 1e-5 | every `Glm5NextTextRMSNorm`, the KDA gated norm **and the mHC input norm** |
| hidden_act | silu | MLPs and the KDA conv activation |
| intermediate_size | 12288 | dense MLP (layers 0–2) |
| moe_intermediate_size | 2048 | each routed expert and the shared expert (`n_shared_experts: 1` → 2048·1) |
| n_routed_experts / num_experts_per_tok | 288 / 8 | |
| n_shared_experts | 1 | |
| scoring_func / topk_method | sigmoid / noaux_tc | HF router hardcodes sigmoid plus the bias-for-choice path |
| n_group / topk_group | 1 / 1 | group-limited routing is a no-op |
| norm_topk_prob | true | |
| routed_scaling_factor | 2.5 | |
| moe_router_dtype | float32 | HF router is fp32 regardless (config field not read by HF) |
| swiglu_limit | 10.0 | gate clamp max, up clamp ±. Applies to dense MLP, shared and routed experts |
| num_attention_heads / num_key_value_heads | 64 / 64 | MLA (MHA after expansion) |
| q_lora_rank / kv_lora_rank | 1536 / 512 | |
| qk_nope_head_dim / qk_rope_head_dim / v_head_dim | 256 / 0 / 256 | `qk_head_dim` = 256. HF forces `head_dim = qk_rope_head_dim = 0` |
| attention_bias | false | |
| mla_use_nope | true | config only. HF validates `qk_rope_head_dim == 0` |
| index_n_heads / index_head_dim | 32 / 128 | |
| index_topk | 2048 | tokens → 2048/4 = **512 pools** |
| index_kpool | 4 | pool size (HF default 16; the config says 4) |
| index_kpool_always_select_tail | true | |
| index_kpool_compress | true | not a declared HF field; HF always uses the learned compression |
| indexer_rope_interleave | true | **inert**: there is no RoPE in the HF indexer, and rope dim = 0 |
| indexer_types | `["full"] ×45` | every MLA layer runs its own indexer (no cross-layer top-k sharing) |
| index_share_for_mtp_iteration | true | not read by HF. Presumably MTP reuses top-k across draft steps (**UNVERIFIED**) |
| linear_attn_config | `{num_heads 64, head_dim 128, short_conv_kernel_size 4, gate_lower_bound -5.0, kda_layers […], full_attn_layers […]}` | → `linear_num_heads` 64, `linear_head_dim` 128, `linear_conv_kernel_dim` 4, `linear_lower_bound` −5.0 |
| hc_mult / hc_sinkhorn_iters / hc_eps | 4 / 20 / 1e-6 | mHC |
| mhc | true | config only |
| num_nextn_predict_layers | 1 | MTP = checkpoint layer 45. Not read by HF |
| max_position_embeddings | 1,048,576 | only a limit (no RoPE) |
| tie_word_embeddings | false | separate `lm_head.weight` (HF declares `_tied_weights_keys`, but tying is off) |
| pad_token_id / eos_token_id | 154820 / [154820, 154827, 154829] | §11 |
| head_dim | 0 | see above |

Derived dimensions:

| | value |
|---|---|
| KDA qkv_dim (each of q, k, v) | 64·128 = 8192 |
| KDA conv channels | 3·8192 = 24576 (order q, k, v) |
| KDA recurrent state / layer | 64 × 128(k) × 128(v) fp32 = 4 MiB |
| MLA q_b_proj out | 64·256 = 16384 |
| MLA kv_b_proj out | 64·(256+256) = 32768 |
| MLA o_proj in | 64·256 = 16384 |
| indexer wq_b out | 32·128 = 4096 |
| mHC flat width | 4·4096 = 16384; mix outputs (2+4)·4 = 24 |
| expert params | 3·2048·4096 = 25,165,824 |
| routed-expert params | 42·288·25.17M = 304.4B (BF16 checkpoint 642.6 GB ≈ 321.3B params incl. vision + MTP) |

---

## 2. Top-level forward [HF `Glm5NextTextModel.forward`, `Glm5NextForConditionalGeneration.forward`]

    e      = embed_tokens[t]                          # [4096] bf16
    H      = [e, e, e, e]                             # [4, 4096] bf16; inputs_embeds.unsqueeze(2).expand(..., 4, ...)
    for i in 0..44:  H = DecoderLayer_i(H)            # §3
    hf     = mean_s(H[s])                             # Glm5NextTextHyperHead: unweighted mean of the 4 streams (bf16 in/out)
    hf     = RMSNorm(hf; model.language_model.norm.weight, eps 1e-5)
    logits = lm_head · hf                             # [154880], BF16 untied weight, no bias, no softcap, no scaling

- Embedding: `nn.Embedding(154880, 4096, padding_idx=154820)`. `padding_idx` only matters for training, and the row is used as stored.
- `position_ids = arange(T) + past_seen` is computed and passed to the layers, but **no text-model module uses it** [HF].
- The attention/padding mask (`create_recurrent_attention_mask`) is `None` for single-token decode and for unpadded batches. HF then substitutes all-ones. For our batch-of-independent-sequences engine there is no padding, so the indexer's "first valid key" is always token 0 of the sequence [HF, HF-gen].

---

## 3. Decoder layer [HF `Glm5NextTextDecoderLayer.forward`]

Input `H` is `[4, 4096]` bf16 (per token). For each layer:

    R = H
    (post, comb, x) = attn_hc(H)                      # §4.  x: [4096] bf16
    x = RMSNorm(x; input_layernorm.weight)            # eps 1e-5
    y = KDA(x) if KDA layer else MLA_DSA(x)           # §5 / §6; y: [4096] bf16
    H = bf16(post)[s] · y  +  Σ_r bf16(comb)[r, s] · R[r]      for s = 0..3   (bf16 math, see §4.3)

    R = H
    (post, comb, x) = ffn_hc(H)
    x = RMSNorm(x; post_attention_layernorm.weight)   # eps 1e-5
    y = DenseMLP(x) if i < 3 else MoE(x)              # §7
    H = bf16(post)[s] · y  +  Σ_r bf16(comb)[r, s] · R[r]

The norms are **plain-weight** RMSNorms (`weight · x̂`, HF init ones; not `1+w`). Checkpoint means [CKPT]:
- `input_layernorm` ≈ 0.10 (L0) and 0.021 (L3);
- `post_attention_layernorm` ≈ 0.032 (L0);
- final `norm` ≈ 1.42.

### 3.1 RMSNorm (`Glm5NextTextRMSNorm`, eps 1e-5)

    x32 = float32(x);  y = x32 · rsqrt(mean(x32²) + eps);  out = w_bf16 · bf16(y)     # product in bf16

The normalized value is rounded to bf16 **before** the bf16 weight multiply. This applies to every RMSNorm except the KDA gated norm (§5.6) and the mHC input norm (§4.1).

---

## 4. mHC (Manifold-Constrained Hyper-Connections) [HF `Glm5NextTextHyperConnection`]

Each main layer has two instances, `attn_hc` and `ffn_hc`. Checkpoint names are `layers.{i}.hc_attn_{fn,base,scale}` and `layers.{i}.hc_ffn_{fn,base,scale}`, renamed by [HF-gen] `conversion_mapping` to `attn_hc.{fn,base,scale}` and `ffn_hc.{fn,base,scale}`.

| tensor | shape | dtype NVFP4 ckpt | dtype BF16 ckpt |
|---|---|---|---|
| `hc_*_fn` | [24, 16384] | BF16 | BF16 |
| `hc_*_base` | [24] | **BF16** | F32 |
| `hc_*_scale` | [3] | **BF16** | F32 |

HF loads the model in bf16. `base` and `scale` are not in `_keep_in_fp32_modules_strict`, so HF uses bf16-valued base/scale in both cases. Example values (L0 attn): scale ≈ [0.0615, 0.0447, 0.0889].

### 4.1 Computing the mixing coefficients (all fp32)

    flat  = float32(H).reshape(16384)                               # stream-major: flat[s·4096 + d] = H[s, d]
    flat  = flat · rsqrt(mean(flat²) + 1e-5)                        # UnweightedRMSNorm, eps = rms_norm_eps (NOT hc_eps), no weight
    mix   = float32(fn) · flat                                      # [24]
    pre_w, post_w, comb_w = mix[0:4], mix[4:8], mix[8:24]
    pre_b, post_b, comb_b = base[0:4], base[4:8], base[8:24]
    s_pre, s_post, s_comb = scale[0], scale[1], scale[2]

    pre   = sigmoid(pre_w · s_pre + pre_b) + 1e-6                   # [4], range (1e-6, 1+1e-6)
    post  = 2 · sigmoid(post_w · s_post + post_b)                   # [4], range (0, 2)
    L[i,j]= comb_w[4i+j] · s_comb + comb_b[4i+j]                    # [4,4], row-major view
    C     = softmax_j(L[i, :]) + 1e-6                               # row softmax (over last dim j), then + eps elementwise
    C     = C / (Σ_i C[i, j] + 1e-6)                                # column normalize (sum over dim -2)
    repeat 19 times (hc_sinkhorn_iters − 1):
        C = C / (Σ_j C[i, j] + 1e-6)                                # row normalize
        C = C / (Σ_i C[i, j] + 1e-6)                                # column normalize
    comb  = C                                                       # columns sum ≈ 1 (the last op is a column normalization)

Sinkhorn details:
- In total: 1 softmax (rows), 20 column normalizations and 19 row normalizations, strictly alternating, starting and ending with a column normalization.
- `hc_eps = 1e-6` is added after the softmax and inside every denominator.
- There is no `exp`/`softplus` beyond the initial softmax.

Checkpoint `comb_b` has diagonal ≈ 0 and off-diagonal ≈ −8, so `comb` ≈ identity for typical inputs [CKPT].

### 4.2 Read (collapse) into the sub-block input

    x = bf16( Σ_s pre[s] · float32(H[s]) )         # fp32 product and sum, then →bf16 ([HF]: (pre.unsqueeze(-1) * hidden_streams).sum(2).to(dtype))

This weighted sum is **not normalized** (the weights do not sum to 1). The layer then applies `input_layernorm` / `post_attention_layernorm` (§3).

### 4.3 Write (expand) after the sub-block

    Pb = bf16(post);  Cb = bf16(comb)
    H_new[s] = Pb[s] · y  +  Σ_r Cb[r, s] · R[r]            # R = streams before this sub-block (un-normalized)

In HF this is computed as `post.to(bf16).unsqueeze(-1) * y.unsqueeze(-2) + matmul(comb.to(bf16).transpose(-1,-2), R)`:
- the first term is a bf16 elementwise product;
- the second is a bf16 matmul (fp32 accumulate, output →bf16);
- the add is in bf16.

Note the **transpose**: output stream `s` takes column `s` of `comb`.

### 4.4 Initial expansion and final contraction

- Expansion: the embedding row is copied into all 4 streams (no weights).
- Contraction: `hf = mean_s H[s]` (bf16 tensor mean, 1/4 weight each, no learned weights), followed by the final RMSNorm. There is no mHC "head" mixer with weights. [HF] says: "Unlike DeepSeek-V4, this is an unweighted mean".

### 4.5 Cost

Per instance this is one 16384×24 GEMV (BF16 786 KB) plus O(16·40) scalar work. There are 90 instances, so 70.8 MB of weights per token. The stream state is 4×4096 bf16 = 32 KB per token.

### 4.6 numpy reference

```python
def mhc_coeffs(H, fn, base, scale, eps_norm=1e-5, eps_hc=1e-6, iters=20):
    flat = H.astype(np.float32).reshape(-1)
    flat = flat / np.sqrt(np.mean(flat**2) + eps_norm)
    mix = fn.astype(np.float32) @ flat
    pre  = 1/(1+np.exp(-(mix[0:4]*scale[0] + base[0:4]))) + eps_hc
    post = 2/(1+np.exp(-(mix[4:8]*scale[1] + base[4:8])))
    L = (mix[8:24]*scale[2] + base[8:24]).reshape(4,4)
    C = np.exp(L - L.max(1, keepdims=True)); C = C / C.sum(1, keepdims=True) + eps_hc
    C = C / (C.sum(0, keepdims=True) + eps_hc)
    for _ in range(iters-1):
        C = C / (C.sum(1, keepdims=True) + eps_hc)
        C = C / (C.sum(0, keepdims=True) + eps_hc)
    x = bf16((pre[:, None] * H.astype(np.float32)).sum(0))
    return pre, post, C, x
def mhc_write(y, R, post, C):           # y [D], R [4,D]
    return bf16(bf16(post)[:, None] * y[None, :]) + bf16(bf16(C).T @ R)   # (HF rounding: see §4.3)
```

---

## 5. KDA layer (layers with `layer_types[i] == "linear_attention"`) [HF `Glm5NextTextLinearAttention`]

### 5.1 Weights (checkpoint names, prefix `model.language_model.layers.{i}.self_attn.`) [CKPT]

| name | shape | NVFP4-ckpt dtype | HF module |
|---|---|---|---|
| `q_proj.weight`, `k_proj.weight`, `v_proj.weight` | [8192, 4096] | BF16 | same |
| `q_conv1d.weight`, `k_conv1d.weight`, `v_conv1d.weight` | [8192, 1, 4] | **F32** (BF16 in the zai ckpt, same values) | concatenated (dim 0, order q,k,v) → `conv1d.weight` [24576,1,4] [HF-gen conversion_mapping] |
| `f_a_proj.weight` | [128, 4096] | BF16 | `forget_gate.f_a_proj` |
| `f_b_proj.weight` | [8192, 128] | BF16 | `forget_gate.f_b_proj` |
| `dt_bias` | [8192] | F32 | `forget_gate.dt_bias` (one per channel = head·128+d) |
| `A_log` | [64] | F32 | `forget_gate.A_log` (one per head) |
| `b_proj.weight` | [64, 4096] | BF16 | beta |
| `g_a_proj.weight` | [128, 4096] | BF16 | output-gate low-rank down |
| `g_b_proj.weight` | [8192, 128] | BF16 | output-gate up |
| `o_norm.weight` | [128] | BF16 | gated RMSNorm weight, shared by all 64 heads |
| `o_proj.weight` | [4096, 8192] | BF16 | |

HF keeps `conv1d`, `dt_bias` and `A_log` in **fp32** (`_keep_in_fp32_modules_strict = ["e_score_correction_bias", "conv1d", "dt_bias", "A_log"]`).

Magnitudes (L0) [CKPT]:
- `A_log` ∈ [0.35, 2.10], so e^{A_log} ∈ [1.42, 8.2];
- `dt_bias` ∈ [−6.7, 0.44];
- conv weights have std 0.020;
- `o_norm` mean 0.13.

There are no biases anywhere.

### 5.2 Projections (input `x` = normed block input, [4096] bf16)

    q_raw = q_proj · x       # [8192] →bf16
    k_raw = k_proj · x       # [8192]
    v_raw = v_proj · x       # [8192]
    mixed = concat(q_raw, k_raw, v_raw)          # [24576], channel order q|k|v, each head-major (head h = dims h·128 … h·128+127)

### 5.3 Short causal depthwise conv (kernel 4, SiLU), fp32 compute

PyTorch `conv1d` is cross-correlation with left padding 3 (prefill) or a cached window (decode). For channel `c` at time `t`:

    u_t[c] = silu( Σ_{i=0..3} Wc[c, i] · mixed_{t−3+i}[c] )      # Wc[c,3] multiplies the CURRENT token; mixed_{<0} = 0
    u_t = bf16(u_t)                                                # conv runs in fp32 (weight dtype), output cast to bf16

- **Prefill** (`causal_conv1d_fn`): zero left-padding at sequence start. For a continuation chunk, the cached window is prepended.
- **Decode** (`causal_conv1d_update`): window = [conv_state, current]. The new conv_state is the last `state_len` inputs.
- HF stores `conv_state` with **4** columns (the kernel size; [HF-gen] `LinearAttentionLayer.update_conv_state` keeps `conv_kernel_size` entries). Only the last 3 are ever used, so an engine may keep 3.
- conv_state dtype is bf16: it holds the **pre-conv** projections `mixed`, not the post-conv values.

Then:

    q = u[0:8192].view(64,128);  k = u[8192:16384].view(64,128);  v = u[16384:24576].view(64,128)

### 5.4 Gates (input `x`) [HF `Glm5NextTextForgetGate`]

    f   = f_b_proj · (f_a_proj · x)                      # 4096→128→8192, each linear →bf16
    gp  = float32(f) + dt_bias                           # [8192] fp32, viewed [64,128]
    g   = −5.0 · sigmoid( exp(A_log[h]) · gp[h, d] )     # fp32, per head h and channel d; g ∈ (−5, 0)
    beta = float32( sigmoid_bf16( b_proj · x ) )         # [64]; b_proj output bf16, sigmoid evaluated on the bf16 tensor (result bf16), cast to fp32 in the kernel

How the `gate_lower_bound` −5.0 enters: because `linear_lower_bound` is not None, HF returns `lower_bound · sigmoid(decay_rate · g)` and **skips** the softplus branch entirely. `g` is the per-step **log-decay**, applied as `exp(g)` ∈ (e^−5, 1) = (0.0067, 1). The softplus path (`−e^{A_log}·softplus(gp)`) is dead code for this config.

### 5.5 Recurrence (decode; per head h; all fp32) [HF `recurrent_kimi_delta_attention`, `use_qk_l2norm_in_kernel=True`]

    q̂ = q / sqrt(Σ_d q[d]² + 1e-6)          # l2norm: eps INSIDE the sqrt, x / sqrt(Σx²+eps)
    k̂ = k / sqrt(Σ_d k[d]² + 1e-6)
    q̂ = q̂ · 128^−0.5
    # state S_h ∈ R^{128(k) × 128(v)}, fp32
    S_h ← diag(exp(g[h, :])) · S_h            # S[d_k, :] *= exp(g[h, d_k])   (decay indexed by the KEY dimension)
    m   = S_hᵀ k̂_h                            # m[j] = Σ_i S[i,j] k̂[i]
    δ   = (v_h − m) · beta[h]
    S_h ← S_h + k̂_h ⊗ δ                       # S[i,j] += k̂[i]·δ[j]
    o_h = S_hᵀ q̂_h                            # o[j] = Σ_i S[i,j] q̂[i]
    o   = bf16(o)                             # core_attn_out cast back to the input dtype (bf16)

Closed form: `S_t = (I − β k̂ k̂ᵀ) Diag(e^{g_t}) S_{t−1} + β k̂ v̂ᵀ` and `o_t = S_tᵀ q̂_t`. The output uses the **updated** state, i.e. it includes the current token.

GQA: none. q, k and v all have 64 heads.

The initial state is zeros at sequence start. State dtype is **fp32**: HF stores `last_recurrent_state.to(float32)`.

### 5.6 Output gate + gated RMSNorm + o_proj [HF `Glm5NextTextRMSNormGated`]

    z  = g_b_proj · (g_a_proj · x)                        # 4096→128→8192, →bf16, viewed [64,128]
    for each head h (normalization over the 128 dims of that head):
        o32 = float32(o_h)
        o32 = o32 · rsqrt(mean(o32²) + 1e-5)              # eps = rms_norm_eps
        o32 = float32(o_norm.weight) · o32                 # plain weight (NOT 1+w), no intermediate bf16 rounding
        o32 = o32 · sigmoid(float32(z_h))
        o_h = bf16(o32)
    y = o_proj · concat_h(o_h)                            # [8192] → [4096]

### 5.7 Prefill (chunked form) [HF `chunk_kimi_delta_attention`, chunk 64]

Inputs are the same as decode: q̂ and k̂ L2-normalized in fp32, q̂ scaled by 128^−0.5, g, β. The sequence is zero-padded to a multiple of C=64 (padded tokens have g=0, β=0, k=0, so they do not affect the state). Per head, per chunk, with `G = cumsum(g)` inside the chunk (a [C,128] per-channel cumulative log-decay):

    kβ = k̂ · β[:,None];  vβ = v · β[:,None]
    A[i,j] = −Σ_c kβ[i,c] · k̂[j,c] · exp(G[i,c] − G[j,c])      for j < i;  0 for j ≥ i
    for i = 1..C−1:  A[i, :i] = A[i, :i] + A[i, :i] @ A[:i, :i]  # in-place forward substitution, row by row (uses already-updated rows)
    T = A + I
    U = T @ vβ                                                   # [C, 128v]
    W = T @ (kβ · exp(G))                                        # [C, 128k]
    # sequential over chunks (S: [128k,128v], init = cached state or 0)
    O_inter = (q̂ · exp(G)) @ S
    Aqk[i,j] = Σ_c q̂[i,c] k̂[j,c] exp(G[i,c] − G[j,c])  for j ≤ i, else 0     # includes the diagonal
    V_new = U − W @ S
    O = O_inter + Aqk @ V_new
    S = S · exp(G[C−1, :])[:, None]  +  (k̂ · exp(G[C−1,:] − G))ᵀ @ V_new

**Equivalence.** This is the standard WY/UT-transform form of the per-channel-gated delta rule. It is algebraically identical to the recurrence in §5.5 (same outputs, same final state). It differs only by fp32 rounding order. All exponents are ≤ 0, except `exp(G)` itself, which is ≤ 1. Within a chunk G ≥ −320, so `exp(G)` may underflow to 0 in fp32. This happens identically in HF and is harmless: products with `exp(−G)` are never formed. Our engine may use any chunk size, or the plain recurrence, for prefill.

### 5.8 numpy reference (decode step, one layer)

```python
def kda_step(x, W, st):   # st: conv [24576,3] bf16 (last 3 pre-conv inputs), S [64,128,128] f32
    mixed = bf16(np.concatenate([W.q @ x, W.k @ x, W.v @ x]))            # each →bf16
    win = np.concatenate([st.conv, mixed[:, None]], 1).astype(np.float32) # [24576,4], col 3 = current
    u = bf16(silu((W.conv * win).sum(1)))                                  # W.conv [24576,4] f32
    st.conv = win[:, 1:].astype(bf16)
    q, k, v = [a.reshape(64,128).astype(np.float32) for a in np.split(u, 3)]
    gp = bf16(W.fb @ bf16(W.fa @ x)).astype(np.float32) + W.dt_bias
    g = -5.0 * sigmoid(np.exp(W.A_log)[:, None] * gp.reshape(64,128))
    beta = bf16(sigmoid(bf16(W.b @ x))).astype(np.float32)
    q = q / np.sqrt((q*q).sum(1, keepdims=True) + 1e-6) * 128**-0.5
    k = k / np.sqrt((k*k).sum(1, keepdims=True) + 1e-6)
    S = st.S * np.exp(g)[:, :, None]
    m = np.einsum('hij,hi->hj', S, k)
    d = (v - m) * beta[:, None]
    S = S + k[:, :, None] * d[:, None, :]
    o = bf16(np.einsum('hij,hi->hj', S, q)); st.S = S
    z = bf16(W.gb @ bf16(W.ga @ x)).reshape(64,128).astype(np.float32)
    o = o.astype(np.float32); o = o / np.sqrt((o*o).mean(1, keepdims=True) + 1e-5)
    o = bf16(W.onorm.astype(np.float32) * o * sigmoid(z))
    return bf16(W.o @ o.reshape(-1))
```

### 5.9 Per-sequence state

| state | shape (per layer) | dtype | 34 layers |
|---|---|---|---|
| recurrent S | 64 × 128 × 128 | fp32 | 142.6 MB (4 MiB/layer) |
| conv window | 24576 × 3 (HF keeps 4) | bf16 | 5.0 MB |

With TP2 split by heads, each GPU holds half: 71.3 MB + 2.5 MB.

---

## 6. MLA + DSA layer (layers 3, 7, …, 43; also MTP layer 45) [HF `Glm5NextTextAttention`, `Glm5NextTextIndexer`]

### 6.1 Weights (prefix `…layers.{i}.self_attn.`), all **BF16** in the NVFP4 ckpt [CKPT]

| name | shape | notes |
|---|---|---|
| `q_a_proj.weight` | [1536, 4096] | |
| `q_a_layernorm.weight` | [1536] | RMSNorm eps 1e-5, mean 0.72 |
| `q_b_proj.weight` | [16384, 1536] | rows h·256 … h·256+255 = head h |
| `kv_a_proj_with_mqa.weight` | [512, 4096] | 512 + rope 0 |
| `kv_a_layernorm.weight` | [512] | RMSNorm eps 1e-5, mean 0.44 |
| `kv_b_proj.weight` | [32768, 512] | head h: rows h·512 … h·512+255 = **k_nope**, rows h·512+256 … h·512+511 = **v** |
| `o_proj.weight` | [4096, 16384] | input index = h·256 + d |
| `indexer.wq_b.weight` | [4096, 1536] | 32 heads × 128, from q_resid |
| `indexer.wk.weight` | [128, 4096] | from x |
| `indexer.k_norm.weight`, `indexer.k_norm.bias` | [128], [128] | **LayerNorm** eps 1e-6 (weight mean 1.41, bias std 0.45) |
| `indexer.weights_proj.weight` | [32, 4096] | per-head score weights, from x |
| `indexer.index_kpool_compress_gate` | [128, 4096] | per-channel pooling logits, from x (plain Parameter, used via `F.linear`) |
| `indexer.index_kpool_compress_ape` | [4, 128] | per-slot-in-pool bias for the pooling logits |

There is no rotary tensor anywhere.

### 6.2 Main projections (input `x` = normed block input)

    q_resid = RMSNorm(q_a_proj · x; q_a_layernorm)          # [1536] bf16 (shared with the indexer)
    q       = (q_b_proj · q_resid).view(64, 256)            # bf16
    c       = RMSNorm(kv_a_proj_with_mqa · x; kv_a_layernorm)  # [512] bf16, the normalized latent
    kv      = (kv_b_proj · c).view(64, 512)                 # bf16
    k_h     = kv[h, 0:256];  v_h = kv[h, 256:512]
    (no RoPE: k_rot is a 0-width tensor; key_states = k_nope)

HF appends the **expanded** `k` [64,256] and `v` [64,256] per token to its `DynamicIndexedLayer` (bf16). That is 64 KB per token per layer, so do not replicate it.

### 6.3 Attention over the selected set 𝒯 (from §6.4)

    for h in 0..63:
        s_t = (q_h · k_{h,t}) · 256^−0.5           for t ∈ 𝒯           # scaling = qk_head_dim^−0.5 = 1/16
        a   = bf16( softmax_fp32(s) )                                  # eager: softmax(dtype=float32).to(bf16)
        o_h = Σ_t a_t v_{h,t}                                          # bf16 matmul
    y = o_proj · concat_h(o_h)                                         # [16384] → [4096]

The mask is applied as `+finfo(bf16).min` (eager) or as a boolean (SDPA) for tokens not in 𝒯. Causality is enforced by the indexer: 𝒯 never contains future tokens.

**Absorbed form (recommended engine layout; mathematically identical, rounding differs).** Let `Wk_h = kv_b_proj[h·512 : h·512+256, :]` ([256,512]) and `Wv_h = kv_b_proj[h·512+256 : h·512+512, :]` ([256,512]).

    q̃_h = Wk_hᵀ q_h                     # [512]
    s_t = (q̃_h · c_t) / 16
    o_h = Wv_h · (Σ_t a_t c_t)

- **KV cache per token per layer = c_t, the post-`kv_a_layernorm` 512-d latent.** That is 1024 B in bf16, or 512 B in FP8.
- HF instead rounds k and v to bf16 after `kv_b_proj`, which our absorbed path does not do. The difference is at the bf16-ulp level (expected cos > 0.9999, **UNVERIFIED**; measure it).
- MQA-style: all 64 heads share `c`.

The NVIDIA config says `kv_cache_quant_algo: FP8`. `.quant_summary.txt` shows `k_bmm_quantizer`/`v_bmm_quantizer` as e4m3 per-tensor with a **constant** amax of 448 (i.e. scale 1.0), and there are no `k_scale`/`v_scale` tensors in the checkpoint [CFG, CKPT]. FP8 for our latent cache is therefore an option with scale 1.0, but quality is **UNVERIFIED**.

### 6.4 DSA indexer with k-pooling (exact HF semantics)

Per token `t` (input `x_t` = normed block input, `q_resid_t` from §6.2):

    iq_t      = (wq_b · q_resid_t).view(32, 128)                 # bf16
    ik_t      = LayerNorm(wk · x_t; k_norm.weight, k_norm.bias, eps 1e-6)    # [128] bf16 (mean-subtracted, biased var; fp32 internally)
    gate_t    = index_kpool_compress_gate · x_t                  # [128] bf16 (per-channel pooling logit)
    wgt_t     = float32(weights_proj · x_t) · 32^−0.5             # [32] fp32 (linear output bf16, then fp32)

HF caches the packed `[ik_t (128), gate_t (128), valid (1)]` per token (bf16; 514 B/token/layer).

**Pools.** Pool `b` = tokens `{4b, 4b+1, 4b+2, 4b+3}`, aligned to the first valid token, which is position 0 for unpadded sequences. Only **complete** pools (all 4 tokens present and valid) are candidates. For each complete pool, per channel `c` (fp32):

    ℓ[j, c] = float32(gate_{4b+j}[c]) + float32(ape[j, c])        j = 0..3
    π[j, c] = bf16( softmax_j ℓ[j, c] )                           # softmax over the 4 tokens, separately per channel
    K_b[c]  = Σ_j π[j, c] · ik_{4b+j}[c]                          # bf16 multiply, summed → bf16

`K_b` depends only on the 4 tokens of pool `b`. **Compute it once when the pool completes and cache it**: 128 values per 4 tokens.

**Scores for query at position i (fp32):**

    sc[h, b] = relu( (iq_i[h] · K_b) · 128^−0.5 )                 # fp32 dot (both operands upcast)
    I[b]     = Σ_h wgt_i[h] · sc[h, b]                            # weights may be negative; relu is BEFORE the weighting
    candidates: complete pools b with 4b+3 ≤ i                    # pool end must be causally visible
    nb_i = floor((i+1)/4)                                         # number of candidate pools

**Selection.**
- `select_k = min(512, number_of_complete_pools_in_cache)`.
- Take `topk(I, select_k)` over all complete pools, with non-candidates set to `finfo(fp32).min`. Selected non-candidates are dropped (−1).
- Net effect: if `nb_i ≤ 512`, **all** candidate pools are selected. Otherwise the 512 with the highest `I` are selected.
- Tie-break order: `torch.topk`, **UNVERIFIED** (only matters at exact ties).

**Tail.** If `index_kpool_always_select_tail` is set, the tokens `4·nb_i … i` are always appended. That is the incomplete pool containing i, including i itself: `(i+1) mod 4` tokens, 1..3, or 0 when i closes a pool, in which case that pool is a candidate itself.

**Attended set.**

    𝒯_i = ∪_{b ∈ selected} {4b..4b+3}  ∪  {4·nb_i, …, i}

|𝒯_i| ≤ 2048 + 3, and the output width is padded to 2051 with −1.

**Dense regime.** If `nb_i ≤ 512`, i.e. **i ≤ 2050**, then 𝒯_i = {0..i}: exactly dense causal attention. Sparse selection first happens at position 2051. The indexer must still score **all** nb_i pools every step once p ≥ 2051 (32 heads × 128 × nb_i MACs).

The current token's k/v and indexer entries are appended to the cache **before** selection, in both decode and prefill.
- If i is not the last token of a pool (`(i+1) mod 4 ≠ 0`), the current token is in the tail and is always attended.
- If i closes pool b = (i−3)/4, that pool becomes a candidate like any other. In the sparse regime the current token is attended **only if pool b wins a top-512 slot**. HF has no special rule forcing it in, and we must reproduce that.

Prefill: HF runs the indexer for all T query rows at once over the cache (prefix + chunk). Row `i` uses only pools with end ≤ i and its own tail, so each row's selection equals the decode-time selection at that position. The `topk` budget `select_k` is computed from the number of complete pools in the whole cache, but non-visible pools score `finfo.min` and are discarded, so the result is identical.

No RoPE: `iq`, `ik` and `K_b` are position-free. `indexer_rope_interleave` has no effect in HF.

### 6.5 numpy reference (indexer for one query i, with cached pooled keys)

```python
def pool_key(ik4, gate4, ape):            # ik4, gate4: [4,128] bf16; ape [4,128] bf16
    l = gate4.astype(np.float32) + ape.astype(np.float32)
    pi = bf16(np.exp(l - l.max(0)) / np.exp(l - l.max(0)).sum(0))
    return bf16((bf16(pi * ik4)).astype(np.float32).sum(0))          # HF: bf16 product, bf16 sum (fp32 accumulate)
def select(i, iq, wgt, Kpool):            # iq [32,128] bf16, wgt [32] f32, Kpool [nb_all,128] bf16
    nb = (i + 1) // 4
    if nb <= 512: pools = range(nb)
    else:
        sc = np.maximum(iq.astype(np.float32) @ Kpool[:nb].astype(np.float32).T * 128**-0.5, 0)
        I = wgt @ sc
        pools = np.argsort(-I, kind='stable')[:512]               # tie order UNVERIFIED
    toks = [4*b + j for b in sorted(pools) for j in range(4)] + list(range(4*nb, i+1))
    return toks
```

### 6.6 Per-token cache (our layout, per MLA layer)

| item | bytes/token (bf16) | notes |
|---|---|---|
| latent c (post-norm) | 1024 | FP8 option: 512 |
| indexer pooled key K_b | 64 (= 256 B per 4 tokens) | only complete pools |
| indexer pending pool: ik, gate for ≤ 3 tokens | O(1) | can be discarded once the pool completes |

For 11 layers that is ≈ 11.9 KB/token in bf16, or 12.5 GB at 1M tokens. Under TP2 head split the latent is **needed on both GPUs**, because every head reads c.

---

## 7. MLPs

### 7.1 Clamped SwiGLU (dense layers 0–2 and the shared expert) [HF `Glm5NextTextMLP`]

    gate = gate_proj · x ;  up = up_proj · x              # bf16
    gate = min(gate, 10.0)                                # clamp(max=swiglu_limit) only
    up   = clamp(up, −10.0, 10.0)
    y    = down_proj · ( silu(gate) ⊙ up )                # silu evaluated on bf16 (PyTorch upcasts internally), product bf16

- Dense layers: intermediate 12288.
- Shared expert (`mlp.shared_experts.{gate,up,down}_proj`): intermediate 2048.

### 7.2 Router [HF `Glm5NextTextTopkRouter`] (fp32)

    logits = float32(gate.weight) · float32(x)                 # [288]
    s      = sigmoid(logits)
    choice = s + e_score_correction_bias                       # bias F32 [288] (≈ 7.76 ± 0.05 at L3)
    (n_group = topk_group = 1: group masking is a no-op)
    idx    = top8(choice)                                      # selection uses the biased scores
    w      = s[idx]                                            # weights use the UNBIASED sigmoid scores
    w      = w / (Σ w + 1e-20)                                 # norm_topk_prob
    w      = w · 2.5                                           # routed_scaling_factor

### 7.3 Routed experts + combine [HF `Glm5NextTextExperts`, `Glm5NextTextMoE`]

    for k in 0..7:  e = idx[k]
        gu = gate_up_proj[e] · x                 # HF fuses [gate(2048); up(2048)] → [4096,4096]; gate rows first
        h  = silu(min(gu_gate, 10)) ⊙ clamp(gu_up, −10, 10)
        r_k = (down_proj[e] · h) · w[k]          # bf16 × fp32 → fp32, then →bf16
    routed = Σ_k r_k                             # index_add_ in bf16
    y = routed + SharedMLP(x)                    # bf16 add

Checkpoint storage: `mlp.experts.{E}.gate_proj` / `.up_proj` [2048, 4096] and `.down_proj` [4096, 2048], as separate tensors. [HF-gen] `conversion_mapping` merges gate and up with `Concatenate(dim=1)` in the order (gate, up).

Rounding note: HF's eager path rounds each weighted expert output to bf16 before summing. A fused engine may accumulate in fp32 (this is more accurate). Same for the shared-expert add.

---

## 8. Positional handling (summary)

- MLA: NoPE. `qk_rope_head_dim = 0`; `k_rot` is 0-wide; no rotary module exists in the text model; `position_embeddings=None` ("Key change using NoPE") [HF].
- Indexer: no RoPE (no rotary call in `Glm5NextTextIndexer`; rope dim 0) [HF].
- KDA: position enters only through the causal short conv (4 taps) and the decaying recurrence.
- Pool boundaries are position-dependent (multiples of 4 from sequence start). This is the only explicit use of absolute position, and it only affects which tokens are grouped.
- `max_position_embeddings` = 1,048,576 is a limit only. There is no YaRN or scaling.

---

## 9. MTP / NextN (checkpoint layer 45)

**HF status:** not implemented. `_keys_to_ignore_on_load_unexpected = [r"layers\.45\.", r"layers\.\d+\.shared_head\."]` [HF]. The generic `MTPCandidateGenerator` needs `num_mtp_layers`, which this config does not have.

### 9.1 Tensors (prefix `model.language_model.layers.45.`) [CKPT]

| name | shape | dtype (NVFP4 ckpt) |
|---|---|---|
| `enorm.weight` | [4096] | BF16 (mean 0.142) |
| `hnorm.weight` | [4096] | BF16 (mean 0.228) |
| `eh_proj.weight` | [4096, 8192] | BF16 |
| `input_layernorm.weight`, `post_attention_layernorm.weight` | [4096] | BF16 |
| `self_attn.*` | full MLA + indexer set as §6.1 | BF16 |
| `mlp.gate.weight` / `mlp.gate.e_score_correction_bias` | [288,4096] / [288] | BF16 / F32 |
| `mlp.shared_experts.{gate,up,down}_proj.weight` | as main | BF16 |
| `mlp.experts.{0..287}.{gate,up,down}_proj.weight` | as main | **BF16** (excluded from quantization via `layers.45*`), 14.50 GB |
| `shared_head.norm.weight` | [4096] | BF16 (mean 1.71, similar to the final norm's 1.42) |

There are **no** `hc_*` tensors for layer 45, and no own embedding or head. The main `embed_tokens` and `lm_head` are shared; there is no `shared_head.head` tensor.

### 9.2 Wiring — **UNVERIFIED** (no allowed source implements it for glm5_next)

The most plausible wiring follows the generic transformers `MtpLayer` [HF-gen], which uses exactly these tensor names (`enorm`, `hnorm`, `eh_proj`, `shared_head`). To draft token `t_{p+2}` given the main model's state at position p and token `t_{p+1}`:

    e   = embed_tokens[t_{p+1}]
    hm  = main-model hidden at position p                   # UNVERIFIED which: (a) mean_s H[s] before the final norm, or (b) after the final norm
    u   = eh_proj · concat( RMSNorm(e; enorm), RMSNorm(hm; hnorm) )     # [8192]→[4096]; order [embed ; hidden] per MtpLayer default (UNVERIFIED)
    # plain pre-norm residual block (no mHC tensors exist):
    u   = u + MLA_DSA( RMSNorm(u; input_layernorm) )        # own KV/indexer cache, one entry per draft position
    u   = u + MoE( RMSNorm(u; post_attention_layernorm) )
    logits_draft = lm_head · RMSNorm(u; shared_head.norm)

**Measured (Slipstream, 2026-10-05, greedy, 200 generated tokens, chat prompt / prose passage).** Depth-1 acceptance = the
MTP draft equals the main model's next token; depth 2 = the chained draft (MTP output as the next hidden), given depth 1:

| hidden source | concat order | residual | depth 1 (chat / prose) | depth 2 (chat / prose) |
|---|---|---|---|---|
| (a) pre-final-norm stream mean | [embed ; hidden] | yes | 0.880 / 0.825 | 0.691 / 0.561 |
| **(b) post-final-norm** | **[embed ; hidden]** | **yes** | **0.885 / 0.840** | **0.705 / 0.677** |
| (a) | [hidden ; embed] | yes | 0.000 / 0.000 | — |
| (a) | [embed ; hidden] | no | 0.000 / 0.005 | — |

So the concat order is [embed ; hidden] and the block is a plain pre-norm residual block (both clearly established); the
hidden source is (b), the main model's final-normed hidden (slightly better than (a), clearly at depth 2). Slipstream default:
`VE_MTP_WIRING=post,eh,res`.

**Acceptance test to fix the open choices.** Run the main model greedily on ~200 prompts. For each combination of (hidden source a/b) × (concat order) × (residual vs. no residual), measure step-1 top-1 agreement of the draft with the main model's next token. Pick the best one; the correct one should be clearly above 0.6.

`index_share_for_mtp_iteration: true` [CFG] suggests that multi-step MTP reuses the indexer's top-k across draft iterations (**UNVERIFIED**).

The NextN layer's MLA is a DSA layer with its own latent/indexer cache. NoPE means there are no positions to align. It should be quantized for speed: BF16 experts as shipped mean 8 × 50.3 MB = 403 MB per draft step for routed experts, plus 1.27 GB for lm_head.

---

## 10. Checkpoint inventory — `nvidia/GLM-5.3-Flash-NVFP4` [CKPT, CFG]

33 shards, **204.42 GB** total, 147,694 tensors (the BF16 reference is 642.65 GB in 120 shards).
- `hf_quant_config.json`: `{quant_algo: NVFP4, kv_cache_quant_algo: FP8, group_size: 16}`.
- `config.quantization_config`: `quant_method: modelopt` (producer modelopt 0.47.0.dev). Its `config_groups.group_0` sets weights and input activations to 4-bit float, group 16, `dynamic: false` (static global scales), targets `Linear`.
- The `ignore` list covers:
  - `lm_head`, `embed_tokens`;
  - `layers.{0..44}.self_attn*` (all KDA, MLA and indexer);
  - `layers.{3..44}.mlp.gate` (routers) and `layers.{3..44}.mlp.shared_experts*`;
  - `layers.45*` (MTP);
  - `model.visual*`.
- Hence **quantized = routed experts of layers 3–44 + dense MLPs of layers 0–2.**

### 10.1 Tensor patterns (text model; L = layer)

| pattern | dtype | shape | layers |
|---|---|---|---|
| `lm_head.weight` | BF16 | [154880, 4096] | — |
| `model.language_model.embed_tokens.weight` | BF16 | [154880, 4096] | — |
| `model.language_model.norm.weight` | BF16 | [4096] | — |
| `…layers.L.hc_{attn,ffn}_fn` | BF16 | [24, 16384] | 0–44 |
| `…layers.L.hc_{attn,ffn}_base` | BF16 | [24] | 0–44 |
| `…layers.L.hc_{attn,ffn}_scale` | BF16 | [3] | 0–44 |
| `…layers.L.{input_layernorm,post_attention_layernorm}.weight` | BF16 | [4096] | 0–45 |
| KDA `self_attn.*` | see §5.1 | | 34 KDA layers |
| MLA `self_attn.*` + `self_attn.indexer.*` | BF16 | see §6.1 | 3,7,…,43,45 |
| `…layers.L.mlp.{gate,up}_proj.weight` | U8 (packed FP4) | [12288, 2048] | 0–2 |
| `…layers.L.mlp.{gate,up}_proj.weight_scale` | F8_E4M3 | [12288, 256] | 0–2 |
| `…layers.L.mlp.down_proj.weight` / `.weight_scale` | U8 / F8_E4M3 | [4096, 6144] / [4096, 768] | 0–2 |
| `…layers.L.mlp.*_proj.weight_scale_2`, `.input_scale` | F32 | [] | 0–2 |
| `…layers.L.mlp.gate.weight` | BF16 | [288, 4096] | 3–45 |
| `…layers.L.mlp.gate.e_score_correction_bias` | F32 | [288] | 3–45 |
| `…layers.L.mlp.shared_experts.{gate,up}_proj.weight` | BF16 | [2048, 4096] | 3–45 |
| `…layers.L.mlp.shared_experts.down_proj.weight` | BF16 | [4096, 2048] | 3–45 |
| `…layers.L.mlp.experts.E.{gate,up}_proj.weight` | U8 | [2048, 2048] | 3–44, E 0..287 |
| `…layers.L.mlp.experts.E.{gate,up}_proj.weight_scale` | F8_E4M3 | [2048, 256] | 3–44 |
| `…layers.L.mlp.experts.E.down_proj.weight` | U8 | [4096, 1024] | 3–44 |
| `…layers.L.mlp.experts.E.down_proj.weight_scale` | F8_E4M3 | [4096, 128] | 3–44 |
| `…layers.L.mlp.experts.E.*_proj.weight_scale_2`, `.input_scale` | F32 | [] | 3–44 |
| `…layers.45.mlp.experts.E.*_proj.weight` | **BF16** | as BF16 ckpt | 45 |
| `…layers.45.{enorm,hnorm,shared_head.norm}.weight`, `eh_proj.weight` | BF16 | §9.1 | 45 |

One NVFP4 expert = 3 × (4,194,304 B packed + 524,288 B scales) + 6 × 4 B = **14,155,800 B**.

### 10.2 NVFP4 format (verified) [CKPT]

    W[n, k] = e2m1(nib(weight[n, k//2], k%2)) · e4m3(weight_scale[n, k//16]) · weight_scale_2

- `weight` is U8 `[N, K/2]`, row-major. Element `k = 2j` is in the **low nibble** of byte `j`, and `k = 2j+1` is in the high nibble.
  - Verified: dequantizing 8 rows of L3 expert 0 `gate_proj` and of L0 dense `down_proj` against the BF16 checkpoint gives correlation **0.9959**, matching RMS (0.02006 vs 0.02017). High-nibble-first gives ≈ 0.
- e2m1: bit 3 = sign; magnitude codes 0..7 → {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
- `weight_scale`: F8_E4M3 `[N, K/16]`, plain row-major. It is **not swizzled**; any tensor-core swizzle is our repack. Observed ranges are 48–240 and 60–384.
- `weight_scale_2` (F32 scalar) = weight amax/(6·448). For example, L3 E0 gate: 5.8129e-05 × 2688 = 0.15625, which equals the quantizer amax 1.56e-1 in `.quant_summary.txt`.
- **gate_proj and up_proj of the same expert share an identical `weight_scale_2` and `input_scale`.** ModelOpt calibrated them as one fused `gate_up_proj` quantizer, so a fused [4096, 4096] gate_up GEMM with a single global scale is exact.
- `input_scale` (F32 scalar) = activation amax/(6·448). For example, L3 E0 gate/up 0.00113932 (amax 3.06), down 0.03720238 (amax 100.0, the same in many layers); dense L0 gate/up 6.42e-4, down 1.15e-4.
  - It is required only for W4A4 (NVFP4 activations). Per `.quant_summary.txt` the activation quantizer is e2m1 with dynamic 16-element blocks and e4m3 block scales, so the block scale is computed at runtime relative to the static global `input_scale`.
  - The exact activation-scale rounding is the standard ModelOpt NVFP4 convention: `s_blk = e4m3(amax_blk/(6·input_scale))`, `x_q = rne_e2m1(x/(s_blk·input_scale))` (**UNVERIFIED** detail).
  - W4A16 (BF16 activations) ignores `input_scale`.
- Non-quantized tensors are plain BF16/F32. There are no FP8 weight tensors in this checkpoint, despite the official Z.ai release being FP8 [06].

### 10.3 Bytes by category (NVFP4 checkpoint) [CKPT]

| category | GB | format |
|---|---|---|
| routed experts, layers 3–44 (42×288) | 171.229 | NVFP4 (W4A4 calibrated) |
| MTP layer 45 routed experts (288) | 14.496 | **BF16** |
| KDA (34 layers) | 9.373 | BF16 (+F32 conv/dt_bias/A_log) |
| MLA attention (11 layers, excl. indexer) | 2.584 | BF16 |
| shared experts (42 layers) | 2.114 | BF16 |
| lm_head | 1.269 | BF16 |
| embed_tokens | 1.269 | BF16 |
| vision (not used) | 1.127 | BF16 |
| dense MLP layers 0–2 | 0.255 | NVFP4 |
| MTP attention + indexer | 0.250 | BF16 |
| DSA indexers (11 layers) | 0.164 | BF16 |
| routers (42) | 0.099 | BF16 + F32 bias |
| mHC (90 modules) | 0.071 | BF16 |
| MTP other (eh_proj, norms) + MTP shared/router | 0.067 + 0.053 | BF16 |
| norms | 0.001 | BF16 |
| **total** | **204.42** | text-only 203.29 |

Per-layer weight bytes:
- KDA layer: 275.68 MB. q/k/v/o are 4 × 67.1 MB; the low-rank gates, b_proj and conv make up the rest.
- MLA layer incl. indexer: 249.83 MB (q_a 12.6, q_b 50.3, kv_a 4.2, kv_b 33.6, o 134.2, indexer 14.9).
- mHC pair: 1.57 MB.
- Shared expert: 50.3 MB.
- Router: 2.36 MB.
- Dense MLP (NVFP4): 84.9 MB.

### 10.4 Decode weight bytes per token (batch 1, checkpoint precision)

| component | MB/token |
|---|---|
| routed experts 8 × 42 × 14.156 MB | 4,756 |
| KDA (34 × 275.7) | **9,373** |
| MLA + indexer (11 × 249.8) | 2,748 |
| shared experts (42 × 50.3) | 2,114 |
| lm_head | 1,269 |
| dense MLP (3 × 84.9) | 255 |
| routers | 99 |
| mHC | 71 |
| **total weights** | **≈ 20,685** |
| KDA state read+write (fp32) | 285 |
| MLA KV (dense regime, latent) | 11 KB × context |

On a single device at ~245 GB/s effective this is ~85 ms per token. Requantizing KDA, MLA, shared experts and lm_head to NVFP4 (≈ 0.28× BF16 bytes) would cut the total to ≈ 9.5 GB. **Weight-only requantization of the BF16 projections is the first-order speed lever**, as with Qwen (08 §8).

### 10.5 Two-GPU TP2 memory and traffic estimate (our design, not from a source)

Split rules (all mathematically exact, given an all-reduce after each row-parallel output):
- KDA: split by heads (32/32).
  - q/k/v_proj, conv, dt_bias, f_b_proj and g_b_proj are column-split (8192 → 4096 per GPU); b_proj and A_log are split by head.
  - f_a_proj and g_a_proj (→128) are replicated or computed once and broadcast.
  - o_proj is row-split, then all-reduce.
  - The o_norm weight is shared, and the norm is per head, so it is local.
- MLA: split heads 32/32.
  - q_b_proj and kv_b_proj are column-split by head; o_proj is row-split, then all-reduce.
  - q_a_proj, kv_a_proj, their norms and the **latent cache are replicated**.
- Indexer: replicate (164 MB total, tiny), or split its 32 heads and all-reduce the partial `I[b]` (nb floats).
- Experts:
  - TP: split the intermediate 2048 → 1024 per GPU. Gate/up rows and down columns are aligned to the 16-element scale groups, since 1024 is a multiple of 16. All-reduce after down.
  - Alternatively EP 144/144 (load imbalance at batch 1).
- Shared and dense MLP: TP on the intermediate dimension.
- lm_head: vocab split (77,440 rows each), then gather logits or top-k.
- Embedding: vocab split, plus all-reduce of the row (or replicate it, +0.63 GB).
- mHC: the 4 streams and the 24-way mixing are computed **redundantly on both GPUs**, after the sub-block output all-reduce.

| per GPU | GB |
|---|---|
| routed experts | 85.61 |
| KDA | 4.69 |
| MLA (split part 1.20 + replicated q_a/kv_a 0.19) | 1.39 |
| indexer (replicated) | 0.16 |
| shared experts | 1.06 |
| lm_head + embed (vocab split) | 1.27 |
| dense MLP | 0.13 |
| router + mHC + norms (replicated) | 0.17 |
| **main model** | **≈ 94.5** |
| MTP as shipped (BF16 experts 7.25 + rest 0.19) | +7.4 → ≈ 101.9 |
| MTP with experts requantized to NVFP4 (288 × 14.16 MB = 4.08 GB total) | +2.2 → ≈ 96.7 |

- Per-sequence state per GPU: KDA 73.8 MB; latent KV 11.3 KB/token (replicated), i.e. 11.8 GB at 1M tokens, or half that with an FP8 latent.
- Per-token decode bytes per GPU: (20.69 − 0.52 replicated)/2 + 0.52 ≈ **10.6 GB**, i.e. ~43 ms at 245 GB/s, which is a ~23 tok/s ceiling. All-reduces: 2 per layer (after the attention/KDA o_proj and after the MLP/MoE; mHC needs none), i.e. 90 all-reduces of 8 KB (bf16 [4096]) per token.
- With the BF16 projections requantized to NVFP4: ≈ 4.9 GB/GPU, a ~50 tok/s ceiling before speculation.

---

## 11. Tokenizer, special ids, chat template, sampling [CFG]

- `tokenizer.json`: byte-level BPE, 154,820 base tokens plus 36 added (154820..154855). The GPT-style split regex uses `\p{N}{1,3}`. `TokenizersBackend`; no BOS added by the tokenizer.
- Special ids:

  | id | token |
  |---|---|
  | 154820 | `<|endoftext|>` (eos, pad) |
  | 154821 / 154822 / 154823 | `[MASK]` / `[gMASK]` / `[sMASK]` |
  | 154824 / 154825 | `<sop>` / `<eop>` |
  | 154826 / 154827 / 154828 / 154829 | `<|system|>` / `<|user|>` / `<|assistant|>` / `<|observation|>` |
  | 154830 / 154831 | `<|begin_of_image|>` / `<|end_of_image|>` |
  | 154841 / 154842 | `<think>` / `</think>` (not special) |
  | 154843 / 154844 | `<tool_call>` / `</tool_call>` |
  | 154845 / 154846 | `<tool_response>` / `</tool_response>` |
  | 154847–154850 | `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>` |
  | 154851 | `/nothink` |
  | 154854 / 154855 | `<|image|>` / `<|video|>` |

- **Stop ids** (generation_config): `[154820 <|endoftext|>, 154827 <|user|>, 154829 <|observation|>]`.
- Sampling defaults: `do_sample true, temperature 1.0, top_p 0.95`.
- Chat template:
  - The prompt starts with `[gMASK]<sop>`.
  - Then `<|system|>Reasoning Effort: Max` (default `reasoning_effort` = max; `low`/`high` are accepted).
  - Roles are rendered as `<|system|>…`, `<|user|>…` and `<|assistant|>` followed by `<think>…</think>` and the content. Tool results use `<|observation|>`.
  - The generation prompt is `<|assistant|><think>`.
  - `clear_thinking` (default false) controls whether past reasoning is kept.
  - Tool calls use `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>`.

---

## 12. Numerics: where HF uses fp32, eps values, initial states

| op | precision in HF | eps / constants |
|---|---|---|
| RMSNorm (input/post-attn/q_a/kv_a/final/MTP) | stats fp32, normalized →bf16, × bf16 weight | 1e-5 |
| mHC input norm (unweighted, over 16384) | fp32 | **1e-5** (rms_norm_eps) |
| mHC mix linear, sigmoid, softmax, Sinkhorn, pre-weighted sum | fp32 (`fn.float()`) | hc_eps 1e-6 (pre +eps; softmax +eps; every denominator +eps); 20 iterations |
| mHC write | bf16 (post, comb cast to bf16; bf16 matmul) | |
| final stream mean | bf16 tensor mean | |
| KDA conv | fp32 (weights fp32), output →bf16 | |
| KDA forget gate g | fp32 (`f` →fp32, + fp32 dt_bias, fp32 A_log) | lower bound −5.0 |
| KDA beta | sigmoid on bf16 → fp32 | |
| KDA l2norm q,k; recurrence; state | fp32 | 1e-6 inside sqrt; q scale 128^−0.5 |
| KDA gated norm | fp32 throughout, single →bf16 at the end | 1e-5, sigmoid gate |
| MLA softmax | fp32 → cast bf16 before ·V | scale 1/16 |
| indexer k LayerNorm | PyTorch LayerNorm on bf16 (fp32 internal) | **1e-6**, affine |
| indexer pooling softmax | fp32 logits, probabilities →bf16, weighted sum bf16 | |
| indexer scores, relu, head-weighting, topk | fp32 | 128^−0.5, 32^−0.5 |
| router | fp32 linear, sigmoid, bias add, renorm (+1e-20), ×2.5 | |
| SwiGLU clamp | on bf16 projections | gate ≤ 10, up ∈ [−10, 10] |
| expert output × routing weight | fp32 product → bf16; bf16 accumulate | |

Initial states:
- KDA S = 0 (fp32) and conv window = 0 at sequence start.
- The MLA/indexer caches start empty. The first 3 tokens have no complete pool, so they attend only to the tail, which is all previous tokens — still dense.

Things HF does **not** do (so our engine must not either): no residual scaling, no logit softcap, no attention sinks, no sliding window, no QK-norm in MLA (only the latent norms), no bias terms.

---

## 13. Implementation checklist / gotchas

1. **Norm weights are plain `w`** everywhere (RMSNorm, gated norm); there is no `(1+w)` anywhere in this model. This is the opposite of Qwen-4exp's convention; do not reuse that code path blindly.
2. **The mHC input norm eps is 1e-5, not hc_eps.** hc_eps (1e-6) is only in pre, softmax and Sinkhorn.
3. **The Sinkhorn starts with a row softmax, then a column normalization**, followed by 19 × (row, column). The write uses `comb` **transposed**: output stream s = Σ_r comb[r,s]·R[r].
4. **pre is not normalized**: the collapse is Σ pre_s·H_s with pre ∈ (0,1). post ∈ (0,2).
5. **The final head is a mean over the streams**, then the final RMSNorm. There is no mixer.
6. **KDA decay is per channel**: g has shape [64,128] and indexes the key dimension of S. g = −5·sigmoid(e^{A_log}·(f+dt_bias)) and the softplus branch is unused. beta = sigmoid(b) with no scaling.
7. **KDA conv runs on q, k and v** (3×8192 channels), with fp32 weights and SiLU. The conv state holds pre-conv bf16 projections.
8. **KDA q gets 128^−0.5 after the L2 norm**, and the L2 eps is inside the sqrt.
9. **The KDA gated norm** is per head over 128 dims with a shared [128] weight and a sigmoid gate from the low-rank g_a→g_b path. eps 1e-5.
10. **MLA kv_b_proj layout** per head is [k 256 | v 256] in 512-row blocks. Cache the normalized 512-d latent and absorb.
11. **The indexer LayerNorm has a bias, eps 1e-6.** The pooled key is a per-channel softmax over 4 tokens of (gate logits + ape). relu comes before the per-head weighting, and the head weights are scaled by 32^−0.5.
12. **Selection is dense up to p = 2050.** After that: top-512 pools + tail. A pool is a candidate only when complete and causally visible.
13. **Router**: selection uses sigmoid + bias; the weights use sigmoid without bias, renormalized, ×2.5. n_group = 1.
14. **Clamped SwiGLU in every MLP** (gate ≤ 10, |up| ≤ 10), including the shared expert and the dense layers 0–2.
15. **NVFP4** is low-nibble first with row-major e4m3 group-16 scales and an fp32 per-tensor scale_2. Gate and up share scale_2 and input_scale.
16. **MTP wiring is UNVERIFIED** (§9.2). Use the acceptance test before relying on it.

## 14. UNVERIFIED list

- MTP: which main-model hidden feeds `hnorm` (pre- vs post-final-norm mean of the streams); concat order in `eh_proj`; residual structure of the MTP block (no mHC tensors); semantics of `index_share_for_mtp_iteration`.
- `torch.topk` tie-breaking order for the indexer and router (relevant only at exact ties).
- Exact NVFP4 activation-quantization rounding for W4A4 (block-scale formula as stated is the ModelOpt convention; not in an allowed source).
- Quality impact of an FP8 latent KV cache (the checkpoint declares FP8 KV with scale 1.0 but ships no scales).
- Cos-similarity of absorbed-MLA vs HF expanded-KV bf16 rounding (expected ≥ 0.9999; to be measured).
- Bandwidth figures (245 GB/s effective per Spark) are from our earlier measurements, not from these sources.
