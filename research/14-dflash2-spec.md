# DFlash2 drafter for GLM-5.3-Flash: inference specification (2026-10-06)

This spec describes the exact inference algorithm of IncoAI's DFlash2 drafter (`incoai/GLM-5.3-Flash-DFlash2`), as
Slipstream implements it in CUDA. Items we could not pin down are marked **UNCONFIRMED**.

Notation: `D = 4096` (draft and target hidden size), `B = 8` (block size), `G = 256` (conv groups = D/16),
`K = 16` (selector top-k), `r = 256` (selector rank), `V = 154880` (vocabulary), `H = 32` query heads,
`Hkv = 8` KV heads, `hd = 128`, `F = 12288` (MLP width), `W = 2048` (config `sliding_window`).
`P` is the number of committed tokens: they have target KV and target taps, so the next token to draft *from* (the
"pending"/"bonus"/"anchor" token) sits at absolute position `P`. Positions are 0-based absolute token positions in
the sequence (prompt token 0 = position 0).

---

## 0. Source

| Source | Version | License | Used for |
|---|---|---|---|
| HF `incoai/GLM-5.3-Flash-DFlash2`: `config.json`, model card `README.md` | rev `bf582e4eacc1810f76656d1811693ff6c6737d2a` | CC BY-NC-ND 4.0 (weights + card) | config, shapes |

---

## 1. Overview of one decode round

```
state: committed tokens 0..P-1 (target KV + drafter context KV), pending token t_P (sampled by the target, not yet
       run through the target).

1. DRAFT   block rows i = 0..7 at positions P+i: row 0 = embed(t_P), rows 1..7 = embed(MASK=154856).
           5 drafter layers (attend to the drafter context KV + the 8 block rows, no causal mask) -> final norm.
           Rows 1..7 -> target lm_head -> top-16 candidates per row -> selector walk from anchor t_P
           -> drafts d_1..d_7 (d_i is the guess for the token AT position P+i).
2. VERIFY  target forward on [t_P, d_1, ..., d_n] (n <= 7) at positions P..P+n, also capturing 5 taps per row.
           Standard chain accept -> a accepted drafts, plus a new bonus token.
3. ABSORB  the drafter context grows by the kept rows (a+1 of them: t_P and d_1..d_a) at positions P..P+a:
           ctx = RMSNorm_hidden(fc(taps)) -> per layer K = rope(k_norm(Wk ctx)), V = Wv ctx.
           P += a+1; the new bonus becomes the pending token.
```

Prefill: the target runs the prompt `0..L-1` and captures taps for each row. Those rows are absorbed as context at
positions `0..L-1`, the target samples `t_L`, and the first round drafts from `P = L`.

---

## 2. Target feature capture (question A)

**What is captured.** For each target layer id `k ∈ {5, 14, 24, 33, 42}` (**0-based** decoder-layer indices of the
45-layer target), take the **completed output of layer k**: the full mHC residual state after that layer's FFN
`hc_post`. Equivalently, this is the 4-stream state that enters layer `k+1`, before its attention `hc_pre`. Collapse
the 4 streams by an **unweighted mean**:

    tap_k[t] = bf16( (H0 + H1 + H2 + H3) / 4 )        H_s = stream s of the [4, 4096] bf16 state, fp32 sum

This is the same contraction GLM uses before its final norm. It is *not* the collapsed input of a sub-block (no
`hc_pre` weights), *not* one stream, and *not* normalized. Capture points are therefore the inputs of layers
`[6, 15, 25, 34, 43]`.

**dtype.** bf16 per tap. The draft input per token is the **concatenation in ascending layer order**:
`f[t] = [tap_5 | tap_14 | tap_24 | tap_33 | tap_42] ∈ bf16^{20480}` (`target_layer_ids` order).

**Projection.** `c[t] = RMSNorm(fc.weight · f[t]; hidden_norm.weight, eps 1e-5) ∈ bf16^{4096}`
(`fc.weight` is [4096, 20480], no bias). There is no per-tap norm before fc.

**Rows that need taps.** Every row whose token becomes committed: all prompt rows (only the last `W-1 = 2047` are ever
attended, §3.3), plus every kept verify row. Kept means the pending row and its accepted drafts, *not* the new bonus
token.

---

## 3. Drafter network and context handling (questions B, D, G)

### 3.1 Context K/V (the "KV injection")

The projected features are never run through the drafter layers. For each drafter layer `l` and each committed
position `p`:

    Kctx_l[p] = RoPE_p( headwise_RMSNorm( Wk_l · c[p]; k_norm_l ) )     # [8 heads, 128]
    Vctx_l[p] = Wv_l · c[p]                                              # [8 heads, 128]

- The same `c[p]` feeds all 5 layers, each through its own `k_proj`/`v_proj`/`k_norm`.
- **No** `input_layernorm`, **no** conv, no Q, no o_proj, no MLP for context rows.
- RoPE position = the token's **absolute position p**, the same position the target used for that token.
- The result is written to a per-layer drafter KV cache at slot `p` (or `p mod ring`). It is computed **once** when
  the row is committed and reused in all later rounds. Only context rows persist; block rows are scratch.
- Only **committed rows** are appended: prompt rows at prefill, and after each verify the first `a+1` verify rows.
  Rejected rows are never appended, so no rollback is needed.

### 3.2 Block rows and layer stack

Input: `x0[i] = E_target[id_i]` for `i = 0..7`, with `id_0 = t_P` (pending/bonus token) and `id_1..7 = 154856`
(MASK). `E_target` is the **target's** bf16 embedding table, used unscaled (scale 1.0). Note: 154856 is the first of GLM's padding
rows (154856..154879, see `10-glm53-spec.md`). Use the stored row as is.

Block row `i` has position `P + i` (`q`, `k` RoPE).

Per layer `l` (pre-norm, Qwen3-style, plus two convs per sub-block):

    # attention sub-block
    u  = RMSNorm(x; input_layernorm_l)                       # [8, D]
    Ka = Wkp^attn_l · u                                       # [8, 1024]: dynamic kernels from the NORMED input
    u' = Conv(u;  base^attn_l[side 0], Ka[side 0])            # conv BEFORE attention
    q  = RoPE(headnorm(Wq u'; q_norm)),  k = RoPE(headnorm(Wk u'; k_norm)),  v = Wv u'
    write k, v of the 8 block rows into the layer's cache at positions P..P+7 (scratch; overwritten later)
    a  = Attn(q; [Kctx window ; k], [Vctx window ; v])        # §3.3
    o  = Wo · a                                               # [8, D]
    x  = x + Conv(o; base^attn_l[side 1], Ka[side 1])         # conv AFTER attention, SAME Ka, then residual
    # MLP sub-block
    u  = RMSNorm(x; post_attention_layernorm_l)
    Km = Wkp^mlp_l · u
    u' = Conv(u;  base^mlp_l[side 0], Km[side 0])
    m  = Wdown · ( silu(Wgate u') ⊙ (Wup u') )
    x  = x + Conv(m; base^mlp_l[side 1], Km[side 1])

After 5 layers: `h[i] = RMSNorm(x[i]; norm.weight)`. Only rows `i = 1..7` are used further.

### 3.3 Attention (mask, window, scale)

- Scaled dot product, scale `1/sqrt(128)`, softmax in fp32. GQA: query head `h` uses KV head `h // 4`.
- Config `is_causal: false`. **Block keys:** every block row sees all 8 block rows, both directions.
- **Context keys:** a block row at position `q = P+i` sees context key `p < P` iff `q − p ≤ W − 1 = 2047`.
  The HF transformers convention counts the current token inside the window, so the stored window is
  `sliding_window − 1 = 2047`. Row 0 sees 2047 context keys and row 7 sees 2040. The window is applied **per query
  row**, not as one fixed slice.
- The window never cuts block keys.
- Consequence: context rows older than `P − 2047` are never read. A ring of `2047 + 8` rows and prefill of only the
  last 2047 prompt rows both preserve the drafts exactly.

### 3.4 Two-tap grouped dynamic convolution (question D)

`Conv(x)_t = k_{t,0} ⊙ x_t + k_{t,1} ⊙ x_{t−1}`, applied before and after each attention and FFN sublayer of all 5
layers; every 16 channels share one dynamic correction.

Tensors per conv: `base_kernel` [2, 2, 4096] = **[side, tap, channel]** (side 0 = input side, used before the
sublayer; side 1 = output side, used after it), and `kernel_projection.weight` [1024, 4096] (no bias).

Dynamic part: `Kdyn[t] = kernel_projection · u[t] ∈ R^{1024}`, computed once per sub-block from the **normed input**
`u` (before the side-0 conv). It is laid out as `[side(2), tap(2), group(256)]`, row-major: index
`side·512 + tap·256 + g`.

Coefficient for row t, channel c (with g = c div 16, so channels 16g..16g+15 share a correction):

    coef_{s,τ}[t, c] = base[s, τ, c] + Kdyn[t][s, τ, g]

Convolution along the **block-row axis** (the 8 positions of one block), causal, two taps:

    Conv_s(y)[t, c] = coef_{s,0}[t,c] · y[t,c] + coef_{s,1}[t,c] · y[t−1,c]     with y[−1] := 0 (row 0 has no tap 1)

- `y` is `u` for side 0 and the sublayer output (`o` after o_proj, or `m` after down_proj) for side 1. The side-1
  convolution reuses the `Kdyn[t]` computed from `u`.
- There is no activation and no bias. The residual add happens after the side-1 conv.
- Context rows never go through the conv. The conv never crosses a block boundary (the in-block row index is
  `row mod block_size`, and tap 1 is zero at row 0).
- With `base[:, 0] = 1`, `base[:, 1] = 0` and a zero projection the conv is the identity (the training init).
  Inference uses the trained values.

### 3.5 MLP and norms

- MLP: SwiGLU, `silu(gate) ⊙ up`, then down; no clamp/limit (GLM's swiglu limit does not apply to the drafter).
- All RMSNorms: weight × x̂, eps `1e-5` (`rms_norm_eps`), statistics in fp32. Qwen3 convention: normalize in fp32,
  round to bf16, multiply by the bf16 weight. `q_norm`/`k_norm` act per head over 128 dims, before RoPE.
- RoPE: `rope_type default`, theta 10000, full `head_dim` 128, **NeoX/rotate-half pairing** (dims `j` and `j+64`),
  `inv_freq_j = 10000^(−2j/128)`, j = 0..63, angle = position × inv_freq (fp32). Applies to Q and K of block rows and
  to K of context rows. No scaling (max_position 1,048,576 is only a limit).

---

## 4. Block layout, outputs and logits (question C)

- 8 rows: row 0 = pending token `t_P` (the last token the target sampled, also the first row of the coming verify
  window). Rows 1..7 = MASK (154856).
- Row `i ≥ 1` predicts the token **at its own position** `P+i` (not "next token"): `d_i` is the draft for position
  `P+i`. Row 0's output is discarded.
- **7 drafts per block** at block size 8. Shorter verify windows just truncate the chain. The drafter always runs
  all 8 rows, so truncation does not change the earlier drafts.
- Drafter logits: `z[i] = W_lmhead_target · h[i]` (target's untied `lm_head` [154880, 4096], bf16 matmul, fp32
  results), with no extra norm and no temperature for the top-k. `output_multiplier = 1.0` and no softcap: both are
  absent from `dflash_config`. The top-k runs over the whole 154880-row table; padding ids 154856..154879 are *not*
  excluded.
- The drafter has **no embedding and no lm_head of its own**: the target's are used.

---

## 5. Candidate selector (question E)

Inputs for rows `i = 1..7` (call them slots `e = 0..6`, slot e ↔ position P+1+e):
- `h[e]` = final-normed drafter hidden (the same tensor fed to lm_head).
- `cand[e, 0..15]`, `U[e, 0..15]` = top-16 token ids and their **raw logits** (fp32) of `z[e]`, sorted in descending
  order. Under vocab-parallel TP, each rank takes its local top-16, and the lists are merged into a global top-16.
- `hp[e] = hidden_projection.weight · h[e] ∈ R^256` (no bias, **no nonlinearity**: a linear context gate used
  multiplicatively).
- Codebooks `A = predecessor_codebook` [V, 256], `Bc = successor_codebook` [V, 256] (stored bf16).

**Transition score** for slot e, predecessor token `a`, candidate `b = cand[e, c]`:

    S_e(a, c) = U[e, c] + Σ_{j<256} A[a, j] · hp[e, j] · Bc[b, j]

Unary = raw logit. No log-softmax is needed, since all uses are per-row softmax/argmax, which are shift-invariant.
Edge weight = **1.0**.

**Predecessor of slot 0 = the anchor `t_P`** (the known last token). For slot `e ≥ 1`, the predecessor is the token
chosen at slot e−1. So yes, the first draft is conditioned on the last token.

**Walk (greedy):** left to right, one path, no Viterbi/DP:

    prev = t_P
    for e in 0..6:  c* = argmax_c S_e(prev, c);  d_{e+1} = cand[e, c*];  prev = d_{e+1}

Ties go to the lowest candidate index (candidates are sorted by descending logit, so that is the higher-logit
candidate).

**Walk (sampling, temperature T > 0):** at each slot, `q_e = softmax(S_e(prev, ·) / T)` over the 16 candidates. Draw
`c*` from `q_e` (inverse CDF with one uniform per slot), set prev to the drawn token, and continue. Return the tokens
and the per-slot distributions `q_e` (sparse over the 16 candidate ids) for the verifier. T is clamped to ≥ 1e-5.
The draw uses only the temperature: the request's top-k/top-p are not applied to q.

**Output:** one linear draft `d_1..d_7` (plus `q_1..q_7` when sampling).

Selector cost per block: 7×16 `Bc` rows + 7×16 `A` rows (≈ 112 KB bf16 gathered), 7 × (256×4096) for `hp`, and
7×16×256 MACs.

---

## 6. Verification (question F)

### 6.1 Rejection-sampling verify

Verify window = `[t_P, d_1, …, d_7]` (8 rows) at positions `P..P+7`, using the target's normal causal
verify/extend forward.
- **Greedy:** `y_j = argmax target_logits[row j]`. Accept the longest prefix with `d_{j+1} == y_j`. With `a` accepted
  drafts, the bonus is `y_a`. Commit `t_P, d_1..d_a`, then the bonus becomes the next pending token.
- **Sampling:** standard chain speculative (rejection) sampling. `p_j` = the target's processed distribution at row j
  (temperature, plus top-k/top-p if requested). `q_j` = the selector's distribution, scattered from the 16 candidates
  into a dense vocab vector (zero elsewhere). Accept `d_{j+1}` with probability `min(1, p_j(d)/q_j(d))`. On the first
  rejection, sample from `normalize(max(p_j − q_j, 0))` (fall back to `p_j` if that is all zero). If all 7 are
  accepted, sample the bonus from `p_7`. This is exact, because the draft really was sampled from q.

### 6.2 Keyed (coupled) verify

Slipstream's coupled drafts never use q. The target's sample at absolute position `p` is position-keyed: temperature
→ top-k → top-p → inverse CDF with `u = Philox(seed, subsequence = p)`. Every row depends only on its own logits and
position, so a row sampled inside a verify window gets exactly the token the serial decoder would sample. Verify
accepts a draft iff it equals the target's keyed sample at that row, so replies are bit-identical to serial decoding.

### 6.3 Draft-length truncation

- Walk up to 7 drafts. After each pick, multiply a running product by `softmax(score)[pick]`. Stop when the product
  drops below a threshold, but always keep ≥ 1 draft.
- Or keep the k that maximizes `E[tokens|k] / round_ms[k]`, using the cumulative products of the per-draft
  confidences and the measured verify cost table.
- Truncation only shortens the window. The picks are unchanged.

### 6.4 Copy drafts

These are prompt-lookup drafts: if the end of the context (prompt + reply so far + pending token) occurred earlier,
propose the tokens that followed it. **Combination is per round and exclusive:** if a copy proposal is taken, the
round verifies the copied drafts and does **not** run DFlash2 (nor MTP). Otherwise DFlash2 drafts. They are never
merged into one window or a tree. The drafter still absorbs the taps of every committed row each round (copy rounds
included), so its context stays complete.

---

## 7. Numerics notes (question G)

- Weights bf16. Activations bf16 between ops. Matmul accumulation fp32. Softmax, norms and RoPE angles fp32.
- Conv coefficients: compute `base + delta` in fp32, round it to bf16, then multiply in fp32 and round the output
  to bf16 (fp32 math, bf16 store). Pure bf16 tensor arithmetic differs at sub-ULP level. **UNCONFIRMED** which one
  matches training, and it is not acceptance-relevant.
- Logits/top-k in fp32. Selector edges: fp32 accumulate over the bf16 codebooks.
- Tie-breaking in the top-k merge across TP ranks: sort the merged 2×16 list by (value desc, id asc).
- Attention: scale `hd^-0.5`, plain softmax (no sinks, no softcap, no V scale for this checkpoint).

---

## 8. Implementation notes for Slipstream

### 8.1 Weights and traffic

Checkpoint ≈ 2.34 GB bf16 (5 × 402.6 MB layers + fc 167.8 MB + two codebooks 2 × 79.3 MB + small tensors).

Per **draft block** (8 rows), read:

| tensor | bytes (bf16) |
|---|---|
| 5 × (q 33.6 MB + k 8.4 + v 8.4 + o 33.6 + gate 100.7 + up 100.7 + down 100.7 + 2 conv kernel_projection 2×8.4) | 2.01 GB |
| target **lm_head** for 7 rows (full 154880×4096) | **1.27 GB** |
| hidden_projection (2 MB), codebook rows (~112 KB), norms/base kernels, 8 embedding rows | ~2 MB |
| drafter context KV in window: 5 layers × 2047 rows × 2 × 8 × 128 × 2 B | 21 MB |

That is ≈ 3.3 GB per block at bf16, single GPU (~12 ms at GB10's ~273 GB/s). With TP2 (heads 16/4, MLP 6144 per
rank, o/down row-parallel with one reduce each per layer, lm_head vocab-split with local top-16 and a 2×16 merge),
each rank reads ≈ 1.65 GB. Quantizing the drafter or a draft copy of lm_head changes only the acceptance
rate, never the output. The lm_head read is the largest single item: consider an FP8/NVFP4 *draft copy* of lm_head
for candidate generation. The verify keeps the BF16 head.

Compute per block ≈ 2 × 8 × 1.0 G + 2 × 7 × 0.63 G ≈ 25 GFLOP. That is bandwidth-bound, so the 8 rows cost about
the same as 1.

Per **context update** (kept rows, n = a+1 ≤ 8, batched): fc 168 MB + 5 × (k 8.4 + v 8.4) = 252 MB. Fold it into
the next block's launch, or into the verify tail.

### 8.2 Target-side changes (minimal)

1. In every target forward that can commit rows (prefill chunks, verify windows), write
   `tap[row, slot] = bf16(mean_s H_s)` after layers 5, 14, 24, 33, 42 (0-based, i.e. at the inputs of layers 6, 15,
   25, 34, 43) into a `[rows, 5, 4096]` bf16 buffer. That is 40 KB per row: 5 extra stream-mean kernels or one fused
   epilogue in the mHC post of those layers.
2. After acceptance, hand the first `a+1` rows (pending + accepted drafts) to the drafter's context update at
   positions `P..P+a`. The bonus token's taps are taken in the next verify, where it is row 0.
3. Prefill: only the last 2047 prompt rows need taps and a context update (the window), at their absolute positions.
4. Keep `t_P` (the pending token id) and `P`. The drafter needs nothing else from the target: no KV, no logits
   except lm_head weights, and the embedding table.
5. Rounds drafted by MTP or copy (if we mix) must still feed the kept rows' taps to the drafter: immediately, or
   as a backlog before the next DFlash2 block.
6. Prefix cache / snapshots: save the drafter's window (≈ 2047 rows × 20 KB = 41 MB TP1, 20 MiB/rank TP2), or the
   taps, with each kept prompt state.

### 8.3 Drafter state

- Per layer K/V ring of ≥ 2047 + 8 rows × [8 heads × 128] bf16 (plus block scratch at positions P..P+7, which the
  next context update overwrites).
- Static buffers: 8 block rows, top-16 (ids, fp32 values) for 7 slots, `hp` [7, 256] fp32. All of this is CUDA-graph
  capturable for a fixed P-on-device. The walk is 7 sequential tiny steps on the GPU.

### 8.4 Verify integration with Slipstream's existing coupled drafts

Slipstream already uses keyed (coupled) sampling (§6.2), so DFlash2 drops in directly: the selector walks greedily
(edge weight 1), verify accepts on equality, and no q is needed. Truncate with the confidence-product rule or with the
cost-model rule (§6.3), which fits Slipstream's measured verify-window cost table (GLM R1 27.5 ms, +7.5 ms per row,
from `f9c190f`).

### 8.5 Correctness tests to write first

- Greedy end-to-end equality (drafted == serial) is necessary but says nothing about drafter correctness. Measure
  the **acceptance length** on a fixed prompt set instead (the model card publishes no GLM number: "being
  re-measured").
- Unit-check one block against a torch reference built from §3 on CPU: the conv layout ([side, tap, group]), the
  window off-by-one (2047), row 0 = pending token, and drafts read from rows 1..7.

---

## 9. UNCONFIRMED / open items

1. **Training details of DFlash2** (loss, data, block sampling) are not published. Random anchors,
   block-bidirectional attention and an exp-decaying position weight are likely but **UNCONFIRMED**. This matters only
   if we train our own drafter (research/13).
2. **Conv/selector rounding** (bf16 vs fp32 in coefficient sums and edge einsum): which one training used is
   **UNCONFIRMED**. Expected effect on acceptance is negligible.
3. **Mask-token embedding:** id 154856 is a GLM padding row. We use the stored target row. Whether that row is
   non-trivial (trained or random init) was not checked. Read it from the target checkpoint before debugging low
   acceptance.
4. **Padding ids as candidates:** ids 154856..154879 are not masked out of the top-16. Masking them is harmless but
   deviates from the drafter as trained. Default: do not mask.
5. **Block sizes other than 8:** the conv only uses the in-block row index, so the network runs at any block size
   ≤ 8. Running beyond the trained 8 is outside the trained regime. Use 8.
6. **Real-world GLM acceptance numbers for DFlash2** are not published (the model card says "being re-measured").
