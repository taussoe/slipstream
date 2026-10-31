# 15 — EXL3 weight format and quantizer: specification

Purpose: enough detail to (1) write our own quantizer that emits EXL3 weights (the exllamav3 format) for the
GLM-5.3-Flash routed experts, with our own calibration, and (2) write our own CUDA GEMV kernels that decode the format
bit-exactly.

## 0. Versions, licenses

EXL3 is the weight format of exllamav3 (MIT). Our quantizer can run exllamav3's compiled tile encoder
(`exllamav3_ext`) as its backend.

| Source | Version / commit | License | Notes |
|---|---|---|---|
| github.com/turboderp-org/exllamav3, tag `v0.0.43` | `c5d9c657966ffeeaa9353f0cc899f18629da4a13` (2026-06-14) | MIT | `exllamav3_ext` of this version is the reference for the decoder tests (§12). **Has no GLM-5.x architecture** (see §9) |
| github.com/turboderp-org/exllamav3, `master` HEAD | `16a49792a3c93d8432d72e6c4bce800841566577` (2026-10-03, v1.5.4) | MIT | Current quantizer. GLM-5.x support arrived in `04b21ee` (GlmMoeDsa, 2026-08-16) and `21b944d` (Glm5Next, 2026-08-27), first tag v1.4.5 |

The format itself is identical between v0.0.43 and HEAD for integer bitrates; HEAD adds half-integer bitrates (§4.8)
and changes quantizer defaults (§6.12). The decode in §4 is verified for self-consistency (packer ↔ decoder, perm
formula) with a scratch script, not yet against `ext.reconstruct` on a GPU (§12 gives the test).

---

## 1. Conventions and tensor inventory

EXL3 stores every linear layer as **W of shape [K, N] with K = in_features, N = out_features**, so that
`y = x · W` for a row vector x. That is the transpose of the HF `weight` ([out, in]). Requirements:
K % 128 == 0 and N % 128 == 0 (Hadamard blocks; the quantizer also asserts N % 128 == 0). GLM-5.3-Flash routed
experts: D = 4096, moe_intermediate = 2048, so gate/up are K=4096, N=2048 and down is K=2048, N=4096.

Per linear layer (key prefix e.g. `model.language_model.layers.10.mlp.experts.7.gate_proj`):

| Tensor | dtype | shape | meaning |
|---|---|---|---|
| `trellis` | int16 (read as uint16) | [K/16, N/16, 16·bits] | packed bitstream, one 256-weight tile per (k-tile, n-tile). bits = shape[-1] / 16 |
| `suh` | f16 | [K] | input-side signed scale (random sign × input-channel scale) |
| `svh` | f16 | [N] | output-side signed scale (random sign × output-channel scale) |
| `mcg` | int32 [] (scalar; numel 1) | | presence ⇒ codebook "mcg". Value = 0xCBAC1FED reinterpreted as int32. **Value is never read**; presence is the flag |
| `mul1` | int32 [] | | presence ⇒ codebook "mul1". Value = 0x83DCD12D as int32, never read |
| `su`, `sv` | int16 | [K/16], [N/16] | legacy packed sign bitfields, used only when `suh`/`svh` are absent. Bit b of word w (LSB = bit 0) set ⇒ element 16w+b is −1.0, clear ⇒ +1.0 (pure signs, no magnitudes) |
| `bias` | f16 | [N] | optional |

Codebook selection: `mcg` present → cb 1; else `mul1` present → cb 2; else cb 0 ("3INST"). (A tensor never has both.)
Trellis memory layout is row-major: tile (kt, nt) starts at uint16 offset `(kt · N/16 + nt) · 16·bits`, so a whole
k-tile row of tiles is contiguous and tiles of the same column are `N/16 · 16·bits` uint16 apart.

---

## 2. What the stored tensors mean (reconstruction)

Let Q ∈ R^{K×N} be the matrix of decoded codebook values (§4). Let H₁₂₈ be the 128×128 Sylvester Hadamard matrix
scaled by 1/√128 (§3), and let P_K = blockdiag(H₁₂₈, …) of size K×K and P_N likewise of size N×N. Then

    W_hat = diag(suh) · P_K · Q · P_N · diag(svh)            (K×N, y = x · W_hat)

Inference never forms W_hat. Because H₁₂₈ is symmetric and its own inverse:

    xh = HadamardRows128( x ∘ suh )        // multiply by suh first, then transform each 128-block of x
    z  = xh · Q                             // the trellis GEMV/GEMM
    y  = HadamardRows128( z ) ∘ svh        // transform each 128-block of z, then multiply by svh
    y += bias (if any)

Here HadamardRows128(v) replaces every contiguous 128-element block b of v by b · H₁₂₈ (equivalently H₁₂₈ · b).
The output scale is applied after the transform, the input scale before it. This matches the runtime's
`had_r_128(x, pre_scale = suh)` and `had_r_128(y, post_scale = svh)` and the reference `get_weight_tensor()`.

Precision of the reference kernels (for our tolerance budget, not for bit-exactness): pre-scale multiply in fp16,
Hadamard butterfly in fp32, the 1/√128 factor (0.088388347648) applied in fp32, rounded to fp16 on store.

---

## 3. Hadamard

* Matrix: **Sylvester construction in natural (non-sequency) order**: H₁ = [1]; H₂ₙ = [[Hₙ, Hₙ], [Hₙ, −Hₙ]].
  Equivalently H₁₂₈[i][j] = (−1)^popcount(i AND j). Scaled by 1/√128 so it is orthonormal; symmetric; involutory.
* `util/hadamard_data/` holds non-power-of-two Hadamard matrices (orders 1, 52, 92, 100, 116, 156, 172, 188, 236, 244,
  428) plus Paley constructions for other orders. **None of these is used for EXL3 linear layers**: had_k = had_n = 128,
  and 128 is built by Sylvester doubling from the order-1 file.
* The CUDA kernel computes the transform per warp: lane t owns elements 4t..4t+3, does a 4-point Sylvester butterfly
  in registers, then 5 xor-shuffle butterfly stages over lanes (partner = lane xor 1,2,4,8,16; the lane with the bit
  set keeps partner − self, the other self + partner). Any correct fast Walsh–Hadamard transform in natural order
  gives the same matrix.
* Where: on the input side along K (in blocks of 128 consecutive input channels) and on the output side along N.
  Blocks never straddle 128-aligned boundaries; tensor-parallel splits must therefore be multiples of 128 on the
  side being split.
* suh/svh: the random part is a ±1 vector from `sign(randn)` (zero mapped to +1), seeded per module (§6.3). The
  magnitudes are per-channel scales chosen by the quantizer (§6.5); in HEAD they are additionally refitted after
  quantization (§6.12). So **suh and svh are general signed fp16 scales, not just signs**. Legacy `su`/`sv` bitfields
  carry signs only.

---

## 4. Tile decode (bit-exact)

### 4.1 Tile geometry and element order

A tile covers W rows (K direction) kt·16 … kt·16+15 and columns (N direction) nt·16 … nt·16+15. Its 256 weights are
coded in **tensor-core order**: position p = 0..255 within the tile's code sequence maps to tile-local
(row r, col c) as

    L = p div 8,  j = p mod 8
    r = 2·(L mod 4) + (j AND 1) + 8·((j >> 1) AND 1)
    c = (L div 4) + 8·(j >> 2)

(This is the B-operand fragment layout of `mma.m16n8k16`: lane L holds, for the n-column L/4, the k-rows
2q, 2q+1, 2q+8, 2q+9 with q = L mod 4, first for the left 8 columns (j = 0..3) and then the right 8 (j = 4..7).)
It is the same mapping as exllamav3's `tensor_core_perm` (the list maps code position → row-major index r·16+c) and
as the reconstruct kernel's register-to-tile shuffle; we checked the closed form above against both.

### 4.2 The bitstream ring

Each tile is a ring of R = 256·bits bits, stored in 16·bits uint16 words = 8·bits uint32 words.

**Bit order.** Read the tile's uint16 words as little-endian uint32 words: `w32[i] = u16[2i] | (u16[2i+1] << 16)`.
Ring bit index g (0 ≤ g < R) is bit `31 − (g mod 32)` of `w32[g div 32]` (MSB-first within each 32-bit word).
Equivalently: within each uint32 the *high* uint16 (`u16[2i+1]`) carries ring bits 32i … 32i+15 MSB-first and
the low uint16 carries 32i+16 … 32i+31. (The packer writes a MSB-first uint16 stream and then swaps the two halves
of every 32-bit word.)

**State of position p.** The 16-bit trellis state of code position p is the 16-bit window that **ends** at ring bit
(p+1)·bits, wrapping around the ring:

    state(p) = Σ_{m=0}^{15}  ring[ ((p+1)·bits − 16 + m) mod R ] · 2^(15−m)

i.e. ring bits (p+1)·bits−16 … (p+1)·bits−1, the first one becoming the MSB of the state. Consequences:
* state(p) = ((state(p−1) << bits) | v_p) AND 0xFFFF, where v_p = the `bits` ring bits (p·bits … p·bits+bits−1)
  = the low `bits` bits of state(p). This is a "bitshift trellis" with L = 16, V = 1, k = bits.
* Positions 0 … ⌈16/bits⌉−2 borrow bits from the end of the ring (tail-biting): state(0) consists of the last
  16−bits bits of the ring followed by v_0.
* Every weight costs exactly `bits` stored bits; the tile is self-contained (no inter-tile state).

Valid bits: 1..8 integer (exllamav3 instantiates kernels for 1–8; reconstruct supports 1–8, the fast GEMV 2–4,
the GEMM all). For bits ≥ 8 the windows of consecutive positions overlap by 16−bits bits only.

### 4.3 Codebooks (16-bit state → fp16 value)

All arithmetic on x is uint32, wrap-around (mod 2³²). `fp16(u)` means reinterpreting a 16-bit pattern as IEEE
binary16. RNE = round to nearest, ties to even.

**cb 1, "mcg" (multiplicative congruential; the default in v0.0.43 and the codebook our GLM expert quantizer emits):**

    x  = state · 0xCBAC1FED                  (mod 2^32)
    x  = (x AND 0x8FFF8FFF) XOR 0x3B603B60
    lo = fp16(x AND 0xFFFF),  hi = fp16(x >> 16)
    value = RNE_fp16( lo + hi )              // one fp16 addition (CUDA __hadd)

**cb 0, "3INST" (used when no flag tensor is present):** identical, except the first line is
`x = state · 89226354 + 64248484 (mod 2^32)`.

The AND/XOR step keeps the sign bit and the low 12 bits of each half, forces exponent bits 14..12 to `011` and
flips some mantissa/exponent bits, so each half is an fp16 with |value| in [0.125, 2); the sum of two such halves is
approximately Gaussian. The sum of two fp16 values whose exponents differ by at most 3 is exact in fp32, so a
reference can compute `float(lo) + float(hi)` in fp32 and round once to fp16; that equals the device result.

**cb 2, "mul1" (the default in HEAD; a single multiply, no additive constant):**

    x  = state · 0x83DCD12D                  (mod 2^32)
    s  = byte0(x) + byte1(x) + byte2(x) + byte3(x)      // 0..1020, unsigned bytes
    h  = fp16(0x6400 + s)                    // exactly the value 1024 + s
    value = RNE_fp16( h · k_inv + k_bias )   // single-rounding fused multiply-add (CUDA __hfma)
    k_inv  = fp16(0x1EEE) = 0.00676727294921875   (≈ 1/147.77)
    k_bias = fp16(0xC931) = −10.3828125

A reference can evaluate `(1024 + s) · 0.00676727294921875 − 10.3828125` exactly in fp64 and round once to fp16.
Note the mul1 output is an affine function of the byte sum s (before fp16 rounding); exllamav3 HEAD exploits this
for an int8-activation dp4a GEMV (§8.4).

Codebook statistics over all 65536 states (our computation):

| cb | mean | std | min | max | distinct values |
|---|---|---|---|---|---|
| 3INST | 0.00021 | **1.24371** | −3.957 | 3.973 | 10598 |
| mcg | −0.00004 | 1.24411 | −3.949 | 3.949 | 10746 |
| mul1 | −0.00193 | 1.00031 | −3.453 | 3.348 | 913 |

`codebook_scale = 1.24371088` in quantize.py is exactly the std of the 3INST codebook; it is used for all three
codebooks and the global-scale search absorbs the difference (§6.5).

Test vectors (state → fp16 bits) from our reference implementation of the formulas above; confirm on GPU (§12):

| state | 3INST | mcg | mul1 |
|---|---|---|---|
| 0x0000 | 0x3A25 | 0x3F60 | 0xC2E8 |
| 0x0001 | 0xBB5B | 0x304E | 0x3921 |
| 0x0002 | 0x3B74 | 0xBA13 | 0xB72D |
| 0x1234 | 0xC066 | 0x3E0F | 0xB89E |
| 0x8000 | 0xB7F8 | 0xB915 | 0xBAF2 |
| 0xFFFF | 0xB110 | 0x3ACD | 0xB936 |

There is **no per-tile or per-group scale**. The decoded value is used as is; all scaling lives in suh/svh.

### 4.4 Full reconstruction pseudocode (Q only)

    for kt in 0 .. K/16−1, nt in 0 .. N/16−1:
        u16  = trellis[kt, nt, 0 .. 16·bits−1]
        w32[i] = u16[2i] | u16[2i+1] << 16            for i in 0 .. 8·bits−1
        R    = 256·bits
        for p in 0 .. 255:
            e = (p+1)·bits                            // end of window (exclusive)
            state = 0
            for g in e−16 .. e−1:  state = (state << 1) | bit(w32, g mod R)
            (r, c) = tc_order(p)                      // §4.1
            Q[kt·16 + r, nt·16 + c] = codebook_cb(state)
    where bit(w32, g) = (w32[g >> 5] >> (31 − (g AND 31))) AND 1

Fast extraction used by exllamav3 (for kernel design): a 16-bit window never spans more than two uint32 words, so
load the two words containing ring bits [e−16, e), form the 64-bit value (earlier word high, later word low),
shift right by (32·(last word index + 1) − e) and mask 0xFFFF; consecutive positions of the same lane are further
right-shifts by `bits` of the same 32-bit result as long as they stay inside it. At 4 bpw the 8 positions of lane L
end at bits 32L+4 … 32L+32, so lane L needs only words L−1 (mod 32) and L: one funnel shift plus 16-bit field
extracts give all 8 states. At 2 bpw a lane's 8 windows lie within words (L/2 − 1, L/2), at 3 bpw within two words
found by the same arithmetic.

### 4.5 Byte cost

4 bpw: 128 bytes of trellis per 16×16 tile = exactly 4.000 bits/weight, plus suh (2K bytes) and svh (2N bytes).
GLM expert at 4 bpw: 3 × 4096 × 2048 × 0.5 B = 12.58 MB of trellis + 3 × (4096+2048) × 2 B = 36.9 KB of scales.

### 4.6 Encoder-side packing (inverse of §4.2)

Input: for every code position p the full 16-bit state chosen by the Viterbi search. Packing keeps only the low
`bits` bits v_p of every state and writes v_0, v_1, …, v_255 MSB-first as one bit sequence of length 256·bits into
uint16 words (word q holds sequence bits 16q … 16q+15, first bit in bit 15), then swaps the two uint16 halves of every
consecutive pair (stored[m] = word[m XOR 1]). Correctness requires the states to be ring-consistent (each state's
high 16−bits bits equal the previous state's low 16−bits bits, cyclically), which the tail-biting search guarantees.
Our scratch round-trip test (random ring → states → pack → decode by §4.2) passes for bits 1..8.

### 4.7 tensor_core_perm in the quantizer

The quantizer takes a 16×16 row-major tile, reorders its 256 values into code-position order with the map of §4.1,
runs the trellis search on that 1-D sequence, and un-permutes the reconstructed values. The stored codes stay in
code-position order. So the trellis "time axis" walks the tile in fragment order, not row-major.

### 4.8 Half-integer bitrates (HEAD only, mul1 codebook only; not in v0.0.43)

HEAD adds K = 1.5, 2.5, 3.5 bpw. Code position p consumes D(p) = KA + bit (p mod 16) of MASK new bits, with KA =
floor(K) and MASK = 0xAAAA (odd positions take one extra bit). The state is still the 16-bit window ending at the
prefix sum S(p) = Σ_{i ≤ p} D(i); the ring holds 16·K·16 bits; same MSB-first uint32 convention. Shape:
[K/16, N/16, 16·K] with 16·K = 24, 40, 56. The `mul1` flag is required. Not needed for 4 bpw GLM experts.

---

## 5. Inference math summary for our kernels

For a GEMV with one token: (1) xh = Hadamard128(x ∘ suh) [K]; (2) z[n] = Σ_k xh[k] · Q[k,n] with Q decoded on the fly
from the trellis; (3) y = Hadamard128(z) ∘ svh. Steps 1 and 3 are O(K log 128) and O(N log 128) and can be fused:
the output Hadamard of gate/up and SiLU·mul and the down projection's input Hadamard × suh_down can be one epilogue,
exactly what exllamav3's fused MoE kernel does (§8.3). For MoE, suh of gate and up are separate vectors (separate
tensors) even though they share the Hessian and random signs; their magnitudes differ per tensor.

---

## 6. Quantization algorithm (exllamav3)

The description follows v0.0.43 and notes HEAD differences in §6.12.

### 6.1 Pipeline

`convert.py` processes the model **one module (transformer block) at a time, sequentially**:

1. Calibration state = token rows (§6.2). Embed.
2. For the current block: run the **unquantized** block forward on the current state of every calibration row,
   capturing Hessians (§6.3). The first 5 rows also store reference outputs for error reporting.
3. Quantize every quantizable Linear of the block (§6.4–6.9), each independently given its Hessian.
4. Reload the block from the quantized tensors and run it forward again on all rows: **the input of block i+1 is
   produced by the quantized blocks 0..i** (error propagation is "seen" by later layers' Hessians).
   Reports rfn = ‖y_q − y_ref‖_F/‖y_ref‖_F, cosine error and SQNR on the 5 reference rows.
5. Checkpoint, next block. Finally the head (`head_bits`, default 6) and MTP layers. MTP layers are quantized
   **without calibration** (fallback path, §6.10).

There is **no fine-tuning** of any kind (no layer-wise or end-to-end tuning, no learned codebook).

### 6.2 Calibration data (default)

`cal_rows` = 250 rows × `cal_cols` = 2048 tokens = 512,000 tokens. The rows are a fixed mix from bundled text files
(weights out of 135 → rows): c4 20 → 37 rows (shuffled lines), code 20 → 37 (raw split), multilingual 10 → 18
(shuffled lines), technical 10 → 18 (raw split), wiki 50 → 92 (article split), tinystories 5 → 9, and **uniformly random
token ids 20 → the remainder (39 rows)** to touch the whole vocabulary. In the article-based splitters, articles are
concatenated and cut into exact 2048-token rows; every other row gets BOS/EOS around its articles. No chat template,
no model-generated text. HEAD adds `--cal_data` (a packed token file, typically self-generated traces from
`sc_trace.py`, §6.12).

### 6.3 Hessian capture

* For each Linear with a `qmap` key, the input activations X (rows = tokens, fp16 → fp32) of **the first Linear that
  uses that qmap key** are accumulated as H += Xᵀ X over all calibration tokens; `count` += rows. Linears sharing an
  input share the qmap and thus one H: q/k/v, gate/up, and **all experts' gate and up projections together with the
  shared expert's gate/up** (`block.mlp.input`). Each routed expert's down projection has its own H
  (`block.mlp.{e}.down`); the shared expert's down has `block.mlp.down`.
* **MoE: all experts are activated during capture** (`calibration_all_experts = True`, set for GLM-4-MoE and
  Glm5Next among others). The router still computes weights, but every token is sent through every expert. Hence:
  * the shared gate/up Hessian is the block input over all 512k tokens (unweighted);
  * each expert's down Hessian is built from **all** tokens' intermediate activations silu(g)·u of that expert,
    **not** from the tokens routed to it, and **not** weighted by routing weight (the routing weight multiplies the
    expert output after down, outside H).
  * The forward pass that advances the state (step 4) uses normal top-k routing.
* Finalize (per H, once): H ← H / count; if count == 0 or mean(diag H) < 1e−20 → "fallback" (uncalibrated, §6.10);
  **damping** H_ii += σ · mean(diag H) with σ = `sigma_reg` = 0.025. (HEAD also drops rows with inf/NaN and falls
  back on non-finite H.)
* Random input signs s_u ∈ {±1}^K are drawn here, once per H (so q/k/v share them; all experts' gate and up share
  one s_u). Seed: `torch.manual_seed(module_index)` at the start of each tensor's quantization; s_u is drawn when the
  first tensor of that H is quantized, s_v (output signs) per tensor right after. Exact RNG reproduction is not needed
  for compatibility: signs are stored in suh/svh.
* Rotated Hessian: H_r = P_K · diag(s_u) · H · diag(s_u) · P_K (signs only, no channel scales; see §6.12
  "scaled_hessian" for why that matters).

### 6.4 Block LDL decomposition

* Cholesky H_r = C Cᵀ (C lower triangular). On failure: add 2σ · mean(diag) to the diagonal and retry, up to 10 times.
* With b = 16, take the 16×16 diagonal blocks C_ii, and form L = C · blockdiag(C_ii)⁻¹. L is block-unit-lower-
  triangular (identity 16×16 diagonal blocks), H_r = L · D · Lᵀ with D = blockdiag(C_ii C_iiᵀ).
* Set the diagonal of L to zero, so L is strictly lower triangular and the diagonal 16×16 blocks are all zero.

### 6.5 Incoherence processing and scales ("regularize")

Input: W [K, N] fp32 (original), signs s_u [K], s_v [N]. Steps:

1. **Output-channel scales**: σ_n = RMS over k of W[:, n]; normalize σ ← σ / mean(σ). If enabled
   (`--out_scales always` is the v0.0.43 default; `auto` uses a heuristic, HEAD default auto, §6.12), set
   v = s_v ∘ σ (zero columns get 0.1 temporarily); else v = s_v.
2. W ← W / v (column-wise).
3. W ← W · P_N (Hadamard on the output side).
4. **Input-channel scales**: ρ_k = RMS over n of row k of the current W (zero → 0.1). Set
   u = s_u ∘ ρ / (−codebook_scale) (note the **negative sign**; it is just a sign convention absorbed into suh).
   W ← diag(u)⁻¹ · W. Each row now has RMS ≈ codebook_scale = 1.2437, the std of the codebook.
5. W ← P_K · W (Hadamard on the input side). This is the "regularized" weight W_r.
6. **Global scale g** (§6.6): W_r ← g · W_r, u ← u / g.
7. Columns that were exactly zero get v = 0.

After quantizing W_r to Q: suh = fp16(u), svh = fp16(v). By construction diag(u)·P_K·W_r·P_N·diag(v) = W.

### 6.6 Global scale search

Sample tiles of W_r along a wrapped diagonal: for i in 0..max(tiles_k, tiles_n)−1 and w in 0..2, the tile
(i mod tiles_k, (i+w) mod tiles_n). For a candidate g, quantize (g × tiles) with the plain Viterbi (no LDLQ) and
measure MSE(Q/g − tiles). v0.0.43: golden-section search on g ∈ [0.1, 1.9] to width 0.01. The chosen g is folded into u.

### 6.7 LDLQ (block feedback, rows of 16 input channels, last to first)

Process 16-row blocks of W_r from the **last** block (largest k) to the first. For block rows B = [i, i+16):

    target_B = W_r[B, :] + Σ_{j > i-block} L[rows of later blocks, B]ᵀ · (W_r − Q)[later rows, :]
    Q[B, :]  = TrellisQuantize(target_B)      // each 16×16 tile independently (§6.8)

i.e. with E = W_r − Q, the input to block B is W_B + (L[:, B])ᵀ E restricted to already-quantized rows. This
minimizes tr(Eᵀ H_r E) greedily: with H_r = L D Lᵀ (unit L), cost = Σ_B ‖D_B^{1/2}(E_B + Σ_{later} L_{later,B}ᵀ E_later)‖²,
and each block absorbs the feedback of all later blocks. Implementation detail: a 128-row buffer; the feedback
from rows outside the current buffer is kept in a running product cache updated once per buffer. All tiles of a
16-row block row (N/16 tiles) are quantized in parallel; tiles do not feed back to each other within a block row
(feedback is only along K). This is block LDLQ with a 16-wide block and reversed order.

Proxy error reported: tr(Eᵀ H_r E) / tr(W_rᵀ H_r W_r) in the rotated domain.

### 6.8 Trellis encoding of one tile (Viterbi with tail-biting)

Input: 256 fp32 target values in code-position order (§4.7), converted to **fp16**. Codebook cb, rate k = bits.

* Trellis nodes: the 2^(16−k) possible values of the low 16−k bits of a state. A state is (top k bits t) ‖ node.
  Transition into node e at position p comes from node (state >> k) for each of the 2^k choices of t; the value
  emitted is codebook(state). (So the k "new" bits that enter the stream are the low k bits of the state, and the
  free choice per step is which k bits leave from the top, which is the same thing seen from the predecessor.)
* Cost: squared error (codebook(state) − w_p)², accumulated **in fp16** (half2 FMA). Ties: strict less-than keeps
  the first candidate in t order (t = 0 first). Backpointers stored as uint16 per (position, node).
* **Tail-biting** (approximate): Pass 1 runs the Viterbi over positions in the rotated order
  128, 129, …, 255, 0, …, 127 with a free start; pick the cheapest final node and trace back to obtain the node
  preceding position 0 (i.e. the node at position 255). Pass 2 runs positions 0..255 in natural order with the
  start constrained so that position 0's predecessor is that node, and traces back from that same node at position 255.
  The resulting ring of states is consistent and is what §4.6 packs. Output: the 256 chosen states and their decoded
  values.
* Cost per tile: 256 · 2^16 candidate evaluations per pass (independent of k), two passes. Memory: 256 × 2^(16−k)
  backpointers per tile.

### 6.9 Output and bookkeeping

suh, svh (fp16), trellis (packed), and the `mcg` or `mul1` flag tensor if that codebook was used. The converter
prints per tensor: bpw, proxy error, flags (`o` = out scales applied, `f` = fallback), g.

### 6.10 Fallback (no Hessian)

Used when no calibration activations reached the layer (count = 0, tiny diagonal, MTP layers, non-finite H):
same regularization (out-scale decision forced by the flag), no LDL, each 16-row block quantized directly
(L = 0, plain MSE). Reports RMSE instead of the proxy.

### 6.11 Bit allocation

`--bits b` (float): every budgeted Linear starts at floor(b); remaining budget (b·Σnumel − Σ floor) is spent in whole
bits per **qgroup** in order of priority (attention modules q_priority = 2 + select_hq_bits, MLP/GDN = 1 +
select_hq_bits, routed experts 0), one bit per group per round until the budget is exhausted. Groups: a whole
MoE block (all experts' gate/up/down: `qgroup = <mlp key>.block_gud`) is promoted as one unit. `--hq` floors
selected modules at base + select_hq_bits (GLM-5: attention +2, shared expert +2, dense MLP +1). Head:
`--head_bits` (default 6; 16 = unquantized). MTP: `--mtp_bits` (default 4). Experts all get the same K within a
layer; there is no per-expert bit allocation upstream.

### 6.12 Differences in HEAD (v1.5.4) vs v0.0.43

| Topic | v0.0.43 | HEAD |
|---|---|---|
| Default codebook | mcg | **mul1** |
| Default out-scales | always | **auto**: on, except gate/up of gated MLPs when a captured per-channel "output sensitivity" predicts a higher loss with scales (ratio E[s·e]/(E[s]E[e]) > 1.05, where e = channel energy, s = mean square slope of act(g)·u w.r.t. that projection × energy of the matching down row; for experts the slopes are weighted by the real routing weights). Option `yaqa`: scales t ∝ (σ²/s)^{1/4} from an output-side Hessian diagonal |
| Global scale search | golden section | coarse grid 0.1..1.9 step 0.2 on a third of the tiles, fine 5-point grid step 0.075 + parabolic refine; sample adds the highest- and lowest-RMS tiles; sample inflated by an "LDLQ drift" factor (1.08 at K=1, 1.018 at K=2, 1.004 at K=3, 1.0 for K ≥ 4) |
| Hessian metric | signs only in H_r | optional `--scaled_hessian`: factor P_K diag(u) H diag(u) P_K with the tensor's full input scales u, one Cholesky per tensor (experimental, off by default) |
| Post-quant | none | **scale refit** (on by default): with the trellis fixed, alternately refit per-output-column scale c_n = (q_nᵀ H w_n)/(q_nᵀ H q_n) and per-input-row scale r (solve ((Q Qᵀ) ∘ H) r = rowsum(Q ∘ HW)) for 2 rounds, in the original basis; folds into svh/suh. This is why HEAD's suh/svh are not pure RMS-derived |
| Two-sided Hessian | — | `--hessians` dir with precomputed hin/hout (Kronecker factors from a gradient pass): LDLQ with feedback along both K and N (tiles processed along anti-diagonals) |
| Bitrates | integers | + 1.5/2.5/3.5 with mul1 |
| Allocation | priority + uniform | + `--recipe` from `sc_measure.py`/`sc_optimize.py`: per-tensor sensitivity S_t by injecting LDLQ-shaped noise into the unquantized model, model kld(t,K) = S_t·rfn_t(K)^α (α ≈ 2), exact greedy allocation (marked "untested on sparse models") |
| Calibration | bundled mix | + `--cal_data` self-sampled chat/reasoning traces (`sc_trace.py`, ~140 seeded conversations, 19 languages, model's own template, default 250×2048) |
| Viterbi kernels | one kernel | optimized per-arch kernels; commit `03aed70` fixed an off-by-one in selecting the initial state ("slightly reduced error for K=2") |

None of these change the decode of integer-bitrate tensors.

---

## 7. EXL3 design summary

* Bitshift trellis with L = 16 (16-bit state, k new bits per weight) and computed codes (3INST, mcg, mul1).
* **V = 1** (one weight per trellis step).
* Tail-biting by "rotate by half, find the boundary state, re-run constrained".
* BlockLDLQ with 16×16 tiles in fragment-permuted order; Hessian damping.
* Incoherence by random signs + block Hadamard of size 128 on both sides.
* Per-channel input/output scales folded into the sign vectors, a global scale search, and (HEAD) refit.
* No per-tile scale.
* **No fine-tuning**.
* Calibration: 250 × 2048 = 0.5M tokens of mixed text; each layer's Hessian is re-captured from the outputs of
  already-quantized previous layers.
* Viterbi cost in fp16 on GPU.

---

## 8. exllamav3 inference kernels (background, described in words)

### 8.1 Decode-sized GEMV (m = 1..8), HEAD `exl3_gemv_kernel`
* One cooperative launch: phase 1 every warp transforms 128-element chunks of x (× suh, Hadamard) into a scratch
  buffer; grid-wide sync; phase 2 the GEMV; grid sync; phase 3 output Hadamard × svh in place.
* Phase 2: a block owns a group of n-tiles; its warps split K (16 warps × 2 n-tiles per warp for "narrow"
  attention-size shapes, 8 warps × 4 n-tiles for "wide" FFN shapes). Each warp walks its K range one 16-row slice
  at a time with **no block-level barriers**: trellis words are loaded straight into registers with evict-first
  streaming loads through a 2–4 deep register prefetch ring; at 4 bpw a warp load of 32 uint32 is exactly one
  tile (each lane loads one word); at 2 bpw one load covers two tiles; at 3 bpw 24 lanes are active.
* Each lane needs two words to form its 8 windows (§4.4); they are fetched from the neighbour lane with one warp
  shuffle (or staged through warp-private shared memory, a tuned variant).
* The decoded 8 values per lane form exactly the B fragments of two `mma.m16n8k16` (fp16 in, **fp16 accumulate**);
  the activation is the A operand (only row 0 valid when m = 1, i.e. 15/16 of the MMA is wasted but it is free).
  The fp16 accumulators are folded into fp32 every few k-slices to bound the error. A shared-memory reduction across
  the k-split warps finishes.
* exllamav3's kernel notes: fp16 accumulation was measured ~14% faster on GA10x at m = 1, max error ≈ 1% of output RMS at
  k = 4096.

### 8.2 GEMM (prefill), `exl3_gemm_kernel`
Multi-stage cp.async pipeline global→shared for A and the trellis tiles, shared→register fragment
pipeline double-buffered, dequant directly into B fragments, fp32 (or fp16 on sm_86) tensor-core accumulation,
XOR-swizzled A loads, split-K "slices" with a lock-based reduction, Hadamard×svh in the epilogue. Above 144 rows
(v0.0.43 `AUTO_RECONSTRUCT_THRESHOLD`) the Python layer instead reconstructs Q into fp16 (in N-slices ≤ 32768) and
calls cuBLAS hgemm.

### 8.3 Fused MoE
`exl3_moe_coop` (decode, bsz up to a small maximum): kernel A does gate and up for all selected experts: blocks per
(expert run, 32-column group, projection), tokens that picked the same expert are packed as MMA rows so the expert's
weights are read once per run; the last arrival on a 128-column chunk (completion counter) applies output Hadamard ×
svh, activation, then the down projection's input Hadamard × suh, writing the down input. Kernel B does down with the
same tiling and the last arrival per (token, chunk) applies Hadamard × svh, routing weights, sums the experts in a
fixed order and merges the shared expert. Prefill uses grouped GEMM tiles of 16/32/64 rows.

### 8.4 Int8-activation GEMV for mul1 (HEAD)
Because the mul1 value is k_inv·(1024 + bytesum(state·M)) + k_bias (up to fp16 rounding of the final FMA), with an
int8 activation a, `dp4a(state·M, splat(a))` yields a·bytesum exactly in int32; summing over k and applying the
affine correction once per output gives the GEMV with **one integer instruction per weight** after the multiply.
A "residual" mode quantizes the int8 rounding error with a second fixed scale for ~15–16-bit effective activation
precision. Note this is not bit-identical to the fp16 path (the per-weight fp16 rounding of the codebook value is
skipped). Only applies to mul1, not to mcg (our GLM checkpoints).

### 8.5 Implications for our kernel (GB10)
* 4 bpw tile = 128 B = one 32-lane uint32 load; window extraction is ~1 funnel shift + 7 bit-field extracts per
  8 weights; mcg decode is 1 IMUL + 1 LOP3 per weight + 1 HADD2 per 2 weights. Roughly 2.5–3 integer/half ops per
  weight, well inside the ~25 instr/weight budget at 273 GB/s.
* The tile order is fragment order, so decoding straight into mma B fragments is free; for a CUDA-core FMA GEMV
  the order only decides which x elements each lane needs (rows 2q, 2q+1, 2q+8, 2q+9 of the k-slice).
* The input Hadamard needs the whole 128-chunk of x before any trellis work; for MoE it can be computed once per
  token for all experts' gate/up **only if suh is factored out**, but suh differs per tensor, so x∘suh must be
  formed per expert (cheap: 4096 multiplies + a 128-point FWHT ×32 per expert-token).

---

## 9. Channel order and GLM-5.x support

* **exllamav3 (v0.0.43 and HEAD) never permutes channels.** There is no act-order or channel reordering
  in `quantize.py`, `convert_model.py`, `linear.py`, `mlp.py` or `block_sparse_mlp.py`; the only "permutations" are
  the tile-internal fragment order (§4.7), expert re-ordering for CPU offload placement at runtime (expert indices,
  not channels), and tensor-parallel slicing. An EXL3 tensor reconstructs to W in the original channel order.
* v0.0.43 cannot convert GLM-5.x at all (no `Glm5NextForConditionalGeneration`); GLM-5.x conversion needs HEAD-era
  exllamav3 (≥ v1.4.5).

---

## 11. Quality levers for our own quantizer (with exllamav3 defaults)

Ordered by expected value for GLM-5.3-Flash routed experts at 4 bpw.

1. **Routed-token expert Hessians.** Default: every expert's down H uses all tokens (all experts activated,
   unweighted), and all experts share one gate/up H = the block input over all tokens. Better: per-expert H from
   the tokens actually routed to that expert, optionally weighted by routing weight² (the expert's output error is
   scaled by its routing weight), for gate/up as well as down. Needs enough tokens per expert: 288 experts × top-8
   means ~2.8% of tokens per expert on average, so 0.5M calibration tokens give ~14k tokens per expert, rare
   experts far fewer → blend: H_e = λ·H_routed,e + (1−λ)·H_shared (shrinkage), or more calibration tokens.
   Separate H per expert also means separate random signs per expert (free; signs live in suh).
2. **Calibration composition and size.** Default 0.5M tokens of web/code/wiki/random-token text, no chat template.
   HEAD's own docs report that self-sampled, templated chat/reasoning traces transfer much better than raw web text
   and that the U-shaped layer sensitivity flattens on in-domain data. For us: GLM chat template, thinking traces,
   tool calls, code, the languages we serve; several million tokens (routed experts are cheap to accumulate:
   H is 4096² or 2048² fp32 = 64 / 16 MB per expert; 288 experts × 3 Hessians per layer needs streaming or fp16/
   low-rank storage). Keep a disjoint eval set.
3. **Long sequences.** cal_cols = 2048. Activations at 32k–128k positions (KDA/MLA state, attention sinks) may
   differ; include some long rows. Effect on expert inputs **UNCONFIRMED**.
4. **Sequential vs. parallel capture.** Default captures layer i's H from quantized layers < i. Keep this (it lets
   later layers compensate), or compare with one-shot Hessians from the BF16 model (faster, parallel per layer).
5. **Scaled-Hessian LDL** (HEAD `--scaled_hessian`): fixes the inconsistency that LDLQ uses the sign-only rotated H
   while rows were rescaled by per-tensor input scales. One extra Cholesky per tensor; cheap for experts (K ≤ 4096).
6. **Post-quant scale refit** (HEAD default): free polish of suh/svh in the H metric; extend to routed-weighted H.
7. **Output-side sensitivity / two-sided Hessian.** HEAD supports per-channel output sensitivities (gate/up) and
   full Kronecker factors (hin, hout) with two-sided LDLQ. For gate/up the down projection and SiLU·mul define the
   output metric locally (computable from routed tokens without gradients); for down the next layer's sensitivity
   needs a gradient pass.
8. **Better trellis search.** Viterbi costs are fp16; use fp32 costs (small but free gain); a full tail-biting search
   (try several boundary states instead of one) is possible since our target is offline.
9. **Bit allocation across layers/experts.** Upstream gives all experts of a layer the same K and spends extra bits
   per whole MoE block. Options within the format: per-layer K (format allows any K per tensor), per-expert K by
   routing frequency × measured sensitivity (sc_measure-style noise injection; HEAD marks it "untested on sparse
   models"), half-integer K with mul1 (not mcg; would need a different codebook than the existing checkpoints but
   our kernels can support all three). Kernel cost: per-expert K means per-expert kernel specialization in fused MoE.
10. **End-to-end / layer-wise fine-tuning.** Not done by exllamav3. Within the fixed
    format, trainable parameters are suh, svh (and bias); trellis codes are discrete (could be re-encoded after a
    continuous update). A cheap variant: KL-distillation of suh/svh against teacher logits.
11. **Damping.** σ = 0.025·mean diag; tune per tensor (smaller for well-conditioned expert H with many tokens).
12. **Global scale g.** Searched on direct (non-LDLQ) quantization MSE; HEAD corrects with an LDLQ drift factor for
    K ≤ 3 only. A search on the actual proxy error (with LDLQ) is more expensive but exact.
13. **Codebook.** mcg is the v0.0.43 default and what our GLM expert quantizer emits; mul1 is HEAD's default and
    enables half-bit rates and the int8 dp4a path; 3INST is the flagless cb 0. Quality differences between them at
    4 bpw **UNCONFIRMED** (not measured by us).

---

## 12. Bit-exactness test plan (decoder)

1. On a Spark, with exllamav3 0.0.43 `exllamav3_ext`: for random trellis tensors of shape [8, 16, 16·bits],
   bits ∈ {2,3,4,5,6,8}, and each cb ∈ {3INST, mcg, mul1}: `ext.reconstruct(out[128, 256] f16, trellis, bits, mcg, mul1)`
   vs our §4.4 reference (Python/numpy) → must be bitwise equal (compare as uint16).
2. Codebook only: v0.0.43 `ext.decode(indices int16 [r, c], out f16, mcg, mul1)` on all 65536 states vs §4.3.
3. Round trip: `ext.quantize_tiles` → `ext.pack_trellis` → our decoder = the reconstructed tiles returned by
   quantize_tiles (re-permuted with §4.1).
4. Full layer: our GEMV (x∘suh → FWHT → trellis → FWHT → ∘svh) vs `LinearEXL3.get_weight_tensor()` and vs
   `reconstruct_hgemm`, tolerance set by fp16/fp32 accumulation (not bitwise).

---

## 13. UNCONFIRMED items

1. Decode is verified only for internal consistency (our packer ↔ our decoder, perm formula vs both exllamav3 code
   paths); the GPU bitwise check of §12 has not been run. Test vectors in §4.3 come from our own reference.
2. `__hadd` / `__hfma` assumed IEEE RNE with no flush-to-zero affecting results (all intermediate values are normal
   fp16 numbers, so FTZ should not matter).
3. Quality ranking of the three codebooks at 4 bpw, and the gain of fp32 Viterbi costs or multi-start tail-biting.
4. Whether long-context calibration rows change the expert Hessians materially.
5. The `−codebook_scale` sign: we treat it as a pure convention (any sign is absorbed into suh). No functional role
   found.
