# 18 — Vision: GLM-5.3-Flash and Qwen3.8-Flash-Next (2026-10-10)

GLM-5.3-Flash is multimodal (`Glm5NextForConditionalGeneration`). The vision tower is in the checkpoint as
`model.visual.*` (347 tensors, ~0.56B parameters). We run it in bf16 next to the quantized language model.
There is no new quantization of the language model.

## Architecture (from transformers 5.19 `modeling_glm5_next.py` / `image_processing_glm5_next.py`, our own code)

- **Preprocessing:**
  - Canvas: multiples of 28 px, between 16 and 8000 image tokens. The budget is counted in pixels × 2 frames.
  - The image keeps its size when it fits. If it is below the minimum or over budget, it is scaled bicubically
    with the aspect ratio kept, to `floor(h * s), floor(w * s)`.
  - Then it is padded with black on the right and bottom, normalized with CLIP mean/std and split into 14×14 patches.
  - Patches are laid out in 2×2 blocks (block-major). The 2 temporal frames are identical.
- **Patch embedding:** Conv3d 3×2×14×14 equals one matrix [1024, 588] with the kernel summed over time (f32).
- **24 blocks:**
  - Attention: RMSNorm, qkv + bias, q/k RMSNorm per head (64) and axial 2D RoPE (theta 10000, 16 frequencies for
    h and 16 for w, `cat(h, w)` twice, rotate_half). Full attention within each image, proj + bias.
  - MLP: RMSNorm and SwiGLU with bias and clamp 10.
- **After the blocks:** post-RMSNorm, downsample Conv2d 2×2 (4 patches → 4096) and merger: proj, LayerNorm, exact
  GELU and SwiGLU 4096 → 10240 → 4096 (clamp 10).
- **Language model:** uses NoPE, so the image embeddings simply replace the rows of the `<|image|>` token. There are
  no 3D positions.

## Implementation

- **Conversion:** `tools/convert_glm5_vision.py` → `~/vmodels/glm53_vision` (1.13 GB).
- **Reference:** `ref/glm5_vision.py` (numpy fp32). Matches transformers with 6e-5..4e-3 relative deviation; the rest
  is the difference between PIL and torchvision bicubic.
- **CUDA encoder:** `src/models/vision_tower.{h,cu}` (rank 0, one shared `VisionTower` for both models).
  - cuBLAS bf16 GEMMs with fp32 accumulation; residual and norms in fp32.
  - Flash attention: 7957 tokens in 2.6 s, 900 in 0.125 s.
  - Deviation from fp32: 2-15 %. transformers' own bf16 run deviates 8-22 % on the same images.
- **Engine:**
  - `stage_images` sends the image rows to chap with `CMD_IMG` (PROTO 6). They are injected after the embedding in
    prefill.
  - The generator keeps image rows in prefill chunks of more than 8 rows.
- **Server:**
  - Images from `image_url`/`image`, cached by content hash.
  - Each `<|image|>` expands to the image's tokens with hash-derived ids, so the prefix cache tells images apart.
  - Video: 2 fps, each temporal pair as `<|begin_of_image|>` rows `<|end_of_image|>"t.t seconds"`.
- **Memory:**
  - Vision uses 2.0 GB on chip.
  - GLM's arena is raised to 118 GB (router ledger 120), so the 1M window is still there. The KV pool is 1.08M
    tokens.

## Qwen3.8-Flash-Next

The tower is in the original BF16 checkpoint (`Qwen/Qwen3.8-Flash-Next`, first shard), not in the NVFP4 checkpoint we
run the language model from.

- **Tower (qwen3_5_vision):** patch 16 (Conv3d 3×2×16×16 as one matrix), learned 48×48 position grid (bilinear,
  align_corners), 27 blocks of 1152 (LayerNorm, 16 heads of 72, axial 2D RoPE, gelu(tanh) MLP 4304), merger:
  LayerNorm per patch → 4 patches → fc1 → exact GELU → fc2 → 2560. No deepstack (`deepstack_visual_indexes: []`).
  - `tools/convert_qwen_vision.py` → `~/vmodels/qwen38_vision` (0.91 GB), `ref/qwen_vision.py` (matches transformers
    to ~1e-5). CUDA vs fp32: 1.2-2.1 %; 304 tokens in 49 ms, 682 in 124 ms.
- **Preprocessing (Qwen2-VL / Qwen3VLVideoProcessor):**
  - Images: smart_resize (multiples of 32, 65536-16777216 px, our cap 8000 tokens), bicubic without padding,
    mean/std 0.5. The frame is repeated as a temporal pair.
  - Video: 2 fps (4-768 frames, evenly spaced), per-frame cap as in qwen-vl-utils (768 tokens per temporal pair, the
    whole video ≤ 25.2M px), an odd count is padded with the last frame. Timestamp per pair = mean of the pair's two
    frames. Matches transformers exactly (same grid, timestamps and pixels ±0.008).
- **Prompt:** the template gives `<|vision_start|><|image_pad|><|vision_end|>`. `<|image_pad|>` expands to one per
  row. `<|video_pad|>` expands per temporal pair to `"<0.5 seconds>"<|vision_start|>` rows `<|vision_end|>` (inside
  the template's own vision_start/end, as transformers does). `video_url` parts are rewritten to type `video`,
  otherwise the template does not see them.
- **3D positions (MRoPE):** the language model uses interleaved MRoPE `[11, 11, 10]` on the 32 rope frequencies:
  frequency j uses h when j % 3 == 1, w when j % 3 == 2 and j < 30, otherwise t.
  - Positions as transformers' `get_rope_index`: text (p, p, p); a grid gh×gw starts at s and gives
    (s, s + row, s + column); afterwards the rope position advances by max(gh, gw) instead of gh·gw.
  - Engine: the server sends the grids (pos, gh, gw) with the request (`ve_generate_ex4`, `CMD_GRIDS`). `fill_rows`
    writes per-row rope offsets (dt, dh, dw), and the same for the first position of the indexer block (p - 3; HF
    rotates the pooled key with the block start's cos/sin). The kernels `qsa_prep`, `idx_prep` and `idx_pool` read
    them.
  - Plain text is bit-identical (same logits and tokens at 25 and 4801 tokens, TP2), decode 65.7-67.0 tok/s before
    and after (noise).
- **PLE and prefix cache:** Qwen's PLE n-gram reads the token ids, so the image rows keep `<|image_pad|>`. The
  hash-derived ids go into the prefix cache key instead (`GenParams::cache_key`).
- **Injection:** `CMD_IMG` as for GLM; the rows replace the embedding in all streams right after `embed_rows` (also in
  the pipelined and the row-split prefill). The count is in the ctl block, so the prefill graph can be reused.
- **Results through the router (TP2):** 4 images (Grace Hopper recognized, the test text in an image read correctly),
  follow-up with 1157 cached tokens; video: motion described, counter 0 → 33, length 10 s correct.
- **Memory:** router ledger 104 GB (TP2) / 102 GB (TP1, chip alone).

## Open

- Measure image understanding against BF16 (end-to-end) for both models.
- MTP for image rows uses the placeholder token's embedding (affects only draft acceptance).
