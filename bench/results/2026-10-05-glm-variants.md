# GLM-5.3-Flash decode variants — quality vs speed (2 Sparks)

Quality: teacher-forced logits over 2047 tokens (`grun --dump`, `engine/ref/glm_kl.py`), decode-path numerics
(VE_PF_ROWS=8), baseline = the checkpoint's own precision (dense parts BF16, experts NVIDIA's NVFP4; weights glm53b_tp2).
Speed: `grun --generate --no-draft`, 512 tokens, chat prompt (serial decode, content-independent).

| variant (launcher) | VE_GLM_FMT | PPL vs baseline | KL mean | KL p99 | top-1 agree | serial tok/s |
|---|---|---|---|---|---|---|
| Fast: all 4-bit (NVFP4, MSE scales) | `kda_o=fp4` | +1.76% | 0.0545 | 0.440 | 89.0% | **37.0** |
| Balanced (default): KDA o_proj MXFP8 | (default) | +0.72% | 0.0459 | 0.366 | 90.5% | 35.7 |
| Precise: KDA + MLA + q MXFP8 | `kda=mx8,mla=mx8,q_all=mx8` | **-0.38%** | **0.0325** | 0.263 | 92.0% | ~-21% (R=1), ~-5% with MTP |
