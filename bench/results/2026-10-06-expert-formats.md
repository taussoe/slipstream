# GLM-5.3-Flash routed experts: 4-bit formats vs BF16 (2026-10-06)

`engine/tools/fmt_compare.py` runs on chip in a container with exllamav3, for its trellis reconstruction (MIT;
called through its compiled extension).
- **Sample:** 30 experts (layers 3/10/20/30/40/44 x experts 0/7/70/150/287).
- **Inputs:** 198 real MoE inputs per layer (`grun --trace`, prose + code prompts, f16 as the experts see them).
- **Metric:** relative squared error of the expert output down(silu(gate x) * up x) vs the BF16 checkpoint.

| format | bits / weight | expert output error | vs NVIDIA NVFP4 |
|---|---|---|---|
| NVIDIA NVFP4 checkpoint (what Slipstream runs) | 4.5 | 2.30% | 1.00x |
| NVFP4 g16, amax scales (vpack.quantize_nvfp4) | 4.5 | 2.31% | 1.01x |
| **NVFP4 g16, MSE-searched scales** (vpack.quantize_nvfp4_mse) | 4.5 | **1.83%** | **0.80x** |
| FP4, e4m3 scale per 32, MSE | 4.25 | 2.11% | 0.92x |
| FP4, e4m3 scale per 64, MSE | 4.125 | 2.33% | 1.01x |
| MXFP4 (e8m0 per 32) | 4.25 | 4.08% | 1.78x |
| Hadamard-128 + NVFP4 g16 MSE | 4.5 | 2.02% | 0.88x |
| Hadamard-128 + FP4 e4m3/32 MSE | 4.25 | 2.39% | 1.04x |
| Hadamard-128 + FP4 e4m3/64 MSE | 4.125 | 2.68% | 1.16x |

Findings:
- **Our own MSE-scale requantization of the NVFP4 experts would cut the error by 20% at the same size and speed.**
- **Fewer FP4 bytes at equal quality** is possible with e4m3/64 (-8% bytes, 1.01x), but small.
- **Hadamard rotation does not help FP4 here:** the fine-grained scales already absorb the outliers, and E2M1's grid
  fits rotated (Gaussian) weights worse than a trellis codebook.

Proxy caveat: expert-output error on ~200 activations per layer, not end-to-end KL.

## Own EXL3 quantizer: calibration experiment (2026-10-06)

MoE inputs and routing for layers 3, 20 and 40 were captured with VE_CALIB_DUMP over 3 x 55k
tokens (en/da/code text plus Slipstream source and docs). Parts 0-1 calibrate, part 2 tests. For each layer, 5 experts
were picked across the token-count range (455-40503 calibration tokens). The metric is the expert output error on test
tokens routed to the expert, weighted by w^2 and taken relative to BF16 (squared, so not comparable with the
rel-error % above). All EXL3 rows are 4.0 bpw.

| quant | test error | vs NVIDIA NVFP4 |
|---|---|---|
| NVIDIA NVFP4 | 0.01489 | 1.00x |
| NVFP4, MSE scales | 0.01187 | 0.80x |
| ours, shared Hessian ("all") | 0.00467 | 0.31x |
| ours, per-expert routed Hessian | 0.00588 | 0.39x |
| ours, blend (routed + 0.1 all) | 0.00494 | 0.33x |

- The per-expert Hessian helps a lot in layer 3: "all" averages 0.0015 and blend 0.0009, so blend is about 40% lower.
- In layers 20 and 40 the per-expert Hessian hurts experts with fewer than about 4k tokens, because it overfits.
- Next step: weight the blend by token count.
- Caveat: our calibration and test text come from the same mix, so part of the gain can be domain fit. This must be
  confirmed with KL on the whole model.

## Our full EXL3 quant in the engine (2026-10-08)

All 42 MoE layers quantized with tools/exl3_quant_glm.py: routed experts and shared expert, 4.0 bpw. Calibration:
- gate/up use the layer's shared input Hessian (165k tokens);
- down uses each expert's own activation Hessian.

It took 2 x 21 layers on both Sparks at ~46 min per layer, one process per layer because the quantizer process grows
~13 GB per layer. The overlay is built with tools/exl3_overlay.py --shared-src (x3o).

The base is glm53c with the default formats. KL vs the BF16 checkpoint over the same 256-token text (numpy
reference); the engine runs the decode path:

| experts | PPL vs BF16 | KL mean | KL p99 | top-1 agree |
|---|---|---|---|---|
| NVIDIA NVFP4 (glm53c) | -2.59% | 0.0661 | 0.320 | 91.4% |
| NVFP4 MSE scales from BF16 (glm53m) | -2.91% | 0.0670 | 0.451 | 88.6% |
| **ours: EXL3 routed + shared** | -1.21% | **0.0529** | **0.269** | 89.0% |

- Our quant has 20% lower KL than NVIDIA's NVFP4. Its p99 is the lowest of all.
- The test text is only 256 tokens, so top-1 agreement is noisy (±1-2%).
- The KL floor includes the non-expert parts (4-bit dense, engine numerics).

Verify step (grun --tf-test) is -4..-11% vs glm53c from R 3 to 16, and equal at R 1-2.
