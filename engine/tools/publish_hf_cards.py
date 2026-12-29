#!/usr/bin/env python3
"""Generate and publish root config.json + README.md model cards for all Interactify/*-Slipstream
Hugging Face repositories, and inspect live download/like/upload stats.

Why root config.json matters:
  Hugging Face increments official `downloads` and `downloadsAllTime` metrics only when a tracked
  metadata file (such as root `config.json`) is fetched. Publishing a lightweight root `config.json`
  and including it in `hf download` / `slipstream.py pull` enables accurate download tracking across
  every Slipstream model repository.

Usage:
  python3 engine/tools/publish_hf_cards.py --stats
  python3 engine/tools/publish_hf_cards.py --dry-run
  HF_TOKEN=hf_xxx python3 engine/tools/publish_hf_cards.py --publish
  HF_TOKEN=hf_xxx python3 engine/tools/publish_hf_cards.py --publish --repo NemoChonk-Flash-422B-Slipstream
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

# Allow sibling import of UPLOAD_MANIFEST for completeness reporting
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from upload_quantized_hf import UPLOAD_MANIFEST
except Exception:
    UPLOAD_MANIFEST = {}

SLIPSTREAM_REPO_URL = "https://github.com/Interactify/slipstream"
HARDWARE_DESC = "NVIDIA DGX Spark (GB10, sm_121a, 128 GB unified memory)"


MODEL_SPECS = [
    {
        "repo": "GLM-5.3-Flash-Slipstream",
        "title": "GLM-5.3-Flash",
        "serve_key": "glm-5.3-flash",
        "base_model": "zai-org/GLM-5.3-Flash",
        "license": "mit",
        "license_name": None,
        "license_link": None,
        "license_note": "MIT, as the base model (Z.ai). See `LICENSE` and `NOTICE`.",
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "exl3", "mxfp8", "glm", "moe", "vision"],
        "config": {
            "model_type": "glm5_next",
            "architectures": ["Glm5NextForConditionalGeneration"],
            "hidden_size": 4096,
            "num_hidden_layers": 45,
            "vocab_size": 154880,
            "max_position_embeddings": 1048576,
        },
        "tp_modes": ["TP2 (2x DGX Spark)", "TP1 (1x DGX Spark, 2.5 bpw lean)"],
        "quantization": (
            "NVIDIA NVFP4 base repack + Hessian-calibrated EXL3 4.0 bpw routed/shared experts (TP2) "
            "or EXL3 2.5 bpw lean experts (TP1), MXFP8 prefill copies, BF16 vision tower, optional steering vector"
        ),
        "summary": (
            "GLM-5.3-Flash pre-packed for the Slipstream inference engine: NVIDIA's NVFP4 checkpoint converted for "
            "Slipstream with routed and shared experts re-quantized to Hessian-calibrated EXL3 4.0 bpw (TP2 on 2× DGX Spark) "
            "plus an optional 2.5 bpw single-Spark TP1 variant, BF16 vision tower, and runtime steering vector."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`glm53c_tp2_r0` / `glm53c_tp2_r1`", "Dense weights, NVFP4 + MXFP8 prefill copies, MTP head (TP2)", "first / second"),
            ("`x3o_tp2_r0` / `x3o_tp2_r1`", "EXL3 4.0 bpw experts (TP2)", "first / second"),
            ("`glm53c_tp1_lean` + `x3o_25bpw_tp1`", "Single-Spark TP1 lean weights + EXL3 2.5 bpw experts", "single Spark"),
            ("`glm53_vision`", "Vision tower (BF16)", "first / single"),
            ("`glm53_steer.vsteer`", "Optional 0-ms runtime steering vector", "first / single"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull glm-5.3-flash
```

### Manual download (`hf` CLI)

On the first Spark (rank 0, runs the HTTP server):

```bash
hf download Interactify/GLM-5.3-Flash-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "glm53c_tp2_r0/*" "x3o_tp2_r0/*" "glm53_vision/*" "glm53_steer.vsteer"
```

On the second Spark (rank 1):

```bash
hf download Interactify/GLM-5.3-Flash-Slipstream --local-dir ~/vmodels \\
  --include "glm53c_tp2_r1/*" "x3o_tp2_r1/*"
```

For a single Spark (TP1, 2.5 bpw):

```bash
hf download Interactify/GLM-5.3-Flash-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "glm53c_tp1_lean/*" "x3o_25bpw_tp1/*" "glm53_vision/*"
```

Tokenizer, chat template, and generation config (no safetensors needed):

```bash
hf download nvidia/GLM-5.3-Flash-NVFP4 --exclude "*.safetensors"   # on the first Spark
```""",
        "run_cmd": "python3 server/slipstream.py serve glm-5.3-flash --profile balanced",
        "measured": [
            "Decode (TP2, 1 stream, MTP drafts): **46–65 tok/s** across chat, code, and JSON (up to **111.5 tok/s** structured / **59.2 tok/s** prose with opt-in non-commercial DFlash2).",
            "Prefill (TP2): **1,120 tok/s** (0.9K) / **1,680 tok/s** (3.5K) / **1,750 tok/s** (13.8K).",
            "Experts quality: EXL3 4.0 bpw achieves **KL 0.053** vs BF16 (NVFP4 experts alone: 0.066).",
            "Standard profile: perplexity **+0.7%** vs checkpoint, **KL 0.046**; `tool-eval-bench`: **91/100** (median agent turn 3.4 s).",
            "Context window: up to **1,048,576 tokens** (1M).",
        ],
    },
    {
        "repo": "Qwen3.8-Flash-Next-Slipstream",
        "title": "Qwen3.8-Flash-Next",
        "serve_key": "qwen3.8-flash-next",
        "base_model": "Qwen/Qwen3.8-Flash-Next",
        "license": "other",
        "license_name": "qwen-community-1.0",
        "license_link": "LICENSE",
        "license_note": (
            "Qwen Community License 1.0, as the base model. Read `LICENSE` and `NOTICE` before commercial use "
            "(includes conditions for very large products and Model-as-a-Service / AI work assistant businesses)."
        ),
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "mxfp8", "qwen", "moe", "vision"],
        "config": {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
        },
        "tp_modes": ["TP1 (1x DGX Spark)", "TP2 (2x DGX Spark)"],
        "quantization": (
            "NVFP4 routed experts and n-gram tables with calibrated W4A4 activation scales, 8-bit attention projections, "
            "MXFP8 prefill copies, BF16 vision tower, optional recurrent-depth loop adapter & steering vector"
        ),
        "summary": (
            "Qwen3.8-Flash-Next pre-packed for the Slipstream inference engine: calibrated NVFP4 quantization of the "
            "official BF16 checkpoint with 8-bit attention projections, MXFP8 prefill copies, vision tower, optional "
            "recurrent-depth loop adapter, and steering vector. Runs on 1× Spark (TP1) or 2× Spark (TP2)."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`qwen38fnc`", "Single-Spark TP1 model weights", "single Spark"),
            ("`qwen38fnc_tp2_r0` / `qwen38fnc_tp2_r1`", "Dual-Spark TP2 model weights (rank 0 / rank 1)", "first / second"),
            ("`qwen38_vision`", "Vision tower (BF16)", "first / single"),
            ("`qwen38fn_loop_tp1` / `qwen38fn_loop_tp2_r0..r1`", "Optional recurrent-depth loop adapter (L16–31 ×2 + coda LoRA)", "first / second"),
            ("`qwen38fn_steer.vsteer`", "Optional 0-ms runtime steering vector", "first / single"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull qwen3.8-flash-next
```

### Manual download (`hf` CLI)

On the first Spark (rank 0, TP2):

```bash
hf download Interactify/Qwen3.8-Flash-Next-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen38fnc_tp2_r0/*" "qwen38_vision/*" "qwen38fn_steer.vsteer"
```

On the second Spark (rank 1, TP2):

```bash
hf download Interactify/Qwen3.8-Flash-Next-Slipstream --local-dir ~/vmodels \\
  --include "qwen38fnc_tp2_r1/*"
```

On a single Spark (TP1):

```bash
hf download Interactify/Qwen3.8-Flash-Next-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen38fnc/*" "qwen38_vision/*" "qwen38fn_steer.vsteer"
```

Tokenizer, chat template, and generation config:

```bash
hf download Qwen/Qwen3.8-Flash-Next --exclude "*.safetensors"   # on the first Spark
```""",
        "run_cmd": "python3 server/slipstream.py serve qwen3.8-flash-next --profile balanced",
        "measured": [
            "Prefill (TP2): **2,110 tok/s** (0.9K) / **3,160 tok/s** (3.5K) / **3,410 tok/s** (13.8K).",
            "Decode with optional recurrent-depth loop adapter (MTP drafts): **83–116 tok/s** (TP2) / **52–54 tok/s** (TP1).",
            "Quality: 8-bit attention projections (standard) yield 4–6% better perplexity than all-4-bit for ~8% extra weight bytes; `tool-eval-bench`: **88/100** (median turn 2.5 s).",
            "Context window: up to **262,144 tokens**.",
        ],
    },
    {
        "repo": "Qwen3.8-27B-Slipstream",
        "title": "Qwen3.8-27B",
        "serve_key": "qwen3.8-27b",
        "base_model": "Qwen/Qwen3.8-27B",
        "license": "apache-2.0",
        "license_name": None,
        "license_link": None,
        "license_note": "Apache 2.0, as the base model (Qwen). See `LICENSE` and `NOTICE`.",
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "mxfp8", "qwen", "vision"],
        "config": {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
        },
        "tp_modes": ["TP1 (1x DGX Spark)", "TP2 (2x DGX Spark)"],
        "quantization": "MSE-calibrated NVFP4 from official BF16 weights + MXFP8 W8A8 prefill copies + BF16 vision tower + optional DFlash2 & steering vector",
        "summary": (
            "Qwen3.8-27B dense model pre-packed for the Slipstream inference engine: MSE-calibrated NVFP4 quantization "
            "of the official BF16 checkpoint with MXFP8 W8A8 prefill copies, vision tower, optional DFlash2 drafter, "
            "and runtime steering vector. Runs on 1× Spark (TP1) or 2× Spark (TP2)."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`qwen38_27b8`", "Single-Spark TP1 weights", "single Spark"),
            ("`qwen38_27b8_tp2_r0` / `qwen38_27b8_tp2_r1`", "Dual-Spark TP2 weights (rank 0 / rank 1)", "first / second"),
            ("`qwen38_27b_vision`", "Vision tower (BF16)", "first / single"),
            ("`qwen38_27b_dflash2`", "Optional DFlash2 block drafter", "first / single"),
            ("`qwen38_27b_steer.vsteer`", "Optional 0-ms runtime steering vector", "first / single"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull qwen3.8-27b
```

### Manual download (`hf` CLI)

On a single Spark (TP1):

```bash
hf download Interactify/Qwen3.8-27B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen38_27b8/*" "qwen38_27b_vision/*" "qwen38_27b_steer.vsteer"
```

On two Sparks (TP2):

```bash
# Spark 1 (rank 0)
hf download Interactify/Qwen3.8-27B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen38_27b8_tp2_r0/*" "qwen38_27b_vision/*" "qwen38_27b_steer.vsteer"

# Spark 2 (rank 1)
hf download Interactify/Qwen3.8-27B-Slipstream --local-dir ~/vmodels \\
  --include "qwen38_27b8_tp2_r1/*"
```

Tokenizer, chat template, and generation config:

```bash
hf download Qwen/Qwen3.8-27B --exclude "*.safetensors"   # on the first Spark
```""",
        "run_cmd": "python3 server/slipstream.py serve qwen3.8-27b --profile balanced",
        "measured": [
            "Decode (TP2, 1 stream, MTP drafts): structured **119** / prose **71** / code **93** / JSON **103 tok/s** (serial: 26 tok/s).",
            "Prefill (MXFP8 W8A8): **1,541 tok/s** at 16K prompt.",
            "Quality: NLL **+1.0%** vs BF16 with identical top-1 accuracy.",
            "Context window: up to **262,144 tokens**.",
        ],
    },
    {
        "repo": "Qwen4-35B-A3B-Slipstream",
        "title": "Qwen4-35B-A3B",
        "serve_key": "qwen4-35b-a3b",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "license": "apache-2.0",
        "license_name": None,
        "license_link": None,
        "license_note": "Apache 2.0, as the base model (Qwen).",
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "mxfp8", "qwen", "moe", "vision"],
        "config": {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
        },
        "tp_modes": ["TP1 (1x DGX Spark)", "TP2 (2x DGX Spark)"],
        "quantization": (
            "NVFP4-MSE prequant + calibrated W4A4 routed experts (600K calibration tokens, 99.88% expert coverage) "
            "+ MXFP8 dense prefill + NVFP4 PLE on device (34.7 GB TP1 / 24.2 GB per rank TP2) + 0.90 GB vision tower"
        ),
        "summary": (
            "Qwen4-35B-A3B pre-packed for the Slipstream inference engine: MSE-calibrated NVFP4 with 600K-token "
            "calibrated W4A4 routed experts (99.88% expert coverage), MXFP8 dense prefill, on-device NVFP4 PLE tables, "
            "vision tower, and included tokenizer/config snapshot. Runs on 1× Spark (TP1) or 2× Spark (TP2)."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`qwen4_35b`", "Single-Spark TP1 weights (34.7 GB)", "single Spark"),
            ("`qwen4_35b_tp2_r0` / `qwen4_35b_tp2_r1`", "Dual-Spark TP2 weights (24.2 GB per rank)", "first / second"),
            ("`qwen4_35b_vision`", "Vision tower (0.90 GB)", "first / single"),
            ("`qwen4_35b_pq`", "Tokenizer, chat template, and config snapshot", "first / single"),
            ("`qwen4_35b_steer.vsteer`", "Optional 0-ms runtime steering vector", "first / single"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull qwen4-35b-a3b
```

### Manual download (`hf` CLI)

On a single Spark (TP1):

```bash
hf download Interactify/Qwen4-35B-A3B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen4_35b/*" "qwen4_35b_pq/*" "qwen4_35b_vision/*" "qwen4_35b_steer.vsteer"
```

On two Sparks (TP2):

```bash
# Spark 1 (rank 0)
hf download Interactify/Qwen4-35B-A3B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "qwen4_35b_tp2_r0/*" "qwen4_35b_pq/*" "qwen4_35b_vision/*" "qwen4_35b_steer.vsteer"

# Spark 2 (rank 1)
hf download Interactify/Qwen4-35B-A3B-Slipstream --local-dir ~/vmodels \\
  --include "qwen4_35b_tp2_r1/*"
```

Tokenizer and chat template are included in `qwen4_35b_pq/`; no extra upstream download is required.""",
        "run_cmd": "python3 server/slipstream.py serve qwen4-35b-a3b --profile balanced",
        "measured": [
            "Decode (MTP drafts, 2.3–2.5 tok/step): **175 tok/s** (TP2) / **119 tok/s** (TP1).",
            "Weights footprint: **34.7 GB** (TP1) / **24.2 GB per rank** (TP2) + **0.90 GB** vision tower.",
            "Optional LoopUS recurrent-depth adapter (K=3): **98 tok/s** (TP2) / **72 tok/s** (TP1) with native MTP, bit-identical TP1 vs TP2.",
            "Context window: up to **262,144 tokens**.",
        ],
    },
    {
        "repo": "Muse-Glimmer-1.5-30B-Slipstream",
        "title": "Muse-Glimmer-1.5-30B",
        "serve_key": "muse-glimmer-1.5",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "license": "apache-2.0",
        "license_name": None,
        "license_link": None,
        "license_note": "Apache 2.0, as the base model.",
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "dflash2", "tree-speculation", "vision"],
        "config": {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
        },
        "tp_modes": ["TP1 (1x DGX Spark)", "TP2 (2x DGX Spark)"],
        "quantization": (
            "Lossless native NVFP4 repack of meta-models/Muse-Glimmer-1.5-30B-NVFP4 (17.61 GB TP1 / 10.15 GB per rank TP2 "
            "with W4A4 cuBLASLt prefill) + ViT-G/14 vision tower (3.85 GB, 50 blocks)"
        ),
        "summary": (
            "Muse-Glimmer-1.5-30B pre-packed for the Slipstream inference engine: lossless NVFP4 repack with W4A4 "
            "cuBLASLt NVFP4 prefill, 4-stage SFU/MMA-pipelined FP8-MMA FlashAttention-2, 16-node best-first DFlash2 "
            "Tree-Speculation, ViT-G/14 multimodal vision tower, and 1M native context on 1× or 2× DGX Spark."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`glimmer15`", "Single-Spark TP1 weights (17.61 GB)", "single Spark"),
            ("`glimmer15_tp2_r0` / `glimmer15_tp2_r1`", "Dual-Spark TP2 weights (10.15 GB per rank)", "first / second"),
            ("`glimmer15_vision`", "ViT-G/14 vision tower (3.85 GB, 50 blocks)", "first / single"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull muse-glimmer-1.5
```

### Manual download (`hf` CLI)

On a single Spark (TP1):

```bash
hf download Interactify/Muse-Glimmer-1.5-30B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "glimmer15/*" "glimmer15_vision/*"
```

On two Sparks (TP2):

```bash
# Spark 1 (rank 0)
hf download Interactify/Muse-Glimmer-1.5-30B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "glimmer15_tp2_r0/*" "glimmer15_vision/*"

# Spark 2 (rank 1)
hf download Interactify/Muse-Glimmer-1.5-30B-Slipstream --local-dir ~/vmodels \\
  --include "glimmer15_tp2_r1/*"
```

Tokenizer and official DFlash2 block-16 NVFP4 drafter (on the first Spark):

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --exclude "*.safetensors"
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```""",
        "run_cmd": "python3 server/slipstream.py serve muse-glimmer-1.5 --profile balanced",
        "measured": [
            "Cold prefill on 1× DGX Spark (TP1): **4,123 tok/s** (4K) / **3,708 tok/s** (32K) / **2,993 tok/s** (106K) / **1,606 tok/s** (450K) engine (**3,629 / 3,449 tok/s** end-to-end HTTP).",
            "Cold prefill on 2× DGX Spark (TP2): **4,072 tok/s** (4K) / **3,839 tok/s** (32K) / **3,372 tok/s** (106K) engine.",
            "Decode on 1× DGX Spark (DFlash2 B=16 Tree-Speculation): **105.4 tok/s** engine / **97.3 tok/s** HTTP on code (9.48 tok/step); **146.7 tok/s** copy-edit; **1,072.7 agg / 1,100.1 steady tok/s** (C16 greedy code) and **892.2 agg / 1,085.5 steady tok/s** (C16 sampled temp=0.7 code).",
            "Decode on 2× DGX Spark (TP2): **93.8 tok/s** (C1 4K prose greedy) / **58.3 tok/s** (temp=0.7).",
            "Quality: **100% bit-exact** `draft == serial` on greedy and seeded `temp=0.7` (TP1 & TP2); **5/5** exact top-5 log-prob order vs MXFP8; ViT-G/14 vision verified end-to-end.",
            "Context window: **1,048,576 tokens** (1M native; up to 9.17M global FP8 KV pool on 1 Spark).",
        ],
    },
    {
        "repo": "Inkling-2-Mini-Slipstream",
        "title": "Inkling-2-Mini",
        "serve_key": "inkling-2-mini",
        "base_model": "thinkingmachines/Inkling-2-Mini",
        "license": "apache-2.0",
        "license_name": None,
        "license_link": None,
        "license_note": "Apache 2.0, as the base model (Thinking Machines).",
        "tags": ["slipstream", "dgx-spark", "blackwell", "nvfp4", "mxfp8", "moe", "looped-transformer"],
        "config": {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "max_position_embeddings": 131072,
        },
        "tp_modes": ["TP1 (1x DGX Spark)"],
        "quantization": (
            "Lossless native repack of thinkingmachines/Inkling-2-Mini (26.4B / 3.4B active, 3-pass looped 48 visits, "
            "L0–19 NVFP4 experts, L20–23 MXFP8 experts, BF16 dense, 19.67 GB incl. native 8-token MTP block drafter)"
        ),
        "summary": (
            "Inkling-2-Mini (26.4B total / 3.4B active, 3-pass recurrent looped MoE) losslessly repacked for the "
            "Slipstream inference engine on a single DGX Spark (19.67 GB total including native 8-token MTP block drafter "
            "and tokenizer/config snapshot)."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "single Spark"),
            ("`inkling2_mini`", "Single-Spark TP1 weights + 8-token MTP block drafter (19.67 GB)", "single Spark"),
            ("`inkling2_mini_orig`", "Tokenizer, chat template, and config snapshot", "single Spark"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull inkling-2-mini
```

### Manual download (`hf` CLI)

On a single Spark (TP1):

```bash
hf download Interactify/Inkling-2-Mini-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "inkling2_mini/*" "inkling2_mini_orig/*"
mv ~/vmodels/inkling2_mini_orig ~/vmodels/inkling2_mini_hf
```""",
        "run_cmd": "python3 server/slipstream.py serve inkling-2-mini --profile balanced",
        "measured": [
            "Decode on 1× DGX Spark (TP1): **64.4 tok/s** on code with native 8-token MTP (3.18 accepted / 4.18 tok/round, bit-identical greedy); **33.7 tok/s** serial.",
            "Quality: **16/16** exact greedy token parity, **5/5** top-5 logit order, and **21/21** exact MTP draft parity vs PyTorch reference.",
            "Footprint: **19.67 GB** total (runs comfortably alongside other models on a single Spark).",
            "Context window: **131,072 tokens**.",
        ],
    },
    {
        "repo": "DeepSeek-V4.1-Flash-Slipstream",
        "title": "DeepSeek-V4.1-Flash (1017 & 1214)",
        "serve_key": "deepseek-v4.1-flash",
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "license": "mit",
        "license_name": None,
        "license_link": None,
        "license_note": "MIT, as the base model (DeepSeek). See `LICENSE` and `NOTICE`.",
        "tags": ["slipstream", "dgx-spark", "blackwell", "exl3", "mxfp8", "deepseek", "moe", "vision"],
        "config": {
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForCausalLM"],
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "vocab_size": 129280,
            "max_position_embeddings": 524288,
        },
        "tp_modes": ["TP2 (2x DGX Spark)"],
        "quantization": (
            "Per-expert calibrated EXL3 (K2/K3/K4, 3.00–3.04 bpw) routed experts + lossless MXFP8 dense weights "
            "+ DSpark 5-token block drafter + Engram tables + vision tower (both 1017 and 1214 checkpoints)"
        ),
        "summary": (
            "DeepSeek-V4.1-Flash (both `1017` and `1214` checkpoints) pre-packed for the Slipstream inference engine on "
            "2× NVIDIA DGX Spark: per-expert EXL3 (K2/K3/K4, ~3.00–3.04 bpw) routed experts, lossless MXFP8 dense weights, "
            "DSpark block drafter, Engram tables, vision tower, optional recurrent-depth loop adapters (`R5-A`, `v41`), "
            "and steering vectors."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first"),
            ("`dense1017_r0..r1` / `dense1214_r0..r1`", "Dense MXFP8 weights + Engram rows (1017 or 1214)", "first / second"),
            ("`x3_1017_r0..r1` / `x3_1214_r0..r1`", "Calibrated EXL3 routed experts (3.04 / 3.00 bpw)", "first / second"),
            ("`dsp_1017_r0..r1` / `dsp_1214_r0..r1` (+ `dspx3_1214_*`)", "DSpark block drafter", "first / second"),
            ("`head4_1017_r0..r1` / `head4_1214_r0..r1`", "4-bit output head for drafting / fast profile", "first / second"),
            ("`dx3_1017_r0..r1` / `dx3_1214_r0..r1`", "4-bit dense copies for `fast` profile", "first / second"),
            ("`vision1017` / `vision1214`", "Vision tower", "first"),
            ("`orig` / `orig1214`", "Tokenizer, config, and chat template", "first"),
            ("`loop_r5a_r0..r1` / `loop_v41_r0..r1`", "Optional recurrent-depth loop adapters (1017)", "first / second"),
            ("`dsv41_steer.vsteer` / `dsv41_1214_steer.vsteer`", "Optional 0-ms runtime steering vectors", "first"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull deepseek-v4.1-flash        # 1017 checkpoint
python3 server/slipstream.py pull deepseek-v4.1-flash-1214   # 1214 checkpoint
```

### Manual download (`hf` CLI — 1214 checkpoint)

On the first Spark (rank 0):

```bash
hf download Interactify/DeepSeek-V4.1-Flash-Slipstream --local-dir ~/dsv41 \\
  --include "config.json" "*1214_r0/*" "vision1214/*" "orig1214/*" "dsv41_1214_steer.vsteer"
```

On the second Spark (rank 1):

```bash
hf download Interactify/DeepSeek-V4.1-Flash-Slipstream --local-dir ~/dsv41 \\
  --include "*1214_r1/*"
```

*(For the `1017` checkpoint, replace `1214` with `1017` and include `orig/*`.)*""",
        "run_cmd": "python3 server/slipstream.py serve deepseek-v4.1-flash-1214 --profile balanced",
        "measured": [
            "Decode (TP2, fast profile, DSpark block drafter + CUDA graphs): structured **126** / prose **62** / code **97** / JSON **105 tok/s** (1 stream); **136 / 101 / 131 / 157 tok/s** aggregate across 4 streams.",
            "Prefill (8K–32K): **~2,300 tok/s** (exact).",
            "Quality (1214 vs original MXFP4 experts): **KL 0.0154**, **94.8% top-1**, perplexity **-0.3%**.",
            "Quality (1017 vs CPU reference): **KL 0.007–0.041**, **90–98% top-1**, perplexity within **0.5%**; greedy output with DSpark is bit-identical to serial.",
            "Context window: up to **524,288 tokens** (512K). Requires 2× DGX Spark (TP2).",
        ],
    },
    {
        "repo": "NemoChonk-Nano-95B-Slipstream",
        "title": "NemoChonk-Nano-95B",
        "serve_key": "nemochonk-nano-95b",
        "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "license": "other",
        "license_name": "mistral-5-ecosystem-open-weight-license",
        "license_link": "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md",
        "license_note": (
            "Mistral 5 Ecosystem Open Weight License, as the base model "
            "([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md))."
        ),
        "tags": ["slipstream", "dgx-spark", "blackwell", "mxfp4", "mxfp8", "mistral", "nemochonk", "moe", "dsa"],
        "config": {
            "model_type": "nemochonk",
            "architectures": ["NemoChonkForCausalLM"],
            "hidden_size": 3072,
            "num_hidden_layers": 40,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "num_experts": 512,
            "num_experts_per_tok": 10,
        },
        "tp_modes": ["TP1 (1x DGX Spark)", "TP2 (2x DGX Spark)"],
        "quantization": (
            "100% lossless native MXFP4 512 routed experts + MXFP8 dense/DSA/shared/GDP/head + "
            "1-layer MoE+DSA MTP drafter + FP8 KV cache (55.84 GB TP1 / 28.93 GB per rank TP2)"
        ),
        "summary": (
            "Mistral NemoChonk-Nano-95B-A7B-Preview pre-packed for the Slipstream native Blackwell (`sm_121a`) engine: "
            "100% lossless native MXFP4 for all 512 routed experts, MXFP8 for dense/GDP/DSA/shared/head weights, "
            "native 3-depth MTP speculative drafter, Tekken v15 -> HF BPE tokenizer included, and up to 1M context on "
            "1× Spark (TP1) or 2× Spark (TP2)."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first / single"),
            ("`nemochonk_nano`", "Single-Spark TP1 weights + tokenizer (55.84 GB)", "single Spark"),
            ("`nemochonk_nano_tp2_r0` / `nemochonk_nano_tp2_r1`", "Dual-Spark TP2 weights + tokenizer (28.93 GB per rank)", "first / second"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull nemochonk-nano-95b
```

### Manual download (`hf` CLI)

On a single Spark (TP1):

```bash
hf download Interactify/NemoChonk-Nano-95B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "nemochonk_nano/*"
```

On two Sparks (TP2):

```bash
# Spark 1 (rank 0)
hf download Interactify/NemoChonk-Nano-95B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "nemochonk_nano_tp2_r0/*"

# Spark 2 (rank 1)
hf download Interactify/NemoChonk-Nano-95B-Slipstream --local-dir ~/vmodels \\
  --include "nemochonk_nano_tp2_r1/*"
```

The converted Tekken v15 tokenizer (`tokenizer.json`) is bundled inside each directory; no extra download is needed.""",
        "run_cmd": "python3 server/slipstream.py serve nemochonk-nano-95b --profile balanced",
        "measured": [
            "Decode on 2× DGX Spark (TP2, CUDA Graphs 1..1M + MTP): **72.72 tok/s** code (**52.12 tok/s** serial, 2.25 tok/step), **74.69 tok/s** at 4K sparse context (**65.65 tok/s** live HTTP).",
            "Decode on 1× DGX Spark (TP1, CUDA Graph + MTP): **43.99 tok/s** code (**34.15 tok/s** serial, 2.13 tok/step).",
            "Prefill (4K): **2,512 tok/s** (TP2) / **470 tok/s** (TP1).",
            "Quality: **6/6** exact top-6 logit order vs FP32 reference; **100% bit-exact** `draft == serial` across short and sparse contexts; 100% exact Tekken v15 BPE parity.",
            "Context window: up to **1,048,576 tokens** (1M × 2 slots with FP8 KV cache).",
        ],
    },
    {
        "repo": "NemoChonk-Flash-422B-Slipstream",
        "title": "NemoChonk-Flash-422B",
        "serve_key": "nemochonk-flash-422b",
        "base_model": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "license": "other",
        "license_name": "mistral-5-ecosystem-open-weight-license",
        "license_link": "https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md",
        "license_note": (
            "Mistral 5 Ecosystem Open Weight License, as the base model "
            "([mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md))."
        ),
        "tags": ["slipstream", "dgx-spark", "blackwell", "mxfp4", "mxfp8", "h3", "mistral", "nemochonk", "moe", "dsa"],
        "config": {
            "model_type": "nemochonk",
            "architectures": ["NemoChonkForCausalLM"],
            "hidden_size": 5632,
            "num_hidden_layers": 52,
            "vocab_size": 262144,
            "max_position_embeddings": 524288,
            "num_experts": 512,
            "num_experts_per_tok": 10,
        },
        "tp_modes": ["TP2 (2x DGX Spark)"],
        "quantization": (
            "Hybrid MXFP4 + H3 3.25-bpw Hadamard-64 Lloyd-Max (15.0 dB SNR, register-only zero-LUT dequant): "
            "lossless native MXFP4 on first 4 + last 4 MoE blocks & MTP, H3 3.25-bpw on middle 28 MoE blocks, "
            "MXFP8 dense/DSA/shared/GDP/head, FP8 KV cache (95.97 GiB / 103.05 GB per rank TP2)"
        ),
        "summary": (
            "Mistral NemoChonk-Flash-422B-A24B-Preview pre-packed for 2× NVIDIA DGX Spark (TP2) on Slipstream: "
            "fits the full 422B MoE + 512K × 2 slots KV cache inside 2× 128 GB unified memory (`95.97 GiB` weights per Spark) "
            "using lossless native MXFP4 on the first 4 + last 4 MoE blocks and MTP drafter, Hadamard-64 3.25-bpw Lloyd-Max "
            "(15.0 dB SNR) on the middle 28 MoE blocks, and MXFP8 on all dense/GDP/DSA/shared/head projections."
        ),
        "contents": [
            ("`config.json`", "Slipstream repository metadata (tracked by HF download stats)", "first"),
            ("`nemochonk_flash_tp2_r0`", "Dual-Spark TP2 weights + tokenizer, rank 0 (95.97 GiB / 103.05 GB)", "first"),
            ("`nemochonk_flash_tp2_r1`", "Dual-Spark TP2 weights + tokenizer, rank 1 (95.97 GiB / 103.05 GB)", "second"),
        ],
        "download_md": """### Recommended (Slipstream CLI)

```bash
python3 server/slipstream.py pull nemochonk-flash-422b
```

### Manual download (`hf` CLI)

On the first Spark (rank 0, runs the HTTP server):

```bash
hf download Interactify/NemoChonk-Flash-422B-Slipstream --local-dir ~/vmodels \\
  --include "config.json" "nemochonk_flash_tp2_r0/*"
```

On the second Spark (rank 1):

```bash
hf download Interactify/NemoChonk-Flash-422B-Slipstream --local-dir ~/vmodels \\
  --include "nemochonk_flash_tp2_r1/*"
```

The converted Tekken v15 tokenizer (`tokenizer.json`) is bundled inside each directory; no extra download is needed.""",
        "run_cmd": "python3 server/slipstream.py serve nemochonk-flash-422b --profile balanced",
        "measured": [
            "Prefill (TP2, BF16 Tensor Core DSA + BM=256 MoE): **819–833 tok/s** (4K) / **808 tok/s** (16K) / **779 tok/s** (64K).",
            "Decode (TP2, full Dense + Sparse CUDA Graphs 1..512K + MTP): **25.64–28.94 tok/s** code (**17.12–17.16 tok/s** serial), **15.57–16.58 tok/s** serial / **64.24–71.14 tok/s** copy-verify across 4K–64K sparse contexts.",
            "Quality: **0.68%** hidden-state norm error vs exact FP32 reference across 16 blocks (including 6 consecutive H3 3.25-bpw MoE blocks); **100% bit-identical** trace determinism and **100% bit-exact** `draft == serial` across short, code, 4K, 16K, and 64K sparse contexts.",
            "Context window: **524,288 tokens** (512K × 2 concurrent slots with FP8 KV cache in 114.39 GB arena per Spark). Requires 2× DGX Spark (TP2).",
        ],
    },
]


def build_config_json(spec: dict, namespace: str) -> dict:
    cfg = dict(spec["config"])
    manifest_entries = UPLOAD_MANIFEST.get(spec["repo"], [])
    cfg["slipstream"] = {
        "format": "vbin",
        "engine": SLIPSTREAM_REPO_URL,
        "repo_id": f"{namespace}/{spec['repo']}",
        "base_model": spec["base_model"],
        "hardware": HARDWARE_DESC,
        "tp_modes": spec["tp_modes"],
        "quantization": spec["quantization"],
        "serve_command": spec["run_cmd"],
        "artifacts": [path_in_repo for (_, path_in_repo, _) in manifest_entries],
    }
    return cfg


def build_readme_md(spec: dict, namespace: str) -> str:
    fm = ["---"]
    fm.append(f"license: {spec['license']}")
    if spec.get("license_name"):
        fm.append(f"license_name: {spec['license_name']}")
    if spec.get("license_link"):
        fm.append(f"license_link: {spec['license_link']}")
    fm.append("base_model:")
    fm.append(f"- {spec['base_model']}")
    fm.append("pipeline_tag: text-generation")
    fm.append("tags:")
    for t in spec["tags"]:
        fm.append(f"- {t}")
    fm.append("---")

    rows = "\n".join(f"| {d} | {w} | {n} |" for d, w, n in spec["contents"])
    measured_bullets = "\n".join(f"- {m}" for m in spec["measured"])

    body = f"""# {spec['repo']}

{spec['summary']}

These are **Slipstream pre-packed weight files** (`weights.vbin` + `index.json` per directory) built specifically for
the [Slipstream]({SLIPSTREAM_REPO_URL}) CUDA/C++ inference engine on **{HARDWARE_DESC}**. They are not safetensors and
load directly into Slipstream with zero runtime repacking.

- **Base model:** [{spec['base_model']}](https://huggingface.co/{spec['base_model']})
- **Engine:** [Interactify/slipstream]({SLIPSTREAM_REPO_URL})
- **Supported placements:** {', '.join(spec['tp_modes'])}
- **Quantization:** {spec['quantization']}

## Contents

| Path | Description | Node |
|---|---|---|
{rows}

## Download

{spec['download_md']}

Directory names match the defaults in Slipstream's `server/models.json`, so no extra path configuration is needed.

## Run

```bash
{spec['run_cmd']}
```

Or run the multi-model router (`bash server/router-ctl.sh start`) to load models on demand behind a single OpenAI +
Anthropic endpoint on port `8080`.

## Measured on NVIDIA DGX Spark

{measured_bullets}

## License

{spec['license_note']}
"""
    return "\n".join(fm) + "\n" + body


def print_stats(api: HfApi, namespace: str, as_json: bool = False) -> None:
    rows = []
    tot_30 = 0
    tot_all = 0
    tot_likes = 0
    for spec in MODEL_SPECS:
        repo_id = f"{namespace}/{spec['repo']}"
        try:
            info = api.model_info(
                repo_id,
                expand=["downloads", "downloadsAllTime", "likes", "siblings", "lastModified"],
            )
            files = {s.rfilename for s in (info.siblings or [])}
            has_cfg = "config.json" in files
            has_readme = "README.md" in files
            manifest = UPLOAD_MANIFEST.get(spec["repo"], [])
            uploaded_items = 0
            for _, path_in_repo, _ in manifest:
                if path_in_repo in files or any(f.startswith(path_in_repo + "/") for f in files):
                    uploaded_items += 1
            dl30 = int(info.downloads or 0)
            dl_all = int(info.downloads_all_time or 0)
            likes = int(info.likes or 0)
            tot_30 += dl30
            tot_all += dl_all
            tot_likes += likes
            rows.append({
                "repo_id": repo_id,
                "downloads_30d": dl30,
                "downloads_all_time": dl_all,
                "likes": likes,
                "tracking_config": has_cfg,
                "readme": has_readme,
                "uploaded_items": uploaded_items,
                "total_items": len(manifest),
                "last_modified": str(info.last_modified) if info.last_modified else None,
            })
        except Exception as e:
            rows.append({"repo_id": repo_id, "error": str(e)})

    if as_json:
        print(json.dumps({
            "namespace": namespace,
            "totals": {"downloads_30d": tot_30, "downloads_all_time": tot_all, "likes": tot_likes},
            "repos": rows,
        }, indent=2))
        return

    print(f"{'Repository':44s} {'30d DL':>7s} {'All DL':>7s} {'Likes':>5s} {'Track':>5s} {'Card':>5s} {'Weights':>9s}")
    print("-" * 88)
    for r in rows:
        if "error" in r:
            print(f"{r['repo_id']:44s} ERROR: {r['error']}")
            continue
        trk = "OK" if r["tracking_config"] else "NO"
        crd = "OK" if r["readme"] else "NO"
        wt = f"{r['uploaded_items']}/{r['total_items']}"
        print(
            f"{r['repo_id']:44s} {r['downloads_30d']:7d} {r['downloads_all_time']:7d} "
            f"{r['likes']:5d} {trk:>5s} {crd:>5s} {wt:>9s}"
        )
    print("-" * 88)
    print(f"{'TOTAL':44s} {tot_30:7d} {tot_all:7d} {tot_likes:5d}")


def publish_cards(api: HfApi, namespace: str, only_repo: str = "", dry_run: bool = False) -> None:
    if not dry_run:
        me = api.whoami()
        print(f"Authenticated as: {me.get('name')} ({me.get('auth', {}).get('type')})", flush=True)

    for spec in MODEL_SPECS:
        if only_repo and spec["repo"] != only_repo:
            continue
        repo_id = f"{namespace}/{spec['repo']}"
        cfg_text = json.dumps(build_config_json(spec, namespace), indent=2) + "\n"
        readme_text = build_readme_md(spec, namespace)

        if dry_run:
            print(f"\n=== [dry-run] {repo_id} ===")
            print(f"  config.json: {len(cfg_text)} bytes (model_type={spec['config']['model_type']})")
            print(f"  README.md:   {len(readme_text)} bytes (license={spec['license']}, base_model={spec['base_model']})")
            continue

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            readme_path = Path(td) / "README.md"
            cfg_path.write_text(cfg_text, encoding="utf-8")
            readme_path.write_text(readme_text, encoding="utf-8")

            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            for attempt in range(1, 5):
                try:
                    api.upload_folder(
                        folder_path=td,
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message="Add root config.json for HF download tracking and update Slipstream model card",
                    )
                    print(f"[ok] published config.json + README.md -> {repo_id}", flush=True)
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    print(f"[retry {attempt}/4] {repo_id}: {e}", flush=True)
                    time.sleep(3 * attempt)


def main():
    ap = argparse.ArgumentParser(description="Publish HF config.json + README.md cards and check download stats.")
    ap.add_argument("--namespace", default="Interactify")
    ap.add_argument("--repo", default="", help="Only target a single repo name")
    ap.add_argument("--stats", action="store_true", help="Show live 30d/all-time downloads, likes, and completeness")
    ap.add_argument("--json", action="store_true", help="Machine-readable JSON output for --stats")
    ap.add_argument("--publish", action="store_true", help="Upload config.json + README.md to HF repos")
    ap.add_argument("--dry-run", action="store_true", help="Preview generated files without uploading")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)

    if args.stats or (not args.publish and not args.dry_run):
        print_stats(api, args.namespace, as_json=args.json)
        return

    publish_cards(api, args.namespace, only_repo=args.repo, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
