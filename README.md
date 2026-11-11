# Slipstream

Slipstream is an LLM inference engine built for one or two **NVIDIA DGX Spark** (GB10, 128 GB unified memory). It
serves large mixture-of-experts models at low latency for a single user or a small group, with an OpenAI- and
Anthropic-compatible HTTP API.

It is written from scratch in CUDA/C++ (the engine, `libslipstream.so`) and Python (the HTTP server, the router and
the weight tools). Every kernel targets sm_121a, and every design choice is measured on the Sparks themselves.

## Models

| Model | Weights | Drafts |
|---|---|---|
| GLM-5.3-Flash | NVIDIA's NVFP4 checkpoint, routed experts re-quantized by us to EXL3 4.0 bpw | MTP (default), DFlash2 (opt-in) |
| Qwen3.8-Flash-Next | our own NVFP4 quantization of the official BF16 checkpoint, calibrated W4A4 | MTP |
| Qwen3.8-27B | our own NVFP4 quantization of the official BF16 checkpoint | MTP |
| DeepSeek-V4.1-Flash (1017) | our own EXL3 experts (K2/K3/K4 per expert, 3.04 bpw), MXFP8 dense | DSpark (the checkpoint's block drafter) |

Images and video are supported for GLM-5.3-Flash, Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash through each model's own
vision tower. Measured speed and quality per model and per setting live in `server/models.json` (`measured`).

## What it does

- **Two Sparks as one GPU.** Tensor parallelism over the Sparks' 200 GbE link (TP2): each node reads half of the
  weights. A model also runs on one Spark (TP1) when it fits.
- **Speculative decoding** with the model's own MTP heads or block drafter; drafts are verified in one batched step,
  and greedy output is identical to decoding without drafts. Sampling stays exact for a given seed by default.
- **Own quantization.** NVFP4 weights with FP4 tensor-core prefill (W4A4) or MXFP8 prefill (W8A8), and EXL3 trellis
  experts with per-expert bit widths chosen from routing statistics. Quantization tools and calibration are in
  `engine/tools/`.
- **CUDA graphs and programmatic dependent launch** for the decode step; one fused verify per round.
- **Prefix cache** owned by the KV pool, with a disk tier for long shared prefixes.
- **Several concurrent sequences** (slots) per model with paged KV memory.
- **API:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, the Anthropic Messages API, streaming, tool
  calling, JSON mode / JSON schema (grammar-constrained), `n`, logprobs, presence / frequency / repetition penalties.
- **Router** (`server/router.py`): one endpoint for every model on the Sparks. It starts a model on first use, stops
  idle ones, and admits a model only when its declared memory fits on every node it needs.

## Layout

```
engine/          CUDA/C++ engine
  src/           core (memory, safetensors, weight files), kernels, models, runtime (scheduler, generator), comm (TP2)
  tools/         converters, quantizers, runners (vrun, grun, dsrun, q35run)
  tests/         kernel tests, regression scripts, test texts
  ref/           numpy / torch reference implementations used to check the engine
server/          HTTP server (vserve.py), launcher (slipstream.py), router, Anthropic API, tool calling, media backends
research/        design notes and measurement logs, one per topic
bench/           micro-benchmarks and dated benchmark results
model/           the bytes-per-accepted-token cost model
tools/sync.sh    copies the source tree to both Sparks
```

## Building

On each Spark (CUDA 13 in `/usr/local/cuda`, CMake 3.24+):

```bash
bash engine/tools/fetch_deps.sh          # xgrammar, pinned (engine/third_party/, not in git)
cmake -S engine -B engine/build
make -C engine/build -j20                # -> engine/build/libslipstream.so and the runners
```

Both Sparks must run binaries built from the same source: the ranks compare a hash of the source tree when they
connect. `tools/sync.sh` copies the tree from a development machine to both nodes.

The Python side needs Python 3.12 with `numpy`, `tokenizers`, `jinja2`, `safetensors` and `pillow` (vision); the
scripts expect it in `~/slipstream-venv`.

## Weights

Slipstream does not ship weights. Download the official checkpoints and convert them:

| Model | Tools |
|---|---|
| GLM-5.3-Flash | `convert_glm5.py`, `exl3_quant_glm.py` + `exl3_overlay.py`, `convert_glm5_vision.py` |
| Qwen3.8-Flash-Next | `prequant_qwen4exp.py` (from BF16), `convert_qwen4exp.py`, `convert_qwen_vision.py` |
| Qwen3.8-27B | `convert_qwen35.py` |
| DeepSeek-V4.1-Flash | `dsv41_fetch.py`, `dsv41_quant.py` (+ `dsv41_dense_quant.py`, `dsv41_head_quant.py`, `dsv41_mtp_quant.py`), `convert_dsv41.py`, `convert_dsv41_vision.py` |

The resulting directories (`weights.vbin` + `index.json`, one per rank for TP2) are referenced from
`server/models.json`.

## Running

One model, chosen interactively the first time (settings are explained and saved in `~/.config/slipstream/`):

```bash
python server/slipstream.py                       # choose a model and a profile, then start it
python server/slipstream.py serve glm-5.3-flash --profile balanced
python server/slipstream.py status | stop | models
```

Profiles: `fast`, `balanced` (recommended) and `precise`, or one question per setting. The server listens on
`127.0.0.1:8080` (`--network` for every interface; there is no authentication).

Every model behind one endpoint:

```bash
bash server/router-ctl.sh start                   # router on :8080, config in server/router.json
curl localhost:8080/v1/models
```

Engine settings are environment variables (`VE_*`); `models.json` maps the launcher's choices to them, and
`server/ctl.sh` forwards them to the second Spark.

## Third-party code and models

- **xgrammar** (Apache-2.0) for grammar-constrained decoding, fetched by `engine/tools/fetch_deps.sh`.
- **exllamav3** (MIT): our EXL3 quantization tools call its CUDA extension (`exllamav3_ext`) for trellis encoding
  and as the reference for our decoder tests. EXL3 is exllamav3's weight format.
- **DeepSeek-V4.1 reference inference code** (MIT, `engine/ref/dsv41/`, licence included there), with torch ports of
  its kernels, used for the CPU reference.
- **HF transformers** model code served as the math reference for the numpy references in `engine/ref/`.
- **Hugging Face diffusers** (Apache-2.0) runs the optional image and video models behind the router
  (`server/videogen.py`, `server/imagegen.py`), with **PEFT** (Apache-2.0) to fuse the video turbo LoRA,
  **SageAttention** (Apache-2.0, built from source for GB10) as the video model's attention when installed, and
  **torchao** (BSD-3-Clause) for the opt-in FP8 weights, and **PyAV** (BSD-3-Clause) to read the video model's
  reference videos and audio clips.
- **Model weights** come from their makers under their own licences: Z.ai (GLM-5.3-Flash) and NVIDIA (its NVFP4
  checkpoint), Qwen, DeepSeek. The optional media models: MiniMax-H3 (MiniMax H3 Community License; its open-weight
  grant excludes the EU, the UK, South Korea and the US unless MiniMax authorizes you), lightx2v's MiniMax-H3 Turbo
  LoRAs (8-step, 768p, one per H3 transformer), and Qwen-Image 2.1 (Qwen Research License: non-commercial).
- **DFlash2** drafter for GLM-5.3-Flash (incoai): **opt-in and non-commercial only** (CC BY-NC-ND 4.0). Slipstream
  never ships it; set `VE_DFLASH` to a snapshot you downloaded yourself.

## License

Slipstream is licensed under the [Apache License 2.0](LICENSE), Copyright 2026 Interactify ApS. If you use or
redistribute it, keep the `LICENSE` and `NOTICE` files and mark the files you changed. Third-party code keeps its own
licence (see above).
