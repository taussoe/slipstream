# Slipstream

Slipstream is an LLM inference engine and multi-model router built from scratch for one or two **NVIDIA DGX Spark**
(GB10, 128 GB unified memory). It serves large mixture-of-experts and dense models at low latency for a single user or
a small team, with OpenAI- and Anthropic-compatible HTTP APIs.

The engine (`libslipstream.so`) is written in CUDA/C++ targeting `sm_121a`, with a lightweight Python HTTP server,
launcher, router, and weight conversion/quantization tools.

## Supported models & measured performance

Measured on 1–2× NVIDIA DGX Spark (GB10, 200 GbE direct link). Detailed numbers and quality metrics live in
[server/models.json](server/models.json).

| Model | Nodes | Decode (1 stream, with drafts) | Prefill | Vision | Pre-converted weights |
|---|---|---|---|---|---|
| **GLM-5.3-Flash** | 2 Sparks (TP2) / 1 Spark (2.5 bpw) | 46–65 tok/s (MTP) · up to 111 tok/s (DFlash2*) | 1,680–1,750 tok/s | Images & video | [Interactify/GLM-5.3-Flash-Slipstream](https://huggingface.co/Interactify/GLM-5.3-Flash-Slipstream) |
| **DeepSeek-V4.1-Flash** | 2 Sparks (TP2) | 62–126 tok/s (DSpark; up to 157 tok/s 4 streams) | ~2,300 tok/s | Images | [Interactify/DeepSeek-V4.1-Flash-Slipstream](https://huggingface.co/Interactify/DeepSeek-V4.1-Flash-Slipstream) |
| **Qwen3.8-Flash-Next** | 1 or 2 Sparks | MTP + optional looped adapter (83–116 tok/s TP2) | 3,160–3,410 tok/s | Images & video | [Interactify/Qwen3.8-Flash-Next-Slipstream](https://huggingface.co/Interactify/Qwen3.8-Flash-Next-Slipstream) |
| **Qwen3.8-27B** | 1 or 2 Sparks | 71–119 tok/s (MTP; 26 tok/s serial) | 1,541 tok/s (16k) | Images & video | [Interactify/Qwen3.8-27B-Slipstream](https://huggingface.co/Interactify/Qwen3.8-27B-Slipstream) |
| **Qwen4-35B-A3B** | 1 or 2 Sparks | 175 tok/s (TP2) · 119 tok/s (TP1, MTP) | MXFP8 W8A8 | Images & video | [Interactify/Qwen4-35B-A3B-Slipstream](https://huggingface.co/Interactify/Qwen4-35B-A3B-Slipstream) |
| **Muse-Glimmer-1.5-30B** | 1 or 2 Sparks | 97–105 tok/s (TP1, DFlash2 tree) · 1,073 tok/s (C16) | 4,123 tok/s (4K) · 3,708 (32K) | Images | [Interactify/Muse-Glimmer-1.5-30B-Slipstream](https://huggingface.co/Interactify/Muse-Glimmer-1.5-30B-Slipstream) |
| **Inkling-2-Mini** | 1 Spark (TP1) | 64.4 tok/s (native 8-token MTP; 33.7 serial) | Native BF16/FP8/FP4 | Text | [Interactify/Inkling-2-Mini-Slipstream](https://huggingface.co/Interactify/Inkling-2-Mini-Slipstream) |
| **NemoChonk-Nano-95B** | 1 or 2 Sparks | 72.7 tok/s (TP2, MTP) · 44.0 tok/s (TP1) | 2,512 tok/s (TP2, 4K) | Text | [Interactify/NemoChonk-Nano-95B-Slipstream](https://huggingface.co/Interactify/NemoChonk-Nano-95B-Slipstream) |
| **NemoChonk-Flash-422B** | 2 Sparks (TP2) | 25.6–28.9 tok/s (MTP) · 64–71 tok/s copy-verify | 819–833 tok/s (4K) · 779 (64K) | Text | [Interactify/NemoChonk-Flash-422B-Slipstream](https://huggingface.co/Interactify/NemoChonk-Flash-422B-Slipstream) |

*\*DFlash2 is opt-in and non-commercial (CC BY-NC-ND 4.0); Slipstream defaults to commercial-safe MTP.*

Optional media backends behind the router: **Qwen-Image 2.1** (`/v1/images/*`) and **MiniMax-H3** (`/v1/videos*`) via
Hugging Face `diffusers`.

## Highlights

- **Two Sparks as one GPU (TP2).** Custom RoCEv2 RDMA collectives over the Sparks' dual-rail 200 GbE link: each node
  holds half of the weights. Models that fit in 128 GB also run on a single Spark (TP1).
- **Smart multi-model router (`server/router.py`).** One OpenAI (`/v1/*`) and Anthropic (`/v1/messages`) endpoint for
  every model across one or two Sparks — starts models on demand, tracks per-node memory against a strict ledger +
  `/proc/meminfo` (preventing unified-memory OOM freezes), evicts idle models automatically, and runs two 1-Spark
  models side by side in parallel while clearing both nodes on demand for a 2-Spark model.
- **Speculative decoding.** Native MTP heads and block drafters verified in one batched step; greedy decoding is
  bit-identical to serial decoding, and seeded sampling stays exact by default.
- **Native Blackwell quantization.** NVFP4 weights with FP4 (W4A4) or MXFP8 (W8A8) tensor-core prefill, plus EXL3
  trellis experts with per-expert bit widths chosen from routing statistics.
- **CUDA graphs, PDL & paged KV prefix cache.** Programmatic dependent launch for decode, multi-slot batching, and a
  pool-owned prefix cache with an NVMe disk tier (`VE_PREFIX_DISK`).
- **Full API support.** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, Anthropic `/v1/messages`, SSE
  streaming (with keepalive while models load or buffer tool calls), CORS, optional API-key auth, tool calling, JSON
  mode / JSON schema (grammar-constrained via `xgrammar`), `n` fan-out, logprobs, penalties, optional looped-depth
  adapters, and 0-ms runtime steering/abliteration variants.

---

## Quickstart (1 DGX Spark)

### 1. Prerequisites

On your DGX Spark (CUDA 13 in `/usr/local/cuda`, Python 3.12):

```bash
sudo apt-get update && sudo apt-get install -y cmake build-essential git libibverbs-dev
```

### 2. Clone and build the engine

```bash
git clone https://github.com/Interactify/slipstream.git ~/slipstream
cd ~/slipstream

bash engine/tools/fetch_deps.sh        # fetches pinned xgrammar into engine/third_party/
cmake -S engine -B engine/build
make -C engine/build -j20              # builds libslipstream.so + CLI/TP2 runners
```

*(By default only `libslipstream.so` and the runners are built. Pass `-DSLIPSTREAM_BUILD_TESTS=ON` to `cmake` to also
build the CUDA kernel tests and micro-benchmarks.)*

### 3. Set up the Python environment

```bash
python3.12 -m venv ~/slipstream-venv
~/slipstream-venv/bin/pip install --upgrade pip
~/slipstream-venv/bin/pip install -r requirements.txt
```

*(If you prefer a different interpreter or venv path, set `SLIPSTREAM_PYTHON=/path/to/python`.)*

### 4. Download pre-converted weights (fastest) — or convert your own

Pre-packed Slipstream weights (`weights.vbin` + `index.json`) are published on Hugging Face under
**[huggingface.co/Interactify](https://huggingface.co/Interactify)**. Directory names match the defaults in
`server/models.json`, so no path configuration is needed.

For example, to start immediately on a single Spark with **Qwen3.8-27B**:

```bash
# Pre-converted Slipstream TP1 weights (or simply: python3 server/slipstream.py pull qwen3.8-27b):
~/slipstream-venv/bin/hf download Interactify/Qwen3.8-27B-Slipstream \
  --local-dir ~/vmodels --include "config.json" "qwen38_27b8/*"

# Tokenizer, chat template and generation config (no safetensors needed):
~/slipstream-venv/bin/hf download Qwen/Qwen3.8-27B --exclude "*.safetensors"
```

*(Or convert checkpoints yourself — see [Converting weights](#converting-weights) below. Vision towers and steering
vectors are optional: if their directories are absent, Slipstream skips them cleanly and serves text out of the box.)*

### 5. Run setup and start serving

Run the one-time setup wizard (writes `~/.config/slipstream/cluster.env` and a starter
`~/.config/slipstream/router.json`):

```bash
python3 server/slipstream.py setup
```

Then start **the router** (recommended — serves every model you download behind one port):

```bash
bash server/router-ctl.sh start
curl http://localhost:8080/v1/models
```

Or start **a single model directly** with the interactive launcher:

```bash
python3 server/slipstream.py                              # pick a model and profile interactively
python3 server/slipstream.py serve qwen3.8-27b --profile balanced
python3 server/slipstream.py status | stop | models
```

Test it with `curl`:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hello from DGX Spark!"}]}'
```

---

## Two DGX Sparks (TP2 + Dual-Spark Router)

To run large TP2 models (GLM-5.3-Flash, DeepSeek-V4.1-Flash) or run two 1-Spark models concurrently across both nodes:

1. **Direct 200 GbE link:** Connect both Sparks with a 200 GbE DAC cable and assign static IPs on the direct link (for
   example `192.168.100.10` on Spark 1 and `192.168.100.11` on Spark 2).
2. **Passwordless SSH:** Ensure Spark 1 (leader) can SSH to Spark 2 (follower) without a password:
   ```bash
   ssh-copy-id 192.168.100.11
   ```
3. **Check your ConnectX-7 RoCE port:** Run `ibv_devinfo` on both Sparks. Slipstream defaults to port 1
   (`rocep1s0f1,roceP2p1s0f1`). If your cable is in port 0, select port 0 (`rocep1s0f0,roceP2p1s0f0`) during setup.
4. **Build the exact same source on both Sparks:** Both ranks verify a source-tree hash when they connect. Build on
   both nodes (you can use `bash tools/sync.sh <spark1_ssh> <spark2_ip>` to sync from a workstation).
5. **Run setup on Spark 1:**
   ```bash
   python3 server/slipstream.py setup
   ```
   This saves `~/.config/slipstream/cluster.env` (`SLIPSTREAM_LEADER_IP`, `SLIPSTREAM_FOLLOWER`, `SLIPSTREAM_IB_DEV`,
   `SLIPSTREAM_NET_IF`, `SLIPSTREAM_REMOTE_DIR`) and `~/.config/slipstream/router.json` with your follower's address.
6. **Download TP2 shards on each Spark:** Each Hugging Face model card under
   [huggingface.co/Interactify](https://huggingface.co/Interactify) has copy-paste `hf download` commands for rank 0
   (`*_r0`) on Spark 1 and rank 1 (`*_r1`) on Spark 2.

---

## The Router (`server/router.py`)

The router exposes every configured model behind a single endpoint (`:8080` by default) and manages model lifecycles
automatically:

- **On-demand loading & idle eviction:** Send a request naming any configured model (or alias). If it is stopped, the
  router starts it, streams SSE keepalive comments (`: loading ...`) so clients do not time out, proxies the request,
  and unloads the model after `idle_ttl_s`.
- **OOM-safe memory ledger:** Unified-memory OOMs can hard-freeze a DGX Spark. Every model declares its per-node
  `mem_gb`; the router tracks held capacity against `node_gb - reserve_gb` and verifies live `/proc/meminfo`
  `MemAvailable` on every required Spark before starting a backend.
- **Multi-node placements & side-by-side co-residency:** Models can declare ordered `placements` (e.g. `["spark1", "spark2"]`
  or `["spark1"]` alone). Two 1-Spark models can stay warm and stream simultaneously on `spark1` and `spark2`, while a
  request for a 2-Spark model waits for active requests to finish, stops both idle nodes in parallel, and loads TP2.
- **Explicit node targeting & control API:**
  - `GET /v1/models` — lists configured models with status, modalities, capabilities, and `max_model_len` (set
    `"hide_missing": true` in `router.json` to list only models whose weights are present locally).
  - `GET /router/status` — live per-node memory ledger, available RAM, installed state, and model placements.
  - `POST /router/load/<model>[?node=spark2]` — pre-load or move a model onto a specific Spark (also via
    `X-Slipstream-Node` header or `{"node": "spark2"}` in JSON body).
  - `POST /router/unload/<model>` — unload an idle model immediately.
- **Anthropic Messages API:** `POST /v1/messages` and `/v1/messages/count_tokens` work directly against any configured
  LLM (unrecognized `claude-*` model names map to `anthropic_default_model`).
- **0-ms shared-engine variants:** Virtual models with `"base"` (such as `-Abliterated` entries using
  `engine/tools/calibrate_steer.py`) share the running base engine with zero extra memory and zero reload time.
- **CORS & optional authentication:** CORS (`OPTIONS` + `Access-Control-Allow-Origin: *`) is enabled by default for
  browser UIs (set `"cors_origin": ""` to disable). To protect a LAN-exposed router, set `SLIPSTREAM_API_KEY=<secret>`
  in `~/.config/slipstream/cluster.env` (or `"api_key"` in `router.json`); clients authenticate with
  `Authorization: Bearer <secret>` or `x-api-key: <secret>`.

Example configs included in `server/`:
- [server/router.single-spark.example.json](server/router.single-spark.example.json) — 1 DGX Spark (all TP1 models).
- [server/router.json](server/router.json) — full 2-Spark setup (TP2 + TP1 fallback + optional media servers).
- [server/router.dual-spark.example.json](server/router.dual-spark.example.json) — 2-Spark side-by-side co-residency
  example (`GLM-5.3-Flash-2.5bpw` on `spark1` + `Qwen4-35B-A3B` on `spark2`, with 2-node models evicting both on
  demand).

By default, `router.py` loads `~/.config/slipstream/router.json` if present, otherwise `server/router.json`. Override
with `bash server/router-ctl.sh start --config /path/to/router.json`.

### Running the router as a systemd service

To keep the router running in the background and start automatically on boot, install the included user unit
([contrib/slipstream-router.service](contrib/slipstream-router.service)):

```bash
mkdir -p ~/.config/systemd/user
cp contrib/slipstream-router.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now slipstream-router
loginctl enable-linger "$USER"
```

---

## Converting weights

If you prefer to quantize and pack weights yourself instead of downloading from
[huggingface.co/Interactify](https://huggingface.co/Interactify), each converter outputs `weights.vbin` + `index.json`
(one directory for TP1, or `<prefix>_r0` / `<prefix>_r1` for TP2, placed on each Spark). Expected paths are listed in
[server/models.json](server/models.json):

| Model | Tools (`engine/tools/`) | Default path in `models.json` |
|---|---|---|
| GLM-5.3-Flash | `convert_glm5.py` (optional: `exl3_quant_glm.py` + `exl3_overlay.py`, `convert_glm5_vision.py`) | `~/vmodels/glm53c_tp2` (`_r0`/`_r1`) |
| Qwen3.8-Flash-Next | `prequant_qwen4exp.py`, `convert_qwen4exp.py` (optional: `convert_qwen_vision.py`) | `~/vmodels/qwen38fnc` / `~/vmodels/qwen38fnc_tp2` |
| Qwen4-35B-A3B | `prequant_qwen4exp.py`, `convert_qwen4exp.py` (optional: `convert_qwen_vision.py`) | `~/vmodels/qwen4_35b` / `~/vmodels/qwen4_35b_tp2` |
| Qwen3.8-27B | `convert_qwen35.py` (optional: `convert_qwen_vision.py`) | `~/vmodels/qwen38_27b8` / `~/vmodels/qwen38_27b8_tp2` |
| DeepSeek-V4.1-Flash | `dsv41_fetch.py`, `dsv41_quant.py` (+ `dsv41_dense_quant.py`, `dsv41_head_quant.py`, `dsv41_mtp_quant.py`), `convert_dsv41.py`, `convert_dsv41_vision.py` | `~/dsv41/dense1017` + `~/dsv41/x3_1017` |
| Inkling-2-Mini | `convert_inkling2.py` | `~/vmodels/inkling2_mini` |

### Optional extras
- **Runtime steering / abliteration:** Run `engine/tools/calibrate_steer.py <model> --fetch-dataset --validate` to
  generate a ~1 MB `.vsteer` file directly on the quantized engine (no BF16 weights needed). The router automatically
  exposes `<Model>-Abliterated` as a 0-ms shared-engine variant once the file exists.
- **Image & video backends:** Install [requirements-media.txt](requirements-media.txt) into `~/media-venv` alongside
  PyTorch for GB10, download `Qwen/Qwen-Image-2.1` and/or `MiniMaxAI/MiniMax-H3`, and control them via
  `server/imagectl.sh` / `server/videoctl.sh` or directly through the router.
- **Engine environment variables (`VE_*`):** Profiles in `models.json` map user choices (`fast`, `balanced`, `precise`)
  to `VE_*` variables, and `server/ctl.sh` + `server/ve_forward.sh` keep both ranks synchronized in TP2.

---

## Repository layout

```text
engine/          CUDA/C++ engine (sm_121a)
  src/           core (memory, safetensors, vbin, KV pages), kernels, models, runtime, comm (RoCEv2 TP2)
  tools/         weight converters, quantizers, steering calibration, CLI runners (vrun, grun, dsrun, q35run, irun)
  tests/         kernel tests, scheduler/prefix-pool unit tests, regression scripts
  ref/           numpy / torch reference implementations used to verify the engine
server/          HTTP server (vserve.py), router (router.py), launcher (slipstream.py), Anthropic API, media backends
contrib/         systemd user unit for running the router as a background service
research/        design notes and measurement logs, one per topic
bench/           micro-benchmarks and dated benchmark results
model/           bytes-per-accepted-token cost model
tools/sync.sh    syncs the source tree from a dev machine to your Spark(s)
```

---

## Third-party code and models

- **xgrammar** (Apache-2.0) for grammar-constrained decoding, fetched by `engine/tools/fetch_deps.sh`.
- **exllamav3** (MIT): EXL3 quantization tools call its CUDA extension (`exllamav3_ext`) for trellis encoding and as the
  reference for decoder tests. EXL3 is exllamav3's weight format.
- **DeepSeek-V4.1 reference inference code** (MIT, `engine/ref/dsv41/`, licence included there), with torch ports of
  its kernels, used for the CPU reference.
- **HF transformers** model code served as the math reference for the numpy references in `engine/ref/`.
- **Hugging Face diffusers** (Apache-2.0) runs the optional image and video models behind the router
  (`server/videogen.py`, `server/imagegen.py`), with **PEFT** (Apache-2.0) to fuse the video turbo LoRA,
  **SageAttention** (Apache-2.0, built from source for GB10) as the video model's attention when installed,
  **torchao** (BSD-3-Clause) for opt-in FP8 weights, and **PyAV** (BSD-3-Clause) to read reference videos and audio.
- **Model weights** come from their makers under their own licences: Z.ai (GLM-5.3-Flash) and NVIDIA (its NVFP4
  checkpoint), Qwen, DeepSeek, Thinking Machines (Inkling-2-Mini). Optional media models: MiniMax-H3 (MiniMax H3
  Community License; its open-weight grant excludes the EU, the UK, South Korea and the US unless MiniMax authorizes
  you), lightx2v's MiniMax-H3 Turbo LoRAs, and Qwen-Image 2.1 (Qwen Research License: non-commercial).
- **DFlash2** drafter for GLM-5.3-Flash (incoai): **opt-in and non-commercial only** (CC BY-NC-ND 4.0). Slipstream
  never ships it and defaults to MTP; set `VE_DFLASH` (or `choices.drafter: "dflash2"`) only if you downloaded it
  yourself for non-commercial use.

## License

Slipstream is licensed under the [Apache License 2.0](LICENSE), Copyright 2026 Interactify ApS. If you use or
redistribute it, keep the `LICENSE` and `NOTICE` files and mark the files you changed. Third-party code keeps its own
licence (see above).
