# Slipstream

Slipstream is an LLM inference engine and multi-model router built from scratch for one or two **NVIDIA DGX Spark**
(GB10, 128 GB unified memory). It serves large mixture-of-experts and dense models at low latency for a single user or
a small team, with OpenAI- and Anthropic-compatible HTTP APIs.

The engine (`libslipstream.so`) is written in CUDA/C++ targeting `sm_121a`, with a lightweight Python HTTP server,
launcher, router, and weight conversion/quantization tools.

## Supported models & measured performance

Measured on 1–2× NVIDIA DGX Spark (GB10, 200 GbE direct link). Detailed per-profile numbers and quality metrics live in
[server/models.json](server/models.json) and can be reproduced with `python3 bench/spark_suite.py` or
`python3 server/slipstream.py bench --gate`.

| Model | Nodes | Context | Decode (1 stream, with drafts) | Prefill | Modalities | Pre-converted weights |
|---|---|---|---|---|---|---|
| **GLM-5.3-Flash** | 2 Sparks (TP2) / 1 Spark (2.5 bpw) | 1M (675K KV TP1) | 46–65 tok/s (TP2, MTP; 35.7–37.0 serial) · 59–111.5 tok/s (DFlash2\*; 220 C4) · 24.8 tok/s (TP1 2.5 bpw) | 1,120–1,750 tok/s (TP2, 0.9K–13.8K) | Text, images & video | [Interactify/GLM-5.3-Flash-Slipstream](https://huggingface.co/Interactify/GLM-5.3-Flash-Slipstream) |
| **DeepSeek-V4.1-Flash** *(1017 & 1214)* | 2 Sparks (TP2) | 1M | 59–126 tok/s (TP2 fast, DSpark: 1214 prose 59.2 / code 79.4 at 1M; 1017 prose 62 / code 97 / JSON 105 / struct 126; 101–157 C4) | 2,518 (4K) · 2,903 tok/s (32K) (TP2 at 1M) | Text & images | [Interactify/DeepSeek-V4.1-Flash-Slipstream](https://huggingface.co/Interactify/DeepSeek-V4.1-Flash-Slipstream) |
| **NemoChonk-Flash-422B** | 2 Sparks (TP2) | 1M | 35.2–45.3 tok/s (TP2, MTP: prose 35.2 / code 45.3; 23.3 serial) · 64–71 tok/s copy-verify (4K–64K sparse) | **1,582 tok/s** (4K, TP2 FP8-MMA + W4A4 + fused NVFP4 norm + 3-blk/SM TC MQA) | Text & images *(Pixtral 30L)* | [Interactify/NemoChonk-Flash-422B-Slipstream](https://huggingface.co/Interactify/NemoChonk-Flash-422B-Slipstream) |
| **NemoChonk-Nano-95B** | 1 or 2 Sparks | 1M | 111.4 tok/s code (TP2, MTP; 64.3 serial; **218.7 C8** bit-exact) · **102.6 tok/s** (TP1, MTP; 44.8 serial) | **4,545 tok/s** (TP2, 4K) · **4,542–4,845 tok/s** (TP1, 4K–8K, native MXFP4) | Text & images *(Pixtral 30L)* | [Interactify/NemoChonk-Nano-95B-Slipstream](https://huggingface.co/Interactify/NemoChonk-Nano-95B-Slipstream) |
| **Qwen3.8-Flash-Next** | 1 or 2 Sparks | 256K | 117–205 tok/s (TP2, MTP: prose 117 / code 162 / JSON 168 / struct 205; 65.4 serial) · looped 83–116 TP2 / 52–54 TP1 | 3,160–3,695 tok/s (TP2, 3.5K–13.8K) · 1,780–1,950 tok/s (TP1) | Text, images & video | [Interactify/Qwen3.8-Flash-Next-Slipstream](https://huggingface.co/Interactify/Qwen3.8-Flash-Next-Slipstream) |
| **Qwen3.8-27B** | 1 or 2 Sparks | 256K | 71–119 tok/s (TP2, MTP: prose 71 / code 93 / JSON 103 / struct 119; 26 serial; 189–255 C4) · 48.1–52.8 tok/s (TP1, DFlash2 bit-exact) | 1,541–1,670 tok/s (TP2, 1.4K–16K) · 1,205 (46K) | Text, images & video | [Interactify/Qwen3.8-27B-Slipstream](https://huggingface.co/Interactify/Qwen3.8-27B-Slipstream) |
| **Qwen4-35B-A3B** | 1 or 2 Sparks | 256K | 175 tok/s (TP2, MTP) · 119 tok/s (TP1, MTP) · LoopUS K=3: 98 TP2 / 72 TP1 | ≥2,200 tok/s (4K HTTP gate floor, MXFP8 W8A8) | Text, images & video | [Interactify/Qwen4-35B-A3B-Slipstream](https://huggingface.co/Interactify/Qwen4-35B-A3B-Slipstream) |
| **Muse-Glimmer-1.5-30B** | 1 or 2 Sparks | 1M | 97–105 tok/s code · 147 copy-edit · 1,073 C16 greedy (TP1, official DFlash2 tree) · 93.8 4K prose (TP2) | 4,123 (4K) · 3,708 (32K) · 2,993 (106K) · 1,606 (450K) (TP1; TP2 3,839 at 32K) | Text, images & video | [Interactify/Muse-Glimmer-1.5-30B-Slipstream](https://huggingface.co/Interactify/Muse-Glimmer-1.5-30B-Slipstream) |
| **Inkling-2-Mini** | 1 Spark (TP1) | 262K | **79.0 tok/s** code / **70.1 prose** (TP1, native 8-token MTP; 53.3 serial FP4; **153.0 C8**) | 2,047 (4K) · **2,660 tok/s** (32K) *(W4A4 MoE + TC FlashAttn-2)* | Text | [Interactify/Inkling-2-Mini-Slipstream](https://huggingface.co/Interactify/Inkling-2-Mini-Slipstream) |

*\*IncoAI's DFlash2 drafter for GLM-5.3-Flash is opt-in and non-commercial (CC BY-NC-ND 4.0); Slipstream defaults to
commercial-safe MTP. Muse-Glimmer-1.5-30B uses Meta's official Apache-2.0 DFlash2 assistant.*

In addition, `UniversalModel` (`engine/src/models/universal.cu`) provides a generic Blackwell runner for standard
Hugging Face Transformer / MoE checkpoints (Llama 3/4, Qwen 2.5/3, Gemma 2/3, Mistral, Mixtral, Phi).

Optional media backends behind the router: **Qwen-Image 2.1** (`/v1/images/*`, 1 Spark; 1024×1024 40 steps in ~53 s)
and **MiniMax-H3** (`/v1/videos*`, 2 Sparks TP2 with 8-step turbo LoRA and `ref2va` image/video/audio reference mode)
via Hugging Face `diffusers`.

## Highlights

- **Two Sparks as one GPU (TP2).** Custom RoCEv2 RDMA collectives over the Sparks' dual-rail 200 GbE link: each node
  holds half of the weights. Models that fit on one node also run on a single 64 GB or 128 GB Spark (TP1).
- **Smart multi-model router (`server/router.py`).** One OpenAI (`/v1/*`) and Anthropic (`/v1/messages`) endpoint for
  every model across one or two Sparks — starts models on demand, tracks per-node memory against a strict ledger +
  `/proc/meminfo` (preventing unified-memory OOM freezes), evicts idle models automatically, and runs two 1-Spark
  models side by side in parallel while clearing both nodes on demand for a 2-Spark model.
- **Speculative decoding.** Native MTP heads, DSpark, and DFlash2 block/tree drafters verified in one batched step;
  greedy decoding is bit-identical to serial decoding, and seeded sampling stays exact by default.
- **Native Blackwell quantization.** NVFP4 and native MXFP4 weights with FP4 (W4A4) or MXFP8 (W8A8) tensor-core
  prefill, Hadamard-64 H3 3.25-bpw Lloyd-Max MoE (fitting 422B in 2× 128 GB), plus EXL3 trellis experts (2.0–4.0 bpw
  incl. half-bit 2.5/3.5 bpw and `+0 B` forward-KL healing) with per-expert bit widths chosen from routing statistics.
- **CUDA graphs, PDL & paged KV prefix cache.** Programmatic dependent launch for decode, FP8/FP16 paged KV caches,
  adaptive prefill/decode interleaving, multi-slot batching, and a pool-owned prefix cache with an NVMe disk tier
  (`VE_PREFIX_DISK`).
- **Full API support & tooling.** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic
  `/v1/messages`, `/telemetry`, live `/ui` dashboard, SSE streaming (with keepalive while models load or buffer tool
  calls), CORS, optional API-key auth, tool calling, JSON mode / JSON schema (grammar-constrained via `xgrammar`), `n`
  fan-out, logprobs, penalties, optional looped-depth adapters, and 0-ms runtime steering/abliteration variants.

---

## Quickstart (1 DGX Spark)

*(Shortcut: after cloning, `bash tools/install.sh` runs steps 1–3 and `slipstream doctor` in one command.)*

### 1. Prerequisites

On your DGX Spark (CUDA 13 in `/usr/local/cuda`, Python 3.12):

```bash
sudo apt-get update && sudo apt-get install -y cmake build-essential git libibverbs-dev
```

### 2. Clone and build the engine

```bash
git clone https://github.com/taussoe/slipstream.git ~/slipstream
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
python3 server/slipstream.py status | stop | models | doctor
```

Test it with `curl`:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hello from DGX Spark!"}]}'
```

---

## Two DGX Sparks (TP2 + Dual-Spark Router)

To run large TP2 models (**GLM-5.3-Flash**, **DeepSeek-V4.1-Flash**, **NemoChonk-Flash-422B**) or run two 1-Spark
models concurrently across both nodes:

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
6. **Download TP2 shards on each Spark:** Run `python3 server/slipstream.py pull <model>` on Spark 1 (downloads rank 0
   locally and rank 1 on Spark 2 over SSH), or use the copy-paste `hf download` commands on each model card under
   [huggingface.co/Interactify](https://huggingface.co/Interactify).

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
- **Explicit node targeting, telemetry & control API:**
  - `GET /v1/models` — lists configured models with status, modalities, capabilities, and `max_model_len` (set
    `"hide_missing": true` in `router.json` to list only models whose weights are present locally).
  - `GET /ui` — live browser dashboard showing node memory, loaded models, and throughput.
  - `GET /router/status` & `GET /telemetry` — live per-node memory ledger, available RAM, installed state, placements,
    and GB10 slow-state telemetry.
  - `POST /router/load/<model>[?node=spark2]` — pre-load or move a model onto a specific Spark (also via
    `X-Slipstream-Node` header or `{"node": "spark2"}` in JSON body).
  - `POST /router/unload/<model>` — unload an idle model immediately.
- **OpenAI Responses & Anthropic Messages APIs:** `POST /v1/responses`, `POST /v1/messages`, and
  `/v1/messages/count_tokens` work directly against any configured LLM (unrecognized `claude-*` model names map to
  `anthropic_default_model`).
- **0-ms shared-engine variants:** Virtual models with `"base"` (such as `-Abliterated` entries using
  `engine/tools/calibrate_steer.py`) share the running base engine with zero extra memory and zero reload time.
- **CORS & optional authentication:** CORS (`OPTIONS` + `Access-Control-Allow-Origin: *`) is enabled by default for
  browser UIs (set `"cors_origin": ""` to disable). To protect a LAN-exposed router, set `SLIPSTREAM_API_KEY=<secret>`
  in `~/.config/slipstream/cluster.env` (or `"api_key"` in `router.json`); clients authenticate with
  `Authorization: Bearer <secret>` or `x-api-key: <secret>`.

Example configs included in `server/`:
- [server/router.single-spark.example.json](server/router.single-spark.example.json) — 1× 128 GB DGX Spark (all TP1 models).
- [server/router.64gb.example.json](server/router.64gb.example.json) — 1× 64 GB DGX Spark SKU (`Qwen4-35B-A3B`,
  `Inkling-2-Mini`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`; auto-selected by `slipstream setup`).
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
| GLM-5.3-Flash | `convert_glm5.py` (optional: `exl3_quant_glm.py` + `exl3_overlay.py`, `convert_glm5_vision.py`) | `~/vmodels/glm53c_tp2` (`_r0`/`_r1`) · TP1: `~/vmodels/glm53c_tp1_lean` + `~/vmodels/x3o_25bpw_tp1` |
| DeepSeek-V4.1-Flash (1017 & 1214) | `dsv41_fetch.py`, `dsv41_quant.py` (+ `dsv41_dense_quant.py`, `dsv41_head_quant.py`, `dsv41_mtp_quant.py`, `dsv41_heal.py`), `convert_dsv41.py`, `convert_dsv41_vision.py` (optional: `convert_dsv41_loop.py`) | `~/dsv41/dense1214` + `~/dsv41/x3_1214` (or `1017`) |
| NemoChonk-Nano-95B | `convert_nemochonk.py` | `~/vmodels/nemochonk_nano` / `~/vmodels/nemochonk_nano_tp2` |
| NemoChonk-Flash-422B | `convert_nemochonk.py` | `~/vmodels/nemochonk_flash_tp2` (`_r0`/`_r1`) |
| Qwen3.8-Flash-Next | `prequant_qwen4exp.py`, `convert_qwen4exp.py` (optional: `convert_qwen_vision.py`, `convert_qwen4_loop.py`) | `~/vmodels/qwen38fnc` / `~/vmodels/qwen38fnc_tp2` |
| Qwen3.8-27B | `convert_qwen35.py` (optional: `convert_qwen_vision.py`) | `~/vmodels/qwen38_27b8` / `~/vmodels/qwen38_27b8_tp2` |
| Qwen4-35B-A3B | `prequant_qwen4exp.py`, `convert_qwen4exp.py` (optional: `convert_qwen_vision.py`, `convert_qwen4_loopus.py`) | `~/vmodels/qwen4_35b` / `~/vmodels/qwen4_35b_tp2` |
| Muse-Glimmer-1.5-30B | `convert_glimmer.py` (optional: `convert_glimmer_vision.py`) | `~/vmodels/glimmer15` / `~/vmodels/glimmer15_tp2` |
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
engine/          CUDA/C++ engine (sm_121a) + native C++17 server (slipstream-server)
  src/           core (memory, safetensors, vbin, KV pages), kernels, models, runtime, comm (RoCEv2 TP2)
  tools/         weight converters, quantizers, steering calibration, HF publisher, CLI runners (vrun, grun, dsrun, q35run, irun, glimrun, ncrun)
  tests/         kernel tests, scheduler/prefix-pool unit tests, regression scripts
  ref/           numpy / torch reference implementations used to verify the engine
server/          HTTP server (vserve.py), router (router.py), launcher (slipstream.py), doctor, Anthropic & Responses APIs, /ui dashboard, media backends
contrib/         systemd user unit for running the router as a background service
research/        design notes and measurement logs, one per topic
bench/           reproducible Spark benchmark suite (spark_suite.py), regression gate (gate.py), leaderboard, and dated benchmark results
model/           bytes-per-accepted-token cost model
tools/           one-command installer (install.sh) and source sync script (sync.sh) for your Spark(s)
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
  checkpoint), Qwen (Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen4-35B-A3B), DeepSeek (DeepSeek-V4.1-Flash), Mistral AI
  (NemoChonk-Nano-95B & NemoChonk-Flash-422B under the Mistral 5 Ecosystem Open Weight License), Meta / `meta-models`
  (Muse-Glimmer-1.5-30B & official DFlash2 assistant, Apache 2.0), and Thinking Machines (Inkling-2-Mini). Optional
  media models: MiniMax-H3 (MiniMax H3 Community License; its open-weight grant excludes the EU, the UK, South Korea
  and the US unless MiniMax authorizes you), lightx2v's MiniMax-H3 Turbo LoRAs, and Qwen-Image 2.1 (Qwen Research
  License: non-commercial).
- **DFlash2** drafter for GLM-5.3-Flash (IncoAI): **opt-in and non-commercial only** (CC BY-NC-ND 4.0). Slipstream
  never ships it and defaults to MTP; set `VE_DFLASH` (or `choices.drafter: "dflash2"`) only if you downloaded it
  yourself for non-commercial use. (Muse-Glimmer-1.5-30B's official DFlash2 assistant is Apache 2.0.)

## License

Slipstream is licensed under the [Apache License 2.0](LICENSE), Copyright 2026 Interactify ApS. If you use or
redistribute it, keep the `LICENSE` and `NOTICE` files and mark the files you changed. Third-party code keeps its own
licence (see above).
