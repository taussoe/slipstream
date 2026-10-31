# 04 — NVIDIA DGX Spark (GB10) Hardware Reference for an LLM Inference Engine

Research date: 2026-10-02. This covers one DGX Spark and two linked Sparks, with MoE serving in mind (target models: GLM-5.3-Flash, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash).

Labels used throughout:
- **[SPEC]**: an NVIDIA spec or vendor claim
- **[MEAS]**: a measured hardware value (not a vendor spec)
- **[DERIVED]**: my own calculation from the figures above it
- **[UNVERIFIED]**: a single report that should be treated cautiously

> News: on 2026-10-02 NVIDIA announced a **DGX Spark 64 GB** SKU. It has the same GB10, the same 273 GB/s and the same ConnectX-7 200 GbE, but half the memory. It ships on 2026-10-23, and up to 4 units are now officially supported in a cluster. None of the three target models fits on a single 64 GB unit at a useful bit-width.

---

## 1. GPU (Blackwell, compute capability 12.1)

| Item | Value | Status |
|---|---|---|
| Compute capability | **12.1 (sm_121; arch-specific target sm_121a; family target sm_120f)** | [SPEC] |
| SMs / CUDA cores | **48 SMs / 6,144 cores** (128 FP32 lanes/SM) | [SPEC]; [MEAS] |
| Tensor cores | 192 "5th-gen" (4 per SM), plus 48 RT cores | [SPEC] |
| Clock | up to ~2.55 GHz boost. Default boost ~2418 MHz. Under load it sustains **2.2–2.3 GHz**. Throttles to ~1475 MHz in some cases | [MEAS] |
| L1 / shared memory | 128 KB unified L1/smem per SM. **Max 99 KB smem per thread block** (cc 12.x), with roughly 100 KB per SM usable as smem | [SPEC] https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html ; https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html |
| Register file | 64 K × 32-bit (256 KB) per SM, max 255 regs/thread, 48 warps (1536 threads) per SM | [SPEC] (standard for cc 12.x, CUDA programming guide table) |
| GPU L2 | **24 MB** | [MEAS] |
| SoC system-level cache (SLC/"L4") | **16 MB**, shared with the CPU. It is not exclusive of the GPU L2 | [MEAS] |
| L2 bandwidth | ~1 TB/s for writes (writes run at half rate); aggregate ~600 GB/s is quoted elsewhere | [MEAS] / [UNVERIFIED] |
| shared-memory latency | ~13 ns | [MEAS] |
| FP64 | 1:64 of FP32 | [MEAS] |
| TDP | GB10 SoC ~140 W; system brick 240 W (USB-C) | [SPEC] |

### 1.1 Tensor-core instruction set (critical for kernel design)

GB10 belongs to the **consumer/workstation Blackwell family (SM12x)**. It does **not** have the datacenter SM100 tensor-core design.

- **No `tcgen05.*` and no TMEM (Tensor Memory).** SM12x has no TMEM hardware at all. [SPEC]
- **No `wgmma`.** That instruction is Hopper-only. [SPEC]
- **Warp-level `mma.sync` extended for Blackwell precisions.** This is the programming model to target: Ampere-style register-fed MMAs, with SASS `HMMA`/`QMMA` (FP8/FP6) and `OMMA` (FP4).
  - Block-scaled FP4: `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::{2X|4X}.f32.e2m1.e2m1.f32.{ue8m0|ue4m3}`. This covers both **MXFP4** (ue8m0 scales, block of 32) and **NVFP4** (ue4m3 scales, block of 16). Block-scaled operations accumulate in FP32.
  - `kind::f8f6f4` (FP8/FP6/FP4 mixed, k32) and `kind::mxf8f6f4` block-scaled variants are also available.
  - Dense block-scaled MMA is family-portable (`sm_120f`, PTX ISA 8.8+). **Sparse MMA needs `sm_121a`.**
- **TMA (`cp.async.bulk.tensor`) is available**, as are mbarriers and thread-block clusters. Distributed shared memory exists, but the smem budget per CTA is small (99 KB), and pipelines are TMA→smem→ldmatrix→mma.sync. [SPEC]
- Toolchain issues: `nvvm.mma.block_scale` lowering in the CUTLASS DSL 4.5.0 produced PTX that ptxas rejected for sm_120/120f/121a (https://github.com/NVIDIA/cutlass/issues/3227). Use CUDA 13.x ptxas.

**Consequence:** kernels written for datacenter Blackwell (tcgen05/TMEM) or Hopper (wgmma) cannot be used as is. Write SM120-style kernels instead: mma.sync with a smem budget under 99 KB, or reuse CUTLASS SM120 collectives. Kernels written for RTX 5090 / RTX PRO 6000 (sm_120) carry over almost directly: SM120 and SM121 share identical hardware specifications for memory, warps, registers and tensor cores.

### 1.2 Throughput: claimed vs measured

| Precision | Claimed peak | Measured |
|---|---|---|
| FP4 sparse | **1 PFLOP** ("1000 AI TOPS") [SPEC] | — |
| NVFP4 dense | ~500 TFLOPS [DERIVED: half of sparse] | **356 TFLOPS** (71%) in a CUTLASS GEMM [MEAS] |
| FP8 dense | ~250 TFLOPS [DERIVED] | **207.7 TFLOPS** (MAMF) [MEAS] |
| BF16 dense (FP32 accum) | ~125 TFLOPS [DERIVED] | **99.8 TFLOPS** (MAMF); fp16 matmul 76–84 TFLOPS ("fast" state), 53–55 TFLOPS ("slow" state) [MEAS] |

FP4 does not dequantize to FP8 before compute: SM12x has native block-scaled FP4 `mma.sync`. The real limits are the lack of TMEM/2-CTA MMA, register pressure, and the 99 KB smem cap, which forces smaller tiles. Expect roughly 70% of peak for FP4 GEMMs, compared with roughly 80% for FP8/BF16.

---

## 2. Memory subsystem

| Item | Value | Status |
|---|---|---|
| Capacity | 128 GB LPDDR5X (64 GB SKU from Oct 2026). The OS reports **~121 GiB total**. Practical budget for weights + KV is **~110–117 GiB** | [SPEC]; [MEAS] |
| Interface | 256-bit LPDDR5X-8533 → **273 GB/s** theoretical | [SPEC] |
| GPU device triad (cudaMalloc) | **228–231 GB/s** (84% of peak) | [MEAS] |
| GPU device copy | ~240 GB/s | [MEAS] |
| GPU GEMV (weight streaming) | **224–233 GB/s** in the fast state; **66–80 GB/s in a hidden "slow" state** (see §6) | [MEAS] |
| GPU managed triad (cudaMallocManaged) | **163–165 GB/s** (~30% lower than cudaMalloc) | [MEAS] |
| CPU single core read | X925: 38 GB/s; A725: 26 GB/s | [MEAS] |
| CPU cluster read | cluster 0 (A725-heavy) ~55 GB/s; cluster 1 (X925) >100 GB/s | [MEAS] |
| DRAM latency (CPU) | 113 ns idle; **>351 ns with GPU pulling 231 GB/s**; ~400 ns under combined load | [MEAS] |
| H2D copy from pageable memory | 4.1 GB/s; pinned 20.7 GB/s. Many small pageable copies are **~52× slower** than pinned | [MEAS] |

### 2.1 Behaviour and pitfalls

- **One physical pool shared by CPU and GPU, with no carve-out.** "Memory-Usage: Not Supported" in `nvidia-smi` is expected. [SPEC] https://docs.nvidia.com/dgx/dgx-spark/known-issues.html
- **`cudaMemGetInfo` under-reports.** Its "free" figure is the kernel's MemFree, which counts the page cache as used. A freshly booted box that has just read a 100 GB checkpoint can report ~3 GB free when ~115 GiB is actually allocatable. NVIDIA's advice is not to rely on it, and to compute reclaimable memory (or `echo 3 > /proc/sys/vm/drop_caches` while debugging). [SPEC] https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html ; https://nvidia.custhelp.com/app/answers/detail/a_id/5728
- **Loading weights with mmap/safetensors doubles residency**: page cache plus a cudaMalloc copy. For 100+ GB models this causes OOM or swapping, and swapping on UMA is catastrophic (it can deadlock the machine during load). Load with O_DIRECT/streamed reads into the final allocation, or drop the cache, or map a file directly into a cudaHostRegister'd buffer.
- **cudaMalloc vs managed vs host-pinned**:
  - cudaMalloc gives the best GPU bandwidth (~230 GB/s). Per NVIDIA, cudaMalloc memory "cannot be coherently accessed by the CPU complex nor by I/O peripherals like PCI Express devices". This is why there is no GPUDirect RDMA (§4).
  - cudaMallocManaged measured ~30% slower for streaming.
  - `cudaHostAlloc` memory is what NVIDIA recommends for buffers that the NIC must touch.
- GB10 has CPU–GPU coherence (NVLink-C2C between the CPU and GPU dies inside the package; ATS/HMM system-allocated memory works). Page-fault-driven first touch from the GPU is slow; initialise from the CPU or use cudaMalloc. Page-size and TLB-reach behaviour for large GPU working sets (100+ GB, 2 MB pages) is not characterised. Treat this as an open risk and measure it.
- **CPU and GPU contend for the same 273 GB/s.** CPU memory latency triples when the GPU streams at full rate. Keep the decode-loop CPU work (scheduler, sampler, tokenizer) small and cache-resident, and never stream big buffers on the CPU during decode.

---

## 3. CPU

- 20 Arm cores: **10× Cortex-X925 + 10× Cortex-A725**, in two clusters with 16 MB and 8 MB of L3, plus the 16 MB SLC. Core-to-core latency is 50–60 ns within a cluster and ~240 ns across clusters (worst case). [MEAS]
- CPU memory bandwidth: up to ~100+ GB/s from the X925 cluster (above). The CPU is weak for anything heavy on bandwidth, but it is fine for scheduling.
- **Pin engine threads (scheduler, CUDA-graph launch thread, NCCL proxy, NIC polling) to X925 cores.** The A725 cores are ~30% slower per core and ~1.5–2× slower on memory.
- CPU–GPU link: NVLink-C2C inside the package (MediaTek-built CPU die). [SPEC] Bandwidth is not well documented; ~600 GB/s aggregate is cited [UNVERIFIED]. It is irrelevant in practice because both sides share the same DRAM.
- aarch64 + CUDA 13 + DGX OS (Ubuntu 24.04 base). Many pip wheels are missing or are x86-only (see §7).

---

## 4. Networking: ConnectX-7 and linking two Sparks

### 4.1 Topology
- ConnectX-7 SmartNIC with **two QSFP ports**, marketed as "up to 200 Gbps". [SPEC]
- The NIC attaches through **two separate PCIe Gen5 x4 links** (~100 Gb/s each). Each QSFP port appears as **two netdevs/RDMA devices** (e.g. `rocep1s0f0`/`enp1s0f0np0` and `roceP2p1s0f0`/`enP2p1s0f0np0`), for four interfaces in total. **The full 200 Gb/s is reachable only by striping across both PCIe halves (both rails)**; a single rail is ~100–112 Gb/s. [MEAS]
- Two Sparks connect back to back with one QSFP56/112 DAC. The link is RoCE v2: set MTU 9000 and use GID index 3.
- Also on board: 10 GbE RJ-45, Wi-Fi 7, BT 5.3.
- Known failures: firmware power-throttling of the CX-7, caused by a wrong 27 W power report, left links at **26 Gb/s** until `fwupdmgr` updated the firmware. Separately, an MSI firmware update halved NCCL all_gather until it was downgraded. A software update with CX-7 hot-plug detection also cut idle power by 32%.

### 4.2 GPUDirect RDMA: **NOT supported** (official)
NVIDIA porting guide: "GPUDirect RDMA technology is not supported, and the mechanisms for direct I/O based on that technology, for example nvidia-peermem, dma-buf or GDRCopy, do not work … allocate the communication buffers with the `cudaHostAlloc` API and register them with `ib_reg_mr`." [SPEC] https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html

- NCCL logs on Spark show `GDR 0` [MEAS].
- **Engine implication.** Because the memory is physically the same DRAM, the "bounce" is not a PCIe copy as on a discrete GPU. NCCL's fallback still does an extra D2H staging copy plus a proxy thread. A custom transport can avoid that copy: GPU kernels write activations directly into a `cudaHostAlloc` buffer (zero-copy, GPU-accessible) registered with `ib_reg_mr`, and the NIC RDMA-writes them to the peer's host-pinned buffer, where the peer GPU polls a flag. [DERIVED design suggestion; check for coherence/ordering issues, e.g. `__threadfence_system` and the NIC's relaxed ordering]

### 4.3 Measured link and collective performance (2 Sparks)

| Test | Result |
|---|---|
| `ib_write_bw`, both rails | **~190–197 Gb/s (~24.3–24.6 GB/s)** [MEAS] |
| `ib_write_bw`, single rail | ~98–112 Gb/s (~13.4 GB/s) [MEAS] |
| `ib_write_lat` (2 B) | **~1.45–2.0 µs** [MEAS] |
| NCCL all_reduce busbw (large) | **~10.2 GB/s** (GDR 0); send/recv ~9 GB/s [MEAS] |
| NCCL all_reduce, 16 KB | **~40 µs** (0.40 GB/s busbw); 32 KB ~43 µs [MEAS] |
| NCCL small all_reduce (other setups) | 29.5 µs; **22 µs** over RoCE vs **424 µs** over the TCP fallback [MEAS] |

**Key takeaway:** for TP decode, the per-layer all-reduce of one hidden vector (a few KB) costs **~20–40 µs through NCCL against a ~2 µs wire floor**. That is 10–20× of software overhead and the single biggest lever for 2-Spark decode speed.

---

## 5. Power and thermals

- Idle: 35–45 W; **25 W** after the CX-7 hot-plug software update. [MEAS]
- Load: CPU-only 120–130 W; CPU+GPU just under 200 W; **LLM inference typically 60–90 W at the wall**. [MEAS]
- Some systems cap at ~100 W and reboot spontaneously. Others **hard power-off under sustained load, fixed by capping graphics clocks at 2200 MHz** (`nvidia-smi -lgc`): peak 93 W became 74 W. There is no user power limit (`nvidia-smi -pl` returns N/A).
- Some units report clocks stuck at 721 MHz or 513 MHz (firmware). Temperatures under sustained load range from ~60 °C to 83 °C.

---

## 6. The hidden "slow state" (important for benchmarking the engine)

[MEAS]
- The GPU flips between a **fast state (GEMV 224–233 GB/s)** and a **slow state (GEMV 66–80 GB/s)**. Each state lasts 7–32 s, and the reported SM clock stays at ~2.2 GHz in both.
- Device-copy bandwidth stays at ~240 GB/s in both states. GPU power under GEMV is 18–23 W fast and 14–16 W slow.
- An idle period of 13 minutes or more reliably triggers the slow state on the first request. Locking clocks fixes a synthetic probe but not end-to-end serving. The suspected cause is hidden firmware power limits or memory/fabric clock scaling.
- **Engine implication.** Benchmark with long warmup and many repetitions, report distributions, and consider a background keep-alive. Monitor achieved GB/s per step so you can tell state flips apart from regressions.

---

## 7. Software pain points (state as of mid/late 2026)

- **CUDA 13.0 is required** for sm_121 native SASS. Older ptxas (bundled with PyTorch/Triton) predates sm_121; fix with `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`, `TORCH_CUDA_ARCH_LIST="12.1+PTX"`.
- **Toolkit version sensitivity**: CUDA toolkit versions can differ in correctness on sm_121 (crashes or garbage output on some 12.x/13.x versions); validate outputs after every toolkit change.
- PyTorch: 2.9+ ships cu130 aarch64 wheels. NGC `pytorch:25.10-py3+` ships sm_120 SASS + compute_120 PTX, which is JIT-compiled to sm_121.
- Library dispatch code often treats sm_121 as distinct from sm_120, so kernels that would run are skipped or excluded. Check every dependency's arch checks.
- New-model day-0 bugs on sm_121 are routine (SM90-only kernel paths, NaNs, PDL issues, uninitialised buffers, kernels that break beyond a context length). Plan to own the kernels.

---

## 8. Roofline: batch-1 decode ceiling

### 8.1 Model

Decode at batch 1 must stream all *active* weight bytes once per token, plus KV bytes:

`tok/s_max = BW / (active_params × bytes_per_param + KV_bytes_per_token_read)`

Two bandwidth levels are used:
- **BW_peak = 273 GB/s** [SPEC]
- **BW_eff = 230 GB/s** [MEAS: cudaMalloc triad/GEMV, fast state]. This is the realistic ceiling.

Effective bytes/param including scale overhead: BF16 2.0; FP8 1.0 (+ per-channel scales ≈ 1.0); **MXFP4 0.53 (4.25 bit)**; **NVFP4 0.5625 (4.5 bit)**; ~2.7 bpw → 0.34.

### 8.2 Ceilings [DERIVED] (KV ignored, short context)

| Model / quant | Active bytes/token | Ceiling @273 | Ceiling @230 |
|---|---|---|---|
| gpt-oss-120b MXFP4 | ~3.54 GB (1.90 experts [4/128 × 114.7B × 4.25b] + 1.02 attn + 0.62 unembed) | 77 | 65 |
| Qwen3.8-Flash-Next NVFP4 (~2.6B active + attn/embed est. ~2 GB total) | ~2.0 GB [rough] | ~135 | ~115 |
| GLM-5.3-Flash Q2.7 (1 node) | 18B × 0.34 ≈ 6.1 GB | 45 | 38 |
| GLM-5.3-Flash NVFP4, TP2 | 18B × 0.5625 / 2 ≈ 5.1 GB/node | 54 | 45 |
| DeepSeek-V4.1-Flash | depends on active params | formula above | |

Observations:
1. Treat roughly 230 GB/s as the practical wall for weight-streaming kernels.
2. Small-active MoE (Qwen3.8-Flash-Next) is easily overhead-bound: PLE lookups, MTP, launches and the sampler can dominate a step whose weight bytes take only a few ms.
3. KV matters at depth. For long-context agents, FP8/compressed KV and MLA latent caches are first-order bandwidth items.

### 8.3 Arithmetic-intensity crossover [DERIVED]

Ridge point = achievable FLOPs / BW_eff (230 GB/s):
- BF16 MMA: 99.8 TFLOPS / 230 GB/s ≈ **434 FLOP/B**
- FP8 MMA: 207.7 / 230 ≈ **903 FLOP/B**
- NVFP4 MMA: 356 / 230 ≈ **1,548 FLOP/B**

A decode GEMM with M tokens over weights stored at b bytes/param has intensity ≈ 2M / b FLOP/B. Crossover batch M\*:

| Weight format → compute path | M\* (tokens hitting the same weight) |
|---|---|
| BF16 W, BF16 MMA | 434 × 2 / 2 ≈ **434** |
| FP8 W, FP8 MMA (W8A8) | 903 × 1 / 2 ≈ **450** |
| NVFP4 W, FP4 MMA (W4A4) | 1548 × 0.5625 / 2 ≈ **435** |
| NVFP4/MXFP4 W, dequant → BF16 MMA (W4A16) | 434 × 0.5625 / 2 ≈ **122** |
| NVFP4 W, dequant → FP8 MMA (W4A8) | 903 × 0.5625 / 2 ≈ **254** |

For **MoE**, the relevant M is tokens *per expert* ≈ B·k/E. For gpt-oss-120b (k=4, E=128), the batch would need about 32 × 434 ≈ 14K tokens before experts become compute-bound. For DeepSeek/GLM-class models (k≈8, E≈256), it is ~32× as well. **Decode on Spark is memory-bound for all practical batch sizes**, and even 2K-token prefill chunks keep expert GEMMs near the memory/compute boundary.

Prefill is kernel-efficiency-bound (MoE grouped GEMM with small per-expert M, attention), not hardware-bound: a 2K-token MoE prefill uses only a small fraction of FP4 peak unless the grouped GEMMs and attention are tiled well.

### 8.4 Two-Spark TP decode model [DERIVED]

Per token: `t = W_active/(2·BW_eff) + n_allreduce × t_ar + t_launch`. With NCCL's t_ar ≈ 25–40 µs and 2 all-reduces/layer:
- gpt-oss-120b (36 layers): t ≈ 3.54 GB/(2 × 230 GB/s) = 7.7 ms + 72 × 30 µs = 2.2 ms, total ≈ 9.9 ms → ~100 tok/s ideal.
- With a custom RDMA all-reduce at ~5 µs, the all-reduce term falls to ~0.36 ms, and the ceiling rises to ~125 tok/s.
- For 60–80-layer MoEs (GLM/DeepSeek class), NCCL all-reduce alone costs 3–6 ms/token. **That caps decode at ~170–330 tok/s before any compute**, which matters a lot with MTP/spec decoding, where steps are short.
- Comms volume per token is tiny (hidden 4–7K × 2 B ≈ 8–14 KB per all-reduce), so 200 Gb/s bandwidth is irrelevant for decode. Latency is everything. For prefill chunks of 2K tokens it becomes 16–28 MB per all-reduce, about 1.6–2.8 ms at 10 GB/s (NCCL) or ~1.2 ms at 24 GB/s (raw RDMA).

---

## 9. Implications for engine design

- **Target the sm_120/121 family with mma.sync and its block-scaled variants plus TMA.** Ignore tcgen05, wgmma, TMEM and 2-CTA MMA. Budget ≤99 KB smem per CTA and 64K regs per SM. Build with CUDA 13.0 ptxas for `sm_121a` (sparse) or `sm_120f` (portable). Reuse or port sm_120 kernels and CUTLASS SM120 collectives.
- **Decode is a GEMV/bandwidth problem: aim for ≥220 GB/s on every weight-streaming kernel.** Fuse dequant (MXFP4/NVFP4 → BF16/FP8) into the GEMV. Keep weights in formats with cheap scales (NVFP4 4.5 b, MXFP4 4.25 b), and consider ~3 bpw expert formats (e.g. EXL3) to fit GLM-5.3-Flash on one box and DeepSeek-V4.1-Flash on two.
- **MoE decode:** use a fused gather-GEMV over only the selected experts (W4A16, or W4A8 using FP8 MMA). Do not pad. Fuse the router top-k and the shared expert. Overlap expert prefetch with attention.
- **Speculative decoding (MTP/DFlash) is a large multiplier and essential.** Batch verification of 3–6 tokens is still far below the M\*≈122–450 crossover, so it is almost free in FLOPs. Implement tree/MTP verification natively for all three target models.
- **Eliminate per-step overhead** (launch, Python, sampler, PLE lookups). Use a single CUDA graph (or persistent megakernel) per decode step, run the sampler on the GPU, and pin host threads to X925 cores.
- **KV cache:** use FP8 or latent (MLA) KV. With context at 32K+, KV reads take 30–40% of per-token bytes. Sparse-attention indexers (DeepSeek/GLM NSA-style) must have sm_121 kernels that hold up at long context.
- **Memory management for UMA:**
  - Allocate one big `cudaMalloc` arena early. Do not trust `cudaMemGetInfo`; compute MemAvailable instead.
  - Load weights with O_DIRECT or streamed reads into the final buffer, avoiding page-cache duplication, then drop caches.
  - Use pinned host buffers for any staging (pageable copies are 50× slower).
  - Avoid managed memory on hot paths (~30% slower).
  - Leave ~8–15 GB for the OS.
- **Two-Spark design:**
  - Use TP=2 on attention and dense parts. EP is possible but unproven.
  - The decisive factor is **small-message all-reduce latency** (NCCL 22–40 µs vs 1.5–2 µs wire).
  - Implement a custom RoCE transport: `cudaHostAlloc` + `ib_reg_mr` buffers that GPU kernels write zero-copy, RDMA WRITE with immediate data or a flag poll, both PCIe rails striped for large messages, and a single rail for latency-critical small ones. Overlap comms with the next layer's GEMV, and consider fusing the all-reduce with RMSNorm.
  - GPUDirect RDMA is officially unsupported, so design around host-pinned buffers rather than dma-buf.
- **Consider alternatives to per-layer TP for big MoE on 2 boxes:** pipeline parallel (one transfer per token per stage boundary, which helps throughput at c≥2 but not latency), or EP with only 2 all-to-alls per MoE layer. Model each against the 20–40 µs per-collective cost and the GPU-only weight-split benefit.
- **Expect hardware variance.** The hidden fast/slow GPU state (GEMV 230 vs 70 GB/s), thermal hard-power-offs (mitigated with `nvidia-smi -lgc 2200`), and CX-7 firmware throttling all exist. Build in per-step GB/s telemetry, warmup and keep-alive, and validate the link (≥184 Gb/s ib_write_bw, MTU 9000) at startup.
- **Prefill** is kernel-bound. Grouped-GEMM MoE prefill with FP8/FP4 MMA and proper tile scheduling has large headroom. Run chunked prefill in 2–8K chunks interleaved with decode.
- **Capacity planning (128 GB/node):** GLM-5.3-Flash fits on 1 node only at ~2.7 bpw, and comfortably on 2 at NVFP4. Qwen3.8-Flash-Next fits on 1 node at NVFP4. DeepSeek-V4.1-Flash (552B) needs ≤~3.3 bpw experts to fit 2 nodes.
