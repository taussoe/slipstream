#!/usr/bin/env python3
"""Video generation server (OpenAI Videos API shape) running MiniMax H3 through its diffusers pipeline.

    POST   /v1/videos                JSON or multipart/form-data:
             model, prompt, seconds (or duration, 5 to 15), size "WxH", seed, image_fit (crop | pad | stretch),
             turbo (default true: 8 steps with the turbo LoRA; false: the full model, 50 steps), steps (model calls)
             input_reference (or first_frame): the first frame, last_frame: the last frame (image-to-video), each a
             multipart file or in JSON a data URL / base64 string; png, jpeg or webp, at most 20 MB. Without "size" an
             image request gets the image's aspect ratio at about 1344x768 pixels.
    GET    /v1/videos                every job
    GET    /v1/videos/<id>           job: status queued | in_progress | completed | failed | cancelled, progress 0-100
    GET    /v1/videos/<id>/content   the MP4 (24 fps, with sound)
    POST   /v1/videos/<id>/cancel    stops a queued or running job (the GPU is free within a sampling step)
    DELETE /v1/videos/<id>           cancels it if needed, deletes the file and the record
    GET    /health

One job runs at a time (the GPU is the limit); the others wait in order. Jobs and their files live on disk (kept 7
days), so they survive a restart of this server. The checkpoints are guidance-distilled: no guidance scale, no negative
prompt. Turbo is lightx2v's 8-step distillation LoRA for 768p (Minimax-H3-Turbo, fused into the transformer). The model's weights do not fit a Spark all at once (135 GB in bf16), so the text encoder and the transformer
take turns in memory (H3.stage). Run it with ~/media-venv's Python.

    python videogen.py --port 18090 [--data-dir ~/media/vgen]
"""
import argparse
import gc
import importlib.util
import json
import os
import random
import re
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from media_common import JobStore, decode_image, fit_image, image_size, load_part, parse_body, prefetch, require_free_gb, size_for_aspect

REPO = "MiniMaxAI/MiniMax-H3"
MODEL = "MiniMax-H3"
DEFAULT_AREA = 1344 * 768   # pixels of a request without a size: H3's 768 short edge at 16:9
BASE_STEPS = int(os.environ.get("VG_H3_STEPS", 50))   # model calls; the pipeline's own default
# VG_TURBO_FILE / VG_TURBO_STEPS: another of lightx2v's 768p distillations (all trained at video sigma shift 6). The
# 4-step v1.3 measured 121 s instead of 194 s per video on both Sparks, but with diagonal streaks across the subject
TURBO = ("lightx2v/Minimax-h3-Turbo", os.environ.get("VG_TURBO_FILE") or "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors")
TURBO_STEPS, TURBO_SHIFT = int(os.environ.get("VG_TURBO_STEPS") or 8), 6.0   # model calls, video sigma shift (audio: 3)
MAX_FRAMES = 345   # the last 17k + 5 within the pipeline's 15 s
HEAVY_GB = {"text_encoder": 54, "transformer": 70}   # free memory needed to load each (bf16 size + a margin)
# the transformer's attention: SageAttention 2 (8-bit QK, built for GB10 into ~/media-venv) when installed, 1.7x torch's
# flash attention at H3's 37k tokens, about 20 % off a step, the same picture; VG_ATTN: another diffusers backend
ATTN = os.environ.get("VG_ATTN") or ("sage" if importlib.util.find_spec("sageattention") else None)
# VG_FP8 (off by default): models whose weights are kept in FP8 (torchao, weight-only); an FP8 model stays resident
# between jobs. "transformer": the transformer only; "1" / "all": the text encoder too. Measured 2026-11-11, turbo
# 1344x768 5 s once loaded: both 385 s, transformer only 476 s, bf16 547 s (steps 34 -> 37 s in FP8). Both FP8 levels
# change the picture the same way: it follows the prompt less ("a snowy pine forest" became low shrubs)
FP8 = {"transformer": {"transformer"}, "text_encoder": {"text_encoder"}, "1": set(HEAVY_GB), "all": set(HEAVY_GB)}.get(os.environ.get("VG_FP8", ""), set())
# torch.compile of the transformer's repeated blocks (videoctl.sh turns it on): 34 -> 27 s per step at 1344x768,
# compiled within the first job; the same seed no longer gives a bit-identical video
COMPILE = os.environ.get("VG_COMPILE") == "1"
VAE_FAST = os.environ.get("VG_VAE_FAST", "1") == "1"   # ATTN and COMPILE for the video decoder too
PROFILE = os.environ.get("VG_PROFILE") == "1"   # logs the CUDA kernels of the second sampling step
# Both Sparks (videoctl.sh start-tp): WORLD_SIZE=2 processes, rank 0 on chap with the HTTP API, the VAEs and the decode,
# rank 1 on chip with the text encoder; the transformer is split between them (tensor parallel, NCCL over the direct
# link), so every model stays resident in bf16. The other blocks run on every rank on the same inputs.
# Measured 2026-11-11, 1344x768 turbo: a step is 18.4 s (single Spark 27 s): matmuls 7.7 s and attention 6.4 s (exactly
# halved), NCCL all-reduce 2.0 s at line rate (~21 GB/s; no NCCL setting was faster), norms and elementwise ~2 s (whole
# sequence on both ranks). Tried and dropped: Ulysses context parallel (23.3 s per step) and an own block forward that
# all-reduces chunk by chunk to overlap with compute (bit-identical, but 18.3-18.5 s: no overlap on GB10).
WORLD, RANK = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
# blocks only one rank runs; with PAR_DECODE every rank decodes, each a share of the video decoder's temporal chunks
PAR_DECODE = WORLD > 1 and os.environ.get("VG_PAR_DECODE", "1") == "1"
OWNER = {"text_encoder": WORLD - 1, "vae_encoder": 0, **({} if PAR_DECODE else {"decode": 0})} if WORLD > 1 else {}


class Cancelled(Exception):
    pass


def frames_for(seconds):
    """Frame count at 24 fps on H3's 17k + 5 grid: rounded up, except at the pipeline's 15 s limit."""
    n = round(seconds * 24)
    return min(n + (5 - n % 17) % 17, MAX_FRAMES)


class _OnDevice:   # a tensor sent to another rank: on the CPU, with the device it goes back to
    def __init__(self, t):
        self.device, self.t = t.device.type, t.cpu()


def _map(v, f):
    if isinstance(v, (list, tuple)):
        return type(v)(_map(x, f) for x in v)
    if isinstance(v, dict):
        return {k: _map(x, f) for k, x in v.items()}
    return f(v)


class H3:
    """The diffusers pipeline. On one Spark the VAEs stay resident and the two large models load when their pipeline
    block runs; on both (WORLD_SIZE 2) everything stays resident."""

    def __init__(self, repo):
        import torch
        from diffusers import ModularPipeline
        from huggingface_hub import hf_hub_download
        from transformers import AutoProcessor
        self.torch = torch
        self.job = {}
        self.step = self.total = 0
        if WORLD > 1:
            import datetime
            import torch.distributed as dist
            self.dist = dist
            torch.cuda.set_device(0)
            dist.init_process_group("nccl", rank=RANK, world_size=WORLD, device_id=torch.device("cuda:0"),
                                    timeout=datetime.timedelta(minutes=20))
            self.ctl = dist.new_group(backend="gloo", timeout=datetime.timedelta(days=365))   # jobs and block results
        self.pipe = ModularPipeline.from_pretrained(repo)
        owner = self

        class Staged(type(self.pipe._blocks)):   # runs the blocks as usual, with memory set up before each one
            def __call__(self, pipeline, state):
                owner.block_s = {}
                for name, block in self.sub_blocks.items():
                    t0 = time.time()
                    who = OWNER.get(name)
                    if who is None or who == RANK:
                        owner.stage(name)
                    if who is None:
                        pipeline, state = block(pipeline, state)
                    else:
                        state = owner._run_on(who, name, block, pipeline, state)
                    owner.torch.cuda.synchronize()
                    owner.block_s[name] = time.time() - t0
                return pipeline, state

        self.pipe._blocks.__class__ = Staged
        self.repo = repo
        models = ("vae", "audio_vae")   # the models load from their folders (load_part); the rest as the pipeline does
        names = {spec.name for spec in self.pipe.blocks.get_workflow("fl2va").expected_components} - set(HEAVY_GB) - set(models) - {"processor"}
        # by repo id + subfolder the processor looks for a file this repo does not have, which offline is an error
        self.pipe.update_components(processor=AutoProcessor.from_pretrained(os.path.dirname(hf_hub_download(repo, "processor/preprocessor_config.json", local_files_only=True))))
        self.pipe.load_components(names=sorted(names), dtype=torch.bfloat16)
        self.base_shift = self.pipe.scheduler.shift   # the checkpoint's own (12)
        if RANK == 0 or PAR_DECODE:
            require_free_gb(14)
            for name in models:
                prefetch(repo, name)
                self.pipe.update_components(**{name: load_part(repo, name, "modular_model_index.json", dtype=torch.bfloat16, device_map="cuda")})
            if RANK > 0:   # only rank 0 encodes keyframes
                self.pipe.vae.encoder = None
                gc.collect()
                torch.cuda.empty_cache()
            if PAR_DECODE:
                self._parallel_decode(self.pipe.vae)
            for comp, meth in (("vae", "decode"), ("audio_vae", "decode"), ("video_processor", "postprocess_video")):
                self._timed(getattr(self.pipe, comp), meth, f"{comp}.{meth}")
            if VAE_FAST:   # the video decoder is a ViT: the same attention backend, its blocks compiled
                if ATTN:
                    self.pipe.vae.set_attention_backend(ATTN)
                if COMPILE:
                    for blk in self.pipe.vae.decoder.transformer_blocks:
                        blk.compile()
        if WORLD > 1:   # the transformer before the text encoder: it is whole (62 GB) until it is split
            self._load("transformer", turbo=True)
            if RANK == OWNER["text_encoder"]:
                self._load("text_encoder")
            dist.barrier(group=self.ctl)

    def _parallel_decode(self, vae):
        """The video decoder decodes independent temporal chunks (cross-faded afterwards): rank r decodes chunks r,
        r + WORLD, ..., the chunks go to every rank, and the decoder's own code puts them together as before."""
        torch, dist, decode = self.torch, self.dist, vae._decode

        def _decode(z):
            size, drop = vae.tokens_chunk_size, vae.config.token_drop   # the chunking of the decoder's _decode
            num_tokens = z.shape[2] + drop
            pad = (-num_tokens) % size
            n = (num_tokens + pad) // size - int(drop > 0)
            zp = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2) if pad > 0 else z
            mine = {i: vae._decode_clip(zp[:, :, i * size: i * size + size + vae.token_overlap]) for i in range(n)
                    if i % WORLD == RANK}
            meta = [None] * WORLD
            dist.all_gather_object(meta, {i: (tuple(c.shape), str(c.dtype)) for i, c in mine.items()}, group=self.ctl)
            clips = []
            for i in range(n):
                src = i % WORLD
                if src == RANK:
                    c = mine[i]
                else:
                    shape, dtype = meta[src][i]
                    c = torch.empty(shape, dtype=getattr(torch, dtype.split(".")[-1]), device="cuda")
                dist.broadcast(c, src=src)
                clips.append(c)
            vae._decode_clip = lambda _z: clips.pop(0)   # the decoder's own loop takes them in order
            try:
                return decode(z)
            finally:
                del vae._decode_clip

        vae._decode = _decode

    def _timed(self, obj, meth, name):   # the decode block's parts in the job's timing line
        f = getattr(obj, meth)

        def timed(*a, **k):
            t0 = time.time()
            r = f(*a, **k)
            self.torch.cuda.synchronize()
            self.block_s[name] = time.time() - t0
            return r
        setattr(obj, meth, timed)

    def _send(self, obj, src):
        box = [obj]
        self.dist.broadcast_object_list(box, src=src, group=self.ctl)
        return box[0]

    def _run_on(self, who, name, block, pipeline, state):
        """A block only rank `who` runs; the values it adds or replaces in the pipeline state (and the generators'
        states) go to the other ranks. The decode's do not: only rank 0 writes the file."""
        torch = self.torch
        if RANK == who:
            before, err = dict(state.values), None
            try:
                pipeline, state = block(pipeline, state)
            except Exception as e:
                err = e
            if name != "decode":
                if err:
                    msg = {"error": f"{type(err).__name__}: {err}"}
                else:
                    msg = {"values": {k: _map(v, lambda x: _OnDevice(x) if isinstance(x, torch.Tensor) else x)
                                      for k, v in state.values.items()
                                      if (k not in before or before[k] is not v) and not isinstance(v, torch.Generator)},
                           "generators": {k: v.get_state() for k, v in state.values.items() if isinstance(v, torch.Generator)},
                           "kwargs": state.kwargs_mapping}
                self._send(msg, who)
            if err:
                raise err
        elif name != "decode":
            msg = self._send(None, who)
            if "error" in msg:
                raise RuntimeError(f"rank {who}, {name}: {msg['error']}")
            for k, v in msg["values"].items():
                state.values[k] = _map(v, lambda x: x.t.to(x.device) if isinstance(x, _OnDevice) else x)
            for k, s in msg["generators"].items():
                state.values[k].set_state(s)
            state.kwargs_mapping = msg["kwargs"]
        return state

    def _drop(self, name):
        if getattr(self.pipe, name, None) is not None:
            self.pipe.update_components(**{name: None})
            gc.collect()
            self.torch.cuda.empty_cache()

    def _load(self, name, turbo=None):
        turbo = bool(self.job.get("turbo")) if turbo is None else turbo
        if getattr(self.pipe, name, None) is None:
            require_free_gb(HEAVY_GB[name])
            t0 = time.time()
            gb, s = prefetch(self.repo, name)
            print(time.strftime("%H:%M:%S"), f"[videogen] {name}: {gb:.0f} GB read in {s:.0f} s", flush=True)
            # the text encoder only up to the layer H3 reads (50 of 64; the pipeline wants one more), no output head
            layers = getattr(self.pipe, "text_encoder_layer", 50) + 1 if name == "text_encoder" else None
            module = load_part(self.repo, name, "modular_model_index.json", text_layers=layers, dtype=self.torch.bfloat16,
                               device_map="cuda")
            if name == "transformer" and turbo:   # into the bf16 weights, before any FP8 or split
                self._turbo(module)
            module._vg_turbo = turbo
            if name == "transformer" and WORLD > 1:
                from accelerate.hooks import remove_hook_from_module
                from diffusers.models._modeling_parallel import TensorParallelConfig
                # loaded straight onto this GPU (device_map="cuda"): accelerate has nothing left to place, and the split
                # refuses a model it still marks as placed by it
                if any(p.device.type != "cuda" for p in module.parameters()):
                    raise RuntimeError("transformer not wholly on the GPU")
                remove_hook_from_module(module, recurse=True)
                module.hf_device_map = None
                module.enable_parallelism(config=TensorParallelConfig(tp_degree=WORLD))
                gc.collect()
                self.torch.cuda.empty_cache()
            if name in FP8:
                from torchao.quantization import Float8WeightOnlyConfig, quantize_
                quantize_(module, Float8WeightOnlyConfig())
                gc.collect()
                self.torch.cuda.empty_cache()
            self.pipe.update_components(**{name: module})
            print(time.strftime("%H:%M:%S"), f"[videogen] {name} loaded in {time.time() - t0:.0f} s"
                  f"{' (turbo LoRA fused)' if name == 'transformer' and module._vg_turbo else ''}{' (FP8)' if name in FP8 else ''}"
                  f"{f' (split over {WORLD} ranks)' if name == 'transformer' and WORLD > 1 else ''}", flush=True)
            if name == "transformer" and COMPILE:
                module.compile_repeated_blocks(fullgraph=False)

    def stage(self, name):
        """Before a pipeline block: the model it needs in memory and the other large one out."""
        j = self.job
        if j.get("cancel") and WORLD == 1:   # on both Sparks the ranks stop together, at a sampling step (_on_step)
            raise Cancelled()
        if name == "text_encoder":
            j["progress"] = 1
            if "transformer" not in FP8 and WORLD == 1:   # a whole bf16 transformer and the text encoder do not fit together
                self._drop("transformer")
            self._load("text_encoder")
        elif name == "denoise":
            j["progress"] = 4
            if "text_encoder" not in FP8 and WORLD == 1:
                self._drop("text_encoder")
            if getattr(self.pipe, "transformer", None) is not None and self.pipe.transformer._vg_turbo != bool(j.get("turbo")):
                self._drop("text_encoder")   # the turbo LoRA is fused in (or not): the other mode needs a fresh transformer,
                self._drop("transformer")    # loaded whole before it is split (the text encoder comes back with the next job)
            self._load("transformer")
            if not getattr(self.pipe.transformer, "_vg_hooked", False):
                if ATTN:
                    self.pipe.transformer.set_attention_backend(ATTN)
                self.pipe.transformer.register_forward_pre_hook(self._on_step, with_kwargs=True)
                self.pipe.transformer._vg_hooked = True
        elif name == "decode":
            j["progress"] = 88

    def _turbo(self, transformer):
        """Fuses the turbo LoRA into a freshly loaded transformer (alpha from the file's metadata)."""
        import safetensors
        import safetensors.torch
        from huggingface_hub import hf_hub_download
        from peft import LoraConfig
        path = hf_hub_download(*TURBO, local_files_only=True)
        with safetensors.safe_open(path, "pt") as f:
            meta = f.metadata() or {}
        sd = safetensors.torch.load_file(path, device="cuda")
        rank = min(min(v.shape) for k, v in sd.items() if ".lora_A." in k)
        targets = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]
        transformer.add_adapter(LoraConfig(r=rank, lora_alpha=int(float(meta.get("alpha", rank))), init_lora_weights=False,
                                           target_modules=targets))
        res = transformer.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys if ".lora_" in k]
        if res.unexpected_keys or missing:
            raise RuntimeError(f"turbo LoRA does not match the transformer: {(res.unexpected_keys + missing)[:2]}")
        transformer.set_adapters("default", weights=1.0)
        transformer.fuse_lora(lora_scale=1.0, safe_fusing=True, adapter_names=["default"])
        transformer.unload_lora()
        del sd

    def _on_step(self, module, args, kwargs):   # one forward pass per sampling step
        j = self.job
        x = kwargs.get("hidden_states", args[0] if args else None)
        if WORLD > 1:   # the ranks agree on stopping, and (first step) on their inputs being the same
            torch = self.torch
            flag = torch.tensor([1.0 if j.get("cancel") else 0.0], device="cuda")
            self.dist.all_reduce(flag, op=self.dist.ReduceOp.MAX)
            if flag.item():
                raise Cancelled()
            if self.step == 0:
                sums = [torch.zeros(1, device="cuda") for _ in range(WORLD)]
                self.dist.all_gather(sums, x.float().sum().reshape(1))
                if len({s.item() for s in sums}) > 1:
                    raise RuntimeError(f"the ranks' transformer inputs differ: {[s.item() for s in sums]}")
        elif j.get("cancel"):
            raise Cancelled()
        now = time.time()
        if self.step == 0:
            print(time.strftime("%H:%M:%S"), f"[videogen] transformer input {tuple(getattr(x, 'shape', ()))}, attention "
                  f"{ATTN or 'native'}", flush=True)
        else:
            self.step_s.append(now - self.t_step)
        if PROFILE and self.step in (1, 2):
            self._profile(start=self.step == 1)
        self.t_step = now
        self.step += 1
        j["progress"] = 5 + int(80 * min(self.step, self.total) / self.total)

    def _profile(self, start):
        if start:
            self.prof = self.torch.profiler.profile(activities=[self.torch.profiler.ProfilerActivity.CUDA])
            self.prof.start()
        else:
            self.torch.cuda.synchronize()
            self.prof.stop()
            print(self.prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70), flush=True)

    def generate(self, j, width, height, frames, seed, steps, path, first=None, last=None):
        from diffusers.utils.export_utils import encode_video
        if WORLD > 1 and RANK == 0:   # the other ranks run the same job (follow)
            self._send({"job": {k: j[k] for k in ("prompt", "turbo")}, "args": (width, height, frames, seed, steps, first, last)}, 0)
        self.job, self.step, self.total = j, 0, steps
        self.pipe.scheduler.set_shift(TURBO_SHIFT if j.get("turbo") else self.base_shift)
        self.step_s, self.t_step = [], 0.0
        extra = {}
        if first is not None:
            extra["image"] = first
        if last is not None:
            extra["last_image"] = last
        res = self.pipe(prompt=j["prompt"], width=width, height=height, num_frames=frames, num_inference_steps=steps + 1,   # grid points: the last is 0
                        generator=self.torch.Generator().manual_seed(seed), output=["videos", "audio", "sampling_rate"],
                        output_type="pt", **extra)   # a tensor on the GPU: PIL frames cost ~15 s per video
        t0 = time.time()
        if RANK == 0:   # frames as PIL would make them: x 255, rounded, 8 bits, (frames, height, width, channels)
            frames = (res["videos"][0] * 255).round().clamp(0, 255).to(self.torch.uint8).permute(0, 2, 3, 1).cpu()
            encode_video(frames, fps=24, output_path=path, audio=res["audio"][0], audio_sample_rate=res["sampling_rate"])
        self.block_s["mp4"] = time.time() - t0
        print(time.strftime("%H:%M:%S"), "[videogen] " + ", ".join(f"{k} {s:.1f} s" for k, s in self.block_s.items()), flush=True)
        if self.step_s:   # the first step's time includes warm-up
            s = self.step_s[1:] or self.step_s
            print(time.strftime("%H:%M:%S"), f"[videogen] {len(self.step_s) + 1} steps, {sum(s) / len(s):.1f} s per step", flush=True)


    def follow(self):
        """A rank other than 0: runs the jobs rank 0 sends, until it fails (then the process ends and rank 0's next
        collective fails too: the router restarts both)."""
        print(time.strftime("%H:%M:%S"), f"[videogen] rank {RANK} of {WORLD} ready", flush=True)
        while True:
            msg = self._send(None, 0)
            w, h, frames, seed, steps, first, last = msg["args"]
            try:
                self.generate(dict(msg["job"]), w, h, frames, seed, steps, None, first, last)
            except Cancelled:
                print(time.strftime("%H:%M:%S"), "[videogen] job cancelled", flush=True)


class Jobs:
    PUBLIC = ("id", "object", "model", "status", "progress", "created_at", "completed_at", "size", "seconds", "seed",
              "steps", "turbo", "error", "generation_s", "image_to_video")

    def __init__(self, generator, data_dir):
        self.generator = generator
        self.dir = os.path.expanduser(data_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.store = JobStore(os.path.join(self.dir, "jobs.json"))
        self.jobs = self.store.jobs
        self.cv = threading.Condition()
        self.order = []
        for jid, j in sorted(self.jobs.items(), key=lambda kv: kv[1].get("created_at", 0)):
            if j["status"] == "in_progress":   # a restart interrupted it
                j["status"], j["error"], j["completed_at"] = "failed", {"message": "interrupted by a restart of the video server"}, int(time.time())
            elif j["status"] == "queued":
                self.order.append(jid)
        self.store.expire(self._remove_files)
        self.store.save()
        threading.Thread(target=self._worker, daemon=True).start()

    def _remove_files(self, j):
        for k in ("file", "first_path", "last_path"):
            if j.get(k) and os.path.exists(j[k]):
                os.remove(j[k])

    def submit(self, req, files):
        prompt = str(req.get("prompt") or "")
        if not prompt:
            raise ValueError("prompt is required")
        first = (files.get("input_reference") or files.get("first_frame") or [None])[0]
        last = (files.get("last_frame") or [None])[0]
        first = decode_image(first) if first is not None else None
        last = decode_image(last) if last is not None else None
        if req.get("size"):
            try:
                w, h = (int(x) for x in str(req["size"]).lower().split("x"))
            except ValueError:
                raise ValueError(f"size must be WIDTHxHEIGHT, got {req['size']}")
            w, h = max(32, w // 32 * 32), max(32, h // 32 * 32)
        elif first or last:
            w, h = size_for_aspect(*image_size(first or last), DEFAULT_AREA)
        else:
            w, h = 1344, 768
        seconds = float(req.get("seconds") or req.get("duration") or 5)
        if not 5 <= seconds <= 15:
            raise ValueError("seconds must be between 5 and 15")
        turbo = str(req.get("turbo", True)).lower() not in ("false", "0", "no")
        steps = int(req.get("steps") or (TURBO_STEPS if turbo else BASE_STEPS))
        if not 2 <= steps <= 200:
            raise ValueError("steps must be between 2 and 200")
        fit = str(req.get("image_fit") or "crop")
        jid = "video_" + uuid.uuid4().hex[:16]
        j = {"id": jid, "object": "video", "model": MODEL, "status": "queued", "progress": 0,
             "created_at": int(time.time()), "prompt": prompt, "size": f"{w}x{h}", "seconds": str(seconds),
             "seed": int(req["seed"]) if req.get("seed") not in (None, "") else random.randrange(1 << 48),
             "steps": steps, "turbo": turbo, "image_to_video": bool(first or last)}
        for key, data in (("first", first), ("last", last)):   # already at the video's size
            if data:
                path = os.path.join(self.dir, f"{jid}_{key}.png")
                with open(path, "wb") as f:
                    f.write(fit_image(data, w, h, fit))
                j[f"{key}_path"] = path
        with self.cv:
            self.jobs[jid] = j
            self.order.append(jid)
            self.cv.notify_all()
        self.store.save()
        return j

    def cancel(self, jid):
        """Stops a job: a queued one never starts, a running one stops at its next sampling step. Returns it or None."""
        with self.cv:
            j = self.jobs.get(jid)
            if not j:
                return None
            if j["status"] == "queued":
                j["status"], j["completed_at"] = "cancelled", int(time.time())
                self.store.save()
                return j
            if j["status"] != "in_progress":
                return j
            j["cancel"] = True
        return j

    def delete(self, jid):
        j = self.jobs.get(jid)
        if not j:
            return False
        self.cancel(jid)
        self._remove_files(j)
        self.jobs.pop(jid, None)
        self.store.save()
        return True

    def public(self, j):
        return {k: j[k] for k in self.PUBLIC if k in j}

    def _worker(self):
        while True:
            with self.cv:
                while not self.order:
                    self.cv.wait()
                jid = self.order.pop(0)
                j = self.jobs.get(jid)
                if not j or j["status"] != "queued":
                    continue
                j["status"] = "in_progress"
            self.store.save()
            t0 = time.time()
            try:
                from PIL import Image
                w, h = (int(x) for x in j["size"].split("x"))
                first = Image.open(j["first_path"]).convert("RGB") if j.get("first_path") else None
                last = Image.open(j["last_path"]).convert("RGB") if j.get("last_path") else None
                path = os.path.join(self.dir, f"{jid}.mp4")
                self.generator.generate(j, w, h, frames_for(float(j["seconds"])), j["seed"], j["steps"], path, first, last)
                j["file"] = path
                j["status"], j["progress"] = "completed", 100
            except Exception as e:
                if j.get("cancel") or isinstance(e, Cancelled):
                    j["status"] = "cancelled"
                else:
                    j["status"], j["error"] = "failed", {"message": str(e)}
                    if WORLD > 1:   # the ranks may now disagree about where they are: start over (the router restarts us)
                        j["completed_at"] = int(time.time())
                        self.store.save()
                        print(time.strftime("%H:%M:%S"), f"[videogen] {jid} failed on two ranks, exiting: {e}", flush=True)
                        os._exit(1)
            j["completed_at"] = int(time.time())
            j["generation_s"] = round(time.time() - t0, 1)
            self.store.save()
            print(time.strftime("%H:%M:%S"), f"[videogen] {jid} {j['status']} in {j['generation_s']} s "
                  f"({j['size']}, {j['seconds']} s, {j['steps']} steps{', turbo' if j.get('turbo') else ''}"
                  f"{', image' if j.get('image_to_video') else ''})", flush=True)


def make_handler(jobs):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _job(self, jid):
            j = jobs.jobs.get(jid)
            if not j:
                self._json(404, {"error": {"message": f"no video {jid}", "type": "not_found"}})
            return j

        def do_GET(self):
            p = urllib.parse.urlparse(self.path).path.rstrip("/")
            if p in ("/health", "/v1/health"):
                return self._json(200, {"ok": True})
            if p == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "kind": "video"}]})
            if p == "/v1/videos":
                return self._json(200, {"object": "list", "data": [jobs.public(j) for j in jobs.jobs.values()]})
            parts = p.split("/")
            if len(parts) >= 4 and parts[1] == "v1" and parts[2] == "videos":
                j = self._job(parts[3])
                if not j:
                    return
                if len(parts) == 5 and parts[4] == "content":
                    if j["status"] != "completed":
                        return self._json(409, {"error": {"message": f"video is {j['status']}", "type": "not_ready"}})
                    with open(j["file"], "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._json(200, jobs.public(j))
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path.rstrip("/")
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            m = re.match(r"^/v1/videos/([^/]+)/cancel$", p)
            if m:
                j = jobs.cancel(m.group(1))
                if not j:
                    return self._json(404, {"error": {"message": f"no video {m.group(1)}", "type": "not_found"}})
                return self._json(200, jobs.public(j))
            if p != "/v1/videos":
                return self._json(404, {"error": {"message": "not found"}})
            try:
                fields, files = parse_body(self.headers, body, ("input_reference", "first_frame", "last_frame"))
                j = jobs.submit(fields, files)
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            self._json(200, jobs.public(j))

        def do_DELETE(self):
            parts = urllib.parse.urlparse(self.path).path.rstrip("/").split("/")
            if len(parts) == 4 and parts[2] == "videos":
                if not jobs.delete(parts[3]):
                    return self._json(404, {"error": {"message": f"no video {parts[3]}", "type": "not_found"}})
                return self._json(200, {"id": parts[3], "object": "video.deleted", "deleted": True})
            self._json(404, {"error": {"message": "not found"}})
    return H


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):   # a client (the router) closing a kept-alive connection: not an error
        import sys
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--data-dir", default="~/media/vgen")
    a = ap.parse_args()
    if RANK > 0:
        H3(a.repo).follow()
        return
    srv = Server((a.host, a.port), make_handler(Jobs(H3(a.repo), a.data_dir)))
    print(f"[videogen] listening on {a.host}:{a.port}, {a.repo}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
