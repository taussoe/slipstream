#!/usr/bin/env python3
"""Video generation server (OpenAI Videos API shape) running MiniMax H3 through its diffusers pipeline.

    POST   /v1/videos                JSON or multipart/form-data:
             model, prompt, seconds (or duration, 5 to 15), size "WxH", seed, image_fit (crop | pad | stretch),
             turbo (default true: 8 steps with the turbo LoRA; false: the full model, 50 steps), steps (model calls)
             input_reference (or first_frame): the first frame, last_frame: the last frame (image-to-video), each a
             multipart file or in JSON a data URL / base64 string; png, jpeg or webp, at most 20 MB. Without "size" an
             image request gets the image's aspect ratio at about 1344x768 pixels.
             references (instead of first / last frame): images, videos and audio clips the video is made from (H3's
             ref2va model), cited in the prompt as <Picture i>, <Video k>, <Audio j>, numbered per kind in the order
             given. JSON: a list of data URLs / base64 strings or objects {"data", "type" (image | video | audio, else
             detected), "audio" (a video's own sound as a reference too: it becomes the next <Audio j>; default false),
             "label" ("Picture 2": on every reference or none; the server orders them to get those labels), "name"};
             multipart: file parts named references in order plus an optional JSON field reference_options (the same
             objects without data). Images at most 20 MB, video and audio 200 MB, 2 to 15 s each. The job lists the
             label each reference got ("references").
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
import base64
import gc
import glob
import importlib.util
import io
import json
import os
import random
import re
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from media_common import (MAX_IMAGE_BYTES, MIN_FREE_GB, FileReader, JobStore, decode_image, fit_image, free_gb,
                          image_size, load_part, parse_body, part_class, prefetch, require_free_gb, size_for_aspect)

REPO = "MiniMaxAI/MiniMax-H3"
MODEL = "MiniMax-H3"
DEFAULT_AREA = 1344 * 768   # pixels of a request without a size: H3's 768 short edge at 16:9
BASE_STEPS = int(os.environ.get("VG_H3_STEPS", 50))   # model calls; the pipeline's own default
# VG_TURBO_FILE / VG_TURBO_STEPS: another of lightx2v's 768p distillations (all trained at video sigma shift 6). The
# 4-step v1.3 measured 121 s instead of 194 s per video on both Sparks, but with diagonal streaks across the subject
TURBO = ("lightx2v/Minimax-h3-Turbo", os.environ.get("VG_TURBO_FILE") or "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors")
# the reference model (ref2va: `transformer_ref`, a second 62 GB transformer) has its own 8-step distillation
TURBO_REF = ("lightx2v/Minimax-h3-Turbo", os.environ.get("VG_TURBO_REF_FILE") or "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors")
TURBO_STEPS, TURBO_SHIFT = int(os.environ.get("VG_TURBO_STEPS") or 8), 6.0   # model calls, video sigma shift (audio: 3)
MAX_FRAMES = 345   # the last 17k + 5 within the pipeline's 15 s
# free memory needed to load each (bf16 size + a margin); one transformer is resident at a time
HEAVY_GB = {"text_encoder": 54, "transformer": 70, "transformer_ref": 70}
# a transformer loaded into its split over both Sparks: measured peak 40 GB on the GPU (half of it, the replicated
# weights, the turbo LoRA, one whole weight at a time), and MIN_FREE_GB left; the file buffers only use what is above
# that (FileReader keep_gb): with keep_gb 46 the leader went down to 8 GB free (2026-11-11)
SPLIT_GB = 40 + MIN_FREE_GB
SPLIT_NEED_GB = SPLIT_GB + 6   # and at least one file's buffer
# on both Sparks the text encoder stays beside the transformer unless less than this is left for the sampling steps:
# they took 13 GB at 72k tokens (1344x768, 8 s, two pictures; 2026-11-11), about in proportion to the tokens, so a
# 15 s clip needs about twice that. There the text encoder leaves (it reloads in ~30 s), and 62 GB stayed free
RUN_FREE_GB = float(os.environ.get("VG_RUN_FREE_GB") or 32)
TE_RUN_GB = 16   # the text encoder's own working memory while it encodes (the caching allocator keeps it after)
TRANSFORMERS = ("transformer", "transformer_ref")
MAX_MEDIA_BYTES = 200 << 20   # a reference video or audio file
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
# Both Sparks (videoctl.sh start-tp): WORLD_SIZE=2 processes, rank 0 on the follower with the HTTP API, the VAEs and the decode,
# rank 1 on the leader with the text encoder; the transformer is split between them (tensor parallel, NCCL over the direct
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


# ---- references (ref2va): images, videos and audio clips the video is made from, cited in the prompt as <Picture i>,
# <Video k> and <Audio j>. H3 numbers them per kind in the order it reads them; a video with its soundtrack on is also
# the next <Audio j>, numbered before its <Video k>. Limits (the model card): 9 images, 3 videos, 3 audio clips, 12 in
# all; a video or audio clip 2 to 15 s (cut to the generated length), each kind 15 s in total; audio needs a picture or
# a video beside it.
REF_LIMITS = {"image": 9, "video": 3, "audio": 3}
LABEL_KIND = {"Picture": "image", "Video": "video", "Audio": "audio"}


def _media_info(data):
    """(kind, seconds) of a reference file: image, video or audio, probed with PyAV (seconds None for an image)."""
    import av
    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        return "image", None
    try:
        with av.open(io.BytesIO(data)) as c:
            v = next((s for s in c.streams.video if not s.disposition & av.stream.Disposition.attached_pic), None)   # cover art is not a video
            s = v or (c.streams.audio[0] if c.streams.audio else None)
            if s is None:
                raise ValueError
            seconds = float(s.duration * s.time_base) if s.duration else (c.duration or 0) / av.time_base
            return ("video" if v else "audio"), seconds
    except Exception:
        raise ValueError("a reference is not an image (png, jpeg, webp), a video or an audio file that can be decoded")


def reference_items(req, files):
    """The references of a request as [{data, type?, label?, audio?, name?}], in the order sent. JSON: "references", a
    list of data URLs / base64 strings or of objects {"data": ..., "type", "label", "audio", "name"}. Multipart: file
    parts named references (or references[]) in order, and optionally a field reference_options: a JSON list of the same
    objects without data, one per file."""
    raw = files.get("references") or []
    opts = req.get("reference_options") or []
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except ValueError:
            raise ValueError("reference_options must be a JSON list")
    out = []
    for i, v in enumerate(raw):
        it = dict(opts[i]) if i < len(opts) and isinstance(opts[i], dict) else {}
        if isinstance(v, dict):
            it.update({k: x for k, x in v.items() if k not in ("data", "url", "image_url", "b64_json")})
            v = v.get("data") or v.get("url") or v.get("b64_json") or v.get("image_url") or ""
            if isinstance(v, dict):
                v = v.get("url", "")
        if isinstance(v, (bytes, bytearray)):
            data = bytes(v)
        else:
            v = str(v)
            if v.startswith(("http://", "https://")):
                raise ValueError("reference URLs are not fetched: send the file itself (multipart file, data URL or base64)")
            if len(v) > MAX_MEDIA_BYTES * 4 // 3 + 1024:
                raise ValueError(f"reference {i + 1} is larger than {MAX_MEDIA_BYTES >> 20} MB")
            try:
                data = base64.b64decode(v.split(",", 1)[1] if v.startswith("data:") else v, validate=False)
            except ValueError:
                raise ValueError(f"reference {i + 1} is not valid base64")
        if not data:
            raise ValueError(f"reference {i + 1} is empty")
        it["data"] = data
        out.append(it)
    return out


def parse_references(items, prompt, seconds):
    """The references of a request in the order H3 reads them, with their labels. items: [{data, type?, label?, audio?,
    name?}] in the order given. Without labels that order is kept; with a label on every item ("Picture 2", "<Video 1>")
    they are put in an order that gives exactly those labels. Raises ValueError with what is wrong."""
    refs = []
    for i, it in enumerate(items):
        data = it["data"]
        kind, secs = _media_info(data)
        want = (it.get("type") or "").lower() or kind
        if want != kind:
            raise ValueError(f"reference {i + 1} is {'an' if kind[0] in 'ai' else 'a'} {kind}, not {want}")
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_MEDIA_BYTES
        if len(data) > limit:
            raise ValueError(f"reference {i + 1} is larger than {limit >> 20} MB")
        if kind == "image":
            image_size(data)   # readable
        elif secs < 2:
            raise ValueError(f"reference {i + 1} ({kind}) is {secs:.1f} s: H3 takes clips of 2 to 15 s")
        audio = kind == "audio" or (kind == "video" and str(it.get("audio", False)).lower() in ("1", "true", "yes"))
        label = it.get("label")
        if label:
            m = re.fullmatch(r"<?\s*(Picture|Video|Audio)\s+(\d+)\s*>?", str(label).strip(), re.I)
            if not m:
                raise ValueError(f"reference {i + 1}: label {label!r} is not like <Picture 1>, <Video 1> or <Audio 1>")
            lk, n = m.group(1).capitalize(), int(m.group(2))
            if LABEL_KIND[lk] != kind and not (lk == "Audio" and kind == "video" and audio):
                raise ValueError(f"reference {i + 1} is {'an' if kind[0] in 'ai' else 'a'} {kind}: it cannot be <{lk} {n}>")
            label = (lk, n)
        refs.append({"kind": kind, "seconds": secs, "audio": audio, "data": data, "name": str(it.get("name") or ""),
                     "want": label})
    if any(r["want"] for r in refs) and not all(r["want"] for r in refs):
        raise ValueError("give a label to every reference or to none (then they are numbered in the order given)")
    if all(r["want"] for r in refs):
        refs = _order_for_labels(refs)
    counts = {"image": 0, "video": 0, "audio": 0}
    for r in refs:   # H3's own numbering (diffusers' ref2va text encoder): an audio-bearing reference first takes <Audio j>
        if r["audio"]:
            counts["audio"] += 1
            r["audio_label"] = f"<Audio {counts['audio']}>"
        if r["kind"] != "audio":
            counts[r["kind"]] += 1
            r["label"] = f"<{'Picture' if r['kind'] == 'image' else 'Video'} {counts[r['kind']]}>"
        else:
            r["label"] = r.pop("audio_label")
        if r["want"]:
            lk, n = r["want"]
            if f"<{lk} {n}>" not in (r["label"], r.get("audio_label")):
                raise ValueError(f"the labels cannot all be had: {r['name'] or r['kind']} would be {r['label']}, not <{lk} {n}>")
        del r["want"]
    if not refs:
        raise ValueError("references is empty")
    for kind, limit in REF_LIMITS.items():
        n = sum(r["kind"] == kind for r in refs)
        if n > limit:
            raise ValueError(f"at most {limit} {kind} references, got {n}")
    if len(refs) > 12:
        raise ValueError(f"at most 12 references in all, got {len(refs)}")
    if all(r["kind"] == "audio" for r in refs):
        raise ValueError("an audio reference needs an image or a video reference beside it")
    for kind in ("video", "audio"):
        total = sum(min(r["seconds"], seconds) for r in refs if r["kind"] == kind)
        if total > 15.05:
            raise ValueError(f"the {kind} references are {total:.1f} s together (as used, cut to {seconds:g} s each): at most 15 s")
    have = {r["label"] for r in refs} | {r["audio_label"] for r in refs if r.get("audio_label")}
    cited = {f"<{m.group(1).capitalize()} {int(m.group(2))}>" for m in re.finditer(r"<\s*(Picture|Video|Audio)\s+(\d+)\s*>", prompt, re.I)}
    if cited - have:
        raise ValueError(f"the prompt cites {', '.join(sorted(cited - have))}, but the references are {', '.join(sorted(have))}")
    return refs


def _order_for_labels(refs):
    """An order of refs (each with want = (kind label, n)) in which H3's numbering gives every one its label: take, each
    time, the first remaining reference whose label is next in its kind."""
    out, rest, nxt = [], list(refs), {"Picture": 1, "Video": 1, "Audio": 1}
    while rest:
        for r in rest:
            lk, n = r["want"]
            if r["kind"] == "video" and r["audio"]:   # takes the next <Audio j> and the next <Video k> together
                ok = n == nxt[lk] and (lk == "Audio" or not any(o["want"] == ("Audio", nxt["Audio"]) for o in rest if o is not r))
            else:
                ok = n == nxt[lk]
            if ok:
                break
        else:
            pending = ", ".join(f"<{r['want'][0]} {r['want'][1]}>" for r in rest)
            raise ValueError(f"the labels cannot all be had (numbered from 1 per kind, no gaps): {pending}")
        rest.remove(r)
        out.append(r)
        if r["kind"] == "video" and r["audio"]:
            nxt["Video"] += 1
            nxt["Audio"] += 1
        else:
            nxt[r["want"][0]] += 1
    return out


def _decode_audio(path, rate):
    """(channels, samples) float32 at `rate` Hz of a file's first audio stream (PyAV resamples: no torchaudio here)."""
    import av
    import numpy as np
    import torch
    with av.open(path) as c:
        s = c.streams.audio[0]
        rs = av.audio.resampler.AudioResampler(format="fltp", layout=s.layout, rate=rate)
        chunks = [f.to_ndarray() for fr in c.decode(s) for f in rs.resample(fr)] + [f.to_ndarray() for f in rs.resample(None)]
    return torch.from_numpy(np.concatenate(chunks, axis=-1)).to(torch.float32)


def build_references(refs, rate):
    """diffusers' reference objects from refs [{kind, audio, data}] (every rank builds its own from the file bytes)."""
    import tempfile
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3AudioReference, MiniMaxH3ImageReference, MiniMaxH3VideoReference
    from PIL import Image
    out = []
    for r in refs:
        if r["kind"] == "image":
            out.append(MiniMaxH3ImageReference(image=Image.open(io.BytesIO(r["data"])).convert("RGB")))
            continue
        with tempfile.NamedTemporaryFile(suffix=".media") as f:
            f.write(r["data"])
            f.flush()
            if r["kind"] == "audio":
                out.append(MiniMaxH3AudioReference(audio=_decode_audio(f.name, rate), sample_rate=rate))
            else:
                v = MiniMaxH3VideoReference.from_file(f.name)
                v.audio, v.sample_rate = (_decode_audio(f.name, rate), rate) if r["audio"] and v.audio is not None else (None, None)
                out.append(v)
    return out


class _OnDevice:   # a tensor sent to another rank: on the CPU, with the device it goes back to
    def __init__(self, t):
        self.device, self.t = t.device.type, t.cpu()


def _map(v, f):
    if isinstance(v, (list, tuple)):
        return type(v)(_map(x, f) for x in v)
    if isinstance(v, dict):
        return {k: _map(x, f) for k, x in v.items()}
    return f(v)


def _tp_shard_file(shard_file, model, model_state_dict, tp_shard_specs, tp_config, dtype=None, keep_in_fp32_modules=None,
                   unexpected_keys=None, ignore_mismatched_sizes=False, lora=None, reader=None):
    """diffusers' _load_shard_file_tp (from_pretrained with a tensor-parallel config: each rank keeps only its slice of
    every split weight), with two changes. The file is read whole, a few ahead (reader, a media_common.FileReader):
    diffusers slices it through mmap, page by page at ~150 MB/s on a Spark. And the turbo LoRA (lora: weight name -> (A, B, scale), popped as fused) goes into a
    weight before it is cut, the way PEFT's merge does it after add_adapter: W += (B @ A) * alpha / r in bf16 on the
    GPU, so every slice is the one the split of the fused whole gave."""
    import torch
    from accelerate.utils import set_module_tensor_to_device
    from diffusers.hooks.tensor_parallel import _local_shard
    from torch.distributed.tensor import DTensor, Replicate, Shard
    mesh, device = tp_config._mesh, tp_config._device
    sd = reader.get(shard_file)
    for key in list(sd):
        t = sd.pop(key)
        if key not in model_state_dict:
            unexpected_keys.append(key)
            continue
        if tuple(t.shape) != tuple(model_state_dict[key].shape):
            raise ValueError(f"{key} has shape {tuple(t.shape)} in the checkpoint, {tuple(model_state_dict[key].shape)} in the model")
        fuse = (lora or {}).pop(key, None)
        if fuse is not None:
            a, b, scale = fuse
            t = t.to(device)
            t += ((b @ a) * scale).to(t.dtype)
            if not torch.isfinite(t).all():
                raise ValueError(f"the turbo LoRA makes {key} non-finite")
        spec = tp_shard_specs.get(key)
        param = t if spec is None or spec.dim is None else _local_shard(t, spec.dim, spec.block_sizes, mesh)
        del t
        if dtype is not None and torch.is_floating_point(param):   # as diffusers casts: some modules stay float32
            fp32 = keep_in_fp32_modules is not None and any(m in key.split(".") for m in keep_in_fp32_modules)
            param = param.to(torch.float32 if fp32 else dtype)
        if spec is None:
            set_module_tensor_to_device(model, key, device, value=param, dtype=param.dtype)
            continue
        path, _, param_name = key.rpartition(".")
        module = model.get_submodule(path)
        placement = Replicate() if spec.dim is None else Shard(spec.dim)   # a rowwise bias is added after the all-reduce
        module.register_parameter(param_name, torch.nn.Parameter(
            DTensor.from_local(param.to(device), mesh, [placement], run_check=False),
            requires_grad=getattr(module, param_name).requires_grad))
    torch.cuda.synchronize()   # every tensor copied out of the reader's buffer before it is read into again
    reader.release(shard_file)
    return None, None, [], []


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
        self.with_refs = False   # the job has references (ref2va)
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
        if WORLD > 1:   # the transformer loads with the first job: then it is the one the job needs (ref2va or not)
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

    def _free(self):
        """This node's free memory once the caching allocator has given back what it only holds (the text encoder's
        working memory looked used: 46 GB free instead of 62)."""
        gc.collect()
        self.torch.cuda.empty_cache()
        return free_gb()

    def _drop(self, name):
        if getattr(self.pipe, name, None) is not None:
            self.pipe.update_components(**{name: None})
            gc.collect()
            self.torch.cuda.empty_cache()

    def _load(self, name, turbo=None):
        turbo = bool(self.job.get("turbo")) if turbo is None else turbo
        if getattr(self.pipe, name, None) is None:
            split = name in TRANSFORMERS and WORLD > 1
            require_free_gb(SPLIT_NEED_GB if split else HEAVY_GB[name])
            t0 = time.time()
            gb, s = prefetch(self.repo, name)
            print(time.strftime("%H:%M:%S"), f"[videogen] {name}: {gb:.0f} GB read in {s:.0f} s", flush=True)
            if split:   # straight into its split, the turbo LoRA fused on the way
                module = self._load_split(name, turbo)
            else:
                # the text encoder only up to the layer H3 reads (50 of 64; the pipeline wants one more), no output head
                layers = getattr(self.pipe, "text_encoder_layer", 50) + 1 if name == "text_encoder" else None
                module = load_part(self.repo, name, "modular_model_index.json", text_layers=layers, dtype=self.torch.bfloat16,
                                   device_map="cuda")
                if name in TRANSFORMERS and turbo:   # into the bf16 weights, before any FP8
                    self._turbo(module, TURBO_REF if name == "transformer_ref" else TURBO)
            module._vg_turbo = turbo
            if name in FP8:
                from torchao.quantization import Float8WeightOnlyConfig, quantize_
                quantize_(module, Float8WeightOnlyConfig())
                gc.collect()
                self.torch.cuda.empty_cache()
            self.pipe.update_components(**{name: module})
            print(time.strftime("%H:%M:%S"), f"[videogen] {name} loaded in {time.time() - t0:.0f} s"
                  f"{' (turbo LoRA fused)' if name in TRANSFORMERS and module._vg_turbo else ''}{' (FP8)' if name in FP8 else ''}"
                  f"{f' (split over {WORLD} ranks)' if name in TRANSFORMERS and WORLD > 1 else ''}", flush=True)
            if name in TRANSFORMERS and COMPILE:
                module.compile_repeated_blocks(fullgraph=False)

    def stage(self, name):
        """Before a pipeline block: the model it needs in memory and the other large one out."""
        j = self.job
        if j.get("cancel") and WORLD == 1:   # on both Sparks the ranks stop together, at a sampling step (_on_step)
            raise Cancelled()
        if name == "text_encoder":
            j["progress"] = 1
            if WORLD == 1:   # a whole bf16 transformer and the text encoder do not fit together
                for t in TRANSFORMERS:
                    if t not in FP8:
                        self._drop(t)
            elif getattr(self.pipe, "text_encoder", None) is None and self._free() < HEAVY_GB["text_encoder"] + TE_RUN_GB + 8:
                for t in TRANSFORMERS:   # this rank's half goes; at the denoise block every rank reloads it (stage)
                    self._drop(t)
            self._load("text_encoder")
        elif name == "denoise":
            j["progress"] = 4
            if "text_encoder" not in FP8 and WORLD == 1:
                self._drop("text_encoder")
            need = "transformer_ref" if self.with_refs else "transformer"   # ref2va has a transformer of its own
            have = {t: getattr(self.pipe, t, None) for t in TRANSFORMERS}
            wrong = any(m is not None and (t != need or m._vg_turbo != bool(j.get("turbo"))) for t, m in have.items())
            if WORLD > 1:   # a split transformer loads on every rank together: reload it if any rank lacks it
                torch = self.torch
                flag = torch.tensor([1.0 if wrong or have[need] is None else 0.0], device="cuda")
                self.dist.all_reduce(flag, op=self.dist.ReduceOp.MAX)
                wrong = wrong or (bool(flag.item()) and have[need] is not None)
            if wrong:
                # the other transformer, or the turbo LoRA fused in (or not). On one Spark the one needed is loaded
                # whole, so nothing else large stays (the text encoder comes back with the next job); on both it loads
                # into its split, half the size, beside the text encoder if there is room
                if WORLD == 1:
                    self._drop("text_encoder")
                for t in TRANSFORMERS:
                    self._drop(t)
            if WORLD > 1:
                # the text encoder stays only if it could stay for the steps too (RUN_FREE_GB beside a resident half,
                # ~40 GB): kept through a load it only slowed it (one file ahead: 76 s instead of 30) and left after
                if getattr(self.pipe, need, None) is None and self._free() < max(SPLIT_NEED_GB, 40 + RUN_FREE_GB):
                    self._drop("text_encoder")
                self._load(need)
                if getattr(self.pipe, "text_encoder", None) is not None and self._free() < RUN_FREE_GB:
                    print(time.strftime("%H:%M:%S"), f"[videogen] {self._free():.0f} GB free: the text encoder leaves "
                          f"for this job's steps", flush=True)
                    self._drop("text_encoder")
            else:
                self._load(need)
            module = getattr(self.pipe, need)
            if not getattr(module, "_vg_hooked", False):
                if ATTN:
                    module.set_attention_backend(ATTN)
                module.register_forward_pre_hook(self._on_step, with_kwargs=True)
                module._vg_hooked = True
        elif name == "decode":
            j["progress"] = 88

    def _load_split(self, name, turbo):
        """A transformer straight into its tensor-parallel split (_tp_shard_file): a rank never holds the whole 62 GB,
        so the text encoder stays beside it and the other transformer can be swapped in without it leaving. Loading it
        whole and splitting it after (enable_parallelism) took 97 s, and the text encoder had to go for every swap."""
        import functools

        import diffusers.models.modeling_utils as modeling_utils
        from diffusers.models._modeling_parallel import TensorParallelConfig
        torch = self.torch
        t0 = time.time()
        lora = self._lora_parts(TURBO_REF if name == "transformer_ref" else TURBO) if turbo else {}
        path, _, model_cls = part_class(self.repo, name, "modular_model_index.json")
        # the buffers leave room for this rank's half and a margin (SPLIT_GB is what the load needs on top of them)
        reader = FileReader(sorted(glob.glob(os.path.join(path, "*.safetensors"))), keep_gb=SPLIT_GB)
        load_tp = modeling_utils._load_shard_file_tp   # read by from_pretrained at call time
        modeling_utils._load_shard_file_tp = functools.partial(_tp_shard_file, lora=lora, reader=reader)
        try:
            module = model_cls.from_pretrained(path, dtype=torch.bfloat16, parallel_config=TensorParallelConfig(tp_degree=WORLD))
        finally:
            modeling_utils._load_shard_file_tp = load_tp
            reader.close()
        if lora:
            raise RuntimeError(f"turbo LoRA does not match the transformer: {sorted(lora)[:2]}")
        print(time.strftime("%H:%M:%S"), f"[media] {self.repo} {name} loaded in {time.time() - t0:.0f} s "
              f"({reader.ahead} files read ahead)", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return module.eval()

    def _lora_parts(self, turbo):
        """A turbo LoRA (repo, file) as {weight name: (A, B, alpha / r)} on the GPU, for _tp_shard_file to fuse."""
        import safetensors
        import safetensors.torch
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(*turbo, local_files_only=True)
        with safetensors.safe_open(path, "pt") as f:
            meta = f.metadata() or {}
        sd = safetensors.torch.load_file(path, device="cuda")
        rank = min(min(v.shape) for k, v in sd.items() if ".lora_A." in k)   # as _turbo's LoraConfig(r=...)
        scale = int(float(meta.get("alpha", rank))) / rank
        parts = {}
        for k in sd:
            if ".lora_A." in k:
                base = k.split(".lora_A.")[0]
                parts[base + ".weight"] = (sd[k], sd[k.replace(".lora_A.", ".lora_B.")], scale)
        if len(parts) * 2 != len(sd):
            raise RuntimeError(f"turbo LoRA {turbo[1]}: names other than lora_A / lora_B pairs")
        return parts

    def _turbo(self, transformer, turbo):
        """Fuses a turbo LoRA (repo, file) into a freshly loaded transformer (alpha from the file's metadata)."""
        import safetensors
        import safetensors.torch
        from huggingface_hub import hf_hub_download
        from peft import LoraConfig
        path = hf_hub_download(*turbo, local_files_only=True)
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

    def generate(self, j, width, height, frames, seed, steps, path, first=None, last=None, refs=None):
        """refs: the references [{kind, audio, data (the file's bytes)}] in H3's order (then no first / last frame)."""
        from diffusers.utils.export_utils import encode_video
        if WORLD > 1 and RANK == 0:   # the other ranks run the same job (follow); references go as their files' bytes
            self._send({"job": {k: j[k] for k in ("prompt", "turbo")}, "args": (width, height, frames, seed, steps, first, last),
                        "refs": refs}, 0)
        self.with_refs = bool(refs)
        self.job, self.step, self.total = j, 0, steps
        self.pipe.scheduler.set_shift(TURBO_SHIFT if j.get("turbo") else self.base_shift)
        self.step_s, self.t_step = [], 0.0
        extra = {}
        if first is not None:
            extra["image"] = first
        if last is not None:
            extra["last_image"] = last
        if refs:
            extra["references"] = build_references(refs, self.pipe.audio_sampling_rate)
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
                self.generate(dict(msg["job"]), w, h, frames, seed, steps, None, first, last, msg.get("refs"))
            except Cancelled:
                print(time.strftime("%H:%M:%S"), "[videogen] job cancelled", flush=True)


class Jobs:
    PUBLIC = ("id", "object", "model", "status", "progress", "created_at", "completed_at", "size", "seconds", "seed",
              "steps", "turbo", "error", "generation_s", "image_to_video", "references")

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
        for path in [j.get(k) for k in ("file", "first_path", "last_path")] + j.get("ref_paths", []):
            if path and os.path.exists(path):
                os.remove(path)

    def submit(self, req, files):
        prompt = str(req.get("prompt") or "")
        if not prompt:
            raise ValueError("prompt is required")
        first = (files.get("input_reference") or files.get("first_frame") or [None])[0]
        last = (files.get("last_frame") or [None])[0]
        first = decode_image(first) if first is not None else None
        last = decode_image(last) if last is not None else None
        items = reference_items(req, files)
        if items and (first or last):
            raise ValueError("references and a first / last frame cannot be combined: cite a <Picture i> in the prompt as "
                             "the first or last frame instead")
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
        refs = parse_references(items, prompt, seconds) if items else []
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
        if refs:   # the files as sent, in H3's order; the public part says which label each one has
            j["references"], j["ref_paths"], j["ref_audio"] = [], [], []
            for i, r in enumerate(refs):
                path = os.path.join(self.dir, f"{jid}_ref{i}.{r['kind']}")
                with open(path, "wb") as f:
                    f.write(r["data"])
                j["ref_paths"].append(path)
                j["ref_audio"].append(r["audio"])
                pub = {"type": r["kind"], "label": r["label"]}
                if r.get("audio_label"):
                    pub["audio_label"] = r["audio_label"]
                if r["kind"] != "image":
                    pub["seconds"] = round(r["seconds"], 2)
                if r["name"]:
                    pub["name"] = r["name"]
                j["references"].append(pub)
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
                refs = []
                for r, rp, audio in zip(j.get("references", []), j.get("ref_paths", []), j.get("ref_audio", [])):
                    with open(rp, "rb") as f:
                        refs.append({"kind": r["type"], "audio": audio, "data": f.read()})
                path = os.path.join(self.dir, f"{jid}.mp4")
                self.generator.generate(j, w, h, frames_for(float(j["seconds"])), j["seed"], j["steps"], path, first, last, refs)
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
                  f"{', image' if j.get('image_to_video') else ''}"
                  f"{', references ' + ' '.join(r['label'] for r in j['references']) if j.get('references') else ''})", flush=True)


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
                fields, files = parse_body(self.headers, body, ("input_reference", "first_frame", "last_frame", "references"))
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
