"""slipstream OpenAI-compatible HTTP server (single request at a time, streaming SSE).

    python vserve.py --weights ~/vmodels/qwen38fn --snapshot <HF snapshot dir> [--port 8080]

Endpoints: GET /v1/models, POST /v1/completions, POST /v1/chat/completions (stream or not).
Request fields honoured: max_tokens / max_completion_tokens (absent: up to the context), temperature, top_k, top_p (absent:
the model's generation_config), seed (absent: a random one, as OpenAI),
media (completions: the rendered prompt's images / videos as content parts, in order), snap (completions: true = the
prefix-cache snapshot point of a rendered chat prompt, as chat requests get it),
presence_penalty, frequency_penalty, repetition_penalty, stop (strings; the reply ends before the first one),
ignore_eos, chat_template_kwargs.enable_thinking, reasoning_effort (to the chat template as its
chat_template_kwargs entry, unless that is set: GLM-5.3 reads low / high, anything else is its default max),
"draft" (false = serial decoding, no speculation),
stream_options.include_usage, tools (rendered by the chat template; the model's tool calls come back as OpenAI
tool_calls, see toolcalls.py), response_format json_object / json_schema (best effort: the JSON value is extracted
from the reply; no constrained decoding). Chat replies put the reasoning in reasoning_content (--no-split-reasoning: off).
Images and videos (content parts image_url / image, video_url / video: data URLs, base64 or http(s) URLs) when the engine has a vision tower
(VE_VISION): preprocessed as the checkpoint's processor (engine/ref/glm5_vision.py, qwen_vision.py), encoded by the
engine and cached by content hash; each image's single template token becomes its tokens, whose embeddings the engine
takes from the vision tower. GLM-5.3: the rows get ids derived from the hash (the prefix cache tells images apart).
Qwen3.8: the rows keep the placeholder token (its PLE reads it) and the hash-derived ids go in the prefix-cache key;
each image / video frame pair is a merged-patch grid for the 3D rope positions (MRoPE).
The hot loop (prefill, speculation, sampling) runs inside libslipstream.so; Python only tokenizes, renders
the chat template, and streams text.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import glob
import json
import os
import queue
import re
import secrets
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

import toolcalls
import version as ss_version

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "ref"))

HERE = os.path.dirname(os.path.abspath(__file__))
# KV / indexer cache capacity (engine max_pos): what the loaded model reports (ve_max_pos: Qwen sizes its window at load),
# else VE_MAX_POS (GLM-5.3-Flash)
MAX_CONTEXT = int(os.environ.get("VE_MAX_POS", "32768"))
# VE_DUMP_PROMPTS=<dir>: write each request's rendered prompt there (mode 0600; diagnosing prefix-cache misses only)
# VE_SNAP_MIN=<tokens>: chat prompts from this long get a prefix-cache snapshot point (Tok.snap_at); 0: off. Default
# 8192: where a retry's re-prefill costs seconds (agent clients retry after cutting a long reasoning off).
# Measured (GLM-5.3, 2026-10-10): one more prefill step, +35 ms (1-4k prompts) / +50-75 ms (12-14k) to the first token,
# and the generation prompt's 2 tokens and the first token's logits computed by a decode step (greedy replies diverge
# after 16-177 tokens vs. off, which is bit-identical run to run); a retry of a 12-14k prompt then saves 7-8 s
SNAP_MIN = int(os.environ.get("VE_SNAP_MIN", "8192"))
DUMP_DIR = os.environ.get("VE_DUMP_PROMPTS") or None
SHUTDOWN = threading.Event()   # SIGTERM received: requests end, the engine closes
# VE_KEEPALIVE_S: a stream that has written nothing for this long while the engine is still producing (a tool call held
# back until the reply ends, JSON mode, a stop string's hold, the prompt's chunks) gets a chunk with an empty delta.
# Agent clients cut a silent stream as stalled (often 90 s after the first token), and OpenAI's SDK drops SSE comments,
# so the keep-alive is a data chunk. Sent from the engine's callback: it shows progress, never hides a hung engine.
# 2 s: while another request's prompt prefills, callbacks come once per prompt chunk (~5 s on GLM-5.3 at 54k tokens),
# and the gap is up to this plus that (measured 9.7 s with 5)
KEEPALIVE_S = float(os.environ.get("VE_KEEPALIVE_S", "2"))
if DUMP_DIR:
    os.makedirs(DUMP_DIR, mode=0o700, exist_ok=True)
CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p)
LPCB = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p)


class Engine:
    def __init__(self, lib, weights, arena_gb):
        self.lib = ctypes.CDLL(lib)
        self.lib.ve_open.restype = ctypes.c_void_p
        self.lib.ve_open.argtypes = [ctypes.c_char_p, ctypes.c_double]
        self.lib.ve_generate_ex.restype = ctypes.c_int
        self.lib.ve_generate_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                            ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong, ctypes.c_int,
                                            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, CB, ctypes.c_void_p,
                                            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                                            ctypes.c_int]
        self.lib.ve_generate_ex2.restype = ctypes.c_int
        self.lib.ve_generate_ex2.argtypes = self.lib.ve_generate_ex.argtypes + [ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                                                                ctypes.c_int, LPCB]
        self.lib.ve_generate_ex3.restype = ctypes.c_int
        self.lib.ve_generate_ex3.argtypes = self.lib.ve_generate_ex2.argtypes + [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.POINTER(ctypes.c_uint16))]
        self.lib.ve_generate_ex4.restype = ctypes.c_int
        self.lib.ve_generate_ex4.argtypes = self.lib.ve_generate_ex3.argtypes + [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.ve_generate_ex5.restype = ctypes.c_int
        self.lib.ve_generate_ex5.argtypes = self.lib.ve_generate_ex4.argtypes + [ctypes.c_int]
        self._has_ex6 = hasattr(self.lib, "ve_generate_ex6")
        if self._has_ex6:
            self.lib.ve_generate_ex6.restype = ctypes.c_int
            self.lib.ve_generate_ex6.argtypes = self.lib.ve_generate_ex5.argtypes + [ctypes.c_float]
        self._has_ex7 = hasattr(self.lib, "ve_generate_ex7")
        if self._has_ex7:
            self.lib.ve_generate_ex7.restype = ctypes.c_int
            self.lib.ve_generate_ex7.argtypes = self.lib.ve_generate_ex6.argtypes + [ctypes.c_float]
        if hasattr(self.lib, "ve_has_steer"):
            self.lib.ve_has_steer.restype = ctypes.c_int
            self.lib.ve_has_steer.argtypes = [ctypes.c_void_p]
        if hasattr(self.lib, "ve_load_steer"):
            self.lib.ve_load_steer.restype = ctypes.c_int
            self.lib.ve_load_steer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        if hasattr(self.lib, "ve_extract_hidden"):
            self.lib.ve_extract_hidden.restype = ctypes.c_int
            self.lib.ve_extract_hidden.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
                                                   ctypes.POINTER(ctypes.c_int)]
        self._has_telemetry = hasattr(self.lib, "ve_telemetry")
        if self._has_telemetry:
            self.lib.ve_telemetry.restype = ctypes.c_int
            self.lib.ve_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        self.lib.ve_vision_info.restype = ctypes.c_int
        self.lib.ve_vision_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.lib.ve_vision_encode.restype = ctypes.c_int
        self.lib.ve_vision_encode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int, ctypes.POINTER(ctypes.c_uint16)]
        self.lib.ve_set_tokenizer.restype = ctypes.c_int
        self.lib.ve_set_tokenizer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.h = self.lib.ve_open(weights.encode(), arena_gb)
        assert self.h, "ve_open failed"
        self.lib.ve_close.argtypes = [ctypes.c_void_p]
        dim = ctypes.c_int(0)
        self.vision_max = self.lib.ve_vision_info(self.h, ctypes.byref(dim))   # 0: no vision tower
        self.vision_dim = dim.value
        self.max_pos = 0   # the model's context window (0: not reported, or an older libslipstream.so)
        if hasattr(self.lib, "ve_max_pos"):
            self.lib.ve_max_pos.restype = ctypes.c_int
            self.lib.ve_max_pos.argtypes = [ctypes.c_void_p]
            self.max_pos = self.lib.ve_max_pos(self.h)
        self.vcache, self.vcache_bytes, self.vlock = {}, 0, threading.Lock()
        self.vcache_max = int(float(os.environ.get("VE_VISION_CACHE_GB", "1")) * 1e9)
        self.lock = threading.Lock()
        self.steer_lock = threading.Lock()
        self.steer_path = os.path.expanduser(os.environ.get("VE_STEER", "")) if os.environ.get("VE_STEER") else ""
        self._steer_mtime = os.path.getmtime(self.steer_path) if self.steer_path and os.path.exists(self.steer_path) else 0.0
        self.grammar = False

    def has_steer(self):
        return hasattr(self.lib, "ve_has_steer") and self.lib.ve_has_steer(self.h) != 0

    def telemetry(self):
        """Live engine decode bandwidth & DGX Spark slow-state telemetry."""
        if not self._has_telemetry or not self.h:
            return {}
        buf = (ctypes.c_double * 12)()
        n = self.lib.ve_telemetry(self.h, buf, 12)
        if n <= 0:
            return {}
        keys = ["best_r1_ms", "last_step_ms", "last_step_r", "ema_r1_ms", "slow_state", "slow_episodes",
                "slow_steps", "total_decode_steps", "keepalive_pulses", "decode_bytes", "eff_gb_s", "peak_gb_s"]
        out = {keys[i]: buf[i] for i in range(min(n, len(keys)))}
        if "slow_state" in out:
            out["slow_state"] = bool(out["slow_state"])
        for ik in ("last_step_r", "slow_episodes", "slow_steps", "total_decode_steps", "keepalive_pulses", "decode_bytes"):
            if ik in out:
                out[ik] = int(out[ik])
        return out

    def load_steer(self, path=None):
        p = os.path.expanduser(path or self.steer_path)
        if not p or not os.path.exists(p) or not hasattr(self.lib, "ve_load_steer"):
            return False
        with self.steer_lock:
            ok = self.lib.ve_load_steer(self.h, p.encode()) == 0
            if ok:
                self.steer_path = p
                self._steer_mtime = os.path.getmtime(p)
            return ok

    def ensure_steer(self):
        """Hot-load (or reload) VE_STEER if a newly calibrated file appeared or changed on disk."""
        if not self.steer_path or not os.path.exists(self.steer_path) or not hasattr(self.lib, "ve_load_steer"):
            return self.has_steer()
        mt = os.path.getmtime(self.steer_path)
        if self.has_steer() and mt == self._steer_mtime:
            return True
        return self.load_steer(self.steer_path)

    def set_tokenizer(self, path):
        """Grammar-constrained decoding (response_format) compiles grammars against this tokenizer.json."""
        self.grammar = self.lib.ve_set_tokenizer(self.h, path.encode()) == 0

    def close(self):
        if self.h:
            self.lib.ve_close(self.h)
            self.h = None

    def generate(self, ids, max_new, temperature, top_k, top_p, seed, draft, ignore_eos, stop_ids, on_tokens,
                 json_mode=False, json_schema=None, after_token=-1, escape_token=-1, presence_penalty=0.0,
                 frequency_penalty=0.0, repetition_penalty=1.0, logprobs=-1, on_logprobs=None, images=(), cache_key=None,
                 grids=(), snap_at=0, record=None, max_open=False, steer=0.0, min_p=0.0):
        """on_logprobs (logprobs >= 0): called before on_tokens with [(logprob, [(top id, top logprob), ...])] per token.
        images: [(prompt position, rows, uint16 embeddings [rows][vision_dim])] (vision_embeddings); cache_key: None or
        one id per prompt token for the prefix cache; grids: [(prompt position, gh, gw)] merged-patch grids (MRoPE); snap_at:
        the prompt position where the prefix cache snapshots it (0: its end); record: a list the emitted ids are appended to."""
        arr = (ctypes.c_int * len(ids))(*ids)
        stops = (ctypes.c_int * max(1, len(stop_ids)))(*stop_ids)
        stats = (ctypes.c_double * 9)()

        def cb(ptr, n, _user):
            toks = [ptr[i] for i in range(n)]
            if record is not None:
                record.extend(toks)
            if SHUTDOWN.is_set():   # SIGTERM: every request ends at its next callback
                return 0
            return 1 if on_tokens(toks) is not False else 0

        ccb = CB(cb)

        def lpcb(lp, ids, tlp, n, top, _user):
            on_logprobs([(lp[i], [(ids[i * top + j], tlp[i * top + j]) for j in range(top) if ids[i * top + j] >= 0])
                         for i in range(n)])
        clp = LPCB(lpcb) if on_logprobs and logprobs >= 0 else LPCB()
        # no lock: the engine schedules concurrent requests itself (batched decode over VE_SLOTS sequences)
        ni = len(images)
        ipos = (ctypes.c_int * max(1, ni))(*[im[0] for im in images])
        inum = (ctypes.c_int * max(1, ni))(*[im[1] for im in images])
        iemb = (ctypes.POINTER(ctypes.c_uint16) * max(1, ni))(
            *[im[2].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) for im in images])
        ckey = (ctypes.c_int * len(cache_key))(*cache_key) if cache_key else None
        grid = (ctypes.c_int * max(1, 3 * len(grids)))(*[v for g in grids for v in g])
        # max_open (no client limit): -max_new, so the engine may cut it to a smaller slot's room (GenParams::max_open)
        if self._has_ex7:
            n = self.lib.ve_generate_ex7(self.h, arr, len(ids), -max_new if max_open else max_new, temperature, top_k, top_p, seed, int(draft),
                                         int(ignore_eos), stops, len(stop_ids), ccb, None, stats, int(json_mode),
                                         json_schema.encode() if json_schema else None, after_token, escape_token,
                                         presence_penalty, frequency_penalty, repetition_penalty,
                                         logprobs if on_logprobs else -1, clp, ni, ipos, inum, iemb, ckey, len(grids), grid,
                                         snap_at, ctypes.c_float(float(steer)), ctypes.c_float(float(min_p)))
        elif self._has_ex6:
            n = self.lib.ve_generate_ex6(self.h, arr, len(ids), -max_new if max_open else max_new, temperature, top_k, top_p, seed, int(draft),
                                         int(ignore_eos), stops, len(stop_ids), ccb, None, stats, int(json_mode),
                                         json_schema.encode() if json_schema else None, after_token, escape_token,
                                         presence_penalty, frequency_penalty, repetition_penalty,
                                         logprobs if on_logprobs else -1, clp, ni, ipos, inum, iemb, ckey, len(grids), grid,
                                         snap_at, ctypes.c_float(float(steer)))
        else:
            if steer:
                raise ValueError("this libslipstream.so build does not support runtime steering (rebuild engine)")
            n = self.lib.ve_generate_ex5(self.h, arr, len(ids), -max_new if max_open else max_new, temperature, top_k, top_p, seed, int(draft),
                                         int(ignore_eos), stops, len(stop_ids), ccb, None, stats, int(json_mode),
                                         json_schema.encode() if json_schema else None, after_token, escape_token,
                                         presence_penalty, frequency_penalty, repetition_penalty,
                                         logprobs if on_logprobs else -1, clp, ni, ipos, inum, iemb, ckey, len(grids), grid,
                                         snap_at)
        if n == -2:
            raise ValueError("invalid json_schema (see the server log)")
        if n in (-3, -4, -5, -6):   # checked before the request is scheduled: nothing else is affected
            raise ValueError({-3: "this model does not support response_format json",
                              -4: "this model does not support sampling penalties",
                              -5: "this model does not support logprobs",
                              -6: "runtime abliteration is not calibrated for this model yet (missing VE_STEER file)"}[n])
        if n < 0:
            raise RuntimeError("engine error (see the server log)")
        keys = ["prompt_tokens", "new_tokens", "steps", "drafted", "accepted", "prefill_s", "decode_s", "cached_tokens",
                "max_new"]
        out = {k: stats[i] for i, k in enumerate(keys)}
        telem = self.telemetry()
        if telem:
            out["slow_state"] = telem.get("slow_state", False)
            out["slow_steps"] = telem.get("slow_steps", 0)
            out["best_r1_ms"] = round(telem.get("best_r1_ms", 0.0), 3)
            out["ema_r1_ms"] = round(telem.get("ema_r1_ms", 0.0), 3)
            if telem.get("eff_gb_s", 0.0) > 0.0:
                out["eff_gb_s"] = round(telem["eff_gb_s"], 1)
                out["peak_gb_s"] = round(telem.get("peak_gb_s", 0.0), 1)
        return out


    def vision_embeddings(self, kind, data, qwen=False, ds=False, glimmer=False, pixtral=False):
        """Image / video bytes -> (sha256, uint16 embeddings [tokens][vision_dim], temporal pairs, timestamps of the pairs
        (videos), merged grid rows, columns); cached by content (LRU, VE_VISION_CACHE_GB). qwen: Qwen3.8's processor
        (ref/qwen_vision.py), glimmer: Muse-Glimmer's (ref/glimmer_vision.py), pixtral: Pixtral 30L (ref/pixtral_vision.py),
        else GLM-5.3's. Videos: VE_VIDEO_FPS (2), VE_VIDEO_MAX_FRAMES (GLM 512, Qwen 768, Glimmer 600),
        VE_VIDEO_MAX_TOKENS (24000, the whole video)."""
        import hashlib
        import numpy as np
        import glm5_vision
        import qwen_vision
        key = hashlib.sha256(kind.encode() + data).digest()
        with self.vlock:
            hit = self.vcache.pop(key, None)
            if hit is not None:
                self.vcache[key] = hit
                return (key,) + hit
        if pixtral:
            import pixtral_vision as pre
            if kind != "image":
                raise ValueError("this model takes images, not videos")
        elif glimmer:
            import glimmer_vision as pre
        else:
            pre = qwen_vision if qwen else glm5_vision
        if ds:   # DeepSeek-V4.1 (ref/dsv41_vision.py): an image's whole prompt span (start, rows + newlines, end)
            import dsv41_vision
            if kind != "image":
                raise ValueError("this model takes images, not videos")
            patches, (gh, gw), (n_h, n_w) = dsv41_vision.preprocess(data, max_n_token=min(dsv41_vision.MAX_TOKENS,
                                                                                          self.vision_max))
            t, stamps = 1, []
            out = np.empty((dsv41_vision.span_rows(n_h, n_w), self.vision_dim), np.uint16)
        elif kind == "video":
            patches, (t, gh, gw), stamps = pre.preprocess_video(
                data, max_tokens=int(os.environ.get("VE_VIDEO_MAX_TOKENS", "24000")),
                target_fps=float(os.environ.get("VE_VIDEO_FPS", "2")),
                max_frames=int(os.environ.get("VE_VIDEO_MAX_FRAMES", "768" if qwen else "600" if glimmer else "512")))
            if gh * gw // 4 > self.vision_max:
                raise ValueError("video frames too large for the vision tower")
        else:
            cap = min(3025 if pixtral else 4096 if glimmer else 8000, self.vision_max)
            patches, (gh, gw) = pre.preprocess(data, max_tokens=cap)
            t, stamps = 1, []
        if not ds:
            out = np.empty((t * gh * gw // 4, self.vision_dim), np.uint16)
        p = np.ascontiguousarray(patches, np.float32)
        rc = self.lib.ve_vision_encode(self.h, p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), t, gh, gw,
                                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        if rc != 0:
            raise RuntimeError("vision encoder failed (see the server log)")
        val = (out, t, stamps, n_h, n_w) if ds else (out, t, stamps, gh // 2, gw // 2)
        with self.vlock:
            self.vcache[key] = val
            self.vcache_bytes += out.nbytes
            while self.vcache_bytes > self.vcache_max and len(self.vcache) > 1:
                self.vcache_bytes -= self.vcache.pop(next(iter(self.vcache)))[0].nbytes
        return (key,) + val


def media_bytes(part):
    """An image / video content part (image_url, video_url, ...) -> raw bytes (data URL, bare base64, URL)."""
    import base64
    import urllib.request
    t = part.get("type")
    src = part.get(t) if t in ("image_url", "video_url") else part.get("image") or part.get("video") or part.get("source")
    url = src.get("url") if isinstance(src, dict) else src
    if isinstance(src, dict) and not url and src.get("data"):
        url = src["data"]
    if not isinstance(url, str) or not url:
        raise ValueError(f"{t} part without data")
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    if url.startswith(("http://", "https://")):
        if os.environ.get("VE_ALLOW_LOCAL_URLS", "0") != "1":
            import ipaddress
            import urllib.parse
            host = urllib.parse.urlsplit(url).hostname or ""
            try:
                infos = socket.getaddrinfo(host, None)
            except OSError as e:
                raise ValueError(f"cannot resolve media URL host '{host}': {e}")
            for _, _, _, _, sa in infos:
                ip = ipaddress.ip_address(sa[0].split("%", 1)[0])
                if ip.is_loopback or ip.is_link_local or ip.is_unspecified:
                    raise ValueError(f"refused local/link-local media URL ({host} -> {ip}); set VE_ALLOW_LOCAL_URLS=1 to allow")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "slipstream"}), timeout=60) as f:
            data = f.read(200_000_001)
        if len(data) > 200_000_000:
            raise ValueError("larger than 200 MB")
        return data
    return base64.b64decode(url)


def glm_media_rows(ids, at, kinds, enc, tok):
    """GLM-5.3: each <|image|> / <|video|> token -> the image's rows (ids derived from its hash: the prefix cache tells
    images apart); a video per temporal pair <|begin_of_image|> rows <|end_of_image|>"0.5 seconds". -> (ids, images)"""
    import numpy as np
    boi, eoi = tok.single_token("<|begin_of_image|>"), tok.single_token("<|end_of_image|>")
    out, images, prev = [], [], 0
    for (key, emb, t, stamps, _gh, _gw), j, kind in zip(enc, at, kinds):
        out.extend(ids[prev:j])
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        per = emb.shape[0] // t
        for g in range(t):
            if kind == "video":
                out.append(boi)
            images.append((len(out), per, emb[g * per:(g + 1) * per]))
            out.extend(int(x) for x in rng.integers(1000, 150000, per))   # ids from the hash: cache keys
            if kind == "video":
                out.append(eoi)
                out.extend(tok.encode(f"{stamps[g]:.1f} seconds"))
        prev = j + 1
    return out + ids[prev:], images


def qwen_media_rows(ids, at, kinds, enc, tok):
    """Qwen3.8 (transformers' Qwen3VLProcessor): <|image_pad|> -> one per row; <|video_pad|> -> per temporal pair
    "<0.5 seconds>"<|vision_start|> rows <|vision_end|> (inside the template's own vision_start / end). The rows keep the
    placeholder id (Qwen's PLE reads it); the prefix-cache key holds ids derived from the media hash instead.
    -> (ids, cache_key, images, grids (position, gh, gw) of every image / frame pair)"""
    import numpy as np
    vs, ve = tok.single_token("<|vision_start|>"), tok.single_token("<|vision_end|>")
    out, key_ids, images, grids, prev = [], [], [], [], 0
    for (key, emb, t, stamps, gh, gw), j, kind in zip(enc, at, kinds):
        out.extend(ids[prev:j]); key_ids.extend(ids[prev:j])
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        per = emb.shape[0] // t
        for g in range(t):
            if kind == "video":
                head = tok.encode(f"<{stamps[g]:.1f} seconds>") + [vs]
                out.extend(head); key_ids.extend(head)
            images.append((len(out), per, emb[g * per:(g + 1) * per]))
            grids.append((len(out), gh, gw))
            out.extend([ids[j]] * per)
            key_ids.extend(int(x) for x in rng.integers(1000, 150000, per))
            if kind == "video":
                out.append(ve); key_ids.append(ve)
        prev = j + 1
    out.extend(ids[prev:]); key_ids.extend(ids[prev:])
    return out, key_ids, images, grids


def ds_media_rows(ids, at, enc, tok):
    """DeepSeek-V4.1: each <｜deepseek_image｜> -> the image's span (the tower's rows: start, cells + newlines, end); every
    span position keeps the image token's id (the engine hashes it as DEAD for Engram), the prefix-cache key holds ids
    derived from the image's hash instead. -> (ids, cache_key, images)"""
    import numpy as np
    out, key_ids, images, prev = [], [], [], 0
    for (key, emb, _t, _stamps, _h, _w), j in zip(enc, at):
        out.extend(ids[prev:j]); key_ids.extend(ids[prev:j])
        n = emb.shape[0]
        images.append((len(out), n, emb))
        out.extend([ids[j]] * n)
        key_ids.extend(int(x) for x in np.random.default_rng(int.from_bytes(key[:8], "little")).integers(1000, 120000, n))
        prev = j + 1
    out.extend(ids[prev:]); key_ids.extend(ids[prev:])
    return out, key_ids, images


def glimmer_media_rows(ids, at, kinds, enc, tok):
    """Muse-Glimmer-1.5: each <|patch|> / <|video|> token -> <|image_start|> rows <|image_end|> (videos separate
    temporal pairs with <|vid_frame_separator|>). Prompt ids keep <|patch|> (200092); prefix cache key holds hash-derived
    ids so distinct images never collide."""
    import numpy as np
    ist = tok.single_token("<|image_start|>")
    ien = tok.single_token("<|image_end|>")
    vsep = tok.single_token("<|vid_frame_separator|>")
    patch_id = tok.single_token("<|patch|>")
    out, key_ids, images, prev = [], [], [], 0
    for (key, emb, t, _stamps, _gh, _gw), j, kind in zip(enc, at, kinds):
        out.extend(ids[prev:j]); key_ids.extend(ids[prev:j])
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        per = emb.shape[0] // t
        for g in range(t):
            if kind == "video" and g > 0 and vsep >= 0:
                out.append(vsep); key_ids.append(vsep)
            if ist >= 0:
                out.append(ist); key_ids.append(ist)
            images.append((len(out), per, emb[g * per:(g + 1) * per]))
            out.extend([patch_id if patch_id >= 0 else ids[j]] * per)
            key_ids.extend(int(x) for x in rng.integers(1000, 190000, per))
            if ien >= 0:
                out.append(ien); key_ids.append(ien)
        prev = j + 1
    out.extend(ids[prev:]); key_ids.extend(ids[prev:])
    return out, key_ids, images


def pixtral_media_rows(ids, at, enc, tok):
    """Mistral / NemoChonk Pixtral 30-layer vision: each [IMG] (id 10) -> mh rows of (mw * [IMG] + [IMG_BREAK]),
    with the last row closed by [IMG_END] (id 13) instead of [IMG_BREAK] (id 12). Prefix cache key holds hash-derived
    ids so distinct images never collide."""
    import numpy as np
    img_id = tok.single_token("[IMG]")
    brk_id = tok.single_token("[IMG_BREAK]")
    end_id = tok.single_token("[IMG_END]")
    out, key_ids, images, prev = [], [], [], 0
    for (key, emb, _t, _stamps, mh, mw), j in zip(enc, at):
        out.extend(ids[prev:j]); key_ids.extend(ids[prev:j])
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        for r in range(mh):
            images.append((len(out), mw, emb[r * mw:(r + 1) * mw]))
            out.extend([img_id if img_id >= 0 else ids[j]] * mw)
            key_ids.extend(int(x) for x in rng.integers(1000, 120000, mw))
            sep = end_id if (r == mh - 1) else brk_id
            if sep >= 0:
                out.append(sep); key_ids.append(sep)
        prev = j + 1
    out.extend(ids[prev:]); key_ids.extend(ids[prev:])
    return out, key_ids, images


def qwen_video_parts(messages):
    """Qwen's chat template recognises a video part by type "video" or a "video" key: video_url / input_video parts
    get type "video" (copies; the request is not changed)."""
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("video_url", "input_video") for p in c):
            m = dict(m, content=[dict(p, type="video") if isinstance(p, dict) and p.get("type") in ("video_url", "input_video")
                                 else p for p in c])
        out.append(m)
    return out


def message_media(messages):
    """The images and videos of a chat request in prompt order: [("image" | "video", bytes)] (the chat template emits
    one image / video token per part, in order)."""
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                    out.append(("image", media_bytes(part)))
                elif isinstance(part, dict) and part.get("type") in ("video_url", "video", "input_video"):
                    out.append(("video", media_bytes(part)))
    return out


# an added token's text inside message content (a tool result showing a template, a source file that spells the model's
# turn or tool-call markers) is text, not that control token: Tok.chat puts these markers around its index in the
# added-token list (private-use characters; the templates' tojson keeps them), Tok.encode gives that text the ids of the
# plain BPE (pre-tokenizer + model, no added-token matching), as DeepSeek's own serving encodes content. DeepSeek-V4.1
# only: GLM-5.3's and Qwen's templates parse markers out of content (an assistant turn's inline <think> block)
MARK_OPEN, MARK_CLOSE = "\ue0f0", "\ue0f1"
MARK_RE = re.compile(MARK_OPEN + r"(\d+)" + MARK_CLOSE)


class Tok:
    def __init__(self, snapshot):
        tok_json = f"{snapshot}/tokenizer.json"
        if not os.path.exists(tok_json) and os.path.exists(f"{snapshot}/tokenizer-compat/tokenizer.json"):
            tok_json = f"{snapshot}/tokenizer-compat/tokenizer.json"
        self.tk = Tokenizer.from_file(tok_json)
        self._tok_json_path = tok_json
        added = self.tk.get_added_tokens_decoder()
        self.specials = sorted((t.content for t in added.values()), key=len, reverse=True)
        self.special_re = re.compile("|".join(map(re.escape, self.specials))) if self.specials else None
        # encode() in pieces between added tokens (the tokenizer matches those first, leftmost-longest, and encodes the
        # text between them independently: the same ids), each piece's ids cached: a long conversation re-encodes only
        # its new messages (a 444K-token prompt took 0.9 s every request). Not for added tokens that strip or match
        # single words (none of our three tokenizers has one)
        self.piece_ok = self.special_re is not None and not any(t.lstrip or t.rstrip or t.single_word for t in added.values())
        self.special_id = {t.content: i for i, t in added.items()}
        self.pieces, self.pieces_ch, self.pieces_lock = collections.OrderedDict(), 0, threading.Lock()   # <= 64M chars
        ct_path = f"{snapshot}/chat_template.jinja"
        if not os.path.exists(ct_path) and os.path.exists(f"{snapshot}/tokenizer-compat/chat_template.jinja"):
            ct_path = f"{snapshot}/tokenizer-compat/chat_template.jinja"
        src = open(ct_path).read()
        # Strip HF assistant-loss-mask tags ({%- generation -%} / {%- endgeneration -%}) unsupported by plain Jinja2
        src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)
        env.globals["raise_exception"] = raise_exception
        def _tojson(x, **kw):
            jkw = {"ensure_ascii": False}
            if "sort_keys" in kw:
                jkw["sort_keys"] = kw["sort_keys"]
            if "separators" in kw:
                jkw["separators"] = tuple(kw["separators"])
            return json.dumps(x, **jkw)
        env.filters["tojson"] = _tojson
        self.tpl = env.from_string(src)
        # the tool-call format the template teaches
        self.tc_style = (
            "atem" if "<atem:function_calls>" in src
            else "mistral" if "[TOOL_CALLS]" in src
            else "inkling2" if "<|content_invoke_tool_json|>" in src
            else "dsml" if "｜DSML｜" in src
            else "qwen" if "<function=" in src
            else "glm"
        )
        self.bos_token = ""
        try:
            _tc = json.load(open(f"{snapshot}/tokenizer_config.json"))
            bt = _tc.get("bos_token")
            self.bos_token = bt if isinstance(bt, str) else (bt or {}).get("content", "")
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        self.qwen_media = self.single_token("<|image_pad|>") >= 0     # Qwen's vision tokens (else GLM-5.3's)
        self.ds_media = self.single_token("<｜deepseek_image｜>") >= 0  # DeepSeek-V4.1's image placeholder
        self.glimmer_media = self.tc_style == "atem" and self.single_token("<|patch|>") >= 0  # Muse-Glimmer-1.5 vision
        self.pixtral_media = self.tc_style == "mistral" and self.single_token("[IMG]") >= 0   # Mistral / NemoChonk Pixtral vision
        self.qwen4_efforts = "'off'" in src and "'high'" in src and "'medium'" not in src
        self.reasoning_efforts = (
            ["low", "medium", "high", "xhigh"] if self.tc_style == "atem"
            else ["low", "high", "max"] if self.tc_style == "mistral"
            else ["off", "minimal", "low", "medium", "high", "xhigh", "max"] if self.tc_style == "inkling2"
            else ["off", "low", "medium", "high", "max"] if self.tc_style == "dsml"
            else (["off", "low", "high", "xhigh"] if self.qwen4_efforts else ["off", "low", "medium", "xhigh"]) if self.tc_style == "qwen"
            else ["off", "low", "high", "max"]
        )
        self.tokenizer_json = self._tok_json_path
        self.think_end = self.single_token(toolcalls.MISTRAL_THINK_CLOSE if self.tc_style == "mistral" else toolcalls.THINK_CLOSE)
        self.tool_call = self.single_token(toolcalls.MISTRAL_TC_OPEN if self.tc_style == "mistral" else toolcalls.TC_OPEN)
        # turn starts (Qwen <|im_start|>, GLM-5.3 <|system|>..., Inkling-2 <|message_*|>, Glimmer <|start|>, Mistral [/INST] / [/TOOL_RESULTS] / [THINK]): snap_at
        self.turn_ids = {i for i in map(self.single_token, ("<|im_start|>", "<|system|>", "<|user|>", "<|assistant|>",
                                                             "<|observation|>", "<｜User｜>", "<｜Assistant｜>",
                                                             "<｜System｜>", "<|message_user|>", "<|message_model|>",
                                                             "<|message_system|>", "<|message_tool|>", "<|start|>",
                                                             "[/INST]", "[/TOOL_RESULTS]", "[THINK]")) if i >= 0}
        try:
            gc = json.load(open(f"{snapshot}/generation_config.json"))
        except (FileNotFoundError, json.JSONDecodeError):   # DeepSeek-V4.1 ships none: EOS from tokenizer_config, no sampling defaults
            tc = json.load(open(f"{snapshot}/tokenizer_config.json"))
            e = tc.get("eos_token")
            gc = {"eos_token_id": self.single_token(e if isinstance(e, str) else (e or {}).get("content", ""))}
        eos = gc["eos_token_id"]
        self.stop_ids = eos if isinstance(eos, list) else [eos]
        # sampling defaults for fields a request leaves out: the model's generation_config;
        # before, a client that sent none sampled the full distribution (top_p 1), GLM-5.3 recommends 0.95
        self.sampling = {k: gc[k] for k in ("temperature", "top_k", "top_p", "min_p") if gc.get(k) is not None}

    def single_token(self, text):
        ids = self.tk.encode(text, add_special_tokens=False).ids
        return ids[0] if len(ids) == 1 else -1

    def snap_at(self, ids):
        """The prefix cache's snapshot point of a chat prompt: where the template's generation prompt starts (its turn
        token, within the last 16 tokens), so a retry that replaces it with another message still restores the
        conversation before it. 0 (the prompt's end) for a short prompt (one more small prefill step is not worth it), or
        when the prompt ends inside an assistant prefix, or off (VE_SNAP_MIN)."""
        snap_min = min(SNAP_MIN, 512) if self.tc_style == "mistral" else SNAP_MIN
        if not SNAP_MIN or len(ids) < snap_min:
            return 0
        for i in range(len(ids) - 1, max(len(ids) - 17, 0), -1):
            if ids[i] in self.turn_ids:
                return i
        return 0

    def encode(self, s):
        if MARK_OPEN not in s:
            return self._encode(s)
        ids, at = [], 0
        for m in MARK_RE.finditer(s):
            ids += self._encode(s[at:m.start()])
            ids += self.plain(self.specials[int(m.group(1))])
            at = m.end()
        return ids + self._encode(s[at:])

    def _encode(self, s):
        if not self.piece_ok or len(s) < 4096:
            return self.tk.encode(s, add_special_tokens=False).ids
        ids, at = [], 0
        for m in self.special_re.finditer(s):
            ids += self._piece(s[at:m.start()])
            ids.append(self.special_id[m.group(0)])
            at = m.end()
        return ids + self._piece(s[at:])

    def _piece(self, p):
        if not p:
            return []
        if len(p) < 64:
            return self.tk.encode(p, add_special_tokens=False).ids
        with self.pieces_lock:
            v = self.pieces.get(p)
            if v is not None:
                self.pieces.move_to_end(p)
                return v
        v = self.tk.encode(p, add_special_tokens=False).ids
        with self.pieces_lock:
            if p not in self.pieces:
                self.pieces[p] = v
                self.pieces_ch += len(p)
            while self.pieces_ch > 64 << 20:
                k, _ = self.pieces.popitem(last=False)
                self.pieces_ch -= len(k)
        return v

    def plain(self, text):
        """text -> ids of the BPE alone (an added token's text spelled with ordinary tokens)"""
        if self.tk.normalizer is not None:
            text = self.tk.normalizer.normalize_str(text)
        pieces = self.tk.pre_tokenizer.pre_tokenize_str(text) if self.tk.pre_tokenizer is not None else [(text, None)]
        return [t.id for p, _ in pieces for t in self.tk.model.tokenize(p)]

    def _mark(self, x):
        """Every string inside messages with its special tokens' text replaced by markers (Tok.encode)."""
        if isinstance(x, str):
            if self.special_re is None or not self.special_re.search(x):
                return x
            idx = {t: i for i, t in enumerate(self.specials)}
            return self.special_re.sub(lambda m: f"{MARK_OPEN}{idx[m.group(0)]}{MARK_CLOSE}", x)
        if isinstance(x, list):
            return [self._mark(v) for v in x]
        if isinstance(x, dict):   # keys too stay (roles, part types): only values are content
            return {k: (v if k in ("role", "type") else self._mark(v)) for k, v in x.items()}
        return x

    def chat(self, messages, kwargs, tools=None):
        # every chat_template_kwargs entry goes to the template (each template reads its own keys: Qwen
        # enable_thinking, GLM-5.3 reasoning_effort); rendered exactly as the checkpoint's template specifies
        kw = dict(kwargs)
        if self.tc_style == "dsml":   # DeepSeek-V4.1: budget 1..100 (template maps low=50, med=high=75; spread strings cleanly)
            re_raw = kw.get("reasoning_effort")
            if isinstance(re_raw, str):
                re_s = re_raw.strip().lower()
                if re_s in ("none", "off", "disabled", "false", ""):
                    kw.setdefault("enable_thinking", False)
                    kw["reasoning_effort"] = "none"
                elif re_s.isdigit() and 1 <= int(re_s) <= 100:
                    kw.setdefault("enable_thinking", True)
                    kw["reasoning_effort"] = int(re_s)
                else:
                    ds_map = {"minimal": 10, "low": 25, "medium": 55, "high": 85, "xhigh": 100, "max": 100}
                    kw.setdefault("enable_thinking", True)
                    if re_s in ds_map:
                        kw["reasoning_effort"] = ds_map[re_s]
            elif isinstance(re_raw, int) and not isinstance(re_raw, bool) and 1 <= re_raw <= 100:
                kw.setdefault("enable_thinking", True)
            else:
                kw.setdefault("enable_thinking", False)
            tm = kw.get("thinking_mode")   # its template knows "chat" / "thinking"; other clients' on / off words map
            if tm is not None and tm not in ("chat", "thinking"):
                kw["thinking_mode"] = "thinking" if str(tm).lower() in ("enabled", "on", "true") else "chat"
        elif self.tc_style == "atem":
            # Muse Glimmer 1.5 template accepts reasoning_effort in ('low', 'medium', 'high', 'xhigh'); defaults to 'xhigh'
            if "reasoning_effort" in kw:
                re_val = str(kw["reasoning_effort"]).strip().lower()
                if re_val in ("none", "minimal", "off", "disabled", "false", ""):
                    kw["reasoning_effort"] = "low"
                elif re_val == "max":
                    kw["reasoning_effort"] = "xhigh"
                elif re_val not in ("low", "medium", "high", "xhigh"):
                    kw.pop("reasoning_effort", None)
            elif kw.get("enable_thinking") is False or kw.get("thinking") is False:
                kw["reasoning_effort"] = "low"
        elif self.tc_style == "inkling2":
            # Inkling-2 template natively accepts reasoning_effort in ("none","minimal","low","medium","high","xhigh","max") or float [0.0, 0.99]
            if "reasoning_effort" in kw:
                re_val = str(kw["reasoning_effort"]).strip().lower()
                if re_val in ("off", "disabled", "false", ""):
                    kw["reasoning_effort"] = "none"
            elif kw.get("enable_thinking") is False or kw.get("thinking") is False:
                kw["reasoning_effort"] = "none"
        elif self.tc_style == "qwen" and "reasoning_effort" in kw:
            re_val = str(kw["reasoning_effort"]).lower()
            if re_val in ("none", "off", "disabled", "false", ""):
                kw.setdefault("enable_thinking", False)
                kw.pop("reasoning_effort", None)
            elif self.qwen4_efforts:
                # Qwen4 templates accept ('xhigh', 'high', 'low', 'off')
                kw.setdefault("enable_thinking", True)
                if re_val == "max":
                    kw["reasoning_effort"] = "xhigh"
                elif re_val == "medium":
                    kw["reasoning_effort"] = "high"
                elif re_val == "minimal":
                    kw["reasoning_effort"] = "low"
            else:
                # Qwen3.8 templates accept only ('xhigh', 'medium', 'low') and require enable_thinking=True to think
                kw.setdefault("enable_thinking", True)
                if re_val in ("high", "max"):
                    kw["reasoning_effort"] = "xhigh"
                elif re_val == "minimal":
                    kw["reasoning_effort"] = "low"
        elif self.tc_style == "mistral":
            if "reasoning_effort" in kw:
                re_val = str(kw["reasoning_effort"]).strip().lower()
                if re_val in ("none", "off", "disabled", "false", ""):
                    kw["enable_thinking"] = False
                    kw["reasoning_effort"] = "low"
                elif re_val in ("low", "minimal"):
                    kw["reasoning_effort"] = "low"
                    kw.setdefault("enable_thinking", True)
                elif re_val in ("max", "xhigh"):
                    kw["reasoning_effort"] = "max"
                    kw.setdefault("enable_thinking", True)
                else:
                    kw["reasoning_effort"] = "high"
                    kw.setdefault("enable_thinking", True)
            elif kw.get("enable_thinking") is False or kw.get("thinking") is False:
                kw["enable_thinking"] = False
                kw["reasoning_effort"] = "low"
            else:
                kw.setdefault("enable_thinking", True)
                kw.setdefault("reasoning_effort", "high")
        elif self.tc_style == "glm" and "reasoning_effort" in kw:
            re_val = str(kw["reasoning_effort"]).strip().lower()
            if re_val in ("none", "off", "disabled", "false", ""):
                kw["enable_thinking"] = False
                kw.pop("reasoning_effort", None)
        kw.setdefault("enable_thinking", False)
        if tools:
            kw["tools"] = tools
        if self.tc_style in ("dsml", "mistral"):
            messages, kw = self._mark(messages), self._mark(kw)
        msgs = toolcalls.prepare_messages(messages)
        if self.tc_style == "qwen":
            # Qwen3.8's chat_template raises if role=='system' appears after index 0.
            # Merge leading system messages into index 0; convert mid-conversation system messages
            # to user messages in place so the prefix cache stays intact.
            fixed, seen_non_sys = [], False
            for m in msgs:
                if m.get("role") == "system":
                    if not seen_non_sys and fixed and fixed[-1].get("role") == "system":
                        a, b = fixed[-1].get("content", ""), m.get("content", "")
                        if isinstance(a, str) and isinstance(b, str):
                            fixed[-1] = {**fixed[-1], "content": (a + "\n\n" + b) if (a and b) else (a or b)}
                        else:
                            pa = [{"type": "text", "text": a}] if isinstance(a, str) else list(a)
                            pb = [{"type": "text", "text": b}] if isinstance(b, str) else list(b)
                            fixed[-1] = {**fixed[-1], "content": pa + pb}
                    elif not seen_non_sys:
                        fixed.append(m)
                    else:
                        fixed.append({**m, "role": "user"})
                else:
                    seen_non_sys = True
                    fixed.append(m)
            msgs = fixed
        if self.bos_token:
            kw.setdefault("bos_token", self.bos_token)
        return self.tpl.render(messages=msgs, add_generation_prompt=True, **kw)


class Detok:
    """Incremental detokenization that never emits half a UTF-8 character. Decodes only a window: the tokens after
    the last emitted boundary (prefix) plus the new ones, so a reply costs O(n), not O(n^2) (byte-level BPE: a
    window decodes to the same text as the full sequence once it starts on a token boundary)."""

    def __init__(self, tk):
        self.tk, self.ids, self.prefix, self.read = tk, [], 0, 0

    def push(self, toks):
        self.ids += toks
        before = self.tk.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = self.tk.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if text.endswith("\ufffd") or len(text) <= len(before):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return text[len(before):]


class StopText:
    """OpenAI stop strings on the decoded text: text is released only once it cannot be the start of a stop string, and
    the reply ends (without the stop string) where the first one appears."""

    def __init__(self, stops):
        self.stops = [x for x in (stops if isinstance(stops, list) else [stops] if stops else []) if isinstance(x, str) and x]
        self.hold = max((len(x) for x in self.stops), default=1) - 1
        self.buf, self.done = "", False

    def push(self, piece):
        if not self.stops or self.done:
            return piece if not self.done else ""
        self.buf += piece
        hits = [i for i in (self.buf.find(x) for x in self.stops) if i >= 0]
        if hits:
            out, self.buf, self.done = self.buf[:min(hits)], "", True
            return out
        if len(self.buf) <= self.hold:
            return ""
        out, self.buf = self.buf[:len(self.buf) - self.hold], self.buf[len(self.buf) - self.hold:]
        return out

    def flush(self):
        out, self.buf = ("" if self.done else self.buf), ""
        return out


class Timing:
    """VE_SERVER_TIMING=1: per-request phase times on stderr (server overhead next to the engine's own times)."""
    on = os.environ.get("VE_SERVER_TIMING", "0") not in ("", "0")

    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks = []

    def mark(self, name):
        if self.on:
            self.marks.append((name, time.perf_counter()))

    def report(self, st):
        if not self.on:
            return
        prev, parts = self.t0, []
        for name, t in self.marks:
            parts.append(f"{name} {1e3 * (t - prev):.1f}")
            prev = t
        eng = (f"engine prefill {1e3 * st['prefill_s']:.1f} decode {1e3 * st['decode_s']:.1f} cached {int(st['cached_tokens'])} "
               f"steps {int(st['steps'])} drafted {int(st['drafted'])} accepted {int(st['accepted'])}")
        print(f"[timing ms] {' | '.join(parts)} || {eng}", file=sys.stderr, flush=True)


def dump_reply(base, req, st, finish, toks, tk):
    """VE_DUMP_PROMPTS: the reply's text (special tokens kept) next to its prompt, after one JSON line with the request's
    sampling fields, the engine stats and the finish (diagnosis only: holds the reply's content; mode 0600)."""
    head = {"end": round(time.time(), 3), "finish": finish, "stats": st,
            "request": {k: req.get(k) for k in ("model", "temperature", "top_k", "top_p", "min_p", "seed", "max_tokens",
                                                "presence_penalty", "frequency_penalty", "repetition_penalty", "stream",
                                                "reasoning_effort", "response_format", "draft", "parallel_parts") if k in req}}
    fd = os.open(base + ".out.txt", os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(head) + "\n" + tk.decode(toks, skip_special_tokens=False))


def req_log(path, req, ids, asked, max_new, st, finish, n_calls, stream, extra=""):
    """One line per request on stderr (sizes and outcome only, never content). extra: thinking / stop strings / the
    reply's reasoning and content sizes (a short reply then shows whether it was the model, a stop string or thinking)."""
    print(f"[req] {path} {'stream' if stream else 'json'} msgs {len(req.get('messages') or [])} tools "
          f"{len(req.get('tools') or [])} prompt {len(ids)} tok (cached {int(st.get('cached_tokens', 0))}) max_tokens "
          f"{asked if asked else '-'} -> {max_new}: {int(st['new_tokens'])} tok, finish {finish}, tool calls {n_calls}"
          f"{(', ' + extra) if extra else ''}", file=sys.stderr, flush=True)


def reply_info(in_think, stopper, reasoning_chars, content_chars, images=()):
    return (f"think {'on' if in_think else 'off'}, stop {len(stopper.stops)}{' hit' if stopper.done else ''}, "
            f"reasoning {reasoning_chars} ch, content {content_chars} ch"
            + (f", media rows {sum(im[1] for im in images)} in {len(images)} segments" if images else ""))


def _render_no_think(tok, messages, kw):
    """Render chat messages with thinking disabled (empty </think> block when the template opens <think>)."""
    kw_nt = {**kw, "enable_thinking": False, "thinking": False}
    p = tok.chat(messages, kw_nt, None)
    if toolcalls.opens_thinking(p):
        p += "[/THINK]" if tok.tc_style == "mistral" else ("</think>\n\n" if tok.tc_style == "qwen" else "</think>")
    return p


def _parse_outline_json(text, n_parts):
    """Extract {"parts": [{"title", "plan", "words"}, ...]} from outline text; returns None on parse failure."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    parts = obj.get("parts") if isinstance(obj, dict) else None
    if not isinstance(parts, list) or len(parts) < 2:
        return None
    clean = []
    for i, p in enumerate(parts[:n_parts]):
        if not isinstance(p, dict):
            continue
        title = str(p.get("title") or f"Part {i + 1}").strip()
        plan = str(p.get("plan") or "").strip()
        try:
            words = max(40, min(1500, int(p.get("words") or 200)))
        except (TypeError, ValueError):
            words = 200
        clean.append({"title": title, "plan": plan, "words": words})
    return clean if len(clean) >= 2 else None


def run_parallel_writers(handler, engine, tok, req, kw, params, n_parts, asked, max_new, rid, created, model_name,
                         stream, usage_wanted, orig_ids, tm):
    """Opt-in Parallel Writers (research/23-parallel-writers.md §4 O1):
    1. Generate a lean JSON outline at C1 (grammar-constrained when available, thinking off).
    2. Fork into N concurrent writers sharing [original prompt + outline] via the engine's prefix cache / paged KV pool
       (Part 0 snapshots at the exact shared prefix length; Parts 1..N start once Part 0 emits its first token).
    3. Stream Part 0 live while buffering Parts 1..N, then flush Parts 1..N in order (or join cleanly for non-streaming).
    Returns True if handled, or False if the outline could not be parsed (caller falls back to normal single-writer)."""
    t_wall0 = time.perf_counter()
    msgs_orig = list(req.get("messages") or [])
    outline_schema = {
        "type": "object",
        "properties": {
            "parts": {
                "type": "array",
                "minItems": n_parts,
                "maxItems": n_parts,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "plan": {"type": "string"},
                        "words": {"type": "integer"},
                    },
                    "required": ["title", "plan", "words"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["parts"],
        "additionalProperties": False,
    }
    outline_msgs = msgs_orig + [{
        "role": "user",
        "content": (
            f"Create a concise JSON outline splitting the answer to the request above into exactly {n_parts} "
            f"balanced, non-overlapping sections. Keep each 'plan' under 18 words and assign realistic target 'words'. "
            f"Output ONLY valid JSON."
        ),
    }]
    outline_prompt = _render_no_think(tok, outline_msgs, kw)
    outline_ids = tok.encode(outline_prompt)
    if len(outline_ids) + 64 >= MAX_CONTEXT:
        return False

    cancel = threading.Event()
    sent_t = [time.monotonic()]
    sse_started = [False]

    def sse_start():
        if not stream or sse_started[0]:
            return
        sse_started[0] = True
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
        sse_send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

    def sse_send(o):
        if handler._gone:
            return
        try:
            handler.wfile.write(f"data: {json.dumps(o)}\n\n".encode())
            handler.wfile.flush()
            sent_t[0] = time.monotonic()
        except OSError:
            handler._gone = True
            cancel.set()

    def sse_keepalive():
        if stream and sse_started[0] and time.monotonic() - sent_t[0] >= KEEPALIVE_S:
            sse_send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                      "choices": [{"index": 0, "delta": {}, "finish_reason": None}]})

    def sse_delta(text):
        if text:
            sse_send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                      "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})

    # Stage 1: lean outline
    t_out0 = time.perf_counter()
    outline_toks = []
    outline_max = min(512, max(256, n_parts * 96), MAX_CONTEXT - len(outline_ids))
    outline_params = dict(params, max_new=outline_max, max_open=False,
                          temperature=min(params["temperature"], 0.3),
                          json_mode=bool(engine.grammar),
                          json_schema=json.dumps(outline_schema) if engine.grammar else None,
                          after_token=-1, escape_token=-1, snap_at=0, images=(), cache_key=None, grids=())

    def on_outline_toks(t):
        if cancel.is_set() or handler.client_gone():
            cancel.set()
            return False
        if t:
            outline_toks.extend(t)
        return True

    outline_st = engine.generate(outline_ids, on_tokens=on_outline_toks, **outline_params)
    outline_s = time.perf_counter() - t_out0
    if cancel.is_set():
        return True
    outline_text = tok.tk.decode(outline_toks, skip_special_tokens=True)
    parts = _parse_outline_json(outline_text, n_parts)
    if not parts:
        print(f"[parallel] outline parse failed ({len(outline_toks)} tok), falling back to single writer",
              file=sys.stderr, flush=True)
        return False

    # Stage 2: shared prefix + N parallel writers
    n_act = len(parts)
    outline_lines = [f"{i + 1}. {p['title']} (~{p['words']} words): {p['plan']}" for i, p in enumerate(parts)]
    outline_summary = "Outline:\n" + "\n".join(outline_lines)
    part_ids = []
    for i, p in enumerate(parts):
        part_msgs = msgs_orig + [
            {"role": "assistant", "content": outline_summary},
            {"role": "user", "content": (
                f"Write ONLY section {i + 1} of {n_act}: \"{p['title']}\" (~{p['words']} words). "
                f"Plan: {p['plan']}. Start directly with `## {p['title']}` and write only this section "
                f"with no intro, outro, or repetition of other sections."
            )},
        ]
        part_ids.append(tok.encode(_render_no_think(tok, part_msgs, kw)))

    min_len = min(len(x) for x in part_ids)
    if min_len + 32 >= MAX_CONTEXT:
        return False
    shared_len = 0
    while shared_len < min_len and all(x[shared_len] == part_ids[0][shared_len] for x in part_ids[1:]):
        shared_len += 1

    # Budget per part: honor user's max_tokens fairly; default up to 2048 tokens/part
    if asked:
        rem_budget = max(n_act * 64, max_new - int(outline_st["new_tokens"]))
        per_part_max = max(96, int(rem_budget * 1.15 // n_act))
    else:
        per_part_max = 2048

    sse_start()
    queues = [queue.Queue() for _ in range(n_act)]
    part_texts = [""] * n_act
    part_sts = [None] * n_act
    part_errs = [None] * n_act
    prefix_ready = threading.Event()
    base_seed = params["seed"]
    stops = req.get("stop")

    def run_part(idx):
        try:
            if idx > 0:
                prefix_ready.wait(timeout=15.0)
                if cancel.is_set():
                    return
            ids_i = part_ids[idx]
            room_i = MAX_CONTEXT - len(ids_i)
            budget_i = min(per_part_max, room_i)
            if budget_i < 1:
                return
            detok_i = Detok(tok.tk)
            stopper_i = StopText(stops)
            buf_i = []
            p_i = dict(params, max_new=budget_i, max_open=False,
                       seed=(base_seed + idx * 1000003) & ((1 << 63) - 1),
                       json_mode=False, json_schema=None, after_token=-1, escape_token=-1,
                       snap_at=shared_len if idx == 0 and shared_len > 32 else 0,
                       images=(), cache_key=None, grids=())

            def on_t(t):
                if cancel.is_set() or SHUTDOWN.is_set():
                    return False
                if t:
                    if idx == 0 and not prefix_ready.is_set():
                        prefix_ready.set()
                    piece = stopper_i.push(detok_i.push(t))
                    if piece:
                        buf_i.append(piece)
                        if stream:
                            queues[idx].put(piece)
                return not stopper_i.done and not cancel.is_set()

            st_i = engine.generate(ids_i, on_tokens=on_t, **p_i)
            rem = stopper_i.flush()
            if rem:
                buf_i.append(rem)
                if stream:
                    queues[idx].put(rem)
            part_texts[idx] = "".join(buf_i)
            part_sts[idx] = st_i
        except Exception as e:   # noqa: BLE001
            part_errs[idx] = e
        finally:
            if idx == 0 and not prefix_ready.is_set():
                prefix_ready.set()
            if stream:
                queues[idx].put(None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_act) as pool:
        futs = [pool.submit(run_part, i) for i in range(n_act)]
        if stream:
            total_chars = 0
            for idx in range(n_act):
                if idx > 0 and total_chars > 0 and not handler._gone:
                    sse_delta("\n\n")
                    total_chars += 2
                while True:
                    try:
                        chunk = queues[idx].get(timeout=0.5)
                    except queue.Empty:
                        if handler.client_gone():
                            cancel.set()
                            break
                        sse_keepalive()
                        continue
                    if chunk is None:
                        break
                    sse_delta(chunk)
                    total_chars += len(chunk)
                    if handler._gone:
                        cancel.set()
                        break
        for f in futs:
            f.result()

    wall_s = time.perf_counter() - t_wall0
    ok_sts = [s for s in part_sts if s is not None]
    part_toks = [int(s["new_tokens"]) if s else 0 for s in part_sts]
    total_new = int(outline_st["new_tokens"]) + sum(part_toks)
    total_cached = int(outline_st["cached_tokens"]) + sum(int(s["cached_tokens"]) for s in ok_sts)
    agg_st = {
        "prompt_tokens": float(len(orig_ids)),
        "new_tokens": float(total_new),
        "steps": float(outline_st["steps"] + sum(s["steps"] for s in ok_sts)),
        "drafted": float(outline_st["drafted"] + sum(s["drafted"] for s in ok_sts)),
        "accepted": float(outline_st["accepted"] + sum(s["accepted"] for s in ok_sts)),
        "prefill_s": float(outline_st["prefill_s"] + max((s["prefill_s"] for s in ok_sts), default=0.0)),
        "decode_s": float(wall_s - outline_s),
        "cached_tokens": float(total_cached),
        "max_new": float(max_new),
        "parallel_parts": n_act,
        "outline_tokens": int(outline_st["new_tokens"]),
        "outline_s": round(outline_s, 3),
        "shared_prefix_tokens": shared_len,
        "part_tokens": part_toks,
        "wall_s": round(wall_s, 3),
    }
    first_err = next((e for e in part_errs if e is not None), None)
    finish = "client gone" if handler._gone else "stop"
    if stream:
        if first_err is not None and not handler._gone:
            sse_send({"error": {"message": str(first_err), "type": "server_error"}})
        elif not handler._gone:
            sse_send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                      "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": finish}]})
            if usage_wanted:
                sse_send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                          "choices": [], "usage": {"prompt_tokens": len(orig_ids), "completion_tokens": total_new,
                                                   "prompt_tokens_details": {"cached_tokens": total_cached},
                                                   "total_tokens": len(orig_ids) + total_new},
                          "slipstream": agg_st})
        if not handler._gone:
            try:
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
            except OSError:
                handler._gone = True
        handler.close_connection = True
    else:
        if first_err is not None:
            handler._json(500, {"error": {"message": str(first_err), "type": "server_error"}})
            return True
        if handler._gone:
            return True
        merged = "\n\n".join(t.strip() for t in part_texts if t.strip())
        handler._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": merged},
                                         "finish_reason": finish}],
                            "usage": {"prompt_tokens": len(orig_ids), "completion_tokens": total_new,
                                      "prompt_tokens_details": {"cached_tokens": total_cached},
                                      "total_tokens": len(orig_ids) + total_new},
                            "slipstream": agg_st})
    tm.mark("finish")
    tm.report(agg_st)
    req_log(handler.path, req, orig_ids, asked, max_new, agg_st, finish, 0, stream,
            f"parallel_parts {n_act}, outline {int(outline_st['new_tokens'])} tok/{outline_s:.2f}s, "
            f"parts {part_toks}, shared {shared_len} tok, wall {wall_s:.2f}s")
    return True


def make_handler(engine, tok, model_name, split_reasoning=True):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def client_gone(self):
            """The client closed the connection (it stopped reading: Stop, a reasoning cap, a timeout). Checked at most
            ten times a second while generating, so a reply the client abandoned stops instead of holding a slot and the
            GPU until EOS; a stream also notices on its next write (a held-back tool call writes only keep-alives)."""
            now = time.monotonic()
            if now - self._gone_t < 0.1:
                return self._gone
            self._gone_t = now
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                if r and not self.connection.recv(1, socket.MSG_PEEK):
                    self._gone = True
            except OSError:
                self._gone = True
            return self._gone

        _gone, _gone_t = False, 0.0

        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key")
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "slipstream",
                                                                    "max_model_len": MAX_CONTEXT,
                                                                    "vision": engine.vision_max > 0,
                                                                    "steer": engine.has_steer(),
                                                                    "reasoning_efforts": tok.reasoning_efforts}]})
            if self.path.rstrip("/") in ("/health", "/v1/health"):
                # empty body: clients that probe /health (tool-eval-bench) expect no JSON here
                self.send_response(200)
                self.send_header("X-Slipstream-Version", ss_version.get_version())
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path.rstrip("/") in ("/telemetry", "/v1/telemetry"):
                t = engine.telemetry()
                t["model"] = model_name
                t["max_context"] = MAX_CONTEXT
                t["version"] = ss_version.get_version()
                return self._json(200, t)
            if self.path.rstrip("/") == "/version":
                return self._json(200, ss_version.get_version_info())
            self._json(404, {"error": "not found"})

        def do_POST(self):
            tm = Timing()
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "bad json"})
            path_clean = self.path.rstrip("/")
            if path_clean == "/v1/steer/reload":
                ok = engine.load_steer(req.get("path"))
                return self._json(200 if ok else 400, {"loaded": ok, "steer": engine.has_steer(), "path": engine.steer_path})
            chat = path_clean.endswith("/chat/completions")
            if not chat and not path_clean.endswith("/completions"):
                return self._json(404, {"error": "not found"})
            resp_model = req.get("model") or model_name
            steer = float(req["steer"]) if req.get("steer") is not None else (1.0 if req.get("abliterate") else 0.0)
            if steer != 0.0 and not engine.ensure_steer():
                return self._json(400, {"error": {"message": f"runtime abliteration is not calibrated yet (missing {engine.steer_path or 'VE_STEER'})",
                                                  "type": "invalid_request_error"}})
            tm.mark("parse")
            kw = req.get("chat_template_kwargs") or {}
            # OpenAI's reasoning_effort goes to the template: GLM-5.3's reads it, and without it thinks at max
            if req.get("reasoning_effort") is not None and "reasoning_effort" not in kw:
                kw = {**kw, "reasoning_effort": req["reasoning_effort"]}
            tool_choice = req.get("tool_choice", "auto")
            tools = req.get("tools") if chat and tool_choice != "none" else None
            forced = ""   # tool_choice required / a named function: the reply starts with the call (prompt suffix)
            if chat:
                try:
                    prompt = tok.chat(qwen_video_parts(req.get("messages", [])) if tok.qwen_media else req.get("messages", []),
                                      kw, tools)
                except jinja2.TemplateError as e:
                    print(f"[err] chat template: {e}", file=sys.stderr, flush=True)
                    return self._json(400, {"error": {"message": f"chat template: {e}", "type": "invalid_request_error"}})
                # thinking explicitly off (enable_thinking / thinking false): GLM-5.3's template has no switch and
                # always opens <think>; close it empty, the form the template itself uses for turns without reasoning
                if (kw.get("enable_thinking") is False or kw.get("thinking") is False) and toolcalls.opens_thinking(prompt):
                    prompt += "[/THINK]" if tok.tc_style == "mistral" else ("</think>\n\n" if tok.tc_style == "qwen" else "</think>")
                if tools and (tool_choice == "required" or isinstance(tool_choice, dict)):
                    name = ((tool_choice.get("function") or {}).get("name") or "") if isinstance(tool_choice, dict) else ""
                    if tok.tc_style == "inkling2":
                        forced = "<|message_model|>" + (name + "<|content_invoke_tool_json|>" if name else "")
                    elif tok.tc_style == "atem":
                        if not name and len(tools) == 1:
                            t0 = tools[0]
                            name = (t0.get("function") or t0).get("name") or ""
                        if name:
                            forced = f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
                        else:
                            forced = ' to=tool<|message|><atem:function_calls>\n<atem:invoke name="'
                    elif tok.tc_style == "qwen":
                        forced = "<tool_call>\n<function=" + (name + ">\n" if name else "")
                    elif tok.tc_style == "dsml":
                        forced = toolcalls.DSML_OPEN + "\n" + ('<｜DSML｜ invoke name="' + name + '">\n' if name else "")
                    elif tok.tc_style == "mistral":
                        forced = toolcalls.MISTRAL_TC_OPEN + (name + toolcalls.MISTRAL_ARGS if name else "")
                    else:
                        forced = "<tool_call>" + name
                    if toolcalls.opens_thinking(prompt):   # no reasoning before a forced call
                        prompt += "[/THINK]" if tok.tc_style == "mistral" else ("</think>\n\n" if tok.tc_style == "qwen" else "</think>")
                    prompt += forced
            else:
                prompt = req.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
            tm.mark("template")
            ids = tok.encode(prompt)
            tm.mark("encode")
            dump_base, dumped = None, None
            if DUMP_DIR:   # VE_DUMP_PROMPTS (diagnosis only: holds the request's content)
                dump_base, dumped = os.path.join(DUMP_DIR, f"{time.time():.3f}-{len(ids)}"), []
                fd = os.open(dump_base + ".txt", os.O_WRONLY | os.O_CREAT, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(prompt)
            images, cache_key, grids = [], None, []
            # media: a chat request's content parts; a completions request may carry its prompt's images / videos as
            # "media": [content parts] in prompt order (replaying a rendered chat prompt)
            media_src = req.get("messages") if chat else [{"content": req.get("media")}] if req.get("media") else None
            if media_src:
                try:
                    media = message_media(media_src)
                except Exception as e:   # noqa: BLE001 (bad image / video data or URL: the client's error)
                    return self._json(400, {"error": {"message": f"media: {e}", "type": "invalid_request_error"}})
                if media:
                    if not engine.vision_max:
                        return self._json(400, {"error": {"message": "this model server has no vision tower (VE_VISION)",
                                                          "type": "invalid_request_error"}})
                    qwen, ds, glimmer, pixtral = tok.qwen_media, tok.ds_media, tok.glimmer_media, tok.pixtral_media
                    if ds:
                        img_tok, vid_tok = tok.single_token("<｜deepseek_image｜>"), -2
                    elif pixtral:
                        img_tok, vid_tok = tok.single_token("[IMG]"), -2
                    elif glimmer:
                        img_tok, vid_tok = tok.single_token("<|patch|>"), tok.single_token("<|video|>")
                    elif qwen:
                        img_tok, vid_tok = tok.single_token("<|image_pad|>"), tok.single_token("<|video_pad|>")
                    else:
                        img_tok, vid_tok = tok.single_token("<|image|>"), tok.single_token("<|video|>")
                    at = [i for i, t in enumerate(ids) if t in (img_tok, vid_tok)]
                    kinds = ["image" if ids[i] == img_tok else "video" for i in at]
                    if kinds != [k for k, _ in media]:
                        return self._json(400, {"error": {"message": f"{len(media)} images / videos but {len(at)} media tokens "
                                                                     "in the rendered prompt", "type": "invalid_request_error"}})
                    try:
                        enc = [engine.vision_embeddings(k, d, qwen, ds, glimmer, pixtral) for k, d in media]
                    except Exception as e:   # noqa: BLE001
                        return self._json(400, {"error": {"message": f"media: {e}", "type": "invalid_request_error"}})
                    if ds:
                        ids, cache_key, images = ds_media_rows(ids, at, enc, tok)
                    elif pixtral:
                        ids, cache_key, images = pixtral_media_rows(ids, at, enc, tok)
                    elif glimmer:
                        ids, cache_key, images = glimmer_media_rows(ids, at, kinds, enc, tok)
                    elif qwen:
                        ids, cache_key, images, grids = qwen_media_rows(ids, at, kinds, enc, tok)
                    else:
                        ids, images = glm_media_rows(ids, at, kinds, enc, tok)
                    tm.mark("media")
            # max_tokens (or the newer max_completion_tokens) absent: up to the context, as OpenAI; a value past the
            # context is clamped to it (a thinking model cut at a small default never reaches its answer)
            room = MAX_CONTEXT - len(ids)
            if room < 1:
                print(f"[req] {self.path} prompt {len(ids)} tok > context {MAX_CONTEXT}: 400", file=sys.stderr, flush=True)
                return self._json(400, {"error": {"message": f"prompt {len(ids)} tokens exceeds {MAX_CONTEXT} "
                                                             "(engine context capacity)",
                                                  "type": "invalid_request_error"}})
            asked = req.get("max_completion_tokens") or req.get("max_tokens")
            max_new = min(int(asked), room) if asked else room
            def samp(k, off):   # the request's value, else the model's default, else off
                v = req.get(k)
                return v if v is not None else tok.sampling.get(k, off)
            temperature = float(samp("temperature", 1.0))
            params = dict(max_new=max_new, max_open=not asked, temperature=temperature,
                          top_k=int(samp("top_k", 0)), top_p=float(samp("top_p", 1.0)),
                          min_p=float(samp("min_p", 0.0)),
                          seed=int(req["seed"]) if req.get("seed") is not None else secrets.randbits(63),
                          draft=bool(req.get("draft", True)), ignore_eos=bool(req.get("ignore_eos", False)),
                          stop_ids=tok.stop_ids, presence_penalty=float(req.get("presence_penalty") or 0.0),
                          frequency_penalty=float(req.get("frequency_penalty") or 0.0),
                          repetition_penalty=float(req.get("repetition_penalty") or 1.0), images=images,
                          cache_key=cache_key, grids=grids, snap_at=tok.snap_at(ids) if chat or req.get("snap") else 0,
                          record=dumped, steer=steer)
            # logprobs: chat "logprobs": true + "top_logprobs": k; completions "logprobs": k (OpenAI); paired with the tokens
            lpv = req.get("logprobs")
            n_lp = (int(req.get("top_logprobs") or 0) if lpv else -1) if chat else (int(lpv) if lpv not in (None, False) else -1)
            n_lp = min(n_lp, 20)
            if n_lp >= 0 and tok.tc_style == "dsml":   # DeepSeek-V4.1's engine has no row_logprobs (it would abort)
                return self._json(400, {"error": {"message": "logprobs are not supported for this model",
                                                  "type": "invalid_request_error"}})
            lp_wait, lp_out = [], []   # entries waiting for their tokens; paired entries (token id, logprob, tops)
            if n_lp >= 0:
                params.update(logprobs=n_lp, on_logprobs=lp_wait.extend)

            def pair_lp(t):
                if n_lp < 0:
                    return []
                got = [(tid, lp, tops) for tid, (lp, tops) in zip(t, lp_wait[:len(t)])]
                del lp_wait[:len(t)]
                return got

            def tok_str(tid):
                return tok.tk.decode([tid], skip_special_tokens=False)

            def completion_lp(entries, offset):
                toks = [tok_str(tid) for tid, _, _ in entries]
                offs, o = [], offset
                for t in toks:
                    offs.append(o)
                    o += len(t)
                return {"tokens": toks, "token_logprobs": [lp for _, lp, _ in entries],
                        "top_logprobs": [{tok_str(i): v for i, v in tops} for _, _, tops in entries], "text_offset": offs}

            def chat_lp(entries):
                return [{"token": tok_str(tid), "logprob": lp, "bytes": list(tok_str(tid).encode()),
                         "top_logprobs": [{"token": tok_str(i), "logprob": v, "bytes": list(tok_str(i).encode())} for i, v in tops]}
                        for tid, lp, tops in entries]
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:16]
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            stream = bool(req.get("stream", False))
            usage_wanted = bool((req.get("stream_options") or {}).get("include_usage", False))

            def choice(text, finish, delta):
                if chat:
                    return {"index": 0, ("delta" if delta else "message"): ({"content": text} if delta else {"role": "assistant", "content": text}), "finish_reason": finish}
                return {"index": 0, "text": text, "finish_reason": finish, "logprobs": None}

            detok = Detok(tok.tk)
            split = chat and split_reasoning   # reasoning_content / tool_calls parsing
            rf = req.get("response_format") or {}
            json_mode = chat and rf.get("type") in ("json_object", "json_schema")
            in_think = split and not forced and toolcalls.opens_thinking(prompt)
            pp = req.get("parallel_parts")
            if pp not in (None, False, 0, 1):
                if not isinstance(pp, int) or isinstance(pp, bool) or pp < 2 or pp > 8:
                    return self._json(400, {"error": {"message": "parallel_parts must be an integer between 2 and 8",
                                                      "type": "invalid_request_error"}})
                if not chat or tools or json_mode or images or n_lp >= 0:
                    return self._json(400, {"error": {"message": "parallel_parts requires a plain chat request (no tools, response_format, media, or logprobs)",
                                                      "type": "invalid_request_error"}})
                try:
                    if run_parallel_writers(self, engine, tok, req, kw, params, pp, asked, max_new, rid, created,
                                            resp_model, stream, usage_wanted, ids, tm):
                        return
                except (ValueError, RuntimeError) as e:
                    return self._json(500 if isinstance(e, RuntimeError) else 400,
                                      {"error": {"message": str(e), "type": "server_error" if isinstance(e, RuntimeError) else "invalid_request_error"}})
            if json_mode and engine.grammar and not forced:   # grammar-constrained JSON answer
                schema = (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None
                params.update(json_mode=True, json_schema=json.dumps(schema) if schema else None,
                              after_token=tok.think_end if in_think else -1,
                              escape_token=tok.tool_call if tools else -1)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send(o):
                    if lp_out and o.get("choices"):   # logprobs of the tokens behind this chunk
                        ch = o["choices"][0]
                        ch["logprobs"] = {"content": chat_lp(lp_out)} if chat else completion_lp(lp_out, 0)
                        lp_out.clear()
                    if self._gone:
                        return
                    try:
                        self.wfile.write(f"data: {json.dumps(o)}\n\n".encode())
                        self.wfile.flush()
                        sent_t[0] = time.monotonic()
                    except OSError:   # BrokenPipe / ConnectionReset: the client left; on_tokens ends the generation
                        self._gone = True

                sent_t = [time.monotonic()]
                sent_vis = [0]
                held_toks = [0]

                def keep_alive():
                    now_m = time.monotonic()
                    if held_toks[0] > 0 and now_m - sent_t[0] >= 1.0:
                        ht = held_toks[0]
                        held_toks[0] = 0
                        send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": None} if chat else choice("", None, True)],
                              "slipstream": {"held_tokens": ht}})
                    elif now_m - sent_t[0] >= KEEPALIVE_S:
                        send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": None} if chat else choice("", None, True)]})
                if chat:
                    send({"id": rid, "object": obj + ".chunk", "created": created, "model": resp_model,
                          "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

                splitter = toolcalls.StreamSplitter(in_think, tools, json_mode, style=tok.tc_style) if split else None

                sizes = {"reasoning": 0, "content": 0}
                streamed_tc = set()

                def send_delta(kind, payload):
                    if kind == "tool_call":
                        streamed_tc.add(payload["index"])
                        sent_vis[0] += 1
                        send({"id": rid, "object": obj + ".chunk", "created": created, "model": resp_model,
                              "choices": [{"index": 0, "delta": {"tool_calls": [payload]}, "finish_reason": None}]})
                        return
                    key = "reasoning_content" if kind == "reasoning" else "content"
                    sizes["reasoning" if kind == "reasoning" else "content"] += len(payload)
                    sent_vis[0] += 1
                    send({"id": rid, "object": obj + ".chunk", "created": created, "model": resp_model,
                          "choices": [{"index": 0, "delta": {key: payload}, "finish_reason": None}]})

                if splitter and forced:
                    for kind, payload in splitter.push(forced):
                        send_delta(kind, payload)

                cb_s = [0.0]   # host time inside the token callbacks (detok, split, JSON, socket)

                stopper = StopText(req.get("stop"))

                def emit(piece):
                    if piece and splitter:
                        for kind, text in splitter.push(piece):
                            send_delta(kind, text)
                    elif piece:
                        sizes["content"] += len(piece)
                        sent_vis[0] += 1
                        send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                              "choices": [choice(piece, None, True)]})

                use_async_stream = (os.environ.get("VE_ASYNC_STREAM", "1") != "0" and not stopper.stops and n_lp < 0)
                if use_async_stream:
                    # Zero-bubble async SSE emitter: decouples BPE detok, StreamSplitter, JSON dumps, and blocking
                    # TCP socket writes from the C++ Scheduler GPU thread (~1 us callback instead of ~0.5-1 ms).
                    emit_q = queue.Queue()
                    first_tok_seen = [False]

                    def _stream_worker():
                        while True:
                            try:
                                item = emit_q.get(timeout=0.5)
                            except queue.Empty:
                                if not self.client_gone():
                                    keep_alive()
                                continue
                            if item is None:
                                break
                            if not item:
                                keep_alive()
                                self.client_gone()
                                continue
                            c0 = time.perf_counter()
                            v0 = sent_vis[0]
                            emit(stopper.push(detok.push(item)))
                            if sent_vis[0] == v0:
                                held_toks[0] += len(item)
                            else:
                                held_toks[0] = 0
                            keep_alive()
                            cb_s[0] += time.perf_counter() - c0 + 1e-9

                    emit_thread = threading.Thread(target=_stream_worker, daemon=True)
                    emit_thread.start()

                    def on_tokens(t):
                        if self._gone or SHUTDOWN.is_set():
                            return False
                        if t and not first_tok_seen[0]:
                            first_tok_seen[0] = True
                            tm.mark("first token")
                        emit_q.put(t)
                        return not self._gone

                    tm.mark("headers")
                    try:
                        st = engine.generate(ids, on_tokens=on_tokens, **params)
                    except (ValueError, RuntimeError) as e:   # invalid request / engine error: the stream carries it
                        emit_q.put(None)
                        emit_thread.join()
                        kind = "invalid_request_error" if isinstance(e, ValueError) else "server_error"
                        send({"error": {"message": str(e), "type": kind}})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    emit_q.put(None)
                    emit_thread.join()
                else:
                    def on_tokens(t):
                        if not t:   # between prompt chunks: does the client still want the reply?
                            keep_alive()
                            return not self.client_gone()
                        c0 = time.perf_counter()
                        if not cb_s[0]:
                            tm.mark("first token")
                        lp_out.extend(pair_lp(t))
                        v0 = sent_vis[0]
                        emit(stopper.push(detok.push(t)))
                        if sent_vis[0] == v0:
                            held_toks[0] += len(t)
                        else:
                            held_toks[0] = 0
                        keep_alive()
                        cb_s[0] += time.perf_counter() - c0 + 1e-9
                        return not stopper.done and not self.client_gone()   # a stop string / a gone client end it
                    tm.mark("headers")
                    try:
                        st = engine.generate(ids, on_tokens=on_tokens, **params)
                    except (ValueError, RuntimeError) as e:   # invalid request / engine error: the stream carries it
                        kind = "invalid_request_error" if isinstance(e, ValueError) else "server_error"
                        send({"error": {"message": str(e), "type": kind}})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        self.close_connection = True
                        return
                tm.mark(f"generate (callbacks {1e3 * cb_s[0]:.1f})")
                emit(stopper.flush())
                if lp_out:   # logprobs of tokens whose text was held back: their own chunk
                    send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                          "choices": [choice("", None, True)]})
                finish = "length" if st["new_tokens"] >= (st.get("max_new") or params["max_new"]) and not stopper.done else "stop"
                if splitter:
                    rest, calls = splitter.finish()
                    for kind, payload in rest:
                        send_delta(kind, payload)
                    if streamed_tc:
                        finish = "tool_calls"
                    elif calls:
                        send({"id": rid, "object": obj + ".chunk", "created": created, "model": resp_model,
                              "choices": [{"index": 0, "delta": {"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]},
                                           "finish_reason": None}]})
                        finish = "tool_calls"
                send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                      "choices": [choice("", finish, True)]})
                if usage_wanted:
                    send({"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": resp_model,
                          "choices": [], "usage": {"prompt_tokens": len(ids), "completion_tokens": int(st["new_tokens"]),
                                    "prompt_tokens_details": {"cached_tokens": int(st["cached_tokens"])},
                                                   "total_tokens": len(ids) + int(st["new_tokens"])},
                          "slipstream": st})
                if not self._gone:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        self._gone = True
                if self._gone:
                    finish = "client gone"
                tm.mark("finish")
                tm.report(st)
                if dump_base:
                    dump_reply(dump_base, req, st, finish, dumped, tok.tk)
                req_log(self.path, req, ids, asked, max_new, st, finish, len(calls) if splitter else 0, True,
                        reply_info(in_think, stopper, sizes["reasoning"], sizes["content"], images))
                self.close_connection = True
            else:
                out = []
                stopper, sdet = StopText(req.get("stop")), Detok(tok.tk)
                kept = []

                def on_tokens(t):
                    if not t:
                        return not self.client_gone()
                    out.extend(t)
                    lp_out.extend(pair_lp(t))
                    if stopper.stops:
                        kept.append(stopper.push(sdet.push(t)))
                    return not stopper.done and not self.client_gone()   # a stop string / a gone client end it
                try:
                    st = engine.generate(ids, on_tokens=on_tokens, **params)
                except ValueError as e:
                    return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                except RuntimeError as e:   # engine error: an answer instead of a dropped connection
                    return self._json(500, {"error": {"message": str(e), "type": "server_error"}})
                tm.mark("generate")
                text = forced + ("".join(kept) + stopper.flush() if stopper.stops else tok.tk.decode(out, skip_special_tokens=False))
                finish = "length" if st["new_tokens"] >= (st.get("max_new") or params["max_new"]) and not stopper.done else "stop"
                n_calls = 0
                if split:
                    msg = toolcalls.final_message(text, in_think, tools, json_mode, style=tok.tc_style)
                    if msg.get("tool_calls"):
                        finish = "tool_calls"
                        n_calls = len(msg["tool_calls"])
                    ch = {"index": 0, "message": msg, "finish_reason": finish}
                else:
                    ch = choice(text, finish, False)
                if n_lp >= 0:
                    ch["logprobs"] = {"content": chat_lp(lp_out)} if chat else completion_lp(lp_out, 0)
                m = ch.get("message") or {}
                if self._gone:
                    finish = "client gone"
                if dump_base:
                    dump_reply(dump_base, req, st, finish, dumped, tok.tk)
                req_log(self.path, req, ids, asked, max_new, st, finish, n_calls, False,
                        reply_info(in_think, stopper, len(m.get("reasoning_content") or ""),
                                   len(m.get("content") or ch.get("text") or ""), images))
                if self._gone:
                    return
                self._json(200, {"id": rid, "object": obj, "created": created, "model": resp_model,
                                 "choices": [ch],
                                 "usage": {"prompt_tokens": len(ids), "completion_tokens": int(st["new_tokens"]),
                                    "prompt_tokens_details": {"cached_tokens": int(st["cached_tokens"])},
                                           "total_tokens": len(ids) + int(st["new_tokens"])},
                                 "slipstream": st})
                tm.mark("finish")
                tm.report(st)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-V", "--version", action="version", version=f"slipstream-vserve {ss_version.get_version()}")
    ap.add_argument("--weights", default=os.path.expanduser("~/vmodels/qwen38fn7"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--lib", default=os.environ.get("VE_LIB") or os.path.join(HERE, "..", "engine", "build", "libslipstream.so"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--arena-gb", type=float, default=110.0)
    ap.add_argument("--model-name", default="Qwen3.8-Flash-Next")
    ap.add_argument("--no-split-reasoning", action="store_true",
                    help="chat replies keep the reasoning (<think> block) in content, tool calls unparsed")
    a = ap.parse_args()
    # Expand ~ (and globs) in VE_* path variables so remote launches resolve against the serving node's own filesystem.
    for k, v in list(os.environ.items()):
        if k.startswith("VE_") and v.startswith("~"):
            p = os.path.expanduser(v)
            if any(c in p for c in "*?["):
                hits = sorted(glob.glob(p))
                if hits:
                    p = hits[0]
            os.environ[k] = p
    # Optional leader-only vision tower: skip cleanly if weights were not converted yet
    vis = os.environ.get("VE_VISION")
    if vis and not os.path.exists(vis):
        print(f"[vserve] VE_VISION path {vis} not found; starting without vision", flush=True)
        os.environ.pop("VE_VISION", None)
    w_exp = os.path.expanduser(a.weights)
    if a.snapshot is None:
        if os.path.exists(os.path.join(w_exp, "tokenizer.json")):
            a.snapshot = w_exp
        else:
            a.snapshot = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/*")
    snaps = sorted(glob.glob(os.path.expanduser(a.snapshot)))
    if not snaps:
        sys.exit(f"[vserve] snapshot not found: {a.snapshot}\n"
                 f"Download the Hugging Face snapshot or pass --snapshot <dir>.")
    snap = snaps[-1]
    tok = Tok(snap)
    eng = Engine(a.lib, os.path.expanduser(a.weights), a.arena_gb)
    global MAX_CONTEXT
    if eng.max_pos > 0:
        MAX_CONTEXT = eng.max_pos
    print(f"[vserve] context window {MAX_CONTEXT} tokens", flush=True)
    eng.set_tokenizer(tok.tokenizer_json)
    class _HTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    srv = _HTTPServer((a.host, a.port), make_handler(eng, tok, a.model_name, not a.no_split_reasoning))
    # SIGTERM (ctl.sh stop, the router stopping an idle model): the running requests end at their next token, the
    # engine closes (the prefix cache on disk takes the slots' snapshots: VE_PREFIX_DISK) and the follower stops
    signal.signal(signal.SIGTERM, lambda *_: (SHUTDOWN.set(), threading.Thread(target=srv.shutdown, daemon=True).start()))
    print(f"[vserve] {a.model_name} on http://{a.host}:{a.port}/v1", flush=True)
    srv.serve_forever()
    t = time.time()
    eng.close()
    print(f"[vserve] engine closed in {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
