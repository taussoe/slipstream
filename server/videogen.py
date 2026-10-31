#!/usr/bin/env python3
"""Video generation server (OpenAI Videos API shape) on top of a headless ComfyUI that runs the model's graph.

    POST   /v1/videos                JSON or multipart/form-data:
             model, prompt, seconds (or duration), size "WxH", seed, steps, turbo, image_fit (crop | pad | stretch)
             input_reference (or first_frame): the first frame, last_frame: the last frame (image-to-video), each a
             multipart file or in JSON a data URL / base64 string; png, jpeg or webp, at most 20 MB. Without "size" an
             image request gets the image's aspect ratio at ~768x448 pixels.
    GET    /v1/videos                every job
    GET    /v1/videos/<id>           job: status queued | in_progress | completed | failed | cancelled, progress 0-100
    GET    /v1/videos/<id>/content   the MP4 (H.264 + AAC, 24 fps)
    POST   /v1/videos/<id>/cancel    stops a queued or running job (the GPU is free within a sampling step)
    DELETE /v1/videos/<id>           cancels it if needed, deletes the file and the record
    GET    /health

One job runs at a time (the GPU is the limit); the others wait in order. Jobs and their files live on disk (kept 7
days), so they survive a restart of this server. The graph is MiniMax H3 (text / image to video) with the 8-step
Turbo LoRA, as in ComfyUI's own template. Needs PIL (run it with ComfyUI's Python).

    python videogen.py --comfy http://127.0.0.1:8188 --port 18090 [--comfy-dir ~/comfy/ComfyUI]
"""
import argparse
import json
import os
import random
import re
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from comfy_client import Comfy, JobStore, decode_image, fit_image, image_size, parse_body, size_for_aspect

MODELS = {   # served name -> files (ComfyUI model folders); VG_H3_UNET: another diffusion model file, VG_H3_MERGED=1: it
    # already has the Turbo LoRA merged in (video/h3_nvfp4.py)
    "MiniMax-H3": {
        "unet": os.environ.get("VG_H3_UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        "lora_merged": os.environ.get("VG_H3_MERGED") == "1",
        "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae": "minimax_h3_video_vae_int8_convrot.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "turbo_lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    }
}
I2V_AREA = 768 * 448   # pixels of an image request without a size (H3's fast canvas)


def frames_for(seconds):
    """Frame count at 24 fps on H3's 17k + 5 grid (as ComfyUI's template)."""
    n = max(5, round(seconds * 24))
    return n + (5 - n % 17) % 17


def h3_graph(f, prompt, width, height, seconds, seed, steps, turbo, prefix, first=None, last=None):
    """ComfyUI API-format graph of H3 text / image to video (first / last: input image file names)."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": f["unet"], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": f["clip"], "type": "minimax", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": f["vae"]}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": f["audio_vae"]}},
        "cond": {"class_type": "MiniMaxH3ImageToVideo",
                 "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "width": width, "height": height,
                            "length": frames_for(seconds)}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["model", 0], "conditioning": ["cond", 0]}},
        "sigmas": {"class_type": "BasicScheduler", "inputs": {"model": ["model", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "sample": {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0], "sigmas": ["sigmas", 0],
                              "latent_image": ["cond", 1]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "adecode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0], "fps": 24}},
        "save": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    for key, name in (("first_frame", first), ("last_frame", last)):
        if name:
            g[key] = {"class_type": "LoadImage", "inputs": {"image": name}}
            g["cond"]["inputs"][key] = [key, 0]
    if turbo and not f.get("lora_merged"):
        g["model"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": f["turbo_lora"], "strength_model": 1.0}}
    else:   # the base model (20 steps), or one with the Turbo LoRA merged in
        for k in ("guider", "sigmas"):
            g[k]["inputs"]["model"] = ["unet", 0]
    return g


class Jobs:
    PUBLIC = ("id", "object", "model", "status", "progress", "created_at", "completed_at", "size", "seconds", "seed",
              "steps", "error", "generation_s", "image_to_video")

    def __init__(self, comfy, comfy_dir):
        self.comfy = Comfy(comfy, "videogen")
        self.comfy_dir = os.path.expanduser(comfy_dir)
        self.store = JobStore(os.path.join(self.comfy_dir, "..", "vgen", "jobs.json"))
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
        model = req.get("model") or "MiniMax-H3"
        if model not in MODELS:
            model = next(iter(MODELS)) if len(MODELS) == 1 else model   # an alias of the one served model
        if model not in MODELS:
            raise ValueError(f"unknown model {model}; served: {', '.join(MODELS)}")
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
            w, h = size_for_aspect(*image_size(first or last), I2V_AREA)
        else:
            w, h = 1344, 768
        seconds = float(req.get("seconds") or req.get("duration") or 5)
        if not 0.2 <= seconds <= 15:
            raise ValueError("seconds must be between 0.2 and 15")
        fit = str(req.get("image_fit") or "crop")
        turbo = str(req.get("turbo", True)).lower() not in ("false", "0", "no")
        jid = "video_" + uuid.uuid4().hex[:16]
        j = {"id": jid, "object": "video", "model": model, "status": "queued", "progress": 0, "created_at": int(time.time()),
             "prompt": prompt, "size": f"{w}x{h}", "seconds": str(seconds),
             "seed": int(req["seed"]) if req.get("seed") not in (None, "") else random.randrange(1 << 48),
             "steps": int(req.get("steps") or (8 if turbo else 20)), "turbo": turbo, "image_to_video": bool(first or last)}
        for key, data in (("first", first), ("last", last)):   # into ComfyUI's input folder, already at the video's size
            if data:
                name = f"vgen_{jid}_{key}.png"
                path = os.path.join(self.comfy_dir, "input", name)
                with open(path, "wb") as f:
                    f.write(fit_image(data, w, h, fit))
                j[f"{key}_name"], j[f"{key}_path"] = name, path
        with self.cv:
            self.jobs[jid] = j
            self.order.append(jid)
            self.cv.notify_all()
        self.store.save()
        return j

    def cancel(self, jid):
        """Stops a job: a queued one never starts, a running one is interrupted in ComfyUI. Returns the job or None."""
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
        if j.get("prompt_id"):
            self.comfy.interrupt()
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
        out = {k: j[k] for k in self.PUBLIC if k in j}
        if j["status"] == "in_progress" and j.get("prompt_id"):   # step progress from ComfyUI's websocket
            p = self.comfy.progress.get(j["prompt_id"]) or {}
            node = p.get("node")
            if node == "sample" and p.get("max"):
                out["progress"] = 5 + int(80 * p["value"] / p["max"])
            elif node in ("decode", "adecode", "video", "save"):
                out["progress"] = 90
            else:
                out["progress"] = 3 if node else 0
        return out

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
                j.pop("prompt_id", None)
            self.store.save()
            t0 = time.time()
            try:
                w, h = (int(x) for x in j["size"].split("x"))
                g = h3_graph(MODELS[j["model"]], j["prompt"], w, h, float(j["seconds"]), j["seed"], j["steps"], j["turbo"],
                             f"vgen/{jid}", j.get("first_name"), j.get("last_name"))
                j["prompt_id"] = self.comfy.submit(g)
                if j.get("cancel"):   # cancelled between the dequeue and the submit
                    self.comfy.interrupt()
                files = self.comfy.wait(j["prompt_id"], lambda: j.get("cancel"))
                if not files:
                    raise RuntimeError("no video in the outputs")
                j["file"] = os.path.join(self.comfy_dir, "output", files[0].get("subfolder", ""), files[0]["filename"])
                j["status"], j["progress"] = "completed", 100
            except Exception as e:
                if j.get("cancel"):
                    j["status"] = "cancelled"
                else:
                    j["status"], j["error"] = "failed", {"message": str(e)}
            self.comfy.progress.pop(j.get("prompt_id"), None)
            j["completed_at"] = int(time.time())
            j["generation_s"] = round(time.time() - t0, 1)
            self.store.save()
            print(time.strftime("%H:%M:%S"), f"[videogen] {jid} {j['status']} in {j['generation_s']} s "
                  f"({j['size']}, {j['seconds']} s, {j['steps']} steps{', image' if j.get('image_to_video') else ''})", flush=True)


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
                try:
                    jobs.comfy.call("/system_stats")
                except Exception:
                    return self._json(503, {"ok": False})
                return self._json(200, {"ok": True})
            if p == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": m, "object": "model", "kind": "video"} for m in MODELS]})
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
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--comfy-dir", default="~/comfy/ComfyUI")
    a = ap.parse_args()
    srv = Server((a.host, a.port), make_handler(Jobs(a.comfy, a.comfy_dir)))
    print(f"[videogen] listening on {a.host}:{a.port}, ComfyUI {a.comfy}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
