#!/usr/bin/env python3
"""Image generation server (OpenAI Images API shape) on top of a headless ComfyUI running Qwen-Image 2.1.

    POST /v1/images/generations   JSON: model, prompt, n (1-4), size "WxH" (default 1024x1024, up to 2048x2048),
                                  seed, steps (default 25), negative_prompt, response_format b64_json (default) | url,
                                  output_format png (default) | jpeg | webp
    POST /v1/images/edits         multipart (image or image[] files, up to 4, + the fields above) or JSON ("image" /
                                  "images": data URLs / base64); the output takes the first image's size (at most
                                  2048 x 2048 pixels) unless "size" is given
    GET  /v1/images/files/<name>  an image of an earlier response_format=url request (kept 7 days)
    GET  /health

Requests run one at a time (the GPU is the limit); a request waits for its images. The graphs are ComfyUI's own Qwen
Image 2.1 templates (text to image, image edit; euler, 25 steps, cfg 1). Needs PIL (run it with ComfyUI's Python).

    python imagegen.py --comfy http://127.0.0.1:8189 --port 18091 [--comfy-dir ~/comfy/ComfyUI]
"""
import argparse
import base64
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

from comfy_client import Comfy, decode_image, image_size, parse_body, size_for_aspect

MODELS = {   # served name -> files; VG_QIMG_UNET: another diffusion model file (e.g. our NVFP4 build)
    "Qwen-Image-2.1": {
        "unet": os.environ.get("VG_QIMG_UNET", "qwen_image_2.1_int8_convrot.safetensors"),
        "clip": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
    }
}
MAX_PIXELS = 2048 * 2048
KEEP_S = 7 * 86400


def qimg_graph(f, prompt, negative, w, h, seed, steps, prefix, refs=()):
    """ComfyUI API-format graph of Qwen Image 2.1: text to image, or an edit of the reference images `refs` (input file
    names; the latent then takes the first reference's size, as the template)."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": f["unet"], "weight_dtype": "default"}},
        "cache": {"class_type": "QwenImage21Cache", "inputs": {"model": ["unet", 0], "device": "auto", "dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": f["clip"], "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": f["vae"]}},
        "enc": {"class_type": "TextEncodeQwenImage21",
                "inputs": {"clip": ["clip", 0], "prompt": prompt, "negative_prompt": negative, "resolution": 0}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "sample": {"class_type": "KSampler",
                   "inputs": {"model": ["cache", 0], "positive": ["enc", 0], "negative": ["enc", 1], "latent_image": ["latent", 0],
                              "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": prefix}},
    }
    if refs:
        g["enc"]["inputs"]["vae"] = ["vae", 0]
        for i, name in enumerate(refs, 1):
            g[f"ref{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            g["enc"]["inputs"][f"images.image_{i}"] = [f"ref{i}", 0]
        if w is None:   # the first reference's size (the encoder's empty latent)
            del g["latent"]
            g["sample"]["inputs"]["latent_image"] = ["enc", 2]
    return g


class Images:
    def __init__(self, comfy, comfy_dir):
        self.comfy = Comfy(comfy, "imagegen")
        self.comfy_dir = os.path.expanduser(comfy_dir)
        self.files = os.path.join(self.comfy_dir, "..", "igen")
        os.makedirs(self.files, exist_ok=True)
        self.lock = threading.Lock()
        now = time.time()
        for n in os.listdir(self.files):   # expire old url-mode files
            if now - os.path.getmtime(os.path.join(self.files, n)) > KEEP_S:
                os.remove(os.path.join(self.files, n))

    def generate(self, req, files, edit):
        from PIL import Image
        model = req.get("model") or next(iter(MODELS))
        if model not in MODELS:
            model = next(iter(MODELS)) if len(MODELS) == 1 else model
        if model not in MODELS:
            raise ValueError(f"unknown model {model}; served: {', '.join(MODELS)}")
        prompt = str(req.get("prompt") or "")
        if not prompt:
            raise ValueError("prompt is required")
        n = int(req.get("n") or 1)
        if not 1 <= n <= 4:
            raise ValueError("n must be 1-4")
        refs = []
        if edit:
            imgs = files.get("image", []) + files.get("images", [])
            if not imgs:
                raise ValueError("an edit needs at least one image (multipart image / image[], or JSON image / images)")
            if len(imgs) > 4:
                raise ValueError("at most 4 images")
            refs = [decode_image(v) for v in imgs]
        size = str(req.get("size") or ("auto" if edit else "1024x1024"))
        if size == "auto" and refs:
            iw, ih = image_size(refs[0])
            w, h = (iw, ih) if iw * ih <= MAX_PIXELS else size_for_aspect(iw, ih, MAX_PIXELS)
            w, h = max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
        else:
            try:
                w, h = (int(x) for x in ("1024x1024" if size == "auto" else size).lower().split("x"))
            except ValueError:
                raise ValueError(f"size must be WIDTHxHEIGHT or auto, got {size}")
            w, h = max(32, w // 32 * 32), max(32, h // 32 * 32)
        if w * h > MAX_PIXELS:
            raise ValueError("at most 2048 x 2048 pixels")
        fmt = str(req.get("output_format") or "png").lower()
        if fmt not in ("png", "jpeg", "webp"):
            raise ValueError("output_format must be png, jpeg or webp")
        seed = int(req["seed"]) if req.get("seed") not in (None, "") else random.randrange(1 << 48)
        steps = int(req.get("steps") or 25)
        rid = uuid.uuid4().hex[:16]
        names = []
        for i, data in enumerate(refs):   # the references at the output size (crop: the encoder keeps their aspect)
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if im.width * im.height > MAX_PIXELS:
                im = im.resize(size_for_aspect(im.width, im.height, MAX_PIXELS, 1), Image.LANCZOS)
            name = f"igen_{rid}_ref{i}.png"
            im.save(os.path.join(self.comfy_dir, "input", name))
            names.append(name)
        out = []
        t0 = time.time()
        with self.lock:
            try:
                for k in range(n):
                    g = qimg_graph(MODELS[model], prompt, str(req.get("negative_prompt") or ""), w, h, seed + k, steps,
                                   f"igen/{rid}_{k}", names)
                    res = self.comfy.wait(self.comfy.submit(g))
                    if not res:
                        raise RuntimeError("no image in the outputs")
                    path = os.path.join(self.comfy_dir, "output", res[0].get("subfolder", ""), res[0]["filename"])
                    im = Image.open(path).convert("RGB")
                    buf = io.BytesIO()
                    im.save(buf, {"jpeg": "JPEG", "webp": "WEBP", "png": "PNG"}[fmt], **({"quality": 95} if fmt != "png" else {}))
                    os.remove(path)
                    out.append(buf.getvalue())
            finally:
                for name in names:
                    p = os.path.join(self.comfy_dir, "input", name)
                    if os.path.exists(p):
                        os.remove(p)
        print(time.strftime("%H:%M:%S"), f"[imagegen] {'edit' if edit else 'generate'} {n} x {w}x{h}, {steps} steps in "
              f"{time.time() - t0:.1f} s", flush=True)
        data = []
        for k, b in enumerate(out):
            if req.get("response_format") == "url":
                name = f"{rid}_{k}.{fmt}"
                with open(os.path.join(self.files, name), "wb") as f:
                    f.write(b)
                data.append({"url": f"/v1/images/files/{name}"})
            else:
                data.append({"b64_json": base64.b64encode(b).decode()})
        return {"created": int(time.time()), "data": data, "model": model, "size": f"{w}x{h}", "seed": seed,
                "output_format": fmt, "generation_s": round(time.time() - t0, 1)}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):   # a client (the router) closing a kept-alive connection
        import sys
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def make_handler(images):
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

        def do_GET(self):
            p = urllib.parse.urlparse(self.path).path.rstrip("/")
            if p in ("/health", "/v1/health"):
                try:
                    images.comfy.call("/system_stats")
                except Exception:
                    return self._json(503, {"ok": False})
                return self._json(200, {"ok": True})
            if p == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": m, "object": "model", "kind": "image"} for m in MODELS]})
            m = re.match(r"^/v1/images/files/([A-Za-z0-9_]+\.(png|jpeg|webp))$", p)
            if m and os.path.exists(os.path.join(images.files, m.group(1))):
                with open(os.path.join(images.files, m.group(1)), "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/" + m.group(2))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path.rstrip("/")
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            if p not in ("/v1/images/generations", "/v1/images/edits"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                fields, files = parse_body(self.headers, body, ("image", "images"))
                res = images.generate(fields, files, p.endswith("/edits"))
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:
                return self._json(500, {"error": {"message": str(e), "type": "server_error"}})
            self._json(200, res)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", default="http://127.0.0.1:8189")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--comfy-dir", default="~/comfy/ComfyUI")
    a = ap.parse_args()
    srv = Server((a.host, a.port), make_handler(Images(a.comfy, a.comfy_dir)))
    print(f"[imagegen] listening on {a.host}:{a.port}, ComfyUI {a.comfy}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
