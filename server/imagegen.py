#!/usr/bin/env python3
"""Image generation server (OpenAI Images API shape) running Qwen-Image 2.1 through its diffusers pipeline.

    POST /v1/images/generations   JSON: model, prompt, n (1-4), size "WxH" (default 1024x1024, up to 2752x1536 pixels),
                                  seed, steps (default 40), negative_prompt with true_cfg_scale (default 1: no guidance),
                                  response_format b64_json (default) | url, output_format png (default) | jpeg | webp
    POST /v1/images/edits         multipart (image or image[] files, up to 10, + the fields above) or JSON ("image" /
                                  "images": data URLs / base64); the output takes the first image's size (within the
                                  pixel limit above) unless "size" is given
    GET  /v1/images/files/<name>  an image of an earlier response_format=url request (kept 7 days)
    GET  /health

Requests run one at a time (the GPU is the limit); a request waits for its images. Run it with ~/media-venv's Python.

    python imagegen.py --port 18091 [--data-dir ~/media/igen]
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

from media_common import decode_image, image_size, load_part, parse_body, prefetch, require_free_gb, size_for_aspect

REPO = "Qwen/Qwen-Image-2.1"
MODEL = "Qwen-Image-2.1"
MAX_PIXELS = 2752 * 1536
KEEP_S = 7 * 86400


class QwenImage:
    def __init__(self, repo):
        import torch
        from diffusers import QwenImage21Pipeline
        self.torch = torch
        require_free_gb(42)
        gb, s = prefetch(repo, "*")
        print(time.strftime("%H:%M:%S"), f"[imagegen] {gb:.0f} GB read in {s:.0f} s", flush=True)
        parts = {name: load_part(repo, name, dtype=torch.bfloat16, device_map="cuda") for name in ("transformer", "text_encoder", "vae")}
        self.pipe = QwenImage21Pipeline.from_pretrained(repo, dtype=torch.bfloat16, **parts)

    def generate(self, prompt, negative, true_cfg, w, h, seed, steps, refs):
        """A PIL image; refs: the PIL images to edit (none: text to image)."""
        extra = {"image": refs} if refs else {}
        if negative and true_cfg > 1:
            extra["negative_prompt"] = negative
        return self.pipe(prompt=prompt, width=w, height=h, num_inference_steps=steps, true_cfg_scale=true_cfg,
                         generator=self.torch.Generator("cuda").manual_seed(seed), **extra).images[0]


class Images:
    def __init__(self, generator, data_dir):
        self.generator = generator
        self.files = os.path.expanduser(data_dir)
        os.makedirs(self.files, exist_ok=True)
        self.lock = threading.Lock()
        now = time.time()
        for n in os.listdir(self.files):   # expire old url-mode files
            if now - os.path.getmtime(os.path.join(self.files, n)) > KEEP_S:
                os.remove(os.path.join(self.files, n))

    def generate(self, req, files, edit):
        from PIL import Image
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
            if len(imgs) > 10:
                raise ValueError("at most 10 images")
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
            raise ValueError(f"at most {MAX_PIXELS} pixels (2752 x 1536)")
        fmt = str(req.get("output_format") or "png").lower()
        if fmt not in ("png", "jpeg", "webp"):
            raise ValueError("output_format must be png, jpeg or webp")
        seed = int(req["seed"]) if req.get("seed") not in (None, "") else random.randrange(1 << 48)
        steps = int(req.get("steps") or 40)
        rid = uuid.uuid4().hex[:16]
        ref_images = [Image.open(io.BytesIO(data)) for data in refs]
        out = []
        t0 = time.time()
        with self.lock:
            for k in range(n):
                im = self.generator.generate(prompt, str(req.get("negative_prompt") or ""), float(req.get("true_cfg_scale") or 1),
                                             w, h, seed + k, steps, ref_images)
                if fmt == "jpeg":   # the only format here without an alpha channel
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, {"jpeg": "JPEG", "webp": "WEBP", "png": "PNG"}[fmt], **({"quality": 95} if fmt != "png" else {}))
                out.append(buf.getvalue())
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
        return {"created": int(time.time()), "data": data, "model": MODEL, "size": f"{w}x{h}", "seed": seed,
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
                return self._json(200, {"ok": True})
            if p == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "kind": "image"}]})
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
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--data-dir", default="~/media/igen")
    a = ap.parse_args()
    srv = Server((a.host, a.port), make_handler(Images(QwenImage(a.repo), a.data_dir)))
    print(f"[imagegen] listening on {a.host}:{a.port}, {a.repo}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
