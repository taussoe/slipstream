"""The media servers' APIs with fake generators (no GPU): ~/media-venv/bin/python test_media.py

Video jobs from submit to the MP4 bytes, the request checks, cancelling a running job between sampling steps, and images
in every output format, and the loaders' FileReader. The pipelines themselves are not run here.
"""
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image

import imagegen
import videogen


class FakeVideo:
    def __init__(self):
        self.calls = []
        self.block = threading.Event()
        self.block.set()

    def generate(self, j, w, h, frames, seed, steps, path, first=None, last=None, refs=None):
        self.calls.append((w, h, frames, seed, steps, first is not None, last is not None))
        self.refs = refs
        for i in range(200):   # stops between "sampling steps", as H3._on_step
            if j.get("cancel"):
                raise videogen.Cancelled()
            if self.block.is_set():
                break
            j["progress"] = 50
            time.sleep(0.01)
        with open(path, "wb") as f:
            f.write(b"mp4 bytes")


class FakeImage:
    def generate(self, prompt, negative, true_cfg, w, h, seed, steps, refs):
        self.last = (prompt, negative, true_cfg, w, h, seed, steps, len(refs))
        return Image.new("RGBA", (w, h), (10, 20, 30, 128))


def start(handler):
    srv = videogen.Server(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def call(url, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            return r.status, json.loads(raw) if r.headers.get("Content-Type", "").startswith("application/json") else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait(base, jid, status):
    for _ in range(500):
        _, j = call(f"{base}/v1/videos/{jid}")
        if j["status"] == status:
            return j
        time.sleep(0.01)
    raise AssertionError(f"{jid} never became {status}: {j}")


def png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 10, 10)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_frames():
    for s, n in ((5, 124), (6, 158), (10, 243), (14.3, 345), (15, 345)):
        assert videogen.frames_for(s) == n, (s, videogen.frames_for(s))
        assert videogen.frames_for(s) % 17 == 5


def test_video():
    fake = FakeVideo()
    with tempfile.TemporaryDirectory() as d:
        base = start(videogen.make_handler(videogen.Jobs(fake, d)))
        assert call(f"{base}/health") == (200, {"ok": True})
        for bad in ({}, {"prompt": "x", "seconds": 3}, {"prompt": "x", "seconds": 16}, {"prompt": "x", "size": "abc"}, {"prompt": "x", "steps": 1}):
            assert call(f"{base}/v1/videos", bad)[0] == 400, bad

        _, j = call(f"{base}/v1/videos", {"prompt": "a fox", "seed": 7})
        j = wait(base, j["id"], "completed")
        assert (j["size"], j["steps"], j["seed"], j["progress"]) == ("1344x768", videogen.TURBO_STEPS, 7, 100), j
        assert fake.calls[-1] == (1344, 768, 124, 7, videogen.TURBO_STEPS, False, False)
        assert call(f"{base}/v1/videos/{j['id']}/content")[1] == b"mp4 bytes"

        _, j = call(f"{base}/v1/videos", {"prompt": "a fox", "turbo": False})
        j = wait(base, j["id"], "completed")
        assert (j["steps"], j["turbo"]) == (videogen.BASE_STEPS, False), j

        _, j = call(f"{base}/v1/videos", {"prompt": "a fox", "seconds": 8, "first_frame": png(900, 900), "last_frame": png(900, 900), "steps": 12})
        j = wait(base, j["id"], "completed")
        assert j["image_to_video"] and j["size"] == "1024x1024", j
        assert fake.calls[-1] == (1024, 1024, 192 + (5 - 192 % 17) % 17, j["seed"], 12, True, True)

        fake.block.clear()   # a running job stops at its next step and its file never appears
        _, j = call(f"{base}/v1/videos", {"prompt": "stop me"})
        wait(base, j["id"], "in_progress")
        assert call(f"{base}/v1/videos/{j['id']}/cancel", {})[0] == 200
        wait(base, j["id"], "cancelled")
        assert call(f"{base}/v1/videos/{j['id']}/content")[0] == 409
        fake.block.set()

        assert call(f"{base}/v1/videos/{j['id']}", method="DELETE")[0] == 200
        assert call(f"{base}/v1/videos/{j['id']}")[0] == 404


def wav(seconds, rate=48000):
    """A mono 16-bit WAV of a tone, as base64."""
    import struct
    n = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", int(8000 * ((i // 40) % 2 * 2 - 1))) for i in range(n))
    head = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
    return base64.b64encode(head + b"data" + struct.pack("<I", len(pcm)) + pcm).decode()


def test_references():
    fake = FakeVideo()
    with tempfile.TemporaryDirectory() as d:
        base = start(videogen.make_handler(videogen.Jobs(fake, d)))
        pic, voice = png(320, 200), wav(3)
        # labels chosen: sent voice first, H3 reads them in label order; the prompt's citations are checked
        _, j = call(f"{base}/v1/videos", {"prompt": "<Picture 1> waves and says hi in the voice of <Audio 1>", "references": [
            {"data": voice, "label": "Audio 1", "name": "voice.wav"}, {"data": pic, "label": "<Picture 1>", "name": "elf.png"}]})
        j = wait(base, j["id"], "completed")
        assert j["references"] == [{"type": "audio", "label": "<Audio 1>", "seconds": 3.0, "name": "voice.wav"},
                                   {"type": "image", "label": "<Picture 1>", "name": "elf.png"}], j["references"]
        assert [r["kind"] for r in fake.refs] == ["audio", "image"] and fake.refs[1]["data"][:4] == b"\x89PNG"
        assert fake.calls[-1][5:] == (False, False)
        for bad in ({"prompt": "<Picture 2>", "references": [pic]},                        # cites a missing label
                    {"prompt": "x", "references": [voice]},                                 # audio alone
                    {"prompt": "x", "references": [pic], "first_frame": pic},               # both modes
                    {"prompt": "x", "references": [{"data": pic, "label": "Picture 2"}]},   # a gap in the labels
                    {"prompt": "x", "references": ["bm90IG1lZGlh"]},                        # not media
                    {"prompt": "x", "references": ["https://example.com/a.png"]}):          # no fetching
            code, r = call(f"{base}/v1/videos", bad)
            assert code == 400, (bad["references"][:1], r)


def test_jobs_survive_a_restart():
    fake = FakeVideo()
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "jobs.json"), "w") as f:
            json.dump({"video_a": {"id": "video_a", "status": "in_progress", "created_at": 1},
                       "video_b": {"id": "video_b", "status": "queued", "created_at": 2, "size": "64x64", "seconds": "5.0",
                                   "seed": 1, "steps": 4, "prompt": "p"}}, f)
        jobs = videogen.Jobs(fake, d)
        assert jobs.jobs["video_a"]["status"] == "failed"
        for _ in range(500):
            if jobs.jobs["video_b"]["status"] == "completed":
                break
            time.sleep(0.01)
        assert jobs.jobs["video_b"]["status"] == "completed", jobs.jobs["video_b"]


def test_image():
    fake = FakeImage()
    with tempfile.TemporaryDirectory() as d:
        base = start(imagegen.make_handler(imagegen.Images(fake, d)))
        assert call(f"{base}/v1/images/generations", {})[0] == 400
        assert call(f"{base}/v1/images/generations", {"prompt": "x", "size": "4096x4096"})[0] == 400
        _, r = call(f"{base}/v1/images/generations", {"prompt": "x", "seed": 3, "n": 2})
        assert len(r["data"]) == 2 and r["size"] == "1024x1024" and fake.last[5:7] == (4, 40), (r["size"], fake.last)
        assert Image.open(io.BytesIO(base64.b64decode(r["data"][0]["b64_json"]))).mode == "RGBA"
        _, r = call(f"{base}/v1/images/generations", {"prompt": "x", "output_format": "jpeg", "size": "2752x1536"})
        assert Image.open(io.BytesIO(base64.b64decode(r["data"][0]["b64_json"]))).format == "JPEG"
        _, r = call(f"{base}/v1/images/generations", {"prompt": "x", "response_format": "url", "output_format": "webp"})
        assert call(base + r["data"][0]["url"].replace("/v1/images/files", "/v1/images/files"))[0] == 200
        _, r = call(f"{base}/v1/images/edits", {"prompt": "y", "image": [png(640, 320), png(64, 64)]})
        assert r["size"] == "640x320" and fake.last[-1] == 2, (r["size"], fake.last)
        assert call(f"{base}/v1/images/edits", {"prompt": "y"})[0] == 400


def test_file_reader():
    """FileReader gives the tensors safetensors gives, in and out of its order, with its buffers reused."""
    import safetensors.torch
    import torch
    from media_common import FileReader
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i in range(5):
            sd = {"a": torch.randn(3, 5 + i).to(torch.bfloat16), "b": torch.arange(7 + i, dtype=torch.int64),
                  "c": torch.randn(2, 2), "empty": torch.zeros(0, 4)}
            paths.append(os.path.join(d, f"{i}.safetensors"))
            safetensors.torch.save_file(sd, paths[-1], metadata={"format": "pt"})
        r = FileReader(paths, ahead=2)
        for p in (paths[0], paths[3], paths[1], paths[2], paths[4]):   # paths[3] out of order: read on the spot
            want, got = safetensors.torch.load_file(p), r.get(p)
            assert want.keys() == got.keys() and all(torch.equal(want[k], got[k]) and want[k].dtype == got[k].dtype
                                                     for k in want), p
            r.release(p)
        r.close()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
