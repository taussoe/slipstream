"""A small ComfyUI client for our media servers (videogen.py, imagegen.py): graphs over HTTP, step progress over
ComfyUI's websocket (standard library only), input images prepared with PIL, and a job store on disk so that jobs and
their files survive a restart of the server."""
import base64
import email.parser
import email.policy
import io
import json
import os
import socket
import struct
import threading
import time
import urllib.request

MAX_IMAGE_BYTES = 20 << 20


class Comfy:
    def __init__(self, base, client_id):
        self.base = base.rstrip("/")
        self.client_id = client_id
        self.progress = {}   # prompt_id -> {"node": id, "value": v, "max": m}
        threading.Thread(target=self._ws_loop, daemon=True).start()

    def call(self, path, body=None, timeout=60):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def submit(self, graph):
        return self.call("/prompt", {"prompt": graph, "client_id": self.client_id})["prompt_id"]

    def interrupt(self):
        try:
            self.call("/interrupt", {})
        except Exception:
            pass

    def wait(self, pid, cancelled=lambda: False):
        """Blocks until the prompt finished; returns its output files (dicts with filename / subfolder / type)."""
        while True:
            time.sleep(0.5)
            hist = self.call(f"/history/{pid}").get(pid)
            if not hist:
                continue
            st = hist.get("status", {})
            if st.get("status_str") == "error" or not st.get("completed", True):
                if cancelled():
                    raise InterruptedError("cancelled")
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                raise RuntimeError(msgs[-1][1].get("exception_message", "error") if msgs else "ComfyUI error")
            return [v for out in hist.get("outputs", {}).values() for k in ("videos", "images", "gifs") for v in out.get(k, [])]

    # ---- progress over ComfyUI's websocket (server frames are unmasked; ours are masked; pings answered) ----
    def _ws_loop(self):
        host, port = self.base.split("://", 1)[1].split("/")[0].split(":")
        while True:
            try:
                s = socket.create_connection((host, int(port)), timeout=30)
                key = base64.b64encode(os.urandom(16)).decode()
                s.sendall((f"GET /ws?clientId={self.client_id} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
                hdr = b""
                while b"\r\n\r\n" not in hdr:
                    c = s.recv(4096)
                    if not c:
                        raise OSError("closed")
                    hdr += c
                buf = hdr.split(b"\r\n\r\n", 1)[1]
                s.settimeout(None)
                while True:
                    while len(buf) < 2:
                        buf += self._recv(s)
                    op, ln = buf[0] & 0x0F, buf[1] & 0x7F
                    off = 2
                    if ln == 126:
                        while len(buf) < 4:
                            buf += self._recv(s)
                        ln, off = struct.unpack(">H", buf[2:4])[0], 4
                    elif ln == 127:
                        while len(buf) < 10:
                            buf += self._recv(s)
                        ln, off = struct.unpack(">Q", buf[2:10])[0], 10
                    while len(buf) < off + ln:
                        buf += self._recv(s)
                    payload, buf = buf[off:off + ln], buf[off + ln:]
                    if op == 0x9:   # ping -> pong
                        mask = os.urandom(4)
                        s.sendall(bytes([0x8A, 0x80 | len(payload)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
                    elif op == 0x8:
                        raise OSError("closed")
                    elif op == 0x1:
                        self._on_message(payload)
            except Exception:
                time.sleep(2)

    @staticmethod
    def _recv(s):
        c = s.recv(65536)
        if not c:
            raise OSError("closed")
        return c

    def _on_message(self, payload):
        try:
            m = json.loads(payload)
        except ValueError:
            return
        d = m.get("data") or {}
        pid = d.get("prompt_id")
        if not pid:
            return
        p = self.progress.setdefault(pid, {"node": None, "value": 0, "max": 0})
        if m.get("type") == "progress":
            p.update(node=d.get("node"), value=d.get("value", 0), max=d.get("max", 0))
        elif m.get("type") == "executing":
            p.update(node=d.get("node"), value=0, max=0)


def decode_image(v):
    """An image from a request: raw bytes, a data URL or plain base64 (no remote URLs are fetched)."""
    if isinstance(v, dict):
        v = v.get("image_url") or v.get("url") or v.get("b64_json") or ""
        if isinstance(v, dict):
            v = v.get("url", "")
    if isinstance(v, (bytes, bytearray)):
        data = bytes(v)
    else:
        v = str(v)
        if v.startswith("http://") or v.startswith("https://"):
            raise ValueError("image URLs are not fetched: send the image itself (multipart file, data URL or base64)")
        if v.startswith("data:"):
            v = v.split(",", 1)[1]
        try:
            data = base64.b64decode(v, validate=False)
        except ValueError:
            raise ValueError("the image is not valid base64")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"image larger than {MAX_IMAGE_BYTES >> 20} MB")
    return data


def fit_image(data, w, h, fit="crop"):
    """PNG bytes of the image at exactly w x h: crop (cover, centred), pad (letterbox, black) or stretch."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise ValueError("unreadable image (png, jpeg and webp are accepted)")
    if im.format not in ("PNG", "JPEG", "WEBP", "MPO"):
        raise ValueError(f"image format {im.format}: png, jpeg and webp are accepted")
    im = im.convert("RGB")
    if fit == "stretch":
        im = im.resize((w, h), Image.LANCZOS)
    elif fit == "pad":
        s = min(w / im.width, h / im.height)
        r = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        im = Image.new("RGB", (w, h))
        im.paste(r, ((w - r.width) // 2, (h - r.height) // 2))
    elif fit == "crop":
        s = max(w / im.width, h / im.height)
        r = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
        x, y = (r.width - w) // 2, (r.height - h) // 2
        im = r.crop((x, y, x + w, y + h))
    else:
        raise ValueError("image_fit must be crop, pad or stretch")
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def image_size(data):
    from PIL import Image
    try:
        return Image.open(io.BytesIO(data)).size
    except Exception:
        raise ValueError("unreadable image (png, jpeg and webp are accepted)")


def size_for_aspect(aw, ah, area, multiple=32):
    """A WxH (multiples of `multiple`) of about `area` pixels with the aspect ratio aw : ah."""
    r = aw / ah
    h = (area / r) ** 0.5
    w = h * r
    return max(multiple, round(w / multiple) * multiple), max(multiple, round(h / multiple) * multiple)


class JobStore:
    """Jobs as JSON on disk (one file), written on every change; keeps jobs for keep_s seconds after they finish."""

    def __init__(self, path, keep_s=7 * 86400):
        self.path = os.path.expanduser(path)
        self.keep_s = keep_s
        self.lock = threading.Lock()
        self.jobs = {}
        try:
            with open(self.path) as f:
                self.jobs = json.load(f)
        except (OSError, ValueError):
            pass

    def save(self):
        with self.lock:
            tmp = self.path + ".tmp"
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            for _ in range(5):   # a job changing during the dump: try again
                try:
                    text = json.dumps(dict(self.jobs))
                    break
                except RuntimeError:
                    time.sleep(0.01)
            else:
                return
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, self.path)

    def expire(self, remove_file):
        now = time.time()
        for jid, j in list(self.jobs.items()):
            if j.get("completed_at") and now - j["completed_at"] > self.keep_s:
                remove_file(j)
                self.jobs.pop(jid, None)


def parse_body(headers, body, file_fields=()):
    """(fields, files) of a JSON or multipart/form-data request. files: name -> list of values (multipart file parts,
    parts named in file_fields, or JSON values of those names); names are taken without a trailing "[]"."""
    ctype = headers.get("Content-Type", "")
    files = {}
    if ctype.startswith("multipart/form-data"):
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
        fields = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            name = name[:-2] if name.endswith("[]") else name
            data = part.get_payload(decode=True) or b""
            if part.get_filename() is not None or name in file_fields:
                files.setdefault(name, []).append(data)
            else:
                fields[name] = data.decode("utf-8", "replace")
        return fields, files
    fields = json.loads(body or b"{}")
    for k in file_fields:
        v = fields.pop(k, None)
        if v:
            files[k] = v if isinstance(v, list) else [v]
    return fields, files
