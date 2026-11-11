"""Shared by our media servers (videogen.py, imagegen.py): input images prepared with PIL, request parsing, and a job
store on disk so that jobs and their files survive a restart of the server."""
import base64
import concurrent.futures
import email.parser
import email.policy
import io
import json
import glob
import importlib
import os
import re
import threading
import time

MAX_IMAGE_BYTES = 20 << 20


def require_free_gb(gb):
    """Raises unless this node has that much memory available: a global out-of-memory hard-locks a Spark."""
    with open("/proc/meminfo") as f:
        avail = next(int(line.split()[1]) * 1024 / 1e9 for line in f if line.startswith("MemAvailable:"))
    if avail < gb:
        raise RuntimeError(f"not enough free memory on this node: {avail:.0f} GB available, {gb} GB needed")


def prefetch(repo, subfolder=""):
    """Reads a model's safetensors (from the Hugging Face cache) once, in large blocks, into the page cache: loading
    them through mmap page by page runs at about 100 MB/s on a Spark. Returns (GB read, seconds)."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub")
    pattern = os.path.join(os.path.expanduser(hub), "models--" + repo.replace("/", "--"), "snapshots", "*", subfolder, "*.safetensors")
    paths = sorted({os.path.realpath(p) for p in glob.glob(pattern)})

    def read(path):
        buf, n = bytearray(64 << 20), 0
        with open(path, "rb", buffering=0) as f:
            while True:
                k = f.readinto(buf)
                if not k:
                    return n
                n += k

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        total = sum(ex.map(read, paths))
    return total / 1e9, time.time() - t0


def load_part(repo, name, index="model_index.json", text_layers=None, **kwargs):
    """A model of a pipeline (its folder `name`) from the Hugging Face cache: by repo id + subfolder the loaders ask the
    Hub even offline (and fail). diffusers models are read file by file (disable_mmap: through mmap a Spark loads page
    by page at ~150 MB/s); transformers would read every file into memory at once that way (2026-11-10: a 63 GB text
    encoder took chap out of memory), so those are built on the GPU and filled one file at a time (_load_by_file).
    text_layers: a transformers model keeps only its first text_layers language-model layers and no output head (a
    conditioner read at a middle layer)."""
    from huggingface_hub import hf_hub_download
    path = os.path.dirname(hf_hub_download(repo, name + "/config.json", local_files_only=True))
    with open(os.path.join(os.path.dirname(path), index)) as f:
        lib, cls = json.load(f)[name][:2]
    model_cls = getattr(importlib.import_module(lib), cls)
    t0 = time.time()
    model = None
    if lib == "diffusers":
        model = model_cls.from_pretrained(path, disable_mmap=True, **kwargs)
    else:
        try:
            model = _load_by_file(model_cls, path, kwargs.get("dtype"), kwargs.get("device_map", "cpu"), text_layers)
        except KeyError as e:   # names that need transformers' own conversion: its loader, mmapped
            print(time.strftime("%H:%M:%S"), f"[media] {repo} {name}: {e}; loading it mmapped", flush=True)
        if model is None:
            model = model_cls.from_pretrained(path, **kwargs)
    print(time.strftime("%H:%M:%S"), f"[media] {repo} {name} loaded in {time.time() - t0:.0f} s", flush=True)
    return model


def _load_by_file(model_cls, path, dtype, device, text_layers=None):
    """A transformers model built on `device` and filled one safetensors file at a time (read whole, so at disk speed;
    at most one file in host memory). KeyError (nothing kept) when the file's names are not exactly the model's.
    text_layers: only the first text_layers language-model layers, no lm_head; files holding none of the rest are
    not read."""
    import gc

    import safetensors.torch
    import torch
    from transformers import AutoConfig
    config, skip = AutoConfig.from_pretrained(path), None
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if text_layers:
        text = getattr(config, "text_config", config)
        text.num_hidden_layers = text_layers
        if getattr(text, "layer_types", None):
            text.layer_types = text.layer_types[:text_layers]
        layer = re.compile(r"language_model\.layers\.(\d+)\.")

        def skip(k):
            m = layer.search(k)
            return k.startswith("lm_head.") or bool(m and int(m.group(1)) >= text_layers)
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                files = sorted({os.path.join(path, f) for k, f in json.load(f)["weight_map"].items() if not skip(k)})
    with torch.device(device):
        model = model_cls._from_config(config, dtype=dtype)
    if text_layers:
        model.lm_head = torch.nn.Identity()
    try:
        targets, loaded = model.state_dict(), set()
        for f in files:
            with open(f, "rb") as fh:
                sd = safetensors.torch.load(fh.read())
            if skip:
                sd = {k: v for k, v in sd.items() if not skip(k)}
            unknown = [k for k in sd if k not in targets]
            if unknown:
                raise KeyError(f"{len(unknown)} unknown names, e.g. {unknown[0]}")
            with torch.no_grad():
                for k, v in sd.items():
                    targets[k].copy_(v)
            loaded.update(sd)
            del sd
        filled = {targets[k].data_ptr() for k in loaded}   # tied weights share the storage of a loaded one
        missing = [n for n, p in model.named_parameters() if n not in loaded and p.data_ptr() not in filled]
        if missing:
            raise KeyError(f"{len(missing)} parameters not in the files, e.g. {missing[0]}")
    except KeyError:
        del model, targets
        gc.collect()
        torch.cuda.empty_cache()
        raise
    return model.eval()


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
