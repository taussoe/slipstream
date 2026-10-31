"""GLM-5.3-Flash vision: image preprocessing (shared by the server) and an fp32 numpy reference of the vision tower
(validation of the CUDA encoder). Weights: tools/convert_glm5_vision.py output. Spec: research/18-glm5-vision.md.

    python glm5_vision.py <vision dir> <image> [...]          tokens and the embedding norm per image
    python glm5_vision.py <vision dir> --check <ref_cpu.pt> <image dir>   compare against reference embeddings
"""
import io
import json
import math
import os
import sys

import numpy as np

PATCH, MERGE, TEMPORAL = 14, 2, 2
FACTOR = PATCH * MERGE
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def smart_resize(height, width, min_tokens=16, max_tokens=8000, num_frames=TEMPORAL):
    """The canvas (multiples of 28) for an image of height x width: at least min_tokens and at most max_tokens merged
    tokens of 28 x 28 pixels (the checkpoint's processor: budget in pixels x frames; a still image counts 2 frames)."""
    tf = TEMPORAL
    ppt = tf * FACTOR ** 2
    min_px, max_px = min_tokens * ppt, max_tokens * ppt

    def align(v):
        return math.ceil(v / FACTOR) * FACTOR

    frames = max(tf, round(num_frames / tf) * tf)
    h, w = align(height), align(width)
    if frames * h * w < min_px:
        scale = math.sqrt(min_px / (num_frames * height * width))
        h, w = align(max(1, math.ceil(height * scale))), align(max(1, math.ceil(width * scale)))
    if frames * h * w > max_px:
        lo, hi, best = 1, height, (FACTOR, FACTOR)
        while lo <= hi:   # the tallest content height whose aligned canvas fits the budget
            ch = (lo + hi) // 2
            cw = max(1, math.floor(width * ch / height))
            ah, aw = align(ch), align(cw)
            if frames * ah * aw <= max_px:
                best, lo = (ah, aw), ch + 1
            else:
                hi = ch - 1
        h, w = best
    return h, w


def preprocess(data: bytes, min_tokens=16, max_tokens=8000):
    """Image bytes -> (patches [N, 3*2*14*14] float32 in (c, t, ph, pw) order (the frame repeated), block-major over
    2x2 merge blocks; grid (gh, gw) in patches). N / 4 = the image's tokens."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    h, w = smart_resize(im.height, im.width, min_tokens, max_tokens)
    # the image keeps its size when it fits (scale <= 1 unless below the minimum), resized (bicubic, aspect kept) to the
    # content size otherwise, and padded with black to the canvas at the right / bottom
    scale = min(h / im.height, w / im.width)
    if TEMPORAL * im.height * im.width >= TEMPORAL * FACTOR ** 2 * min_tokens:
        scale = min(1.0, scale)
    ch, cw = max(1, min(h, math.floor(im.height * scale))), max(1, min(w, math.floor(im.width * scale)))
    if (ch, cw) != (im.height, im.width):
        im = im.resize((cw, ch), Image.BICUBIC)
    canvas = np.zeros((h, w, 3), np.float32)
    canvas[:ch, :cw] = np.asarray(im, np.float32)
    x = (canvas / 255.0 - MEAN) / STD                                  # [h, w, 3]
    return patchify(x[None].repeat(TEMPORAL, 0)), (h // PATCH, w // PATCH)


def patchify(frames):
    """frames [T][h][w][3] normalized (T even) -> patches [T/2 * gh * gw][3 * 2 * 14 * 14] in (c, t, ph, pw) order:
    temporal pair major, then 2x2 merge blocks (row-major), then the block's 4 patches."""
    T, h, w, _ = frames.shape
    gh, gw = h // PATCH, w // PATCH
    x = frames.transpose(0, 3, 1, 2).reshape(T // TEMPORAL, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)                         # (gt, bh, bw, mi, mj, c, t, ph, pw)
    return np.ascontiguousarray(x.reshape(T // TEMPORAL * gh * gw, 3 * TEMPORAL * PATCH * PATCH), np.float32)


def sample_frames(total, fps, duration=None, target_fps=2.0, max_frames=2048):
    """Indices of the frames a video contributes (the checkpoint's processor: target_fps per second, even count)."""
    duration = duration or round((total - 1) / fps) + 1
    max_seconds = int(duration)
    extract_t = min(int(duration * target_fps), max_frames)
    ts = [i / fps for i in range(total)]
    if total < extract_t:
        idx = np.linspace(0, total - 1, extract_t, dtype=int).tolist()
    else:
        idx, cur = [], 0.0
        for i in range(total):
            if ts[i] >= cur:
                cur += 1 / target_fps
                idx.append(i)
                if cur >= max_seconds:
                    break
    if len(idx) < extract_t:
        start, end = (idx[0], idx[-1]) if idx else (0, max(total - 1, 0))
        idx = np.linspace(start, end, extract_t, dtype=int).tolist()
    elif len(idx) > extract_t:
        idx = np.linspace(0, total - 1, extract_t, dtype=int).tolist()
    out = list(dict.fromkeys(idx))
    if len(out) & 1:
        out.append(out[-1])
    return out


def preprocess_video(data: bytes, max_tokens=24000, min_tokens=16, target_fps=2.0, max_frames=2048):
    """Video bytes -> (patches, (t, gh, gw), timestamps of the temporal pairs in seconds). max_tokens: the whole video."""
    import av
    from PIL import Image
    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate or st.guessed_rate or 25)
        frames = [f.to_image() for f in c.decode(st)]
    if not frames:
        raise ValueError("no video frames")
    dur = len(frames) / fps
    idx = sample_frames(len(frames), fps, dur, target_fps, max_frames)
    sel = [frames[i] for i in idx]
    W0, H0 = sel[0].size
    h, w = smart_resize(H0, W0, min_tokens, max_tokens, num_frames=len(sel))
    scale = min(h / H0, w / W0)
    if len(sel) * H0 * W0 >= TEMPORAL * FACTOR ** 2 * min_tokens:
        scale = min(1.0, scale)
    ch, cw = max(1, min(h, math.floor(H0 * scale))), max(1, min(w, math.floor(W0 * scale)))
    arr = np.zeros((len(sel), h, w, 3), np.float32)
    for i, im in enumerate(sel):
        im = im.convert("RGB")
        if (ch, cw) != (H0, W0):
            im = im.resize((cw, ch), Image.BICUBIC)
        arr[i, :ch, :cw] = np.asarray(im, np.float32)
    arr = (arr / 255.0 - MEAN) / STD
    stamps = [i / fps for i in idx][::TEMPORAL]
    return patchify(arr), (len(sel) // TEMPORAL, h // PATCH, w // PATCH), stamps


def pos_ids(gh, gw):
    """(h, w) of every patch in the block-major order of preprocess."""
    hh, ww = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    shape = (gh // MERGE, MERGE, gw // MERGE, MERGE)
    return (hh.reshape(shape).transpose(0, 2, 1, 3).ravel(), ww.reshape(shape).transpose(0, 2, 1, 3).ravel())


class Weights:
    def __init__(self, d):
        ix = json.load(open(os.path.join(d, "index.json")))
        self.cfg, self.t = ix["config"], ix["tensors"]
        self.mm = np.memmap(os.path.join(d, "weights.vbin"), np.uint8, "r")

    def __call__(self, name):
        e = self.t[name]
        raw = self.mm[e["off"]:e["off"] + e["bytes"]]
        if e["kind"] == "bf16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(e["shape"])
        return raw.view(np.float32).reshape(e["shape"])


def rms(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def swiglu(g, u, lim=10.0):
    g = np.minimum(g, lim)
    u = np.clip(u, -lim, lim)
    return g / (1 + np.exp(-g)) * u


def encode(W: Weights, patches, grid):
    """fp32 reference of the vision tower for one image (grid (gh, gw)) or video (grid (t, gh, gw): attention within
    each temporal pair) -> [tokens, 4096]."""
    from math import erf
    c = W.cfg
    H, nh = c["hidden_size"], c["num_heads"]
    hd = H // nh
    gt, gh, gw = grid if len(grid) == 3 else (1,) + tuple(grid)
    x = patches @ W("patch.w").T + W("patch.b")
    ph, pw = pos_ids(gh, gw)
    ph, pw = np.tile(ph, gt), np.tile(pw, gt)
    inv = 1.0 / c.get("rope_theta", 10000.0) ** (np.arange(0, hd // 2, 2, dtype=np.float32) / (hd // 2))
    f = np.concatenate([ph[:, None] * inv, pw[:, None] * inv], -1)
    f = np.concatenate([f, f], -1).astype(np.float32)                   # [N, hd]
    cos, sin = np.cos(f)[:, None, :], np.sin(f)[:, None, :]

    def rope(t):
        t2 = np.concatenate([-t[..., hd // 2:], t[..., :hd // 2]], -1)
        return t * cos + t2 * sin

    N = x.shape[0]
    for i in range(c["depth"]):
        b = f"B{i}."
        y = rms(x, W(b + "norm1"))
        qkv = (y @ W(b + "qkv.w").T + W(b + "qkv.b")).reshape(N, 3, nh, hd)
        q = rope(rms(qkv[:, 0], W(b + "q_norm")))
        k = rope(rms(qkv[:, 1], W(b + "k_norm")))
        v = qkv[:, 2]
        o = np.empty((N, nh, hd), np.float32)
        seg = gh * gw
        for a in range(0, N, seg):
            for h in range(nh):
                s = q[a:a + seg, h] @ k[a:a + seg, h].T / math.sqrt(hd)
                s = np.exp(s - s.max(-1, keepdims=True))
                o[a:a + seg, h] = (s / s.sum(-1, keepdims=True)) @ v[a:a + seg, h]
        x = x + o.reshape(N, H) @ W(b + "proj.w").T + W(b + "proj.b")
        y = rms(x, W(b + "norm2"))
        g = y @ W(b + "gate.w").T + W(b + "gate.b")
        u = y @ W(b + "up.w").T + W(b + "up.b")
        x = x + swiglu(g, u) @ W(b + "down.w").T + W(b + "down.b")
    x = rms(x, W("post_norm"))
    x = x.reshape(N // 4, 4 * H) @ W("down.w").T + W("down.b")
    x = x @ W("merger.proj.w").T
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    x = (x - mu) / np.sqrt(var + 1e-5) * W("merger.ln.w") + W("merger.ln.b")
    x = 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2))).astype(np.float32)
    return swiglu(x @ W("merger.gate.w").T, x @ W("merger.up.w").T) @ W("merger.down.w").T


def load_ref(path):
    """Embeddings of a torch save (dict name -> fp32 tensor) without torch."""
    import pickle
    import zipfile
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return lambda st, off, shape, stride, *a: np.frombuffer(z.read(f"{root}/data/{st[2]}"), np.float32)[
                    off:off + int(np.prod(shape))].reshape(shape)
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            return lambda *a: None

        def persistent_load(self, pid):
            return pid

    return U(z.open(f"{root}/data.pkl")).load()


def main():
    W = Weights(sys.argv[1])
    if sys.argv[2] == "--check":
        ref, d = load_ref(sys.argv[3]), sys.argv[4]
        for name, r in ref.items():
            p, g = preprocess(open(os.path.join(d, name), "rb").read())
            o = encode(W, p, g)
            if o.shape != r.shape:
                print(f"{name}: shape {o.shape} vs reference {r.shape}")
                continue
            cos = (o * r).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(r, axis=-1)
            print(f"{name}: {o.shape[0]} tokens, grid {g}, rel err {np.linalg.norm(o - r) / np.linalg.norm(r):.3e}, "
                  f"min cos {cos.min():.6f}")
        return
    for f in sys.argv[2:]:
        p, g = preprocess(open(f, "rb").read())
        o = encode(W, p, g)
        print(f"{f}: grid {g}, {o.shape[0]} tokens, norm {np.linalg.norm(o):.3f}")


if __name__ == "__main__":
    main()
