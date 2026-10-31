"""Qwen3.8-Flash-Next vision: image / video preprocessing (shared by the server) and an fp32 numpy reference of the
vision tower (validation). Weights: tools/convert_qwen_vision.py. Mirrors transformers' Qwen2VLImageProcessor /
Qwen3VLVideoProcessor and Qwen4ExpVisionModel (research/18).

    python qwen_vision.py <vision dir> <image> [...]
"""
import io
import math
import sys

import numpy as np

import glm5_vision as gv   # weights reader, sample_frames

PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE
MEAN = np.array([0.5, 0.5, 0.5], np.float32)
STD = np.array([0.5, 0.5, 0.5], np.float32)
MIN_PIXELS, MAX_PIXELS = 65536, 16777216          # preprocessor_config.json (shortest / longest edge)


def smart_resize(height, width, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, factor=FACTOR):
    """Qwen2-VL: the nearest multiples of `factor`, scaled into [min_pixels, max_pixels], aspect kept."""
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def patchify(frames):
    """frames [T][h][w][3] normalized, T even -> [T/2 * gh * gw][3 * 2 * 16 * 16] (c, t, ph, pw), merge-block order."""
    T, h, w, _ = frames.shape
    gh, gw = h // PATCH, w // PATCH
    x = frames.transpose(0, 3, 1, 2).reshape(T // TEMPORAL, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(T // TEMPORAL * gh * gw, 3 * TEMPORAL * PATCH * PATCH), np.float32)


def preprocess(data: bytes, max_tokens=8000):
    """Image bytes -> (patches, (gh, gw)); max_tokens caps the image (Qwen's own budget is 16384 tokens)."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    h, w = smart_resize(im.height, im.width, max_pixels=min(MAX_PIXELS, max_tokens * FACTOR * FACTOR))
    im = im.resize((w, h), Image.BICUBIC)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return patchify(x[None].repeat(TEMPORAL, 0)), (h // PATCH, w // PATCH)


VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS = 4096, 25165824   # video_preprocessor_config.json (all frames)
VIDEO_FRAME_TOKENS = 768   # per-frame cap of the reference implementation (qwen-vl-utils' VIDEO_MAX_TOKEN_NUM)


def video_resize(num_frames, height, width, min_pixels, max_pixels, factor=FACTOR):
    """Qwen3VLVideoProcessor's smart_resize: the pixel bounds count every frame."""
    if height < factor or width < factor:
        s = max(factor / height, factor / width)
        height, width = int(height * s), int(width * s)
    h, w = round(height / factor) * factor, round(width / factor) * factor
    t = round(num_frames / TEMPORAL) * TEMPORAL
    if t * h * w > max_pixels:
        beta = math.sqrt(num_frames * height * width / max_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif t * h * w < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def preprocess_video(data: bytes, max_tokens=24000, target_fps=2.0, min_frames=4, max_frames=768):
    """Video bytes -> (patches, (t, gh, gw), timestamps of the t temporal pairs in seconds). Qwen3VLVideoProcessor:
    target_fps frames per second (min_frames .. max_frames, uniform), the per-frame pixel cap (cap_pixels_per_frame,
    as qwen-vl-utils), an odd frame count padded with the last frame; max_tokens bounds the whole video."""
    import av
    from PIL import Image
    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate or st.guessed_rate or 24)
        frames = [f.to_image() for f in c.decode(st)]
    if not frames:
        raise ValueError("no video frames")
    total = len(frames)
    n = min(max(int(total / fps * target_fps), min_frames), max_frames, total)
    idx = np.linspace(0, total - 1, n).round().astype(int).tolist()
    pairs = (n + TEMPORAL - 1) // TEMPORAL
    ppf = max(min(VIDEO_FRAME_TOKENS * FACTOR ** 2, VIDEO_MAX_PIXELS // n), int(VIDEO_MIN_PIXELS * 1.05))
    ppf = max(FACTOR ** 2, min(ppf, max_tokens * FACTOR ** 2 // pairs))
    W0, H0 = frames[idx[0]].size
    h, w = video_resize(n, H0, W0, VIDEO_MIN_PIXELS, ppf * n)
    idx += [idx[-1]] * (pairs * TEMPORAL - n)
    arr = np.empty((len(idx), h, w, 3), np.float32)
    for i, j in enumerate(idx):
        arr[i] = np.asarray(frames[j].convert("RGB").resize((w, h), Image.BICUBIC), np.float32)
    arr = (arr / 255.0 - MEAN) / STD
    stamps = [(idx[i] + idx[i + 1]) / 2 / fps for i in range(0, len(idx), TEMPORAL)]
    return patchify(arr), (pairs, h // PATCH, w // PATCH), stamps


def pos_interp(gh, gw, side=48):
    """Bilinear (align corners) taps of the learned side x side grid for each patch (merge-block order):
    (indices [N][4], weights [N][4])."""
    ph, pw = gv.pos_ids(gh, gw)

    def axis(idx, size):
        src = idx * (side - 1) / max(size - 1, 1)
        f = np.floor(src)
        taps = np.clip(np.stack([f, f + 1], 1).astype(np.int64), 0, side - 1)
        wts = np.clip(1 - np.abs(src[:, None] - f[:, None] - np.arange(2)), 0, None)
        return taps, wts
    ht, hw = axis(ph.astype(np.float32), gh)
    wt, ww = axis(pw.astype(np.float32), gw)
    return (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4), (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)


def layernorm(x, w, b, eps=1e-6):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def encode(W, patches, grid):
    """fp32 reference -> [tokens, 2560]; grid (gh, gw) or (t, gh, gw) (attention within each temporal pair)."""
    from math import erf
    c = W.cfg
    H, nh = c["hidden_size"], c["num_heads"]
    hd = H // nh
    gt, gh, gw = grid if len(grid) == 3 else (1,) + tuple(grid)
    x = patches @ W("patch.w").T + W("patch.b")
    idx, wts = pos_interp(gh, gw, int(round(c["num_position_embeddings"] ** 0.5)))
    pe = (W("pos_embed")[idx] * wts[:, :, None]).sum(1)
    x = x + np.tile(pe, (gt, 1))
    ph, pw = gv.pos_ids(gh, gw)
    ph, pw = np.tile(ph, gt), np.tile(pw, gt)
    inv = 1.0 / c.get("rope_theta", 10000.0) ** (np.arange(0, hd // 2, 2, dtype=np.float32) / (hd // 2))
    f = np.concatenate([ph[:, None] * inv, pw[:, None] * inv], -1)
    f = np.concatenate([f, f], -1).astype(np.float32)
    cos, sin = np.cos(f)[:, None, :], np.sin(f)[:, None, :]

    def rope(t):
        return t * cos + np.concatenate([-t[..., hd // 2:], t[..., :hd // 2]], -1) * sin

    N, seg = x.shape[0], gh * gw
    for i in range(c["depth"]):
        b = f"B{i}."
        y = layernorm(x, W(b + "norm1.w"), W(b + "norm1.b"))
        qkv = (y @ W(b + "qkv.w").T + W(b + "qkv.b")).reshape(N, 3, nh, hd)
        q, k, v = rope(qkv[:, 0]), rope(qkv[:, 1]), qkv[:, 2]
        o = np.empty((N, nh, hd), np.float32)
        for a in range(0, N, seg):
            for h in range(nh):
                s = q[a:a + seg, h] @ k[a:a + seg, h].T / math.sqrt(hd)
                s = np.exp(s - s.max(-1, keepdims=True))
                o[a:a + seg, h] = (s / s.sum(-1, keepdims=True)) @ v[a:a + seg, h]
        x = x + o.reshape(N, H) @ W(b + "proj.w").T + W(b + "proj.b")
        y = layernorm(x, W(b + "norm2.w"), W(b + "norm2.b"))
        x = x + gelu_tanh(y @ W(b + "fc1.w").T + W(b + "fc1.b")) @ W(b + "fc2.w").T + W(b + "fc2.b")
    x = layernorm(x, W("merger.ln.w"), W("merger.ln.b")).reshape(N // 4, 4 * H)
    x = x @ W("merger.fc1.w").T + W("merger.fc1.b")
    x = 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2))).astype(np.float32)
    return x @ W("merger.fc2.w").T + W("merger.fc2.b")


def main():
    W = gv.Weights(sys.argv[1])
    for f in sys.argv[2:]:
        p, g = preprocess(open(f, "rb").read())
        print(f, g, encode(W, p, g).shape)


if __name__ == "__main__":
    main()
