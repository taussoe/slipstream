"""Muse-Glimmer-1.5 vision: image / video preprocessing (shared by the server) matching processor_config.json
(MuseGlimmerImageProcessor / MuseGlimmerVideoProcessor: patch_size=14, merge_size=2, temporal_patch_size=2,
mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_image_tokens=4096).
"""
import io
import math

import numpy as np

import glm5_vision as gv

PATCH, MERGE, TEMPORAL = 14, 2, 2
FACTOR = PATCH * MERGE  # 28
MEAN = np.array([0.5, 0.5, 0.5], np.float32)
STD = np.array([0.5, 0.5, 0.5], np.float32)
MAX_IMAGE_TOKENS = 4096
MIN_PIXELS = 4 * FACTOR * FACTOR
MAX_PIXELS = MAX_IMAGE_TOKENS * FACTOR * FACTOR


def smart_resize(height, width, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, factor=FACTOR):
    """Nearest multiples of `factor` (28) within [min_pixels, max_pixels], preserving aspect ratio."""
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h = max(factor, math.ceil(height * beta / factor) * factor)
        w = max(factor, math.ceil(width * beta / factor) * factor)
    return h, w


def patchify(frames):
    """frames [T][h][w][3] normalized, T even -> [T/2 * gh * gw][2 * 3 * 14 * 14] (t, c, ph, pw), 2x2 merge-block order."""
    T, h, w, _ = frames.shape
    gh, gw = h // PATCH, w // PATCH
    x = frames.transpose(0, 3, 1, 2).reshape(T // TEMPORAL, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 1, 2, 5, 8)
    return np.ascontiguousarray(x.reshape(T // TEMPORAL * gh * gw, TEMPORAL * 3 * PATCH * PATCH), np.float32)


def preprocess(data: bytes, max_tokens=MAX_IMAGE_TOKENS):
    """Image bytes -> (patches [N, 1176] float32, (gh, gw)). N / 4 = merged visual tokens."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    cap_px = min(MAX_PIXELS, max(1, int(max_tokens)) * FACTOR * FACTOR)
    h, w = smart_resize(im.height, im.width, min_pixels=MIN_PIXELS, max_pixels=cap_px)
    if (w, h) != im.size:
        im = im.resize((w, h), Image.BICUBIC)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return patchify(x[None].repeat(TEMPORAL, 0)), (h // PATCH, w // PATCH)


def preprocess_video(data: bytes, max_tokens=24000, target_fps=2.0, max_frames=600):
    """Video bytes -> (patches, (t, gh, gw), timestamps in seconds)."""
    import av
    from PIL import Image
    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate or st.guessed_rate or 24)
        frames = [f.to_image() for f in c.decode(st)]
    if not frames:
        raise ValueError("no video frames")
    dur = len(frames) / fps
    idx = gv.sample_frames(len(frames), fps, dur, target_fps, max_frames)
    pairs = len(idx) // TEMPORAL
    per_frame_tokens = max(16, min(256, max_tokens // max(1, pairs)))
    W0, H0 = frames[idx[0]].size
    h, w = smart_resize(H0, W0, min_pixels=MIN_PIXELS, max_pixels=per_frame_tokens * FACTOR * FACTOR)
    arr = np.empty((len(idx), h, w, 3), np.float32)
    for i, j in enumerate(idx):
        im = frames[j].convert("RGB")
        if (w, h) != im.size:
            im = im.resize((w, h), Image.BICUBIC)
        arr[i] = np.asarray(im, np.float32)
    arr = (arr / 255.0 - MEAN) / STD
    stamps = [i / fps for i in idx][::TEMPORAL]
    return patchify(arr), (pairs, h // PATCH, w // PATCH), stamps
