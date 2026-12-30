"""Mistral Large 5 / NemoChonk Pixtral 30-layer vision preprocessing (shared by the server).

Matches PixtralImageProcessor (patch_size=14, spatial_merge_size=2, CLIP mean/std, longest_edge=1540):
  - Resize so both dimensions are multiples of 28 (patch * merge) and <= 1540 (<= 3025 merged visual tokens)
  - CLIP normalize: mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
  - Patchify into 2x2 merge-block order [gh * gw, 3 * 14 * 14 = 588] float32 matching VisionTower::PIXTRAL.
"""
import io
import math

import numpy as np

PATCH, MERGE = 14, 2
FACTOR = PATCH * MERGE  # 28
MAX_SIDE = 1540         # 55 * 28 -> up to 55x55 = 3025 merged tokens
MAX_IMAGE_TOKENS = (MAX_SIDE // FACTOR) ** 2  # 3025
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def smart_resize(height, width, max_tokens=MAX_IMAGE_TOKENS, max_side=MAX_SIDE, factor=FACTOR):
    """Resize preserving aspect ratio: multiples of 28, each side <= max_side, (h/28)*(w/28) <= max_tokens."""
    scale = min(1.0, max_side / max(height, width, 1))
    h = max(factor, int(math.ceil(height * scale / factor)) * factor)
    w = max(factor, int(math.ceil(width * scale / factor)) * factor)
    if h > max_side:
        h = (max_side // factor) * factor
    if w > max_side:
        w = (max_side // factor) * factor
    max_px = max(1, int(max_tokens)) * factor * factor
    if h * w > max_px:
        beta = math.sqrt((h * w) / max_px)
        h = max(factor, int(math.floor(h / beta / factor)) * factor)
        w = max(factor, int(math.floor(w / beta / factor)) * factor)
    return h, w


def patchify(im_arr):
    """im_arr [h, w, 3] normalized float32 -> [gh * gw, 3 * 14 * 14] in 2x2 merge-block order."""
    h, w, _ = im_arr.shape
    gh, gw = h // PATCH, w // PATCH
    x = im_arr.transpose(2, 0, 1).reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)
    return np.ascontiguousarray(x.reshape(gh * gw, 3 * PATCH * PATCH), np.float32)


def preprocess(data: bytes, max_tokens=MAX_IMAGE_TOKENS):
    """Image bytes -> (patches [N, 588] float32, (gh, gw)). N / 4 = merged visual tokens."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    h, w = smart_resize(im.height, im.width, max_tokens=min(MAX_IMAGE_TOKENS, int(max_tokens)))
    if (w, h) != im.size:
        im = im.resize((w, h), Image.BICUBIC)
    arr = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return patchify(arr), (h // PATCH, w // PATCH)
