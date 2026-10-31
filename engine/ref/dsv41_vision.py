"""DeepSeek-V4.1-Flash image preprocessing for the server (numpy + PIL, no torch): ref/dsv41/image_processor.py's
plan_image_grid / load_image, the same pixels and patch order.

An image becomes a gh x gw grid of 14 x 14 patches (row-major, each patch c-major: 3 x 14 x 14 = 588 values,
(x / 255 - 0.5) / 0.5 rounded to bf16 as the reference's tensor) and, after the tower's 3x3 aligner, a
ceil(gh / 3) x ceil(gw / 3) grid of cells; its prompt span is [start] + ([cell] * w3 + [newline]) * h3 + [end]
(span_rows), every position carrying the image token.
"""
import io
import math

import numpy as np
from PIL import Image, ImageOps

PATCH, MERGE = 14, 3
MIN_PIXELS = 544 * 544
MAX_TOKENS = 1024    # the whole span, delimiters included (vision_config max_image_tokens)


def span_rows(n_llm_h, n_llm_w):
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(best_h, best_w):
    return math.ceil((best_h // PATCH) / MERGE), math.ceil((best_w // PATCH) / MERGE)


def _solve_resize_ratio(height, width, max_n_token):
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = PATCH * MERGE
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / PATCH) * PATCH, math.floor(width * beta / PATCH) * PATCH


def plan(width, height, max_n_token=MAX_TOKENS, min_pixels=MIN_PIXELS, max_wh_ratio=None):
    """(n_llm_h, n_llm_w, best_height, best_width) for an image of this original size (plan_image_grid)."""
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = height * max_wh_ratio
    if 0 < width * height < min_pixels:
        ratio = (min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_w = math.ceil(width / PATCH) * PATCH
    best_h = math.ceil(height / PATCH) * PATCH
    n_h, n_w = _llm_grid(best_h, best_w)
    if span_rows(n_h, n_w) > max_n_token:
        best_h, best_w = _solve_resize_ratio(height, width, max_n_token)
        n_h, n_w = _llm_grid(best_h, best_w)
        assert span_rows(n_h, n_w) <= max_n_token
    return n_h, n_w, best_h, best_w


def _bf16(x):   # round to nearest even, back to f32
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def preprocess(data, max_n_token=MAX_TOKENS, min_pixels=MIN_PIXELS, max_wh_ratio=None):
    """Image bytes -> (patches float32 [gh * gw][588], (gh, gw), (n_llm_h, n_llm_w))."""
    with Image.open(io.BytesIO(data)) as src:
        image = src.convert("RGB")
    n_h, n_w, best_h, best_w = plan(image.width, image.height, max_n_token, min_pixels, max_wh_ratio)
    gh, gw = best_h // PATCH, best_w // PATCH
    if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
        image = image.resize((best_w, best_h))
    else:
        image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
    x = _bf16((x - 0.5) / 0.5)
    patches = x.reshape(3, gh, PATCH, gw, PATCH).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 3 * PATCH * PATCH)
    return np.ascontiguousarray(patches, np.float32), (gh, gw), (n_h, n_w)
