"""DeepSeek-V4.1-Flash vision tower (vision.*, aligner.*, image_start / image_newline / image_end of the original BF16
checkpoint, shards 1-2) -> slipstream weight file <out>/weights.vbin + index.json (models/vision_tower.cu, kind DSV41).

Architecture (ref/dsv41/vision.py): patch embed (Linear over a 3 x 14 x 14 patch, c-major; one frame), 32 blocks
(RMSNorm eps 1e-6, wqkv + bias, axial 2D RoPE over half the head dims -- rows first, columns second, as GLM's /
Qwen's -- full attention over the image, wo + bias, RMSNorm, SwiGLU w1 = [gate | up] 2 x 2816 without bias or clamp,
w2 without bias), final RMSNorm; aligner: 3x3 unfold of the patch grid (zero padded; row c * 9 + ki * 3 + kj, as
F.unfold), w1 9216 -> 5120 + bias, exact GELU, w2 5120 -> 5120 + bias. The span delimiters' learned embeddings
(image_start / image_newline / image_end) travel with the tower: it returns an image's whole prompt span.
Linear weights bf16 [out, in] (the patch embed f32); norms / biases f32; the delimiters bf16.

usage: python convert_dsv41_vision.py <orig 1017 dir> <out_dir>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from convert_glm5 import Writer  # noqa: E402
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402


def main():
    snap, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    vc = cfg["vision_config"]
    ck = Checkpoint(snap)
    w = Writer(out)

    def f32(name):
        return bf16_to_f32(ck.get(name)) if ck.index[name][3] == "BF16" else ck.get(name).astype(np.float32)

    def raw16(name):   # a BF16 tensor's bits unchanged
        assert ck.index[name][3] == "BF16", name
        return np.ascontiguousarray(ck.get(name)).view(np.uint16)

    def lin(dst, name, bias=True):
        w.raw(dst + ".w", raw16(name + ".weight"), "bf16")
        if bias:
            w.raw(dst + ".b", f32(name + ".bias"), "f32")

    w.raw("patch.w", f32("vision.patch_embed.proj.weight"), "f32")   # [1024, 3 * 14 * 14]
    w.raw("patch.b", f32("vision.patch_embed.proj.bias"), "f32")
    for i in range(vc["num_hidden_layers"]):
        b = f"vision.blocks.{i}."
        w.raw(f"B{i}.norm1", f32(b + "norm1.weight"), "f32")
        w.raw(f"B{i}.norm2", f32(b + "norm2.weight"), "f32")
        lin(f"B{i}.qkv", b + "attn.wqkv")
        lin(f"B{i}.proj", b + "attn.wo")
        lin(f"B{i}.w13", b + "mlp.w1", bias=False)   # [gate 2816 | up 2816][1024]
        lin(f"B{i}.w2", b + "mlp.w2", bias=False)
    w.raw("post_norm", f32("vision.norm.weight"), "f32")
    lin("aligner.w1", "aligner.w1")
    lin("aligner.w2", "aligner.w2")
    for n in ("image_start", "image_newline", "image_end"):
        w.raw("img." + n, raw16(n), "bf16")
    w.f.close()
    config = {"model": "deepseek_v41_vision", "depth": vc["num_hidden_layers"], "hidden_size": vc["hidden_size"],
              "intermediate_size": vc["intermediate_size"], "num_heads": vc["num_attention_heads"],
              "patch_size": vc["patch_size"], "out_hidden_size": cfg.get("text_config", cfg).get("hidden_size", 5120),
              "spatial_merge_size": vc["downsample_ratio"], "rope_theta": float(vc["rope_theta"]),
              "max_image_tokens": vc["max_image_tokens"], "min_pixels": vc["min_pixels"],
              "max_wh_ratio": vc.get("max_wh_ratio"), "image_token_id": cfg["image_token_id"]}
    json.dump({"config": config, "tensors": w.index}, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"{len(w.index)} tensors, {w.off / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
