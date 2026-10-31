"""Qwen3.8-Flash-Next vision tower (model.visual.*, the BF16 checkpoint's first shard) -> slipstream weight file
<out>/weights.vbin + index.json (research/18: the Qwen part).

Architecture: patch embed (Conv3d 3x2x16x16 + bias: f32 [1152, 1536] over (c, t, ph, pw)), learned 48x48 position grid
(bilinear, align corners, to the image's patch grid), 27 blocks (LayerNorm + bias, qkv + bias, axial 2D RoPE on head dim
72, full attention per image, proj + bias, LayerNorm, MLP fc1 -> gelu(tanh) -> fc2 with biases), merger (LayerNorm per
patch, 4 patches of a merge block concatenated, fc1 4608 -> GELU -> fc2 2560). Linears bf16 [out, in]; the rest f32.

usage: python convert_qwen_vision.py <bf16 snapshot> <out_dir>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from convert_glm5 import Writer  # noqa: E402
from convert_glm5_vision import f32_to_bf16  # noqa: E402
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402

P = "model.visual."


def main():
    snap, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    vc = cfg["vision_config"]
    ck = Checkpoint(snap)
    w = Writer(out)

    def f32(name):
        return bf16_to_f32(ck.get(P + name)) if ck.index[P + name][3] == "BF16" else ck.get(P + name).astype(np.float32)

    def lin(dst, name):
        w.raw(dst + ".w", f32_to_bf16(f32(name + ".weight")), "bf16")
        w.raw(dst + ".b", f32(name + ".bias"), "f32")

    pe = f32("patch_embed.proj.weight")
    w.raw("patch.w", pe.reshape(pe.shape[0], -1), "f32")             # [1152, 3*2*16*16] (c, t, ph, pw)
    w.raw("patch.b", f32("patch_embed.proj.bias"), "f32")
    w.raw("pos_embed", f32("pos_embed.weight"), "f32")               # [2304, 1152]
    for i in range(vc["depth"]):
        b = f"blocks.{i}."
        for n in ("norm1", "norm2"):
            w.raw(f"B{i}.{n}.w", f32(b + n + ".weight"), "f32")
            w.raw(f"B{i}.{n}.b", f32(b + n + ".bias"), "f32")
        lin(f"B{i}.qkv", b + "attn.qkv")
        lin(f"B{i}.proj", b + "attn.proj")
        lin(f"B{i}.fc1", b + "mlp.linear_fc1")
        lin(f"B{i}.fc2", b + "mlp.linear_fc2")
    w.raw("merger.ln.w", f32("merger.norm.weight"), "f32")
    w.raw("merger.ln.b", f32("merger.norm.bias"), "f32")
    lin("merger.fc1", "merger.linear_fc1")
    lin("merger.fc2", "merger.linear_fc2")
    w.f.close()
    index = {"config": {**vc, "rope_theta": 10000.0, "image_token_id": cfg["image_token_id"],
                        "video_token_id": cfg["video_token_id"], "vision_start_token_id": cfg["vision_start_token_id"],
                        "vision_end_token_id": cfg["vision_end_token_id"]}, "tensors": w.index}
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"{len(w.index)} tensors, {w.off / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
