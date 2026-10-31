"""GLM-5.3-Flash vision tower (model.visual.*, BF16 checkpoint) -> slipstream weight file <out>/weights.vbin + index.json.

Architecture (research/18-glm5-vision.md): patch embed (Conv3d 3x2x14x14: one f32 [1024, 1176] matrix over
(c, t, ph, pw); a still image repeats its frame), 24 blocks (RMSNorm, qkv + bias, q/k RMSNorm
per head, axial 2D RoPE, full attention per image, proj + bias, RMSNorm, SwiGLU MLP with biases and clamp 10),
post RMSNorm, downsample Conv2d 2x2 (one [4096, 4 * 1024] matrix over the 4 patches of a merge block, patch-major),
merger (proj, LayerNorm, GELU, SwiGLU 4096 -> 10240 -> 4096). Linear weights bf16 [out, in]; norms / biases f32.

usage: python convert_glm5_vision.py <bf16 snapshot> <out_dir>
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

P = "model.visual."


def f32_to_bf16(x: np.ndarray) -> np.ndarray:   # round to nearest even
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def main():
    snap, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    vc = cfg["vision_config"]
    ck = Checkpoint(snap)
    w = Writer(out)

    def f32(name):
        return bf16_to_f32(ck.get(P + name)) if ck.index[P + name][3] == "BF16" else ck.get(P + name).astype(np.float32)

    def lin(dst, name, bias=True):
        w.raw(dst + ".w", f32_to_bf16(f32(name + ".weight")), "bf16")
        if bias:
            w.raw(dst + ".b", f32(name + ".bias"), "f32")

    pe = f32("patch_embed.proj.weight")                      # [1024, 3, 2, 14, 14]
    w.raw("patch.w", pe.reshape(pe.shape[0], -1), "f32")   # [1024, 3*2*14*14] (c, t, ph, pw): 2 frames (video pairs)
    w.raw("patch.b", f32("patch_embed.proj.bias"), "f32")
    for i in range(vc["depth"]):
        b = f"blocks.{i}."
        w.raw(f"B{i}.norm1", f32(b + "norm1.weight"), "f32")
        w.raw(f"B{i}.norm2", f32(b + "norm2.weight"), "f32")
        lin(f"B{i}.qkv", b + "attn.qkv")
        lin(f"B{i}.proj", b + "attn.proj")
        w.raw(f"B{i}.q_norm", f32(b + "attn.q_norm.weight"), "f32")
        w.raw(f"B{i}.k_norm", f32(b + "attn.k_norm.weight"), "f32")
        lin(f"B{i}.gate", b + "mlp.gate_proj")
        lin(f"B{i}.up", b + "mlp.up_proj")
        lin(f"B{i}.down", b + "mlp.down_proj")
    w.raw("post_norm", f32("post_layernorm.weight"), "f32")
    ds = f32("downsample.weight")                            # [4096, 1024, 2, 2] -> [4096, (i*2+j)*1024 + c]
    w.raw("down.w", f32_to_bf16(ds.transpose(0, 2, 3, 1).reshape(ds.shape[0], -1)), "bf16")
    w.raw("down.b", f32("downsample.bias"), "f32")
    lin("merger.proj", "merger.proj", bias=False)
    w.raw("merger.ln.w", f32("merger.post_projection_norm.weight"), "f32")
    w.raw("merger.ln.b", f32("merger.post_projection_norm.bias"), "f32")
    lin("merger.gate", "merger.gate_proj", bias=False)
    lin("merger.up", "merger.up_proj", bias=False)
    lin("merger.down", "merger.down_proj", bias=False)
    w.f.close()
    index = {"config": {**vc, "image_token_id": cfg["image_token_id"], "image_start_token_id": cfg["image_start_token_id"],
                        "image_end_token_id": cfg["image_end_token_id"], "rope_theta": 10000.0},
             "tensors": w.index}
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"{len(w.index)} tensors, {w.off / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
