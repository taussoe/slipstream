#!/usr/bin/env python3
"""Convert Mistral Large 5 / NemoChonk Pixtral 30-layer Vision tower -> Slipstream VisionTower::PIXTRAL.

Architecture (mistralai/NemoChonk-Nano-95B & NemoChonk-Flash-422B):
  - patch_conv [2048, 3, 14, 14] (no bias) -> ln_pre (RMSNorm, eps=1e-5)
  - 30 transformer layers: H=2048, NH=16, HD=128, I=6144, RMSNorm, 2D Pixtral RoPE (theta=10000),
    bias-free QKV/WO + bias-free SwiGLU (w1=gate, w3=up, w2=down)
  - pre_mm_projector_norm (RMSNorm) -> 2x2 spatial merge -> patch_merger.merging_layer [2048, 8192]
    -> vision_language_adapter.w_in [D, 2048] -> GELU(tanh) -> vision_language_adapter.w_out [D, D]

Usage:
    python3 engine/tools/convert_nemochonk_vision.py <snapshot_or_shard_dir> <out_dir>
"""
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from convert_glm5 import Writer  # noqa: E402
from convert_glm5_vision import f32_to_bf16  # noqa: E402
from formats import bf16_to_f32  # noqa: E402


class _StFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def get_f32(self, name):
        meta = self.hdr[name]
        dt = meta["dtype"]
        s0, s1 = meta["data_offsets"]
        self.f.seek(self.base + s0)
        buf = self.f.read(s1 - s0)
        shape = tuple(meta["shape"])
        if dt == "BF16":
            return bf16_to_f32(np.frombuffer(buf, np.uint16).reshape(shape))
        if dt == "F16":
            return np.frombuffer(buf, np.float16).reshape(shape).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(buf, np.float32).reshape(shape).copy()
        raise ValueError(f"unsupported dtype {dt} for {name}")


def main():
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <snapshot_dir> <out_dir>", file=sys.stderr)
        sys.exit(1)
    snap, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    params = json.load(open(os.path.join(snap, "params.json")))
    vc = params["vision_encoder"]
    D = int(params["dim"])

    idx_files = glob.glob(os.path.join(snap, "*.index.json"))
    if idx_files:
        wm = json.load(open(idx_files[0]))["weight_map"]
        shards = {}
        def get_f32(name):
            fn = os.path.join(snap, wm[name])
            if fn not in shards:
                shards[fn] = _StFile(fn)
            return shards[fn].get_f32(name)
    else:
        st_files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
        assert st_files, f"No safetensors found in {snap}"
        handles = [_StFile(p) for p in st_files]
        kmap = {k: h for h in handles for k in h.hdr.keys() if k != "__metadata__"}
        def get_f32(name):
            return kmap[name].get_f32(name)

    w = Writer(out)
    H = int(vc["hidden_size"])
    depth = int(vc["num_hidden_layers"])
    I = int(vc["intermediate_size"])
    NH = int(vc["num_attention_heads"])
    P = int(vc["patch_size"])
    M = int(vc["spatial_merge_size"])

    # Patch conv [H, 3, P, P] -> [H, 3*P*P] f32 + zero bias
    pc = get_f32("vision_encoder.patch_conv.weight")
    assert pc.shape == (H, 3, P, P), pc.shape
    w.raw("patch.w", pc.reshape(H, -1), "f32")
    w.raw("patch.b", np.zeros(H, dtype=np.float32), "f32")
    w.raw("ln_pre", get_f32("vision_encoder.ln_pre.weight"), "f32")

    zero_qkv_b = np.zeros(3 * H, dtype=np.float32)
    zero_h_b = np.zeros(H, dtype=np.float32)

    for i in range(depth):
        pfx = f"vision_encoder.transformer.layers.{i}."
        w.raw(f"B{i}.norm1", get_f32(pfx + "attention_norm.weight"), "f32")
        wq = get_f32(pfx + "attention.wq.weight")
        wk = get_f32(pfx + "attention.wk.weight")
        wv = get_f32(pfx + "attention.wv.weight")
        w.raw(f"B{i}.qkv.w", f32_to_bf16(np.concatenate([wq, wk, wv], axis=0)), "bf16")
        w.raw(f"B{i}.qkv.b", zero_qkv_b, "f32")
        w.raw(f"B{i}.proj.w", f32_to_bf16(get_f32(pfx + "attention.wo.weight")), "bf16")
        w.raw(f"B{i}.proj.b", zero_h_b, "f32")
        w.raw(f"B{i}.norm2", get_f32(pfx + "ffn_norm.weight"), "f32")
        w1 = get_f32(pfx + "feed_forward.w1.weight")
        w3 = get_f32(pfx + "feed_forward.w3.weight")
        w.raw(f"B{i}.w13.w", f32_to_bf16(np.concatenate([w1, w3], axis=0)), "bf16")
        w.raw(f"B{i}.w2.w", f32_to_bf16(get_f32(pfx + "feed_forward.w2.weight")), "bf16")

    # Pre-projector RMSNorm + 2x2 patch merger [H, H, 2, 2] (Unfold channel-major) -> [H, 2, 2, H] (patch-major)
    w.raw("post_norm", get_f32("pre_mm_projector_norm.weight"), "f32")
    pm = get_f32("patch_merger.merging_layer.weight")
    assert pm.shape == (H, M * M * H), pm.shape
    pm = pm.reshape(H, H, M, M).transpose(0, 2, 3, 1).reshape(H, M * M * H)
    w.raw("pixtral.merge.w", f32_to_bf16(pm), "bf16")
    w.raw("pixtral.w_in.w", f32_to_bf16(get_f32("vision_language_adapter.w_in.weight")), "bf16")
    w.raw("pixtral.w_out.w", f32_to_bf16(get_f32("vision_language_adapter.w_out.weight")), "bf16")

    cfg = {
        "model_type": "pixtral_vision",
        "depth": depth,
        "hidden_size": H,
        "intermediate_size": I,
        "num_heads": NH,
        "patch_size": P,
        "spatial_merge_size": M,
        "out_hidden_size": D,
        "rope_theta": float(vc.get("rope_theta", 10000.0)),
        "norm_eps": float(params.get("norm_eps", 1e-5)),
        "image_size": int(vc.get("max_image_size", vc.get("image_size", 1540))),
        "image_token_id": int(vc.get("image_token_id", 10)),
        "image_break_token_id": int(vc.get("image_break_token_id", 12)),
        "image_end_token_id": int(vc.get("image_end_token_id", 13)),
    }
    w.f.close()
    json.dump({"config": cfg, "tensors": w.index}, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"DONE {out}: Pixtral {depth}L H={H} -> D={D} ({w.off / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
