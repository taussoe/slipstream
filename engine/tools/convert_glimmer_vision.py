"""Muse Glimmer 1.5 vision tower (model.vision_tower.*, model.vision_adapter.*, model.vision_projection.*)
-> Slipstream weight file <out>/weights.vbin + index.json (dequantized to BF16/F32 for VisionTower::GLIMMER).

Architecture (meta-models/Muse-Glimmer-1.5-30B-NVFP4):
  - ViT-G/14: patch_size 14, patch_temporal 2, hidden_size 1536, 50 blocks, 16 heads (HD=96), MLP 8960 (GELU)
  - Learned 32x32 position grid (bilinear), ln_pre, ln_post
  - 2x2 spatial merge -> vision_adapter.fc1 [4096, 6144] -> GELU -> vision_adapter.fc2 [4096, 4096]
    -> vision_projection [6656, 4096] (exact LLM hidden size 6656)
  - Mixed PTQ checkpoint weights: MXFP8 on attention & fc2, NVFP4 on fc1 -> dequantized cleanly to BF16.

usage: python engine/tools/convert_glimmer_vision.py <snapshot> <out_dir>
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
from formats import bf16_to_f32, dequant_mxfp8, dequant_nvfp4  # noqa: E402
from st import Checkpoint  # noqa: E402

PV = "model.vision_tower."


def main():
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <snapshot> <out_dir>", file=sys.stderr)
        sys.exit(1)
    snap, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    vc = cfg["vision_config"]
    tc = cfg.get("text_config", {})
    ck = Checkpoint(snap)
    w = Writer(out)

    def get_f32(name):
        dt = ck.index[name][3]
        raw = ck.get(name)
        if dt == "BF16":
            return bf16_to_f32(raw)
        if dt == "F8_E4M3":
            return dequant_mxfp8(raw, ck.get(name + "_scale_inv"))
        if dt == "U8" and (name + "_scale") in ck.index:
            s2 = float(ck.get(name + "_scale_2").reshape(-1)[0])
            return dequant_nvfp4(raw, ck.get(name + "_scale"), s2)
        return raw.astype(np.float32)

    def lin(dst, prefix):
        w.raw(dst + ".w", f32_to_bf16(get_f32(prefix + ".weight")), "bf16")
        bname = prefix + ".bias"
        if bname in ck.index:
            w.raw(dst + ".b", get_f32(bname), "f32")

    pe = get_f32(PV + "patch_embedder.patch_embedding.weight")
    w.raw("patch.w", pe.reshape(pe.shape[0], -1), "f32")
    w.raw("patch.b", np.zeros(pe.shape[0], dtype=np.float32), "f32")
    w.raw("pos_embed", get_f32(PV + "patch_embedder.position_embedding_table.weight"), "f32")
    w.raw("ln_pre.w", get_f32(PV + "ln_pre.weight"), "f32")
    w.raw("ln_pre.b", get_f32(PV + "ln_pre.bias"), "f32")
    w.raw("ln_post.w", get_f32(PV + "ln_post.weight"), "f32")
    w.raw("ln_post.b", get_f32(PV + "ln_post.bias"), "f32")

    depth = int(vc["num_hidden_layers"])
    for i in range(depth):
        b = f"{PV}layers.{i}."
        for n in ("norm1", "norm2"):
            w.raw(f"B{i}.{n}.w", get_f32(b + n + ".weight"), "f32")
            w.raw(f"B{i}.{n}.b", get_f32(b + n + ".bias"), "f32")
        q_w = get_f32(b + "attn.q_proj.weight")
        k_w = get_f32(b + "attn.k_proj.weight")
        v_w = get_f32(b + "attn.v_proj.weight")
        qkv_w = np.concatenate([q_w, k_w, v_w], axis=0)
        qkv_b = np.concatenate([get_f32(b + "attn.q_proj.bias"),
                                get_f32(b + "attn.k_proj.bias"),
                                get_f32(b + "attn.v_proj.bias")], axis=0)
        w.raw(f"B{i}.qkv.w", f32_to_bf16(qkv_w), "bf16")
        w.raw(f"B{i}.qkv.b", qkv_b, "f32")
        lin(f"B{i}.proj", b + "attn.proj")
        lin(f"B{i}.fc1", b + "mlp.fc1")
        lin(f"B{i}.fc2", b + "mlp.fc2")

    # 3-stage projector: fc1 [4096, 6144] -> GELU -> fc2 [4096, 4096] -> vision_projection [6656, 4096]
    # Checkpoint adapter.fc1 expects pixel-unshuffle [H=1536, 4] columns; permute once to [4, H=1536] so
    # VisionTower::GLIMMER reads contiguous 2x2 merge blocks with zero runtime transpose.
    H_vis = int(vc["hidden_size"])
    fc1_w = get_f32("model.vision_adapter.fc1.weight")
    fc1_w = np.ascontiguousarray(fc1_w.reshape(fc1_w.shape[0], H_vis, 4).transpose(0, 2, 1).reshape(fc1_w.shape[0], 4 * H_vis))
    w.raw("adapter.fc1.w", f32_to_bf16(fc1_w), "bf16")
    lin("adapter.fc2", "model.vision_adapter.fc2")
    lin("adapter.proj", "model.vision_projection")
    w.f.close()

    out_dim = int(tc.get("hidden_size", 6656))
    proj_dim = int(cfg.get("projector_hidden_size", 4096))
    index = {
        "config": {
            "model_type": "muse_glimmer_vision",
            "depth": depth,
            "hidden_size": int(vc["hidden_size"]),
            "intermediate_size": int(vc["intermediate_size"]),
            "num_heads": int(vc["num_attention_heads"]),
            "patch_size": int(vc["patch_size"]),
            "spatial_merge_size": int(vc.get("merge_size", 2)),
            "num_position_embeddings": int(vc.get("pos_emb_height", 32)) * int(vc.get("pos_emb_width", 32)),
            "projector_hidden_size": proj_dim,
            "out_hidden_size": out_dim,
            "layer_norm_eps": float(vc.get("layer_norm_eps", 1e-5)),
            "rope_theta": float(vc.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            "image_token_id": int(cfg.get("image_token_id", 200092)),
            "video_token_id": int(cfg.get("video_token_id", 200091)),
        },
        "tensors": w.index,
    }
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"[glimmer_vision] {len(w.index)} tensors, {w.off / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
