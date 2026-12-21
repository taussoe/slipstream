"""Convert a LoopUS Qwen4 adapter (`yhfgyyf/loop-Qwen4-35B-A3B-FP8` `loopus_adapter.pt`)
into Slipstream VBin files (one per TP rank for `--tp 2`, or a single dir for `--tp 1`).

Input: directory containing `loopus_adapter.pt` (and optionally `adapter_config.json`), or path to `.pt` file.
Output: `<out_prefix>_r<rank>/{weights.vbin,index.json}` (for `--tp 2`) or `<out_prefix>` (for `--tp 1`),
        model `"qwen4_exp.loopus"`.

Stored tensors:
  - `step_embed` (f32 `[max_loops, W]`)
  - `in_gate.{norm_a, norm_b, fc1_b, fc2_b}` (f32), `in_gate.fc1_w` (bf16 `[B, 2*W]`), `in_gate.fc2_w` (bf16 `[B, W]`, transposed)
  - `out_gate.{norm_a, norm_b, fc1_b, fc2_b}` (f32), `out_gate.fc1_w` (bf16 `[B, 2*W]`), `out_gate.fc2_w` (bf16 `[B, W]`, transposed)
  - Shared Core LoRAs (`L{lid}.core.<site>.a` bf16 `[r, in_local]`, `L{lid}.core.<site>.b` bf16 `[r, out_local]` with `alpha/r` folded in)
    for `lid` in `[loop_start, loop_end]`.

    python engine/tools/convert_qwen4_loopus.py <ckpt_dir_or_pt> <out_prefix> [--tp 2]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert_glm5 import Writer  # noqa: E402
from convert_qwen4_loop import SHORT_SITE, f32_to_bf16_u16  # noqa: E402


def tp_slice_rows(subkey: str, arr: np.ndarray, tp: int, rk: int, cfg: dict) -> np.ndarray:
    if tp == 1:
        return arr
    if subkey == "linear_attn.in_proj_qkv":
        # Q: nk*128, K: nk*128, V: nv*128 (for Qwen4-35B: 2048 | 2048 | 4096 = 8192)
        n = arr.shape[0]
        if n == 8192:
            qk, v = 2048, 4096
        elif n == 10240:
            qk, v = 2048, 6144
        else:
            raise ValueError(f"unexpected in_proj_qkv rows {n}")
        qkh, vh = qk // tp, v // tp
        idx = np.concatenate([
            np.arange(qkh * rk, qkh * (rk + 1)),
            np.arange(qk + qkh * rk, qk + qkh * (rk + 1)),
            np.arange(2 * qk + vh * rk, 2 * qk + vh * (rk + 1)),
        ])
        return arr[idx]
    if subkey in (
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
    ):
        assert arr.shape[0] % tp == 0, (subkey, arr.shape)
        h = arr.shape[0] // tp
        return arr[h * rk : h * (rk + 1)]
    return arr


def tp_slice_cols(subkey: str, arr: np.ndarray, tp: int, rk: int) -> np.ndarray:
    if tp == 1:
        return arr
    if subkey in ("linear_attn.out_proj", "self_attn.o_proj", "mlp.shared_expert.down_proj"):
        assert arr.shape[1] % tp == 0, (subkey, arr.shape)
        h = arr.shape[1] // tp
        return arr[:, h * rk : h * (rk + 1)]
    return arr


def to_f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).numpy()


def convert_rank(sd: dict, cfg: dict, out_dir: str, tp: int, rk: int):
    loop_start = int(cfg["loop_start"])
    loop_end_incl = int(cfg["loop_end"])
    core_start = loop_start
    core_end = loop_end_incl + 1
    max_loops = int(cfg["max_loops"])
    bottleneck = int(cfg["gate_bottleneck"])
    lora_r = int(cfg["lora_r"])
    lora_alpha = float(cfg["lora_alpha"])
    share_lora_k1 = bool(cfg.get("share_lora_k1", True))
    recommended_k = int(cfg.get("recommended_k", min(3, max_loops)))

    step_embed = to_f32(sd["step_embed.weight"])  # [max_loops, W]
    assert step_embed.shape[0] == max_loops, step_embed.shape
    W_dim = int(step_embed.shape[1])
    hc_count = 4
    hidden = W_dim // hc_count
    assert hidden * hc_count == W_dim

    os.makedirs(out_dir, exist_ok=True)
    W = Writer(out_dir)

    def raw32(name, arr):
        W.raw(name, np.ascontiguousarray(np.asarray(arr, np.float32)), "f32")

    def raw_bf16(name, arr):
        W.raw(name, np.ascontiguousarray(f32_to_bf16_u16(arr)), "bf16")

    raw32("step_embed", step_embed)

    for gname in ("in_gate", "out_gate"):
        na = to_f32(sd[f"{gname}.norm_a.weight"]).reshape(W_dim)
        nb = to_f32(sd[f"{gname}.norm_b.weight"]).reshape(W_dim)
        fc1_w = to_f32(sd[f"{gname}.fc1.weight"])  # [B, 2*W]
        fc1_b = to_f32(sd[f"{gname}.fc1.bias"]).reshape(bottleneck)
        fc2_w = to_f32(sd[f"{gname}.fc2.weight"])  # [W, B]
        fc2_b = to_f32(sd[f"{gname}.fc2.bias"]).reshape(W_dim)
        assert fc1_w.shape == (bottleneck, 2 * W_dim), (gname, fc1_w.shape)
        assert fc2_w.shape == (W_dim, bottleneck), (gname, fc2_w.shape)
        raw32(f"{gname}.norm_a", na)
        raw32(f"{gname}.norm_b", nb)
        raw_bf16(f"{gname}.fc1_w", fc1_w)      # [B, 2*W]
        raw32(f"{gname}.fc1_b", fc1_b)         # [B]
        raw_bf16(f"{gname}.fc2_w", fc2_w.T)    # [B, W]
        raw32(f"{gname}.fc2_b", fc2_b)         # [W]

    scale = lora_alpha / float(lora_r)
    core_sites = 0
    for lid in range(core_start, core_end):
        raw_pfx = f"base.model.layers.{lid}."
        for subkey, short in SHORT_SITE.items():
            ka = raw_pfx + subkey + ".lora_A"
            kb = raw_pfx + subkey + ".lora_B"
            if ka not in sd or kb not in sd:
                continue
            a = to_f32(sd[ka])          # [r, in]
            b = to_f32(sd[kb]) * scale  # [out, r]
            assert a.shape[0] == lora_r and b.shape[1] == lora_r, (ka, a.shape, b.shape)
            a_s = tp_slice_cols(subkey, a, tp, rk)
            b_s = tp_slice_rows(subkey, b, tp, rk, cfg)
            raw_bf16(f"L{lid}.core.{short}.a", a_s)    # [r, in_local]
            raw_bf16(f"L{lid}.core.{short}.b", b_s.T)  # [r, out_local]
            core_sites += 1

    idx = {
        "model": "qwen4_exp.loopus",
        "tp": {"size": tp, "rank": rk},
        "core_start": core_start,
        "core_end": core_end,
        "coda_end": core_end,
        "max_loops": max_loops,
        "recommended_k": recommended_k,
        "passes": recommended_k,
        "gate_bottleneck": bottleneck,
        "lora_rank": lora_r,
        "lora_alpha": lora_alpha,
        "share_lora_k1": share_lora_k1,
        "hidden": hidden,
        "hc_count": hc_count,
        "tensors": W.index,
    }
    json.dump(idx, open(os.path.join(out_dir, "index.json"), "w"), indent=2)
    W.f.close()
    print(f"rank {rk}/{tp} (LoopUS K<={max_loops}, rec K={recommended_k}) -> {out_dir}: "
          f"{len(W.index)} tensors (core_sites={core_sites}), {W.off / 2**20:.1f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="dir with loopus_adapter.pt or path to loopus_adapter.pt")
    ap.add_argument("out_prefix", help="output prefix (<prefix>_r0/_r1 for tp=2, or <prefix> for tp=1)")
    ap.add_argument("--tp", type=int, default=2, choices=[1, 2])
    a = ap.parse_args()
    pt_path = os.path.join(a.ckpt, "loopus_adapter.pt") if os.path.isdir(a.ckpt) else a.ckpt
    ck = torch.load(pt_path, map_location="cpu", weights_only=True)
    cfg = dict(ck["config"])
    ad_cfg = os.path.join(os.path.dirname(pt_path), "adapter_config.json")
    if os.path.exists(ad_cfg):
        extra = json.load(open(ad_cfg))
        for k in ("recommended_k", "share_lora_k1"):
            if k in extra and k not in cfg:
                cfg[k] = extra[k]
    sd = ck["state_dict"]
    for rk in range(a.tp):
        out_dir = f"{a.out_prefix}_r{rk}" if a.tp > 1 else a.out_prefix
        convert_rank(sd, cfg, out_dir, a.tp, rk)


if __name__ == "__main__":
    main()
