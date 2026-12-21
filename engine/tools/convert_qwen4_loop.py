"""Convert a Looped Qwen3.8-Flash-Next checkpoint (`alesha-pro` v3 / `sliderforthewin` merged `ckpt_final.safetensors`)
into Slipstream VBin files (one per TP rank, or a single dir for TP=1).

Input: directory containing `ckpt_final.safetensors` and `ckpt_final.json`.
Output: `<out_prefix>_r<rank>/{weights.vbin,index.json}` (for `--tp 2`) or `<out_prefix>` (for `--tp 1`),
        model `"qwen4_exp.loop"`.

Pre-folds `(p_eff, rem_eff)` pass/horizon gates for target `--passes T` (default 2):
  - 1D norms & gates stored in `f32` (`norm` is already `1+w` in v3, `gs_tanh = tanh(gs)`, `one_plus_dk = 1 + dk`)
  - 2D projection matrices stored in `bf16`:
      * `A` as `[rank, in_local]` (row-major along `in_local`)
      * `B` as `[rank, out_local]` (row-major along `out_local`, with `gate * (alpha / rank)` folded in)

    python engine/tools/convert_qwen4_loop.py <ckpt_dir> <out_prefix> [--tp 2] [--passes 2]
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert_glm5 import Writer  # noqa: E402

D, S, W_DIM = 2560, 4, 10240


def load_safetensors_f32(path):
    """Minimal safetensors reader (F32 / BF16 / F16 -> float32 numpy arrays), no torch dependency."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = meta["shape"]
            s0, s1 = meta["data_offsets"]
            f.seek(base + s0)
            raw = f.read(s1 - s0)
            if dt == "F32":
                arr = np.frombuffer(raw, np.float32).reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, np.float16).reshape(shape).astype(np.float32)
            elif dt == "BF16":
                u16 = np.frombuffer(raw, np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            else:
                raise ValueError(f"{path}:{k}: unsupported dtype {dt}")
            out[k] = arr
    return out


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bits."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding) >> 16).astype(np.uint16)


def clamp_slot(idx: int, n_slots: int, max_trained_slot: int) -> int:
    if n_slots <= 0:
        return 0
    cap = min(n_slots - 1, max_trained_slot)
    return max(0, min(int(idx), cap))


def tp_slice_rows(subkey: str, arr: np.ndarray, tp: int, rk: int) -> np.ndarray:
    if tp == 1:
        return arr
    if subkey == "linear_attn.in_proj_qkv":
        assert arr.shape[0] == 10240, arr.shape
        idx = np.concatenate([
            np.arange(1024 * rk, 1024 * (rk + 1)),
            np.arange(2048 + 1024 * rk, 2048 + 1024 * (rk + 1)),
            np.arange(4096 + 3072 * rk, 4096 + 3072 * (rk + 1)),
        ])
        return arr[idx]
    if subkey == "linear_attn.in_proj_z":
        assert arr.shape[0] == 6144, arr.shape
        return arr[3072 * rk : 3072 * (rk + 1)]
    if subkey in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
        assert arr.shape[0] == 48, arr.shape
        return arr[24 * rk : 24 * (rk + 1)]
    if subkey == "self_attn.q_proj":
        assert arr.shape[0] == 12288, arr.shape
        return arr[6144 * rk : 6144 * (rk + 1)]
    if subkey in ("self_attn.k_proj", "self_attn.v_proj"):
        assert arr.shape[0] == 512, arr.shape
        return arr[256 * rk : 256 * (rk + 1)]
    if subkey in ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"):
        assert arr.shape[0] == 640, arr.shape
        return arr[320 * rk : 320 * (rk + 1)]
    return arr


def tp_slice_cols(subkey: str, arr: np.ndarray, tp: int, rk: int) -> np.ndarray:
    if tp == 1:
        return arr
    if subkey in ("linear_attn.out_proj", "self_attn.o_proj"):
        assert arr.shape[1] == 6144, arr.shape
        return arr[:, 3072 * rk : 3072 * (rk + 1)]
    if subkey == "mlp.shared_expert.down_proj":
        assert arr.shape[1] == 640, arr.shape
        return arr[:, 320 * rk : 320 * (rk + 1)]
    return arr


SHORT_SITE = {
    "linear_attn.in_proj_qkv": "gdn_qkv",
    "linear_attn.in_proj_z": "gdn_z",
    "linear_attn.in_proj_a": "gdn_a",
    "linear_attn.in_proj_b": "gdn_b",
    "linear_attn.out_proj": "gdn_out",
    "self_attn.q_proj": "qsa_q",
    "self_attn.k_proj": "qsa_k",
    "self_attn.v_proj": "qsa_v",
    "self_attn.o_proj": "qsa_o",
    "mlp.gate": "router",
    "mlp.shared_expert.gate_proj": "sh_gate",
    "mlp.shared_expert.up_proj": "sh_up",
    "mlp.shared_expert.down_proj": "sh_down",
}


def convert_rank(raw, meta, out_dir, tp, rk, passes):
    lc = meta.get("loop_config", meta)
    core_start = int(lc.get("core_start", 16))
    core_end = int(lc.get("core_end", 32))
    coda_layers_n = int(lc.get("coda_lora_layers", 8))
    hc_count = int(lc.get("hc_count", 4))
    hidden = int(lc.get("hidden_size", 2560))
    entry_rank = int(lc.get("entry_rank", 128))
    mixer_rank = int(lc.get("mixer_rank", 128))
    lora_rank = int(lc.get("lora_rank", 16))
    lora_alpha = float(lc.get("lora_alpha", 32.0))
    max_trained_passes = int(lc.get("max_trained_passes", 9))
    max_trained_slot = max(0, max_trained_passes - 2)
    per_pass = bool(lc.get("per_pass_conditioning", True))
    assert hc_count == S and hidden == D, (hc_count, hidden)
    assert passes >= 2, passes

    os.makedirs(out_dir, exist_ok=True)
    W = Writer(out_dir)

    def raw32(name, arr):
        W.raw(name, np.ascontiguousarray(np.asarray(arr, np.float32)), "f32")

    def raw_bf16(name, arr):
        W.raw(name, np.ascontiguousarray(f32_to_bf16_u16(arr)), "bf16")

    # 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b; per extra pass gs_tanh, gm)
    # In v3 checkpoints, norm_s.weight and norm_a.weight are already centered around 1.0 (1 + w).
    norm_s = raw["workspace_entry.norm_s.weight"].reshape(W_DIM)
    norm_a = raw["workspace_entry.norm_a.weight"].reshape(W_DIM)
    assert 0.5 < float(norm_s.mean()) < 1.5, f"unexpected norm_s mean {norm_s.mean()}"
    raw32("entry.norm_s", norm_s)
    raw32("entry.norm_a", norm_a)
    ea = raw["workspace_entry.entry_a"]  # [128, 20480]
    eb = raw["workspace_entry.entry_b"]  # [10240, 128]
    assert ea.shape == (entry_rank, 2 * W_DIM) and eb.shape == (W_DIM, entry_rank), (ea.shape, eb.shape)
    raw_bf16("entry.a", ea)       # [128, 20480]
    raw_bf16("entry.b", eb.T)     # [128, 10240]

    for p in range(1, passes):
        gs = raw["workspace_entry.g_state_base"].reshape(W_DIM).copy()
        gm = raw["workspace_entry.g_mix_base"].reshape(W_DIM).copy()
        if per_pass and "workspace_entry.g_state_pass" in raw:
            ns = raw["workspace_entry.g_state_pass"].shape[0]
            pe = clamp_slot(p - 1, ns, max_trained_slot)
            re = clamp_slot(passes - 1 - p, ns, max_trained_slot)
            gs = gs + raw["workspace_entry.g_state_pass"][pe].reshape(W_DIM) + raw["workspace_entry.g_state_rem"][re].reshape(W_DIM)
            gm = gm + raw["workspace_entry.g_mix_pass"][pe].reshape(W_DIM) + raw["workspace_entry.g_mix_rem"][re].reshape(W_DIM)
        raw32(f"entry.p{p}.gs_tanh", np.tanh(gs))
        raw32(f"entry.p{p}.gm", gm)

    # 2. GroupedCrossPassMixer for all 16 core layers (core_start .. core_end - 1)
    for off in range(core_end - core_start):
        lid = core_start + off
        pfx = f"core_steps.{off}.mixer."
        mn = raw[pfx + "norm.weight"].reshape(W_DIM)
        assert 0.5 < float(mn.mean()) < 1.5, f"L{lid} mixer norm mean {mn.mean()}"
        ma = raw[pfx + "mix_a"]  # [128, 10240]
        mb = raw[pfx + "mix_b"]  # [10240, 128]
        assert ma.shape == (mixer_rank, W_DIM) and mb.shape == (W_DIM, mixer_rank)
        raw32(f"L{lid}.mix.norm", mn)
        raw_bf16(f"L{lid}.mix.a", ma)     # [128, 10240]
        raw_bf16(f"L{lid}.mix.b", mb.T)   # [128, 10240]
        for p in range(1, passes):
            g = raw[pfx + "gamma"].reshape(W_DIM).copy()
            dk = raw[pfx + "delta_kappa"].reshape(W_DIM).copy()
            if per_pass and (pfx + "gamma_pass") in raw:
                ns = raw[pfx + "gamma_pass"].shape[0]
                pe = clamp_slot(p - 1, ns, max_trained_slot)
                re = clamp_slot(passes - 1 - p, ns, max_trained_slot)
                g = g + raw[pfx + "gamma_pass"][pe].reshape(W_DIM) + raw[pfx + "gamma_rem"][re].reshape(W_DIM)
                dk = dk + raw[pfx + "dkappa_pass"][pe].reshape(W_DIM) + raw[pfx + "dkappa_rem"][re].reshape(W_DIM)
            raw32(f"L{lid}.mix.p{p}.gamma", g)
            raw32(f"L{lid}.mix.p{p}.one_plus_dk", 1.0 + dk)

    # 3. Core LoRAs (pre-folded per extra pass p = 1..passes-1)
    def write_lora(raw_pfx: str, out_pfx: str, subkey: str, p: int | None):
        ka = raw_pfx + subkey + ".lora_a"
        kb = raw_pfx + subkey + ".lora_b"
        if ka not in raw or kb not in raw:
            return False
        a = raw[ka]  # [r, in]
        b = raw[kb]  # [out, r]
        r = a.shape[0]
        scale = lora_alpha / float(r)
        gate = np.ones(r, dtype=np.float32)
        if p is not None and per_pass and (raw_pfx + subkey + ".pass_delta") in raw:
            pd = raw[raw_pfx + subkey + ".pass_delta"]
            rd = raw[raw_pfx + subkey + ".rem_delta"]
            ns = pd.shape[0]
            pe = clamp_slot(p - 1, ns, max_trained_slot)
            re = clamp_slot(passes - 1 - p, ns, max_trained_slot)
            gate = gate + pd[pe] + rd[re]
        b_eff = b * (gate[None, :] * scale)
        a_s = tp_slice_cols(subkey, a, tp, rk)
        b_s = tp_slice_rows(subkey, b_eff, tp, rk)
        short = SHORT_SITE[subkey]
        raw_bf16(f"{out_pfx}{short}.a", a_s)      # [r, in_local]
        raw_bf16(f"{out_pfx}{short}.b", b_s.T)    # [r, out_local]
        return True

    core_sites_count = 0
    for off in range(core_end - core_start):
        lid = core_start + off
        raw_pfx = f"core_steps.{off}.layer."
        for p in range(1, passes):
            for subkey in SHORT_SITE:
                if write_lora(raw_pfx, f"L{lid}.p{p}.", subkey, p):
                    core_sites_count += 1

    coda_sites_count = 0
    for off in range(coda_layers_n):
        lid = core_end + off
        raw_pfx = f"coda.{off}."
        for subkey in SHORT_SITE:
            if write_lora(raw_pfx, f"L{lid}.coda.", subkey, None):
                coda_sites_count += 1

    idx = {
        "model": "qwen4_exp.loop",
        "tp": {"size": tp, "rank": rk},
        "core_start": core_start,
        "core_end": core_end,
        "coda_end": core_end + coda_layers_n,
        "passes": passes,
        "entry_rank": entry_rank,
        "mixer_rank": mixer_rank,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "hidden": hidden,
        "hc_count": hc_count,
        "s_hat_mode": "mul_ref_rms",
        "mixer_source": "core_exit",
        "loop_cd_omega": float(lc.get("loop_cd_omega", 0.0)),
        "loop_cd_ref": str(lc.get("loop_cd_ref", "prev")),
        "source_recipe": meta.get("recipe", ""),
        "source_sha256": meta.get("sha256", ""),
        "tensors": W.index,
    }
    json.dump(idx, open(os.path.join(out_dir, "index.json"), "w"), indent=2)
    W.f.close()
    print(f"rank {rk}/{tp} (T={passes}) -> {out_dir}: {len(W.index)} tensors "
          f"(core_sites={core_sites_count}, coda_sites={coda_sites_count}), {W.off / 2**20:.1f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir", help="dir with ckpt_final.safetensors and ckpt_final.json")
    ap.add_argument("out_prefix", help="output prefix (<prefix>_r0/_r1 for tp=2, or <prefix> for tp=1)")
    ap.add_argument("--tp", type=int, default=2, choices=[1, 2])
    ap.add_argument("--passes", type=int, default=2, help="pre-folded total pass count T (default 2)")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.ckpt_dir, "ckpt_final.json")))
    raw = load_safetensors_f32(os.path.join(a.ckpt_dir, "ckpt_final.safetensors"))
    for rk in range(a.tp):
        out_dir = f"{a.out_prefix}_r{rk}" if a.tp > 1 else a.out_prefix
        convert_rank(raw, meta, out_dir, a.tp, rk, a.passes)


if __name__ == "__main__":
    main()
