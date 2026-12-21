"""Convert a DeepSeek-V4.1 sushi-dsv41-loop-v1 adapter dir into Slipstream VBin files (one per TP rank).

Input: an exported loop adapter dir containing loop.json, entry.safetensors, core/adapter.safetensors,
coda/adapter.safetensors (e.g. R5-A@300 from jasontitus/dsv41-loop-eval).

Output: <out_prefix>_r<rank>/{weights.vbin,index.json} (or <out_prefix> for --tp 1), model "deepseek_v41.loop".
All tensors are stored as fp32, with A matrices transposed to [rank, in] for coalesced GEMV/GEMM.

    python engine/tools/convert_dsv41_loop.py <adapter_dir> <out_prefix> [--tp 2]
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

D, NH, HD, NG, OL, QL, INTER = 5120, 64, 512, 8, 1024, 1280, 2304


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


def find_pair(tensors, lid, sub):
    for pfx in (f"blocks.{lid}.", f"layers.{lid}.", f"model.layers.{lid}."):
        ka = pfx + sub + ".lora_a"
        kb = pfx + sub + ".lora_b"
        if ka in tensors and kb in tensors:
            return tensors[ka], tensors[kb]
        ka2 = pfx + sub + ".lora_A.weight"
        kb2 = pfx + sub + ".lora_B.weight"
        if ka2 in tensors and kb2 in tensors:
            return tensors[ka2].T.copy(), tensors[kb2].T.copy()
    raise KeyError(f"missing layer {lid} {sub}")


def convert_rank(src, out_dir, tp, rk):
    meta = json.load(open(os.path.join(src, "loop.json")))
    assert meta["format"] == "sushi-dsv41-loop-v1", meta["format"]
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])
    entry_rank = int(meta["entry_rank"])
    lora_rank = int(meta["lora_rank"])
    lora_scale = float(meta["lora_scale"])
    hidden = int(meta["hidden"])
    hc_mult = int(meta["hc_mult"])
    control = bool(meta.get("control", False))
    assert hidden == D and hc_mult == 4, (hidden, hc_mult)

    entry_t = load_safetensors_f32(os.path.join(src, "entry.safetensors"))
    core_t = load_safetensors_f32(os.path.join(src, "core", "adapter.safetensors"))
    coda_t = load_safetensors_f32(os.path.join(src, "coda", "adapter.safetensors"))
    core_layers = list(range(core_start, core_end))
    coda_layers = [int(x) for x in meta.get("coda", [])]

    os.makedirs(out_dir, exist_ok=True)
    W = Writer(out_dir)

    def raw32(name, arr):
        W.raw(name, np.ascontiguousarray(np.asarray(arr, np.float32)), "f32")

    # WorkspaceEntry weights for p = 1 .. passes - 1
    for q in range(1, passes):
        gs = entry_t[f"entry.p{q}.gs"]
        gm = entry_t[f"entry.p{q}.gm"]
        a = entry_t[f"entry.p{q}.a"]   # [2*D, entry_rank]
        b = entry_t[f"entry.p{q}.b"]   # [entry_rank, D]
        assert gs.shape == (4, D) and gm.shape == (4, D)
        assert a.shape == (2 * D, entry_rank) and b.shape == (entry_rank, D)
        raw32(f"entry.p{q}.gs", gs)
        raw32(f"entry.p{q}.gm", gm)
        raw32(f"entry.p{q}.a_t", a.T)  # [entry_rank, 2*D]
        raw32(f"entry.p{q}.b", b)      # [entry_rank, D]

    H, G, I = NH // tp, NG // tp, INTER // tp

    def write_layer(lid, tensors):
        p = f"L{lid}."
        # Replicated: wq_a [D, r] -> [r, QL], wkv [D, r] -> [r, HD]
        a, b = find_pair(tensors, lid, "attn.linears.wq_a")
        assert a.shape == (D, lora_rank) and b.shape == (lora_rank, QL)
        raw32(p + "wq_a.a_t", a.T)
        raw32(p + "wq_a.b", b)

        a, b = find_pair(tensors, lid, "attn.linears.wkv")
        assert a.shape == (D, lora_rank) and b.shape == (lora_rank, HD)
        raw32(p + "wkv.a_t", a.T)
        raw32(p + "wkv.b", b)

        # Column-parallel: wq_b [QL, r] -> [r, NH*HD], slice out by rank
        a, b = find_pair(tensors, lid, "attn.linears.wq_b")
        assert a.shape == (QL, lora_rank) and b.shape == (lora_rank, NH * HD)
        raw32(p + "wq_b.a_t", a.T)
        raw32(p + "wq_b.b", b[:, rk * H * HD:(rk + 1) * H * HD])

        # Group-sharded: wo_a.g{g}, rank takes groups [rk*G, (rk+1)*G)
        a_list, b_list = [], []
        for g in range(rk * G, (rk + 1) * G):
            ga, gb = find_pair(tensors, lid, f"attn.linears.wo_a.g{g}")
            assert ga.shape == (8 * HD, lora_rank) and gb.shape == (lora_rank, OL)
            a_list.append(ga.T)
            b_list.append(gb)
        raw32(p + "wo_a.a_t", np.stack(a_list, axis=0))  # [G, r, 4096]
        raw32(p + "wo_a.b", np.stack(b_list, axis=0))    # [G, r, 1024]

        # Row-parallel: wo_b [NG*OL, r] -> [r, D], slice in by rank
        a, b = find_pair(tensors, lid, "attn.linears.wo_b")
        assert a.shape == (NG * OL, lora_rank) and b.shape == (lora_rank, D)
        raw32(p + "wo_b.a_t", a[rk * G * OL:(rk + 1) * G * OL, :].T)
        raw32(p + "wo_b.b", b)

        # Shared expert: w1 / w3 column-parallel, w2 row-parallel
        for site in ("w1", "w3"):
            a, b = find_pair(tensors, lid, f"ffn.shared_experts.{site}")
            assert a.shape == (D, lora_rank) and b.shape == (lora_rank, INTER)
            raw32(p + f"{site}.a_t", a.T)
            raw32(p + f"{site}.b", b[:, rk * I:(rk + 1) * I])

        a, b = find_pair(tensors, lid, "ffn.shared_experts.w2")
        assert a.shape == (INTER, lora_rank) and b.shape == (lora_rank, D)
        raw32(p + "w2.a_t", a[rk * I:(rk + 1) * I, :].T)
        raw32(p + "w2.b", b)

    for lid in core_layers:
        write_layer(lid, core_t)
    for lid in coda_layers:
        write_layer(lid, coda_t)

    idx = {
        "model": "deepseek_v41.loop",
        "tp": {"size": tp, "rank": rk},
        "core_start": core_start,
        "core_end": core_end,
        "coda_layers": coda_layers,
        "trained_passes": passes,
        "entry_rank": entry_rank,
        "lora_rank": lora_rank,
        "lora_scale": lora_scale,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "control": control,
        "source": meta.get("source", {}),
        "tensors": W.index,
    }
    json.dump(idx, open(os.path.join(out_dir, "index.json"), "w"), indent=2)
    W.f.close()
    print(f"rank {rk}/{tp} -> {out_dir}: {len(W.index)} tensors, {W.off / 2**20:.1f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir", help="sushi-dsv41-loop-v1 directory (loop.json, entry.safetensors, core/, coda/)")
    ap.add_argument("out_prefix", help="output prefix (<prefix>_r0 / <prefix>_r1 for tp=2)")
    ap.add_argument("--tp", type=int, default=2, choices=[1, 2])
    a = ap.parse_args()
    for rk in range(a.tp):
        out_dir = f"{a.out_prefix}_r{rk}" if a.tp > 1 else a.out_prefix
        convert_rank(a.adapter_dir, out_dir, a.tp, rk)


if __name__ == "__main__":
    main()
