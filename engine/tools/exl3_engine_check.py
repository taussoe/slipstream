"""Check the engine's EXL3 MoE (VE_EXL3 overlay) against the source checkpoint: a VE_CALIB_DUMP run with VE_CALIB_Y=1
dumps, per chosen layer, the MoE inputs / routing (rank 0) and every rank's routed-expert partial sums (shared expert
skipped). Here the same partial sums are computed from the EXL3 tensors reconstructed by exllamav3's extension
(W = suh Had Q Had svh), with this rank's intermediate slice. Run in an image with exllamav3_ext.
    python exl3_engine_check.py <dump_dir> <exl3_snapshot> <layer> [rows=64] [tp=2]"""
import sys

import numpy as np
import torch

import fmt_compare as fc

dev = "cuda"
d, snap, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 64
tp = int(sys.argv[5]) if len(sys.argv) > 5 else 2
D, I_full, K1 = 4096, 2048, 9
I = I_full // tp
x = torch.from_numpy(np.fromfile(f"{d}/L{L}.x16", np.float16).reshape(-1, D)[:rows].astype(np.float32)).to(dev)
ids = np.fromfile(f"{d}/L{L}.ids", np.int32).reshape(-1, K1)[:rows]
w = np.fromfile(f"{d}/L{L}.w", np.float32).reshape(-1, K1)[:rows]
r = fc.Reader(snap)
cache = {}


def expert(e):
    if e not in cache:
        p = f"model.language_model.layers.{L}.mlp.experts.{e}"
        cache[e] = {m: fc.exl3(r, f"{p}.{m}_proj", *((I_full, D) if m != "down" else (D, I_full))) for m in ("gate", "up", "down")}
    return cache[e]


limit = 10.0   # config swiglu_limit
for rk in range(tp):
    y = torch.from_numpy(np.fromfile(f"{d}/L{L}.r{rk}.y", np.float32).reshape(-1, D)[:rows]).to(dev)
    ref = torch.zeros_like(y)
    for i in range(rows):
        for k in range(K1 - 1):
            W = expert(int(ids[i, k]))
            sl = slice(rk * I, (rk + 1) * I)
            g = torch.clamp(W["gate"][sl] @ x[i], max=limit)
            u = torch.clamp(W["up"][sl] @ x[i], -limit, limit)
            h = (torch.nn.functional.silu(g) * u).half().float()
            ref[i] += float(w[i, k]) * (W["down"][:, sl] @ h)
    rel = float((y - ref).norm() / ref.norm())
    print(f"layer {L} rank {rk}: {rows} rows, rel err engine vs reconstruction {rel:.2e}")
