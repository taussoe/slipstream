"""Our EXL3 4 bpw quantization of GLM-5.3-Flash's MoE layers (routed experts + the shared expert) from the BF16
checkpoint, one safetensors file per layer with exllamav3 tensor names (tools/exl3_overlay.py reads them).

Calibration (bench/results/2026-10-06-expert-formats.md): gate / up of every expert use the
layer's shared input Hessian H = X^T X / n over all calibration tokens (VE_CALIB_DUMP L<L>.x16); down uses the expert's
own input Hessian A^T A / n with A = silu(X gate^T) * (X up^T) over the same tokens. Layers whose output file exists are
skipped (restartable). Run in an image with exllamav3_ext:
    python exl3_quant_glm.py <bf16_snapshot> <dump_dir> <out_dir> <layers: 3,5,7 | all>
"""
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import exl3_quant as xq  # noqa: E402
import fmt_compare as fc  # noqa: E402

dev = "cuda"
snap, dump, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
bf = fc.Reader(snap)
P = "model.language_model.layers."
moe = [L for L in range(80) if bf.has(f"{P}{L}.mlp.experts.0.gate_proj.weight")]
layers = moe if sys.argv[4] == "all" else [int(x) for x in sys.argv[4].split(",")]
n_exp = sum(1 for e in range(1024) if bf.has(f"{P}{moe[0]}.mlp.experts.{e}.gate_proj.weight"))
print(f"{len(layers)} layers, {n_exp} routed experts each", flush=True)


def act_hessian(X, g, u, chunk=16384):
    """A^T A / n, A = silu(X g^T) * (X u^T), in row chunks (fp32)."""
    H = torch.zeros(g.shape[0], g.shape[0], device=dev, dtype=torch.float32)
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk]
        a = torch.nn.functional.silu(x @ g.T) * (x @ u.T)
        H += a.T @ a
    return H / X.shape[0]


for L in layers:
    f = f"{out}/layer_{L}.safetensors"
    if os.path.exists(f):
        print(f"layer {L}: done before", flush=True)
        continue
    t0 = time.time()
    X = torch.from_numpy(np.fromfile(f"{dump}/L{L}.x16", np.float16).reshape(-1, 4096)).to(dev).float()
    H = torch.zeros(4096, 4096, device=dev)
    for i in range(0, X.shape[0], 16384):
        H += X[i:i + 16384].T @ X[i:i + 16384]
    H /= X.shape[0]
    t = {}
    for e in list(range(n_exp)) + [-1]:
        p = f"{P}{L}.mlp.experts.{e}." if e >= 0 else f"{P}{L}.mlp.shared_experts."
        W = {m: bf.get(f"{p}{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
        Hd = act_hessian(X, W["gate"], W["up"])
        seed = L * 1000 + (e if e >= 0 else 999)
        for m in ("gate", "up", "down"):
            tens, _ = xq.quantize(W[m], Hd if m == "down" else H, seed=seed)
            for k, v in tens.items():
                t[f"{p}{m}_proj.{k}"] = v.contiguous()
        if e % 32 == 0:
            print(f"layer {L}: expert {e}, {time.time() - t0:.0f} s", flush=True)
    save_file(t, f + ".tmp")
    os.replace(f + ".tmp", f)
    print(f"layer {L}: {time.time() - t0:.0f} s ({X.shape[0]} calibration tokens)", flush=True)
    del X, H
    torch.cuda.empty_cache()
print("QUANT_DONE", flush=True)
