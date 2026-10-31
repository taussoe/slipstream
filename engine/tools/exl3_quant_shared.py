"""Our EXL3 4 bpw quantization (tools/exl3_quant.py) of GLM-5.3-Flash's shared experts from the BF16 checkpoint, written
with exllamav3 tensor names (model.language_model.layers.L.mlp.shared_experts.{gate,up,down}_proj.{trellis,suh,svh,mcg})
for tools/exl3_overlay.py --shared-src. Hessians: the layer's calibration dump (VE_CALIB_DUMP L<L>.x16: every token
reaches the shared expert) where present, else none (incoherence processing + Viterbi only). Run in an image with
exllamav3_ext.   python exl3_quant_shared.py <bf16_snapshot> <out_dir> [dump_dir] [layers=all]"""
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
snap, out = sys.argv[1], sys.argv[2]
dump = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(out, exist_ok=True)
bf = fc.Reader(snap)
layers = [L for L in range(80) if bf.has(f"model.language_model.layers.{L}.mlp.shared_experts.gate_proj.weight")]
if len(sys.argv) > 4 and sys.argv[4] != "all":
    layers = [int(x) for x in sys.argv[4].split(",")]
for L in layers:
    t0 = time.time()
    p = f"model.language_model.layers.{L}.mlp.shared_experts."
    W = {m: bf.get(f"{p}{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
    H_gu = H_d = None
    f = f"{dump}/L{L}.x16"
    if dump and os.path.exists(f):
        X = torch.from_numpy(np.fromfile(f, np.float16).reshape(-1, W["gate"].shape[1])[:110000].astype(np.float32)).to(dev)
        H_gu = X.T @ X / X.shape[0]
        A = torch.nn.functional.silu(X @ W["gate"].T) * (X @ W["up"].T)
        H_d = A.T @ A / A.shape[0]
        del X, A
    t = {}
    for m in ("gate", "up", "down"):
        tens, _ = xq.quantize(W[m], H_d if m == "down" else H_gu, seed=L * 1000 + 999)
        for k, v in tens.items():
            t[f"{p}{m}_proj.{k}"] = v.contiguous()
    save_file(t, f"{out}/shared_L{L}.safetensors")
    print(f"layer {L}: {time.time() - t0:.0f}s ({'calibrated' if H_gu is not None else 'no Hessian'})", flush=True)
