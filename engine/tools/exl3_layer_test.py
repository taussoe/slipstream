"""Layer test for the exlr8-style requantization of GLM-5.3-Flash's routed experts (research/17, measure A): per expert,
the expert-output error at K4 and K3, with per-expert input rotation (today's quant) and with one input rotation shared
by the layer (shared signs, input scales constant per 128-channel block), against BF16 and NVIDIA's NVFP4.

Calibration as tools/exl3_quant_glm.py (gate / up: the layer's input Hessian over all calibration tokens; down: the
expert's activation Hessian over the same tokens); test tokens are held out (corpus part 2). Metric per expert: on the
test tokens routed to it, sum of w^2 |y_q - y|^2 (w = routing weight) -- absolute, so experts add up to the layer's
routed-output error -- and the same sum of w^2 |y|^2. Results go to <out>/L<layer>.json after every expert (restartable).
Run in an image with torch + exllamav3_ext:
    python exl3_layer_test.py <bf16_snapshot> <nvfp4_snapshot | -> <dump_dir> <out_dir> <layer> [variants] [experts]
nvfp4_snapshot "-": no NVFP4 reference (the full GLM-5.3: tools/glm_full_l3.py dumps; shapes and names from the snapshot)
variants: comma list of k4,k3,k2,k4s,k3s,mix (default k4,k3,k4s,k3s); experts: all | every:<n> | a,b,c
mix: gate, up and down each quantized at K2, K3 and K4 (per-expert input rotation; the down Hessian comes from the BF16
activations, so the matrices are independent), the error of all 27 combinations as m<gate><up><down> (m334: gate / up K3,
down K4) -- per-projection bit allocation (research/17, tools/exl3_proj_alloc.py)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import exl3_quant as xq  # noqa: E402
import fmt_compare as fc  # noqa: E402

dev = "cuda"
PART = 55000
snap, nvsnap, dump, out, L = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
VARIANTS = (sys.argv[6] if len(sys.argv) > 6 else "k4,k3,k4s,k3s").split(",")
SPEC = {"k4": dict(bits=4), "k3": dict(bits=3), "k2": dict(bits=2), "k4s": dict(bits=4, shared=True), "k3s": dict(bits=3, shared=True)}
os.makedirs(out, exist_ok=True)
bf = fc.Reader(snap)
P = f"model.language_model.layers.{L}.mlp.experts."
if not bf.has(P + "0.gate_proj.weight"):   # the full GLM-5.3's names
    P = f"model.layers.{L}.mlp.experts."
I_, D_ = bf.get(P + "0.gate_proj.weight").shape
n_exp = sum(1 for e in range(1024) if bf.has(f"{P}{e}.gate_proj.weight"))

X = torch.from_numpy(np.fromfile(f"{dump}/L{L}.x16", np.float16).reshape(-1, D_)).to(dev).float()
ids = np.fromfile(f"{dump}/L{L}.ids", np.int32).reshape(-1, 9)
w = np.fromfile(f"{dump}/L{L}.w", np.float32).reshape(-1, 9)
n = X.shape[0]
cal = np.arange(n) < 2 * PART
Xc = X[torch.from_numpy(cal).to(dev)]
H = torch.zeros(D_, D_, device=dev)
for i in range(0, Xc.shape[0], 16384):
    H += Xc[i:i + 16384].T @ Xc[i:i + 16384]
H /= Xc.shape[0]
su_layer = (torch.randint(0, 2, (D_,), generator=torch.Generator().manual_seed(L * 1000 + 777)) * 2 - 1).float()
sel = sys.argv[7] if len(sys.argv) > 7 else "all"
experts = list(range(n_exp)) if sel == "all" else \
    list(range(0, n_exp, int(sel.split(":")[1]))) if sel.startswith("every:") else [int(x) for x in sel.split(",")]
cnt_cal = np.bincount(ids[cal][:, :8].ravel(), minlength=n_exp)
print(f"layer {L}: {n} tokens ({cal.sum()} calibration), {len(experts)} experts, variants {VARIANTS}", flush=True)

nv = fc.Reader(nvsnap) if nvsnap != "-" else None
f = f"{out}/L{L}.json"
res = json.load(open(f)) if os.path.exists(f) else {}


def act(Xs, Wd):
    return torch.nn.functional.silu(Xs @ Wd["gate"].T) * (Xs @ Wd["up"].T)


for e in experts:
    key = str(e)
    r = res.get(key, {})
    todo = [v for v in VARIANTS if v not in r]
    if not todo and ("nvfp4" in r or nv is None):
        continue
    t0 = time.time()
    p = f"{P}{e}."
    W = {m: bf.get(f"{p}{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
    hit = (ids[:, :8] == e) & ~cal[:, None]
    rows = hit.any(1)
    ti = torch.from_numpy(np.nonzero(rows)[0]).to(dev)
    tw = torch.from_numpy((w[:, :8] * hit).sum(1)[rows]).to(dev)
    r.update(cal_tokens=int(cnt_cal[e]), test_tokens=int(len(ti)))
    if len(ti) == 0:
        res[key] = r
        continue
    Xt = X[ti]
    Y = act(Xt, W) @ W["down"].T
    w2 = (tw ** 2)[:, None]
    r["ref"] = float((w2 * Y ** 2).sum())

    def err(Q):
        return float((w2 * (act(Xt, Q) @ Q["down"].T - Y) ** 2).sum())
    if "nvfp4" not in r and nv is not None:
        r["nvfp4"] = err({m: fc.nvidia_nvfp4(nv, f"{p}{m}_proj") for m in W})
    Hd = torch.zeros(I_, I_, device=dev)
    for i in range(0, Xc.shape[0], 16384):
        a = act(Xc[i:i + 16384], W)
        Hd += a.T @ a
    Hd /= Xc.shape[0]
    seed = L * 1000 + e
    if "mix" in todo:
        Qb = {(m, b): xq.quantize(W[m], Hd if m == "down" else H, seed=seed, bits=b)[1] for m in ("gate", "up", "down")
              for b in (2, 3, 4)}
        for g in (2, 3, 4):
            for u in (2, 3, 4):
                for d in (2, 3, 4):
                    r[f"m{g}{u}{d}"] = err({"gate": Qb["gate", g], "up": Qb["up", u], "down": Qb["down", d]})
        r["mix"] = 1
        del Qb
    for v in todo:
        if v == "mix":
            continue
        sp = SPEC[v]
        Q = {}
        for m in ("gate", "up", "down"):
            kw = dict(bits=sp["bits"])
            if sp.get("shared") and m != "down":
                kw.update(su=su_layer, block_in=True)
            Q[m] = xq.quantize(W[m], Hd if m == "down" else H, seed=seed, **kw)[1]
        r[v] = err(Q)
    res[key] = r
    json.dump(res, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    print(f"L{L} e{e}: {r['cal_tokens']} cal / {r['test_tokens']} test tokens, rel " +
          ", ".join(f"{k} {r[k] / r['ref']:.5f}" for k in ["nvfp4"] + VARIANTS + ["m334", "m443"] if k in r and k != "mix") + f" ({time.time() - t0:.0f} s)",
          flush=True)
print("LAYER_DONE", L, flush=True)
