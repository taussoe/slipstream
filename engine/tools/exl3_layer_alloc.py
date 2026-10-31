"""Analysis of tools/exl3_layer_test.py results: how many experts can go to K3 at a given quality.

Per layer the routed-output error adds up over experts (each expert's sum of w^2 |y_q - y|^2 on its test tokens). An
allocation puts each expert in K4 or K3; experts are promoted to K4 greedily by error saved per byte of decode traffic
(an expert's weights are read in proportion to how often it is routed: its calibration token count), or per stored
byte (uniform). Quality is mapped to KL with two measured points of the whole model (bench/results/2026-10-06):
every expert in our K4: KL 0.0529, every expert in NVIDIA's NVFP4: KL 0.0661 -- KL taken as linear in the summed
relative layer error (an assumption; the full quant's KL decides).
    python exl3_layer_alloc.py <results_dir> [layers]
"""
import json
import sys

import numpy as np

R = sys.argv[1]
LAYERS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3,20,40").split(",")]
KL_K4, KL_NV, KL_TF = 0.0529, 0.0661, 0.067

per = {}
for L in LAYERS:
    d = json.load(open(f"{R}/L{L}.json"))
    rows = [(int(k), r) for k, r in d.items() if all(v in r for v in ("k4", "k3", "nvfp4", "ref"))]
    e = np.array([k for k, _ in rows])
    ref = np.array([r["ref"] for _, r in rows])
    x4 = np.array([r["k4"] for _, r in rows]); x3 = np.array([r["k3"] for _, r in rows]); nv = np.array([r["nvfp4"] for _, r in rows])
    traffic = np.array([r["cal_tokens"] for _, r in rows], float)
    shared = {v: np.array([r.get(v, np.nan) for _, r in rows]) for v in ("k4s", "k3s")}
    per[L] = dict(e=e, ref=ref.sum(), x4=x4, x3=x3, nv=nv, tr=traffic / traffic.sum(), shared=shared)
    print(f"layer {L}: {len(e)} experts; layer rel error  K4 {x4.sum() / ref.sum():.5f}  K3 {x3.sum() / ref.sum():.5f}  "
          f"NVFP4 {nv.sum() / ref.sum():.5f}  (K3/K4 {x3.sum() / x4.sum():.2f}x, NVFP4/K4 {nv.sum() / x4.sum():.2f}x)")
    for v, base in (("k4s", x4), ("k3s", x3)):
        m = ~np.isnan(shared[v])
        if m.any():
            print(f"   shared rotation {v}: {shared[v][m].sum() / base[m].sum():.4f}x the per-expert rotation ({m.sum()} experts)")


def curve(weight):
    """K4 share (of experts) -> mean over layers of relative error, per-layer greedy promotion by saved error / weight"""
    fr = np.linspace(0, 1, 101)
    out = []
    for f in fr:
        tot, byt_store, byt_traffic = 0.0, 0.0, 0.0
        for L, p in per.items():
            gain = (p["x3"] - p["x4"]) / (p["tr"] if weight == "traffic" else np.full(len(p["tr"]), 1.0 / len(p["tr"])))
            order = np.argsort(-gain)
            k4 = np.zeros(len(gain), bool)
            k4[order[:int(round(f * len(gain)))]] = True
            tot += (np.where(k4, p["x4"], p["x3"]).sum() / p["ref"])
            byt_store += np.mean(np.where(k4, 4, 3))
            byt_traffic += (np.where(k4, 4, 3) * p["tr"]).sum()
        n = len(per)
        out.append((f, tot / n, byt_store / n, byt_traffic / n))
    return out


E4 = np.mean([p["x4"].sum() / p["ref"] for p in per.values()])
ENV = np.mean([p["nv"].sum() / p["ref"] for p in per.values()])
b = (KL_NV - KL_K4) / (ENV - E4)
kl = lambda E: KL_K4 + b * (E - E4)
for weight in ("traffic", "stored"):
    print(f"\npromotion to K4 by saved error per {weight} byte:")
    print("| K4 experts | stored bpw | traffic bpw | rel error | KL (est.) |")
    print("|---|---|---|---|---|")
    c = curve(weight)
    for f, E, bs, bt in c:
        if round(f * 100) % 10 == 0 or abs(kl(E) - KL_TF) < 0.0007:
            print(f"| {f:.0%} | {bs:.2f} | {bt:.2f} | {E:.5f} | {kl(E):.4f} |")
    ok = [x for x in c if kl(x[1]) <= KL_TF]
    if ok:
        f, E, bs, bt = ok[0]
        print(f"-> fewest K4 experts at KL <= TF's {KL_TF}: {f:.0%} (stored {bs:.2f} bpw, traffic {bt:.2f} bpw, KL {kl(E):.4f})")
    ok = [x for x in c if kl(x[1]) <= KL_K4 + 0.5 * (KL_TF - KL_K4)]
    if ok:
        f, E, bs, bt = ok[0]
        print(f"-> halfway (KL {KL_K4 + 0.5 * (KL_TF - KL_K4):.4f}): {f:.0%} K4 (traffic {bt:.2f} bpw)")
