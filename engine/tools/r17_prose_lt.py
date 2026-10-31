"""Does the calibration domain matter? One layer, sampled experts: quantize at K2 / K3 with the corpus Hessians (as the
requant does) and with Hessians from prose replies (even-numbered r19 replies of prose_en + prose_da), then measure the
routed-output error (sum w^2 |dy|^2 / sum w^2 |y|^2, as exl3_layer_test.py) on held-out tokens per domain: corpus part 2,
and the odd-numbered replies of prose_en / prose_da / code / math.
    python r17_prose_lt.py <bf16_snap> <corpus_dump> <prose_dump_root> <ids_root> <layer> <every> <out.json>
prose_dump_root/<domain>/L<layer>.{x16,ids,w}: VE_CALIB_DUMP of grun --multi <ids_root>/<domain>.txt (rows in line order)
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.expanduser("~/slipstream/engine/tools"))
import exl3_quant as xq  # noqa: E402
import fmt_compare as fc  # noqa: E402

snap, cdump, proot, iroot, L, every, outf = sys.argv[1:8]
L, every, dev = int(L), int(every), "cuda"
bf = fc.Reader(snap)
P = f"model.language_model.layers.{L}.mlp.experts."
I_, D_ = bf.get(P + "0.gate_proj.weight").shape
n_exp = sum(1 for e in range(1024) if bf.has(f"{P}{e}.gate_proj.weight"))


def load(d):
    X = np.fromfile(f"{d}/L{L}.x16", np.float16).reshape(-1, D_)
    return X, np.fromfile(f"{d}/L{L}.ids", np.int32).reshape(-1, 9)[:, :8], np.fromfile(f"{d}/L{L}.w", np.float32).reshape(-1, 9)[:, :8]


Xc, ic, wc = load(cdump)
sets = {"corpus": (Xc[110000:], ic[110000:], wc[110000:])}
cal_c = torch.from_numpy(Xc[:110000]).to(dev).float()
cal_p = []
for dom in ("prose_en", "prose_da", "code", "math"):
    X, ids, w = load(f"{proot}/{dom}")
    lens = [len(l.split()) for l in open(f"{iroot}/{dom}.txt") if l.strip()]
    assert sum(lens) <= len(X), (dom, sum(lens), len(X))
    print(f"{dom}: {len(X) - sum(lens)} warm-up rows dropped", flush=True)
    X, ids, w = X[-sum(lens):], ids[-sum(lens):], w[-sum(lens):]
    r = np.repeat(np.arange(len(lens)), lens)
    odd = r % 2 == 1
    sets[dom] = (X[odd], ids[odd], w[odd])
    if dom.startswith("prose"):
        cal_p.append(X[~odd])
cal_p = torch.from_numpy(np.concatenate(cal_p)).to(dev).float()
print(f"layer {L}: corpus cal {len(cal_c)}, prose cal {len(cal_p)}, test " + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()), flush=True)


def gram(X):
    H = torch.zeros(X.shape[1], X.shape[1], device=dev)
    for i in range(0, X.shape[0], 16384):
        H += X[i:i + 16384].T @ X[i:i + 16384]
    return H / X.shape[0]


def act(X, W):
    return torch.nn.functional.silu(X @ W["gate"].T) * (X @ W["up"].T)


def gram_act(X, W):
    H = torch.zeros(I_, I_, device=dev)
    for i in range(0, X.shape[0], 16384):
        a = act(X[i:i + 16384], W)
        H += a.T @ a
    return H / X.shape[0]


Hs = {"hc": gram(cal_c), "hp": gram(cal_p)}
Hs["hm"] = (Hs["hc"] + Hs["hp"]) / 2
res = json.load(open(outf)) if os.path.exists(outf) else {}
for e in range(0, n_exp, every):
    if str(e) in res:
        continue
    t0 = time.time()
    W = {m: bf.get(f"{P}{e}.{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
    Hd = {"hc": gram_act(cal_c, W), "hp": gram_act(cal_p, W)}
    Hd["hm"] = (Hd["hc"] + Hd["hp"]) / 2
    tests = {}
    for k, (X, ids, w) in sets.items():
        hit = ids == e
        rows = hit.any(1)
        if rows.sum() == 0:
            continue
        Xt = torch.from_numpy(X[rows]).to(dev).float()
        w2 = torch.from_numpy((w * hit).sum(1)[rows]).to(dev)[:, None] ** 2
        Y = act(Xt, W) @ W["down"].T
        tests[k] = (Xt, w2, Y, float((w2 * Y ** 2).sum()), int(rows.sum()))
    r = {k: {"ref": t[3], "n": t[4]} for k, t in tests.items()}
    for h in ("hc", "hp", "hm"):
        for b in (2, 3):
            Q = {m: xq.quantize(W[m], Hd[h] if m == "down" else Hs[h], seed=L * 1000 + e, bits=b)[1] for m in W}
            for k, (Xt, w2, Y, _, _) in tests.items():
                r[k][f"{h}{b}"] = float((w2 * (act(Xt, Q) @ Q["down"].T - Y) ** 2).sum())
    res[str(e)] = r
    json.dump(res, open(outf, "w"))
    print(f"L{L} e{e} ({time.time() - t0:.0f} s): " + "; ".join(
        f"{k} " + " ".join(f"{h}{b} {r[k][f'{h}{b}'] / r[k]['ref']:.4f}" for b in (2, 3) for h in ("hc", "hp")) for k in r), flush=True)
# summary: per test set and variant, sum err / sum ref over the sampled experts
for k in ("corpus", "prose_en", "prose_da", "code", "math"):
    rr = [v[k] for v in res.values() if k in v]
    ref = sum(x["ref"] for x in rr)
    print(f"SUM L{L} {k:9s} n {sum(x['n'] for x in rr):6d} " + " ".join(
        f"{h}{b} {sum(x[f'{h}{b}'] for x in rr) / ref:.5f}" for b in (2, 3) for h in ("hc", "hp", "hm")), flush=True)
print("PLT_DONE", L, flush=True)
