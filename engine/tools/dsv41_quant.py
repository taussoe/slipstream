"""Our EXL3 quantization of DeepSeek-V4.1-Flash's routed experts (research/21; research/17 A's method for GLM-5.3-Flash,
tools/exl3_quant_mix.py): mcg codebook, gate / up with the layer's input Hessian and one input rotation per layer, down
with each expert's own activation Hessian; the shared expert stays MXFP8 (convert_dsv41.py --part dense).

Source: the original checkpoint's MXFP4 experts (w1 = gate, w3 = up, w2 = down: e2m1 pairs, low nibble first, UE8M0
per 32), dequantized exactly to fp32 on the GPU. Calibration: tools/dsrun with VE_CALIB_DUMP (the MoE input rows of
every layer, f16 [n][5120]) over tools/dsv41_calib_ids.py's sequences; the first <calib>.json "cal" sequences make the
Hessians, the rest (held out) the error per expert. Routing (top-6 of sqrt(softplus) + bias, weights normalised x 1.5)
is recomputed here from the gate.

Activation as the model: h = silu(min(w1 x, 10)) * clamp(w3 x, -10, 10); y = w2 h.

Widths K2 / K3 / K4 per expert (gate = up, down its own: the engine's exl3::Mat), allocated over all layers to a mean
STORAGE width (all 15360 experts are resident: the Sparks' memory is the limit, not decode traffic as for GLM). As
exl3_quant_mix.py every matrix is quantized once with its error measured alone (gate / up K3, down K4) and the errors at
the other widths are predicted from fixed ratios -- measured here on a sample of experts ("ratios"), not GLM's.

    python dsv41_quant.py p1 <shards> <dump> <calib.json> <out> <layers: 0,1 | a-b>          gate / up K3, down K4
    python dsv41_quant.py ratios <shards> <dump> <calib.json> <out> <layers> [n_experts=16]  the other widths' errors
    python dsv41_quant.py usage <shards> <dump> <calib.json> <out> <layers>                  routing share per domain
    python dsv41_quant.py alloc <out> <bpw,bpw,..> [--fixed]                                 widths + <out>/todo.json
    python dsv41_quant.py p2 <shards> <dump> <calib.json> <out> <layers>                     the matrices that move
    python dsv41_quant.py slice <out> <bpw> <dest> <layers> [tp=2]                           <dest>_r<k>/layer_<L>
p1: <out>/p1/layer_<L>.safetensors (layers.L.ffn.experts.E.w{1,3,2}.{trellis,suh,svh,mcg}) and layer_<L>.json (per
expert: calibration tokens, held-out tokens, reference energy, each matrix's error alone: "gate3", "up3", "down4"). p2:
the same with the width in the name (w1.k2.trellis) and its errors; ratios: <out>/ratios/layer_<L>.json (errors only).
slice: per rank this rank's half of every expert (inter split as convert_dsv41.py does), so each Spark slices its own
layers and sends the other rank's half (half the bytes of the whole tree); convert_dsv41.py --part experts reads a
directory of them (it sees the halves by their shape).
Restartable per layer. Run in the pytorch image with exllamav3_ext (dsv41_quant_run.sh).
"""
import glob
import json
import math
import os
import struct
import sys
import time

import numpy as np

D, I, NE, TOPK, LIMIT, ROUTE_SCALE = 5120, 2304, 384, 6, 10.0, 1.5
P1_BITS = {"gu": 3, "d": 4}   # down carries ~90 % of an expert's error (smoke test, layer 0): as GLM's p1
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
SRC = {"gate": "w1", "up": "w3", "down": "w2"}
# GLM's ratios (exl3_quant_mix.py: error at width b / error at K4), used when no "ratios" run exists
GLM_RATIO = {k: {4: 1.0, 3: 3.9, 2: 1.0 + inc * 2.9} for k, inc in (("gate", 5.3), ("up", 5.3), ("down", 5.05))}
BIG = 100.0   # energy per held-out token over the layer median: a massive-activation expert (choose)
CONFIGS = [(g, d) for g in (2, 3, 4) for d in (2, 3, 4)]   # (gate / up width, down width)


class Shards:
    """safetensors tensors by name over a directory of shards (headers only; reads one tensor at a time)"""

    def __init__(self, d):
        self.index = {}
        for f in sorted(glob.glob(f"{d}/*.safetensors")):
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            for name, t in hdr.items():
                if name != "__metadata__":
                    b, e = t["data_offsets"]
                    self.index[name] = (f, 8 + n + b, e - b, t["dtype"], t["shape"])

    def raw(self, name):
        f, off, nb, dt, shape = self.index[name]
        with open(f, "rb") as h:
            h.seek(off)
            return np.frombuffer(h.read(nb), np.uint8), dt, shape


def parse_layers(ls):
    if "-" in ls:
        a, b = map(int, ls.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in ls.split(",")]


def quant_layers(ph, src, dump, calib, out, layers, n_ratio=16):
    """p1: every expert at P1_BITS; p2: <out>/todo.json's (expert, part, width) items; ratios: the first n_ratio experts
    at the widths p1 did not use (errors only)"""
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exl3_quant as xq
    dev = "cuda"
    sh = Shards(src)
    meta = json.load(open(calib))
    n_cal = sum(s["tokens"] for s in meta["seqs"][:meta["cal"]])
    n_all = sum(s["tokens"] for s in meta["seqs"])
    lut = torch.tensor(FP4, device=dev)
    os.makedirs(f"{out}/{ph}", exist_ok=True)
    todo_all = json.load(open(f"{out}/todo.json")) if ph == "p2" else None

    def t_of(name, dtype):
        u, dt, shape = sh.raw(name)
        return torch.from_numpy(u.copy()).to(dev).view(dtype).reshape(shape)

    def fp4_weight(name):   # [N, K] fp32 from e2m1 pairs [N, K/2] + UE8M0 [N, K/32]
        q = t_of(name + ".weight", torch.uint8)
        s = t_of(name + ".scale", torch.uint8)
        v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(-2)
        return v * torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)

    for L in layers:
        fo = f"{out}/{ph}/layer_{L}.{'json' if ph == 'ratios' else 'safetensors'}"
        if os.path.exists(fo):
            print(f"layer {L} {ph}: done before", flush=True)
            continue
        if os.path.exists(fo + ".claim"):   # another machine quantizes it (its output is copied here)
            print(f"layer {L} {ph}: claimed elsewhere", flush=True)
            continue
        if ph == "p1":
            n_run = int(os.environ.get("DSQ_EXPERTS", NE))   # DSQ_EXPERTS: a smoke test on the first few
            todo = [(e, "gu", P1_BITS["gu"]) for e in range(n_run)] + [(e, "d", P1_BITS["d"]) for e in range(n_run)]
        elif ph == "p2":
            todo = [tuple(x) for x in todo_all.get(str(L), [])]
            if not todo:
                save_file({}, fo)
                continue
        else:
            todo = [(e, p, b) for p in ("gu", "d") for b in (2, 3, 4) if b != P1_BITS[p] for e in range(n_ratio)]
        t0 = time.time()
        X = torch.from_numpy(np.fromfile(f"{dump}/L{L}.x16", np.float16).reshape(-1, D)).to(dev).float()
        assert X.shape[0] == n_all, f"layer {L}: {X.shape[0]} dump rows, calibration has {n_all}"
        Xc = X[:n_cal]
        H = torch.zeros(D, D, device=dev)
        for i in range(0, n_cal, 16384):
            H += Xc[i:i + 16384].T @ Xc[i:i + 16384]
        H /= n_cal
        # routing of every row (as the model: the bias picks, the raw scores weigh)
        G = t_of(f"layers.{L}.ffn.gate.weight", torch.bfloat16).float()
        bias = t_of(f"layers.{L}.ffn.gate.bias", torch.float32)
        ids = torch.empty(X.shape[0], TOPK, dtype=torch.long, device=dev)
        wts = torch.empty(X.shape[0], TOPK, device=dev)
        for i in range(0, X.shape[0], 16384):
            sc = torch.nn.functional.softplus(X[i:i + 16384] @ G.T).sqrt()
            e = (sc + bias).topk(TOPK, dim=-1)[1]
            w = sc.gather(1, e)
            ids[i:i + 16384], wts[i:i + 16384] = e, w / (w.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        ids_c, ids_t = ids[:n_cal], ids[n_cal:]
        cnt_cal = torch.bincount(ids_c.flatten(), minlength=NE).cpu().numpy()
        su_layer = (torch.randint(0, 2, (D,), generator=torch.Generator().manual_seed(L * 1000 + 777)) * 2 - 1).float()

        Wc = {}

        def weights(e):
            if e not in Wc:
                if len(Wc) > 24:
                    Wc.pop(next(iter(Wc)))
                p = f"layers.{L}.ffn.experts.{e}."
                Wc[e] = {m: fp4_weight(p + s) for m, s in SRC.items()}
            return Wc[e]

        def act(Xs, W):
            return (torch.nn.functional.silu((Xs @ W["gate"].T).clamp(max=LIMIT)) *
                    (Xs @ W["up"].T).clamp(-LIMIT, LIMIT))

        def act_hessian(W):
            Hd = torch.zeros(I, I, device=dev)
            for i in range(0, n_cal, 16384):
                a = act(Xc[i:i + 16384], W)
                Hd += a.T @ a
            return Hd / n_cal

        tensors, stats, Q = {}, {}, {}
        tag = "" if ph == "p1" else "k{}."   # p2 / ratios: the width in the tensor names
        batch = 8
        for part, b in sorted({(p, b) for _, p, b in todo}):
            exs = sorted(e for e, p, bb in todo if p == part and bb == b)
            for c0 in range(0, len(exs), batch):
                chunk = exs[c0:c0 + batch]
                if part == "gu":
                    Ws = [weights(e)[m] for e in chunk for m in ("gate", "up")]
                    res = xq.quantize_many(Ws, H, [L * 1000 + e for e in chunk for _ in (0, 1)], bits=b,
                                           sus=[su_layer] * len(Ws), block_in=True)
                    mats = [(e, m) for e in chunk for m in ("gate", "up")]
                else:
                    Ws = [weights(e)["down"] for e in chunk]
                    res = xq.quantize_many(Ws, [act_hessian(weights(e)) for e in chunk], [L * 1000 + e for e in chunk],
                                           bits=b)
                    mats = [(e, "down") for e in chunk]
                for (e, m), (tens, Wh) in zip(mats, res):
                    if ph != "ratios":
                        for k, v in tens.items():
                            tensors[f"layers.{L}.ffn.experts.{e}.{SRC[m]}.{tag.format(b)}{k}"] = v.contiguous()
                    Q[e, m] = Wh
                # each matrix's error alone (the others exact) on the held-out rows routed to the expert
                for e in chunk:
                    ms = ("gate", "up") if part == "gu" else ("down",)
                    hit = ids_t == e
                    rows = hit.any(1)
                    s = stats.setdefault(str(e), {"cal_tokens": int(cnt_cal[e])})
                    if not bool(rows.any()):
                        s.update(ref=0.0, test_tokens=0, **{f"{m}{b}": 0.0 for m in ms})
                        for m in ms:
                            Q.pop((e, m))
                        continue
                    tw = (wts[n_cal:] * hit).sum(1)[rows]
                    Xt, W = X[n_cal:][rows], weights(e)
                    Y = act(Xt, W) @ W["down"].T
                    w2 = (tw ** 2)[:, None]
                    s["ref"] = float((w2 * Y ** 2).sum())
                    s["test_tokens"] = int(rows.sum())
                    for m in ms:
                        Wq = dict(W)
                        Wq[m] = Q.pop((e, m))
                        s[f"{m}{b}"] = float((w2 * (act(Xt, Wq) @ Wq["down"].T - Y) ** 2).sum())
                print(f"layer {L} {ph}: {part} K{b} experts {chunk[0]}..{chunk[-1]}, {time.time() - t0:.0f} s", flush=True)
        if ph == "ratios":
            json.dump(stats, open(fo, "w"))
        else:
            json.dump(stats, open(f"{out}/{ph}/layer_{L}.json", "w"))
            save_file(tensors, fo + ".tmp")
            os.replace(fo + ".tmp", fo)
        print(f"layer {L} {ph}: {len(tensors)} tensors in {time.time() - t0:.0f} s", flush=True)
    print(f"ALL_DONE {ph} {','.join(map(str, layers))}", flush=True)


def cmd_usage(src, dump, calib, out, layers):
    """routing share per expert, the mean over the calibration domains (dsv41_calib_ids.py's sources: corpus 0 + 2 as one
    domain, the code / math / Danish / English chats), each domain's routing mass normalised: the held-out tokens are
    corpus only, so an expert that serves prose would otherwise look free to starve (GLM 2026-10-13: prose lost 4x the
    KL of code). <out>/usage/layer_<L>.json"""
    import torch
    dev = "cuda"
    sh = Shards(src)
    meta = json.load(open(calib))
    dom, r0 = {}, 0
    for s in meta["seqs"]:
        dom.setdefault("corpus" if s["src"].startswith("corpus") else s["src"], []).append((r0, r0 + s["tokens"]))
        r0 += s["tokens"]
    os.makedirs(f"{out}/usage", exist_ok=True)

    def t_of(name, dtype):
        u, dt, shape = sh.raw(name)
        return torch.from_numpy(u.copy()).to(dev).view(dtype).reshape(shape)

    for L in layers:
        X = torch.from_numpy(np.fromfile(f"{dump}/L{L}.x16", np.float16).reshape(-1, D)).to(dev).float()
        assert X.shape[0] == r0
        G = t_of(f"layers.{L}.ffn.gate.weight", torch.bfloat16).float()
        bias = t_of(f"layers.{L}.ffn.gate.bias", torch.float32)
        u = []
        for d, rngs in dom.items():
            m = torch.zeros(NE, device=dev)
            for a, b in rngs:
                for i in range(a, b, 16384):
                    sc = torch.nn.functional.softplus(X[i:min(b, i + 16384)] @ G.T).sqrt()
                    e = (sc + bias).topk(TOPK, dim=-1)[1]
                    w = sc.gather(1, e)
                    m.index_add_(0, e.flatten(), (w / (w.sum(-1, keepdim=True) + 1e-20)).flatten())
            u.append(m / m.sum())
        json.dump({"domains": list(dom), "usage": torch.stack(u).mean(0).tolist(),
                   "per_domain": [x.tolist() for x in u]}, open(f"{out}/usage/layer_{L}.json", "w"))
        print(f"layer {L} usage: {len(dom)} domains", flush=True)
    print(f"ALL_DONE usage {','.join(map(str, layers))}", flush=True)


def load_stats(out, ph):
    d = f"{out}/{ph}"
    return {int(f[6:-5]): json.load(open(f"{d}/{f}")) for f in sorted(os.listdir(d)) if f.endswith(".json")} \
        if os.path.isdir(d) else {}


def ratio_table(out):
    """error at width b / error at K4 per matrix kind: the geometric mean over the sampled experts of the "ratios" runs
    (each against the same expert's p1 error), else GLM's"""
    p1, rs = load_stats(out, "p1"), load_stats(out, "ratios")
    logs = {k: {b: [] for b in (2, 3)} for k in SRC}
    for L, ex in rs.items():
        for e, s in ex.items():
            if not s.get("ref") or str(e) not in p1.get(L, {}):
                continue
            a = {**p1[L][e], **s}
            for k in SRC:
                e4 = a[f"{k}4"]
                if e4 <= 0:
                    continue
                for b in (2, 3):
                    logs[k][b].append(math.log(a[f"{k}{b}"] / e4))
    if not logs["down"][2]:
        print("ratios: none measured, GLM's")
        return GLM_RATIO
    T = {k: {4: 1.0, **{b: math.exp(np.mean(v)) for b, v in logs[k].items()}} for k in SRC}
    for k in SRC:
        sd = {b: np.std(v) for b, v in logs[k].items()}
        print(f"ratios {k}: K3/K4 {T[k][3]:.2f} (log sd {sd[3]:.2f}), K2/K4 {T[k][2]:.2f} (log sd {sd[2]:.2f}); "
              f"{len(logs[k][2])} experts; GLM {GLM_RATIO[k][3]:.2f} / {GLM_RATIO[k][2]:.2f}")
    return T


def measured(s, kind):
    for b in (3, 4, 2):
        if f"{kind}{b}" in s:
            return s[f"{kind}{b}"], b
    raise KeyError(kind)


def choose(data, T, lam, usage=None):
    """per layer / expert the widths minimizing error + lam * storage bpw (every expert stores the same bytes). The error
    of an expert is relative to its own output energy (on its held-out tokens), weighted by its routing share (usage:
    the domains' mean, cmd_usage; else the calibration corpus' routing), so each layer's error is a routing-weighted
    relative output error and layers weigh alike. Not GLM's absolute error over the layer's sum: a few experts here
    put out up to 10^6 x the median energy per token (massive activations on rare tokens) and took all the bits while
    the rest went K2. An expert without held-out tokens (error unknown) gets (3, 3), with usage (4, 4) if serving routes
    to it at least half the mean share. Experts above BIG x the layer's median energy per token stay K4"""
    pick, err, bits, n = {}, 0.0, 0.0, 0
    for L, ex in data.items():
        ept = [s["ref"] / s["test_tokens"] for s in ex.values() if s["ref"]]
        big = float(np.median(ept)) * BIG if ept else float("inf")
        if usage is not None:
            u = usage[L]
        else:
            tot = sum(s["cal_tokens"] for s in ex.values()) or 1
            u = [ex[str(e)]["cal_tokens"] / tot for e in range(len(ex))]
        pick[L] = {}
        for e, s in ex.items():
            if not s["ref"]:
                g = d = 4 if usage is not None and u[int(e)] >= 0.5 / NE else 3
                er = 0.0
            elif s["ref"] / s["test_tokens"] > big:   # a massive-activation expert: K4 whatever it costs
                g = d = 4
                er = sum(measured(s, k)[0] / T[k][measured(s, k)[1]] for k in SRC) * u[int(e)] / s["ref"]
            else:
                rel = {k: measured(s, k)[0] / T[k][measured(s, k)[1]] * u[int(e)] / s["ref"] for k in SRC}   # at K4
                best = None
                for g, d in CONFIGS:
                    er = rel["gate"] * T["gate"][g] + rel["up"] * T["up"][g] + rel["down"] * T["down"][d]
                    c = er + lam * (2 * g + d) / 3
                    if best is None or c < best[0]:
                        best = (c, g, d, er)
                _, g, d, er = best
            pick[L][e] = (g, d)
            err += er
            bits += (2 * g + d) / 3
            n += 1
    return pick, err / len(data), bits / n


def cmd_alloc(out, targets, fixed=False):
    data = load_stats(out, "p1")
    T = ratio_table(out)
    us = load_stats(out, "usage")
    usage = {L: us[L]["usage"] for L in data} if us else None
    if usage is None:
        print("no usage: weighted by the held-out corpus' routing")
    print(f"{len(data)} layers, {sum(len(x) for x in data.values())} experts")
    for name, gd in (("all K4", (4, 4)), ("p1 gu3/d4", (3, 4)), ("all K3", (3, 3)), ("all K2", (2, 2))):
        e = np.mean([sum(sum(measured(s, k)[0] / T[k][measured(s, k)[1]] * T[k][gd[k == "down"]]
                             for k in SRC) * u[int(i)] / s["ref"] for i, s in ex.items() if s["ref"])
                     for L, ex in data.items()
                     for u in [usage[L] if usage is not None else
                               [ex[str(j)]["cal_tokens"] / (sum(x["cal_tokens"] for x in ex.values()) or 1)
                                for j in range(len(ex))]]])
        print(f"{name}: mean routing-weighted relative error {e:.5f} (predicted)")
    todo = {}
    for t in targets:
        if fixed:   # the lambda of an earlier run over fewer layers: its picks stand, new layers join (p2 can start early)
            hi = json.load(open(f"{out}/lam_{t}.json"))["lam"]
        else:
            lo, hi = 1e-7, 10.0
            for _ in range(60):
                mid = (lo * hi) ** 0.5
                _, _, bpw = choose(data, T, mid, usage)
                lo, hi = (mid, hi) if bpw > t else (lo, mid)
            json.dump({"lam": hi, "layers": sorted(data)}, open(f"{out}/lam_{t}.json", "w"))
        pick, err, bpw = choose(data, T, hi, usage)
        n = {c: 0 for c in CONFIGS}
        for ex in pick.values():
            for gd in ex.values():
                n[tuple(gd)] += 1
        tot = sum(n.values())
        print(f"target {t}: storage {bpw:.4f} bpw, mean routing-weighted relative error {err:.5f}; experts " +
              ", ".join(f"gu{g}/d{d} {n[g, d] / tot * 100:.1f}%" for g, d in CONFIGS if n[g, d]))
        json.dump({str(L): ex for L, ex in pick.items()}, open(f"{out}/alloc_{t}.json", "w"))
        for L, ex in pick.items():
            s = todo.setdefault(str(L), set())
            for e, (g, d) in ex.items():
                if g != P1_BITS["gu"]:
                    s.add((int(e), "gu", g))
                if d != P1_BITS["d"]:
                    s.add((int(e), "d", d))
    json.dump({L: sorted(s) for L, s in todo.items()}, open(f"{out}/todo.json", "w"))
    print(f"todo: {sum(len(s) for s in todo.values())} expert parts to requantize")


def cmd_slice(out, t, dest, layers, tp=2):
    """this layer's routed experts at the target's widths, per rank its inter half (gate / up: tile columns, down: tile
    rows; suh / svh with them), as convert_dsv41.py --part experts slices"""
    import torch
    from safetensors.torch import load_file, save_file
    alloc = json.load(open(f"{out}/alloc_{t}.json"))
    Ir = I // tp
    for k in range(tp):
        os.makedirs(f"{dest}_r{k}", exist_ok=True)
    for L in layers:
        if all(os.path.exists(f"{dest}_r{k}/layer_{L}.safetensors") for k in range(tp)):
            print(f"layer {L}: sliced before", flush=True)
            continue
        t0 = time.time()
        p1 = load_file(f"{out}/p1/layer_{L}.safetensors")
        p2 = load_file(f"{out}/p2/layer_{L}.safetensors") if os.path.exists(f"{out}/p2/layer_{L}.safetensors") else {}
        parts = [{} for _ in range(tp)]
        for e, (g, d) in alloc[str(L)].items():
            for m, b in (("gate", g), ("up", g), ("down", d)):
                base = f"layers.{L}.ffn.experts.{e}.{SRC[m]}."
                src = p1 if b == P1_BITS["gu" if m != "down" else "d"] else p2
                kb = "" if src is p1 else f"k{b}."
                tr, su, sv = src[base + kb + "trellis"], src[base + kb + "suh"], src[base + kb + "svh"]
                assert tr.shape[-1] == 16 * b, (base, tr.shape, b)
                for r in range(tp):
                    if m == "down":   # K (inter) split
                        x = {"trellis": tr[r * Ir // 16:(r + 1) * Ir // 16], "suh": su[r * Ir:(r + 1) * Ir], "svh": sv}
                    else:             # N (inter) split
                        x = {"trellis": tr[:, r * Ir // 16:(r + 1) * Ir // 16], "suh": su, "svh": sv[r * Ir:(r + 1) * Ir]}
                    for kk, v in x.items():
                        parts[r][base + kk] = v.contiguous()
                    parts[r][base + "mcg"] = src[base + kb + "mcg"]
        for r in range(tp):
            f = f"{dest}_r{r}/layer_{L}.safetensors"
            save_file(parts[r], f + ".tmp")
            os.replace(f + ".tmp", f)
        del p1, p2, parts
        print(f"layer {L}: sliced in {time.time() - t0:.0f} s", flush=True)
    json.dump({"bpw": t, "tp": tp}, open(f"{dest}_r0/mix.json", "w"))
    print(f"ALL_DONE slice {','.join(map(str, layers))}", flush=True)


def main():
    c = sys.argv[1]
    if c == "usage":
        cmd_usage(*sys.argv[2:6], parse_layers(sys.argv[6]))
    elif c in ("p1", "p2", "ratios"):
        src, dump, calib, out, ls = sys.argv[2:7]
        quant_layers(c, src, dump, calib, out, parse_layers(ls), *(int(x) for x in sys.argv[7:8]))
    elif c == "alloc":
        cmd_alloc(sys.argv[2], [float(x) for x in sys.argv[3].split(",")], "--fixed" in sys.argv[4:])
    elif c == "slice":
        cmd_slice(sys.argv[2], sys.argv[3], sys.argv[4], parse_layers(sys.argv[5]),
                  *(int(x) for x in sys.argv[6:7]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
