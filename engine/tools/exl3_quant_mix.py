"""Mixed-width EXL3 quantization of GLM-5.3-Flash's routed experts (research/17 A, after the per-projection test):
K2 / K3 / K4 per expert, gate and up of an expert alike (one width per gate/up pair in the engine), down its own width,
allocated over all MoE layers by error per decode-traffic byte. The shared expert stays K4. Gate / up use one input
rotation per layer (shared signs, input scales constant per 128-channel block: measured lossless, lets the engine share
the transform later). Calibration as tools/exl3_layer_test.py: gate / up the layer's input Hessian over corpus parts 0-1
(110k tokens), down the expert's activation Hessian over the same tokens; part 2 (55k tokens) is held out for errors.

The research/17 mix test (tools/exl3_proj_alloc.py data) showed that the matrices' errors add up (27 combinations fit
an additive model to 2-6 %) and that each matrix's error at K2 / K4 is a near-fixed multiple of its K3 error
(CV 1-6 %). So every matrix is quantized once with its error measured alone (the other two in BF16) -- gate / up at K3,
down at K4 (where nearly all downs end up: down carries ~3/4 of an expert's error) -- the widths are allocated from the
predicted errors at the other widths, and only the matrices that move are quantized again.

    python exl3_quant_mix.py p1 <bf16_snapshot> <dump_dir> <out> <layers: 3,4 | all>      first widths + errors (restartable)
    python exl3_quant_mix.py usage <out> <r19_dir> <r19_prompts.json>                     serving usage profile
    python exl3_quant_mix.py alloc <out> <bpw,bpw,..> [suffix]                             widths per target bpw
    python exl3_quant_mix.py p2 <bf16_snapshot> <dump_dir> <out> <layers>                 the matrices that move
    python exl3_quant_mix.py p3 <bf16_snapshot> <dump_dir> <out> <layers>                 those of alloc .. _u not in p2
    python exl3_quant_mix.py guard <out> <bpw> <layers> <name>                             alloc_<name>.json: alloc_<bpw> with
                                                                                           the layers at phase 1's widths
    python exl3_quant_mix.py assemble <out> <bpw | name> <dest>                            one checkpoint per target
dest/layer_<L>.safetensors has exllamav3 tensor names (routed experts and shared_experts); build the engine overlay with
    python exl3_overlay.py <dest> <nvfp4_snapshot> <overlay>_r<k> --tp 2 --rank <k> --shared-src <dest>
"""
import json
import os
import sys
import time

import numpy as np

PART = 55000
P = "model.language_model.layers."
# error at width b relative to the measured K3 error, per matrix kind (research/17 mix test, layers 3 / 20 / 40):
# K3 / K4 = 3.9; (K2 - K4) / (K3 - K4) = 5.3 for gate / up, 5.05 for down
R34 = 3.9
K2INC = {"gate": 5.3, "up": 5.3, "down": 5.05}
P1_BITS = {"gu": 3, "d": 4}   # phase 1 widths (layers quantized before 2026-10-11 23:40 have down at K3: read from stats)


def ratio(kind, b):   # error at width b / error at K4
    return {4: 1.0, 3: R34, 2: 1.0 + K2INC[kind] * (R34 - 1.0)}[b]


def measured(s, kind):
    """(error, width) of a matrix as phase 1 measured it"""
    for b in (3, 4, 2):
        if f"{kind}{b}" in s:
            return s[f"{kind}{b}"], b
    raise KeyError(kind)


def rel_err(s, kind, b):
    e, bm = measured(s, kind)
    return e / ratio(kind, bm) * ratio(kind, b)


def quant_layer(snap, dump, out, L, phase, todo=None, batch=8):
    """phase "p1": every routed expert at K3 (+ the shared expert at K4); "p2": the (expert, part, width) items in todo
    (part "gu" = gate and up, "d" = down)"""
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exl3_quant as xq
    import fmt_compare as fc
    dev = "cuda"
    t0 = time.time()
    X = torch.from_numpy(np.fromfile(f"{dump}/L{L}.x16", np.float16).reshape(-1, 4096)).to(dev).float()
    ids = np.fromfile(f"{dump}/L{L}.ids", np.int32).reshape(-1, 9)
    w = np.fromfile(f"{dump}/L{L}.w", np.float32).reshape(-1, 9)
    n = X.shape[0]
    cal = np.arange(n) < 2 * PART
    Xc = X[:2 * PART]
    H = torch.zeros(4096, 4096, device=dev)
    for i in range(0, Xc.shape[0], 16384):
        H += Xc[i:i + 16384].T @ Xc[i:i + 16384]
    H /= Xc.shape[0]
    su_layer = (torch.randint(0, 2, (4096,), generator=torch.Generator().manual_seed(L * 1000 + 777)) * 2 - 1).float()
    bf = fc.Reader(snap)
    n_exp = sum(1 for e in range(1024) if bf.has(f"{P}{L}.mlp.experts.{e}.gate_proj.weight"))
    cnt_cal = np.bincount(ids[cal][:, :8].ravel(), minlength=n_exp)

    def act(Xs, Wd):
        return torch.nn.functional.silu(Xs @ Wd["gate"].T) * (Xs @ Wd["up"].T)

    def act_hessian(Wd):
        Hd = torch.zeros(Wd["down"].shape[1], Wd["down"].shape[1], device=dev)
        for i in range(0, Xc.shape[0], 16384):
            a = act(Xc[i:i + 16384], Wd)
            Hd += a.T @ a
        return Hd / Xc.shape[0]

    tensors, stats = {}, {}
    if phase == "p1":
        work = [(e, "gu", P1_BITS["gu"]) for e in range(n_exp)] + [(e, "d", P1_BITS["d"]) for e in range(n_exp)]
    else:
        work = todo
    # group by (part, width): gate / up batches of `batch` experts (2 batch matrices), down batches of `batch`
    groups = {}
    for e, part, b in work:
        groups.setdefault((part, b), []).append(e)
    Wcache = {}

    def weights(e):
        if e not in Wcache:
            if len(Wcache) > 3 * batch:
                Wcache.pop(next(iter(Wcache)))
            p = f"{P}{L}.mlp.experts.{e}." if e >= 0 else f"{P}{L}.mlp.shared_experts."
            Wcache[e] = {m: bf.get(f"{p}{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
        return Wcache[e]

    Q = {}   # (e, m) -> W_hat for the error measurement
    for (part, b), es in sorted(groups.items()):
        for i in range(0, len(es), batch):
            chunk = es[i:i + batch]
            if part == "gu":
                Ws = [weights(e)[m] for e in chunk for m in ("gate", "up")]
                seeds = [L * 1000 + e for e in chunk for _ in (0, 1)]
                res = xq.quantize_many(Ws, H, seeds, bits=b, sus=[su_layer] * len(Ws), block_in=True)
                names = [(e, m) for e in chunk for m in ("gate", "up")]
            else:
                Ws = [weights(e)["down"] for e in chunk]
                res = xq.quantize_many(Ws, [act_hessian(weights(e)) for e in chunk], [L * 1000 + e for e in chunk], bits=b)
                names = [(e, "down") for e in chunk]
            for (e, m), (tens, Wh) in zip(names, res):
                kb = "" if phase == "p1" else f"k{b}."   # p2: one matrix may be needed at K2 and K4 (two targets)
                for k, v in tens.items():
                    tensors[f"{P}{L}.mlp.experts.{e}.{m}_proj.{kb}{k}"] = v.contiguous()
                Q[e, m] = Wh
            # errors on the held-out tokens routed to these experts, each matrix alone (the others in BF16)
            for e in chunk:
                ms = ("gate", "up") if part == "gu" else ("down",)
                hit = (ids[:, :8] == e) & ~cal[:, None]
                rows = hit.any(1)
                s = stats.setdefault(str(e), {"cal_tokens": int(cnt_cal[e])})
                if not rows.any():
                    s.update(ref=0.0, **{f"{m}{b}": 0.0 for m in ms})
                    for m in ms:
                        Q.pop((e, m))
                    continue
                ti = torch.from_numpy(np.nonzero(rows)[0]).to(dev)
                tw = torch.from_numpy((w[:, :8] * hit).sum(1)[rows]).to(dev)
                Xt, W = X[ti], weights(e)
                Y = act(Xt, W) @ W["down"].T
                w2 = (tw ** 2)[:, None]
                s["ref"] = float((w2 * Y ** 2).sum())
                s["test_tokens"] = int(len(ti))
                for m in ms:
                    Wq = dict(W)
                    Wq[m] = Q.pop((e, m))
                    s[f"{m}{b}"] = float((w2 * (act(Xt, Wq) @ Wq["down"].T - Y) ** 2).sum())
            print(f"layer {L} {phase}: {part} K{b} experts {chunk[0]}..{chunk[-1]}, {time.time() - t0:.0f} s", flush=True)
    if phase == "p1":   # the shared expert: K4, gate / up with the layer's rotation
        W = weights(-1)
        res = xq.quantize_many([W["gate"], W["up"]], H, [L * 1000 + 999] * 2, bits=4, sus=[su_layer] * 2, block_in=True)
        res += xq.quantize_many([W["down"]], [act_hessian(W)], [L * 1000 + 999], bits=4)
        for m, (tens, _) in zip(("gate", "up", "down"), res):
            for k, v in tens.items():
                tensors[f"{P}{L}.mlp.shared_experts.{m}_proj.{k}"] = v.contiguous()
    return tensors, stats, time.time() - t0


def cmd_quant(phase, snap, dump, out, layers):
    from safetensors.torch import save_file
    d = f"{out}/{phase}"
    os.makedirs(d, exist_ok=True)
    for L in layers:
        f = f"{d}/layer_{L}.safetensors"
        if os.path.exists(f):
            print(f"layer {L} {phase}: done before", flush=True)
            continue
        todo = None
        if phase != "p1":   # p2: todo.json; p3: todo_u.json; p4: todo_s.json (storage-optimal 1-node targets)
            tfile = {"p2": "todo.json", "p3": "todo_u.json", "p4": "todo_s.json"}[phase]
            todo = [tuple(x) for x in json.load(open(f"{out}/{tfile}")).get(str(L), [])]
            if not todo:
                save_file({}, f)
                continue
        tensors, stats, dt = quant_layer(snap, dump, out, L, phase, todo)
        json.dump(stats, open(f"{d}/layer_{L}.json", "w"))
        save_file(tensors, f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f"layer {L} {phase}: {len(tensors)} tensors in {dt:.0f} s", flush=True)
    print(f"{phase.upper()}_DONE", flush=True)


def load_p1(out):
    data = {}
    for fn in sorted(os.listdir(f"{out}/p1")):
        if fn.endswith(".json"):
            data[int(fn[6:-5])] = json.load(open(f"{out}/p1/{fn}"))
    return data


CONFIGS = [(g, d) for g in (2, 3, 4) for d in (2, 3, 4)]   # (gate/up width, down width)


def choose(data, lam, usage=None, storage=False):
    """per layer / expert the config minimizing relative layer error + lam * cost * bpw (layers weigh alike).
    usage (layer -> routing share per expert): traffic and error weighted by it instead of the calibration corpus'
    routing -- the errors are measured per held-out token, so an expert the corpus rarely routes to is otherwise cheap
    to starve however much serving uses it (2026-10-13: English / Danish prose lost 4x the KL of code).
    storage=True: minimize usage-weighted error under a uniform storage-size budget (every expert costs 1/N RAM, so
    hot experts keep higher widths and cold experts drop to K2 -- optimal for 1-Spark RAM fit)."""
    pick, err, bpw = {}, 0.0, 0.0
    for L, ex in data.items():
        ref = sum(s["ref"] for s in ex.values()) or 1.0
        tot = sum(s["cal_tokens"] for s in ex.values()) or 1
        n_e = len(ex)
        if usage is not None:
            u = usage[str(L)]
            ref = sum(u[int(e)] * s["ref"] / s["test_tokens"] for e, s in ex.items() if s["ref"]) or 1.0
        pick[L] = {}
        for e, s in ex.items():
            share = s["cal_tokens"] / tot if usage is None else u[int(e)]
            cost_w = (1.0 / n_e) if storage else share
            if not s["ref"]:   # no held-out tokens: error unknown, the safe widths (or K2 under storage cap)
                g, d = (2, 2) if storage else ((3, 4) if usage is None else (4, 4))
                pick[L][e] = (g, d)
                bpw += cost_w * (2 * g + d) / 3
                continue
            scale = 1.0 if usage is None else u[int(e)] / s["test_tokens"]
            best = None
            for g, d in CONFIGS:
                er = (rel_err(s, "gate", g) + rel_err(s, "up", g) + rel_err(s, "down", d)) * scale / ref
                c = er + lam * cost_w * (2 * g + d) / 3
                if best is None or c < best[0]:
                    best = (c, g, d, er)
            _, g, d, er = best
            pick[L][e] = (g, d)
            err += er
            bpw += cost_w * (2 * g + d) / 3
    return pick, err / len(data), bpw / len(data)


def cmd_usage(out, r19, prompts):
    """serving usage profile per layer: the mean of the r19 step-1 replies' routing mass per domain (6 domains, decode
    paths; the 4 KL-test samples of r19_topk.sh left out) and the calibration corpus' routing as a 7th source"""
    data = load_p1(out)
    P = json.load(open(prompts))
    kl, done = set(), set()
    for f in sorted(os.listdir(f"{r19}/gen")):   # the KL texts as r19_topk.sh picks them
        if not f.endswith(".out.txt"):
            continue
        prompt = open(f"{r19}/gen/{f[:-len('.out.txt')]}.txt", encoding="utf-8").read()
        for d in ("code", "prose_da", "prose_en", "math"):
            if d not in done and any(p in prompt for p in P[d][5:]):
                kl.add(f"gen/{f[:-len('.out.txt')]}")
                done.add(d)
    rows = [json.loads(x) for x in open(f"{r19}/index.jsonl")]
    dom = {}
    for r in rows:
        if r["id"] not in kl:
            dom.setdefault(r["domain"], []).append(np.arange(r["row0"] + r["n_prompt"], r["row0"] + r["rows"]))
    print(f"left out {len(kl)} KL samples; domains " + ", ".join(f"{d} {sum(len(x) for x in v)}" for d, v in dom.items()))
    usage = {}
    for L, ex in data.items():
        n = len(ex)
        ids = np.fromfile(f"{r19}/dump/L{L}.ids", np.int32).reshape(-1, 9)[:, :8]
        w = np.fromfile(f"{r19}/dump/L{L}.w", np.float32).reshape(-1, 9)[:, :8]
        src = [np.array([ex[str(e)]["cal_tokens"] for e in range(n)], float)]
        for v in dom.values():
            sel = np.concatenate(v)
            src.append(np.bincount(ids[sel].ravel(), weights=w[sel].ravel(), minlength=n)[:n])
        usage[str(L)] = np.mean([x / x.sum() for x in src], 0).tolist()
    json.dump(usage, open(f"{out}/usage.json", "w"))


def cmd_alloc(out, targets, suffix="", storage=False):
    data = load_p1(out)
    usage = json.load(open(f"{out}/usage.json")) if (suffix or storage) else None
    print(f"{len(data)} layers ({'storage' if storage else 'traffic'} bpw)")
    for name, fixed in (("all K4", (4, 4)), ("all K3", (3, 3)), ("all K2", (2, 2))):
        e = np.mean([sum(rel_err(s, "gate", fixed[0]) + rel_err(s, "up", fixed[0]) + rel_err(s, "down", fixed[1])
                         for s in ex.values()) / sum(s["ref"] for s in ex.values()) for ex in data.values()])
        print(f"{name}: mean relative layer error {e:.5f} (predicted)")
    todo = {}
    for t in targets:
        lo, hi = 1e-6, 100.0
        for _ in range(60):
            mid = (lo * hi) ** 0.5
            _, _, bpw = choose(data, mid, usage, storage=storage)
            lo, hi = (mid, hi) if bpw > t else (lo, mid)
        pick, err, bpw = choose(data, hi, usage, storage=storage)
        n = {(g, d): 0 for g, d in CONFIGS}
        for ex in pick.values():
            for g, d in ex.values():
                n[g, d] += 1
        tot = sum(n.values())
        kind = "storage" if storage else "traffic"
        print(f"target {t}: {kind} {bpw:.3f} bpw, mean relative layer error {err:.5f}; experts " +
              ", ".join(f"gu{g}/d{d} {n[g, d] / tot * 100:.1f}%" for g, d in CONFIGS if n[g, d]))
        json.dump({str(L): ex for L, ex in pick.items()}, open(f"{out}/alloc_{t}{suffix}.json", "w"))
        for L, ex in pick.items():
            s = todo.setdefault(str(L), set())
            for e, (g, d) in ex.items():
                if g != measured(data[L][e], "gate")[1]:
                    s.add((int(e), "gu", g))
                if d != measured(data[L][e], "down")[1]:
                    s.add((int(e), "d", d))
    if suffix:   # skip matrices already quantized in earlier phases (p2, p3, p4)
        from safetensors import safe_open
        for L, s in todo.items():
            have = set()
            for ph in ("p2", "p3", "p4"):
                f = f"{out}/{ph}/layer_{L}.safetensors"
                if os.path.exists(f):
                    have |= set(safe_open(f, "np").keys())
            s -= {(e, k, b) for e, k, b in s
                  if f"{P}{L}.mlp.experts.{e}.{'gate' if k == 'gu' else 'down'}_proj.k{b}.trellis" in have}
    json.dump({L: sorted(s) for L, s in todo.items()}, open(f"{out}/todo{suffix}.json", "w"))
    print(f"todo: {sum(len(s) for s in todo.values())} expert parts to requantize")


def cmd_guard(out, t, layers, name):
    """the target's widths with the given layers at phase 1's (no requantization): layers 3, 43 and 44 have 100-10000x
    the routed-output norm of the others, so equal relative-error weighting hands them K2 -- this tests that choice"""
    data = load_p1(out)
    alloc = json.load(open(f"{out}/alloc_{t}.json"))
    for L in layers:
        alloc[str(L)] = {e: (measured(s, "gate")[1], measured(s, "down")[1]) for e, s in data[L].items()}
    bpw = 0.0
    for L, ex in alloc.items():
        tot = sum(s["cal_tokens"] for s in data[int(L)].values()) or 1
        bpw += sum(data[int(L)][e]["cal_tokens"] / tot * (2 * g + d) / 3 for e, (g, d) in ex.items())
    json.dump(alloc, open(f"{out}/alloc_{name}.json", "w"))
    print(f"{name}: {t} with layers {layers} at phase 1's widths, traffic {bpw / len(alloc):.3f} bpw")


def cmd_assemble(out, t, dest):
    from safetensors.torch import load_file, save_file
    os.makedirs(dest, exist_ok=True)
    alloc = json.load(open(f"{out}/alloc_{t}.json"))
    data = load_p1(out)
    for L, ex in sorted(alloc.items(), key=lambda x: int(x[0])):
        tens = load_file(f"{out}/p1/layer_{L}.safetensors")
        p2 = {}
        for ph in ("p2", "p3", "p4"):
            if os.path.exists(f"{out}/{ph}/layer_{L}.safetensors"):
                p2.update(load_file(f"{out}/{ph}/layer_{L}.safetensors"))
        for e, (g, d) in ex.items():
            for m, b in (("gate", g), ("up", g), ("down", d)):
                if b == measured(data[int(L)][e], m)[1]:   # phase 1's tensors
                    continue
                base = f"{P}{L}.mlp.experts.{e}.{m}_proj."
                for k in ("trellis", "suh", "svh"):
                    tens[base + k] = p2[f"{base}k{b}.{k}"]
                assert tens[base + "trellis"].shape[-1] == 16 * b
        save_file(tens, f"{dest}/layer_{L}.safetensors")
        print(f"layer {L}: assembled", flush=True)
    json.dump({"bpw": t}, open(f"{dest}/mix.json", "w"))


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("p1", "p2", "p3", "p4"):
        snap, dump, out, ls = sys.argv[2:6]
        if ls == "all":
            ls = ",".join(str(int(f[1:-4])) for f in sorted(os.listdir(dump)) if f.endswith(".x16"))
        cmd_quant(c, snap, dump, out, sorted(int(x) for x in ls.split(",")))
    elif c == "usage":
        cmd_usage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "alloc":
        cmd_alloc(sys.argv[2], [float(x) for x in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "")
    elif c == "alloc-storage":
        cmd_alloc(sys.argv[2], [float(x) for x in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "_s", storage=True)
    elif c == "guard":
        cmd_guard(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], sys.argv[5])
    elif c == "assemble":
        cmd_assemble(sys.argv[2], sys.argv[3], sys.argv[4])
