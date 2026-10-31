#!/usr/bin/env python3
"""research/19 step 1: analysis of the routing dump (r19_client.py replay; no GPU).

    r19_analyze.py <calib_dump_dir> <index.jsonl> [out.json]

Per sample: prompt rows and reply rows (the reply = decode traffic). Gate weights normalized over the 8 routed picks
(the shared expert, column 8, is left out). Numbers are means over the 42 MoE layers unless a layer is named.
  A  concentration: experts holding 95 % of the gate mass, per domain (all replies) and per conversation (one reply)
  B  overlap of the domains' 95 % sets: core (in every domain), union, pairwise Jaccard
  C  prediction of a reply's experts from a budget of B experts per layer: global / domain (both leave-one-out),
     the prompt's histogram ("scout"), its last 2048 tokens, prompt + domain, oracle (the reply's own top B);
     "mass" = reply gate mass inside the set, "picks" = share of the reply's picks inside it
  D  cache simulation over the reply's picks (layers 5, 24, 43): LRU cold, LRU warmed with the prompt's top C,
     Belady (offline optimum, cold), at C = 30 / 50 / 70 % of the experts resident
  E  gate weight by rank (sorted) and the mean k that reaches 80 / 90 / 95 % of the mass (dynamic top-k)"""
import json, os, sys
from collections import OrderedDict
import numpy as np

E, K = 288, 8
LAYERS = list(range(3, 45))
SIM_LAYERS = [5, 24, 43]
BUDGETS = (0.25, 0.5, 0.75)
CAPS = (0.3, 0.5, 0.7)


def load(d, L):
    ids = np.fromfile(f"{d}/L{L}.ids", np.int32).reshape(-1, 9)[:, :K]
    w = np.fromfile(f"{d}/L{L}.w", np.float32).reshape(-1, 9)[:, :K]
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-20)
    return ids, w


def hist(ids, w):
    return np.bincount(ids.ravel(), weights=w.ravel(), minlength=E)


def n_cover(h, q=0.95):
    s = np.sort(h)[::-1]
    c = np.cumsum(s) / max(s.sum(), 1e-20)
    return int(np.searchsorted(c, q) + 1)


def top(h, b, tie=None):
    key = h + (1e-9 * tie / max(tie.max(), 1e-20) if tie is not None else 0)
    return np.argsort(-key, kind="stable")[:b]


def lru(picks, cap, warm=()):
    c = OrderedDict((int(e), None) for e in warm[:cap])
    hit = n = 0
    for row in picks:
        for e in row:
            e = int(e); n += 1
            if e in c:
                hit += 1; c.move_to_end(e)
            else:
                c[e] = None
                if len(c) > cap:
                    c.popitem(last=False)
    return hit / max(n, 1)


def belady(picks, cap):
    seq = [int(e) for row in picks for e in row]
    nxt, last = [0] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = last.get(seq[i], 1 << 60); last[seq[i]] = i
    c, hit = {}, 0   # expert -> its next use
    for i, e in enumerate(seq):
        if e in c:
            hit += 1
        elif len(c) >= cap:
            del c[max(c, key=c.get)]
        c[e] = nxt[i]
    return hit / max(len(seq), 1)


def main():
    d, idx_file = sys.argv[1], sys.argv[2]
    out_file = sys.argv[3] if len(sys.argv) > 3 else None
    S = [json.loads(l) for l in open(idx_file)]
    S = [s for s in S if not s["cached"] and s["rows"] >= s["n_tok"] - 16 and s["n_prompt"] > 0 and s["rows"] - s["n_prompt"] >= 32]
    doms = sorted({s["domain"] for s in S})
    print(f"{len(S)} samples: " + ", ".join(f"{dm} {sum(s['domain'] == dm for s in S)}" for dm in doms))
    print("reply tokens per domain: " + ", ".join(f"{dm} {sum(s['rows'] - s['n_prompt'] for s in S if s['domain'] == dm)}" for dm in doms))
    R = {"A_dom": {dm: [] for dm in doms}, "A_conv": {dm: [] for dm in doms}, "A_touch": {dm: [] for dm in doms},
         "B_core": [], "B_union": [], "B_jac": {}, "C": {}, "D": {}, "E_rank": {dm: [] for dm in doms}, "E_k": {dm: [] for dm in doms}}
    strategies = ("global", "domain", "prompt", "prompt_tail", "prompt+domain", "oracle")
    for st in strategies:
        for b in BUDGETS:
            R["C"][f"{st}@{b}"] = {"mass": [], "picks": []}
    for L in LAYERS:
        ids, w = load(d, L)
        assert ids.min() >= 0 and ids.max() < E, f"L{L}: expert ids out of range"
        seg = []
        for s in S:
            p0, p1, r1 = s["row0"], s["row0"] + s["n_prompt"], s["row0"] + s["rows"]
            seg.append(((ids[p0:p1], w[p0:p1]), (ids[p1:r1], w[p1:r1]), (ids[max(p0, p1 - 2048):p1], w[max(p0, p1 - 2048):p1])))
        hp = [hist(*a) for a, _, _ in seg]
        hr = [hist(*b) for _, b, _ in seg]
        ht = [hist(*t) for _, _, t in seg]
        g = np.sum(hr, 0)
        hd = {dm: np.sum([h for h, s in zip(hr, S) if s["domain"] == dm], 0) for dm in doms}
        # A
        sets = {}
        for dm in doms:
            R["A_dom"][dm].append(n_cover(hd[dm]))
            sets[dm] = set(top(hd[dm], n_cover(hd[dm])).tolist())
        for h, s, (_, (ri, _), _) in zip(hr, S, seg):
            R["A_conv"][s["domain"]].append(n_cover(h))
            R["A_touch"][s["domain"]].append(len(np.unique(ri)))
        # B
        core = set.intersection(*sets.values()); union = set.union(*sets.values())
        R["B_core"].append(len(core)); R["B_union"].append(len(union))
        for i, a in enumerate(doms):
            for b_ in doms[i + 1:]:
                R["B_jac"].setdefault(f"{a}~{b_}", []).append(len(sets[a] & sets[b_]) / len(sets[a] | sets[b_]))
        # C
        for h, p, t, s, (_, (ri, rw), _) in zip(hr, hp, ht, S, seg):
            gl, dl = g - h, hd[s["domain"]] - h
            pn, dn = p / max(p.sum(), 1e-20), dl / max(dl.sum(), 1e-20)
            tot = max(h.sum(), 1e-20)
            for b in BUDGETS:
                B = int(b * E)
                cand = {"global": top(gl, B), "domain": top(dl, B, gl), "prompt": top(p, B, gl), "prompt_tail": top(t, B, gl),
                        "prompt+domain": top(pn + 0.5 * dn, B, gl), "oracle": top(h, B)}
                for st, sel in cand.items():
                    m = np.zeros(E, bool); m[sel] = True
                    R["C"][f"{st}@{b}"]["mass"].append(h[sel].sum() / tot)
                    R["C"][f"{st}@{b}"]["picks"].append(m[ri].mean())
        # D
        if L in SIM_LAYERS:
            for c in CAPS:
                cap = int(c * E)
                for s, p, (_, (ri, _), _) in zip(S, hp, seg):
                    for pol, f in (("lru_cold", lambda: lru(ri, cap)), ("lru_prompt_warm", lambda: lru(ri, cap, top(p, cap)[::-1])),
                                   ("belady", lambda: belady(ri, cap))):
                        R["D"].setdefault(f"{pol}@{c}", {}).setdefault(s["domain"], []).append(f())
        # E
        for s, (_, (ri, rw), _) in zip(S, seg):
            sw = -np.sort(-rw, 1)
            R["E_rank"][s["domain"]].append(sw.mean(0))
            cs = np.cumsum(sw, 1)
            R["E_k"][s["domain"]].append([float((np.argmax(cs >= q - 1e-6, 1) + 1).mean()) for q in (0.8, 0.9, 0.95)])
        print(f"L{L} done", flush=True)
    # report
    mean = lambda x: float(np.mean(x))
    out = {}
    print("\nA  experts with 95 % of the reply gate mass (of 288), mean over layers")
    print("| domain | all replies | one conversation | touched in one reply |")
    print("|---|---|---|---|")
    for dm in doms:
        out[f"A/{dm}"] = [mean(R["A_dom"][dm]), mean(R["A_conv"][dm]), mean(R["A_touch"][dm])]
        print(f"| {dm} | {out[f'A/{dm}'][0]:.0f} | {out[f'A/{dm}'][1]:.0f} | {out[f'A/{dm}'][2]:.0f} |")
    print(f"\nB  core (in every domain's 95 % set) {mean(R['B_core']):.0f}, union {mean(R['B_union']):.0f}")
    for k, v in sorted(R["B_jac"].items(), key=lambda kv: -mean(kv[1])):
        out[f"B/{k}"] = mean(v)
        print(f"   Jaccard {k}: {mean(v):.2f}")
    print("\nC  reply coverage by a set of B experts per layer: gate mass / picks")
    print("| strategy | " + " | ".join(f"B = {int(b * 100)} %" for b in BUDGETS) + " |")
    print("|---|" + "---|" * len(BUDGETS))
    for st in strategies:
        cells = []
        for b in BUDGETS:
            c = R["C"][f"{st}@{b}"]
            out[f"C/{st}@{b}"] = [mean(c["mass"]), mean(c["picks"])]
            cells.append(f"{100 * mean(c['mass']):.1f} / {100 * mean(c['picks']):.1f}")
        print(f"| {st} | " + " | ".join(cells) + " |")
    print(f"\nD  cache hit rate per pick over the reply (layers {SIM_LAYERS})")
    print("| policy | " + " | ".join(doms) + " | all |")
    print("|---|" + "---|" * (len(doms) + 1))
    for k in sorted(R["D"]):
        v = R["D"][k]
        allv = [x for xs in v.values() for x in xs]
        out[f"D/{k}"] = {dm: mean(v[dm]) for dm in doms} | {"all": mean(allv)}
        print(f"| {k} | " + " | ".join(f"{100 * mean(v[dm]):.1f}" for dm in doms) + f" | {100 * mean(allv):.1f} |")
    print("\nE  gate weight by rank (1 = largest), mean k for 80 / 90 / 95 % of the mass")
    for dm in doms:
        rk = np.mean(R["E_rank"][dm], 0); kk = np.mean(R["E_k"][dm], 0)
        out[f"E/{dm}"] = {"rank": rk.tolist(), "k": kk.tolist()}
        print(f"   {dm:9s} " + " ".join(f"{x:.3f}" for x in rk) + f"   k: {kk[0]:.2f} / {kk[1]:.2f} / {kk[2]:.2f}")
    if out_file:
        json.dump(out, open(out_file, "w"), indent=1)


if __name__ == "__main__":
    main()
