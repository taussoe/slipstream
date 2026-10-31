"""research/19 step 2: KL of fixed top-k variants against top-8 from teacher-forced logits dumps (grun --dump,
VE_DUMP=<prefix>: <prefix>.r0.f16 + .r1.f16, vocab halves), per segment of the ids file (equal parts) and over all.
    python r19_topk_kl.py ids.txt base_prefix variant_prefix ... [--segments 3] [--vocab 154880]"""
import argparse
import os

import numpy as np


def logp(prefix, n, rows):
    parts = [np.memmap(f"{prefix}.r{r}.f16", np.float16, "r").reshape(n, -1)[rows] for r in range(2)
             if os.path.exists(f"{prefix}.r{r}.f16")]
    x = np.concatenate(parts, axis=1).astype(np.float32)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids"); ap.add_argument("base"); ap.add_argument("variants", nargs="+")
    ap.add_argument("--segments", type=int, default=1)
    ap.add_argument("--vocab", type=int, default=154880)
    a = ap.parse_args()
    ids = np.array([int(x) for x in open(a.ids).read().split()])
    n = len(ids)
    seg = n // a.segments
    res = {v: {"kl": [], "nll": [], "top": []} for v in [a.base] + a.variants}
    for r0 in range(0, n - 1, 512):   # row i predicts ids[i + 1]; the last row predicts nothing
        rows = np.arange(r0, min(r0 + 512, n - 1))
        tgt = ids[rows + 1]
        b = logp(a.base, n, rows)
        pb, top_b = np.exp(b), b.argmax(1)
        res[a.base]["nll"].append(-b[np.arange(len(rows)), tgt])
        for v in a.variants:
            lp = logp(v, n, rows)
            res[v]["kl"].append((pb * (b - lp)).sum(1))
            res[v]["nll"].append(-lp[np.arange(len(rows)), tgt])
            res[v]["top"].append(lp.argmax(1) == top_b)
    for v in res:
        for k in res[v]:
            res[v][k] = np.concatenate(res[v][k]) if res[v][k] else None
    nll_b = res[a.base]["nll"]
    print(f"{n - 1} predicted tokens, {a.segments} segment(s) of {seg}; baseline {os.path.basename(a.base)}")
    print("| variant | segment | ppl vs base | KL mean | KL p99 | top-1 agree |")
    print("|---|---|---|---|---|---|")
    for v in a.variants:
        r = res[v]
        for s in list(range(a.segments)) + ["all"]:
            sl = slice(0, n - 1) if s == "all" else slice(s * seg, min((s + 1) * seg, n - 1))
            ppl = np.exp(r["nll"][sl].mean()) / np.exp(nll_b[sl].mean()) - 1
            print(f"| {os.path.basename(v)} | {s} | {ppl * 100:+.2f} % | {r['kl'][sl].mean():.4f} | "
                  f"{np.percentile(r['kl'][sl], 99):.3f} | {r['top'][sl].mean():.4f} |")


if __name__ == "__main__":
    main()
