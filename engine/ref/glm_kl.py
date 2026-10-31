"""Quality of an engine variant against a baseline from teacher-forced logits dumps (grun --dump, VE_DUMP=<prefix>):
<prefix>.r0.f16 (+ .r1.f16 with two ranks: vocab halves). Rows = positions 0..n-1; row i predicts ids[i+1].
The baseline may also be a glm5next.py --save-lp file (*.npz: BF16-checkpoint log-probs of rows 0..n-2).
    python glm_kl.py ids.txt base_prefix [variant_prefix ...] [--vocab 154880]"""
import argparse
import os

import numpy as np


def load(prefix, n, vocab, skip=0):
    if prefix.endswith(".npz"):
        lp = np.load(prefix)["lp"].astype(np.float32)
        return np.concatenate([lp, np.zeros((n - lp.shape[0], vocab), np.float32)])   # the last row predicts nothing
    parts = []
    for r in range(2):
        f = f"{prefix}.r{r}.f16"
        if os.path.exists(f):
            parts.append(np.fromfile(f, np.float16).reshape(n - skip, -1))
    x = np.concatenate(parts, axis=1).astype(np.float32)
    assert x.shape[1] == vocab, x.shape
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids"); ap.add_argument("base"); ap.add_argument("variants", nargs="*")
    ap.add_argument("--vocab", type=int, default=154880)
    ap.add_argument("--skip", type=int, default=0, help="variants start at row SKIP (grun --dump-from SKIP); compare rows SKIP..")
    a = ap.parse_args()
    ids = np.array([int(x) for x in open(a.ids).read().split()])
    n = len(ids)
    base = load(a.base, n, a.vocab)[a.skip:]
    tgt = ids[1 + a.skip:]
    n -= a.skip
    def stats(lp):
        nll = -lp[np.arange(n - 1), tgt]
        return float(np.exp(nll.mean())), lp[:-1].argmax(1)
    ppl_b, top_b = stats(base)
    print(f"{'baseline':<28} ppl {ppl_b:.4f}   ({n - 1} predicted tokens)")
    pb = np.exp(base)
    for v in a.variants:
        lp = load(v, n + a.skip, a.vocab, a.skip)
        ppl, top = stats(lp)
        kl = (pb * (base - lp))[:-1].sum(1)   # the last row predicts no token
        print(f"{os.path.basename(v):<28} ppl {ppl:.4f} ({(ppl / ppl_b - 1) * 100:+.2f}%)  KL mean {kl.mean():.5f} p99 "
              f"{np.percentile(kl, 99):.4f}  top-1 agree {(top == top_b).mean():.4f}")


if __name__ == "__main__":
    main()
