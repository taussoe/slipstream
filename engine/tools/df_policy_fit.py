#!/usr/bin/env python3
"""Offline fit of the DFlash2 draft-length policy on VE_DF_DUMP files recorded with the full block (VE_DF_CONF=1e-30,
so k = n every round).

Each dump line: k acc step_ms conf_1..conf_n. A policy picks k from the confidences; the round then commits
1 + min(acc, k) tokens at the cost step_ms[1 + k]. The score of a policy is committed tokens per ms over all rounds
(an approximation: truncation moves later rounds' start positions, not their statistics).

    python df_policy_fit.py --steps "1:25.9 2:32.4 ..." prose.dump code.dump ...
"""
import argparse
import math


def load(path):
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) < 4:
            continue
        k, acc = int(f[0]), int(f[1])
        conf = [float(x) for x in f[3:]]
        if k != len(conf):   # not a full-block round
            continue
        rows.append((acc, conf))
    return rows


def best_k(probs, steps):
    """k maximising E[1 + accepted] / step_ms[1 + k], probs[i] = P(draft i accepted | drafts < i accepted)."""
    P, E, best, k = 1.0, 1.0, 1.0 / steps[1], 0
    for i, p in enumerate(probs, 1):
        P *= p
        E += P
        r = E / steps[1 + i]
        if r > best:
            best, k = r, i
    return k


def score(rows, steps, policy):
    tok = ms = 0.0
    for acc, conf in rows:
        k = policy(conf)
        tok += 1 + min(acc, k)
        ms += steps[1 + k]
    return tok / ms * 1000, tok / len(rows)


def fit_bins(rows, nb=10, by_pos=False):
    """P(draft i accepted | drafts < i accepted, conf_i in bin [, position i])."""
    hit, tot = {}, {}
    for acc, conf in rows:
        for i, c in enumerate(conf):
            if i > acc:
                break
            key = (min(int(c * nb), nb - 1), i if by_pos else 0)
            tot[key] = tot.get(key, 0) + 1
            hit[key] = hit.get(key, 0) + (i < acc)
    # Laplace-smoothed, then monotone in the confidence (pool adjacent violators per position)
    table = {}
    for pos in sorted({k[1] for k in tot}):
        vals = [((hit.get((b, pos), 0) + 1) / (tot.get((b, pos), 0) + 2), tot.get((b, pos), 0) + 2) for b in range(nb)]
        blocks = [[v, w, 1] for v, w in vals]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] > blocks[i + 1][0]:
                v1, w1, n1 = blocks[i]
                v2, w2, n2 = blocks[i + 1]
                blocks[i] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
                del blocks[i + 1]
                i = max(i - 1, 0)
            else:
                i += 1
        out = []
        for v, w, n in blocks:
            out += [v] * n
        for b in range(nb):
            table[(b, pos)] = out[b]
    return lambda c, i: table.get((min(int(c * nb), nb - 1), i if by_pos else 0), c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", required=True, help="R:ms pairs")
    ap.add_argument("dumps", nargs="+")
    a = ap.parse_args()
    steps = [0.0] * 33
    for kv in a.steps.split():
        r, ms = kv.split(":")
        steps[int(r)] = float(ms)
    sets = {p: load(p) for p in a.dumps}
    allrows = [r for v in sets.values() for r in v]
    print(f"{len(allrows)} rounds; step ms " + " ".join(f"{r}:{steps[r]:.1f}" for r in range(1, 9)))
    pols = {}
    for alpha in (1.0, 1.5, 2.0, 3.0, 4.0):
        pols[f"alpha {alpha}"] = (lambda al: lambda conf: best_k([c ** al for c in conf], steps))(alpha)
    for k in range(0, 8):
        pols[f"fixed k={k}"] = (lambda kk: lambda conf: min(kk, len(conf)))(k)
    for thr in (0.1, 0.3, 0.5):
        def tf(conf, thr=thr):
            prod, k = 1.0, 0
            for i, c in enumerate(conf):
                prod *= c
                if i > 0 and prod < thr:
                    break
                k = i + 1
            return k
        pols[f"product < {thr}"] = tf
    # calibrated bins, fitted on the other dumps (leave one out) and on all (in-sample)
    names = list(sets)
    res = {}
    for name in names:
        rows = sets[name]
        res[name] = {}
        for pn, pol in pols.items():
            res[name][pn] = score(rows, steps, pol)
        for by_pos in (False, True):
            train = [r for n2 in names if n2 != name for r in sets[n2]] or rows
            cal = fit_bins(train, by_pos=by_pos)
            res[name][f"cal{'+pos' if by_pos else ''} loo"] = score(rows, steps, lambda conf: best_k([cal(c, i) for i, c in enumerate(conf)], steps))
            cal = fit_bins(rows, by_pos=by_pos)
            res[name][f"cal{'+pos' if by_pos else ''} in"] = score(rows, steps, lambda conf: best_k([cal(c, i) for i, c in enumerate(conf)], steps))
        res[name]["oracle"] = (sum(1 + a for a, _ in rows) / sum(steps[1 + a] for a, _ in rows) * 1000, 0)
    pnames = list(next(iter(res.values())))
    print(f"{'policy':<18}" + "".join(f"{n.split('/')[-1][:14]:>16}" for n in names))
    for pn in pnames:
        print(f"{pn:<18}" + "".join(f"{res[n][pn][0]:>10.1f} {res[n][pn][1]:>4.2f}" for n in names))


if __name__ == "__main__":
    main()
