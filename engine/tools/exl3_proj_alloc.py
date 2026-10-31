"""Per-projection vs per-expert bit allocation from tools/exl3_layer_test.py "mix" results (research/17).

Each expert's error is known for every (gate, up, down) bit combination m<g><u><d> (K2..K4); the three matrices are the
same size, so an expert in m<g><u><d> costs (g + u + d) / 3 bits per weight. Errors add up over the experts of a layer
(sum of w^2 |y_q - y|^2 on test tokens). Bytes are counted as decode traffic (an expert is read in proportion to its
calibration token count) or as storage (every expert once).

Policies, each solved exactly per layer as a multiple-choice knapsack by Lagrange relaxation (a sweep over the price of
a byte; the frontier is the convex hull, interpolated between its points):
    expert   every matrix of an expert the same width (today's plan: K3 / K4 per expert)
    proj     gate and up the same width, down free
    full     every matrix free
Quality: the summed relative layer error, mapped to KL linearly through two measured whole-model points as
exl3_layer_alloc.py does (every expert in our K4: KL 0.0529, every expert in NVIDIA's NVFP4: KL 0.0661).
    python exl3_proj_alloc.py <results_dir> [layers] [--widths 3,4] [--storage]
"""
import argparse
import itertools
import json

import numpy as np

KL_K4, KL_NV = 0.0529, 0.0661


def configs(policy, widths):
    if policy == "expert":
        return [(b, b, b) for b in widths]
    if policy == "proj":
        return [(g, g, d) for g in widths for d in widths]
    return list(itertools.product(widths, repeat=3))


def frontier(err, cost):
    """err, cost: [experts, configs]. Lower convex hull of (total cost, total error) over all allocations."""
    pts = []
    for lam in np.concatenate([[0.0], np.geomspace(1e-9, 1e9, 3000)]):
        pick = np.argmin(err + lam * cost, axis=1)
        i = np.arange(len(err))
        pts.append((cost[i, pick].sum(), err[i, pick].sum()))
    pts = sorted(set(pts))
    hull = []
    for p in pts:   # lower hull, monotone chain
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
            hull.pop()
        hull.append(p)
    return np.array(hull)


def at(h, c):
    """the hull's error at cost c (linear between hull points)."""
    if c <= h[0, 0]:
        return h[0, 1] if np.isclose(c, h[0, 0]) else np.nan
    return float(np.interp(c, h[:, 0], h[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("layers", nargs="?", default="3,20,40")
    ap.add_argument("--widths", default="2,3,4")
    ap.add_argument("--storage", action="store_true", help="bytes as storage (every expert once), not decode traffic")
    a = ap.parse_args()
    widths = [int(x) for x in a.widths.split(",")]
    layers = [int(x) for x in a.layers.split(",")]
    data = {}
    for L in layers:
        d = json.load(open(f"{a.results}/L{L}.json"))
        rows = [r for r in d.values() if r.get("mix") and r.get("ref")]
        data[L] = rows
        print(f"layer {L}: {len(rows)} experts with mix results")
    targets = [t for t in (2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0) if widths[0] <= t <= widths[-1]]
    res = {}
    for pol in ("expert", "proj", "full"):
        cf = configs(pol, widths)
        bpw = np.array([sum(c) / 3 for c in cf])
        tot = np.zeros(len(targets))
        for L, rows in data.items():
            ref = sum(r["ref"] for r in rows)
            err = np.array([[r[f"m{g}{u}{d}"] for g, u, d in cf] for r in rows]) / ref
            share = np.array([1.0 if a.storage else r["cal_tokens"] for r in rows], float)
            share /= share.sum()
            h = frontier(err, share[:, None] * bpw[None, :])
            tot += np.array([at(h, t) for t in targets])
        res[pol] = tot / len(data)
    e4 = np.mean([sum(r["m444"] for r in rows) / sum(r["ref"] for r in rows) for rows in data.values()])
    enx = np.mean([sum(r["nvfp4"] for r in rows) / sum(r["ref"] for r in rows) for rows in data.values()])
    kl = lambda e: KL_K4 + (e - e4) / (enx - e4) * (KL_NV - KL_K4)
    print(f"\nmean relative layer error (and KL estimate) at a given {'storage' if a.storage else 'traffic'} bpw; "
          f"all K4 {e4:.5f}, NVIDIA NVFP4 {enx:.5f}")
    print("| bpw | " + " | ".join(res) + " | proj vs expert |")
    print("|---|" + "---|" * (len(res) + 1))
    for i, t in enumerate(targets):
        cells = [f"{res[p][i]:.5f} ({kl(res[p][i]):.4f})" for p in res]
        print(f"| {t:.2f} | " + " | ".join(cells) + f" | {(res['proj'][i] / res['expert'][i] - 1) * 100:+.1f} % |")
    # share of the error by matrix at uniform widths: which matrix is most sensitive
    for b in widths[:-1]:
        hi = widths[-1]
        parts = {}
        for name, c in (("gate", (b, hi, hi)), ("up", (hi, b, hi)), ("down", (hi, hi, b))):
            parts[name] = np.mean([sum(r[f"m{c[0]}{c[1]}{c[2]}"] - r[f"m{hi}{hi}{hi}"] for r in rows) /
                                   sum(r["ref"] for r in rows) for rows in data.values()])
        print(f"K{b} instead of K{hi} in one matrix, added relative error: " +
              ", ".join(f"{k} {v:.5f}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
