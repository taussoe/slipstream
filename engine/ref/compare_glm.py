"""Compare engine traces (grun --trace dir: s{pos}.{name}.f32) with a reference trace (glm5next.py --trace x.npz).
    python compare_glm.py ref.npz engine_dir [--pos 0,5] [--names attn_in,H]"""
import argparse
import glob
import os
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("eng")
    ap.add_argument("--pos", default=None)
    ap.add_argument("--names", default=None)
    a = ap.parse_args()
    ref = np.load(a.ref)
    rows = []
    for f in sorted(glob.glob(os.path.join(a.eng, "s*.f32"))):
        m = re.match(r"s(\d+)\.(.+)\.f32$", os.path.basename(f))
        p, name = int(m.group(1)), m.group(2)
        if a.pos and p not in [int(x) for x in a.pos.split(",")]:
            continue
        if a.names and not any(n in name for n in a.names.split(",")):
            continue
        key = f"s{p}.{name}"
        if key not in ref:
            continue
        e = np.fromfile(f, np.float32)
        r = np.asarray(ref[key], np.float32).reshape(-1)
        if e.size != r.size:
            rows.append((p, name, None, None, f"size {e.size} vs {r.size}"))
            continue
        cos = float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r) + 1e-30))
        rel = float(np.linalg.norm(e - r) / (np.linalg.norm(r) + 1e-30))
        rows.append((p, name, cos, rel, ""))
    order = {}
    for p, name, cos, rel, note in rows:
        order.setdefault(p, []).append((name, cos, rel, note))
    def lkey(n):
        m = re.match(r"L(\d+)\.(.+)", n)
        return (int(m.group(1)), n) if m else (10**6, n)
    for p in sorted(order):
        for name, cos, rel, note in sorted(order[p], key=lambda x: lkey(x[0])):
            print(f"s{p:<4} {name:<22} " + (f"cos {cos:.6f}  rel {rel:.4f}" if cos is not None else note))


if __name__ == "__main__":
    main()
