"""Compare a slipstream trace dir (vrun --trace) with a numpy-reference trace (.npz, qwen4exp.py --trace).
Prints relative L2 error per (position, tensor), worst first per tensor kind.
usage: python compare_trace.py ref.npz vrun_trace_dir [--layers N]"""
import glob
import os
import re
import sys

import numpy as np

ref = np.load(sys.argv[1])
tdir = sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(tdir, "*.f32"))):
    key = os.path.basename(f)[:-4]
    if key not in ref:
        continue
    a = np.fromfile(f, dtype=np.float32)
    b = ref[key].astype(np.float32).reshape(-1)
    if a.size != b.size:
        print(f"{key}: size {a.size} vs ref {b.size}"); continue
    rel = np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)
    rows.append((key, rel, float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else 1.0))


def order(k):
    m = re.match(r"s(\d+)\.(?:L(\d+)\.)?(.*)", k)
    return (int(m.group(1)), int(m.group(2) or 999), m.group(3))


for key, rel, corr in sorted(rows, key=lambda r: order(r[0])):
    flag = "" if rel < 2e-2 else "   <-- CHECK"
    print(f"{key:28s} rel_err={rel:.2e} corr={corr:.6f}{flag}")
if "s0.logits" in ref.files:
    pass
