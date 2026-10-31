"""Expert shift (research/17): the engine's routing against the BF16 checkpoint's on the same tokens.

The reference: ref/glm5next.py --snapshot <BF16> --ppl ids.txt --ppl-ids --save-routing ref.npz (topk [pos][layer][k],
w, layers; positions 0 .. n-2). The engine: VE_CALIB_DUMP=<dir> VE_CALIB_NOX=1 (+ VE_CALIB_DECODE=1 VE_NO_GRAPHS=1 for
the decode path) over the same ids, one sequence from position 0: <dir>/L<layer>.ids / .w, rows [pos][topk + 1] (the
last column is the shared expert).
Per layer: top-k overlap (|engine set & BF16 set| / k), the BF16 gate mass the engine's set covers, top-1 agreement.
    python route_shift.py ref.npz engine_dir [engine_dir ...]
"""
import os
import sys

import numpy as np


def main():
    ref = np.load(sys.argv[1])
    layers, rt, rw = ref["layers"], ref["topk"], ref["w"]
    n, _, k = rt.shape
    rw = rw / rw.sum(2, keepdims=True)
    for d in sys.argv[2:]:
        print(f"\n{d}: {n} positions, {len(layers)} MoE layers, top-{k}")
        print("| layer | overlap | BF16 mass covered | top-1 agree |")
        print("|---|---|---|---|")
        tot = []
        for j, L in enumerate(layers):
            f = f"{d}/L{L}.ids"
            if not os.path.exists(f):
                continue
            e = np.fromfile(f, np.int32).reshape(-1, k + 1)[:n, :k]
            m = min(n, len(e))
            same = (e[:m, :, None] == rt[:m, j, None, :])           # [pos][engine k][ref k]
            ov = same.any(2).sum(1) / k
            mass = (same.any(1) * rw[:m, j]).sum(1)
            r_top = rt[np.arange(m), j, np.argmax(rw[:m, j], 1)]
            e_w = np.fromfile(f"{d}/L{L}.w", np.float32).reshape(-1, k + 1)[:m, :k]
            e_top = e[np.arange(m), np.argmax(e_w, 1)]
            t1 = e_top == r_top
            tot.append((ov.mean(), mass.mean(), t1.mean()))
            if j % 5 == 0 or j == len(layers) - 1:
                print(f"| {L} | {ov.mean():.3f} | {mass.mean():.3f} | {t1.mean():.3f} |")
        t = np.array(tot)
        print(f"| mean | {t[:, 0].mean():.3f} | {t[:, 1].mean():.3f} | {t[:, 2].mean():.3f} |")


if __name__ == "__main__":
    main()
