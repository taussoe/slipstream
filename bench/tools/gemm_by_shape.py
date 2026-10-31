"""Aggregate fp4_gemm_dense kernel time by grid size (= output rows / 16) from an nsys cuda_gpu_trace csv.
usage: python gemm_by_shape.py trace.csv steps [R]"""
import collections
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
steps = int(sys.argv[2])
R = sys.argv[3] if len(sys.argv) > 3 else "1"
agg = collections.defaultdict(lambda: [0, 0.0])
for r in rows:
    if f"fp4_gemm_dense<(int){R}>" not in r["Name"]:
        continue
    agg[int(r["GrdX"])][0] += 1
    agg[int(r["GrdX"])][1] += float(r["Duration (ns)"])
print(f"{'N rows':>8} {'calls/step':>10} {'us/call':>8} {'ms/step':>8}")
tot = 0
for g, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{g * 16:8d} {c / steps:10.1f} {t / c / 1e3:8.1f} {t / steps / 1e6:8.2f}")
    tot += t / steps / 1e6
print("total ms/step", round(tot, 2))
