"""Per-kernel GPU time per decode step for R=1 vs R=8 from an nsys cuda_gpu_trace csv of `vrun --step-cost`
(steps are delimited by argmax_rows launches; 3 warm-up + 20 timed steps per R = 1..8 after prefill).
usage: python step_delta.py trace.csv"""
import collections
import csv
import re
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
steps, cur = [], []
for r in rows:
    if "argmax_rows" in r["Name"]:
        steps.append(cur); cur = []
    else:
        cur.append(r)
nprefill = len(steps) - 8 * 23
tot = {}
for R in (1, 8):
    sel = steps[nprefill + (R - 1) * 23 + 3: nprefill + (R - 1) * 23 + 23]
    agg = collections.defaultdict(float)
    for st in sel:
        for r in st:
            key = re.sub(r"<.*?>", "<>", r["Name"].split("(")[0])
            agg[key] += float(r["Duration (ns)"]) / 1e3 / len(sel)
    tot[R] = agg
keys = sorted(set(tot[1]) | set(tot[8]), key=lambda k: -(tot[8].get(k, 0) - tot[1].get(k, 0)))
print(f"{'kernel':44s} {'R=1 us':>9} {'R=8 us':>9} {'delta':>9}")
for k in keys[:16]:
    print(f"{k[:44]:44s} {tot[1].get(k, 0):9.0f} {tot[8].get(k, 0):9.0f} {tot[8].get(k, 0) - tot[1].get(k, 0):9.0f}")
print("sum us/step", round(sum(tot[1].values())), round(sum(tot[8].values())))
