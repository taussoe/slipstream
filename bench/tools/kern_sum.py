"""Kernel time summary scaled per unit of work from nsys cuda_gpu_kern_sum csv (stdin).
usage: nsys stats -q --report cuda_gpu_kern_sum --format csv rep | python kern_sum.py <units> [label] [top]"""
import csv
import sys

units = float(sys.argv[1]); label = sys.argv[2] if len(sys.argv) > 2 else "unit"
top = int(sys.argv[3]) if len(sys.argv) > 3 else 16
rows = [r for r in csv.reader(l for l in sys.stdin if l.strip())][1:]
tot = sum(float(r[1]) for r in rows)
print(f"total GPU {tot / 1e9:.2f} s -> {tot / 1e6 / units:.1f} ms per {label}")
for r in rows[:top]:
    print(f"{float(r[1]) / 1e6 / units:8.2f} ms/{label}  n={int(r[2]) / units:7.1f}  {r[8][:70]}")
