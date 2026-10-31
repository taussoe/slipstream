"""Hybrid EXL3 overlay: tensors from <base> except those matching <spec>, which come from <donor> (same layer list / names).
spec: comma list of terms, each 'A-B' (layers), 'gu' / 'down' (projection), or 'A-B:gu' / 'A-B:down'.
    python exl3_hybrid.py base donor out spec
"""
import json, os, re, sys
import numpy as np

base, donor, out, spec = sys.argv[1:5]
terms = []
for t in spec.split(","):
    lr, _, pr = t.partition(":") if ":" in t else ((t, "", "") if t[0].isdigit() else ("", "", t))
    lo, hi = (int(x) for x in lr.split("-")) if lr else (0, 999)
    terms.append((lo, hi, pr))


def pick(name):
    m = re.match(r"L(\d+)\.mlp\.experts\.\d+\.(gate|up|down)\.", name)
    if not m:
        return False
    L, p = int(m.group(1)), m.group(2)
    return any(lo <= L <= hi and (not pr or (pr == "gu") == (p != "down")) for lo, hi, pr in terms)


ib, idn = (json.load(open(f"{d}/index.json")) for d in (base, donor))
assert set(ib["tensors"]) == set(idn["tensors"])
vb, vd = (np.memmap(f"{d}/weights.vbin", np.uint8, "r") for d in (base, donor))
os.makedirs(out, exist_ok=True)
f, off, idx, n = open(f"{out}/weights.vbin", "wb"), 0, {}, 0
for name, e in ib["tensors"].items():
    use = pick(name)
    e, v = (idn["tensors"][name], vd) if use else (e, vb)
    n += use
    pad = (-off) % 256
    if pad:
        f.write(b"\0" * pad); off += pad
    f.write(v[e["off"]:e["off"] + e["bytes"]].tobytes())
    idx[name] = dict(e, off=off); off += e["bytes"]
f.close()
json.dump(dict(ib, tensors=idx), open(f"{out}/index.json", "w"))
print(f"{out}: {n} donor tensors, {off / 1e9:.2f} GB")
