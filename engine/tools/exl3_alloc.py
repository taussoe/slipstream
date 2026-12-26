#!/usr/bin/env python3
"""1-pass Fisher / H_out sensitivity bit allocator over the Slipstream EXL3 ladder [2.0, 2.5, 3.0, 3.5, 4.0] bpw.

Replaces uniform per-layer widths or raw local L2 error with an exact greedy marginal-utility
allocator:

    delta_loss(m, b1 -> b2) = sensitivity(m) * (err(m, b1) - err(m, b2))
    cost(m, b1 -> b2)       = bytes_per_bit(m) * (b2 - b1) * weight(m)

where:
  * `sensitivity(m)` is the 1-pass Fisher diagonal / H_out importance (or calibrated routing energy),
  * `weight(m)` is 1.0 when optimizing `--optimize storage` (tight 64 GB / 128 GB 1-Spark fit)
    or `routing_traffic(m)` when optimizing `--optimize speed` (minimize DRAM bytes read per decode token).

Supports exact byte budgets via `--target-gb <GB>` (or `--sku 64gb|128gb|2x128gb` presets).
Standard library + numpy only.
"""
import argparse
import heapq
import json
import math
import sys

LADDER = (2.0, 2.5, 3.0, 3.5, 4.0)
# Empirically grounded relative MSE multipliers vs 4.0 bpw for EXL3 mcg (research/15 & bench/results)
# Half-integer steps follow the ~2^(-2*b) rate-distortion curve closely (within ~0.1 dB).
DEFAULT_ERR_RATIO = {
    4.0: 1.00,
    3.5: 1.95,
    3.0: 3.90,
    2.5: 8.10,
    2.0: 17.50,
}

# Practical resident weight budgets (GB) leaving room for KV cache, workspaces, and OS on DGX Spark UMA
SPARK_BUDGET_GB = {
    "64gb": 44.0,
    "128gb": 98.0,
    "2x128gb": 196.0,
    "4x128gb": 410.0,
}


def bpw_to_engine_code(bpw):
    """Map float bpw (2.0, 2.5, 3.0, 3.5, 4.0) to exl3::Mat::bits (2, 25, 3, 35, 4)."""
    m = {2.0: 2, 2.5: 25, 3.0: 3, 3.5: 35, 4.0: 4}
    key = round(float(bpw) * 2) / 2.0
    if key not in m:
        raise ValueError(f"unsupported bpw {bpw}; expected one of {LADDER}")
    return m[key]


def allocate_bits(items, target_bpw=None, target_gb=None, optimize="storage", ladder=LADDER):
    """Greedy Pareto-optimal bit allocation across matrices/experts.

    Each item in `items` is a dict:
      - name: str
      - numel: int (parameter count)
      - sensitivity: float (>= 0, Fisher / H_out importance * local base error at 4 bpw)
      - traffic: float (> 0, relative decode read frequency; default 1.0)
      - min_bpw: float (optional floor, e.g. 4.0 for massive-activation experts or attention)
      - max_bpw: float (optional ceiling, default ladder[-1])
      - err_by_bpw: dict[float, float] (optional measured error per bpw; else sensitivity * DEFAULT_ERR_RATIO[b])

    Returns dict with `assignments` ({name: bpw}), `engine_codes` ({name: int}), `mean_bpw`,
    `traffic_bpw`, `total_gb`, `total_loss`, and `histogram`.
    """
    ladder = tuple(sorted(float(b) for b in ladder))
    total_params = sum(int(it["numel"]) for it in items)
    if total_params <= 0:
        raise ValueError("items must have positive total numel")

    if target_gb is not None:
        budget_bits = float(target_gb) * 1e9 * 8.0
    elif target_bpw is not None:
        budget_bits = float(target_bpw) * total_params
    else:
        raise ValueError("specify target_bpw or target_gb")

    # Initialize every item at its minimum allowed bitrate
    idx = []
    cur_bits = 0.0
    bounds = []
    for it in items:
        lo_b = float(it.get("min_bpw", ladder[0]))
        hi_b = float(it.get("max_bpw", ladder[-1]))
        lo_i = next((k for k, b in enumerate(ladder) if b >= lo_b - 1e-9), len(ladder) - 1)
        hi_i = max(lo_i, max((k for k, b in enumerate(ladder) if b <= hi_b + 1e-9), default=lo_i))
        idx.append(lo_i)
        bounds.append((lo_i, hi_i))
        cur_bits += int(it["numel"]) * ladder[lo_i]

    def item_err(i, bi):
        it = items[i]
        b = ladder[bi]
        eb = it.get("err_by_bpw")
        if eb is not None and b in eb:
            return float(eb[b])
        if eb is not None and str(b) in eb:
            return float(eb[str(b)])
        return float(it.get("sensitivity", 1.0)) * DEFAULT_ERR_RATIO.get(b, 2.0 ** (2.0 * (4.0 - b)))

    def step_priority(i, bi):
        """Marginal loss reduction per weighted bit (negative for max-heap via heapq)."""
        it = items[i]
        db = ladder[bi + 1] - ladder[bi]
        d_loss = max(0.0, item_err(i, bi) - item_err(i, bi + 1))
        w = float(it.get("traffic", 1.0)) if optimize == "speed" else 1.0
        cost = int(it["numel"]) * db * max(w, 1e-9)
        return -(d_loss / max(cost, 1e-12))

    # Build priority queue of candidate single-step upgrades
    heap = []
    for i, (lo_i, hi_i) in enumerate(bounds):
        if lo_i < hi_i:
            heapq.heappush(heap, (step_priority(i, lo_i), i, lo_i))

    while heap and cur_bits < budget_bits:
        _, i, bi = heapq.heappop(heap)
        if idx[i] != bi:
            continue
        db = ladder[bi + 1] - ladder[bi]
        add_bits = int(items[i]["numel"]) * db
        if cur_bits + add_bits > budget_bits + 1e-6:
            # Skip items too large for remaining budget and continue checking smaller ones
            continue
        idx[i] = bi + 1
        cur_bits += add_bits
        if bi + 1 < bounds[i][1]:
            heapq.heappush(heap, (step_priority(i, bi + 1), i, bi + 1))

    assignments = {}
    engine_codes = {}
    hist = {}
    total_loss = 0.0
    traffic_num = 0.0
    traffic_den = 0.0
    for i, it in enumerate(items):
        b = ladder[idx[i]]
        name = it["name"]
        assignments[name] = b
        engine_codes[name] = bpw_to_engine_code(b)
        hist[str(b)] = hist.get(str(b), 0) + 1
        total_loss += item_err(i, idx[i])
        tr = float(it.get("traffic", 1.0)) * int(it["numel"])
        traffic_num += b * tr
        traffic_den += tr

    return {
        "optimize": optimize,
        "mean_bpw": round(cur_bits / total_params, 4),
        "traffic_bpw": round(traffic_num / max(1e-12, traffic_den), 4),
        "total_gb": round(cur_bits / 8.0 / 1e9, 3),
        "budget_gb": round(budget_bits / 8.0 / 1e9, 3),
        "total_loss": total_loss,
        "histogram": hist,
        "assignments": assignments,
        "engine_codes": engine_codes,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream Fisher / H_out EXL3 bit allocator")
    ap.add_argument("--input", required=True, help="JSON file containing list of tensor/expert descriptors")
    ap.add_argument("--target-bpw", type=float, default=None)
    ap.add_argument("--target-gb", type=float, default=None)
    ap.add_argument("--sku", choices=list(SPARK_BUDGET_GB), default=None, help="use DGX Spark preset weight budget")
    ap.add_argument("--optimize", choices=["storage", "speed"], default="storage")
    ap.add_argument("--out", default="", help="write allocation plan JSON to this path")
    a = ap.parse_args(argv)

    with open(a.input) as f:
        items = json.load(f)
    tgb = a.target_gb if a.target_gb is not None else (SPARK_BUDGET_GB[a.sku] if a.sku else None)
    plan = allocate_bits(items, target_bpw=a.target_bpw, target_gb=tgb, optimize=a.optimize)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(plan, f, indent=2)
    summary = {k: v for k, v in plan.items() if k not in ("assignments", "engine_codes")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
