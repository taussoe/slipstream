#!/usr/bin/env python3
"""Automated performance & quality regression gate for Slipstream (`slipstream bench --gate`).

Runs quality checks (JSON tool call + 4K/32K needle retrieval via `slipstream_quant.py eval`),
single-stream & concurrent decode + cold prefill sweep (`spark_suite.py`), and 16-way concurrent
Code & Chat benchmarks (greedy + sampled temp=0.7), then enforces every metric against
`bench/gate_baselines.json` so no engine change can silently regress speed or quality.

Standard library only.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

C16_CODE = [
    f"Write a complete Python implementation #{i} of a B-tree with insert, delete, search, range scan, and unit tests. Output only code."
    for i in range(16)
]
C16_CHAT = [
    f"Explain in clear paragraphs the history and design trade-offs of {topic}."
    for topic in [
        "distributed consensus", "high-speed rail", "submarine cables", "solid-state batteries",
        "LEO constellations", "register allocation", "photolithography", "modern cryptography",
        "ocean thermal energy", "gene editing", "marine navigation", "pumped hydro",
        "air traffic control", "quantum error correction", "agriculture sensors", "geothermal drilling",
    ]
]


def run_c16(url, model, prompts, temp, max_tokens=512, effort="low"):
    endpoint = url.rstrip("/") + "/v1/chat/completions"

    def one(prompt):
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temp,
            "reasoning_effort": effort,
        }).encode()
        req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            d = json.loads(resp.read().decode())
        return d.get("usage", {}).get("completion_tokens", 0)

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        toks = list(ex.map(one, prompts))
    dt = max(time.perf_counter() - t0, 1e-9)
    return round(sum(toks) / dt, 1), round(dt, 2), sum(toks)


def run_quant_eval(url, model, needle_tokens):
    cmd = [
        sys.executable, os.path.join(ROOT, "engine", "tools", "slipstream_quant.py"),
        "eval", "--endpoint", url, "--model", model, "--needle-tokens", str(needle_tokens),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {"passed": False, "error": (r.stderr or r.stdout).strip()[-400:]}
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"passed": False, "error": r.stdout[-400:]}


def run_spark_suite(url, model, suites, prefill_lens):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = tf.name
    try:
        cmd = [
            sys.executable, os.path.join(HERE, "spark_suite.py"),
            "--url", url, "--model", model,
            "--suites", suites, "--prefill-lens", prefill_lens,
            "--out-json", out_path,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"spark_suite failed: {(r.stderr or r.stdout).strip()[-500:]}")
        with open(out_path) as f:
            return json.load(f)
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def check_metric(checks, name, actual, floor, higher_is_better=True):
    ok = (actual >= floor) if higher_is_better else (actual <= floor)
    checks.append({
        "metric": name,
        "actual": actual,
        "threshold": floor,
        "op": ">=" if higher_is_better else "<=",
        "passed": bool(ok),
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream automated performance & quality regression gate")
    ap.add_argument("--gate", action="store_true", help="enforce baseline thresholds and exit non-zero on regression")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Slipstream HTTP endpoint")
    ap.add_argument("--model", default="Muse-Glimmer-1.5-30B", help="Served model name")
    ap.add_argument("--baseline", default=os.path.join(HERE, "gate_baselines.json"), help="Baseline thresholds JSON")
    ap.add_argument("--quick", action="store_true", help="Fast gate: 4K quant eval + C1 + 4K/32K prefill (skip 32K needle & C16)")
    ap.add_argument("--out-json", default="", help="Optional path to save JSON report")
    a = ap.parse_args(argv)

    with open(a.baseline) as f:
        baselines = json.load(f)
    base = baselines.get(a.model, {})

    report = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "url": a.url,
        "model": a.model,
        "quick": a.quick,
        "metrics": {},
        "checks": [],
        "passed": True,
    }

    print(f"[gate] model={a.model} url={a.url} mode={'quick' if a.quick else 'full'}", flush=True)

    # 1. Quality checks (JSON tool call + 4K & 32K needle retrieval)
    q4 = run_quant_eval(a.url, a.model, 4096)
    report["metrics"]["quant_eval_4k"] = q4
    if base.get("require_quant_eval", True):
        check_metric(report["checks"], "quant_eval_4k", int(bool(q4.get("passed"))), 1)

    if not a.quick:
        q32 = run_quant_eval(a.url, a.model, 32768)
        report["metrics"]["quant_eval_32k"] = q32
        if base.get("require_quant_eval", True):
            check_metric(report["checks"], "quant_eval_32k", int(bool(q32.get("passed"))), 1)

    # 2. Spark Suite (C1, C4, cold prefill 4K/32K)
    suites = "decode_c1,prefill" if a.quick else "decode_c1,decode_c4,prefill"
    ss = run_spark_suite(a.url, a.model, suites, "4096,32768")
    report["metrics"]["spark_suite"] = ss
    ss_suites = ss.get("suites", ss)

    c1_map = ss_suites.get("decode_c1", {})
    slow_count = sum(1 for v in c1_map.values() if isinstance(v, dict) and v.get("slow_contaminated"))
    for pname, bkey in (("code", "c1_code_tok_s"), ("copy_edit", "c1_copy_edit_tok_s"), ("json", "c1_json_tok_s")):
        if pname in c1_map and bkey in base:
            check_metric(report["checks"], bkey, round(c1_map[pname]["decode_tok_s"], 1), base[bkey])

    if "decode_c4" in ss_suites and "c4_agg_tok_s" in base:
        c4 = ss_suites["decode_c4"]
        if c4.get("slow_contaminated"):
            slow_count += 1
        check_metric(report["checks"], "c4_agg_tok_s", round(c4["agg_tok_s"], 1), base["c4_agg_tok_s"])

    pf_map = ss_suites.get("prefill", {})
    if "4096" in pf_map and "prefill_4k_http_tok_s" in base:
        check_metric(report["checks"], "prefill_4k_http_tok_s", round(pf_map["4096"]["prefill_tok_s"], 1), base["prefill_4k_http_tok_s"])
    if "32768" in pf_map and "prefill_32k_http_tok_s" in base:
        check_metric(report["checks"], "prefill_32k_http_tok_s", round(pf_map["32768"]["prefill_tok_s"], 1), base["prefill_32k_http_tok_s"])
    if "max_slow_episodes" in base:
        check_metric(report["checks"], "slow_episodes", slow_count, base["max_slow_episodes"], higher_is_better=False)

    # 3. 16-way concurrent Code & Chat (full gate)
    if not a.quick:
        c16_res = {}
        for key, prompts, temp in (
            ("c16_code_greedy_agg_tok_s", C16_CODE, 0.0),
            ("c16_code_sampled_agg_tok_s", C16_CODE, 0.7),
            ("c16_chat_greedy_agg_tok_s", C16_CHAT, 0.0),
            ("c16_chat_sampled_agg_tok_s", C16_CHAT, 0.7),
        ):
            tps, dt, toks = run_c16(a.url, a.model, prompts, temp, 512)
            c16_res[key] = {"agg_tok_s": tps, "wall_s": dt, "tokens": toks}
            if key in base:
                check_metric(report["checks"], key, tps, base[key])
        report["metrics"]["c16"] = c16_res

    report["passed"] = all(c["passed"] for c in report["checks"])
    print("\n=== Slipstream Regression Gate Summary ===")
    for c in report["checks"]:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"  [{tag}] {c['metric']:30s} {c['actual']:>8} {c['op']} {c['threshold']}")
    print(f"Overall: {'PASS' if report['passed'] else 'FAIL'}")

    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(report, f, indent=2)
    return 0 if (report["passed"] or not a.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
