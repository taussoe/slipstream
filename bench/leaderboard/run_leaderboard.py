#!/usr/bin/env python3
"""Reproducible DGX Spark Inference Leaderboard runner (Slipstream vs vLLM / SGLang / TRT-LLM / llama.cpp).

Runs the exact same bench/spark_suite.py prompts against one or more OpenAI-compatible endpoints
and merges the results into a unified Markdown comparison table + JSON artifact.

Example:
    python3 bench/leaderboard/run_leaderboard.py \
        --target slipstream=http://127.0.0.1:8080:slipstream \
        --target vllm=http://127.0.0.1:8000:openai \
        --model Qwen4-35B-A3B --out-md bench/leaderboard/latest.md
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.abspath(os.path.join(HERE, "..", "spark_suite.py"))


def render_leaderboard(model, entries):
    lines = [
        f"# DGX Spark Inference Leaderboard — {model}",
        "",
        "| Engine | C1 code tok/s | C1 prose tok/s | C1 copy-edit tok/s | C4 agg tok/s | Prefill 8k tok/s | Interleave max gap ms | Prefix speedup | Slow-state? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, rep in entries:
        s = rep.get("suites") or {}
        c1 = s.get("decode_c1") or {}
        c4 = s.get("decode_c4") or {}
        pf = (s.get("prefill") or {}).get("8192") or {}
        il = s.get("interleave") or {}
        pc = s.get("prefix_cache") or {}

        def fmt(v, suffix=""):
            return f"{v:.1f}{suffix}" if isinstance(v, (int, float)) else "-"

        lines.append(
            f"| **{label}** "
            f"| {fmt((c1.get('code') or {}).get('decode_tok_s'))} "
            f"| {fmt((c1.get('prose') or {}).get('decode_tok_s'))} "
            f"| {fmt((c1.get('copy_edit') or {}).get('decode_tok_s'))} "
            f"| {fmt(c4.get('agg_tok_s'))} "
            f"| {fmt(pf.get('prefill_tok_s'))} "
            f"| {fmt(il.get('decode_max_gap_ms'))} "
            f"| {fmt(pc.get('ttft_speedup'), 'x')} "
            f"| {'YES' if rep.get('slow_state_warning') else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run reproducible DGX Spark head-to-head leaderboard")
    ap.add_argument("--target", action="append", required=True,
                    help="label=url[:slipstream|openai] (repeatable)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--suites", default="decode_c1,decode_c4,prefill,interleave,prefix_cache")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)

    entries = []
    with tempfile.TemporaryDirectory() as tmp:
        for idx, spec in enumerate(a.target):
            label, rest = spec.split("=", 1)
            if rest.endswith(":slipstream"):
                url, eng = rest[:-len(":slipstream")], "slipstream"
            elif rest.endswith(":openai"):
                url, eng = rest[:-len(":openai")], "openai"
            else:
                url, eng = rest, "openai"
            out_j = os.path.join(tmp, f"r{idx}.json")
            cmd = [sys.executable, SUITE, "--url", url, "--model", a.model, "--engine", eng,
                   "--suites", a.suites, "--reps", str(a.reps), "--out-json", out_j]
            print(f"[leaderboard] {label}: {' '.join(cmd)}", file=sys.stderr, flush=True)
            r = subprocess.run(cmd)
            if r.returncode != 0:
                sys.exit(r.returncode)
            entries.append((label, json.load(open(out_j))))

    md = render_leaderboard(a.model, entries)
    print(md)
    if a.out_md:
        with open(a.out_md, "w") as f:
            f.write(md + "\n")
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump({"model": a.model, "entries": dict(entries)}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
