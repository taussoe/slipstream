#!/usr/bin/env python3
"""Reproducible DGX Spark benchmark suite for Slipstream (and any OpenAI-compatible engine).

Measures single-stream decode (structured, prose, code, json, copy_edit), 4-stream concurrency,
cold prefill sweep, concurrent prefill/decode interleaving (max decode silence gap + ITL p99),
and prefix-cache warm vs. cold TTFT. Flags GB10 slow-state contamination automatically from
Slipstream telemetry.

Examples:
    python3 bench/spark_suite.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
    python3 bench/spark_suite.py --model DeepSeek-V4.1-Flash --suites decode_c1,decode_c4,prefill --out-json baseline.json
    python3 bench/spark_suite.py --model Qwen4-35B-A3B --compare baseline.json
    python3 bench/spark_suite.py --url http://127.0.0.1:8000 --engine openai --model Qwen4-35B-A3B

Standard library only (no pip installs required).
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

COPY_SRC = """\
class RingBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf = [None] * capacity
        self._head = 0
        self._tail = 0
        self._size = 0

    def push(self, item):
        if self._size == len(self._buf):
            self._head = (self._head + 1) % len(self._buf)
        else:
            self._size += 1
        self._buf[self._tail] = item
        self._tail = (self._tail + 1) % len(self._buf)

    def pop(self):
        if self._size == 0:
            raise IndexError("pop from empty RingBuffer")
        item = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % len(self._buf)
        self._size -= 1
        return item

    def __len__(self):
        return self._size
"""

DECODE_PROMPTS = {
    "structured": "List 40 European capitals, one per line, each with its country and a short one-line fact.",
    "prose": "Write a thoughtful, detailed essay about the history of lighthouses and the engineers who built them.",
    "code": "Write a complete Python module implementing a priority task scheduler with retries, exponential backoff, timeouts, and structured logging.",
    "json": "Return a JSON array of 20 realistic synthetic server inventory records, each with id, hostname, region, cpu_cores, ram_gb, nvme_tb, status, and tags.",
    "copy_edit": (
        "Rewrite the following Python class verbatim, changing ONLY two things: "
        "(1) add a `peek()` method returning the oldest item without removing it, and "
        "(2) add a `clear()` method resetting the buffer. Keep all other lines identical.\n\n```python\n"
        + COPY_SRC
        + "```\n"
    ),
}

FILLER_SENTENCE = (
    "Distributed inference systems balance memory bandwidth, KV cache residency, tensor-parallel latency, "
    "and speculative verification across heterogeneous workloads on unified-memory accelerators. "
)


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def make_long_prompt(target_tokens, nonce):
    """Build a deterministic prompt of approximately `target_tokens` tokens (bypassing prefix cache via nonce)."""
    # ~1.35 tokens/word on typical English prose; ~26 tokens per FILLER_SENTENCE repetition
    reps = max(1, int(target_tokens / 26))
    body = f"[bench-nonce:{nonce}] Summarize the core systems tradeoff described below in one sentence.\n\n"
    chunks = [f"[{i:05d}] {FILLER_SENTENCE}" for i in range(reps)]
    return body + "".join(chunks)


def http_get_json(url, headers=None, timeout=3.0):
    try:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def stream_chat(url, model, prompt, max_tokens=256, temperature=0.0, seed=42, ignore_eos=True,
                thinking=False, engine="slipstream", headers=None, timeout=1800, system=None):
    """Send a streaming /v1/chat/completions request and collect exact TTFT, ITL percentiles, and usage."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if engine == "slipstream":
        body["ignore_eos"] = ignore_eos
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), hdrs)

    t0 = time.perf_counter()
    first_t = None
    chunk_times = []
    usage = {}
    slip = {}
    content_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                evt = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "error" in evt:
                raise RuntimeError(f"server error: {evt['error']}")
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("slipstream"):
                slip = evt["slipstream"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    chunk_times.append(now)
                    content_chunks += 1

    t1 = time.perf_counter()
    ttft_s = (first_t - t0) if first_t is not None else (t1 - t0)
    decode_s = max(1e-6, (t1 - first_t)) if first_t is not None else max(1e-6, t1 - t0)
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1e3 for i in range(1, len(chunk_times))]
    comp_toks = int(usage.get("completion_tokens") or slip.get("new_tokens") or content_chunks)
    prompt_toks = int(usage.get("prompt_tokens") or slip.get("prompt_tokens") or 0)
    cached_toks = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or slip.get("cached_tokens") or 0)
    # Prefer engine decode_s when available for exact decode rate (excludes SSE buffering)
    eng_dec_s = float(slip.get("decode_s") or 0.0)
    tok_s = comp_toks / (eng_dec_s if eng_dec_s > 0 else decode_s) if comp_toks > 0 else 0.0
    drafted = float(slip.get("drafted") or 0.0)
    accepted = float(slip.get("accepted") or 0.0)

    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_s * 1e3, 1),
        "wall_s": round(t1 - t0, 3),
        "decode_tok_s": round(tok_s, 1),
        "itl_p50_ms": round(percentile(itls_ms, 50), 1),
        "itl_p95_ms": round(percentile(itls_ms, 95), 1),
        "itl_p99_ms": round(percentile(itls_ms, 99), 1),
        "max_gap_ms": round(max(itls_ms) if itls_ms else 0.0, 1),
        "accept_rate": round(accepted / drafted, 3) if drafted > 0 else None,
        "eff_gb_s": slip.get("eff_gb_s"),
        "slow_state": bool(slip.get("slow_state", False)),
        "slow_steps": int(slip.get("slow_steps") or 0),
    }


def run_decode_c1(args, headers):
    results = {}
    for kind, prompt in DECODE_PROMPTS.items():
        runs = []
        for rep in range(args.reps):
            r = stream_chat(args.url, args.model, prompt, max_tokens=args.max_tokens,
                            temperature=args.temperature, seed=100 + rep,
                            engine=args.engine, headers=headers)
            runs.append(r)
        med_tok_s = round(statistics.median(r["decode_tok_s"] for r in runs), 1)
        med_ttft = round(statistics.median(r["ttft_ms"] for r in runs), 1)
        med_p99 = round(statistics.median(r["itl_p99_ms"] for r in runs), 1)
        accs = [r["accept_rate"] for r in runs if r["accept_rate"] is not None]
        gbs = [r["eff_gb_s"] for r in runs if r.get("eff_gb_s")]
        results[kind] = {
            "decode_tok_s": med_tok_s,
            "ttft_ms": med_ttft,
            "itl_p99_ms": med_p99,
            "accept_rate": round(statistics.median(accs), 3) if accs else None,
            "eff_gb_s": round(statistics.median(gbs), 1) if gbs else None,
            "slow_contaminated": any(r["slow_state"] or r["slow_steps"] > 0 for r in runs),
            "runs": runs,
        }
    return results


def run_decode_c4(args, headers):
    kinds = ["structured", "prose", "code", "json"]
    waves = []
    for w in range(args.reps):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(stream_chat, args.url, args.model, DECODE_PROMPTS[k], args.max_tokens,
                              args.temperature, 200 + 10 * w + i, True, False, args.engine, headers)
                    for i, k in enumerate(kinds)]
            outs = [f.result() for f in futs]
        wall = max(1e-6, time.perf_counter() - t0)
        tot = sum(o["completion_tokens"] for o in outs)
        waves.append({
            "agg_tok_s": round(tot / wall, 1),
            "per_stream_tok_s": round(tot / wall / 4.0, 1),
            "itl_p99_ms": round(max(o["itl_p99_ms"] for o in outs), 1),
            "slow_contaminated": any(o["slow_state"] or o["slow_steps"] > 0 for o in outs),
        })
    return {
        "agg_tok_s": round(statistics.median(w["agg_tok_s"] for w in waves), 1),
        "per_stream_tok_s": round(statistics.median(w["per_stream_tok_s"] for w in waves), 1),
        "itl_p99_ms": round(statistics.median(w["itl_p99_ms"] for w in waves), 1),
        "slow_contaminated": any(w["slow_contaminated"] for w in waves),
        "waves": waves,
    }


def run_prefill(args, headers):
    out = {}
    lens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
    for n in lens:
        nonce = f"pf-{n}-{int(time.time() * 1000)}"
        prompt = make_long_prompt(n, nonce)
        r = stream_chat(args.url, args.model, prompt, max_tokens=16, temperature=0.0, seed=7,
                        ignore_eos=True, engine=args.engine, headers=headers)
        pt = r["prompt_tokens"] or n
        ttft_s = max(1e-6, r["ttft_ms"] / 1e3)
        out[str(n)] = {
            "prompt_tokens": pt,
            "ttft_ms": r["ttft_ms"],
            "prefill_tok_s": round(pt / ttft_s, 1),
            "cached_tokens": r["cached_tokens"],
        }
    return out


def run_interleave(args, headers):
    """Run an active decode stream while injecting a long uncached prefill on a second stream."""
    long_prompt = make_long_prompt(args.interleave_len, f"il-{int(time.time() * 1000)}")
    with cf.ThreadPoolExecutor(2) as ex:
        f_dec = ex.submit(stream_chat, args.url, args.model, DECODE_PROMPTS["prose"], max(args.max_tokens, 384),
                          args.temperature, 301, True, False, args.engine, headers)
        time.sleep(0.6)
        f_pf = ex.submit(stream_chat, args.url, args.model, long_prompt, 16, 0.0, 302,
                         True, False, args.engine, headers)
        dec = f_dec.result()
        pf = f_pf.result()
    return {
        "prefill_tokens": pf["prompt_tokens"] or args.interleave_len,
        "prefill_ttft_ms": pf["ttft_ms"],
        "decode_tok_s": dec["decode_tok_s"],
        "decode_max_gap_ms": dec["max_gap_ms"],
        "decode_itl_p99_ms": dec["itl_p99_ms"],
    }


def run_prefix_cache(args, headers):
    doc = make_long_prompt(args.prefix_len, f"pc-{int(time.time() * 1000)}")
    cold = stream_chat(args.url, args.model, "Summarize the system telemetry document in one sentence.",
                       max_tokens=16, temperature=0.0, seed=401, ignore_eos=True,
                       engine=args.engine, headers=headers, system=doc)
    warm = stream_chat(args.url, args.model, "List the three main metrics mentioned in the system document.",
                       max_tokens=16, temperature=0.0, seed=402, ignore_eos=True,
                       engine=args.engine, headers=headers, system=doc)
    speedup = round(cold["ttft_ms"] / max(1.0, warm["ttft_ms"]), 2)
    return {
        "prompt_tokens": cold["prompt_tokens"],
        "cold_ttft_ms": cold["ttft_ms"],
        "warm_ttft_ms": warm["ttft_ms"],
        "warm_cached_tokens": warm["cached_tokens"],
        "ttft_speedup": speedup,
    }


def pct_delta(new, old, lower_is_better=False):
    if new is None or old is None or old == 0:
        return ""
    d = (new - old) / abs(old) * 100.0
    sign = "+" if d >= 0 else ""
    mark = ""
    if abs(d) >= 2.0:
        good = (d < 0) if lower_is_better else (d > 0)
        mark = " ✓" if good else " !"
    return f" ({sign}{d:.1f}%{mark})"


def format_markdown(report, baseline=None):
    lines = [
        f"# Slipstream Spark Suite — {report['model']}",
        f"- Date: `{report['timestamp']}` · Endpoint: `{report['url']}` · Engine: `{report['engine']}`",
    ]
    if report.get("slow_state_warning"):
        lines.append("> **WARNING:** GB10 slow state was detected during this run — treat throughput numbers as contaminated!")
    lines.append("")

    base_s = (baseline or {}).get("suites", {})
    suites = report["suites"]

    if "decode_c1" in suites:
        lines += [
            "## Single-stream decode (C1)",
            "| prompt | decode tok/s | TTFT ms | ITL p99 ms | accept | eff GB/s | slow |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        b_c1 = base_s.get("decode_c1", {})
        for k, v in suites["decode_c1"].items():
            bv = b_c1.get(k, {})
            acc = f"{v['accept_rate'] * 100:.0f}%" if v["accept_rate"] is not None else "-"
            gbs = f"{v['eff_gb_s']:.0f}" if v.get("eff_gb_s") else "-"
            lines.append(
                f"| {k} | {v['decode_tok_s']:.1f}{pct_delta(v['decode_tok_s'], bv.get('decode_tok_s'))} "
                f"| {v['ttft_ms']:.0f}{pct_delta(v['ttft_ms'], bv.get('ttft_ms'), True)} "
                f"| {v['itl_p99_ms']:.1f}{pct_delta(v['itl_p99_ms'], bv.get('itl_p99_ms'), True)} "
                f"| {acc} | {gbs} | {'YES' if v['slow_contaminated'] else 'no'} |"
            )
        lines.append("")

    if "decode_c4" in suites:
        v = suites["decode_c4"]
        bv = base_s.get("decode_c4", {})
        lines += [
            "## Concurrent decode (C4)",
            "| aggregate tok/s | per-stream tok/s | ITL p99 ms | slow |",
            "|---:|---:|---:|---|",
            f"| {v['agg_tok_s']:.1f}{pct_delta(v['agg_tok_s'], bv.get('agg_tok_s'))} "
            f"| {v['per_stream_tok_s']:.1f} | {v['itl_p99_ms']:.1f}{pct_delta(v['itl_p99_ms'], bv.get('itl_p99_ms'), True)} "
            f"| {'YES' if v['slow_contaminated'] else 'no'} |",
            "",
        ]

    if "prefill" in suites:
        lines += [
            "## Cold prefill sweep",
            "| target | actual tokens | TTFT ms | prefill tok/s | cached |",
            "|---:|---:|---:|---:|---:|",
        ]
        b_pf = base_s.get("prefill", {})
        for k, v in suites["prefill"].items():
            bv = b_pf.get(k, {})
            lines.append(
                f"| {k} | {v['prompt_tokens']} | {v['ttft_ms']:.0f}{pct_delta(v['ttft_ms'], bv.get('ttft_ms'), True)} "
                f"| {v['prefill_tok_s']:.0f}{pct_delta(v['prefill_tok_s'], bv.get('prefill_tok_s'))} | {v['cached_tokens']} |"
            )
        lines.append("")

    if "interleave" in suites:
        v = suites["interleave"]
        bv = base_s.get("interleave", {})
        lines += [
            "## Concurrent prefill/decode interleaving",
            "| injected prompt | prefill TTFT ms | decode tok/s | max decode gap ms | decode ITL p99 ms |",
            "|---:|---:|---:|---:|---:|",
            f"| {v['prefill_tokens']} | {v['prefill_ttft_ms']:.0f} | {v['decode_tok_s']:.1f} "
            f"| {v['decode_max_gap_ms']:.0f}{pct_delta(v['decode_max_gap_ms'], bv.get('decode_max_gap_ms'), True)} "
            f"| {v['decode_itl_p99_ms']:.1f}{pct_delta(v['decode_itl_p99_ms'], bv.get('decode_itl_p99_ms'), True)} |",
            "",
        ]

    if "prefix_cache" in suites:
        v = suites["prefix_cache"]
        lines += [
            "## Prefix cache hit",
            "| prompt tokens | cold TTFT ms | warm TTFT ms | cached tokens | TTFT speedup |",
            "|---:|---:|---:|---:|---:|",
            f"| {v['prompt_tokens']} | {v['cold_ttft_ms']:.0f} | {v['warm_ttft_ms']:.0f} "
            f"| {v['warm_cached_tokens']} | {v['ttft_speedup']:.2f}x |",
            "",
        ]

    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream reproducible DGX Spark benchmark suite")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=["slipstream", "openai"], default="slipstream")
    ap.add_argument("--suites", default="decode_c1,decode_c4,prefill,interleave,prefix_cache",
                    help="comma-separated subset of suites to run")
    ap.add_argument("--reps", type=int, default=2, help="repetitions per decode benchmark (median reported)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--prefill-lens", default="2048,8192,32768")
    ap.add_argument("--interleave-len", type=int, default=16384)
    ap.add_argument("--prefix-len", type=int, default=8192)
    ap.add_argument("--api-key", default=os.environ.get("SLIPSTREAM_API_KEY", ""))
    ap.add_argument("--out-json", default="", help="write full JSON report to this path")
    ap.add_argument("--out-md", default="", help="write Markdown report to this path")
    ap.add_argument("--compare", default="", help="compare against an earlier JSON baseline")
    a = ap.parse_args(argv)

    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    # Warm up model & ensure it is loaded before timing
    stream_chat(a.url, a.model, "Say hello in one word.", max_tokens=8, temperature=0.0, seed=0,
                ignore_eos=False, engine=a.engine, headers=headers)

    telem_before = http_get_json(a.url.rstrip("/") + "/telemetry", headers) if a.engine == "slipstream" else None
    requested = [s.strip() for s in a.suites.split(",") if s.strip()]
    runners = {
        "decode_c1": run_decode_c1,
        "decode_c4": run_decode_c4,
        "prefill": run_prefill,
        "interleave": run_interleave,
        "prefix_cache": run_prefix_cache,
    }
    suites = {}
    for name in requested:
        if name not in runners:
            sys.exit(f"Unknown suite '{name}'. Valid: {', '.join(runners)}")
        print(f"[spark_suite] running {name} ...", file=sys.stderr, flush=True)
        suites[name] = runners[name](a, headers)

    telem_after = http_get_json(a.url.rstrip("/") + "/telemetry", headers) if a.engine == "slipstream" else None
    slow_warn = False
    if "decode_c1" in suites and any(v["slow_contaminated"] for v in suites["decode_c1"].values()):
        slow_warn = True
    if "decode_c4" in suites and suites["decode_c4"]["slow_contaminated"]:
        slow_warn = True
    if telem_after and telem_after.get("slow_state"):
        slow_warn = True

    report = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "url": a.url,
        "model": a.model,
        "engine": a.engine,
        "params": {"reps": a.reps, "max_tokens": a.max_tokens, "temperature": a.temperature},
        "slow_state_warning": slow_warn,
        "telemetry_before": telem_before,
        "telemetry_after": telem_after,
        "suites": suites,
    }
    baseline = json.load(open(a.compare)) if a.compare else None
    md = format_markdown(report, baseline)
    print(md)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(report, f, indent=2)
    if a.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_md)), exist_ok=True)
        with open(a.out_md, "w") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
