"""Decode throughput against the number of concurrent streams (live server):

    python3 concurrency.py [--url http://localhost:18888] [--model Qwen3.8-27B] [--streams 1,2,4,8,16] [--waves 2]

A wave sends C chat requests at once (thinking off, the model's sampling defaults, max_tokens 400 with ignore_eos, so
every stream decodes 400 tokens); aggregate = all completion tokens / the wave's wall time, per stream = aggregate / C.
Three request types: structured (a list), prose and code. The median wave of each cell is printed.
"""
import argparse
import concurrent.futures as cf
import json
import statistics
import time
import urllib.request

PROMPTS = {
    "structured": "List 40 European capitals, one per line, each with its country and a one-line fact.",
    "prose": "Write a long, thoughtful essay about the history of lighthouses and the people who kept them.",
    "code": "Write a complete Python module that implements a priority task scheduler with retries, timeouts and logging.",
}


def one(url, model, prompt, seed):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "ignore_eos": True,
            "seed": seed, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    return d["usage"]["completion_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18888")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--streams", default="1,2,4,8,16")
    ap.add_argument("--waves", type=int, default=2)
    a = ap.parse_args()
    one(a.url, a.model, "Say hi.", 0)   # loaded and warm
    print("| type | streams | aggregate tok/s | per stream tok/s |")
    print("|---|---|---|---|")
    for kind, prompt in PROMPTS.items():
        for c in map(int, a.streams.split(",")):
            aggs = []
            for w in range(a.waves):
                t0 = time.time()
                with cf.ThreadPoolExecutor(c) as ex:
                    toks = list(ex.map(lambda i: one(a.url, a.model, prompt, 1000 * w + i), range(c)))
                aggs.append(sum(toks) / (time.time() - t0))
            agg = statistics.median(aggs)
            print(f"| {kind} | {c} | {agg:.1f} | {agg / c:.1f} |", flush=True)


if __name__ == "__main__":
    main()
