"""Prefix cache under several conversations (live server): does a conversation that waits keep its snapshot while
another one keeps sending turns?  python3 prefix_share.py [url] [model] [b_turns]

Conversation A sends one turn, conversation B then sends b_turns turns (each a new snapshot), then A its next turn.
Every prompt is past VE_SNAP_MIN (8192 tokens), so each turn restores the previous one's snapshot point. With the
snapshot pool shared by plain LRU (8 snapshots for 4 slots) A's second turn was a full re-prefill once B had sent ~8
turns (Glyph 2026-10-13: an agent session waiting on a long reply or a tool); each slot's share keeps it.
"""
import json
import random
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "GLM-5.3-Flash"
B_TURNS = int(sys.argv[3]) if len(sys.argv) > 3 else 12


def filler(seed, words):
    r = random.Random(seed)
    vocab = ["river", "stone", "lamp", "orbit", "cedar", "quartz", "harbor", "violet", "signal", "meadow", "copper",
             "lantern", "glacier", "pepper", "falcon", "marble", "thunder", "willow", "ember", "canyon"]
    return " ".join(r.choice(vocab) for _ in range(words))


def ask(msgs):
    body = {"model": MODEL, "messages": msgs, "max_tokens": 8, "temperature": 0, "reasoning_effort": "low"}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    u = d["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return d["choices"][0]["message"].get("content") or "", u["prompt_tokens"], cached, time.time() - t0


def conv(seed):
    return [{"role": "system", "content": "Notes:\n" + filler(seed, 9000)}]


A, B = conv(1), conv(2)
fails = 0
for name, c, turns in (("A", A, 1), ("B", B, B_TURNS), ("A", A, 1)):
    for t in range(turns):
        c.append({"role": "user", "content": f"Turn {len(c)}: {filler(len(c) * 7 + len(name), 60)} -- reply with one word."})
        text, n, cached, dt = ask(c)
        c.append({"role": "assistant", "content": text})
        prev = len(c) > 3
        ok = cached > 0 or not prev
        fails += not ok
        print(f"{name} turn {len(c) // 2}: prompt {n} cached {cached} ({dt:.1f} s){'' if ok else '  <- MISS'}", flush=True)
print("PASS" if fails == 0 else f"FAIL: {fails} misses")
sys.exit(fails > 0)
