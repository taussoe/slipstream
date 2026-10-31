"""A conversation whose slot other requests use in between (the Glyph log of 2026-10-22): does its next turn restore
or prefill?  python3 prefix_churn.py [url] [model] [--restart-cmd CMD]

Conversation A grows over 4 turns to ~60k tokens. Then one ~5k request and four ~7.4k requests at once (more
requests than GLM's 4 slots), then A's next turn. With the cache owned by slots, A's slot is taken and the turn
prefills everything; with the cache owned by the KV pool it restores. --restart-cmd: then run CMD (a server restart),
wait for the server, and send A's turn again (the disk tier: it restores from disk). Prints per measured turn the
prompt and cached tokens and the time to its first token (max_tokens 1).
"""
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request

argv = sys.argv[1:]
RESTART = None
if "--restart-cmd" in argv:
    i = argv.index("--restart-cmd")
    RESTART = argv[i + 1]
    del argv[i:i + 2]
URL = argv[0] if argv else "http://localhost:8080/v1/chat/completions"
MODEL = argv[1] if len(argv) > 1 else "GLM-5.3-Flash"


def filler(seed, words):
    r = random.Random(seed)
    vocab = ["river", "stone", "lamp", "orbit", "cedar", "quartz", "harbor", "violet", "signal", "meadow", "copper",
             "lantern", "glacier", "pepper", "falcon", "marble", "thunder", "willow", "ember", "canyon"]
    return " ".join(r.choice(vocab) for _ in range(words))


def ask(msgs, max_tokens=1):
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low"}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    u = d["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return d["choices"][0]["message"].get("content") or "", u["prompt_tokens"], cached, time.time() - t0


def wait_ready():
    base = URL.split("/v1/")[0]
    for _ in range(600):
        try:
            urllib.request.urlopen(base + "/v1/models", timeout=5).read()
            return
        except Exception:
            time.sleep(2)
    sys.exit("server did not come back")


A = [{"role": "system", "content": "Notes:\n" + filler(1, 9000)}]
for t in range(4):   # ~60k tokens
    A.append({"role": "user", "content": f"Part {t}: {filler(10 + t, 9000)} -- reply with one word."})
    text, n, cached, dt = ask(A)
    A.append({"role": "assistant", "content": text or "ok"})
    print(f"A turn {t + 1}: prompt {n} cached {cached} ({dt:.1f} s)", flush=True)

side = lambda seed, words: [{"role": "user", "content": filler(seed, words) + " -- reply with one word."}]
_, n, cached, dt = ask(side(100, 3800))
print(f"one side request: prompt {n} cached {cached} ({dt:.1f} s)", flush=True)
out = [None] * 4
th = [threading.Thread(target=lambda k=k: out.__setitem__(k, ask(side(200 + k, 5600)))) for k in range(4)]
for x in th: x.start()
for x in th: x.join()
print("four side requests at once: " + ", ".join(f"prompt {o[1]} cached {o[2]} ({o[3]:.1f} s)" for o in out), flush=True)

A.append({"role": "user", "content": "Part 5: " + filler(20, 300) + " -- reply with one word."})
_, n, cached, dt = ask(A)
print(f"RESULT A's next turn: prompt {n} cached {cached}, first token after {dt:.2f} s", flush=True)

if RESTART:
    subprocess.run(RESTART, shell=True, check=True)
    wait_ready()
    _, n, cached, dt = ask(A)
    print(f"RESULT after the restart: prompt {n} cached {cached}, first token after {dt:.2f} s", flush=True)
