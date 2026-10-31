"""Prefix-cache exactness through the server: a fixed sequence of requests (repeats, extensions, other prompts in
between; greedy and sampled; short, medium and long prompts). Run it once against a server with the prefix cache and
once with VE_PREFIX=0, then compare the two outputs: every reply must be identical.

    python3 tests/prefix_cache.py run OUT.json [base url]
    python3 tests/prefix_cache.py compare A.json B.json
"""
import json
import sys
import time
import urllib.request

WORDS = ("the engine reads every expert once per chunk and keeps the recurrent state of each layer in a slot while the "
         "scheduler admits requests and the planner chooses how many tokens to draft ").split()


def text(n_words, salt):
    return " ".join(f"{WORDS[(i * 7 + salt) % len(WORDS)]}" for i in range(n_words))


def ask(base, prompt, samp):
    body = dict(prompt=prompt, max_tokens=48, **samp)
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def run(out, base):
    short, medium, long_ = text(20, 1), text(500, 2), text(2400, 3)
    other = text(300, 4)
    seq = []
    for name, p in (("short", short), ("medium", medium), ("long", long_)):
        for samp in ({"temperature": 0}, {"temperature": 0.8, "top_p": 0.95, "seed": 11}):
            seq += [(name, p, samp), (name + "+repeat", p, samp), ("other", other, samp),
                    (name + "+ext", p + " and then the scheduler", samp), (name + "+repeat2", p, samp)]
    res = []
    for name, prompt, samp in seq:
        body = dict(prompt=prompt, max_tokens=48, **samp)
        t = time.time()
        req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        o = json.loads(urllib.request.urlopen(req, timeout=600).read())
        st = o.get("slipstream", {})
        res.append({"name": name, "temp": samp["temperature"], "text": o["choices"][0]["text"],
                    "cached": st.get("cached_tokens"), "prompt": st.get("prompt_tokens"), "ttft": st.get("prefill_s")})
        print(f"{name:16s} T={samp['temperature']:<4} prompt {int(st.get('prompt_tokens', 0)):5d} cached {int(st.get('cached_tokens', 0)):5d} "
              f"prefill {1e3 * st.get('prefill_s', 0):7.1f} ms  {time.time() - t:5.2f} s")
    # the pool-owned cache (GLM): a long prompt, then more other prompts at once than there are slots, then the long
    # prompt extended (a restore in whatever slot it gets); a branch far into a long prompt twice (the second restores
    # at the branch snapshot); greedy and sampled
    import threading
    big = text(14000, 7)
    half = " ".join(big.split()[:10000])
    for samp in ({"temperature": 0}, {"temperature": 0.8, "top_p": 0.95, "seed": 11}):
        cases = [("pool:long", long_ + " " + text(800, 5))]
        others = [("pool:other%d" % k, text(1500, 20 + k)) for k in range(5)]
        cases2 = [("pool:long+ext", long_ + " " + text(800, 5) + " and then the planner"),
                  ("pool:big", big), ("pool:branch1", half + " " + text(300, 9)), ("pool:branch2", half + " " + text(300, 10))]
        def one(name, prompt):
            o = ask(base, prompt, samp)
            st = o.get("slipstream", {})
            return {"name": name, "temp": samp["temperature"], "text": o["choices"][0]["text"],
                    "cached": st.get("cached_tokens"), "prompt": st.get("prompt_tokens"), "ttft": st.get("prefill_s")}
        for name, prompt in cases:
            res.append(one(name, prompt))
        got = [None] * len(others)
        th = [threading.Thread(target=lambda k=k: got.__setitem__(k, one(*others[k]))) for k in range(len(others))]
        for t in th: t.start()
        for t in th: t.join()
        res.extend(got)
        for name, prompt in cases2:
            res.append(one(name, prompt))
        for r in res[-(len(others) + len(cases) + len(cases2)):]:
            print(f"{r['name']:16s} T={r['temp']:<4} prompt {int(r['prompt'] or 0):5d} cached {int(r['cached'] or 0):5d} "
                  f"prefill {1e3 * (r['ttft'] or 0):7.1f} ms")
    json.dump(res, open(out, "w"), indent=1)


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    bad = [(x["name"], x["temp"]) for x, y in zip(A, B) if x["text"] != y["text"]]
    print(f"{len(A) - len(bad)}/{len(A)} identical" + (f"; differ: {bad}" if bad else ""))
    return not bad


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8080").rstrip("/"))
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
