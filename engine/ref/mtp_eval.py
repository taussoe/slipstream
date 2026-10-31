"""MTP acceptance test for the numpy reference (research/09-qwen4exp-mtp.md).

Greedy-generates with the main model, keeping the pre-mixer residual streams of every position, then runs the
MTP layer over the whole sequence like a speculative decoder would:
  at position i: step 1 gets (streams_i, x_{i+1}) and its KV entry at i is kept;
  steps 2..K chain on (MTP output streams, own draft token) at i+1.. and are rolled back afterwards.
A draft at step k is "accepted" if it equals the main model's greedy token x_{i+k+1}.

    python mtp_eval.py --max-new 120 --out mtp_eval.json [--variants global,grouped,swap]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4exp import DEFAULT_SNAPSHOT, Model, MTPState, Tok  # noqa: E402

PROMPTS = [
    ("prose", False, "The Industrial Revolution began in Britain in the late eighteenth century, and"),
    ("code", False, 'def is_prime(n: int) -> bool:\n    """Return True if n is a prime number."""\n'),
    ("chat", True, "Explain in a few paragraphs how a refrigerator keeps food cold."),
]


def generate(m, tok, ids, max_new):
    """Greedy decode; returns all token ids and the pre-mixer streams after each position [N, 4, 2560]."""
    from qwen4exp import State
    st = State(m)
    H = []
    seq = list(ids)
    t0 = time.time()
    for t in ids[:-1]:
        m.step(t, st)
        H.append(m.last_hc.copy())
    print(f"  prefill {len(ids) - 1} tok in {time.time() - t0:.0f}s", flush=True)
    cur = ids[-1]
    for j in range(max_new):
        if j % 20 == 0:
            print(f"  gen {j}/{max_new} at {time.time() - t0:.0f}s", flush=True)
        logits = m.step(cur, st)
        H.append(m.last_hc.copy())
        cur = int(np.argmax(logits))
        seq.append(cur)
        if cur in tok.stop:
            break
    return seq, np.stack(H)          # H[i] = streams after feeding seq[i]; len(H) = len(seq) - 1


def evaluate(m, seq, H, P, K, variant):
    """Returns per-position draft lists for positions whose targets are all generated tokens."""
    mst = MTPState(m)
    N = len(seq)
    rows = []
    for i in range(N - 2):                       # step 1 at i predicts seq[i+2]
        if i % 40 == 0:
            print(f"  mtp {variant} {i}/{N - 2}", flush=True)
        logits, hc = m.mtp_step(seq[i + 1], H[i], mst, variant)
        drafts = [int(np.argmax(logits))]
        if variant != "swap":                    # negative control: step 1 only
            for k in range(1, K):
                if i + k + 2 >= N:
                    break
                logits, hc = m.mtp_step(drafts[-1], hc, mst, variant)
                drafts.append(int(np.argmax(logits)))
            mst.truncate(i + 1)
        if i + 2 >= P:
            rows.append({"i": i, "drafts": drafts, "targets": [int(seq[i + k + 2]) for k in range(len(drafts))]})
    return rows


def summarize(rows, K):
    acc = []
    for k in range(K):
        r = [x for x in rows if len(x["drafts"]) > k]
        acc.append(sum(x["drafts"][k] == x["targets"][k] for x in r) / max(len(r), 1))
    full = [x for x in rows if len(x["drafts"]) == K]
    lead = []
    for x in full:
        n = 0
        while n < K and x["drafts"][n] == x["targets"][n]:
            n += 1
        lead.append(n)
    cond = []
    for k in range(K):     # P(step k correct | steps < k correct)
        base = [x for x in full if all(x["drafts"][j] == x["targets"][j] for j in range(k))]
        cond.append(sum(x["drafts"][k] == x["targets"][k] for x in base) / max(len(base), 1))
    return {"n": len(rows), "top1_per_step": acc, "conditional_per_step": cond,
            "mean_accepted_drafts": float(np.mean(lead)) if lead else None,
            "tokens_per_verify": 1 + float(np.mean(lead)) if lead else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--variants", default="global,grouped,swap")
    ap.add_argument("--expert-cache-gb", type=float, default=16.0)
    ap.add_argument("--cache-dir", default="mtp_cache", help="saved generations (seq + streams) are reused")
    ap.add_argument("--out", default="mtp_eval.json")
    a = ap.parse_args()

    m = Model(a.snapshot, a.expert_cache_gb)
    m.load_mtp()
    tok = Tok(m.snapshot)
    os.makedirs(a.cache_dir, exist_ok=True)
    res = {}
    for name, chat, prompt in PROMPTS:
        text = tok.chat(prompt) if chat else prompt
        ids = tok.encode(text)
        f = os.path.join(a.cache_dir, f"{name}_{a.max_new}.npz")
        if os.path.exists(f):
            z = np.load(f)
            seq, H = [int(x) for x in z["seq"]], z["H"]
        else:
            t0 = time.time()
            seq, H = generate(m, tok, ids, a.max_new)
            np.savez(f, seq=np.array(seq), H=H)
            print(f"[{name}] generated {len(seq) - len(ids)} tok in {time.time() - t0:.0f}s", flush=True)
        print(f"[{name}] {tok.decode(seq[len(ids):])!r}", flush=True)
        res[name] = {"prompt_len": len(ids), "gen_len": len(seq) - len(ids)}
        for v in a.variants.split(","):
            t0 = time.time()
            rows = evaluate(m, seq, H, len(ids), 1 if v == "swap" else a.steps, v)
            s = summarize(rows, 1 if v == "swap" else a.steps)
            res[name][v] = s
            print(f"[{name}] {v}: {json.dumps(s)}  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
