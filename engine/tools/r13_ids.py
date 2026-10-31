#!/usr/bin/env python3
"""research/13: token ids of the self-generated GLM-5.3-Flash requests (r13_gen.py, vserve VE_DUMP_PROMPTS) for drafter
training features (grun --multi with VE_TAP_DUMP).

Every dumped request is the model's own output, so both the query-writing requests and the replies are kept. A pair
<base>.txt (the rendered prompt) + <base>.out.txt (one JSON line, then the reply with special tokens) becomes
prompt ids + reply ids. The prompt re-tokenises exactly (the engine tokenised the same text); a reply whose
re-tokenisation has another length than the engine's new_tokens took a non-canonical BPE split and is dropped.

    r13_ids.py <snapshot> <dump_dir> <out_dir> [--max-len 16000] [--heldout 0.05]

Writes <out_dir>/{train,heldout}.ids (one sequence per line, space-separated, for grun --multi) and .meta.jsonl
(base name, prompt length, total length, finish, per line) in the same order.
"""
import argparse
import glob
import hashlib
import json
import os

from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--max-len", type=int, default=16000)
    ap.add_argument("--heldout", type=float, default=0.05)
    a = ap.parse_args()
    tk = Tokenizer.from_file(os.path.join(a.snapshot, "tokenizer.json"))
    os.makedirs(a.out, exist_ok=True)
    files = {s: (open(os.path.join(a.out, s + ".ids"), "w"), open(os.path.join(a.out, s + ".meta.jsonl"), "w"))
             for s in ("train", "heldout")}
    n = {"kept": 0, "mismatch": 0, "long": 0, "bad": 0, "tokens": 0}
    for out in sorted(glob.glob(os.path.join(a.dump, "*.out.txt"))):
        base = out[: -len(".out.txt")]
        try:
            head, reply = open(out).read().split("\n", 1)
            h = json.loads(head)
            prompt = open(base + ".txt").read()
        except (OSError, ValueError):
            n["bad"] += 1
            continue
        if h.get("finish") not in ("stop", "length", "tool_calls"):
            n["bad"] += 1
            continue
        p = tk.encode(prompt, add_special_tokens=False).ids
        r = tk.encode(reply, add_special_tokens=False).ids
        if len(r) != int(h["stats"]["new_tokens"]):
            n["mismatch"] += 1
            continue
        ids = p + r
        if len(ids) > a.max_len:
            n["long"] += 1
            continue
        # split by the prompt's content (stable across reruns and new nights)
        u = int(hashlib.sha1(prompt.encode()).hexdigest()[:8], 16) / 2**32
        f_ids, f_meta = files["heldout" if u < a.heldout else "train"]
        f_ids.write(" ".join(map(str, ids)) + "\n")
        f_meta.write(json.dumps({"base": os.path.basename(base), "prompt": len(p), "len": len(ids),
                                 "finish": h["finish"]}) + "\n")
        n["kept"] += 1
        n["tokens"] += len(ids)
    print(json.dumps(n))


if __name__ == "__main__":
    main()
