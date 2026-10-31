#!/usr/bin/env python3
"""research/21: token ids of self-generated DeepSeek-V4.1 replies (r13_gen.py --model deepseek) for DSpark training
features (dsrun VE_DS_FEAT_DUMP).

Each sample's prompt is rendered as vserve renders it (Tok.chat: the same template, kwargs and tools); the reply is
the template's rendering of the conversation with the reply as its last assistant message (reasoning, content, tool
calls), past the prompt. Samples whose full rendering does not extend the prompt are dropped and counted.

    dsv41_dspark_ids.py <snapshot> <samples.jsonl> <out_dir> [--max-len 12288] [--heldout 0.05]

Writes <out_dir>/{train,heldout}.ids (one sequence per line) and .meta.jsonl (sample index, prompt length, total
length, domain, lang, effort, finish) in the same order; held-out by a hash of the query.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "server"))
import vserve   # noqa: E402
import toolcalls   # noqa: E402
from r13_gen import TOOLS   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("samples"); ap.add_argument("out")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--heldout", type=float, default=0.05)
    a = ap.parse_args()
    tok = vserve.Tok(os.path.expanduser(a.snapshot))
    byname = {t["function"]["name"]: t for t in TOOLS}
    os.makedirs(a.out, exist_ok=True)
    fo = {k: (open(os.path.join(a.out, k + ".ids"), "w"), open(os.path.join(a.out, k + ".meta.jsonl"), "w"))
          for k in ("train", "heldout")}
    n = {"ok": 0, "noprefix": 0, "long": 0, "empty": 0, "tokens": 0}
    for i, line in enumerate(open(a.samples)):
        r = json.loads(line)
        if not (r.get("reply") or r.get("reasoning") or r.get("tool_calls")):
            n["empty"] += 1
            continue
        msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + \
            [{"role": "user", "content": r["query"]}]
        kw = {"reasoning_effort": r["effort"]} if r.get("effort") not in (None, "none") else {}
        tools = [byname[t] for t in r.get("tools") or []] or None
        prompt = tok.chat(msgs, kw, tools)
        am = {"role": "assistant", "content": r.get("reply") or ""}
        if r.get("reasoning"):
            am["reasoning_content"] = r["reasoning"]
        if r.get("tool_calls"):
            am["tool_calls"] = r["tool_calls"]
        k2 = dict(kw)
        k2.setdefault("enable_thinking", "reasoning_effort" in kw)
        if tools:
            k2["tools"] = tools
        full = tok.tpl.render(messages=toolcalls.prepare_messages(tok._mark(msgs + [am])), add_generation_prompt=False,
                              **tok._mark(k2))
        if not full.startswith(prompt):
            n["noprefix"] += 1
            if n["noprefix"] <= 3:
                j = next((j for j in range(min(len(prompt), len(full))) if prompt[j] != full[j]), min(len(prompt), len(full)))
                print(f"sample {i}: rendering differs at {j}: prompt ...{prompt[j-40:j+40]!r} / full ...{full[j-40:j+40]!r}")
            continue
        pid = tok.encode(prompt)
        rid = tok.encode(full[len(prompt):])
        if len(pid) + len(rid) > a.max_len:
            n["long"] += 1
            continue
        part = "heldout" if int(hashlib.sha1(r["query"].encode()).hexdigest()[:8], 16) / 2**32 < a.heldout else "train"
        fo[part][0].write(" ".join(map(str, pid + rid)) + "\n")
        fo[part][1].write(json.dumps({"i": i, "prompt": len(pid), "len": len(pid) + len(rid), "domain": r["domain"],
                                      "lang": r["lang"], "effort": r.get("effort"), "finish": r.get("finish")}) + "\n")
        n["ok"] += 1; n["tokens"] += len(pid) + len(rid)
        if n["ok"] == 1:
            print("first reply text:", repr(full[len(prompt):][:300]), "...", repr(full[-120:]))
    print(json.dumps(n))


if __name__ == "__main__":
    main()
