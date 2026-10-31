"""Needle-in-a-haystack check through the chat endpoint: a code at the start, filler, then the question.
usage: python needle.py [port] [reps ...]    NEEDLE_DEPTH=0.5: the code after that fraction of the filler instead"""
import json
import os
import sys
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
reps_list = [int(x) for x in sys.argv[2:]] or [4, 14, 40]
depth = float(os.environ.get("NEEDLE_DEPTH", "0"))
here = os.path.dirname(os.path.abspath(__file__))
filler = open(os.path.join(here, "..", "..", "engine", "ref", "data", "ppl_passage.txt")).read()
for reps in reps_list:
    k = int(depth * reps)
    doc = ((filler + "\n\n") * k + "Important note: the secret access code for the vault is 58213. Remember it.\n\n" +
           (filler + "\n\n") * (reps - k))
    body = {"messages": [{"role": "user", "content": doc + "\nWhat is the secret access code for the vault? Answer with the number only."}],
            "max_tokens": 12, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    ve = r.get("slipstream", {})
    print(f"reps={reps:3d} depth={depth:.2f} prompt={r['usage']['prompt_tokens']:6d} tokens -> {r['choices'][0]['message']['content']!r}"
          f"  prefill {ve.get('prefill_s', 0):.2f}s ({r['usage']['prompt_tokens'] / max(ve.get('prefill_s', 1e-9), 1e-9):.0f} tok/s)")
