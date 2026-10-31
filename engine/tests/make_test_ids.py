"""Deterministic test inputs (token ids) for vrun / regress.sh / perplexity, written to OUT (default ~/slipstream-data):
ids_code.txt (code prompt), ids1900.txt (1900 tokens), ids8k.txt (8192 tokens), ppl_{en,da,code}.txt (frozen eval
texts in tests/data, at most 30000 tokens each).
    python make_test_ids.py [OUT]"""
import glob
import os
import sys

from tokenizers import Tokenizer

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/slipstream-data")
os.makedirs(out, exist_ok=True)
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/*/"))[0]
tok = Tokenizer.from_file(snap + "tokenizer.json")
enc = lambda s: tok.encode(s).ids
w = lambda name, ids: open(os.path.join(out, name), "w").write(" ".join(map(str, ids)))
code = open(os.path.join(here, "data/code_prompt.txt")).read()
passage = open(os.path.join(here, "../ref/data/ppl_passage.txt")).read()
ids_code = enc(code)
ids1900 = enc((passage + code) * 4)[:1900]
w("ids_code.txt", ids_code)
w("ids1900.txt", ids1900)
w("ids8k.txt", ((ids1900 + ids_code) * 5)[:8192])
for k in ("en", "da", "code"):
    w(f"ppl_{k}.txt", enc(open(os.path.join(here, f"data/ppl_{k}.txt")).read())[:30000])
print("test ids written to", out)
