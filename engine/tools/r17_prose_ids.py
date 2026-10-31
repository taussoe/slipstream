"""research/17 A: per domain, the r19 step-1 replies (prompt + reply ids, <= 2000) minus the KL texts, one per line -> <out>/<domain>.txt (r17_plt.sh input; usage: r17_prose_ids.py <r19_prompts.json> <snapshot> <r19 gen dir> <out>)"""
import json, os, sys
from tokenizers import Tokenizer
P = json.load(open(sys.argv[1])); tk = Tokenizer.from_file(f"{sys.argv[2]}/tokenizer.json"); gen, out = sys.argv[3], sys.argv[4]
done, lines = set(), {}
for f in sorted(os.listdir(gen)):
    if not f.endswith(".out.txt"):
        continue
    prompt = open(os.path.join(gen, f[:-len(".out.txt")] + ".txt"), encoding="utf-8").read()
    reply = open(os.path.join(gen, f), encoding="utf-8").read().partition("\n")[2]
    ds = [d for d in ("code", "prose_da", "prose_en", "math") if any(p in prompt for p in P[d])]
    if not ds:
        continue
    d = ds[0]
    if d not in done and any(p in prompt for p in P[d][5:]):   # the KL text r19_topk.sh picked
        done.add(d); continue
    lines.setdefault(d, []).append(" ".join(map(str, tk.encode(prompt + reply, add_special_tokens=False).ids[:2000])))
for d, ls in lines.items():
    open(f"{out}/{d}.txt", "w").write("\n".join(ls) + "\n")
    print(d, len(ls), sum(len(l.split()) for l in ls))
