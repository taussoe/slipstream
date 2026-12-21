"""Summary of parallel_writers.py runs: per model / writer count, task and condition, the mean over seeds.

    python3 parallel_writers_table.py [results/parallel_writers/<model>-s*]

Columns: words; tokens (all writers); longest part (its tokens: the steps an engine version needs after the outline);
outline words; time: the wall time to the finished answer, outline included (A: the single answer; B: outline +
answer; F: outline + its writers all at once, what an engine version without sharing takes; C / E: not shown, their
rounds re-read everything through the API); max overlap (largest share of a part's 6-grams found in another part);
tests (code: passed / total per run); judge means.
"""
import glob
import json
import os
import re
import sys

KEYS = ("repetition", "consistency", "flow", "completeness", "overall")
ORDER = ["code", "code1", "report", "explain", "story"]
dirs = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                                             "parallel_writers", "*-s*")) if os.path.isdir(d))


def tests_short(t):
    s = t.get("summary", "")
    p = int((re.search(r"(\d+) passed", s) or [0, 0])[1])
    f = int((re.search(r"(\d+) failed", s) or [0, 0])[1]) + int((re.search(r"(\d+) error", s) or [0, 0])[1])
    return f"{p}/{p + f}" if p + f else s


rows = {}
for d in dirs:
    m = re.match(r"(.+)-s\d+(?:-p(\d+))?(-lean)?$", os.path.basename(d.rstrip("/")))
    group = f"{m.group(1)} x{m.group(2) or 4}" + (" lean" if m.group(3) else "")
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        task = r["task"]
        ow = len(json.dumps(r["outline"]).split())
        for c in "ABCDEF":
            if c not in r:
                continue
            x = r[c]
            e = rows.setdefault((group, task, c), {"n": 0, "words": 0, "tokens": 0, "path": 0, "ov": 0, "tests": [],
                                                   "judge": [], "outline": 0, "time": []})
            e["n"] += 1
            e["words"] += x["words"]
            e["tokens"] += x["tokens"]
            e["path"] += max(x["steps"]) if x.get("steps") else x["tokens"]
            e["ov"] += max(x["overlap6"])
            e["outline"] += ow if c != "A" else 0
            if c in "ABF" and "wall_s" in x and (c == "A" or "outline_s" in r):   # older runs did not time the outline
                e["time"].append(x["wall_s"] + (r["outline_s"] if c != "A" else 0))
            if "tests" in x:
                e["tests"].append(tests_short(x["tests"]))
            if x.get("judge"):
                e["judge"].append(x["judge"]["mean"])

print("| model x writers | task | cond | runs | words | tokens | longest part | outline words | time s | max overlap | "
      "tests | judged | " + " | ".join(KEYS) + " |")
print("|" + "---|" * (12 + len(KEYS)))
for (group, task, c), e in sorted(rows.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1]) if kv[0][1] in ORDER
                                                                 else 9, kv[0][2])):
    n = e["n"]
    js = e["judge"]
    jm = [f"{sum(j[k] for j in js) / len(js):.1f}" if js else "-" for k in KEYS]
    tm = f"{sum(e['time']) / len(e['time']):.0f}" if e["time"] else "-"
    print(f"| {group} | {task} | {c} | {n} | {e['words'] / n:.0f} | {e['tokens'] / n:.0f} | {e['path'] / n:.0f} | "
          f"{e['outline'] / n:.0f} | {tm} | {e['ov'] / n:.3f} | {'; '.join(e['tests']) or '-'} | {len(js)} | "
          + " | ".join(jm) + " |")
