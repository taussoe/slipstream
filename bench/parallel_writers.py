"""Parallel writers, step 1 (no engine change): can several streams write the parts of ONE answer together?

    python3 parallel_writers.py [--url http://localhost:18888] [--model Qwen3.8-Flash-Next] [--tasks code,report,...]
                                [--seed 1] [--round 64] [--out results/parallel_writers]

Per task an outline first (N parts, each with a plan; for code a file and its exact interface), then four conditions:
  A  one normal answer to the task (no outline)
  B  one answer that follows the outline
  C  N writers, one part each, in rounds of --round tokens; every round each writer's prompt holds the outline and
     everything the others have written so far, its own part continues in its reply (prefill)
  D  N writers that see only the outline (the control: if C is no better than D, seeing the others buys nothing)
  E  C with a length plan: every round each writer is told how many of its part's planned words remain (cut at 1.5 x)
  F  D with a length plan (prose): one call each, capped at 1.5 x the plan; all at once, so its wall time is what an
     engine version without sharing would take after the outline
The document of C / D is the parts in order. Measured: length, n-gram overlap between parts, parts that run on into
the next one, for code whether the tests pass, and a blind judge (the same model, thinking on) scoring each document.
Speed is not measured here (the API re-prefills every round); the step count of the longest part against the sum is
the ceiling of what an engine version could gain.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

TASKS = {
    "code": {
        "kind": "code",
        "task": "Write a small, complete Python 3 package for a shop's stock keeping, as four files in one directory "
                "(flat imports, e.g. `from models import Item`; standard library only, plus pytest for the tests):\n"
                "- models.py: dataclasses for items (sku, name, unit price in cents, reorder level) and stock movements "
                "(sku, signed quantity, reason, timestamp), and the package's exception classes.\n"
                "- storage.py: a SQLite repository (the database path, ':memory:' allowed) that creates its tables and "
                "stores / loads items and movements.\n"
                "- service.py: the business logic over the repository: add an item, receive stock, sell stock (refuses "
                "to go below zero), current stock of an item, a low-stock report (items at or below their reorder "
                "level), and the stock value in cents.\n"
                "- test_service.py: pytest tests of the service on an in-memory database, including the error cases.",
        "parts": 4,
    },
    "code1": {
        "kind": "file",
        "file": "minisheet.py",
        "task": "Write ONE Python 3 module, minisheet.py (standard library only), a small spreadsheet engine:\n"
                "- Cells are named by a column letter A-Z and a row number 1-999 (A1, B12, Z999).\n"
                "- class Sheet: set(ref, value) stores an int or float (a number), a string that does not start with "
                "'=' (text), or a string that starts with '=' (a formula). get(ref) returns the evaluated value: a "
                "float for numbers and formulas, the string for text, and 0.0 for an empty cell.\n"
                "- Formulas: numbers, cell references, + - * / with the usual precedence, unary minus, parentheses, and "
                "the functions SUM, MIN, MAX, AVG, whose arguments are separated by commas and may be ranges (A1:B3, "
                "every cell of the rectangle) or expressions. Empty cells count as 0.\n"
                "- Changing a cell changes the results of every formula that depends on it.\n"
                "- Errors (raised by get): CycleError for a circular reference, RefError for a malformed or "
                "out-of-range reference, FormulaError for a syntax error or a division by zero; all three subclass "
                "SheetError.\n"
                "- cells() returns the sorted list of the refs that hold a value.\n"
                "- to_csv() returns the evaluated sheet as CSV text, rows 1 to the largest row used, columns A to the "
                "largest column used (numbers written with str(float)). Sheet.from_csv(text), a classmethod, loads "
                "CSV text: row 1 is row 1, column 1 is A; cells that parse as numbers become numbers, cells starting "
                "with '=' become formulas, other non-empty cells become text.\n"
                "Give the whole module as one ```python block.",
        "parts": 4,
    },
    "report": {
        "kind": "prose",
        "task": "Write a technical report (about 1800 words, Markdown) for the management of a 40-person software "
                "company: should it move its CI from cloud-hosted runners to self-hosted runners? Their numbers: "
                "about 9000 CI minutes per working day, builds of 12-25 minutes, a monthly CI bill of 6400 USD, one "
                "platform engineer, and a security policy that requires secrets to stay in the EU. Cover the current "
                "situation, costs, security and operations, and end with a recommendation and a migration plan.",
        "parts": 4,
    },
    "explain": {
        "kind": "prose",
        "task": "Explain to a software developer who has never worked with machine learning how a server that runs "
                "a large language model answers many users at once (about 1600 words, Markdown): what happens to a "
                "prompt (tokens, prefill), how the answer is produced token by token (decode, sampling), what the KV "
                "cache is and why memory limits the number of users, and how batching and speculative decoding raise "
                "the throughput. Build each idea on the previous ones, with one running example.",
        "parts": 4,
    },
    "story": {
        "kind": "prose",
        "task": "Write a short story (about 1600 words) about a lighthouse keeper on a small Danish island who finds "
                "a message in a bottle that seems to be written by herself, dated thirty years in the future. "
                "Give it a clear arc with a satisfying ending.",
        "parts": 4,
    },
}

SYS_WRITER = ("You are one of {n} writers who write ONE document together, at the same time. Each writer writes only "
              "its own part; the final document is the parts in order. You see what the other writers have written so "
              "far, and their parts are still growing. Keep your part consistent with theirs: do not repeat what "
              "another part covers, use the same names, numbers and terms, and connect to the parts before and after "
              "yours. Write your part exactly as it will appear in the final document.")
SYS_WRITER_BLIND = ("You are one of {n} writers who write ONE document together, at the same time. Each writer writes "
                    "only its own part; the final document is the parts in order. You cannot see the other parts; the "
                    "outline says what each covers. Keep to your part's plan, do not cover what another part covers, "
                    "and connect to the parts before and after yours. Write your part exactly as it will appear in the "
                    "final document.")


class Api:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model
        self.calls = 0
        self.tokens = 0

    def post(self, path, body, timeout=3600):
        body = {"model": self.model, **body}
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=timeout))
                self.calls += 1
                self.tokens += d.get("usage", {}).get("completion_tokens", 0)
                return d
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:300]
                if attempt == 2 or e.code < 500:
                    raise RuntimeError(f"{path}: HTTP {e.code} {msg}")
                print(f"  retry after HTTP {e.code}: {msg}", flush=True)
                time.sleep(10)

    def chat(self, messages, max_tokens, seed, thinking=False):
        d = self.post("/v1/chat/completions", {"messages": messages, "max_tokens": max_tokens, "seed": seed,
                                               "chat_template_kwargs": {"enable_thinking": thinking}})
        c = d["choices"][0]
        return c["message"].get("content") or "", c.get("finish_reason"), d.get("usage", {})

    def complete(self, prompt, max_tokens, seed):
        d = self.post("/v1/completions", {"prompt": prompt, "max_tokens": max_tokens, "seed": seed})
        c = d["choices"][0]
        return c.get("text") or "", c.get("finish_reason"), d.get("usage", {})


def qwen_prompt(system, user, prefill):
    """The checkpoint's chat template with thinking off, the assistant turn opened and started with prefill."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{prefill}")


# ---------------------------------------------------------------- outline

def make_outline(api, t, seed, lean=False):
    n = t["parts"]
    if t["kind"] == "code":
        shape = ('{"parts": [{"file": "models.py", "plan": "what the file holds", "interface": "the exact public '
                 'names, signatures, table columns and exceptions other files may use"}, ...]}')
    elif t["kind"] == "file":
        shape = ('{"parts": [{"section": "a short name", "plan": "what this consecutive section of the ONE file holds '
                 '(part 1 holds the imports)", "interface": "the exact names, signatures and attributes this section '
                 'defines, and the names it uses from other sections"}, ...]}')
    elif lean:   # --lean: a short outline, so its single-stream time stays small
        shape = ('{"title": "...", "parts": [{"heading": "...", "plan": "one sentence, at most 20 words", "facts": '
                 '"at most 15 words: the names / numbers this part must use the same way as the others", "words": '
                 '400}, ...]}  Keep the whole outline short: under 40 words per part.')
    else:
        shape = ('{"title": "...", "parts": [{"heading": "...", "plan": "3-5 sentences: what this part covers, and '
                 'what it must NOT cover because another part does", "facts": "names, numbers and decisions every part '
                 'must use the same way", "words": 400}, ...]}')
    what = f"the file {t['file']}" if t["kind"] == "file" else "this document"
    msg = (f"TASK:\n{t['task']}\n\nPlan {what} as exactly {n} consecutive parts, so that {n} writers can each "
           f"write one part at the same time without overlap or contradiction. Reply with JSON only, in this shape:\n"
           f"{shape}")
    for attempt in range(3):
        text, _, _ = api.chat([{"role": "user", "content": msg}], 3000, seed + attempt, thinking=False)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            o = json.loads(m.group(0))
            if len(o["parts"]) == n:
                return o
        except (AttributeError, ValueError, KeyError, TypeError):
            pass
        print("  outline unusable, again", flush=True)
    raise RuntimeError("no outline")


def outline_text(t, o):
    lines = [f"Title: {o['title']}"] if o.get("title") else []
    for i, p in enumerate(o["parts"], 1):
        if t["kind"] == "code":
            lines.append(f"Part {i}: file {p['file']}\n  Plan: {p.get('plan', '')}\n  Interface: {p.get('interface', '')}")
        elif t["kind"] == "file":
            lines.append(f"Part {i}: section {p.get('section', '')}\n  Plan: {p.get('plan', '')}\n"
                         f"  Interface: {p.get('interface', '')}")
        else:
            lines.append(f"Part {i}: {p['heading']} (about {p.get('words', 400)} words)\n  Plan: {p.get('plan', '')}"
                         f"\n  Shared facts: {p.get('facts', '')}")
    return "\n".join(lines)


def part_head(t, o, i):
    p = o["parts"][i]
    if t["kind"] == "code":
        return f"### `{p['file']}`\n\n```python\n"
    if t["kind"] == "file":
        return f"```python\n# ---- part {i + 1}: {p.get('section', '')}\n"
    heading = re.sub(r"^((part|section)\s*)?\d+\s*[:.\-]\s*", "", p["heading"], flags=re.I)
    return (f"# {o['title']}\n\n" if i == 0 and o.get("title") else "") + f"## {i + 1}. {heading}\n\n"


def part_end(t, text):
    """(text cut at the part's end, whether the part has ended): code ends at its closing fence; prose that starts
    a new top-level heading has run on into the next part."""
    if t["kind"] in ("code", "file"):
        k = text.find("\n```", text.find("```python\n") + 10)
        return (text[:k + 4], True) if k >= 0 else (text, False)
    body_at = text.find("## ")
    k = text.find("\n## ", body_at + 3)
    return (text[:k].rstrip() + "\n", True) if k >= 0 else (text, False)


# ---------------------------------------------------------------- conditions

def cond_single(api, t, o, seed):
    if o is None:
        extra = ("\n\nGive each file as a heading ### `name.py` followed by one ```python block." if t["kind"] == "code"
                 else "")
        msg = t["task"] + extra
    elif t["kind"] == "file":
        msg = f"{t['task']}\n\nFollow this outline exactly (its parts are consecutive sections of the file):\n{outline_text(t, o)}"
    else:
        how = ("Give each file as a heading ### `name.py` followed by one ```python block, in the outline's order."
               if t["kind"] == "code" else "Use the outline's headings as ## headings, in order; subsections use ###.")
        msg = f"{t['task']}\n\nFollow this outline exactly:\n{outline_text(t, o)}\n\n{how}"
    t0 = time.time()
    text, fin, u = api.chat([{"role": "user", "content": msg}], 6000, seed)
    return {"doc": text, "finish": fin, "tokens": u.get("completion_tokens", 0), "wall_s": time.time() - t0}


def writer_user(t, o, k, parts, done, see_others, budget=False):
    n = len(o["parts"])
    rule = {"prose": "Subsections inside your part use ### headings; never start a ## heading (that is the next part).",
            "code": "Your reply is the content of your file only; close the ```python block when the file is complete.",
            "file": f"Your reply is the code of your section of {t.get('file')} only (the file is the parts in "
                    "order); close the ```python block when the section is complete."}[t["kind"]]
    u = f"TASK:\n{t['task']}\n\nOUTLINE:\n{outline_text(t, o)}\n\n"
    if see_others:
        u += "THE DOCUMENT SO FAR (the other writers keep writing while you write):\n\n"
        for i in range(n):
            if i == k:
                u += f"=== Part {i + 1}: YOUR PART (continues in your reply) ===\n\n"
            else:
                state = "finished" if done[i] else "still being written"
                u += f"=== Part {i + 1} ({state}) ===\n{parts[i]}\n\n"
    u += (f"You are writer {k + 1} of {n}: write part {k + 1} only. Continue it from where it stops. {rule} When "
          f"part {k + 1} is complete, end your reply.")
    if budget:   # E: the part's length plan, every round
        plan, have = plan_words(o, k), len(parts[k].split())
        u += (f" LENGTH: your part's plan is about {plan} words; you have written {have}, so about "
              f"{max(0, plan - have)} remain. Bring the part to a proper end within them.")
    return u


def plan_words(o, k):
    try:
        return int(o["parts"][k].get("words", 400))
    except (TypeError, ValueError):
        return 400


def cond_writers(api, t, o, seed, rnd, see_others, max_rounds, budget=False):
    n = len(o["parts"])
    sys_ = (SYS_WRITER if see_others else SYS_WRITER_BLIND).format(n=n)
    parts = [part_head(t, o, i) for i in range(n)]
    done, ran_on, steps, rounds, cut_at = [False] * n, [False] * n, [0] * n, 0, [False] * n
    t0 = time.time()
    budget = budget and t["kind"] == "prose"   # length plans: prose (code parts have no word plan)
    if see_others:
        max_new = [rnd] * n
    elif budget:   # F: one call each, cut at 1.5 x the plan (~1.4 tokens a word)
        max_new = [int(1.5 * 1.4 * plan_words(o, k)) + 32 for k in range(n)]
    else:   # the blind writers need no rounds: one call each
        max_new = [rnd * max_rounds] * n

    def one(k):
        prompt = qwen_prompt(sys_, writer_user(t, o, k, parts, done, see_others, budget), parts[k])
        return api.complete(prompt, max_new[k], seed * 1000 + rounds * 10 + k)

    while not all(done) and rounds < (max_rounds if see_others else 1):
        live = [k for k in range(n) if not done[k]]
        with cf.ThreadPoolExecutor(len(live)) as ex:
            res = dict(zip(live, ex.map(one, live)))   # every writer reads the same snapshot of the round
        for k, (text, fin, u) in res.items():
            steps[k] += u.get("completion_tokens", 0)
            cut, ended = part_end(t, parts[k] + text)
            ran_on[k] = ran_on[k] or (ended and t["kind"] == "prose")
            parts[k] = cut
            done[k] = ended or fin == "stop"
            if budget and not done[k] and (len(parts[k].split()) >= 1.5 * plan_words(o, k) or not see_others):
                done[k], cut_at[k] = True, True   # E: cut at 1.5 x the plan (F: its one call hit the cap)
        rounds += 1
        print(f"    round {rounds}: steps {steps} done {sum(done)}/{n}", flush=True)
    if t["kind"] in ("code", "file"):   # a file that ended (or was cut) without its closing fence
        parts = [p if p.rstrip().endswith("```") else p.rstrip() + "\n```" for p in parts]
    return {"parts": parts, "doc": "\n\n".join(p.rstrip() for p in parts), "rounds": rounds, "steps": steps,
            "ran_on": ran_on, "unfinished": [not d for d in done], "cut_at_budget": cut_at, "tokens": sum(steps), "wall_s": time.time() - t0}


# ---------------------------------------------------------------- measures

def ngrams(text, n=6):
    w = re.findall(r"[a-z0-9æøå']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap(parts):
    """Share of each part's 6-grams that also occur in another part (repetition across parts)."""
    gs = [ngrams(p) for p in parts]
    out = []
    for i, g in enumerate(gs):
        others = set().union(*(gs[j] for j in range(len(gs)) if j != i))
        out.append(round(len(g & others) / max(1, len(g)), 3))
    return out


def split_parts(t, o, doc):
    """A single answer split where the outline's parts start (for the same overlap measure)."""
    if t["kind"] in ("code", "file"):
        return [m.group(1) for m in re.finditer(r"```python\n(.*?)```", doc, re.S)] or [doc]
    pieces = re.split(r"\n(?=## )", "\n" + doc)
    return [p for p in pieces if p.strip()] or [doc]


def code_files(t, o, doc):
    """Each ### `name.py` heading's first code block (to its closing fence, else to the next heading)."""
    files = {}
    heads = list(re.finditer(r"^#+\s*`?([\w./]+\.py)`?\s*$", doc, re.M))
    for i, h in enumerate(heads):
        body = doc[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(doc)]
        m = re.search(r"```(?:python)?\n(.*?)(?:\n```|$)", body, re.S)
        if m:
            files[os.path.basename(h.group(1))] = m.group(1)
    return files


# the Python the generated code is tested with (PW_TEST_PYTHON; needs pytest): a current one, as the models write
# current Python (3.12's f-strings)
TEST_PYTHON = os.environ.get("PW_TEST_PYTHON", sys.executable)
HIDDEN_TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parallel_writers_tests")


def file_source(t, doc, writers):
    """The single-file task's module: the writers' sections in order, or a single answer's largest code block."""
    blocks = [m.group(1) for m in re.finditer(r"```(?:python)?\n(.*?)(?:\n```|$)", doc, re.S)]
    if not blocks:
        return {}
    src = "\n".join(blocks) if writers else max(blocks, key=len)
    name = t["file"]
    test = "test_" + name
    return {name: src, test: open(os.path.join(HIDDEN_TESTS, test)).read()}


def run_tests(files):
    if not files:
        return {"ok": False, "summary": "no files"}
    with tempfile.TemporaryDirectory() as d:
        for name, src in files.items():
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        try:
            p = subprocess.run([TEST_PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", d], cwd=d,
                               capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return {"ok": False, "summary": "timeout"}
        tail = (p.stdout + p.stderr).strip().splitlines()
        summary = next((l for l in reversed(tail) if re.search(r"passed|failed|error", l)), tail[-1] if tail else "")
        return {"ok": p.returncode == 0, "summary": summary.strip("= "), "files": sorted(files)}


JUDGE = ("You review a document that was written for the task below. Read it carefully and score it, 1 (very poor) "
         "to 10 (excellent), on:\n"
         "- repetition: 10 = nothing is said twice, 1 = large parts repeat each other\n"
         "- consistency: 10 = no contradictions in names, numbers, facts or decisions, 1 = many\n"
         "- flow: 10 = reads as one piece by one author, parts connect naturally, 1 = disjointed pieces\n"
         "- completeness: 10 = covers everything the task asks for, 1 = much missing\n"
         "- overall: the overall quality as an answer to the task\n"
         "List the concrete repetitions and contradictions you find. Reply with JSON only: "
         '{"repetitions": ["..."], "contradictions": ["..."], "repetition": n, "consistency": n, "flow": n, '
         '"completeness": n, "overall": n}')
KEYS = ("repetition", "consistency", "flow", "completeness", "overall")


def judge(api, t, doc, seed, samples):
    out = []
    for s in range(samples):
        msg = f"{JUDGE}\n\nTASK:\n{t['task']}\n\nDOCUMENT:\n<<<\n{doc}\n>>>"
        for attempt in range(3):
            text, _, _ = api.chat([{"role": "user", "content": msg}], 12000, seed * 100 + s * 10 + attempt, thinking=True)
            m = re.search(r"\{.*\}", text, re.S)
            try:
                j = json.loads(m.group(0))
                if all(isinstance(j.get(k), (int, float)) for k in KEYS):
                    out.append(j)
                    break
            except (AttributeError, ValueError):
                pass
    if not out:
        return None
    mean = {k: round(sum(j[k] for j in out) / len(out), 2) for k in KEYS}
    return {"mean": mean, "samples": out}


def retest_all(run_dir):
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        r = json.load(open(path))
        t = TASKS[r["task"]]
        if t["kind"] not in ("code", "file"):
            continue
        for c in "ABCDEF":
            if c in r:
                files = (code_files(t, r["outline"], r[c]["doc"]) if t["kind"] == "code"
                         else file_source(t, r[c]["doc"], c not in "AB"))
                r[c]["tests"] = run_tests(files)
                print(f"  {os.path.basename(run_dir)} {r['task']} {c}: {r[c]['tests']['summary']}", flush=True)
        cur = json.load(open(path))   # merge: only the test results change
        for c in "ABCDEF":
            if c in r:
                cur[c]["tests"] = r[c]["tests"]
        with open(path + ".tmp", "w") as f:
            json.dump(cur, f, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)


def judge_all(api, run_dir, a):
    """Every document of the run without a score, judge_par at a time (blind: the judge sees task and document only)."""
    todo, files = [], {}
    for name in a.tasks.split(","):
        path = os.path.join(run_dir, f"{name}.json")
        if os.path.exists(path):
            files[name] = json.load(open(path))
            todo += [(name, c) for c in a.conds.split(",") if c in files[name] and not files[name][c].get("judge")]
    lock = __import__("threading").Lock()

    def one(nc):
        name, c = nc
        j = judge(api, TASKS[name], files[name][c]["doc"], a.seed, a.judge_samples)
        with lock:   # re-read: a generation run may have written the file meanwhile
            path = os.path.join(run_dir, f"{name}.json")
            cur = json.load(open(path))
            if cur.get(c, {}).get("doc") != files[name][c]["doc"]:
                print(f"  {name} {c} was regenerated meanwhile: score dropped", flush=True)
                return
            cur[c]["judge"] = j
            with open(path + ".tmp", "w") as f:
                json.dump(cur, f, indent=1, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        print(f"  judged {name} {c}: {(j or {}).get('mean')}", flush=True)

    with cf.ThreadPoolExecutor(a.judge_par) as ex:
        list(ex.map(one, todo))
    print(f"calls {api.calls}, completion tokens {api.tokens}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18888")
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--conds", default="A,B,C,D")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--round", type=int, default=64)
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--parts", type=int, default=4, help="writers (parts of the outline)")
    ap.add_argument("--lean", action="store_true", help="a short outline (prose tasks)")
    ap.add_argument("--judge", action="store_true", help="score the run's documents (after generating them)")
    ap.add_argument("--retest", action="store_true", help="run the code tasks' tests again on the saved documents")
    ap.add_argument("--judge-samples", type=int, default=2)
    ap.add_argument("--judge-par", type=int, default=2, help="judge calls at once (the model's slots)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "parallel_writers"))
    a = ap.parse_args()
    api = Api(a.url, a.model)
    run_dir = os.path.join(a.out, f"{a.model}-s{a.seed}" + (f"-p{a.parts}" if a.parts != 4 else "")
                           + ("-lean" if a.lean else ""))
    os.makedirs(run_dir, exist_ok=True)
    if a.judge:
        return judge_all(api, run_dir, a)
    if a.retest:
        return retest_all(run_dir)
    for name in a.tasks.split(","):
        t = dict(TASKS[name], parts=a.parts)
        path = os.path.join(run_dir, f"{name}.json")
        r = json.load(open(path)) if os.path.exists(path) else {"task": name}
        print(f"== {name}", flush=True)
        if "outline" not in r:
            t0, k0 = time.time(), api.tokens
            r["outline"] = make_outline(api, t, a.seed, a.lean)
            r["outline_s"], r["outline_tokens"] = round(time.time() - t0, 2), api.tokens - k0
        o = r["outline"]
        for c in a.conds.split(","):
            if c in r:
                continue
            t0 = time.time()
            print(f"  {c}", flush=True)
            if c == "A":
                res = cond_single(api, t, None, a.seed)
            elif c == "B":
                res = cond_single(api, t, o, a.seed)
            else:
                res = cond_writers(api, t, o, a.seed, a.round, c in "CE", a.max_rounds, budget=c in "EF")
            parts = res.get("parts") or split_parts(t, o, res["doc"])
            res["words"] = len(res["doc"].split())
            res["overlap6"] = overlap(parts)
            if t["kind"] == "code":
                res["tests"] = run_tests(code_files(t, o, res["doc"]))
            elif t["kind"] == "file":
                res["tests"] = run_tests(file_source(t, res["doc"], c not in "AB"))
            res["judge"] = None   # filled by --judge (two at a time)
            r[c] = res
            with open(path, "w") as f:
                json.dump(r, f, indent=1, ensure_ascii=False)
            with open(os.path.join(run_dir, f"{name}-{c}.md"), "w") as f:
                f.write(res["doc"])
            print(f"  {c}: {res['words']} words, overlap {res['overlap6']}, tests {res.get('tests', {}).get('summary', '-')},"
                  f" {time.time() - t0:.0f} s", flush=True)
    print(f"calls {api.calls}, completion tokens {api.tokens}")


if __name__ == "__main__":
    main()
