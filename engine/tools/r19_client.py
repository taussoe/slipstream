#!/usr/bin/env python3
"""research/19 step 1: routing statistics of GLM-5.3-Flash per domain (client side; r19_run.sh starts the server).

    r19_client.py gen    <port> <prompts.json> <out_dir>
        Chat requests for the synthetic prompts (4 at a time). The server's VE_DUMP_PROMPTS dir gets each rendered
        prompt and reply; gen_results.jsonl in <out_dir> lists domain / prompt / usage.
    r19_client.py replay <port> <snapshot> <prompts.json> <gen_dump_dir> <glyph_dump_dir> <calib_dump_dir> <out_dir>
        Every sample (synthetic: <gen_dump_dir>; Glyph traffic: a pick of <glyph_dump_dir>) as one raw completion of
        rendered prompt + reply (max_tokens 1), one at a time. The prefill rows each request appends to the server's
        VE_CALIB_DUMP files (L<l>.ids / .w, [rows][topk + 1]) are found from the file size before and after it;
        index.jsonl in <out_dir> maps samples to rows. It holds no text (Glyph prompts stay in their dump dir).

Server needs VE_PREFIX=0 (no prefix cache: every prompt row is prefilled and dumped) and VE_CALIB_NOX=1. A final
prompt chunk of <= MAX_R (16) rows runs as a decode step and is not dumped: rows < tokens by at most 16; the dumped
rows are the first ones."""
import json, os, random, sys, threading, time, urllib.request

ROW_BYTES = 9 * 4   # topk 8 + shared, int32
PROBE_LAYER = 3     # first MoE layer


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(port, prompts_file, out_dir):
    P = json.load(open(prompts_file))
    jobs = [(d, p) for d, ps in P.items() if not d.startswith("_") for p in ps]
    out = open(os.path.join(out_dir, "gen_results.jsonl"), "a")
    lock = threading.Lock()
    it = iter(jobs)

    def worker():
        while True:
            with lock:
                job = next(it, None)
            if job is None:
                return
            d, p = job
            t0 = time.time()
            try:
                r = post(port, "/v1/chat/completions", {"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": p}],
                                                         "max_tokens": 1500, "temperature": 0.7, "top_p": 0.95})
                rec = {"domain": d, "prompt": p, "finish": r["choices"][0]["finish_reason"], "usage": r.get("usage"),
                       "s": round(time.time() - t0, 1)}
            except Exception as e:
                rec = {"domain": d, "prompt": p, "error": str(e)}
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"gen {d}: {rec.get('usage', {}).get('completion_tokens', rec.get('error'))}", flush=True)

    ts = [threading.Thread(target=worker) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def pairs(dump_dir):
    """(base, prompt text, reply text, head) of every VE_DUMP_PROMPTS pair in dump_dir."""
    for f in sorted(os.listdir(dump_dir)):
        if not f.endswith(".out.txt"):
            continue
        base = f[:-len(".out.txt")]
        pf = os.path.join(dump_dir, base + ".txt")
        if not os.path.exists(pf):
            continue
        prompt = open(pf, encoding="utf-8").read()
        head, _, reply = open(os.path.join(dump_dir, f), encoding="utf-8").read().partition("\n")
        yield base, prompt, reply, json.loads(head)


def first_user(prompt):
    i = prompt.find("<|user|>")
    return prompt[i:i + 300] if i >= 0 else prompt[-300:]


def replay(port, snapshot, prompts_file, gen_dir, glyph_dir, calib_dir, out_dir, n_glyph=40, max_tok=60000, seed=19):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{snapshot}/tokenizer.json")
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    P = json.load(open(prompts_file))
    samples = []
    for base, prompt, reply, head in pairs(gen_dir):
        doms = [d for d, ps in P.items() if not d.startswith("_") for p in ps if p in prompt]
        if len(doms) == 1 and reply:
            samples.append({"id": "gen/" + base, "domain": doms[0], "prompt": prompt, "reply": reply})
    # Glyph: up to three turns per conversation (quartiles of the prompt length among turns with >= 64 new tokens),
    # no images / videos (this server has no vision tower)
    conv = {}
    for base, prompt, reply, head in pairs(glyph_dir):
        if any(t in prompt for t in ("<|image|>", "<|video|>", "<|begin_of_image|>")):
            continue
        if head.get("stats", {}).get("new_tokens", 0) < 64 or head.get("stats", {}).get("prompt_tokens", 0) > max_tok:
            continue
        conv.setdefault(first_user(prompt), []).append((head["stats"]["prompt_tokens"], base, prompt, reply))
    picks = []
    for turns in conv.values():
        turns.sort()
        picks += [turns[i] for i in sorted({len(turns) // 4, len(turns) // 2, 3 * len(turns) // 4})]
    random.Random(seed).shuffle(picks)
    for _, base, prompt, reply in picks[:n_glyph]:
        samples.append({"id": "glyph/" + base, "domain": "agentic", "prompt": prompt, "reply": reply})
    print(f"replay: {len(samples)} samples ({len(conv)} Glyph conversations)", flush=True)
    probe = os.path.join(calib_dir, f"L{PROBE_LAYER}.ids")
    size = lambda: os.path.getsize(probe) if os.path.exists(probe) else 0
    out = open(os.path.join(out_dir, "index.jsonl"), "w")
    for k, s in enumerate(samples):
        ids_p, ids_all = enc(s["prompt"]), enc(s["prompt"] + s["reply"])
        n_prompt = len(ids_p)
        while n_prompt > 0 and ids_all[:n_prompt] != ids_p[:n_prompt]:   # a token merged across the boundary
            n_prompt -= 1
        b0 = size()
        t0 = time.time()
        try:
            r = post(port, "/v1/completions", {"model": "GLM-5.3-Flash", "prompt": s["prompt"] + s["reply"],
                                                "max_tokens": 1, "temperature": 0, "draft": False})
        except Exception as e:
            print(f"  {s['id']}: {e}", flush=True)
            continue
        b1 = size()
        u = r.get("usage", {})
        rec = {"id": s["id"], "domain": s["domain"], "n_tok": u.get("prompt_tokens"), "n_prompt": n_prompt,
               "n_reply": len(ids_all) - n_prompt, "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
               "row0": b0 // ROW_BYTES, "rows": (b1 - b0) // ROW_BYTES, "s": round(time.time() - t0, 2)}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"  [{k + 1}/{len(samples)}] {rec['domain']:9s} {rec['n_tok']} tok ({rec['n_prompt']} prompt) rows {rec['rows']} "
              f"cached {rec['cached']} {rec['s']} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "replay":
        replay(int(sys.argv[2]), *sys.argv[3:9])
    else:
        sys.exit(__doc__)
