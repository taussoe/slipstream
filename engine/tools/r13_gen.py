#!/usr/bin/env python3
"""research/13 + 17: self-generated GLM-5.3-Flash data (own drafter training, quantization self-calibration).

Each sample is two requests to a GLM-5.3-Flash server:
  1. the query: the model writes one realistic user message for a (domain, language, persona, topic, style) drawn from
     the lists below (self-instruct; raw Magpie -- the template up to <|user|> -- gives garbage on GLM-5.3);
  2. the reply: the model answers it (domain's system prompt / tools, reasoning effort and temperature drawn per sample,
     random seed: the server's default seed is 0, i.e. deterministic).
Both are model output and both are kept. The server's VE_DUMP_PROMPTS dir holds the exact rendered prompts and raw
replies; <out>/samples.jsonl the metadata and texts.

    r13_gen.py <port> <out_dir> [--until HH:MM] [--workers 10]
    r13_gen.py <port> <out_dir> --model deepseek --queries ~/r13/samples.jsonl   another model's replies to the
        queries of an earlier run (same system prompt and tools; effort drawn per sample from DS_EFFORT)
"""
import argparse, datetime, json, os, random, threading, time, urllib.request

LANGS = {"en": "English", "da": "Danish"}
# domain: weight, language weights, personas, topics, system prompts (None = no system message)
D = {
    "prose": (0.38, {"en": 0.63, "da": 0.3, "de": 0.03, "sv": 0.02, "fr": 0.02}, [
        "a student", "a retiree", "a small business owner", "a nurse", "a teacher", "a parent of young children",
        "a project manager", "a journalist", "a marketing specialist", "a novelist", "a HR consultant", "a farmer",
        "a lawyer", "an electrician", "a municipal case worker", "a startup founder", "a researcher", "a chef",
        "a sales rep", "a priest", "a physiotherapist", "a real estate agent", "a teenager", "an accountant"], [
        "writing a difficult email", "summarizing a long text they paste", "planning a trip", "a health question",
        "personal finance and budgeting", "a cover letter", "explaining a scientific concept", "history",
        "a philosophical question", "a short story with constraints", "a poem for an occasion", "a speech",
        "relationship advice", "cooking and recipes", "gardening", "home repair", "parenting", "career change",
        "a legal question about renting", "rewriting a text in a different tone", "translating and adapting a text",
        "product description copy", "meeting notes into an action list", "a book or film discussion",
        "pros and cons of a decision", "learning a language", "climate and energy at home", "fitness and training",
        "pet care", "a political or societal topic (balanced)", "grammar and wording", "a feedback text to an employee",
        "a LinkedIn post", "a newsletter", "an apology", "a complaint to a company", "a quiz for a party",
        "a bedtime story", "event planning", "negotiating salary", "taxes and deductions", "mental wellbeing"],
        [None, None, "You are a helpful assistant.", "Du er en hjælpsom assistent. Svar på brugerens sprog."]),
    "code": (0.27, {"en": 0.9, "da": 0.1}, [
        "a backend developer", "a frontend developer", "a data scientist", "a DevOps engineer", "a student learning to code",
        "an embedded engineer", "a game developer", "a security engineer", "a mobile developer", "an ML engineer",
        "a sysadmin", "a hobby programmer", "a senior engineer doing code review", "a QA engineer"], [
        "a bug in code they paste (Python)", "a TypeScript type error", "a React component", "SQL query performance",
        "writing unit tests", "refactoring a long function they paste", "a Rust borrow checker error", "Go concurrency",
        "a bash script", "Docker and docker-compose", "Kubernetes manifests", "a CI pipeline (GitHub Actions)",
        "regex", "an algorithm question", "data structures", "a REST API design", "async Python", "C++ templates",
        "CUDA kernel optimization", "pandas data wrangling", "numpy vectorization", "a git problem", "Java Spring",
        "C# / .NET", "PHP / Laravel", "Swift / SwiftUI", "Kotlin", "a stack trace they paste", "explaining code they paste",
        "performance profiling", "a CLI tool", "parsing a file format", "web scraping", "an SQL schema design",
        "authentication / OAuth", "caching", "a Makefile / CMake", "PyTorch training loop", "a shell one-liner",
        "converting code between languages", "documentation / docstrings", "a code review of a diff they paste"],
        [None, "You are a helpful coding assistant.", "You are an expert software engineer. Be concise and precise."]),
    "math": (0.10, {"en": 0.85, "da": 0.15}, [
        "a high school student", "a university student", "an engineer", "a teacher preparing exercises",
        "a puzzle enthusiast", "a data analyst", "a physics student", "an economist"], [
        "algebra", "calculus", "probability", "statistics and hypothesis tests", "linear algebra", "a proof",
        "combinatorics", "geometry", "number theory", "a word problem", "differential equations", "physics mechanics",
        "electric circuits", "compound interest and loans", "a logic puzzle", "estimation (Fermi problem)",
        "optimization", "unit conversions", "a competition problem"], [None]),
    "structured": (0.13, {"en": 0.8, "da": 0.2}, [
        "a developer building an app", "an analyst", "an office worker", "an e-commerce manager", "a researcher",
        "an accountant", "a logistics planner"], [
        "extract fields from a text they paste into JSON", "convert a table they paste to JSON or CSV",
        "generate test data as JSON", "a JSON schema", "classify a list of items they paste, output JSON",
        "a YAML config", "turn notes into a markdown table", "parse an invoice text into structured data",
        "normalize addresses they paste", "an XML to JSON conversion", "a SQL INSERT script from data they paste",
        "tag customer reviews they paste with sentiment, JSON output"],
        ["Respond with valid JSON only.", None, "You are a data extraction assistant. Output only the requested format."]),
    "tools": (0.12, {"en": 0.8, "da": 0.2}, [
        "a user of an assistant app with tools", "a developer testing an agent", "an employee using an internal assistant"], [
        "the weather and planning", "looking something up on the web", "a calculation", "files in a project",
        "a database question", "calendar and meetings", "sending a message", "a multi-step task needing several tools"],
        ["You are a helpful assistant with access to tools. Use them when needed."]),
}
OTHER = {"de": "German", "sv": "Swedish", "fr": "French"}
STYLES = ["short and casual", "detailed with background context", "with pasted material (text, code or data) included",
          "terse, like a quick chat message", "polite and formal", "with a typo or two, as typed quickly",
          "with several sub-questions", "asking for step-by-step help"]
EFFORT = [(None, 0.5), ("high", 0.3), ("low", 0.2)]   # None: the template's default (max)
DS_EFFORT = [(None, 0.25), ("high", 0.45), ("max", 0.15), ("low", 0.15)]   # DeepSeek-V4.1: None = no thinking
MODEL = "GLM-5.3-Flash"
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather and forecast for a location",
     "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}, "required": ["location"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Search the web",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "num_results": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate a math expression",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the project",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "List files in a directory",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_sql", "description": "Run a read-only SQL query on the company database",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"},
                    "end": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "start"]}}},
    {"type": "function", "function": {"name": "send_message", "description": "Send a chat message to a colleague",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "text": {"type": "string"}}, "required": ["to", "text"]}}},
]


def pick(pairs):
    r, acc = random.random(), 0.0
    for k, w in pairs:
        acc += w
        if r < acc:
            return k
    return pairs[-1][0]


def reply(port, rec, tools, systems=None, effort=EFFORT):
    """The answer to rec["query"]: system prompt (rec's when given), tools, effort and temperature; fills rec."""
    sysm = rec["system"] if systems is None else random.choice(systems)
    msgs = ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": rec["query"]}]
    eff, temp = pick(effort), random.choice([0.6, 0.7, 0.8, 1.0])
    body = {"model": MODEL, "messages": msgs, "max_tokens": 10000, "temperature": temp, "top_p": 0.95,
            "seed": random.getrandbits(32)}
    if eff:   # chat_template_kwargs: the top-level reasoning_effort reaches the template only in newer vserve builds
        body["chat_template_kwargs"] = {"reasoning_effort": eff}
    if tools:
        body["tools"] = tools
    t0 = time.time()
    r2 = post(port, body)
    m2 = r2["choices"][0]["message"]
    rec.update(system=sysm, effort=eff or ("none" if effort is DS_EFFORT else "max"), temperature=temp,
               tools=[t["function"]["name"] for t in body.get("tools", [])],
               reasoning=m2.get("reasoning_content") or "", reply=m2.get("content") or "", tool_calls=m2.get("tool_calls"),
               finish=r2["choices"][0]["finish_reason"], usage=r2.get("usage"), s=round(time.time() - t0, 1))
    return rec


def post(port, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def sample(port):
    dom = pick([(k, v[0]) for k, v in D.items()])
    _, langs, personas, topics, systems = D[dom]
    lang = pick(list(langs.items()))
    lname = LANGS.get(lang) or OTHER[lang]
    who, topic, style = random.choice(personas), random.choice(topics), random.choice(STYLES)
    q = (f"Write one realistic message that {who} might send to an AI assistant about: {topic}. Write it in {lname}, "
         f"in the user's own voice, {style}, as they would actually type it. Reply with the message only.")
    tools = random.sample(TOOLS, random.randint(2, len(TOOLS))) if dom == "tools" else []
    if tools:
        q += " The assistant has exactly these tools: " + ", ".join(t["function"]["name"] for t in tools) + "."
    t0 = time.time()
    r1 = post(port, {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 3000,
                     "temperature": 1.0, "top_p": 0.95, "seed": random.getrandbits(32),
                     "chat_template_kwargs": {"reasoning_effort": "low"}})
    m1 = r1["choices"][0]["message"]
    rec = {"domain": dom, "lang": lang, "persona": who, "topic": topic, "style": style,
           "query_req": q, "query_reasoning": m1.get("reasoning_content") or "", "query": (m1.get("content") or "").strip(),
           "query_finish": r1["choices"][0]["finish_reason"], "query_usage": r1.get("usage")}
    if not rec["query"] or rec["query_finish"] != "stop":
        rec["s"] = round(time.time() - t0, 1)
        return rec
    s0 = time.time() - t0
    reply(port, rec, tools, systems)
    rec["s"] = round(rec["s"] + s0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int); ap.add_argument("out")
    ap.add_argument("--until", default="", help="HH:MM: no new samples after this time")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max", type=int, default=0, help="stop after this many samples (test)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--queries", default="", help="an earlier samples.jsonl: answer its queries (in order) instead")
    ap.add_argument("--skip", type=int, default=0, help="--queries: start at this usable query")
    a = ap.parse_args()
    globals()["MODEL"] = a.model
    queue = None
    if a.queries:
        qs = [r for r in map(json.loads, open(os.path.expanduser(a.queries))) if r.get("query") and r.get("reply") is not None]
        prev = os.path.join(a.out, "samples.jsonl")
        done = {(r.get("query") or "").strip() for r in map(json.loads, open(prev))} if os.path.exists(prev) else set()
        queue = [r for r in qs[a.skip:] if r["query"].strip() not in done]   # a stopped run resumes where it was
        print(f"{len(qs)} queries, from {a.skip}, {len(qs) - a.skip - len(queue)} already answered", flush=True)
    byname = {t["function"]["name"]: t for t in TOOLS}

    def next_sample():
        if queue is None:
            return sample(a.port)
        with lock:
            if not queue:
                return None
            src = queue.pop(0)
        rec = {k: src[k] for k in ("domain", "lang", "persona", "topic", "style", "query", "system")}
        return reply(a.port, rec, [byname[n] for n in src.get("tools") or []], effort=DS_EFFORT)
    os.makedirs(a.out, exist_ok=True)
    end = None
    if a.until:
        h, m = map(int, a.until.split(":"))
        now = datetime.datetime.now()
        end = now.replace(hour=h, minute=m, second=0)
        if end <= now:
            end += datetime.timedelta(days=1)
    out = open(os.path.join(a.out, "samples.jsonl"), "a")
    lock = threading.Lock()
    st = {"n": 0, "tok": 0, "err": 0, "t0": time.time()}

    def worker():
        while (end is None or datetime.datetime.now() < end) and (not a.max or st["n"] < a.max):
            try:
                rec = next_sample()
                if rec is None:
                    break
            except Exception as e:
                with lock:
                    st["err"] += 1
                print(f"error: {e}", flush=True)
                time.sleep(30)
                continue
            tok = (rec.get("query_usage") or {}).get("completion_tokens", 0) + (rec.get("usage") or {}).get("completion_tokens", 0)
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                st["n"] += 1; st["tok"] += tok
                dt = time.time() - st["t0"]
                print(f"{st['n']} {rec['domain']}/{rec['lang']} {rec.get('effort', '-')} {tok} tok, {rec.get('finish') or rec.get('query_finish')}; "
                      f"total {st['tok']} tok, {st['tok'] / dt:.0f} tok/s, {st['err']} errors", flush=True)

    ts = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"GEN_DONE {st['n']} samples, {st['tok']} tokens", flush=True)


if __name__ == "__main__":
    main()
