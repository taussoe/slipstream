"""End-to-end test of grammar-constrained JSON (response_format) against a running vserve.

    python3 tests/json_mode.py [http://127.0.0.1:8080]
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "year": {"type": "integer"},
    "rating": {"type": "number", "minimum": 0, "maximum": 10},
    "genre": {"type": "string", "enum": ["action", "comedy", "drama", "sci-fi"]},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
    "required": ["title", "year", "rating", "genre", "tags"], "additionalProperties": False}
RF = {"type": "json_schema", "json_schema": {"name": "review", "schema": SCHEMA, "strict": True}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def post(body, stream=False):
    body = dict(body, stream=stream)
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    if not stream:
        return 200, json.loads(raw)
    ev = [json.loads(l[6:]) for l in raw.split("\n") if l.startswith("data: {")]
    return 200, ev


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


def valid(obj):
    return (isinstance(obj, dict) and set(obj) == set(SCHEMA["properties"]) and isinstance(obj["year"], int)
            and 0 <= obj["rating"] <= 10 and obj["genre"] in SCHEMA["properties"]["genre"]["enum"]
            and isinstance(obj["tags"], list) and len(obj["tags"]) <= 3)


msgs = [{"role": "user", "content": "Write a short review of the movie The Matrix. Answer with a sentence or two of "
                                    "prose first, then the details."}]   # tempts the model away from pure JSON
ok = True
t = time.time()
code, o = post({"messages": msgs, "max_tokens": 2048, "temperature": 0, "response_format": RF})
c = o["choices"][0]["message"]["content"]
try:
    obj = json.loads(c)
except (json.JSONDecodeError, TypeError):
    obj = None
ok &= check("schema, non-streamed", code == 200 and valid(obj), f"{time.time() - t:.1f} s {c[:120]!r}")

code, ev = post({"messages": msgs, "max_tokens": 2048, "temperature": 0, "response_format": RF}, stream=True)
sc = "".join((d["choices"][0]["delta"].get("content") or "") for d in ev if d.get("choices"))
ok &= check("schema, streamed == non-streamed", sc == c, f"{sc[:60]!r}")

code, o2 = post({"messages": msgs, "max_tokens": 2048, "temperature": 0, "response_format": RF, "draft": False})
ok &= check("drafted == serial", o2["choices"][0]["message"]["content"] == c)

code, o3 = post({"messages": msgs, "max_tokens": 2048, "temperature": 0.8, "seed": 7, "response_format": RF})
code, o4 = post({"messages": msgs, "max_tokens": 2048, "temperature": 0.8, "seed": 7, "response_format": RF,
                 "draft": False})
c3 = o3["choices"][0]["message"]["content"]
try:
    v3 = valid(json.loads(c3))
except (json.JSONDecodeError, TypeError):
    v3 = False
ok &= check("sampled: valid, drafted == serial", v3 and c3 == o4["choices"][0]["message"]["content"], f"{c3[:60]!r}")

code, o = post({"messages": [{"role": "user", "content": "List three colors."}], "max_tokens": 512, "temperature": 0,
                "response_format": {"type": "json_object"}})
c = o["choices"][0]["message"]["content"]
try:
    json.loads(c)
    jo = True
except (json.JSONDecodeError, TypeError):
    jo = False
ok &= check("json_object", jo, f"{c[:80]!r}")

code, o = post({"messages": msgs, "max_tokens": 64, "response_format": {"type": "json_schema", "json_schema": {
    "name": "bad", "schema": {"type": "object", "properties": {"a": {"type": "no-such-type"}}}}}})
ok &= check("invalid schema -> 400", code == 400, str(o)[:100])

code, o = post({"messages": [{"role": "user", "content": "What is the weather in Oslo? Use the tool."}], "tools": TOOLS,
                "max_tokens": 2048, "temperature": 0, "response_format": RF})
m = o["choices"][0]["message"]
ok &= check("tools + response_format: tool call allowed", bool(m.get("tool_calls")),
            str(m.get("tool_calls") or m.get("content"))[:100])

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
