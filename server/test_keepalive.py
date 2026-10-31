"""A stream that holds a tool call back still writes: vserve with a fake engine (no GPU), python3 test_keepalive.py

After <tool_call> the splitter writes nothing until the generation ends (the calls are parsed then), so a long tool call
was a silent stream that agent clients cut as stalled (Glyph: 90 s). The fake engine streams a reasoning, then a long
tool call at a steady token rate; the gaps between the SSE events the client receives must stay near KEEPALIVE_S.
"""
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vserve

KEEPALIVE = 0.2   # the test's interval (vserve's default is 5 s)
TOK_S = 0.01      # one token per 10 ms
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}}}}}]
REPLY = ("let me write it</think><tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
         "<arg_key>content</arg_key><arg_value>" + "x" * 150 + "</arg_value></tool_call>")   # ~1.9 s of tokens


class CharTk:
    """One token per character (Detok decodes windows of ids)."""

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class FakeTok:
    tk, tc_style, qwen_media, stop_ids, think_end, tool_call = CharTk(), "glm", False, [0], -1, -1
    sampling = {}

    def chat(self, messages, kwargs, tools=None):
        return "<|user|>hi<|assistant|><think>"   # generation starts inside the reasoning

    def encode(self, s):
        return [ord(c) for c in s]

    def snap_at(self, ids):
        return 0


class FakeEngine:
    grammar, vision_max = False, 0

    def generate(self, ids, on_tokens, max_new, **_):
        for _ in range(5):   # a prompt in chunks: the empty callbacks between them
            time.sleep(TOK_S)
            if on_tokens([]) is False:
                break
        for c in REPLY:
            time.sleep(TOK_S)
            if on_tokens([ord(c)]) is False:
                break
        return {"prompt_tokens": len(ids), "new_tokens": len(REPLY), "steps": len(REPLY), "drafted": 0, "accepted": 0,
                "prefill_s": 0.05, "decode_s": len(REPLY) * TOK_S, "cached_tokens": 0}


def stream_events(port):
    """[(seconds since the request, parsed event)] of one streamed chat request."""
    body = {"model": "m", "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "write a.txt"}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, out = time.monotonic(), []
    with urllib.request.urlopen(req, timeout=30) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append((time.monotonic() - t0, json.loads(line[6:])))
    return out


def main():
    vserve.KEEPALIVE_S = KEEPALIVE
    srv = ThreadingHTTPServer(("127.0.0.1", 0), vserve.make_handler(FakeEngine(), FakeTok(), "m"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ev = stream_events(srv.server_address[1])
    finally:
        srv.shutdown()
    times = [t for t, _ in ev]
    gaps = [b - a for a, b in zip([0.0] + times, times)]
    deltas = [e["choices"][0]["delta"] for _, e in ev if e.get("choices")]
    reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
    calls = [c for d in deltas for c in d.get("tool_calls") or []]
    total = len(REPLY) * TOK_S
    print(f"stream {times[-1]:.2f} s, {len(ev)} events, longest gap {max(gaps):.2f} s (keep-alive {KEEPALIVE} s)")
    assert reasoning == "let me write it", reasoning
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"path": "a.txt", "content": "x" * 150}, calls
    assert max(gaps) < 2 * KEEPALIVE, f"a {max(gaps):.2f} s silence in a {total:.1f} s stream (keep-alive {KEEPALIVE} s)"
    # a keep-alive is an empty delta: nothing for a client to add to the reply, no finish
    alive = [d for d in deltas if not d]
    assert alive and all(e["choices"][0]["finish_reason"] is None for _, e in ev if e.get("choices") and not e["choices"][0]["delta"])
    # and it only fills silence: at most one per interval, not one per held-back token
    assert len(alive) <= total / KEEPALIVE + 2, len(alive)
    print("keepalive: all tests pass")


if __name__ == "__main__":
    main()
