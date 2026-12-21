"""Streaming keep-alive & incremental tool-call streaming: vserve with a fake engine (no GPU), python3 test_keepalive.py

1. String tool-call arguments stream incrementally as OpenAI delta.tool_calls chunks (preventing stall timeouts in
   clients like omp that ignore empty delta: {} keep-alive chunks).
2. When output truly has to be held back (e.g. non-string JSON arguments, JSON mode, or prompt-chunk prefill pauses),
   keep_alive() still emits empty delta: {} events near KEEPALIVE_S.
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

KEEPALIVE = 0.2   # the test's interval (vserve's default is 2 s)
TOK_S = 0.01      # one token per 10 ms
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "meta": {"type": "object"}}}}}]
REPLY_STREAM_TC = ("let me write it</think><tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
                   "<arg_key>content</arg_key><arg_value>" + "x" * 150 + "</arg_value></tool_call>")
REPLY_HELD_TC = ("holding json</think><tool_call>write_file<arg_key>meta</arg_key><arg_value>{\"pad\":\"" + "y" * 120 + "\"}</arg_value></tool_call>")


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

    def __init__(self, reply):
        self.reply = reply

    def generate(self, ids, on_tokens, max_new, **_):
        for _ in range(5):   # a prompt in chunks: the empty callbacks between them
            time.sleep(TOK_S)
            if on_tokens([]) is False:
                break
        for c in self.reply:
            time.sleep(TOK_S)
            if on_tokens([ord(c)]) is False:
                break
        return {"prompt_tokens": len(ids), "new_tokens": len(self.reply), "steps": len(self.reply), "drafted": 0, "accepted": 0,
                "prefill_s": 0.05, "decode_s": len(self.reply) * TOK_S, "cached_tokens": 0}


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


def reassemble_tool_calls(deltas):
    by_idx = {}
    for d in deltas:
        for tc in d.get("tool_calls") or []:
            idx = tc["index"]
            if idx not in by_idx:
                by_idx[idx] = {"id": tc.get("id"), "type": tc.get("type"),
                               "function": {"name": (tc.get("function") or {}).get("name", ""), "arguments": ""}}
            fn = tc.get("function") or {}
            if fn.get("arguments"):
                by_idx[idx]["function"]["arguments"] += fn["arguments"]
    return [by_idx[i] for i in sorted(by_idx)]


def run_case(reply):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), vserve.make_handler(FakeEngine(reply), FakeTok(), "m"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        return stream_events(srv.server_address[1])
    finally:
        srv.shutdown()


def main():
    vserve.KEEPALIVE_S = KEEPALIVE

    # Case 1: string tool-call argument streams incrementally in real time
    ev = run_case(REPLY_STREAM_TC)
    times = [t for t, _ in ev]
    gaps = [b - a for a, b in zip([0.0] + times, times)]
    deltas = [e["choices"][0]["delta"] for _, e in ev if e.get("choices")]
    reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
    tc_events = [d for d in deltas if d.get("tool_calls")]
    calls = reassemble_tool_calls(deltas)
    print(f"stream_tc {times[-1]:.2f} s, {len(ev)} events ({len(tc_events)} tool_call deltas), longest gap {max(gaps):.2f} s")
    assert reasoning == "let me write it", reasoning
    assert len(tc_events) > 20, f"expected incremental tool_call deltas, got {len(tc_events)}"
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"path": "a.txt", "content": "x" * 150}, calls
    assert max(gaps) < 2 * KEEPALIVE, f"a {max(gaps):.2f} s silence in stream_tc"

    # Case 2: buffered non-string JSON argument still gets empty keep-alive deltas while held back
    ev2 = run_case(REPLY_HELD_TC)
    times2 = [t for t, _ in ev2]
    gaps2 = [b - a for a, b in zip([0.0] + times2, times2)]
    deltas2 = [e["choices"][0]["delta"] for _, e in ev2 if e.get("choices")]
    calls2 = reassemble_tool_calls(deltas2)
    total2 = len(REPLY_HELD_TC) * TOK_S
    print(f"held_tc   {times2[-1]:.2f} s, {len(ev2)} events, longest gap {max(gaps2):.2f} s (keep-alive {KEEPALIVE} s)")
    assert len(calls2) == 1 and json.loads(calls2[0]["function"]["arguments"]) == {"meta": {"pad": "y" * 120}}, calls2
    assert max(gaps2) < 2 * KEEPALIVE, f"a {max(gaps2):.2f} s silence in a {total2:.1f} s stream"
    alive = [d for d in deltas2 if not d]
    assert alive and all(e["choices"][0]["finish_reason"] is None for _, e in ev2 if e.get("choices") and not e["choices"][0]["delta"])
    assert len(alive) <= total2 / KEEPALIVE + 2, len(alive)
    print("keepalive: all tests pass")


if __name__ == "__main__":
    main()
