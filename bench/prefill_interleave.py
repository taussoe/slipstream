"""Streams that decode while a long uncached prompt prefills: how long are they silent, and what does it cost the prompt?

    python3 bench/prefill_interleave.py [http://127.0.0.1:8080] [--decoders 3] [--long-words 54000] [--tool-call]

Run once per scheduler policy (the server started with VE_DECODE_STARVE_MS=-1: prefill-first; unset: interleaved) and
compare. Measures, during the long prompt's prefill (from its request to its first token):
  - each decoding stream's longest silence between token chunks (keep-alive chunks with no text do not count) and its
    tokens per second, next to its tokens per second before the long prompt arrived
  - the long prompt's time to first token (TTFT) and its prompt / cached tokens (cached must be 0: a cache miss)
  - --tool-call: one more stream, a chat request that writes a long file through a tool call (held back by the server
    until the call ends: keep-alives only), its longest gap between ANY two SSE events, keep-alives included
  - an output digest per decoder (greedy): equal digests across both policies = interleaving changes no output
The long prompt is random words behind a random nonce, so no request ever shares its prefix.
"""
import argparse
import hashlib
import json
import random
import threading
import time
import urllib.request

WORDS = ("time year people way day man thing woman life child world school state family student group country problem "
         "hand part place case week company system program question work government number night point home water room "
         "mother area money story fact month lot right study book eye job word business issue side kind head house "
         "service friend father power hour game line end member law car city community name president team minute idea "
         "kid body information back parent face others level office door health person art war history party result").split()


def post(base, path, body):
    return urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(body).encode(),
                                                         {"Content-Type": "application/json"}), timeout=1800)


def events(resp):
    """(arrival time, parsed event) per SSE data line."""
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            yield time.monotonic(), json.loads(line[6:])


class Stream(threading.Thread):
    def __init__(self, base, path, body):
        super().__init__(daemon=True)
        self.base, self.path, self.body = base, path, body
        self.text_at, self.any_at, self.text, self.usage, self.error = [], [], "", {}, None

    def run(self):
        try:
            with post(self.base, self.path, dict(self.body, stream=True, stream_options={"include_usage": True})) as r:
                for t, e in events(r):
                    self.any_at.append(t)
                    if e.get("usage"):
                        self.usage = e["usage"]
                    for ch in e.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = ch.get("text") or d.get("content") or d.get("reasoning_content") or ""
                        if d.get("tool_calls"):
                            piece = json.dumps(d["tool_calls"])
                        if piece:
                            self.text_at.append((t, len(piece)))
                            self.text += piece
        except Exception as ex:   # noqa: BLE001 (reported, not raised: the other streams' numbers still count)
            self.error = repr(ex)

    def tok_per_char(self):
        return self.usage.get("completion_tokens", 0) / max(1, len(self.text))

    def window(self, a, b):
        """(longest silence between text chunks in [a, b] in s, tokens per second in [a, b])."""
        prev, gap, chars = a, 0.0, 0
        for t, n in self.text_at:
            if t < a:
                continue
            gap = max(gap, min(t, b) - prev)
            if t > b:
                break
            prev, chars = t, chars + n
        else:
            gap = max(gap, b - prev)
        return gap, chars * self.tok_per_char() / max(1e-9, b - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8080")
    ap.add_argument("--decoders", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=3000)
    ap.add_argument("--long-words", type=int, default=54000, help="~1.3 tokens per word: 54000 -> ~70k tokens")
    ap.add_argument("--tool-call", action="store_true")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
    rng = random.Random()

    dec = [Stream(base, "/v1/completions", {"model": model, "prompt": f"Story {i}: Once upon a time in the city of "
                                            f"{['Aarhus', 'Bergen', 'Turku', 'Malmo', 'Reykjavik'][i % 5]}, there lived",
                                            "max_tokens": a.decode_tokens, "temperature": 0, "ignore_eos": True})
           for i in range(a.decoders)]
    for s in dec:
        s.start()
    t_dec = time.monotonic()
    while min((len(s.text_at) for s in dec), default=99) < 30:
        time.sleep(0.05)
    tool = None
    if a.tool_call:
        tool = Stream(base, "/v1/chat/completions", {"model": model, "temperature": 0, "max_tokens": 6000,
                      "chat_template_kwargs": {"enable_thinking": False}, "tool_choice": "required",
                      "tools": [{"type": "function", "function": {"name": "write_file", "description": "Write a file",
                                 "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                "content": {"type": "string"}}, "required": ["path", "content"]}}}],
                      "messages": [{"role": "user", "content": "Write a Python module tetris.py: a complete terminal "
                                    "Tetris with curses, all seven pieces, rotation, line clears, scoring, levels, a "
                                    "next-piece preview and a pause key. At least 400 lines. Use write_file."}]})
        tool.start()
        time.sleep(3)   # the tool call is under way before the long prompt arrives
    nonce = f"{rng.getrandbits(64):016x}"
    long_body = {"model": model, "max_tokens": 1, "temperature": 0,
                 "prompt": f"[{nonce}] " + " ".join(rng.choice(WORDS) for _ in range(a.long_words)) + "\nSummary:"}
    t0 = time.monotonic()
    first = None
    with post(base, "/v1/completions", dict(long_body, stream=True, stream_options={"include_usage": True})) as r:
        usage = {}
        for t, e in events(r):
            if first is None and any(ch.get("text") for ch in e.get("choices") or []):
                first = t
            usage = e.get("usage") or usage
    first = first or time.monotonic()
    for s in dec + ([tool] if tool else []):
        s.join()
    ttft = first - t0
    print(f"long prompt: {usage.get('prompt_tokens')} tokens, cached "
          f"{(usage.get('prompt_tokens_details') or {}).get('cached_tokens')}, TTFT {ttft:.1f} s")
    for i, s in enumerate(dec):
        if s.error:
            print(f"decoder {i}: ERROR {s.error}")
            continue
        _, before = s.window(t_dec + 2, t0)
        gap, during = s.window(t0, first)
        digest = hashlib.sha256(s.text.encode()).hexdigest()[:12]
        print(f"decoder {i}: longest silence during the prefill {gap:.1f} s, {during:.1f} tok/s during it vs "
              f"{before:.1f} before, {s.usage.get('completion_tokens')} tokens, output {digest}")
    if tool:
        gaps = [b - x for x, b in zip(tool.any_at, tool.any_at[1:])]
        print(f"tool-call stream: {tool.usage.get('completion_tokens')} tokens, {len(tool.any_at)} events, longest gap "
              f"between any two events {max(gaps, default=0):.1f} s{' ERROR ' + tool.error if tool.error else ''}")


if __name__ == "__main__":
    main()
