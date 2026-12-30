"""Anthropic Messages API (POST /v1/messages) on top of an OpenAI chat-completions backend: request and response
translation, and a streaming converter from OpenAI chunks to Anthropic events. Used by router.py, so every chat model
behind the router speaks both APIs. Standard library only.

Mapping:
- system (string or text blocks) -> a system message.
- user / assistant content blocks:
  - text -> content;
  - tool_use -> assistant tool_calls;
  - tool_result -> "tool" messages;
  - image (base64) -> an image_url part;
  - thinking blocks of earlier turns are dropped.
- tools / tool_choice -> OpenAI functions (input_schema -> parameters; auto / any / tool / none).
- thinking {"type": "enabled"} turns the model's reasoning on, else off.
- Responses: reasoning_content -> thinking blocks, content -> text, tool_calls -> tool_use blocks; finish_reason
  stop / length / tool_calls -> end_turn / max_tokens / tool_use.
"""
import json
import uuid

STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "content_filter": "end_turn", None: "end_turn"}


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def to_openai(req, model_id):
    """OpenAI chat-completions request of an Anthropic Messages request."""
    msgs = []
    if req.get("system"):
        msgs.append({"role": "system", "content": _text(req["system"])})
    for m in req.get("messages", []):
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        parts, calls, results = [], [], []
        for b in content or []:
            t = b.get("type")
            if t == "text":
                parts.append({"type": "text", "text": b.get("text", "")})
            elif t == "image" and (b.get("source") or {}).get("type") == "base64":
                s = b["source"]
                parts.append({"type": "image_url", "image_url": {"url": f"data:{s.get('media_type', 'image/png')};base64,{s.get('data', '')}"}})
            elif t == "tool_use":
                calls.append({"id": b.get("id") or "toolu_" + uuid.uuid4().hex[:20], "type": "function",
                              "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            elif t == "tool_result":
                c = b.get("content")
                text = c if isinstance(c, str) else _text(c)
                if b.get("is_error"):
                    text = "Error: " + text
                results.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": text})
        msgs.extend(results)   # tool results answer the previous assistant turn's calls, before any new user text
        if role == "assistant":
            m2 = {"role": "assistant", "content": "".join(p["text"] for p in parts if p["type"] == "text") or None}
            if calls:
                m2["tool_calls"] = calls
            if m2["content"] is not None or calls:
                msgs.append(m2)
        elif parts:
            only_text = all(p["type"] == "text" for p in parts)
            msgs.append({"role": role, "content": "".join(p["text"] for p in parts) if only_text else parts})
    out = {"model": model_id, "messages": msgs, "max_tokens": req.get("max_tokens"), "stream": bool(req.get("stream"))}
    for k in ("temperature", "top_p", "top_k", "min_p"):
        if req.get(k) is not None:
            out[k] = req[k]
    if req.get("stop_sequences"):
        out["stop"] = req["stop_sequences"]
    if req.get("tools"):
        out["tools"] = [{"type": "function", "function": {"name": t.get("name"), "description": t.get("description", ""),
                                                          "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}}
                        for t in req["tools"] if t.get("name")]
    tc = req.get("tool_choice") or {}
    if tc.get("type") == "any":
        out["tool_choice"] = "required"
    elif tc.get("type") == "tool":
        out["tool_choice"] = {"type": "function", "function": {"name": tc.get("name")}}
    elif tc.get("type") == "none":
        out["tool_choice"] = "none"
    thinking = (req.get("thinking") or {}).get("type") == "enabled"
    out["chat_template_kwargs"] = {"enable_thinking": thinking, "thinking": thinking}
    if out["stream"]:
        out["stream_options"] = {"include_usage": True}
    return out


def _anthropic_usage(u):
    prompt = int(u.get("prompt_tokens") or 0)
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    cached = max(0, min(cached, prompt))
    out = {
        "input_tokens": max(0, prompt - cached),
        "output_tokens": int(u.get("completion_tokens") or 0),
    }
    if cached > 0:
        out["cache_read_input_tokens"] = cached
    if prompt > cached:
        out["cache_creation_input_tokens"] = prompt - cached
    return out


def from_openai(resp, model_id):
    """Anthropic message of a (non-streamed) OpenAI chat completion."""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = []
    if msg.get("reasoning_content"):
        content.append({"type": "thinking", "thinking": msg["reasoning_content"], "signature": ""})
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
        except ValueError:
            args = {"_raw": c["function"].get("arguments")}
        content.append({"type": "tool_use", "id": c.get("id") or "toolu_" + uuid.uuid4().hex[:20], "name": c["function"]["name"], "input": args})
    u = resp.get("usage") or {}
    return {"id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant", "model": model_id, "content": content,
            "stop_reason": STOP.get(ch.get("finish_reason"), "end_turn"), "stop_sequence": None,
            "usage": _anthropic_usage(u)}


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class StreamConverter:
    """Feeds OpenAI SSE lines, yields Anthropic SSE event bytes."""

    def __init__(self, model_id):
        self.model = model_id
        self.block = None      # (kind, index) of the open content block: kind thinking | text | tool:<openai index>
        self.next_index = 0
        self.finish = None
        self.usage = {}
        self.started = False

    def _start(self):
        self.started = True
        return sse("message_start", {"type": "message_start", "message": {
            "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})

    def _open(self, kind, block):
        out = b""
        if self.block and self.block[0] != kind:
            out += sse("content_block_stop", {"type": "content_block_stop", "index": self.block[1]})
            self.block = None
        if not self.block:
            self.block = (kind, self.next_index)
            self.next_index += 1
            out += sse("content_block_start", {"type": "content_block_start", "index": self.block[1], "content_block": block})
        return out

    def feed(self, line):
        out = b"" if self.started else self._start()
        line = line.strip()
        if not line.startswith("data:"):
            return out
        data = line[5:].strip()
        if data == "[DONE]":
            return out
        try:
            j = json.loads(data)
        except ValueError:
            return out
        if j.get("error"):
            return out + sse("error", {"type": "error", "error": {"type": "api_error", "message": str(j["error"].get("message", j["error"]))}})
        if j.get("usage"):
            self.usage = j["usage"]
        for ch in j.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("reasoning_content"):
                out += self._open("thinking", {"type": "thinking", "thinking": ""})
                out += sse("content_block_delta", {"type": "content_block_delta", "index": self.block[1],
                                                   "delta": {"type": "thinking_delta", "thinking": d["reasoning_content"]}})
            if d.get("content"):
                out += self._open("text", {"type": "text", "text": ""})
                out += sse("content_block_delta", {"type": "content_block_delta", "index": self.block[1],
                                                   "delta": {"type": "text_delta", "text": d["content"]}})
            for tc in d.get("tool_calls") or []:
                kind = f"tool:{tc.get('index', 0)}"
                f = tc.get("function") or {}
                out += self._open(kind, {"type": "tool_use", "id": tc.get("id") or "toolu_" + uuid.uuid4().hex[:20],
                                         "name": f.get("name", ""), "input": {}})
                if f.get("arguments"):
                    out += sse("content_block_delta", {"type": "content_block_delta", "index": self.block[1],
                                                       "delta": {"type": "input_json_delta", "partial_json": f["arguments"]}})
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]
        return out

    def close(self):
        out = b"" if self.started else self._start()
        if self.block:
            out += sse("content_block_stop", {"type": "content_block_stop", "index": self.block[1]})
            self.block = None
        out += sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": STOP.get(self.finish, "end_turn"), "stop_sequence": None},
                                     "usage": _anthropic_usage(self.usage)})
        out += sse("message_stop", {"type": "message_stop"})
        return out
