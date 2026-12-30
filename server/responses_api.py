"""OpenAI Responses API (/v1/responses) translation layer for Slipstream router.

Translates POST /v1/responses requests (string or message-list `input`, `instructions`,
`max_output_tokens`, `tools`, `stream`, `reasoning`) into /v1/chat/completions payloads
and converts responses / SSE chunks back to Responses API format including real
`input_tokens_details.cached_tokens`.
"""
import json
import time
import uuid


def to_chat_request(req, target_model):
    """Convert an OpenAI /v1/responses JSON body to an OpenAI /v1/chat/completions body."""
    msgs = []
    if req.get("instructions"):
        msgs.append({"role": "system", "content": str(req["instructions"])})
    inp = req.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "function_call_output":
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": str(item.get("output", "")),
                    })
                else:
                    role = item.get("role", "user")
                    content = item.get("content", "")
                    if isinstance(content, list):
                        parts = []
                        for p in content:
                            if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text"):
                                parts.append(str(p.get("text", "")))
                            elif isinstance(p, str):
                                parts.append(p)
                        content = "\n".join(parts)
                    msgs.append({"role": role, "content": content})

    chat = {
        "model": target_model,
        "messages": msgs or [{"role": "user", "content": ""}],
        "stream": bool(req.get("stream")),
    }
    if req.get("max_output_tokens") is not None:
        chat["max_tokens"] = int(req["max_output_tokens"])
    for k in ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "tools", "tool_choice", "steer", "abliterate"):
        if k in req and req[k] is not None:
            chat[k] = req[k]
    if isinstance(req.get("reasoning"), dict) and req["reasoning"].get("effort"):
        eff = str(req["reasoning"]["effort"])
        chat["reasoning_effort"] = eff
        if eff.lower() in ("off", "none"):
            chat["chat_template_kwargs"] = {"enable_thinking": False}
    if chat["stream"]:
        chat["stream_options"] = {"include_usage": True}
    return chat


def _usage_obj(u):
    u = u or {}
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {
        "input_tokens": pt,
        "output_tokens": ct,
        "total_tokens": pt + ct,
        "input_tokens_details": {"cached_tokens": cached},
    }


def to_responses_object(chat_resp, model_id, rid=None):
    """Convert a non-streaming /v1/chat/completions response dict to an OpenAI Responses API object."""
    rid = rid or ("resp_" + uuid.uuid4().hex[:24])
    ch = (chat_resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    output = []
    if msg.get("reasoning_content"):
        output.append({
            "id": "rs_" + uuid.uuid4().hex[:20],
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": msg["reasoning_content"]}],
        })
    if text or not msg.get("tool_calls"):
        output.append({
            "id": "msg_" + uuid.uuid4().hex[:20],
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        output.append({
            "id": "fc_" + uuid.uuid4().hex[:20],
            "type": "function_call",
            "call_id": tc.get("id") or "call_" + uuid.uuid4().hex[:16],
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
            "status": "completed",
        })
    out = {
        "id": rid,
        "object": "response",
        "created_at": int(chat_resp.get("created") or time.time()),
        "status": "completed",
        "model": model_id,
        "output": output,
        "output_text": text,
        "usage": _usage_obj(chat_resp.get("usage")),
    }
    if chat_resp.get("slipstream"):
        out["slipstream"] = chat_resp["slipstream"]
    return out


def sse_event(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class ResponsesStreamConverter:
    """Converts OpenAI chat.completion.chunk SSE lines into /v1/responses SSE events."""

    def __init__(self, model_id):
        self.model = model_id
        self.rid = "resp_" + uuid.uuid4().hex[:24]
        self.msg_id = "msg_" + uuid.uuid4().hex[:20]
        self.started = False
        self.parts = []
        self.usage = {}

    def _start(self):
        self.started = True
        return sse_event("response.created", {
            "type": "response.created",
            "response": {
                "id": self.rid, "object": "response", "status": "in_progress",
                "model": self.model, "output": [],
            },
        })

    def feed(self, line):
        out = b"" if self.started else self._start()
        s = line.strip()
        if not s.startswith("data:"):
            return out
        payload = s[5:].strip()
        if payload == "[DONE]":
            return out
        try:
            j = json.loads(payload)
        except ValueError:
            return out
        if j.get("usage"):
            self.usage = j["usage"]
        for ch in j.get("choices") or []:
            delta = ch.get("delta") or {}
            txt = delta.get("content") or ""
            if txt:
                self.parts.append(txt)
                out += sse_event("response.output_text.delta", {
                    "type": "response.output_text.delta",
                    "item_id": self.msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": txt,
                })
        return out

    def close(self):
        out = b"" if self.started else self._start()
        full = "".join(self.parts)
        resp_obj = {
            "id": self.rid,
            "object": "response",
            "status": "completed",
            "model": self.model,
            "output": [{
                "id": self.msg_id, "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": full, "annotations": []}],
            }],
            "output_text": full,
            "usage": _usage_obj(self.usage),
        }
        out += sse_event("response.completed", {"type": "response.completed", "response": resp_obj})
        return out
