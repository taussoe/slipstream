"""OpenAI tool calling and reasoning for vserve: request preparation for the chat templates, output parsing.

Formats the model families emit (each checkpoint's chat template documents its own):
  Qwen3.8 (qwen3-coder style)  <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
  GLM-5.3                      <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
  DeepSeek-V4.1 (DSML)         <｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="K" string="true|false">V
                               </｜DSML｜ parameter>\n...</｜DSML｜ invoke>\n</｜DSML｜ calls>  (string="false": V is JSON)
  JSON (fallback)              <tool_call>{"name": NAME, "arguments": {...}}</tool_call>
Reasoning: text before </think> (the prompt may already open <think>) goes to reasoning_content.
"""
import json
import re
import uuid

TC_OPEN, TC_CLOSE = "<tool_call>", "</tool_call>"
DSML_OPEN, DSML_CLOSE = "<｜DSML｜ calls>", "</｜DSML｜ calls>"
_DSML_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"]*)">(.*?)(?:</｜DSML｜ invoke>|$)', re.S)
_DSML_PARAM = re.compile(r'<｜DSML｜ parameter name="([^"]*)"(?: string="(true|false)")?>(.*?)</｜DSML｜ parameter>', re.S)
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

_QWEN_FN = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
_QWEN_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
_GLM_ARG = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def prepare_messages(messages):
    """OpenAI messages -> what the templates iterate: tool_call arguments as dicts (OpenAI sends JSON strings)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"arguments": args}
                fn["arguments"] = args if isinstance(args, dict) else {"arguments": args}
                tc["function"] = fn
                # GLM's template reads name / arguments at the top level, Qwen's under function
                tc.setdefault("name", fn.get("name"))
                tc.setdefault("arguments", fn["arguments"])
                calls.append(tc)
            m["tool_calls"] = calls
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def opens_thinking(prompt):
    """True when the rendered prompt leaves a <think> block open (generation starts inside the reasoning)."""
    i = prompt.rfind(THINK_OPEN)
    return i >= 0 and prompt.find(THINK_CLOSE, i) < 0


def split_reasoning(text, in_think):
    """(reasoning, content, complete): complete = the reasoning block is closed (or there was none)."""
    if not in_think:
        s = text.lstrip()
        if not s.startswith(THINK_OPEN):
            return "", text, True
        text = s[len(THINK_OPEN):]
    j = text.find(THINK_CLOSE)
    if j < 0:
        return text, "", False
    return text[:j], text[j + len(THINK_CLOSE):], True


def _schema_types(tools):
    types = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties")) or {}
        types[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    return types


def _value(raw, typ):
    if typ == "string":
        return raw
    s = raw.strip()
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        if typ is None and s in ("True", "False"):
            return s == "True"
        return raw


def _parse_one(body, types):
    body = body.strip()
    if body.startswith("{"):   # JSON style
        try:
            o = json.loads(body)
            args = o.get("arguments", o.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            return o.get("name"), args
        except (json.JSONDecodeError, AttributeError):
            pass
    m = _QWEN_FN.search(body)
    if m:
        name = m.group(1).strip()
        t = types.get(name, {})
        return name, {k.strip(): _value(v, t.get(k.strip())) for k, v in _QWEN_PARAM.findall(m.group(2))}
    j = body.find("<arg_key>")
    name = (body if j < 0 else body[:j]).strip()
    t = types.get(name, {})
    return name, {k.strip(): _value(v, t.get(k.strip())) for k, v in _GLM_ARG.findall(body)}


def _call(name, args):
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def tc_start(content):
    """Index of the first tool-call block (<tool_call> or DSML), -1 if none."""
    ks = [k for k in (content.find(TC_OPEN), content.find(DSML_OPEN)) if k >= 0]
    return min(ks) if ks else -1


def _parse_dsml(content, i, types):
    calls = []
    end = content.find(DSML_CLOSE, i)
    block = content[i + len(DSML_OPEN):end if end >= 0 else len(content)]
    for name, body in _DSML_INVOKE.findall(block):
        t = types.get(name, {})
        args = {}
        for k, string, v in _DSML_PARAM.findall(body):
            # string="true": as is; "false": JSON; no attribute: by the tool schema's type
            args[k] = v if string == "true" else _value(v, None if string == "false" else t.get(k))
        calls.append(_call(name, args))
    return calls


def parse_tool_calls(content, tools):
    """(content without the calls or None, [OpenAI tool_calls])."""
    i = tc_start(content)
    if i < 0 or not tools:
        return content, []
    types = _schema_types(tools)
    if content.startswith(DSML_OPEN, i):
        calls = _parse_dsml(content, i, types)
        if not calls:
            return content, []
        text = content[:i].strip()
        return (text or None), calls
    calls, pos = [], i
    while pos >= 0:
        end = content.find(TC_CLOSE, pos)
        body = content[pos + len(TC_OPEN):end if end >= 0 else len(content)]
        name, args = _parse_one(body, types)
        if name:
            calls.append(_call(name, args))
        if end < 0:
            break
        pos = content.find(TC_OPEN, end)
    if not calls:
        return content, []
    text = content[:i].strip()
    return (text or None), calls


def _holdback(s, tag):
    """Length of the longest suffix of s that is a proper prefix of tag (may still become the tag)."""
    for k in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:k]):
            return k
    return 0


def extract_json(text):
    """JSON mode without constrained decoding (best effort): the JSON value of a reply that wraps it in a code fence
    or a sentence; the text unchanged when no complete JSON value is found."""
    t = text.strip()
    try:
        json.loads(t)
        return t
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"```(?:json)?\s*\n(.*?)\n?```", t, re.S)
    if m:
        try:
            json.loads(m.group(1))
            return m.group(1).strip()
        except (json.JSONDecodeError, ValueError):
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch in "{[":
            try:
                _, end = dec.raw_decode(t[i:])
                return t[i:i + end]
            except (json.JSONDecodeError, ValueError):
                continue
    return text


class StreamSplitter:
    """Incremental split of streamed text into reasoning / content deltas; content stops at the first tool-call block
    (the calls are parsed at the end). Holds back partial tags and (with tools) trailing whitespace."""

    def __init__(self, in_think, tools, json_mode=False):
        self.in_think, self.tools, self.json_mode = in_think, tools, json_mode
        self.text, self.sent_r, self.sent_c = "", 0, 0

    def _content(self, r, c, final):
        if r or self.in_think:
            c = c.lstrip("\n")
        if self.tools:
            k = tc_start(c)
            if k >= 0:
                c = c[:k].rstrip()
            elif not final:
                c = c[:len(c) - max(_holdback(c, TC_OPEN), _holdback(c, DSML_OPEN))].rstrip()
        return c

    def _emit(self, final):
        r, c, done = split_reasoning(self.text, self.in_think)
        out = []
        if not done and not final:
            r = r[:len(r) - _holdback(r, THINK_CLOSE)]
        if final:
            r = r.rstrip("\n")
        if len(r) > self.sent_r:
            out.append(("reasoning", r[self.sent_r:]))
            self.sent_r = len(r)
        if done and (final or not self.json_mode):   # JSON mode: the content once, extracted at the end
            c = self._content(r, c, final)
            if self.json_mode and not parse_tool_calls(c, self.tools)[1]:
                c = extract_json(c)
            if len(c) > self.sent_c:
                out.append(("content", c[self.sent_c:]))
                self.sent_c = len(c)
        return out

    def push(self, piece):
        self.text += piece
        return self._emit(False)

    def finish(self):
        """Remaining deltas and the tool calls."""
        out = self._emit(True)
        _, c, _ = split_reasoning(self.text, self.in_think)
        return out, parse_tool_calls(c, self.tools)[1]


def final_message(text, in_think, tools, json_mode=False):
    """Non-streamed assistant message: content, reasoning_content, tool_calls."""
    r, c, _ = split_reasoning(text, in_think)
    content, calls = parse_tool_calls(c, tools)
    if json_mode and not calls and content:
        content = extract_json(content)
    msg = {"role": "assistant", "content": (content.lstrip("\n") if (content and r) else content)}
    if r:
        msg["reasoning_content"] = r.strip("\n")
    if calls:
        msg["tool_calls"] = calls
    return msg
