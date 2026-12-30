"""OpenAI tool calling and reasoning for vserve: request preparation for the chat templates, output parsing.

Formats the model families emit (each checkpoint's chat template documents its own):
  Qwen3.8 (qwen3-coder style)  <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
  GLM-5.3                      <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
  DeepSeek-V4.1 (DSML)         <｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="K" string="true|false">V
                               </｜DSML｜ parameter>\n...</｜DSML｜ invoke>\n</｜DSML｜ calls>  (string="false": V is JSON)
  JSON (fallback)              <tool_call>{"name": NAME, "arguments": {...}}</tool_call>
Reasoning: text before </think> (the prompt may already open <think>) goes to reasoning_content.
"""
import html
import json
import re
import uuid

TC_OPEN, TC_CLOSE = "<tool_call>", "</tool_call>"
DSML_OPEN, DSML_CLOSE = "<｜DSML｜ calls>", "</｜DSML｜ calls>"
_DSML_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"]*)">(.*?)(?:</｜DSML｜ invoke>|$)', re.S)
_DSML_PARAM = re.compile(r'<｜DSML｜ parameter name="([^"]*)"(?: string="(true|false)")?>(.*?)</｜DSML｜ parameter>', re.S)
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
MISTRAL_THINK_OPEN, MISTRAL_THINK_CLOSE = "[THINK]", "[/THINK]"
MISTRAL_TC_OPEN = "[TOOL_CALLS]"
MISTRAL_CALL_ID = "[CALL_ID]"
MISTRAL_ARGS = "[ARGS]"
_MISTRAL_NAME_RE = re.compile(r"[\w.\-]+")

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
    """True when the rendered prompt leaves a <think> or [THINK] block open (generation starts inside the reasoning)."""
    i = prompt.rfind(THINK_OPEN)
    if i >= 0 and prompt.find(THINK_CLOSE, i) < 0:
        return True
    j = prompt.rfind(MISTRAL_THINK_OPEN)
    return j >= 0 and prompt.find(MISTRAL_THINK_CLOSE, j) < 0


def split_reasoning(text, in_think):
    """(reasoning, content, complete): complete = the reasoning block is closed (or there was none)."""
    # Support both <think>...</think> and Mistral [THINK]...[/THINK]
    if not in_think:
        s = text.lstrip()
        if s.startswith(THINK_OPEN):
            text, close_tok = s[len(THINK_OPEN):], THINK_CLOSE
        elif s.startswith(MISTRAL_THINK_OPEN):
            text, close_tok = s[len(MISTRAL_THINK_OPEN):], MISTRAL_THINK_CLOSE
        else:
            return "", text, True
    else:
        j_std = text.find(THINK_CLOSE)
        j_mis = text.find(MISTRAL_THINK_CLOSE)
        if j_mis >= 0 and (j_std < 0 or j_mis < j_std):
            return text[:j_mis], text[j_mis + len(MISTRAL_THINK_CLOSE):], True
        if j_std >= 0:
            return text[:j_std], text[j_std + len(THINK_CLOSE):], True
        return text, "", False
    j = text.find(close_tok)
    if j < 0:
        return text, "", False
    return text[:j], text[j + len(close_tok):], True


def _prop_type(prop):
    """Extract JSON Schema primitive type, unwrapping nullable unions like `anyOf: [{type: string}, {type: null}]`."""
    if not isinstance(prop, dict):
        return None, False
    t = prop.get("type")
    if isinstance(t, str):
        return t, False
    if isinstance(t, list):
        nullable = "null" in t
        non_null = [x for x in t if x != "null"]
        return (non_null[0] if len(non_null) == 1 else None), nullable
    for key in ("anyOf", "oneOf"):
        opts = prop.get(key)
        if isinstance(opts, list):
            opt_types = [o.get("type") for o in opts if isinstance(o, dict) and o.get("type")]
            nullable = "null" in opt_types
            non_null = [x for x in opt_types if x != "null"]
            if len(non_null) == 1:
                return non_null[0], nullable
    return None, False


def _schema_types(tools):
    types = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties")) or {}
        types[fn.get("name")] = {k: _prop_type(v) for k, v in props.items()}
    return types


def _value(raw, typ_info):
    if isinstance(typ_info, tuple):
        typ, nullable = typ_info
    else:
        typ, nullable = typ_info, False
    if typ == "string":
        if nullable and raw.strip() == "null":
            return None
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
    raw_name = (body if j < 0 else body[:j]).strip()
    # Strip stray closing/markup tags quantized GLM checkpoints occasionally emit after the tool name (e.g. "files</arg_value>")
    name = re.sub(r"</?[^>]+>", "", raw_name).strip()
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


INK2_MSG = "<|message_model|>"
INK2_THINK = "<|content_thinking|>"
INK2_TEXT = "<|content_text|>"
INK2_TOOL_JSON = "<|content_invoke_tool_json|>"
INK2_TOOL_TEXT = "<|content_invoke_tool_text|>"
INK2_END = "<|end_message|>"
INK2_EOS = "<|content_model_end_sampling|>"
_INK2_TAGS = (INK2_MSG, INK2_THINK, INK2_TEXT, INK2_TOOL_JSON, INK2_TOOL_TEXT, INK2_END, INK2_EOS)


def _parse_ink2_tool(header_name, body, is_json):
    body = body.strip()
    if is_json:
        try:
            o = json.loads(body)
            name = o.get("name") or header_name
            args = o.get("args", o.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"arguments": args}
            if not isinstance(args, dict):
                args = {"arguments": args}
            return _call(name, args) if name else None
        except (json.JSONDecodeError, AttributeError):
            pass
    if header_name:
        return _call(header_name, {"input": body} if body else {})
    return None


def _parse_ink2_all(text, tools):
    """Parse an Inkling-2 reply into (reasoning, content, calls)."""
    reasoning_parts, content_parts, calls = [], [], []
    s = text.replace(INK2_EOS, "")
    pos = 0
    n = len(s)
    while pos < n:
        mi = s.find(INK2_MSG, pos)
        if mi < 0:
            rem = s[pos:].replace(INK2_END, "")
            if rem:
                content_parts.append(rem)
            break
        if mi > pos:
            rem = s[pos:mi].replace(INK2_END, "")
            if rem:
                content_parts.append(rem)
        hdr_start = mi + len(INK2_MSG)
        # Find earliest content tag after <|message_model|>
        best_i, best_tag = -1, None
        for tag in (INK2_THINK, INK2_TEXT, INK2_TOOL_JSON, INK2_TOOL_TEXT):
            ti = s.find(tag, hdr_start)
            if ti >= 0 and (best_i < 0 or ti < best_i):
                best_i, best_tag = ti, tag
        if best_i < 0:
            break
        header_name = s[hdr_start:best_i].strip()
        body_start = best_i + len(best_tag)
        end_i = s.find(INK2_END, body_start)
        next_msg = s.find(INK2_MSG, body_start)
        if end_i >= 0 and (next_msg < 0 or end_i < next_msg):
            body = s[body_start:end_i]
            pos = end_i + len(INK2_END)
        elif next_msg >= 0:
            body = s[body_start:next_msg]
            pos = next_msg
        else:
            body = s[body_start:]
            pos = n
        if best_tag == INK2_THINK:
            reasoning_parts.append(body)
        elif best_tag == INK2_TEXT:
            content_parts.append(body)
        elif best_tag in (INK2_TOOL_JSON, INK2_TOOL_TEXT):
            if tools:
                tc = _parse_ink2_tool(header_name, body, best_tag == INK2_TOOL_JSON)
                if tc:
                    calls.append(tc)
            else:
                content_parts.append(body)
    return "".join(reasoning_parts), "".join(content_parts), calls


class _ToolCallWriter:
    """Emits OpenAI incremental delta.tool_calls dicts for one call, guaranteeing valid JSON on close()."""

    def __init__(self, index, name):
        self.index = index
        self.id = "call_" + uuid.uuid4().hex[:24]
        self.name = name
        self.opened = False
        self.closed = False
        self.n_params = 0
        self.in_string = False
        self._parts = []

    def _emit(self, frag):
        self._parts.append(frag)
        if not self.opened:
            self.opened = True
            return {"index": self.index, "id": self.id, "type": "function",
                    "function": {"name": self.name, "arguments": frag}}
        return {"index": self.index, "function": {"arguments": frag}}

    def open(self):
        return [] if self.opened else [self._emit("{")]

    def start_string(self, key):
        prefix = ("," if self.n_params else "") + json.dumps(key, ensure_ascii=False) + ':"'
        self.n_params += 1
        self.in_string = True
        return [self._emit(prefix)]

    def write_string(self, text):
        return [self._emit(json.dumps(text, ensure_ascii=False)[1:-1])] if text else []

    def end_string(self):
        if not self.in_string:
            return []
        self.in_string = False
        return [self._emit('"')]

    def write_value(self, key, val):
        frag = ("," if self.n_params else "") + json.dumps(key, ensure_ascii=False) + ":" + json.dumps(val, ensure_ascii=False)
        self.n_params += 1
        return [self._emit(frag)]

    def close(self):
        if self.closed:
            return []
        out = []
        if not self.opened:
            out.extend(self.open())
        if self.in_string:
            out.extend(self.end_string())
        self.closed = True
        out.append(self._emit("}"))
        return out

    def full_call(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": "".join(self._parts)}}


def _coalesce_tc_events(events):
    """Merge consecutive ('tool_call', ...) deltas with the same index within one push()."""
    out = []
    for ev in events:
        if ev[0] == "tool_call" and out and out[-1][0] == "tool_call" and out[-1][1]["index"] == ev[1]["index"]:
            prev, cur = out[-1][1], ev[1]
            if "id" not in cur:
                prev["function"]["arguments"] += cur["function"]["arguments"]
                continue
        out.append(ev)
    return out


def _param_mode(typ_info, force_string=None):
    """Decide whether a parameter value can stream incrementally as a JSON string."""
    if force_string is True:
        return "string", ("string", False)
    if force_string is False:
        return "buffered", (None, False)
    typ, nullable = typ_info if isinstance(typ_info, tuple) else (typ_info, False)
    if typ == "string":
        return ("nullable_string" if nullable else "string"), (typ, nullable)
    return "buffered", (typ, nullable)


class _ParamStream:
    """Streams one tagged parameter value into a _ToolCallWriter until close_tag."""

    def __init__(self, writer, key, close_tag, mode, typ_info, strip_nl=False):
        self.writer = writer
        self.key = key
        self.close_tag = close_tag
        self.mode = mode          # "string" | "nullable_string" | "buffered"
        self.typ_info = typ_info
        self.strip_nl = strip_nl  # Qwen: drop one optional leading/trailing '\n'
        self.lead_checked = not strip_nl
        self.started = False
        self.buf = ""

    def _could_be_null(self, s):
        ls = s.lstrip()
        if not ls:
            return True
        if len(ls) <= 4:
            return "null".startswith(ls)
        return ls.startswith("null") and ls[4:].strip() == ""

    def feed(self, text, final=False):
        """Consume text; returns (events, done, leftover)."""
        self.buf += text
        out = []
        if not self.lead_checked:
            if not self.buf:
                return out, False, ""
            if self.buf[0] == "\n":
                self.buf = self.buf[1:]
            self.lead_checked = True
        j = self.buf.find(self.close_tag)
        if j >= 0:
            val_text = self.buf[:j]
            leftover = self.buf[j + len(self.close_tag):]
            self.buf = ""
            if self.strip_nl and val_text.endswith("\n"):
                val_text = val_text[:-1]
            if self.mode == "string":
                if not self.started:
                    out.extend(self.writer.start_string(self.key))
                    self.started = True
                out.extend(self.writer.write_string(val_text))
                out.extend(self.writer.end_string())
            else:
                out.extend(self.writer.write_value(self.key, _value(val_text, self.typ_info)))
            return [("tool_call", d) for d in out], True, leftover
        if final:
            val_text = self.buf
            self.buf = ""
            if self.strip_nl and val_text.endswith("\n"):
                val_text = val_text[:-1]
            if self.mode == "string" and self.started:
                out.extend(self.writer.write_string(val_text))
                out.extend(self.writer.end_string())
            return [("tool_call", d) for d in out], True, ""
        # Not yet closed: stream safe prefix if string (or nullable_string once "null" is impossible)
        hb = _holdback(self.buf, self.close_tag)
        if self.strip_nl:
            hb = max(hb, _holdback(self.buf, "\n" + self.close_tag))
        safe_len = len(self.buf) - hb
        if self.mode == "nullable_string" and safe_len > 0 and not self._could_be_null(self.buf[:safe_len]):
            self.mode = "string"
        if self.mode == "string":
            if safe_len > 0:
                if not self.started:
                    out.extend(self.writer.start_string(self.key))
                    self.started = True
                out.extend(self.writer.write_string(self.buf[:safe_len]))
                self.buf = self.buf[safe_len:]
            elif not self.started:
                out.extend(self.writer.start_string(self.key))
                self.started = True
        return [("tool_call", d) for d in out], False, ""


_DSML_INVOKE_OPEN = re.compile(r'<｜DSML｜ invoke name="([^"]*)">')
_DSML_PARAM_OPEN = re.compile(r'<｜DSML｜ parameter name="([^"]*)"(?: string="(true|false)")?>')
_DSML_INVOKE_CLOSE = "</｜DSML｜ invoke>"
_DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"

_QWEN_FN_OPEN = re.compile(r"<function=([^>\n]+)>")
_QWEN_PARAM_OPEN = re.compile(r"<parameter=([^>\n]+)>")
_QWEN_FN_CLOSE = "</function>"
_QWEN_PARAM_CLOSE = "</parameter>"

_GLM_ARG_OPEN = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>", re.S)
_GLM_VAL_CLOSE = "</arg_value>"


class _BlockToolParser:
    """Incremental parser for DSML, Qwen (<function=...>), GLM (<arg_key>...), and JSON <tool_call> blocks."""

    def __init__(self, tools):
        self.tools = tools
        self.types = _schema_types(tools)
        self.state = "idle"
        self.buf = ""
        self.writer = None
        self.param = None
        self.calls = []

    def _start_call(self, name):
        self.writer = _ToolCallWriter(len(self.calls), name)
        return [("tool_call", d) for d in self.writer.open()]

    def _finish_call(self):
        if self.writer is None:
            return []
        ev = [("tool_call", d) for d in self.writer.close()]
        self.calls.append(self.writer.full_call())
        self.writer = None
        return ev

    def _emit_full_call(self, name, args):
        w = _ToolCallWriter(len(self.calls), name)
        raw = json.dumps(args, ensure_ascii=False)
        w._parts.append(raw)
        w.opened = w.closed = True
        self.calls.append(w.full_call())
        return [("tool_call", {"index": w.index, "id": w.id, "type": "function",
                               "function": {"name": name, "arguments": raw}})]

    def feed(self, piece, final=False):
        if piece:
            self.buf += piece
        out = []
        while True:
            if self.param is not None:
                text = self.buf
                self.buf = ""
                ev, done, leftover = self.param.feed(text, final=final)
                out.extend(ev)
                if not done:
                    break
                self.param = None
                self.buf = leftover
                continue

            if self.state == "idle":
                k = tc_start(self.buf)
                if k < 0:
                    if final:
                        self.buf = ""
                    else:
                        hb = max(_holdback(self.buf, TC_OPEN), _holdback(self.buf, DSML_OPEN))
                        self.buf = self.buf[len(self.buf) - hb:] if hb else ""
                    break
                if self.buf.startswith(DSML_OPEN, k):
                    self.buf = self.buf[k + len(DSML_OPEN):]
                    self.state = "dsml_block"
                else:
                    self.buf = self.buf[k + len(TC_OPEN):]
                    self.state = "tc_detect"
                continue

            if self.state == "dsml_block":
                mi = _DSML_INVOKE_OPEN.search(self.buf)
                ec = self.buf.find(DSML_CLOSE)
                if ec >= 0 and (mi is None or ec < mi.start()):
                    self.buf = self.buf[ec + len(DSML_CLOSE):]
                    self.state = "idle"
                    continue
                if mi is not None:
                    name = mi.group(1)
                    self.buf = self.buf[mi.end():]
                    out.extend(self._start_call(name))
                    self.state = "dsml_invoke"
                    continue
                break

            if self.state == "dsml_invoke":
                mp = _DSML_PARAM_OPEN.search(self.buf)
                ei = self.buf.find(_DSML_INVOKE_CLOSE)
                ec = self.buf.find(DSML_CLOSE)
                ends = [x for x in (ei, ec) if x >= 0]
                end_pos = min(ends) if ends else -1
                if mp is not None and (end_pos < 0 or mp.start() < end_pos):
                    key, sflag = mp.group(1), mp.group(2)
                    force = True if sflag == "true" else (False if sflag == "false" else None)
                    tinfo = self.types.get(self.writer.name, {}).get(key)
                    mode, norm_tinfo = _param_mode(tinfo, force_string=force)
                    self.buf = self.buf[mp.end():]
                    self.param = _ParamStream(self.writer, key, _DSML_PARAM_CLOSE, mode, norm_tinfo, strip_nl=False)
                    continue
                if end_pos >= 0:
                    out.extend(self._finish_call())
                    if ei >= 0 and ei == end_pos:
                        self.buf = self.buf[ei + len(_DSML_INVOKE_CLOSE):]
                        self.state = "dsml_block"
                    else:
                        self.buf = self.buf[ec + len(DSML_CLOSE):]
                        self.state = "idle"
                    continue
                if final:
                    out.extend(self._finish_call())
                    self.buf = ""
                    self.state = "idle"
                break

            if self.state == "tc_detect":
                s = self.buf.lstrip()
                if not s:
                    if final:
                        self.buf = ""
                        self.state = "idle"
                    break
                if s.startswith("{"):
                    self.buf = s
                    self.state = "tc_json"
                    continue
                if s.startswith("<function="):
                    self.buf = s
                    self.state = "qwen_fn_open"
                    continue
                # Wait if s is still a prefix of "<function=" (e.g. "<f")
                if not final and len(s) < len("<function=") and "<function=".startswith(s):
                    break
                # GLM style: name ends at <arg_key> or </tool_call> (or EOF)
                ak = s.find("<arg_key>")
                ec = s.find(TC_CLOSE)
                if ak >= 0 and (ec < 0 or ak < ec):
                    raw_name = s[:ak].strip()
                    name = re.sub(r"</?[^>]+>", "", raw_name).strip()
                    self.buf = s[ak:]
                    if name:
                        out.extend(self._start_call(name))
                        self.state = "glm_args"
                    else:
                        self.state = "tc_skip"
                    continue
                if ec >= 0 or final:
                    body = s[:ec] if ec >= 0 else s
                    self.buf = s[ec + len(TC_CLOSE):] if ec >= 0 else ""
                    name = re.sub(r"</?[^>]+>", "", body.strip()).strip()
                    if name:
                        out.extend(self._start_call(name))
                        out.extend(self._finish_call())
                    self.state = "idle"
                    continue
                break

            if self.state == "tc_json":
                ec = self.buf.find(TC_CLOSE)
                if ec < 0 and not final:
                    break
                body = self.buf[:ec] if ec >= 0 else self.buf
                self.buf = self.buf[ec + len(TC_CLOSE):] if ec >= 0 else ""
                name, args = _parse_one(body, self.types)
                if name:
                    out.extend(self._emit_full_call(name, args))
                self.state = "idle"
                continue

            if self.state == "tc_skip":
                ec = self.buf.find(TC_CLOSE)
                if ec < 0:
                    if final:
                        self.buf = ""
                        self.state = "idle"
                    break
                self.buf = self.buf[ec + len(TC_CLOSE):]
                self.state = "idle"
                continue

            if self.state == "qwen_fn_open":
                m = _QWEN_FN_OPEN.search(self.buf)
                ec = self.buf.find(TC_CLOSE)
                if m is not None and (ec < 0 or m.start() < ec):
                    name = m.group(1).strip()
                    self.buf = self.buf[m.end():]
                    if name:
                        out.extend(self._start_call(name))
                        self.state = "qwen_params"
                    else:
                        self.state = "tc_skip"
                    continue
                if ec >= 0 or final:
                    self.buf = self.buf[ec + len(TC_CLOSE):] if ec >= 0 else ""
                    self.state = "idle"
                    continue
                break

            if self.state == "qwen_params":
                mp = _QWEN_PARAM_OPEN.search(self.buf)
                ef = self.buf.find(_QWEN_FN_CLOSE)
                ec = self.buf.find(TC_CLOSE)
                ends = [x for x in (ef, ec) if x >= 0]
                end_pos = min(ends) if ends else -1
                if mp is not None and (end_pos < 0 or mp.start() < end_pos):
                    key = mp.group(1).strip()
                    tinfo = self.types.get(self.writer.name, {}).get(key)
                    mode, norm_tinfo = _param_mode(tinfo)
                    self.buf = self.buf[mp.end():]
                    self.param = _ParamStream(self.writer, key, _QWEN_PARAM_CLOSE, mode, norm_tinfo, strip_nl=True)
                    continue
                if end_pos >= 0:
                    out.extend(self._finish_call())
                    if ef >= 0 and ef == end_pos:
                        self.buf = self.buf[ef + len(_QWEN_FN_CLOSE):]
                        self.state = "tc_skip"
                    else:
                        self.buf = self.buf[ec + len(TC_CLOSE):]
                        self.state = "idle"
                    continue
                if final:
                    out.extend(self._finish_call())
                    self.buf = ""
                    self.state = "idle"
                break

            if self.state == "glm_args":
                ma = _GLM_ARG_OPEN.search(self.buf)
                ec = self.buf.find(TC_CLOSE)
                if ma is not None and (ec < 0 or ma.start() < ec):
                    key = ma.group(1).strip()
                    tinfo = self.types.get(self.writer.name, {}).get(key)
                    mode, norm_tinfo = _param_mode(tinfo)
                    self.buf = self.buf[ma.end():]
                    self.param = _ParamStream(self.writer, key, _GLM_VAL_CLOSE, mode, norm_tinfo, strip_nl=False)
                    continue
                if ec >= 0:
                    out.extend(self._finish_call())
                    self.buf = self.buf[ec + len(TC_CLOSE):]
                    self.state = "idle"
                    continue
                if final:
                    out.extend(self._finish_call())
                    self.buf = ""
                    self.state = "idle"
                break

        return _coalesce_tc_events(out)


class _Ink2StreamSplitter:
    """Incremental parser for Inkling-2 framed messages (<|message_model|><|content_*|>...<|end_message|>)."""

    def __init__(self, tools, json_mode=False):
        self.tools, self.json_mode = tools, json_mode
        self.text = ""
        self.pos = 0
        self.in_seg = False
        self.tag = None
        self.header_name = ""
        self.seg_buf = ""
        self.json_content = []
        self.writer = None
        self.calls = []

    def _emit_ink2_tool_json(self, header_name, body):
        tc = _parse_ink2_tool(header_name, body, True)
        if not tc:
            return []
        idx = len(self.calls)
        self.calls.append(tc)
        return [("tool_call", {**tc, "index": idx})]

    def _process(self, final):
        s = self.text
        out = []
        while True:
            if not self.in_seg:
                mi = s.find(INK2_MSG, self.pos)
                if mi < 0:
                    if final:
                        rem = s[self.pos:].replace(INK2_EOS, "").replace(INK2_END, "")
                        self.pos = len(s)
                        if rem:
                            if self.json_mode:
                                self.json_content.append(rem)
                            else:
                                out.append(("content", rem))
                    else:
                        tail = s[self.pos:]
                        hb = max((_holdback(tail, t) for t in _INK2_TAGS), default=0)
                        safe = len(s) - hb
                        if safe > self.pos:
                            rem = s[self.pos:safe].replace(INK2_EOS, "").replace(INK2_END, "")
                            self.pos = safe
                            if rem:
                                if self.json_mode:
                                    self.json_content.append(rem)
                                else:
                                    out.append(("content", rem))
                    break
                if mi > self.pos:
                    rem = s[self.pos:mi].replace(INK2_EOS, "").replace(INK2_END, "")
                    if rem:
                        if self.json_mode:
                            self.json_content.append(rem)
                        else:
                            out.append(("content", rem))
                hdr_start = mi + len(INK2_MSG)
                best_i, best_tag = -1, None
                for tag in (INK2_THINK, INK2_TEXT, INK2_TOOL_JSON, INK2_TOOL_TEXT):
                    ti = s.find(tag, hdr_start)
                    if ti >= 0 and (best_i < 0 or ti < best_i):
                        best_i, best_tag = ti, tag
                if best_i < 0:
                    if final:
                        self.pos = len(s)
                    break
                self.header_name = s[hdr_start:best_i].strip()
                self.tag = best_tag
                self.pos = best_i + len(best_tag)
                self.in_seg = True
                self.seg_buf = ""
                self.writer = None
                if self.tag == INK2_TOOL_TEXT and self.tools and self.header_name:
                    self.writer = _ToolCallWriter(len(self.calls), self.header_name)
                    out.extend(("tool_call", d) for d in self.writer.open())
                continue

            # Inside a segment: look for <|end_message|> or next <|message_model|>
            end_i = s.find(INK2_END, self.pos)
            next_msg = s.find(INK2_MSG, self.pos)
            if end_i >= 0 and (next_msg < 0 or end_i < next_msg):
                chunk = s[self.pos:end_i].replace(INK2_EOS, "")
                self.pos = end_i + len(INK2_END)
                seg_done = True
            elif next_msg >= 0:
                chunk = s[self.pos:next_msg].replace(INK2_EOS, "")
                self.pos = next_msg
                seg_done = True
            elif final:
                chunk = s[self.pos:].replace(INK2_EOS, "")
                self.pos = len(s)
                seg_done = True
            else:
                tail = s[self.pos:]
                hb = max((_holdback(tail, t) for t in _INK2_TAGS), default=0)
                safe = len(s) - hb
                chunk = s[self.pos:safe].replace(INK2_EOS, "")
                self.pos = safe
                seg_done = False

            if self.tag == INK2_THINK:
                if chunk:
                    out.append(("reasoning", chunk))
            elif self.tag == INK2_TEXT or (self.tag in (INK2_TOOL_JSON, INK2_TOOL_TEXT) and not self.tools):
                if chunk:
                    if self.json_mode:
                        self.json_content.append(chunk)
                    else:
                        out.append(("content", chunk))
            elif self.tag == INK2_TOOL_TEXT and self.writer is not None:
                if chunk:
                    if not self.writer.n_params:
                        out.extend(("tool_call", d) for d in self.writer.start_string("input"))
                    out.extend(("tool_call", d) for d in self.writer.write_string(chunk))
                if seg_done:
                    out.extend(("tool_call", d) for d in self.writer.close())
                    self.calls.append(self.writer.full_call())
                    self.writer = None
            elif self.tag == INK2_TOOL_JSON:
                self.seg_buf += chunk
                if seg_done:
                    out.extend(self._emit_ink2_tool_json(self.header_name, self.seg_buf))
                    self.seg_buf = ""

            if seg_done:
                self.in_seg = False
                self.tag = None
                continue
            break

        if final and self.json_mode and self.json_content:
            c = "".join(self.json_content)
            self.json_content = []
            if not self.calls and c:
                c = extract_json(c)
            if c:
                out.append(("content", c))
        return _coalesce_tc_events(out)

    def push(self, piece):
        self.text += piece
        return self._process(False)

    def finish(self):
        return self._process(True), list(self.calls)


ATEM_START = "<|start|>"
ATEM_MSG = "<|message|>"
ATEM_EOM = "<|eom|>"
ATEM_EOT = "<|eot|>"
ATEM_EOS = "<|end_of_text|>"
_ATEM_TAGS = (ATEM_START, ATEM_MSG, ATEM_EOM, ATEM_EOT, ATEM_EOS)
_ATEM_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]*)">(.*?)(?:</atem:invoke>|$)', re.S)
_ATEM_PARAM = re.compile(r'<atem:parameter\s+name="([^"]*)">(.*?)</atem:parameter>', re.S)
_ATEM_INVOKE_OPEN = re.compile(r'<atem:invoke\s+name="([^"]*)">')
_ATEM_PARAM_OPEN = re.compile(r'<atem:parameter\s+name="([^"]*)">')
_ATEM_INVOKE_CLOSE = "</atem:invoke>"
_ATEM_PARAM_CLOSE = "</atem:parameter>"
_ATEM_RECIPIENT = re.compile(r'to=([^\s<]+)')


def _normalize_atem_name(raw_name, known, rcpt):
    name = html.unescape(raw_name).strip()
    # Normalize redundant namespace prefixes Muse Glimmer occasionally emits for flat tools
    # (e.g. to=files + <atem:invoke name="files.files"> or "tool.files" when "files" is the declared name).
    if name and name not in known:
        if rcpt and rcpt in known and (name == f"{rcpt}.{rcpt}" or name.endswith(f".{rcpt}")):
            name = rcpt
        elif "." in name and name.split(".", 1)[1] in known:
            name = name.split(".", 1)[1]
    return name


def _parse_atem_calls(body, tools, rcpt=None):
    types = _schema_types(tools)
    known = set(types.keys())
    calls = []
    for raw_name, ibody in _ATEM_INVOKE.findall(body):
        name = _normalize_atem_name(raw_name, known, rcpt)
        t = types.get(name, {})
        args = {}
        for raw_k, raw_v in _ATEM_PARAM.findall(ibody):
            k = html.unescape(raw_k).strip()
            # Glimmer template: string values are NOT stripped; non-strings / JSON objects are parsed via _value
            args[k] = _value(raw_v, t.get(k))
        if name:
            calls.append(_call(name, args))
    return calls


def _parse_atem_all(text, tools):
    """Parse a Muse Glimmer (ATEM channel) reply into (reasoning, content, calls).
    Prompt ends with `<|start|>assistant`, so the first segment starts with ` to=<rcpt><|message|>...`
    and subsequent segments start with `<|start|>assistant to=<rcpt><|message|>...`, delimited by `<|eom|>` / `<|eot|>`."""
    reasoning_parts, content_parts, calls = [], [], []
    s = text.replace(ATEM_EOS, "")
    # Split into framed segments separated by <|eom|> or <|eot|>
    pos = 0
    n = len(s)
    while pos < n:
        mi = s.find(ATEM_MSG, pos)
        if mi < 0:
            break
        hdr = s[pos:mi]
        m = _ATEM_RECIPIENT.search(hdr)
        rcpt = m.group(1).strip() if m else "user"
        body_start = mi + len(ATEM_MSG)
        # Segment ends at the earliest of <|eom|>, <|eot|>, or a new <|start|>
        ends = [i for i in (s.find(ATEM_EOM, body_start), s.find(ATEM_EOT, body_start), s.find(ATEM_START, body_start)) if i >= 0]
        if ends:
            end_i = min(ends)
            body = s[body_start:end_i]
            if s.startswith(ATEM_EOM, end_i):
                pos = end_i + len(ATEM_EOM)
            elif s.startswith(ATEM_EOT, end_i):
                pos = end_i + len(ATEM_EOT)
            else:
                pos = end_i
        else:
            body = s[body_start:]
            pos = n
        if rcpt == "self":
            if body:
                reasoning_parts.append(body)
        elif rcpt in ("user", "commentary"):
            if body:
                content_parts.append(body)
        else:
            if tools and "<atem:invoke" in body:
                calls.extend(_parse_atem_calls(body, tools, rcpt=rcpt))
            elif not tools and body:
                content_parts.append(body)
    return "\n\n".join(reasoning_parts), "".join(content_parts), calls


class _AtemToolParser:
    """Incremental parser for Muse Glimmer <atem:invoke> / <atem:parameter> tool calls."""

    def __init__(self, tools):
        self.types = _schema_types(tools)
        self.known = set(self.types.keys())
        self.buf = ""
        self.writer = None
        self.param = None
        self.calls = []

    def feed(self, chunk, rcpt, seg_done=False):
        if chunk:
            self.buf += chunk
        out = []
        while True:
            if self.param is not None:
                text = self.buf
                self.buf = ""
                ev, done, leftover = self.param.feed(text, final=seg_done)
                out.extend(ev)
                if not done:
                    break
                self.param = None
                self.buf = leftover
                continue

            if self.writer is None:
                mi = _ATEM_INVOKE_OPEN.search(self.buf)
                if mi is None:
                    if seg_done:
                        self.buf = ""
                    break
                name = _normalize_atem_name(mi.group(1), self.known, rcpt)
                self.buf = self.buf[mi.end():]
                if name:
                    self.writer = _ToolCallWriter(len(self.calls), name)
                    out.extend(("tool_call", d) for d in self.writer.open())
                continue

            mp = _ATEM_PARAM_OPEN.search(self.buf)
            ei = self.buf.find(_ATEM_INVOKE_CLOSE)
            if mp is not None and (ei < 0 or mp.start() < ei):
                key = html.unescape(mp.group(1)).strip()
                tinfo = self.types.get(self.writer.name, {}).get(key)
                mode, norm_tinfo = _param_mode(tinfo)
                self.buf = self.buf[mp.end():]
                self.param = _ParamStream(self.writer, key, _ATEM_PARAM_CLOSE, mode, norm_tinfo, strip_nl=False)
                continue
            if ei >= 0:
                out.extend(("tool_call", d) for d in self.writer.close())
                self.calls.append(self.writer.full_call())
                self.writer = None
                self.buf = self.buf[ei + len(_ATEM_INVOKE_CLOSE):]
                continue
            if seg_done:
                out.extend(("tool_call", d) for d in self.writer.close())
                self.calls.append(self.writer.full_call())
                self.writer = None
                self.buf = ""
            break
        return _coalesce_tc_events(out)


class _AtemStreamSplitter:
    """Incremental parser for Muse Glimmer ATEM channel messages (`to=self|commentary|user|<tool>`)."""

    def __init__(self, tools, json_mode=False):
        self.tools, self.json_mode = tools, json_mode
        self.text = ""
        self.pos = 0
        self.in_seg = False
        self.rcpt = None
        self.r_segs = 0
        self.cur_r_emitted = False
        self.json_content = []
        self.tc_parser = _AtemToolParser(tools) if tools else None

    def _process(self, final):
        s = self.text
        out = []
        while True:
            if not self.in_seg:
                mi = s.find(ATEM_MSG, self.pos)
                if mi < 0:
                    if final:
                        self.pos = len(s)
                    break
                hdr = s[self.pos:mi]
                m = _ATEM_RECIPIENT.search(hdr)
                self.rcpt = m.group(1).strip() if m else "user"
                self.pos = mi + len(ATEM_MSG)
                self.in_seg = True
                self.cur_r_emitted = False
                continue

            ends = [i for i in (s.find(ATEM_EOM, self.pos), s.find(ATEM_EOT, self.pos), s.find(ATEM_START, self.pos)) if i >= 0]
            if ends:
                end_i = min(ends)
                chunk = s[self.pos:end_i].replace(ATEM_EOS, "")
                if s.startswith(ATEM_EOM, end_i):
                    self.pos = end_i + len(ATEM_EOM)
                elif s.startswith(ATEM_EOT, end_i):
                    self.pos = end_i + len(ATEM_EOT)
                else:
                    self.pos = end_i
                seg_done = True
            elif final:
                chunk = s[self.pos:].replace(ATEM_EOS, "")
                self.pos = len(s)
                seg_done = True
            else:
                tail = s[self.pos:]
                hb = max((_holdback(tail, t) for t in _ATEM_TAGS), default=0)
                safe = len(s) - hb
                chunk = s[self.pos:safe].replace(ATEM_EOS, "")
                self.pos = safe
                seg_done = False

            if self.rcpt == "self":
                if chunk:
                    if not self.cur_r_emitted:
                        if self.r_segs > 0:
                            out.append(("reasoning", "\n\n"))
                        self.r_segs += 1
                        self.cur_r_emitted = True
                    out.append(("reasoning", chunk))
            elif self.rcpt in ("user", "commentary") or not self.tools:
                if chunk:
                    if self.json_mode:
                        self.json_content.append(chunk)
                    else:
                        out.append(("content", chunk))
            elif self.tc_parser is not None:
                out.extend(self.tc_parser.feed(chunk, self.rcpt, seg_done=seg_done))

            if seg_done:
                self.in_seg = False
                self.rcpt = None
                continue
            break

        if final and self.json_mode and self.json_content:
            c = "".join(self.json_content)
            self.json_content = []
            calls = self.tc_parser.calls if self.tc_parser else []
            if not calls and c:
                c = extract_json(c)
            if c:
                out.append(("content", c))
        return _coalesce_tc_events(out)

    def push(self, piece):
        self.text += piece
        return self._process(False)

    def finish(self):
        return self._process(True), (list(self.tc_parser.calls) if self.tc_parser else [])


class _MistralToolParser:
    """Incremental parser for Mistral / Tekken tool calls:
      [TOOL_CALLS]<name>[ARGS]<json>
      [TOOL_CALLS]<name>[CALL_ID]<id>[ARGS]<json>
      [TOOL_CALLS][{"name": ..., "arguments": ...}]  (legacy JSON array fallback)
    Streams JSON argument fragments live as tokens arrive while tracking JSON string and bracket depth
    so nested objects, escaped quotes, and literal `[TOOL_CALLS]` inside strings never mis-split.
    """

    def __init__(self):
        self.state = "idle"
        self.buf = ""
        self.calls = []
        self._reset_active()

    def _reset_active(self):
        self.call_idx = 0
        self.call_id = ""
        self.call_name = ""
        self.opened = False
        self.emitted_parts = []
        self.pending = ""
        self.in_str = False
        self.esc = False
        self.stack = []
        self.arr_buf = ""

    def _start_call(self, name, cid=""):
        self._reset_active()
        self.call_idx = len(self.calls)
        self.call_id = cid or ("call_" + uuid.uuid4().hex[:24])
        self.call_name = name

    def _emit_frag(self, frag):
        if not frag:
            return []
        self.emitted_parts.append(frag)
        if not self.opened:
            self.opened = True
            return [("tool_call", {"index": self.call_idx, "id": self.call_id, "type": "function",
                                   "function": {"name": self.call_name, "arguments": frag}})]
        return [("tool_call", {"index": self.call_idx, "function": {"arguments": frag}})]

    def _finish_call(self):
        self.calls.append({"id": self.call_id, "type": "function",
                           "function": {"name": self.call_name, "arguments": "".join(self.emitted_parts)}})
        self._reset_active()
        self.state = "idle"

    def _emit_full_call(self, name, args_str, cid=""):
        idx = len(self.calls)
        call_id = cid or ("call_" + uuid.uuid4().hex[:24])
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_str}}
        self.calls.append(call)
        return [("tool_call", {**call, "index": idx})]

    @staticmethod
    def _parse_header(hdr):
        if MISTRAL_CALL_ID in hdr:
            raw_name, raw_cid = hdr.split(MISTRAL_CALL_ID, 1)
            return raw_name.strip(), raw_cid.strip()
        return hdr.strip(), ""

    def _close_truncated_json(self):
        tail = self.pending
        self.pending = ""
        if self.in_str:
            if self.esc:
                if tail.endswith("\\"):
                    tail = tail[:-1]
                else:
                    tail += "\\"
                self.esc = False
            tail += '"'
            self.in_str = False
        else:
            tail = tail.rstrip(" \t\r\n,")
        base = "".join(self.emitted_parts) + tail
        closers = "".join(reversed(self.stack))
        chosen = closers
        for mid in ("", ":null", "null", '"'):
            cand = mid + closers
            try:
                json.loads(base + cand)
                chosen = cand
                break
            except (json.JSONDecodeError, ValueError):
                continue
        ev = self._emit_frag(tail + chosen)
        self._finish_call()
        return ev

    def _emit_json_payload(self, raw):
        out = []
        raw = raw.strip()
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            parsed = None
            # Best-effort recovery of complete JSON objects from a truncated array/object
            dec = json.JSONDecoder()
            i, recovered = 0, []
            while i < len(raw):
                j = raw.find("{", i)
                if j < 0:
                    break
                try:
                    obj, end = dec.raw_decode(raw, j)
                    if isinstance(obj, dict):
                        recovered.append(obj)
                    i = end
                except (json.JSONDecodeError, ValueError):
                    i = j + 1
            if recovered:
                parsed = recovered
        if isinstance(parsed, dict):
            items = [parsed]
        elif isinstance(parsed, list):
            items = parsed
        else:
            return out
        for o in items:
            if not isinstance(o, dict):
                continue
            fn = o.get("function") if isinstance(o.get("function"), dict) else o
            name = str(fn.get("name") or o.get("name") or "").strip()
            if not name:
                continue
            cid = str(o.get("id") or "").strip()
            args = fn.get("arguments", fn.get("parameters", o.get("arguments", o.get("parameters", {}))))
            if isinstance(args, str):
                try:
                    args_str = json.dumps(json.loads(args), ensure_ascii=False)
                except (json.JSONDecodeError, ValueError):
                    args_str = args
            else:
                args_str = json.dumps(args, ensure_ascii=False)
            out.extend(self._emit_full_call(name, args_str, cid=cid))
        return out

    def feed(self, piece, final=False):
        if piece:
            self.buf += piece
        out = []
        while True:
            if self.state == "idle":
                k = self.buf.find(MISTRAL_TC_OPEN)
                if k < 0:
                    if final:
                        self.buf = ""
                    else:
                        hb = _holdback(self.buf, MISTRAL_TC_OPEN)
                        self.buf = self.buf[len(self.buf) - hb:] if hb else ""
                    break
                self.buf = self.buf[k + len(MISTRAL_TC_OPEN):]
                self.state = "header"
                continue

            if self.state == "header":
                s = self.buf.lstrip()
                if not s:
                    if final:
                        self.buf = ""
                        self.state = "idle"
                    break
                if s[0] == "{":
                    self.buf = s
                    self.arr_buf = ""
                    self.in_str = False
                    self.esc = False
                    self.stack = []
                    self.state = "json_payload"
                    continue
                if s[0] == "[":
                    rest = s[1:].lstrip()
                    if rest.startswith("{"):
                        self.buf = s
                        self.arr_buf = ""
                        self.in_str = False
                        self.esc = False
                        self.stack = []
                        self.state = "json_payload"
                        continue
                    if not final and not rest:
                        break
                ai = self.buf.find(MISTRAL_ARGS)
                ni = self.buf.find(MISTRAL_TC_OPEN)
                bi = self.buf.find("{")
                # Model omitted [ARGS] and started JSON directly: [TOOL_CALLS]name{"arg": ...}
                if bi >= 0 and (ai < 0 or bi < ai) and (ni < 0 or bi < ni):
                    name, cid = self._parse_header(self.buf[:bi])
                    if name and _MISTRAL_NAME_RE.fullmatch(name):
                        self.buf = self.buf[bi:]
                        self._start_call(name, cid)
                        self.state = "args_json"
                        continue
                if ni >= 0 and (ai < 0 or ni < ai):
                    name, cid = self._parse_header(self.buf[:ni])
                    self.buf = self.buf[ni:]
                    if name and _MISTRAL_NAME_RE.fullmatch(name):
                        out.extend(self._emit_full_call(name, "{}", cid=cid))
                    self.state = "idle"
                    continue
                if ai >= 0:
                    name, cid = self._parse_header(self.buf[:ai])
                    self.buf = self.buf[ai + len(MISTRAL_ARGS):]
                    if name:
                        self._start_call(name, cid)
                        self.state = "args_ws"
                    else:
                        self.state = "idle"
                    continue
                if final:
                    cleaned = self.buf.replace("</s>", "")
                    name, cid = self._parse_header(cleaned)
                    self.buf = ""
                    if name and _MISTRAL_NAME_RE.fullmatch(name):
                        out.extend(self._emit_full_call(name, "{}", cid=cid))
                    self.state = "idle"
                break

            if self.state == "json_payload":
                end_i = -1
                for i, ch in enumerate(self.buf):
                    if self.in_str:
                        if self.esc:
                            self.esc = False
                        elif ch == "\\":
                            self.esc = True
                        elif ch == '"':
                            self.in_str = False
                    else:
                        if ch == '"':
                            self.in_str = True
                        elif ch == "{":
                            self.stack.append("}")
                        elif ch == "[":
                            self.stack.append("]")
                        elif ch in ("}", "]"):
                            if self.stack and self.stack[-1] == ch:
                                self.stack.pop()
                            if not self.stack:
                                end_i = i + 1
                                break
                if end_i >= 0:
                    self.arr_buf += self.buf[:end_i]
                    self.buf = self.buf[end_i:]
                    out.extend(self._emit_json_payload(self.arr_buf))
                    self._reset_active()
                    self.state = "idle"
                    continue
                self.arr_buf += self.buf
                self.buf = ""
                if final:
                    out.extend(self._emit_json_payload(self.arr_buf))
                    self._reset_active()
                    self.state = "idle"
                break

            if self.state == "args_ws":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    if final:
                        out.extend(self._emit_frag("{}"))
                        self._finish_call()
                    break
                if self.buf.startswith(MISTRAL_TC_OPEN):
                    out.extend(self._emit_frag("{}"))
                    self._finish_call()
                    continue
                if not final and len(self.buf) < len(MISTRAL_TC_OPEN) and MISTRAL_TC_OPEN.startswith(self.buf):
                    break
                if self.buf[0] in ("{", "["):
                    self.state = "args_json"
                    continue
                if self.buf.startswith("</s>"):
                    out.extend(self._emit_frag("{}"))
                    self._finish_call()
                    self.buf = self.buf[4:]
                    continue
                if not final and "</s>".startswith(self.buf):
                    break
                # Tolerate minor wrappers (e.g. ```json\n{...}``` or stray ':'/'=') before the JSON object
                ni = self.buf.find(MISTRAL_TC_OPEN)
                ei = self.buf.find("</s>")
                lim = len(self.buf)
                if ni >= 0:
                    lim = min(lim, ni)
                if ei >= 0:
                    lim = min(lim, ei)
                bi = self.buf.find("{", 0, lim)
                if bi >= 0:
                    self.buf = self.buf[bi:]
                    self.state = "args_json"
                    continue
                if ni >= 0:
                    out.extend(self._emit_frag("{}"))
                    self._finish_call()
                    self.buf = self.buf[ni:]
                    continue
                if final:
                    out.extend(self._emit_frag("{}"))
                    self._finish_call()
                    self.buf = ""
                break

            if self.state == "args_json":
                end_i = -1
                for i, ch in enumerate(self.buf):
                    if self.in_str:
                        if self.esc:
                            self.esc = False
                        elif ch == "\\":
                            self.esc = True
                        elif ch == '"':
                            self.in_str = False
                    else:
                        if ch == '"':
                            self.in_str = True
                        elif ch == "{":
                            self.stack.append("}")
                        elif ch == "[":
                            self.stack.append("]")
                        elif ch in ("}", "]"):
                            if self.stack and self.stack[-1] == ch:
                                self.stack.pop()
                            if not self.stack:
                                end_i = i + 1
                                break
                if end_i >= 0:
                    self.pending += self.buf[:end_i]
                    self.buf = self.buf[end_i:]
                    out.extend(self._emit_frag(self.pending))
                    self.pending = ""
                    self._finish_call()
                    continue
                self.pending += self.buf
                self.buf = ""
                if final:
                    out.extend(self._close_truncated_json())
                    break
                if self.in_str:
                    if self.esc:
                        if len(self.pending) > 1:
                            out.extend(self._emit_frag(self.pending[:-1]))
                            self.pending = self.pending[-1:]
                    elif self.pending:
                        out.extend(self._emit_frag(self.pending))
                        self.pending = ""
                else:
                    cut = len(self.pending)
                    while cut > 0 and self.pending[cut - 1] in " \t\r\n,":
                        cut -= 1
                    if cut > 0:
                        out.extend(self._emit_frag(self.pending[:cut]))
                        self.pending = self.pending[cut:]
                break

        return _coalesce_tc_events(out)


class StreamSplitter:
    """Incremental split of streamed text into reasoning, content, and tool_call deltas.
    Holds back partial tags and (with tools) trailing whitespace before a tool-call block."""

    def __init__(self, in_think, tools, json_mode=False, style=None):
        self.style = style
        if style == "inkling2":
            self._ink2 = _Ink2StreamSplitter(tools, json_mode)
            return
        if style == "atem":
            self._ink2 = _AtemStreamSplitter(tools, json_mode)
            return
        self._ink2 = None
        self.in_think, self.tools, self.json_mode = in_think, tools, json_mode
        self.text, self.sent_r, self.sent_c = "", 0, 0
        self._think_open = MISTRAL_THINK_OPEN if style == "mistral" else THINK_OPEN
        self._think_close = MISTRAL_THINK_CLOSE if style == "mistral" else THINK_CLOSE
        self._tc_parser = (_MistralToolParser() if style == "mistral" else _BlockToolParser(tools)) if tools else None
        self._tc_fed = None   # offset in post-think content already fed to _tc_parser

    def _tc_start(self, c):
        return c.find(MISTRAL_TC_OPEN) if self.style == "mistral" else tc_start(c)

    def _tc_holdback(self, c):
        if self.style == "mistral":
            return _holdback(c, MISTRAL_TC_OPEN)
        return max(_holdback(c, TC_OPEN), _holdback(c, DSML_OPEN))

    def _content(self, r, c, final):
        if r or self.in_think:
            c = c.lstrip("\n")
        if self.tools:
            k = self._tc_start(c)
            if k >= 0:
                c = c[:k].rstrip()
            elif not final:
                c = c[:len(c) - self._tc_holdback(c)].rstrip()
        return c

    def _emit(self, final):
        if not self.in_think and not final:
            s = self.text.lstrip()
            if not s or (len(s) < len(self._think_open) and self._think_open.startswith(s)):
                return []
        r, c, done = split_reasoning(self.text, self.in_think)
        out = []
        if not done and not final:
            r = r[:len(r) - _holdback(r, self._think_close)]
        if final:
            r = r.rstrip("\n")
        if len(r) > self.sent_r:
            out.append(("reasoning", r[self.sent_r:]))
            self.sent_r = len(r)
        if done and (final or not self.json_mode):   # JSON mode: the content once, extracted at the end
            vis = self._content(r, c, final)
            if self.json_mode:
                has_tc = bool(_parse_mistral_calls(c) if self.style == "mistral" else parse_tool_calls(c, self.tools)[1]) if self.tools else False
                if not has_tc:
                    vis = extract_json(vis)
            if len(vis) > self.sent_c:
                out.append(("content", vis[self.sent_c:]))
                self.sent_c = len(vis)
        if done and self._tc_parser is not None:
            if self._tc_fed is None:
                k = self._tc_start(c)
                if k >= 0:
                    self._tc_fed = k
            if self._tc_fed is not None:
                chunk = c[self._tc_fed:]
                self._tc_fed = len(c)
                if chunk or final:
                    out.extend(self._tc_parser.feed(chunk, final=final))
        return out

    def push(self, piece):
        if self._ink2 is not None:
            return self._ink2.push(piece)
        self.text += piece
        return self._emit(False)

    def finish(self):
        """Remaining deltas (including closing tool_call deltas) and the list of full tool calls."""
        if self._ink2 is not None:
            return self._ink2.finish()
        out = self._emit(True)
        if self._tc_parser is not None:
            if self.style == "mistral" and not self._tc_parser.calls and self._tc_fed is not None:
                # [TOOL_CALLS] appeared in prose or failed to yield any call: flush raw content instead of dropping it
                r, c, _ = split_reasoning(self.text, self.in_think)
                if r or self.in_think:
                    c = c.lstrip("\n")
                if len(c) > self.sent_c:
                    out.append(("content", c[self.sent_c:]))
                    self.sent_c = len(c)
            return out, list(self._tc_parser.calls)
        _, c, _ = split_reasoning(self.text, self.in_think)
        if self.style == "mistral":
            return out, (_parse_mistral_calls(c) if self.tools else [])
        return out, parse_tool_calls(c, self.tools)[1]


def _parse_mistral_calls(text):
    p = _MistralToolParser()
    p.feed(text, final=True)
    return p.calls


def _parse_mistral_all(text, in_think, tools):
    r, c, _ = split_reasoning(text, in_think)
    if not tools or MISTRAL_TC_OPEN not in c:
        return r.strip("\n"), c, []
    first = c.find(MISTRAL_TC_OPEN)
    calls = _parse_mistral_calls(c[first:])
    if not calls:
        return r.strip("\n"), c, []
    content = c[:first].rstrip()
    return r.strip("\n"), content, calls


def final_message(text, in_think, tools, json_mode=False, style=None):
    """Non-streamed assistant message: content, reasoning_content, tool_calls."""
    if style == "mistral":
        r, c, calls = _parse_mistral_all(text, in_think, tools)
        if json_mode and not calls and c:
            c = extract_json(c)
        content = (c.strip() or None) if calls else (c.lstrip("\n") if (c and r) else c)
        msg = {"role": "assistant", "content": content}
        if r:
            msg["reasoning_content"] = r
        if calls:
            msg["tool_calls"] = calls
        return msg
    if style in ("inkling2", "atem"):
        r, c, calls = (_parse_ink2_all if style == "inkling2" else _parse_atem_all)(text, tools)
        if json_mode and not calls and c:
            c = extract_json(c)
        content = (c.strip() or None) if calls else c
        msg = {"role": "assistant", "content": content}
        if r:
            msg["reasoning_content"] = r
        if calls:
            msg["tool_calls"] = calls
        return msg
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
