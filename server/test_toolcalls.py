"""Unit tests of toolcalls.py (no engine): python3 test_toolcalls.py"""
import json

import toolcalls as tc

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "string"}, "opts": {"type": "object"}}}}}]

QWEN = ("Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nCopenhagen\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"hourly\": true}\n</parameter>\n</function>\n</tool_call>")
GLM = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Copenhagen</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
TWO = GLM + "\n" + GLM.replace("Copenhagen", "Aarhus")


def args(msg, i=0):
    return json.loads(msg["tool_calls"][i]["function"]["arguments"])


def assemble_tc_deltas(tc_deltas):
    """Reassemble OpenAI incremental delta.tool_calls dicts into full tool_calls (like an OpenAI client / omp)."""
    by_idx = {}
    for d in tc_deltas:
        idx = d["index"]
        if idx not in by_idx:
            by_idx[idx] = {"id": d.get("id", ""), "type": d.get("type", "function"),
                           "function": {"name": (d.get("function") or {}).get("name", ""), "arguments": ""}}
        fn = d.get("function") or {}
        if fn.get("name") and not by_idx[idx]["function"]["name"]:
            by_idx[idx]["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            by_idx[idx]["function"]["arguments"] += fn["arguments"]
    return [by_idx[i] for i in sorted(by_idx)]


def stream(text, in_think, tools, step=3, style=None):
    sp = tc.StreamSplitter(in_think, tools, style=style)
    r = c = ""
    tc_deltas = []
    live_tc_chunks = 0
    for i in range(0, len(text), step):
        for k, t in sp.push(text[i:i + step]):
            if k == "reasoning":
                r += t
            elif k == "content":
                c += t
            elif k == "tool_call":
                tc_deltas.append(t)
                live_tc_chunks += 1
    rest, calls = sp.finish()
    for k, t in rest:
        if k == "reasoning":
            r += t
        elif k == "content":
            c += t
        elif k == "tool_call":
            tc_deltas.append(t)
    assembled = assemble_tc_deltas(tc_deltas)
    # Every streamed tool call must reassemble to exact valid JSON matching finish()'s calls
    assert len(assembled) == len(calls), (assembled, calls)
    for a, b in zip(assembled, calls):
        assert a["id"] == b["id"] and a["function"]["name"] == b["function"]["name"], (a, b)
        assert json.loads(a["function"]["arguments"]) == json.loads(b["function"]["arguments"]), (a, b)
    return r, c, calls, live_tc_chunks


m = tc.final_message(QWEN, False, TOOLS)
assert m["content"] == "Let me check.", m
assert args(m) == {"city": "Copenhagen", "days": 3, "opts": {"hourly": True}}, args(m)
m = tc.final_message("reasoning here</think>\n\n" + GLM, True, TOOLS)
assert m["reasoning_content"] == "reasoning here" and m["content"] is None and args(m) == {"city": "Copenhagen", "days": 3}, m
m = tc.final_message(TWO, False, TOOLS)
assert len(m["tool_calls"]) == 2 and args(m, 1)["city"] == "Aarhus"
m = tc.final_message("<think>hmm</think>Just text.", False, TOOLS)
assert m == {"role": "assistant", "content": "Just text.", "reasoning_content": "hmm"}, m
m = tc.final_message('<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>', False, TOOLS)
assert args(m) == {"city": "Oslo"}
for step in (1, 2, 5, 17):
    r, c, calls, live = stream("thinking...</think>\n\n" + QWEN, True, TOOLS, step)
    assert r == "thinking..." and c == "Let me check." and len(calls) == 1 and live > 1, (step, r, c, live)
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Copenhagen", "days": 3, "opts": {"hourly": True}}, calls
    r, c, calls, live = stream("plain answer with < and <tool but no call", False, TOOLS, step)
    assert c == "plain answer with < and <tool but no call" and not calls and live == 0, (step, c)
    r, c, calls, live = stream("think</think>answer", True, None, step)
    assert r == "think" and c == "answer" and not calls and live == 0, (step, r, c)
msgs = tc.prepare_messages([{"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]}])
assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"city": "Oslo"} and msgs[0]["tool_calls"][0]["name"] == "get_weather"
assert tc.opens_thinking("<|assistant|><think>") and not tc.opens_thinking("<think></think>")

# Muse Glimmer ATEM channel format tests
ATEM_REPLY = (
    " to=self<|message|>Let me check the weather.<|eom|>"
    "<|start|>assistant to=commentary<|message|>Checking Copenhagen and Aarhus.<|eom|>"
    "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
    "<atem:invoke name=\"get_weather\">\n"
    "<atem:parameter name=\"city\">Copenhagen</atem:parameter>\n"
    "<atem:parameter name=\"days\">3</atem:parameter>\n"
    "<atem:parameter name=\"opts\">{\"hourly\": true}</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls><|eom|>"
    "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
    "<atem:invoke name=\"get_weather\">\n"
    "<atem:parameter name=\"city\">Aarhus</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls><|eot|>"
)
am = tc.final_message(ATEM_REPLY, False, TOOLS, style="atem")
assert am["reasoning_content"] == "Let me check the weather.", am
assert am["content"] == "Checking Copenhagen and Aarhus.", am
assert len(am["tool_calls"]) == 2 and args(am, 0) == {"city": "Copenhagen", "days": 3, "opts": {"hourly": True}}, am
assert args(am, 1) == {"city": "Aarhus"}, am

ATEM_PLAIN = " to=self<|message|>2+2=4<|eom|><|start|>assistant to=user<|message|>The answer is 4.<|eot|>"
for step in (1, 2, 5, 17):
    r, c, calls, live = stream(ATEM_REPLY, False, TOOLS, step, style="atem")
    assert r == "Let me check the weather." and c == "Checking Copenhagen and Aarhus." and len(calls) == 2 and live > 2, (step, r, c, calls, live)
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Copenhagen", "days": 3, "opts": {"hourly": True}}
    assert json.loads(calls[1]["function"]["arguments"]) == {"city": "Aarhus"}

    r, c, calls, live = stream(ATEM_PLAIN, False, None, step, style="atem")
    assert r == "2+2=4" and c == "The answer is 4." and not calls and live == 0, (step, r, c)

# Regression: GLM stray closing tag in tool name (e.g. "<tool_call>files</arg_value><arg_key>...")
GLM_STRAY = "<tool_call>get_weather</arg_value><arg_key>city</arg_key><arg_value>Copenhagen</arg_value></tool_call>"
mg = tc.final_message(GLM_STRAY, False, TOOLS)
assert len(mg["tool_calls"]) == 1 and mg["tool_calls"][0]["function"]["name"] == "get_weather" and args(mg) == {"city": "Copenhagen"}, mg

# Regression: Pydantic v2 nullable string schemas (anyOf: [{type: string}, {type: null}]) keep string values as strings
PYDANTIC_TOOLS = [{"type": "function", "function": {"name": "files", "parameters": {"type": "object", "properties": {
    "action": {"type": "string"},
    "content": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "find": {"type": ["string", "null"]},
}}}}]
ATEM_DUP_NS = (
    " to=files<|message|><atem:function_calls>\n"
    "<atem:invoke name=\"files.files\">\n"
    "<atem:parameter name=\"action\">write</atem:parameter>\n"
    "<atem:parameter name=\"content\">12345</atem:parameter>\n"
    "<atem:parameter name=\"find\">null</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls><|eot|>"
)
ap = tc.final_message(ATEM_DUP_NS, False, PYDANTIC_TOOLS, style="atem")
assert ap["tool_calls"][0]["function"]["name"] == "files", ap
assert args(ap) == {"action": "write", "content": "12345", "find": None}, args(ap)

# Incremental streaming across DSML (DeepSeek), GLM, Qwen (multiline + escaping), ATEM nullable, JSON fallback, Inkling-2, and Anthropic StreamConverter
WRITE_TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"},
    "content": {"type": "string"},
    "line": {"type": "integer"},
}}}}]
BIG_CONTENT = 'line1 with "quotes" and \\backslash\\ and unicode æøå\nline2\n' + ("abcdef0123456789\n" * 20)
DSML_BIG = (
    'Let me plan.</think>\nJeg skriver nu filen.\n<｜DSML｜ calls>\n'
    '<｜DSML｜ invoke name="write">\n'
    '<｜DSML｜ parameter name="path" string="true">PLAN.md</｜DSML｜ parameter>\n'
    f'<｜DSML｜ parameter name="content" string="true">{BIG_CONTENT}</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="line" string="false">42</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n'
    '<｜DSML｜ invoke name="write">\n'
    '<｜DSML｜ parameter name="path" string="true">README.md</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="content" string="true">hi</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n'
    '</｜DSML｜ calls>'
)
GLM_BIG = (
    f"<tool_call>write<arg_key>path</arg_key><arg_value>PLAN.md</arg_value>"
    f"<arg_key>content</arg_key><arg_value>{BIG_CONTENT}</arg_value>"
    f"<arg_key>line</arg_key><arg_value>42</arg_value></tool_call>"
)
QWEN_BIG = (
    f"<tool_call>\n<function=write>\n<parameter=path>\nPLAN.md\n</parameter>\n"
    f"<parameter=content>\n{BIG_CONTENT}\n</parameter>\n"
    f"<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>"
)
INK2_BIG = (
    "<|message_model|><|content_thinking|>thinking<|end_message|>"
    "<|message_model|><|content_text|>done<|end_message|>"
    '<|message_model|>write<|content_invoke_tool_json|>{"name":"write","args":{"path":"a.md","content":"hi"}}<|end_message|>'
    f"<|message_model|>write<|content_invoke_tool_text|>{BIG_CONTENT}<|end_message|>"
    "<|content_model_end_sampling|>"
)
for step in (1, 2, 3, 5, 17):
    r, c, calls, live = stream(DSML_BIG, True, WRITE_TOOLS, step)
    assert r == "Let me plan." and c == "Jeg skriver nu filen." and len(calls) == 2 and live > 10, (step, r, c, live)
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "PLAN.md", "content": BIG_CONTENT, "line": 42}
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "README.md", "content": "hi"}

    r, c, calls, live = stream(GLM_BIG, False, WRITE_TOOLS, step)
    assert len(calls) == 1 and live > 10 and json.loads(calls[0]["function"]["arguments"]) == {"path": "PLAN.md", "content": BIG_CONTENT, "line": 42}

    r, c, calls, live = stream(GLM_STRAY, False, TOOLS, step)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and json.loads(calls[0]["function"]["arguments"]) == {"city": "Copenhagen"}

    r, c, calls, live = stream(TWO, False, TOOLS, step)
    assert len(calls) == 2 and json.loads(calls[0]["function"]["arguments"])["city"] == "Copenhagen" and json.loads(calls[1]["function"]["arguments"])["city"] == "Aarhus"

    r, c, calls, live = stream(QWEN_BIG, False, WRITE_TOOLS, step)
    assert len(calls) == 1 and live > 10 and json.loads(calls[0]["function"]["arguments"]) == {"path": "PLAN.md", "content": BIG_CONTENT, "line": 42}

    r, c, calls, live = stream('<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>', False, TOOLS, step)
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"city": "Oslo"}

    r, c, calls, live = stream(ATEM_DUP_NS, False, PYDANTIC_TOOLS, step, style="atem")
    assert len(calls) == 1 and calls[0]["function"]["name"] == "files" and json.loads(calls[0]["function"]["arguments"]) == {"action": "write", "content": "12345", "find": None}

    r, c, calls, live = stream(INK2_BIG, False, WRITE_TOOLS, step, style="inkling2")
    assert r == "thinking" and c == "done" and len(calls) == 2 and live > 10, (step, r, c, live)
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.md", "content": "hi"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"input": BIG_CONTENT}

# Truncated (max_tokens) mid-stream tool call must still close as valid JSON
TRUNC_DSML = '<｜DSML｜ calls><｜DSML｜ invoke name="write"><｜DSML｜ parameter name="content" string="true">hello "world'
r, c, calls, live = stream(TRUNC_DSML, False, WRITE_TOOLS, step=4)
assert len(calls) == 1 and live >= 2 and json.loads(calls[0]["function"]["arguments"]) == {"content": 'hello "world'}

# Anthropic StreamConverter compatibility with incremental tool_calls chunks
import anthropic_api
conv = anthropic_api.StreamConverter("DeepSeek-V4.1-Flash-1214")
sp = tc.StreamSplitter(True, WRITE_TOOLS)
anth_events = []
for i in range(0, len(DSML_BIG), 11):
    for k, payload in sp.push(DSML_BIG[i:i + 11]):
        delta = {"reasoning_content": payload} if k == "reasoning" else ({"content": payload} if k == "content" else {"tool_calls": [payload]})
        line = "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        anth_events.append(conv.feed(line))
rest, _ = sp.finish()
for k, payload in rest:
    delta = {"reasoning_content": payload} if k == "reasoning" else ({"content": payload} if k == "content" else {"tool_calls": [payload]})
    line = "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    anth_events.append(conv.feed(line))
anth_events.append(conv.feed('data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}'))
anth_events.append(conv.close())
anth_raw = b"".join(anth_events).decode()
tool_inputs = []
cur_json = None
for block in anth_raw.strip().split("\n\n"):
    lines_b = dict(l.split(": ", 1) for l in block.splitlines() if ": " in l)
    ev_type = lines_b.get("event")
    ev_data = json.loads(lines_b["data"])
    if ev_type == "content_block_start" and ev_data["content_block"]["type"] == "tool_use":
        cur_json = ""
    elif ev_type == "content_block_delta" and ev_data["delta"]["type"] == "input_json_delta":
        cur_json += ev_data["delta"]["partial_json"]
    elif ev_type == "content_block_stop" and cur_json is not None:
        tool_inputs.append(json.loads(cur_json))
        cur_json = None
assert tool_inputs == [{"path": "PLAN.md", "content": BIG_CONTENT, "line": 42}, {"path": "README.md", "content": "hi"}], tool_inputs

# Mistral Large 5 / NemoChonk [THINK]...[/THINK] and [TOOL_CALLS] parsing
assert tc.opens_thinking("<s>[INST]Hi[/INST][THINK]")
assert not tc.opens_thinking("<s>[INST]Hi[/INST][THINK]ok[/THINK]")
m_msg = tc.final_message("step 1[/THINK]391", True, None, style="mistral")
assert m_msg == {"role": "assistant", "content": "391", "reasoning_content": "step 1"}, m_msg
m_tc = tc.final_message('plan[/THINK]Calling tool[TOOL_CALLS]get_weather[CALL_ID]c1[ARGS]{"city":"Copenhagen"}', True, WRITE_TOOLS, style="mistral")
assert m_tc["reasoning_content"] == "plan" and m_tc["content"] == "Calling tool"
assert len(m_tc["tool_calls"]) == 1 and m_tc["tool_calls"][0]["id"] == "c1"
assert m_tc["tool_calls"][0]["function"]["name"] == "get_weather"
assert json.loads(m_tc["tool_calls"][0]["function"]["arguments"]) == {"city": "Copenhagen"}

print("toolcalls: all tests pass")
