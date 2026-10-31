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


def stream(text, in_think, tools, step=3):
    sp = tc.StreamSplitter(in_think, tools)
    r = c = ""
    for i in range(0, len(text), step):
        for k, t in sp.push(text[i:i + step]):
            if k == "reasoning": r += t
            else: c += t
    rest, calls = sp.finish()
    for k, t in rest:
        if k == "reasoning": r += t
        else: c += t
    return r, c, calls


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
    r, c, calls = stream("thinking...</think>\n\n" + QWEN, True, TOOLS, step)
    assert r == "thinking..." and c == "Let me check." and len(calls) == 1, (step, r, c)
    r, c, calls = stream("plain answer with < and <tool but no call", False, TOOLS, step)
    assert c == "plain answer with < and <tool but no call" and not calls, (step, c)
    r, c, calls = stream("think</think>answer", True, None, step)
    assert r == "think" and c == "answer" and not calls, (step, r, c)
msgs = tc.prepare_messages([{"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]}])
assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"city": "Oslo"} and msgs[0]["tool_calls"][0]["name"] == "get_weather"
assert tc.opens_thinking("<|assistant|><think>") and not tc.opens_thinking("<think></think>")
print("toolcalls: all tests pass")
