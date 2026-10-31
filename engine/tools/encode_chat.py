"""Encode a chat message with the checkpoint's tokenizer + chat template (thinking off) to token ids.
usage: python encode_chat.py <snapshot> "<user message>" > ids.txt"""
import json
import sys

import jinja2
from tokenizers import Tokenizer

snap, msg = sys.argv[1], sys.argv[2]
tk = Tokenizer.from_file(f"{snap}/tokenizer.json")
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
text = env.from_string(open(f"{snap}/chat_template.jinja").read()).render(
    messages=[{"role": "user", "content": msg}], add_generation_prompt=True, enable_thinking=False)
print(" ".join(map(str, tk.encode(text, add_special_tokens=False).ids)))
