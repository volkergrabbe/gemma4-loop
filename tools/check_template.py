import json
import sys

from transformers import AutoTokenizer

MP = "/home/administrator/models/gemma-4-12B-it"
t = AutoTokenizer.from_pretrained(MP)
t.chat_template = open(f"{MP}/chat_template.jinja").read()

tpl = t.chat_template
print("template mentions enable_thinking:", "enable_thinking" in tpl)

msgs = [{"role": "user", "content": "Frage"}]
for kw in ({}, {"enable_thinking": False}):
    try:
        s = t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        print(kw, "->", repr(s))
    except Exception as e:
        print(kw, "ERR", type(e).__name__, e)
