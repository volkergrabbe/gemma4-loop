"""Verify the native-format SFT split for Gemma 4 12B.

The assistant turn renders as <|turn>model\\n + answer + <turn|>\\n with NO
thought channel (the add_generation_prompt=True variant injects an empty
closed thought instead -- off-distribution as an SFT prefix).

This checks that
  prefix = apply_chat_template([user], add_generation_prompt=False)
is an exact string-prefix of
  full    = apply_chat_template([user, assistant])
and prints the supervised target segment.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

MP = "/home/administrator/models/gemma-4-12B-it"
t = AutoTokenizer.from_pretrained(MP)
t.chat_template = open(f"{MP}/chat_template.jinja").read()

q = "Maya buys 4 notebooks for $3 each. How much does she spend?"
a = "Maya buys 4 notebooks at $3 each: 4*3 = 12.\n#### 12"

prefix = t.apply_chat_template([{"role": "user", "content": q}],
                               tokenize=False, add_generation_prompt=False)
full = t.apply_chat_template(
    [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
    tokenize=False)

print("prefix is prefix of full:", full.startswith(prefix))
print("=== prefix ===")
print(repr(prefix))
print("=== target segment (full minus prefix) ===")
print(repr(full[len(prefix):]) if full.startswith(prefix) else repr(full))
print()
n_pre = len(t(prefix, add_special_tokens=False).input_ids)
n_full = len(t(full, add_special_tokens=False).input_ids)
print(f"prefix tokens: {n_pre}, full tokens: {n_full}, supervised: {n_full - n_pre}")
