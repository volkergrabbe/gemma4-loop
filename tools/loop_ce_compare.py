"""Does the loop pay off? Base vs T=1/2/3 teacher-forced CE on identical batches.

One table, same examples, same masking, no adapter-side trickery:
  A) plain base model          (no adapter at all)
  B) adapter T=1               (should match A)
  C) adapter T=2
  D) adapter T=3

Usage (inside run_in_window.sh on VM 502):
  PYTHONPATH=. .venv/bin/python tools/loop_ce_compare.py runs/gates300 24
"""
import json
import sys
from pathlib import Path

import torch

from gemma4_loop.data import build_examples, collate
from gemma4_loop.eval import load_adapter

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/gates300"
MODEL = "/home/administrator/models/gemma-4-12B-it"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 24
LOOPS = [1, 2, 3]

adapter, tok, cfg, _, _ = load_adapter(Path(RUN), MODEL, use_4bit=True)
dev = next(adapter.parameters()).device
ex = build_examples(reasoning=120, general=0, seed=999)

acc = {"base": [], **{f"T{t}": [] for t in LOOPS}}
best = {f"T{t}": 0 for t in LOOPS}

for i, e in enumerate(ex[:LIMIT]):
    prefix = tok.apply_chat_template([{"role": "user", "content": e.prompt}],
                                     tokenize=False, add_generation_prompt=True)
    full = tok(prefix + e.answer, add_special_tokens=False).input_ids[:1024]
    n_pre = min(len(tok(prefix, add_special_tokens=False).input_ids), len(full))
    labels = [-100] * n_pre + full[n_pre:]
    b = collate([{"input_ids": full, "labels": labels}], pad_token_id=tok.pad_token_id or 0)
    ids, att, lab = b["input_ids"].to(dev), b["attention_mask"].to(dev), b["labels"].to(dev)

    with torch.no_grad():
        acc["base"].append(float(adapter.base(input_ids=ids, attention_mask=att, labels=lab).loss))
        row = {}
        for t in LOOPS:
            o = adapter(input_ids=ids, attention_mask=att, labels=lab, num_loops=t, return_logits=False)
            acc[f"T{t}"].append(float(o.loss))
            row[t] = acc[f"T{t}"][-1]
    best[f"T{min(row.items(), key=lambda kv: kv[1])[0]}"] += 1
    print(f"[{i+1}/{LIMIT}] base {acc['base'][-1]:.3f}  " +
          "  ".join(f"T{t} {row[t]:.3f}" for t in LOOPS), flush=True)

m = lambda v: sum(v) / len(v)
base = m(acc["base"])
print(f"\nMEAN cross-entropy over {LIMIT} held-out examples (lower is better):")
print(f"  base model   : {base:.4f}")
for t in LOOPS:
    print(f"  T={t}          : {m(acc[f'T{t}']):.4f}   delta vs base {m(acc[f'T{t}'])-base:+.4f}")
print("\nbest depth per example:", {f"T{t}": best[f"T{t}"] for t in LOOPS})
json.dump({k: m(v) for k, v in acc.items()} | {"best": best, "limit": LIMIT, "run": RUN},
          open(f"{RUN}/ce_compare.json", "w"), indent=2)
