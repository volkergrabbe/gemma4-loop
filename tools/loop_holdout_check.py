"""Decisive check: does the loop pay off on data the adapter never saw?

Two things the earlier eval could not answer:

1. `build_examples(reasoning=120)` returns the FIRST 120 GSM8K *train* rows --
   a subset of the 1200 rows the adapter was trained on. So the reported
   T=2/T=3 cross-entropy drop was measured on training data.
2. `eval.py` generates with `add_generation_prompt=True`, which injects an empty
   thought channel -- a format the base model was not tuned on (see data.py:
   measured 2.5 CE worse). The degenerate T=2/T=3 samples may be a format
   artefact, not a loop artefact.

This script measures both properly on GSM8K **test** (never trained on):
  A) base / T=1 / T=2 / T=3 teacher-forced CE, identical batches
  B) greedy generation with the native prefix (`render_prompt`)

Usage (inside run_in_window.sh on VM 502):
  PYTHONPATH=. .venv/bin/python tools/loop_holdout_check.py runs/gates300 24 2
"""
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset

from gemma4_loop.data import collate, render_prompt
from gemma4_loop.eval import load_adapter

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/gates300"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 24
NGEN = int(sys.argv[3]) if len(sys.argv) > 3 else 2
MODEL = "/home/administrator/models/gemma-4-12B-it"
LOOPS = [1, 2, 3]

adapter, tok, cfg, _, _ = load_adapter(Path(RUN), MODEL, use_4bit=True)
dev = next(adapter.parameters()).device
ds = load_dataset("openai/gsm8k", "main", split="test")
ex = [{"prompt": r["question"], "answer": r["answer"]} for r in ds.select(range(120))]

acc = {"base": [], **{f"T{t}": [] for t in LOOPS}}
best = {f"T{t}": 0 for t in LOOPS}

print(f"=== held-out CE (GSM8K test, {LIMIT} examples) ===", flush=True)
for i, e in enumerate(ex[:LIMIT]):
    prefix = render_prompt(tok, e["prompt"])
    full = tok(prefix + e["answer"] + "<turn|>\n", add_special_tokens=False).input_ids[:1024]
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
print(f"\nMEAN held-out CE ({LIMIT} GSM8K test examples):")
print(f"  base : {base:.4f}")
for t in LOOPS:
    d = m(acc[f"T{t}"]) - base
    print(f"  T={t}  : {m(acc[f'T{t}']):.4f}   delta {d:+.4f} ({100*d/base:+.1f} %)")
print("best depth per example:", best, flush=True)

print(f"\n=== greedy generation, native prefix, {NGEN} prompts ===", flush=True)
for e in ex[:NGEN]:
    prefix = render_prompt(tok, e["prompt"])
    print(f"\n--- prompt: {e['prompt'][:80]}...\n--- gold: {e['answer'].replace(chr(10),' | ')[:120]}")
    ids0 = tok(prefix, return_tensors="pt").input_ids.to(dev)
    for t in LOOPS:
        ids = ids0
        t0, n = time.time(), 0
        with torch.no_grad():
            for _ in range(96):
                o = adapter(input_ids=ids, num_loops=t, return_logits=True)
                nxt = int(o.logits[0, -1].argmax())
                ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
                n += 1
                if nxt == tok.eos_token_id:
                    break
        dt = time.time() - t0
        txt = tok.decode(ids[0, ids0.shape[1]:], skip_special_tokens=True)
        print(f"  [T={t}] {n/dt:.1f} tok/s  {txt.strip()[:200]!r}", flush=True)
