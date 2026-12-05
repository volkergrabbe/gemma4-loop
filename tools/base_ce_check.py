"""Ground-truth check: is the eval's T=1 CE a real base-model number?

Compares, on identical held-out batches:
  A) plain base model loss (model(input_ids, labels) -- no adapter at all)
  B) adapter num_loops=1 loss (claimed bit-identical to base)
  C) adapter num_loops=1 loss at the TRAINING seq_len (512)

If A ~= B, the adapter's T=1 path is sound and the 4.29 is a property of the
data/format. If A ~= 1.3 while B ~= 4.3, the adapter eval path is broken.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gemma4_loop.data import build_examples, collate
from gemma4_loop.eval import load_adapter
from gemma4_loop.train import load_base

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/gates300"
MODEL = "/home/administrator/models/gemma-4-12B-it"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 24

adapter, tok, cfg, _, _ = load_adapter(Path(RUN), MODEL, use_4bit=True)
dev = next(adapter.parameters()).device

ex = build_examples(reasoning=120, general=0, seed=999)


def make_batch(ex_item, seq_len):
    prefix = tok.apply_chat_template([{"role": "user", "content": ex_item.prompt}],
                                     tokenize=False, add_generation_prompt=True)
    full = tok(prefix + ex_item.answer, add_special_tokens=False).input_ids[:seq_len]
    n_pre = min(len(tok(prefix, add_special_tokens=False).input_ids), len(full))
    labels = [-100] * n_pre + full[n_pre:]
    return collate([{"input_ids": full, "labels": labels}], pad_token_id=tok.pad_token_id or 0)


base_losses, t1_losses, t1_short = [], [], []
n_tok = []
for i, e in enumerate(ex[:LIMIT]):
    b = make_batch(e, 1024)
    ids = b["input_ids"].to(dev)
    att = b["attention_mask"].to(dev)
    lab = b["labels"].to(dev)

    # A) plain base
    out = adapter.base(input_ids=ids, attention_mask=att, labels=lab)
    base_losses.append(float(out.loss))

    # B) adapter T=1, same batch
    o1 = adapter(input_ids=ids, attention_mask=att, labels=lab, num_loops=1, return_logits=False)
    t1_losses.append(float(o1.loss))

    # C) adapter T=1 at training seq_len
    b2 = make_batch(e, 512)
    o2 = adapter(input_ids=b2["input_ids"].to(dev), attention_mask=b2["attention_mask"].to(dev),
                 labels=b2["labels"].to(dev), num_loops=1, return_logits=False)
    t1_short.append(float(o2.loss))

    sup = int((lab != -100).sum())
    n_tok.append(sup)
    print(f"[{i+1}/{LIMIT}] base {base_losses[-1]:.3f}  adapterT1 {t1_losses[-1]:.3f}  "
          f"T1@512 {t1_short[-1]:.3f}  supervised_tokens {sup}", flush=True)

m = lambda v: sum(v) / len(v)
print(f"\nMEAN over {LIMIT} examples (supervised tokens avg {m(n_tok):.0f}):")
print(f"  A base model          : {m(base_losses):.4f}")
print(f"  B adapter T=1         : {m(t1_losses):.4f}")
print(f"  C adapter T=1 @512    : {m(t1_short):.4f}")
d = m(t1_losses) - m(base_losses)
print(f"\nA vs B: {'OK - adapter T=1 matches base' if abs(d) < 0.02 else 'MISMATCH'} (delta {d:+.4f})")
