"""T=3 degeneration probe: which inference-side mode rescues generation?

Modes on 6 unseen GSM8K test problems:
  raw      T=3 as trained (loop_norm every pass)
  normlast T=3 with loop_norm only at the last pass (mechanism test: if this
           fixes generation, the double loop_norm application is the killer)
  ens      T=3 with logits averaged with T=1 (depth ensemble)

Also prints the first-token top-3 for each mode on the first prompt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gemma4_loop.data import _gsm8k, render_prompt
from gemma4_loop.eval import greedy, load_adapter

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/native300"
MODEL = "/home/administrator/models/gemma-4-12B-it"

adapter, tok, cfg, _, _ = load_adapter(Path(RUN), MODEL, use_4bit=True)
dev = next(adapter.parameters()).device

ex = _gsm8k(6, split="test")

# ---- first-token distribution inspection on prompt 0 ----
prefix = render_prompt(tok, ex[0].prompt)
ids = tok(prefix, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
print("first-token top-3 after the generation point:")
for label, kw in [("T=1", dict(num_loops=1)),
                  ("T=2", dict(num_loops=2)),
                  ("T=3 raw", dict(num_loops=3, loop_norm_mode="every")),
                  ("T=3 normlast", dict(num_loops=3, loop_norm_mode="last"))]:
    with torch.no_grad():
        lg = adapter(input_ids=ids, return_logits=True, **kw).logits[0, -1].float()
    top = torch.topk(lg, 3)
    toks = [repr(tok.decode([i])) for i in top.indices.tolist()]
    ps = [f"{p:.3f}" for p in torch.softmax(lg, -1)[top.indices].tolist()]
    print(f"  {label:14s}: " + "  ".join(f"{t}={p}" for t, p in zip(toks, ps)))

MODES = [
    ("T=3 raw", dict(loops=3)),
    ("T=3 normlast", dict(loops=3, loop_norm_mode="last")),
    ("T=3 ens(T1)", dict(loops=3, ensemble_base=True)),
]

print("\ngeneration per mode (first 150 chars) + correctness:")
for i, e in enumerate(ex):
    gold = e.answer.rsplit("####", 1)[-1].strip().replace(",", "")
    print(f"\n[{i}] gold={gold}  q={e.prompt[:60]}...")
    for label, kw in MODES:
        text, tps = greedy(adapter, tok, e.prompt, max_new=200, **kw)
        ok = "?"
        import re
        m = re.findall(r"####\s*\$?([\d,\.]+)", text)
        got = m[-1].replace(",", "").rstrip(".") if m else None
        ok = "OK " if got == gold else "MISS"
        print(f"  {label:14s} {tps:5.2f} tok/s {ok} -> {text.strip()[:150]!r}")
