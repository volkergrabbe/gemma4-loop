"""Evaluate a trained depth-loop adapter: T=1 vs T=2/T=3.

Two measurements, both honest:

* teacher-forced cross-entropy on a held-out slice (cheap, deterministic)
* greedy generation with **full re-forward per token** (no KV cache -- the loop
  needs a virtual-layer cache, which is a separate piece of work). Slow but
  correct, and it prints tokens/s so the cost is visible.

    .venv/bin/python -m gemma4_loop.eval --run runs/loop12b --limit 40 --gen 6
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def load_adapter(run: Path, model_id: str | None = None, use_4bit: bool = True, device: str = "cuda"):
    from gemma4_loop.adapter import Gemma4LoopAdapter
    from gemma4_loop.train import load_base

    cfg = json.loads((run / "adapter_config.json").read_text())
    base, tok = load_base(model_id or cfg["base_model"], use_4bit)
    adapter = Gemma4LoopAdapter(
        base,
        loop_start=cfg["loop_start"],
        loop_end=cfg["loop_end"],
        max_loops=cfg["max_loops"],
        lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
    )
    state = torch.load(run / "adapter.pt", map_location="cpu", weights_only=True)
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    # `core.N.layer.*` and `base.*` are frozen base weights -- deliberately
    # not saved, so their absence is expected.
    missing = [k for k in missing
               if not (k.startswith(("base.", "lm.", "lm_head.")) or ".layer." in k)]
    bridge_path = run / "bridge.pt"
    if bridge_path.exists():
        adapter.set_bridge(torch.load(bridge_path, map_location="cpu", weights_only=True))
    adapter.eval()
    return adapter, tok, cfg, missing, unexpected


@torch.no_grad()
def held_out_loss(adapter, tok, examples, loops: list[int], limit: int, seq_len: int = 1024):
    from gemma4_loop.data import collate, render_pair

    rows = []
    for ex in examples[:limit]:
        prefix, full_text = render_pair(tok, ex.prompt, ex.answer)
        full = tok(full_text, add_special_tokens=False).input_ids[:seq_len]
        n_pre = min(len(tok(prefix, add_special_tokens=False).input_ids), len(full))
        labels = [-100] * n_pre + full[n_pre:]
        b = collate([{"input_ids": full, "labels": labels}], pad_token_id=tok.pad_token_id or 0)
        dev = next(adapter.parameters()).device
        for T in loops:
            # return_logits=False -> memory-efficient loss path (supervised
            # positions only); identical value, a fraction of the VRAM.
            o = adapter(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev),
                        labels=b["labels"].to(dev), num_loops=T, return_logits=False)
            rows.append((T, float(o.loss.detach())))
    out = {}
    for T in loops:
        vals = [l for t, l in rows if t == T]
        out[T] = sum(vals) / len(vals)
    return out


@torch.no_grad()
def greedy(adapter, tok, prompt: str, loops: int, max_new: int = 96,
           ensemble_base: bool = False, loop_norm_mode: str = "every",
           rep_cutoff: bool = True):
    """Greedy decoding with full re-forward (no KV cache).

    ensemble_base: average the looped logits with the T=1 (stock) logits at
        every step -- an inference-only depth ensemble that anchors the
        distribution when deep passes drift (T=3 degeneration).
    loop_norm_mode: passed through to the adapter ("every" = trained behaviour).
    rep_cutoff: stop when the tail 16-token window has repeated 3x (degenerate
        loops would otherwise burn the full budget).
    """
    dev = next(adapter.parameters()).device
    from gemma4_loop.data import render_prompt

    prefix = render_prompt(tok, prompt)
    ids = tok(prefix, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    # native turn close + eos both end the generation
    tc = tok.convert_tokens_to_ids("<turn|>")
    eos = {i for i in (getattr(tok, "eos_token_id", None), tc) if i is not None and i >= 0}
    gen: list[int] = []
    t0 = time.time()
    for _ in range(max_new):
        o = adapter(input_ids=ids, num_loops=loops, return_logits=True,
                    loop_norm_mode=loop_norm_mode)
        logits = o.logits[0, -1]
        if ensemble_base and loops > 1:
            o1 = adapter(input_ids=ids, num_loops=1, return_logits=True)
            logits = (logits + o1.logits[0, -1]) / 2
        nxt = int(logits.argmax())
        gen.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
        if nxt in eos:
            break
        if rep_cutoff and len(gen) >= 48 and len(gen) % 16 == 0:
            tail = tuple(gen[-16:])
            if sum(1 for i in range(0, len(gen) - 15) if tuple(gen[i:i+16]) == tail) >= 3:
                break
    text = tok.decode(gen, skip_special_tokens=True)
    dt = time.time() - t0
    return text, (len(gen) / dt if dt > 0 else 0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/loop")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--gen", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--loops", default="1,2,3")
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args(argv)

    loops = [int(x) for x in args.loops.split(",")]
    adapter, tok, cfg, missing, unexpected = load_adapter(
        Path(args.run), args.model, not args.no_4bit)
    print(f"loaded {args.run}: loop {cfg['loop_start']}..{cfg['loop_end']}, T<={cfg['max_loops']}")
    if missing:
        print(f"WARNING missing keys: {len(missing)}")
    if unexpected:
        print(f"WARNING unexpected keys: {len(unexpected)}")

    from gemma4_loop.data import build_examples

    ex = build_examples(reasoning=120, general=0, seed=999)
    losses = held_out_loss(adapter, tok, ex, loops, args.limit)
    print("\nteacher-forced cross-entropy (lower is better):")
    base = losses[1]
    for T, v in losses.items():
        print(f"  T={T}: {v:.4f}   delta vs T=1: {v - base:+.4f}")

    prompts = [
        "A store sells notebooks for $3 each and pens for $1.50 each. "
        "Maya buys 4 notebooks and 6 pens. How much does she spend in total?",
        "Three boxes contain 12, 7 and 19 marbles. I move 5 from the largest box "
        "into the smallest, then double the middle box. How many marbles in total?",
    ][: args.gen]
    for p in prompts:
        print(f"\n--- prompt: {p[:70]}...")
        for T in loops:
            text, tps = greedy(adapter, tok, p, T, max_new=args.max_new)
            print(f"  [T={T}] {tps:.2f} tok/s  ->  {text.strip()[:220]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
