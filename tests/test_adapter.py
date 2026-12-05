"""Unit tests for the Gemma 4 depth-loop adapter -- run on CPU with a tiny config.

Run: .venv/bin/python -m tests.test_adapter
"""

from __future__ import annotations

import sys

import torch

from gemma4_loop.adapter import Gemma4LoopAdapter
from gemma4_loop.procrustes import fit_orthogonal_bridge, orthogonality_error

torch.manual_seed(0)


def tiny_config():
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedConfig,
        Gemma4UnifiedTextConfig,
    )

    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 2
    text = Gemma4UnifiedTextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        layer_types=layer_types,
        attention_k_eq_v=True,
        final_logit_softcapping=30.0,
        global_head_dim=32,
        num_global_key_value_heads=1,
    )
    return Gemma4UnifiedConfig(text_config=text, vision_config=None, audio_config=None)


def build(tiny=True, max_loops=3):
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedForConditionalGeneration,
    )

    base = Gemma4UnifiedForConditionalGeneration(tiny_config()).eval()
    adapter = Gemma4LoopAdapter(base, loop_start=6, loop_end=12, max_loops=max_loops, lora_r=4)
    return base, adapter


def ref_forward(base, input_ids, attention_mask):
    """Reference: the untouched transformers text path."""
    return base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits


def main() -> int:
    failures = []

    def check(name, cond, detail=""):
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        if not cond:
            failures.append(name)

    base, adapter = build()
    tr, tot = adapter.num_trainable()
    print(f"trainable {tr:,} / {tot:,} = {100 * tr / tot:.4f}%")
    # NB: the tiny test model has only 12 layers / hidden 64, so the adapter is a
    # much larger share than on the real 12B (~0.05%). Only sanity-check here.
    check("trainable surface small", tr / tot < 0.05, f"{100 * tr / tot:.3f}%")
    trainable_names = {n for n, p in adapter.named_parameters() if p.requires_grad}
    allowed = ("step_embeddings", "loop_gates", "loop_norm", "input_norm", "lora_A", "lora_B", "pass_gate")
    stray = [n for n in trainable_names if not any(part.startswith(allowed) for part in n.split("."))]
    check("only adapter params trainable", not stray, f"stray={stray[:3]}")

    ids = torch.randint(0, 512, (2, 20))
    mask = torch.ones_like(ids)

    # 1) T=1 must be bit-identical to the stock model
    with torch.no_grad():
        ref = ref_forward(base, ids, mask)
        out1 = adapter(input_ids=ids, attention_mask=mask, num_loops=1)
    d1 = (ref - out1.logits).abs().max().item()
    check("T=1 bit-identical to base", d1 < 1e-6, f"max|d|={d1:.3e}")

    # 2) zero-init gates => T=3 identical to T=1 (extra passes contribute nothing)
    with torch.no_grad():
        out3 = adapter(input_ids=ids, attention_mask=mask, num_loops=3)
    d3 = (out1.logits - out3.logits).abs().max().item()
    check("T=3 == T=1 at init (gates 0)", d3 < 1e-6, f"max|d|={d3:.3e}")

    # 3) non-zero gates change the output, and the model still runs
    with torch.no_grad():
        adapter.loop_gates.data[1:] = 0.5
        out3b = adapter(input_ids=ids, attention_mask=mask, num_loops=3)
    d3b = (out1.logits - out3b.logits).abs().max().item()
    check("T=3 != T=1 with open gates", d3b > 1e-4, f"max|d|={d3b:.3e}")
    check("logits finite with open gates", bool(torch.isfinite(out3b.logits).all()))
    check("logits respect softcap 30", float(out3b.logits.abs().max()) <= 30.0 + 1e-3,
          f"max={float(out3b.logits.abs().max()):.3f}")

    # 4) backward reaches every adapter parameter
    adapter.zero_grad(set_to_none=True)
    labels = ids.clone()
    loss_out = adapter(input_ids=ids, attention_mask=mask, labels=labels, num_loops=3)
    loss_out.loss.backward()
    missing = [n for n, p in adapter.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    check("gradients on all adapter params", not missing, f"missing={missing[:4]}")
    check("loss finite", bool(torch.isfinite(loss_out.loss)))
    lora_grads = [m.lora_B.grad.abs().sum().item() for m in adapter.lora_modules]
    check("LoRA_B receives gradient", sum(lora_grads) > 0, f"sum={sum(lora_grads):.3e}")

    # 5) Procrustes bridge
    with torch.no_grad():
        x_in = torch.randn(4096, 64)
        rot, _ = torch.linalg.qr(torch.randn(64, 64))
        x_out = x_in @ rot + 0.05 * torch.randn(4096, 64) + 3.0
    br = fit_orthogonal_bridge(x_in, x_out)
    check("bridge is orthogonal", orthogonality_error(br["R"]) < 1e-4,
          f"err={orthogonality_error(br['R']):.2e}")
    check("bridge aligns frames", br["cos_after"] > 0.9 and br["cos_before"] < 0.2,
          f"cos {br['cos_before']:.3f} -> {br['cos_after']:.3f}")

    # 6) calibrate + loop with bridge active
    adapter.set_bridge(None)
    batches = [(torch.randint(0, 512, (1, 24)), torch.ones(1, 24, dtype=torch.long)) for _ in range(4)]
    stats = adapter.calibrate_bridge(batches)
    check("calibrate_bridge returns stats", "cos_after" in stats, f"{stats.get('cos_after', float('nan')):.3f}")
    with torch.no_grad():
        out_b = adapter(input_ids=ids, attention_mask=mask, num_loops=2)
    check("bridge path runs", bool(torch.isfinite(out_b.logits).all()))

    # 7) padding is masked (masked rows must not change the loss of the rest)
    ids2 = torch.cat([ids, torch.zeros(2, 8, dtype=torch.long)], dim=1)
    mask2 = torch.cat([mask, torch.zeros(2, 8, dtype=torch.long)], dim=1)
    with torch.no_grad():
        a = adapter(input_ids=ids2, attention_mask=mask2, num_loops=2, return_logits=False, return_hidden=True)
        b = adapter(input_ids=ids, attention_mask=mask, num_loops=2, return_logits=False, return_hidden=True)
    dd = (a.hidden_states[:, :20] - b.hidden_states).abs().max().item()
    check("right padding does not leak", dd < 1e-4, f"max|d|={dd:.3e}")

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
