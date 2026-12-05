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
    allowed = ("step_embeddings", "loop_gates", "loop_norm", "input_norm", "down", "up", "gate")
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
    up_grads = [m.up.weight.grad.abs().sum().item() if m.up.weight.grad is not None else 0.0
                for m in adapter.core]
    check("core adapter receives gradient", sum(up_grads) > 0, f"sum={sum(up_grads):.3e}")

    # 4b) cheap loss path must equal the full-logits path exactly
    with torch.no_grad():
        full = adapter(input_ids=ids, attention_mask=mask, num_loops=3, return_logits=True)
        ref_loss = adapter._loss(full.logits, labels)
        cheap = adapter(input_ids=ids, attention_mask=mask, labels=labels, num_loops=3, return_logits=False)
    dl = abs(float(ref_loss) - float(cheap.loss))
    check("cheap loss == full-logit loss", dl < 1e-6, f"|d|={dl:.2e}")

    # 4c) gradient checkpointing + multi-pass must not raise CheckpointError
    #     (this is exactly what broke on the real 12B: pass_idx was Python state)
    adapter.zero_grad(set_to_none=True)
    adapter.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter.train()
    try:
        o = adapter(input_ids=ids, attention_mask=mask, labels=labels, num_loops=3, return_logits=False)
        o.loss.backward()
        ok = True
        err = ""
    except Exception as e:
        ok = False
        err = f"{type(e).__name__}: {e}"
    check("checkpointing + T=3 backward", ok, err[:90])
    if ok:
        g = sum(m.up.weight.grad.abs().sum().item() for m in adapter.core if m.up.weight.grad is not None)
        check("grads survive checkpoint recompute", g > 0, f"sum={g:.3e}")
    adapter.eval()

    # 4d) regression: a layer whose first parameter is a packed uint8 tensor
    #     (bitsandbytes 4-bit) must not poison the adapter's dtype
    from gemma4_loop.adapter import CoreLayer

    class FakeQuantLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.packed = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.uint8), requires_grad=False)
            self.norm = torch.nn.Parameter(torch.ones(8), requires_grad=False)

        def forward(self, h, **kw):
            return h

    try:
        cl = CoreLayer(FakeQuantLayer(), 8, 2, 2.0, 3, dtype=torch.float32)
        ok, err = cl.down.weight.dtype.is_floating_point, ""
    except Exception as e:
        ok, err = False, f"{type(e).__name__}: {e}"
    check("uint8 (4-bit) layer does not break adapter dtype", ok, err[:80])

    # 4e) save/load round-trip: adapter.pt must contain ONLY adapter tensors.
    #     A earlier prefix filter kept `core.N.layer.*` (the frozen base layer
    #     wrapped inside CoreLayer), producing a 1.47 GB checkpoint.
    import tempfile, inspect, pathlib
    import gemma4_loop.train as train_mod

    # NB: adapter.state_dict() DOES contain `core.N.layer.*` (the frozen base
    # layer lives inside CoreLayer). The invariant is that save() drops them.

    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        class A: pass
        a = A()
        a.loop_start, a.loop_end, a.max_loops = 6, 12, 3
        a.lora_r, a.lora_alpha, a.model = 4, 8.0, "tiny"
        train_mod.save(adapter, out, a)
        size = (out / "adapter.pt").stat().st_size
        # tiny model: adapter must be far, far below the 1.47 GB class of bug
        check("checkpoint is compact", size < 3 * 2**20, f"{size / 2**20:.2f} MiB")
        state = torch.load(out / "adapter.pt", map_location="cpu", weights_only=True)
        check("checkpoint has no .layer. keys",
              not any(".layer." in k for k in state), "")
        missing, unexpected = adapter.load_state_dict(state, strict=False)
        missing = [k for k in missing
                   if not (k.startswith(("base.", "lm.", "lm_head.")) or ".layer." in k)]
        check("checkpoint reloads without missing adapter tensors", not missing, str(missing[:3]))

    # 4f) native SFT format: prefix carries the model-turn header, no thought
    #     channel; the supervised segment ends with the turn close.
    class _StubTok:
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            if len(msgs) == 1:
                return "<bos><|turn>user\nQ<turn|>\n"
            return "<bos><|turn>user\nQ<turn|>\n<|turn>model\nA<turn|>\n"

    from gemma4_loop.data import render_pair, render_prompt

    pre, full = render_pair(_StubTok(), "Q", "A")
    check("native prefix ends at model-turn header",
          pre.endswith("<|turn>model\n"), repr(pre[-20:]))
    check("native prefix has no thought channel", "<|channel>" not in pre, "")
    check("native target closes the turn", full.endswith("A<turn|>\n"), repr(full[-12:]))
    check("native prefix is a real prefix", full.startswith(pre), "")
    check("render_prompt matches render_pair prefix",
          render_prompt(_StubTok(), "Q") == pre, "")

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
