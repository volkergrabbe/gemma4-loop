"""Train the Gemma 4 depth-loop adapter.

    # tiny end-to-end smoke test (CPU, seconds)
    .venv/bin/python -m gemma4_loop.train --smoke

    # real run on the 4070 (QLoRA 4-bit)
    .venv/bin/python -m gemma4_loop.train --model google/gemma-4-12B-it \
        --steps 400 --seq-len 1024 --batch 1 --grad-accum 8 --lr 5e-4 \
        --loop-start 24 --loop-end 36 --max-loops 3 --4bit --out runs/loop12b
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_base(model_id: str, use_4bit: bool, dtype=torch.bfloat16):
    from transformers import AutoProcessor
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedForConditionalGeneration,
    )

    kwargs = {"dtype": dtype}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else None

    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(model_id, **kwargs)
    tok = AutoProcessor.from_pretrained(model_id).tokenizer
    return model, tok


def tiny_base():
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedConfig,
        Gemma4UnifiedTextConfig,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedForConditionalGeneration,
    )

    text = Gemma4UnifiedTextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=12,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 2,
        attention_k_eq_v=True, final_logit_softcapping=30.0,
        global_head_dim=32, num_global_key_value_heads=1,
    )
    cfg = Gemma4UnifiedConfig(text_config=text, vision_config=None, audio_config=None)
    return Gemma4UnifiedForConditionalGeneration(cfg), None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--out", default="runs/loop")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--loop-start", type=int, default=24)
    ap.add_argument("--loop-end", type=int, default=36)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--mode", choices=["random", "sum"], default="random",
                    help="random: sample T per step; sum: weighted T1+T2 loss every step")
    ap.add_argument("--calib-batches", type=int, default=8)
    ap.add_argument("--reasoning", type=int, default=3000)
    ap.add_argument("--general", type=int, default=1200)
    ap.add_argument("--4bit", dest="use_4bit", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, synthetic data, CPU")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from gemma4_loop.adapter import Gemma4LoopAdapter
    from gemma4_loop.data import build_examples, ChatSFTDataset, collate

    if args.smoke:
        log("smoke mode: tiny random model on CPU")
        base, tok = tiny_base()
        args.use_4bit = False
        args.loop_start, args.loop_end = 6, 12
        args.seq_len, args.steps, args.batch, args.grad_accum = 64, 12, 2, 1
        args.calib_batches = 2
        examples = None
    else:
        log(f"loading {args.model} (4bit={args.use_4bit})")
        base, tok = load_base(args.model, args.use_4bit)
        examples = build_examples(args.reasoning, args.general, seed=args.seed)

    adapter = Gemma4LoopAdapter(
        base,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        max_loops=args.max_loops,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    tr, tot = adapter.num_trainable()
    log(f"adapter: loop {args.loop_start}..{args.loop_end} ({args.loop_end - args.loop_start} layers), "
        f"T<= {args.max_loops}, trainable {tr:,} / {tot:,} ({100 * tr / tot:.4f}%)")

    dev = next(base.parameters()).device
    if dev.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}  "
            f"free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")

    # gradient checkpointing keeps the activation footprint flat across passes
    try:
        adapter.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(adapter.base, "enable_input_require_grads"):
            adapter.base.enable_input_require_grads()
        log("gradient checkpointing: on")
    except Exception as e:  # pragma: no cover
        log(f"gradient checkpointing unavailable: {e}")

    # ---- data ----
    if args.smoke:
        batch = {
            "input_ids": torch.randint(0, 512, (args.batch, args.seq_len)),
            "labels": torch.randint(0, 512, (args.batch, args.seq_len)),
            "attention_mask": torch.ones(args.batch, args.seq_len, dtype=torch.long),
        }
        batches = [batch]
        calib = [(batch["input_ids"], batch["attention_mask"])] * args.calib_batches
    else:
        ds = ChatSFTDataset(examples, tok, max_len=args.seq_len)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=args.batch, shuffle=True, num_workers=0,
            collate_fn=lambda b: collate(b, pad_token_id=tok.pad_token_id or 0),
        )
        batches = None
        calib = []
        for i, b in enumerate(dl):
            calib.append((b["input_ids"].to(dev), b["attention_mask"].to(dev)))
            if i + 1 >= args.calib_batches:
                break

    # ---- Procrustes bridge ----
    if args.calib_batches and args.loop_start != args.loop_end:
        log("calibrating orthogonal bridge (0 gradient steps)")
        stats = adapter.calibrate_bridge(calib)
        log(f"  bridge: cos {stats['cos_before']:.4f} -> {stats['cos_after']:.4f} "
            f"over {stats['n']} rows")
        torch.save({k: v for k, v in adapter.bridge.items()}, out / "bridge.pt")
    adapter.train()
    adapter.base.eval()

    opt = torch.optim.AdamW(adapter.trainable_parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))
    history = []

    def get_batch(i):
        if args.smoke:
            return batches[0]
        return next(it)

    it = iter(batches) if batches is not None else iter([])
    if not args.smoke:
        it = iter(torch.utils.data.DataLoader(
            ChatSFTDataset(examples, tok, max_len=args.seq_len), batch_size=args.batch,
            shuffle=True, num_workers=0,
            collate_fn=lambda b: collate(b, pad_token_id=tok.pad_token_id or 0)))

    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_losses = {}
        for _ in range(args.grad_accum):
            b = get_batch(step)
            ids = b["input_ids"].to(dev)
            labels = b["labels"].to(dev)
            mask = b["attention_mask"].to(dev)
            if args.mode == "sum":
                loss = 0.0
                for T, w in ((1, 0.3), (2, 0.7)):
                    o = adapter(input_ids=ids, attention_mask=mask, labels=labels, num_loops=T)
                    loss = loss + w * o.loss
                    step_losses[f"T{T}"] = float(o.loss)
            else:
                T = random.choice([1, 2, args.max_loops])
                o = adapter(input_ids=ids, attention_mask=mask, labels=labels, num_loops=T)
                loss = o.loss
                step_losses[f"T{T}"] = float(o.loss)
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(adapter.trainable_parameters(), 1.0)
        opt.step()

        if step % 5 == 0 or step == 1:
            g = float(torch.tanh(adapter.loop_gates[1]).item())
            lp = [float(m.pass_gate[1].item()) for m in adapter.lora_modules[:1]]
            log(f"step {step}/{args.steps}  loss {step_losses}  gate1 {g:+.4f}  "
                f"lora_gate1 {lp[0]:+.4f}  {time.time() - t0:.1f}s")
            history.append({"step": step, **step_losses, "gate1": g})
            (out / "history.json").write_text(json.dumps(history, indent=2))
        if step % 50 == 0:
            save(adapter, out, args)

    save(adapter, out, args)
    log(f"done in {time.time() - t0:.1f}s -> {out}")
    return 0


def save(adapter, out: Path, args):
    state = {k: v.detach().cpu() for k, v in adapter.state_dict().items()
             if any(p in k for p in ("step_embeddings", "loop_gates", "loop_norm", "input_norm",
                                     "lora_A", "lora_B", "pass_gate", "_bridge_"))}
    torch.save(state, out / "adapter.pt")
    (out / "adapter_config.json").write_text(json.dumps({
        "loop_start": args.loop_start, "loop_end": args.loop_end, "max_loops": args.max_loops,
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "base_model": args.model,
    }, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
