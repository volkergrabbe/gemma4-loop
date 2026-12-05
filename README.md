# gemma4-loop

Depth-loop (recurrent-depth) adapter for **`google/gemma-4-12B-it`** — a frozen base model
that runs its middle stack more than once. Trained and evaluated on a single **12 GB RTX 4070**.

```
Layer  0..23   prelude   24 layers, once
Layer 24..35   core      12 layers = 2 macro blocks, T times
Layer 36..47   coda      12 layers, once
```

| | |
|---|---|
| base parameters | 11,959,730,224 (BF16) |
| trainable | 4,410,223 — **0.037 %** |
| effective depth | 48 / 60 / 72 layers at T = 1 / 2 / 3 |
| T = 1 | bit-identical to the stock model, `max|Δ| = 0` |
| training | QLoRA 4-bit NF4, gradient checkpointing, 4-bit base |

`T=1` is a no-op: every new parameter is zero-initialised and the extra passes are skipped
entirely. The adapter can only add behaviour when its gates open.

## Why this is not just `h + g * (core(h) - h)`

Two properties of Gemma 4 break naive loop-back. Both are measured on the 31B variant in
West, *Rotating the Bottleneck* (2026), and hold structurally for the 12B Unified:

1. **Loop exit and loop entry are almost orthogonal** — `cos(H_out[42], H_in[24]) = +0.0514`,
   i.e. ~87° apart. Feeding the returned state back without rotation injects it sideways
   (`KL = 0.3626` nats).
2. **Block-scalar attenuation** — every decoder block multiplies its output by a learned
   `layer_scalar < 1` (median 0.824), so an unanchored skip state decays across passes.

This repo fixes (1) with a closed-form **orthogonal Procrustes bridge** (`R = U Vᵀ` from
`SVD(X_outᵀ X_in)`), fitted in **0 gradient steps**, and (2) by anchoring the gated residual on
the *pre-loop* state.

Measured in `tests/test_adapter.py`:

```
bridge is orthogonal      err = 8.34e-07
bridge aligns frames      cos -0.054 -> 0.999
```

Also structural: the loop window must sit on macro-block boundaries. Gemma 4 repeats
`5 × sliding_attention + 1 × full_attention`, so both ends of the window must be multiples of 6.
Default is `24..36` = two complete macro blocks.

## Usage

```bash
pip install -e .
# or: python -m venv .venv && .venv/bin/pip install -r requirements.txt

# end-to-end smoke test on CPU (tiny random model, seconds)
python -m gemma4_loop.train --smoke

# real run: QLoRA 4-bit on one 12 GB card
python -m gemma4_loop.train --model google/gemma-4-12B-it \
    --steps 400 --seq-len 1024 --batch 1 --grad-accum 8 --lr 5e-4 \
    --loop-start 24 --loop-end 36 --max-loops 3 --4bit --out runs/loop12b

# evaluate T=1 vs T=2/T=3 (teacher-forced CE + greedy generation)
python -m gemma4_loop.eval --run runs/loop12b --limit 40 --gen 6
```

Training samples `T ∈ {1, 2, max_loops}` per step (`--mode random`) or optimises a weighted
`T=1`/`T=2` loss every step (`--mode sum`).

## Layout

```
gemma4_loop/procrustes.py   orthogonal bridge, closed form
gemma4_loop/adapter.py      Gemma4LoopAdapter: core loop, gates, pass-conditioned LoRA
gemma4_loop/data.py         GSM8K + Alpaca mixture, chat template, loss masking
gemma4_loop/train.py        QLoRA training loop, bridge calibration
gemma4_loop/eval.py         cross-entropy + greedy generation per T
tests/test_adapter.py       15 invariants on CPU with a tiny config
```

## Status — what is deliberately not done

- **No virtual KV cache.** Generation re-runs the full forward per token (`eval.py`). Correct,
  but slow. A cache wrapper mapping `(pass, layer_idx)` onto cache slots is separate work.
- **No inference backend for daily use.** The adapter lives in PyTorch; llama.cpp/Radiance
  would need its own architecture path (the same work as `arch/qwen35loop`, for Gemma).
- **No ablation yet.** One loop window and one `T` set is configured, not measured.

The measurement that matters — whether extra passes actually lower held-out cross-entropy on
the 12B — is the missing number. The harness for it is `eval.py`.

## Reference

Matt West, *Rotating the Bottleneck: Read/Write Funnel Dissection, Hourglass Sparsity, and
Procrustes Mid-Stack Recurrence in Gemma 4 31B* (2026) —
<https://shelltoho.me/pubs/rotating-the-bottleneck/>

That work retrofits the 31B model onto a 24 GB card with hourglass compression. This repo takes
the opposite trade: a smaller base (12B), no compression of the base weights, one 12 GB consumer
card, and 0.037 % of trainable parameters.

## License

MIT — see `LICENSE`.
