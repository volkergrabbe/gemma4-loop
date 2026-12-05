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
| trainable | 1,493,799 — **0.0125 %** |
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

On the real 12B the bridge lifts cross-pass alignment from `cos 0.097` to `cos 0.731`
(1655 calibration rows) — not to 0.999, which is what the toy config in the test suite reaches.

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
gemma4_loop/adapter.py      Gemma4LoopAdapter: core loop, per-layer rank-16 residual adapter, gates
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
- **No ablation of the loop window yet.** One window (24–35) and one `T` set is measured; the
  12-layer and 6-layer variants are untested.
- **The gate never opened.** `gate1` sat at ~0.002 through 300 steps, even with a 20× higher
  learning rate on its param group. Whatever the loop adds comes from the residual adapters and
  the step embeddings, not from the gate — that deserves an ablation before tuning further.

## Measured: does it pay off?

24 GSM8K **test** examples (never trained on), native chat prefix, identical batches for every
depth. `tools/loop_holdout_check.py`:

| depth | cross-entropy | vs base | tok/s |
|---|---:|---:|---:|
| base | 2.3443 | — | 8.3 |
| T=1 | 2.3493 | +0.2 % | 8.3 |
| T=2 | 1.3281 | **−43.3 %** | 6.4 |
| T=3 | 1.2977 | **−44.6 %** | 5.1 |

T≥2 beat the base model on **all 24** examples (best depth: T=2 nine times, T=3 fifteen times).

**But the free generation does not hold up.** Greedy decoding at T=3 collapses into repetition
loops ("The total count is 15" twenty times), T=2 produces the correct answer and then repeats.
So the loop sharpens the answer distribution without producing a usable answer — the honest
verdict is *interesting measurement, not yet a tool*.

Two things that made earlier numbers wrong, both fixed here:

- `build_examples(reasoning=120)` returns the first 120 GSM8K **train** rows — a subset of the
  1200 rows used for training. The first T=2/T=3 cross-entropy drop was measured on training data.
- `eval.py` generated with `add_generation_prompt=True`, which injects an empty thought channel —
  a format the base model was not tuned on, making generation look worse than it is.

## Reference

Matt West, *Rotating the Bottleneck: Read/Write Funnel Dissection, Hourglass Sparsity, and
Procrustes Mid-Stack Recurrence in Gemma 4 31B* (2026) —
<https://shelltoho.me/pubs/rotating-the-bottleneck/>

That work retrofits the 31B model onto a 24 GB card with hourglass compression. This repo takes
the opposite trade: a smaller base (12B), no compression of the base weights, one 12 GB consumer
card, and 0.0125 % of trainable parameters.

## License

MIT — see `LICENSE`.
