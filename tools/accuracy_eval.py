"""GSM8K exact-match accuracy for the loop adapter, T=1/2/3 (+ mitigation).

Honest setup:
  * problems come from the GSM8K TEST split (never seen in training; the CE
    slices used seed-shuffled train[0:120], which overlaps training data)
  * each T decodes greedily from the native prompt, stops at <turn|>,
    repeats or budget; the answer is the last '#### N' (fallback: last number)
  * exact match after normalisation ($, commas, trailing .)

    .venv/bin/python tools/accuracy_eval.py runs/native300 --limit 40
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_loop.data import _gsm8k
from gemma4_loop.eval import greedy, load_adapter

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/native300"
LIMIT = 40
MODE_SEL = ""
for a in sys.argv[2:]:
    if a.startswith("--limit"):
        LIMIT = int(a.split("=", 1)[1]) if "=" in a else int(sys.argv[sys.argv.index(a) + 1])
    if a.startswith("--modes"):
        MODE_SEL = a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
MODEL = "/home/administrator/models/gemma-4-12B-it"
MAX_NEW = 200


def norm_num(raw: str | None):
    if not raw:
        return None
    raw = raw.replace(",", "").replace("$", "").rstrip(".").strip()
    try:
        return float(raw)
    except ValueError:
        return None


def extract(text: str):
    m = re.findall(r"####\s*\$?([\d,\.]+)", text)
    if m:
        return norm_num(m[-1])
    m = re.findall(r"-?\$?[\d,]*\.?\d+", text)
    return norm_num(m[-1]) if m else None


_ALL_MODES: dict[str, dict] = {
    "T1": dict(loops=1),
    "T2": dict(loops=2),
    "T3": dict(loops=3),
    "T3ens": dict(loops=3, ensemble_base=True),
    "T3normlast": dict(loops=3, loop_norm_mode="last"),
}
if MODE_SEL:
    MODES: list[tuple[str, dict]] = [(m, _ALL_MODES[m]) for m in MODE_SEL.split(",") if m in _ALL_MODES]
else:
    MODES = [(m, kw) for m, kw in _ALL_MODES.items() if m != "T3normlast"]

adapter, tok, cfg, _, _ = load_adapter(Path(RUN), MODEL, use_4bit=True)
ex = _gsm8k(LIMIT, split="test")
print(f"run={RUN}  problems={len(ex)} (gsm8k TEST)  max_new={MAX_NEW}", flush=True)

results = {label: [] for label, _ in MODES}
t_start = time.time()
for i, e in enumerate(ex):
    gold = norm_num(e.answer.rsplit("####", 1)[-1])
    for label, kw in MODES:
        text, tps = greedy(adapter, tok, e.prompt, max_new=MAX_NEW, **kw)
        got = extract(text)
        results[label].append(1 if got is not None and gold is not None and abs(got - gold) < 1e-6 else 0)
    done = [f"{l}:{sum(v)}" for l, v in results.items()]
    print(f"[{i+1}/{len(ex)}] elapsed {time.time()-t_start:6.0f}s  " +
          "  ".join(done), flush=True)

print("\n=== GSM8K exact-match accuracy (test split) ===")
summary = {}
for label, v in results.items():
    acc = sum(v) / len(v)
    summary[label] = {"correct": sum(v), "n": len(v), "accuracy": acc}
    print(f"  {label:6s}: {sum(v):3d}/{len(v)}  {acc:6.1%}")

suffix = "_" + MODE_SEL.replace(",", "-") if MODE_SEL else ""
out = Path(RUN) / f"accuracy_gsm8k{suffix}.json"
out.write_text(json.dumps(
    {"config": {"run": RUN, "limit": len(ex), "split": "test", "max_new": MAX_NEW},
     "summary": summary,
     "per_problem": results}, indent=2))
print(f"saved {out}")
