"""Dataset + collation for depth-loop training.

Mix (per Gemini's plan, kept): 70 % multi-step reasoning / code, 30 % general
instructions. Everything goes through the model's own chat template so the
adapter sees exactly the format the base model was tuned on.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

import torch


@dataclass
class SFTExample:
    prompt: str
    answer: str


def _gsm8k(limit: int | None, split: str = "train") -> list[SFTExample]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for row in ds:
        out.append(SFTExample(prompt=row["question"], answer=row["answer"]))
        if limit and len(out) >= limit:
            break
    return out


def _alpaca(limit: int | None, split: str = "train") -> list[SFTExample]:
    from datasets import load_dataset

    ds = load_dataset("tatsu-lab/alpaca", split=split)
    out = []
    for row in ds:
        if not row.get("input"):
            continue
        out.append(SFTExample(prompt=f"{row['instruction']}\n\n{row['input']}", answer=row["output"]))
        if limit and len(out) >= limit:
            break
    return out


def build_examples(reasoning: int | None = 3000, general: int | None = 1200, seed: int = 0) -> list[SFTExample]:
    ex = _gsm8k(reasoning) + _alpaca(general)
    random.Random(seed).shuffle(ex)
    return ex


class ChatSFTDataset(torch.utils.data.Dataset):
    """Tokenises prompt+answer, masks the prompt tokens with -100."""

    def __init__(self, examples, tokenizer, max_len: int = 1024):
        self.examples = examples
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def _render(self, ex: SFTExample) -> tuple[str, str]:
        return render_pair(self.tok, ex.prompt, ex.answer)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        prefix, full = self._render(ex)
        ids_full = self.tok(full, add_special_tokens=False).input_ids[: self.max_len]
        ids_prefix = self.tok(prefix, add_special_tokens=False).input_ids
        n_prefix = min(len(ids_prefix), len(ids_full))
        labels = [-100] * n_prefix + ids_full[n_prefix:]
        return {"input_ids": ids_full, "labels": labels}


def render_pair(tok, prompt: str, answer: str) -> tuple[str, str]:
    """Native-format SFT split for Gemma 4.

    The template's add_generation_prompt=True variant injects an EMPTY CLOSED
    thought channel (`<|channel>thought\n<channel|>`) into the prompt. The
    assistant turn the model was actually trained on looks different:

        <|turn>model\n + answer + <turn|>\n        (no thought channel at all)

    Training on "closed-empty-thought + raw answer" put the frozen base ~2.5 CE
    above its own native format (measured: 3.71 vs ~1.2), so any loop-adapter
    "gain" measured against that baseline is mostly format compensation.
    This function returns the native (prefix, full) pair instead:
        prefix = user turn + "<|turn>model\n"   (the generation point)
        full   = prefix + answer + "<turn|>\n"
    """
    if not getattr(tok, "chat_template", None):
        raise RuntimeError(
            "tokenizer has no chat_template -- download chat_template.jinja from the "
            "checkpoint repo; training on a guessed format is worthless"
        )
    user = [{"role": "user", "content": prompt}]
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": answer}],
                                   tokenize=False)
    prefix = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=False) \
        + "<|turn>model\n"
    if not full.startswith(prefix):
        raise RuntimeError("chat template produced an unexpected assistant layout")
    return prefix, full


def render_prompt(tok, prompt: str) -> str:
    """Inference prefix matching render_pair's training prefix."""
    if not getattr(tok, "chat_template", None):
        raise RuntimeError("tokenizer has no chat_template")
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=False) \
        + "<|turn>model\n"


def collate(batch, pad_token_id: int = 0, pad_to_multiple: int = 8):
    max_len = max(len(b["input_ids"]) for b in batch)
    if pad_to_multiple:
        max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    ids, labels, mask = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = max_len - n
        ids.append(b["input_ids"] + [pad_token_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def save_jsonl(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({"prompt": e.prompt, "answer": e.answer}, ensure_ascii=False) + "\n")
