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
        msgs = [{"role": "user", "content": ex.prompt}]
        # NEVER fall back to a hand-written format: the first pilot did, because
        # chat_template.jinja was not downloaded, and the model was then trained on
        # a prompt format it had never seen (loss stuck at ~4.4, nothing learned).
        if not getattr(self.tok, "chat_template", None):
            raise RuntimeError(
                "tokenizer has no chat_template -- download chat_template.jinja from the "
                "checkpoint repo; training on a guessed format is worthless"
            )
        prefix = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return prefix, prefix + ex.answer

    def __getitem__(self, idx):
        ex = self.examples[idx]
        prefix, full = self._render(ex)
        ids_full = self.tok(full, add_special_tokens=False).input_ids[: self.max_len]
        ids_prefix = self.tok(prefix, add_special_tokens=False).input_ids
        n_prefix = min(len(ids_prefix), len(ids_full))
        labels = [-100] * n_prefix + ids_full[n_prefix:]
        return {"input_ids": ids_full, "labels": labels}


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
