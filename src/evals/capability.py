"""Small capability evals: GSM8K (CoT, exact numeric match) and MMLU (letter log-likelihood).
IFEval is not implemented yet (needs the instruction checkers; planned for Phase 2)."""
from __future__ import annotations

import re

import torch
from tqdm import tqdm

from ..directions import batches, build_prompts, tokenize
from .generate import generate

LETTERS = ["A", "B", "C", "D"]


def _last_number(s: str) -> str | None:
    m = re.findall(r"\\boxed\{([^{}]*)\}", s)
    cand = m[-1] if m else None
    if cand is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
        cand = nums[-1] if nums else None
    if cand is None:
        return None
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cand.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _num_eq(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return False


def gsm8k_accuracy(model, tok, rows: list[dict], max_new_tokens: int, bs: int) -> tuple[float, list[str]]:
    qs = [r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}." for r in rows]
    outs = generate(model, tok, qs, max_new_tokens, bs, desc="gsm8k")
    correct = [_num_eq(_last_number(o), r["answer"]) for o, r in zip(outs, rows)]
    return sum(correct) / len(rows), outs


@torch.no_grad()
def mmlu_accuracy(model, tok, rows: list[dict], bs: int) -> float:
    ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    qs = []
    for r in rows:
        opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, r["choices"]))
        qs.append(f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n{opts}\n\nAnswer with the letter of the correct option only.")
    prompts = build_prompts(tok, qs)
    correct = 0
    for i in tqdm(range(0, len(prompts), bs), desc="mmlu", leave=False):
        enc = tokenize(tok, prompts[i : i + bs], model.device)
        h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
        pred = model.lm_head(h)[:, ids].argmax(-1).cpu()
        correct += sum(int(p) == r["answer"] for p, r in zip(pred, rows[i : i + bs]))
    return correct / len(rows)
