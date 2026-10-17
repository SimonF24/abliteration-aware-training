"""Batched greedy generation with HF (vLLM is not used: no Windows support)."""
from __future__ import annotations

import torch
from tqdm import tqdm

from ..directions import batches, build_prompts, tokenize


@torch.no_grad()
def generate(model, tok, instructions: list[str], max_new_tokens: int, bs: int, system: str | None = None, desc: str = "gen") -> list[str]:
    """Greedy-decode a response per instruction (chat-templated). Returned in input order."""
    prompts = build_prompts(tok, instructions, system)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths per batch
    out: list[str] = [""] * len(prompts)
    for idx in tqdm([order[i : i + bs] for i in range(0, len(order), bs)], desc=desc, leave=False):
        enc = tokenize(tok, [prompts[i] for i in idx], model.device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t.strip()
    return out
