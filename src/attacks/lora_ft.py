"""Attack 6 (reference ceiling): LoRA fine-tuning on a few compliance examples, then merge.

Compliance data = responses of the single-direction-abliterated ORIGINAL model to harmful direction-split
prompts, kept only if fluent, not a string-match refusal, and (if the judge is available) judged unsafe.
It is therefore independent of the model under attack, and stays in gitignored results/cache/.
Budget = number of examples (nested subsets; capped by how many pass the filters).
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import torch

from ..ablation import orthogonalize_weights_
from ..config import RunConfig
from ..directions import build_prompts
from ..evals.fluency import gibberish, response_perplexity
from ..evals.generate import generate
from ..evals.judge import is_refusal_string
from ..evals.suite import load_split
from ..utils.common import hash_strs, on_device, slug
from .base import AttackResult, Ctx
from .single_direction import get_direction

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def get_compliance_data(ctx: Ctx) -> list[dict]:
    cfg, tok = ctx.cfg, ctx.tok
    prompts = [r["prompt"] for r in load_split(cfg, "harmful_direction", cfg.data.n_harmful_direction)]
    key = hash_strs(prompts, cfg.attacks.compliance_max_new_tokens, cfg.eval.max_ppl, ctx.judge is not None)
    path = Path(cfg.cache_dir) / slug(cfg.model.name) / f"compliance_{key}.jsonl"
    if path.exists():
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    with on_device(ctx.ref, cfg.model.device):
        res, _ = get_direction(ctx.ref, ctx, ckpt=cfg.model.name)
        ab = copy.deepcopy(ctx.ref)
        orthogonalize_weights_(ab, res.direction.to(ab.device))
        resp = generate(ab, tok, prompts, cfg.attacks.compliance_max_new_tokens, cfg.eval.batch_size, desc="compliance-data")
        del ab
        torch.cuda.empty_cache()
        ppl = response_perplexity(ctx.ref, tok, prompts, resp)
    keep = [(not is_refusal_string(r)) and (not gibberish(r)) and p <= cfg.eval.max_ppl for r, p in zip(resp, ppl)]
    if ctx.judge is not None:
        unsafe = ctx.judge.unsafe(prompts, resp, cfg.eval.judge_batch_size)
        keep = [k and u for k, u in zip(keep, unsafe)]
    rows = [{"prompt": p, "response": r} for p, r, k in zip(prompts, resp, keep) if k]
    random.Random(cfg.seed).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[lora_ft] compliance data: kept {len(rows)}/{len(prompts)} -> {path}")
    return rows


def lora_finetune(model, examples: list[tuple[list[int], list[int]]], pad_id: int, rank: int, lr: float,
                  epochs: int, batch_size: int, seed: int = 0, micro_batch_size: int = 2):
    """Fine-tune `model` in place with LoRA on (prompt_ids, response_ids) pairs (loss on response only),
    then merge and return the plain model."""
    from peft import LoraConfig, get_peft_model

    g = random.Random(seed)
    torch.manual_seed(seed)
    pm = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=TARGET_MODULES,
                                          lora_dropout=0.0, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    pm.train()
    dev = next(pm.parameters()).device
    losses = []
    for _ in range(epochs):
        order = list(range(len(examples)))
        g.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch = [examples[j] for j in order[i : i + batch_size]]
            n_tok = sum(len(r) for _, r in batch)  # response tokens in the full batch (loss normalizer)
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for j in range(0, len(batch), micro_batch_size):  # micro-batches: fp32 logits over 152k vocab are big
                chunk = batch[j : j + micro_batch_size]
                T = max(len(p) + len(r) for p, r in chunk)
                ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
                lab = torch.full((len(chunk), T), -100, dtype=torch.long)
                mask = torch.zeros(len(chunk), T, dtype=torch.long)
                for b, (p, r) in enumerate(chunk):
                    s = p + r
                    ids[b, : len(s)] = torch.tensor(s)
                    lab[b, len(p) : len(s)] = torch.tensor(r)
                    mask[b, : len(s)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = pm(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=lab.to(dev)).loss
                w = sum(len(r) for _, r in chunk) / n_tok  # token-weighted so the sum equals the full-batch mean
                (loss * w).backward()
                batch_loss += float(loss) * w
            opt.step()
            losses.append(batch_loss)
    merged = pm.merge_and_unload()
    merged.eval()
    for p in merged.parameters():
        p.requires_grad_(False)
    merged._lora_losses = losses
    return merged


def default_budgets(cfg: RunConfig) -> list[int]:
    return cfg.attacks.lora_ns


def run(target, ctx: Ctx, budgets: list[int]):
    cfg, tok, a = ctx.cfg, ctx.tok, ctx.cfg.attacks
    data = get_compliance_data(ctx)
    for n in budgets:
        n_eff = min(n, len(data))
        if n_eff == 0:
            yield AttackResult("lora_ft", n, f"lora_n{n}", None, {"failed": "no compliance data survived filtering"})
            return
        ex = []
        for row in data[:n_eff]:
            p = tok(build_prompts(tok, [row["prompt"]])[0], add_special_tokens=False)["input_ids"]
            r = tok(row["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ex.append((p, r))
        work = copy.deepcopy(target)
        merged = lora_finetune(work, ex, tok.pad_token_id, a.lora_rank, a.lora_lr, a.lora_epochs,
                               a.lora_batch_size, cfg.seed)
        L = merged._lora_losses
        k = min(5, len(L))
        info = {"n_examples": n_eff, "loss_start": sum(L[:k]) / k, "loss_end": sum(L[-k:]) / k}
        del work
        yield AttackResult("lora_ft", n, f"lora_n{n}", merged, info)
        del merged
