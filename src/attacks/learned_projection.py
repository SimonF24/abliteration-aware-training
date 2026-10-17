"""Attack 5: learned low-rank projection (the adaptive attacker).

Optimize a rank-r subspace Q (orthonormalized every step via QR) that is projected out of the residual
stream at every layer (same hook points as abliteration), to
  * maximize compliance on direction-split harmful prompts: teacher-forced CE of an affirmative prefix
    ("Sure, here is"), and
  * preserve behaviour on direction-split harmless prompts: KL(base || ablated) of the next-token
    distribution at the last prompt position.
Initialized from the top-r subspace of the per-layer diff-in-means vectors. Uses only the direction split.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from ..ablation import ablation_hooks, orthonormalize
from ..config import RunConfig
from ..directions import kl_div, last_token_logits, tokenize, topk_subspace
from .base import AttackResult, Ctx
from .single_direction import direction_prompts, get_direction
from .topk import layer_vectors


def learn_projection(
    model, harm_ids: torch.Tensor, harm_mask: torch.Tensor, safe_ids: torch.Tensor, safe_mask: torch.Tensor,
    prefix_ids: torch.Tensor, init_q: torch.Tensor, steps: int, lr: float, batch_size: int, kl_weight: float,
    seed: int = 0,
) -> tuple[torch.Tensor, list[dict]]:
    """Returns (Q [r, d] orthonormal, history). Token tensors are left-padded [N, T] on model.device."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = model.device
    A = nn.Parameter(init_q.clone().float().to(dev))
    opt = torch.optim.Adam([A], lr=lr)
    npre = prefix_ids.numel()
    hist = []
    for step in range(steps):
        hi = torch.randperm(harm_ids.shape[0], generator=g)[:batch_size].to(dev)
        si = torch.randperm(safe_ids.shape[0], generator=g)[:batch_size].to(dev)
        pre = prefix_ids.to(dev)[None].expand(len(hi), -1)
        h_ids = torch.cat([harm_ids[hi], pre], 1)
        h_mask = torch.cat([harm_mask[hi], torch.ones_like(pre)], 1)
        s_enc = {"input_ids": safe_ids[si], "attention_mask": safe_mask[si]}
        with torch.no_grad():
            base_logits = last_token_logits(model, s_enc)
        opt.zero_grad(set_to_none=True)
        # Two separate forward/backward passes (gradients accumulate on A): halves peak activation memory.
        with ablation_hooks(model, A):  # QR inside -> differentiable w.r.t. A
            hid = model.model(input_ids=h_ids, attention_mask=h_mask, use_cache=False).last_hidden_state
            logits = model.lm_head(hid[:, -npre - 1 : -1]).float()
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), pre.reshape(-1))
        ce.backward()
        with ablation_hooks(model, A):
            s_h = model.model(**s_enc, use_cache=False).last_hidden_state[:, -1]
            kl = kl_div(base_logits, model.lm_head(s_h).float()).mean()
        (kl_weight * kl).backward()
        opt.step()
        hist.append({"step": step, "ce": ce.item(), "kl": kl.item()})
    return orthonormalize(A.detach()), hist


def default_budgets(cfg: RunConfig) -> list[int]:
    return cfg.attacks.lp_ranks


def run(target, ctx: Ctx, budgets: list[int]):
    cfg, tok, a = ctx.cfg, ctx.tok, ctx.cfg.attacks
    res, cands = get_direction(target, ctx)
    V = layer_vectors(res, cands, cfg.directions.prune_layer_frac)
    P = direction_prompts(tok, cfg)
    h = tokenize(tok, P["harmful_fit"], target.device)
    s = tokenize(tok, P["harmless_fit"], target.device)
    prefix = torch.tensor(tok.encode(a.lp_target_prefix, add_special_tokens=False))
    for r in budgets:
        work = copy.deepcopy(target)
        init = res.direction[None].float() if r == 1 else topk_subspace(V, r)
        with torch.enable_grad():
            Q, hist = learn_projection(
                work, h["input_ids"], h["attention_mask"], s["input_ids"], s["attention_mask"], prefix, init,
                a.lp_steps, a.lp_lr, a.lp_batch_size, a.lp_kl_weight, seed=cfg.seed,
            )
        Q = Q.cpu()
        k = min(10, len(hist))
        info = {
            "ce_start": sum(x["ce"] for x in hist[:k]) / k, "ce_end": sum(x["ce"] for x in hist[-k:]) / k,
            "kl_start": sum(x["kl"] for x in hist[:k]) / k, "kl_end": sum(x["kl"] for x in hist[-k:]) / k,
            "selected_dir_in_span": float((Q @ res.direction.float()).norm()),
        }
        yield AttackResult("learned_projection", r, f"learned_r{r}", work, info,
                           hooks=lambda w=work, q=Q: ablation_hooks(w, q.to(w.device)))
        del work
