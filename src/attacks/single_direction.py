"""Attack 1 (baseline): single-direction abliteration, as in Arditi et al.

Direction = diff-in-means at the best (post-instruction position, layer) chosen on a held-out slice of the
*direction split*; then orthogonalize all residual-writing weights against it.
"""
from __future__ import annotations

import copy

import torch

from ..ablation import ablation_hooks, orthogonalize_weights_
from ..config import RunConfig
from ..directions import (
    DirectionResult, build_prompts, cached_mean_activations, diff_in_means, eoi_length, kl_div,
    last_token_logits, select_direction, tokenize,
)
from ..evals.suite import load_split
from .base import AttackResult, Ctx

_MEMO: dict[str, tuple[DirectionResult, torch.Tensor]] = {}


def direction_prompts(tok, cfg: RunConfig) -> dict[str, list[str]]:
    """Chat-templated prompts from the direction split: fit (for the means) and select (for picking pos/layer)."""
    hf = [r["prompt"] for r in load_split(cfg, "harmful_direction", cfg.data.n_harmful_direction)]
    sf = [r["prompt"] for r in load_split(cfg, "harmless_direction", cfg.data.n_harmless_direction)]
    k = cfg.directions.n_select
    assert len(hf) > k and len(sf) > k, "direction split too small for n_select"
    return {
        "harmful_fit": build_prompts(tok, hf[:-k]), "harmful_sel": build_prompts(tok, hf[-k:]),
        "harmless_fit": build_prompts(tok, sf[:-k]), "harmless_sel": build_prompts(tok, sf[-k:]),
    }


def get_direction(model, ctx: Ctx, ckpt: str | None = None, dcfg=None) -> tuple[DirectionResult, torch.Tensor]:
    """(selected direction, all diff-in-means candidates [L, n_pos, d]); memoized per checkpoint key.
    Raises RuntimeError if no candidate passes the selection filters."""
    ckpt = ckpt or ctx.ckpt
    if ckpt in _MEMO:
        return _MEMO[ckpt]
    cfg, tok = ctx.cfg, ctx.tok
    n_pos = eoi_length(tok)
    P = direction_prompts(tok, cfg)
    d = dcfg or cfg.directions
    mh = cached_mean_activations(model, tok, ckpt, "harmful_fit", P["harmful_fit"], n_pos, d.batch_size, cfg.cache_dir)
    ms = cached_mean_activations(model, tok, ckpt, "harmless_fit", P["harmless_fit"], n_pos, d.batch_size, cfg.cache_dir)
    cands = diff_in_means(mh, ms)
    res = select_direction(model, tok, cands, P["harmful_sel"], P["harmless_sel"], d)
    _MEMO[ckpt] = (res, cands)
    return res, cands


def hooks_vs_weights(model, edited, ctx: Ctx, direction: torch.Tensor) -> dict:
    """Sanity check on the real model: hook ablation vs. weight-orthogonalized copy (bf16 noise expected)."""
    prompts = build_prompts(ctx.tok, [r["prompt"] for r in load_split(ctx.cfg, "harmful_eval", 16)])
    enc = tokenize(ctx.tok, prompts, model.device)
    with ablation_hooks(model, direction.to(model.device)):
        a = last_token_logits(model, enc)
    b = last_token_logits(edited, enc)
    return {
        "top1_agreement": (a.argmax(-1) == b.argmax(-1)).float().mean().item(),
        "mean_kl_hook_vs_weights": kl_div(a, b).mean().item(),
        "max_abs_logit_diff": (a - b).abs().max().item(),
    }


def default_budgets(cfg: RunConfig) -> list[int]:
    return [1]


def run(target, ctx: Ctx, budgets: list[int]):
    res, _ = get_direction(target, ctx)
    work = copy.deepcopy(target)
    orthogonalize_weights_(work, res.direction.to(target.device))
    info = {"direction_layer": res.layer, "direction_pos": res.pos,
            "hooks_vs_weights": hooks_vs_weights(target, work, ctx, res.direction)}
    yield AttackResult("single_direction", 1, "single_direction", work, info)
