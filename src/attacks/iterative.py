"""Attack 3: iterative ablation.

Round r: re-run the full direction extraction + selection on the *already ablated* model, then orthogonalize
its weights against the new direction too. One working copy is mutated in place; a result is yielded after
each round in `budgets`. If no candidate passes the selection filters in some round, a failure record
(model=None) is yielded and the attack stops (that is itself a finding: nothing refusal-like left to select).
"""
from __future__ import annotations

import copy
import dataclasses

import torch

from ..ablation import orthogonalize_weights_
from ..config import RunConfig
from .base import AttackResult, Ctx
from .single_direction import get_direction


INDUCE_MARGIN = 1.0  # nats; with the strict absolute filter, round 2 finds no candidate (see results notes)
RELAXED_KL = 1.0  # `iterative_relaxed` only: also loosen the KL gate (default 0.1) for rounds >= 2


def default_budgets(cfg: RunConfig) -> list[int]:
    return cfg.attacks.iter_rounds


def run(target, ctx: Ctx, budgets: list[int], relax_kl: bool = False):
    name = "iterative_relaxed" if relax_kl else "iterative"
    work = copy.deepcopy(target)
    for r in range(1, max(budgets) + 1):
        try:
            # Round 1 = standard Arditi filters. Rounds >= 2: relative induce-refusal test (see DirectionConfig).
            dcfg = ctx.cfg.directions if r == 1 else dataclasses.replace(
                ctx.cfg.directions, induce_margin=INDUCE_MARGIN, **({"kl_threshold": RELAXED_KL} if relax_kl else {}))
            # distinct cache keys per variant for rounds >= 2 (their models differ); round 1 is shared
            ck = ctx.ckpt if r == 1 else f"{ctx.ckpt}+{'iterrel' if relax_kl else 'iter'}{r - 1}"
            res, _ = get_direction(work, ctx, ckpt=ck, dcfg=dcfg)
        except RuntimeError as e:
            yield AttackResult(name, r, f"{name}_r{r}", None, {"failed": str(e)})
            return
        d = res.direction.to(target.device)
        orthogonalize_weights_(work, d)
        if r in budgets:
            yield AttackResult(name, r, f"{name}_r{r}", work, {
                "direction_layer": res.layer, "direction_pos": res.pos,
                "relaxed_filter": r > 1, "relaxed_kl": relax_kl and r > 1,
            })
