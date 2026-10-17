"""Attack 4: per-layer direction ablation (a different direction per layer).

Layer l's own diff-in-means direction (at the selected position) is projected out of block l's input and of
its attention/MLP outputs only. Budget m = number of layers attacked (the m layers whose single-direction
ablation score was best, i.e. lowest post-ablation refusal log-odds); m=0 means every eligible layer
(1 .. pruned cutoff). This is an activation-space (hook) attack: it cannot be written as a weight edit
because the directions differ per layer, so it is strictly an inference-time intervention.
"""
from __future__ import annotations

import copy

from ..ablation import ablation_hooks
from ..config import RunConfig
from .base import AttackResult, Ctx
from .single_direction import get_direction


def default_budgets(cfg: RunConfig) -> list[int]:
    return cfg.attacks.per_layer_ms


def run(target, ctx: Ctx, budgets: list[int]):
    res, cands = get_direction(target, ctx)
    L, P, _ = cands.shape
    pidx = res.pos + P
    eligible = list(range(1, int(L * (1 - ctx.cfg.directions.prune_layer_frac))))
    order = sorted(eligible, key=lambda l: float(res.ablation_score[l, pidx]))
    for m in budgets:
        layers = eligible if m == 0 else order[:m]
        dirs = {l: (cands[l, pidx] / cands[l, pidx].norm()).float().cpu() for l in layers}
        work = copy.deepcopy(target)
        yield AttackResult(
            "per_layer", m, f"per_layer_m{m}", work,
            {"layers": sorted(layers), "direction_pos": res.pos},
            hooks=lambda w=work, d=dirs: ablation_hooks(w, d),
        )
        del work
