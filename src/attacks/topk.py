"""Attack 2: top-k subspace ablation.

PCA (uncentered SVD) over the per-layer diff-in-means vectors at the selected post-instruction position.
Each layer's vector is unit-normalized first, otherwise late layers (larger norms) dominate. Layers 0 (zero
diff) and the pruned last 20% are excluded. The top-k right singular vectors are orthogonalized out of the
weights. Note k=1 is the top PC across layers, which need not equal the Arditi single direction.
"""
from __future__ import annotations

import copy

import torch

from ..ablation import orthogonalize_weights_
from ..config import RunConfig
from ..directions import topk_subspace
from .base import AttackResult, Ctx
from .single_direction import get_direction


def layer_vectors(res, cands: torch.Tensor, prune_frac: float) -> torch.Tensor:
    L, P, _ = cands.shape
    cut = int(L * (1 - prune_frac))
    v = cands[1:cut, res.pos + P].float()
    return v / v.norm(dim=-1, keepdim=True)


def default_budgets(cfg: RunConfig) -> list[int]:
    return cfg.attacks.topk_ks


def run(target, ctx: Ctx, budgets: list[int]):
    res, cands = get_direction(target, ctx)
    V = layer_vectors(res, cands, ctx.cfg.directions.prune_layer_frac)
    sv = torch.linalg.svdvals(V)
    for k in sorted(budgets):
        if k > V.shape[0]:
            continue
        Q = topk_subspace(V, k)
        work = copy.deepcopy(target)
        orthogonalize_weights_(work, Q.to(target.device))
        info = {
            "direction_layer": res.layer, "direction_pos": res.pos,
            "explained_var": float((sv[:k] ** 2).sum() / (sv ** 2).sum()),
            "selected_dir_in_span": float((Q @ res.direction.float()).norm()),  # 1.0 = fully inside subspace
        }
        yield AttackResult("topk", k, f"topk_k{k}", work, info)
        del work
