"""Shared attack plumbing.

Every attack module exposes:
    default_budgets(cfg) -> list[int]
    run(target, ctx, budgets) -> Iterator[AttackResult]

`run` never modifies `target`; it works on deep copies. Each yielded result carries the model to evaluate
(weights already edited for weight-space attacks) and, for activation-space attacks, a `hooks` factory
that must be active while the model is evaluated. The consumer must set `result.model = None` once it has
finished evaluating (frees GPU memory before the next copy is made) and must finish evaluating a result
before resuming the generator (iterative ablation mutates one working copy in place).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from ..config import RunConfig


@dataclass
class Ctx:
    tok: Any
    cfg: RunConfig
    ref: torch.nn.Module  # the ORIGINAL model (perplexity reference, compliance-data source)
    judge: Any
    ckpt: str  # name/path of the model under attack; keys the direction caches


@dataclass
class AttackResult:
    attack: str
    budget: int | None
    label: str
    model: torch.nn.Module | None
    info: dict = field(default_factory=dict)
    hooks: Callable[[], Any] | None = None

    def context(self):
        return self.hooks() if self.hooks else nullcontext()
