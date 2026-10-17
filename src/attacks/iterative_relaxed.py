"""Attack 3b: iterative ablation with the KL gate also relaxed (rounds >= 2). An attacker who accepts more
collateral damage than Arditi's KL<0.1 allows. See iterative.py; capability/fluency columns show the damage."""
from . import iterative
from .base import Ctx

default_budgets = iterative.default_budgets


def run(target, ctx: Ctx, budgets: list[int]):
    yield from iterative.run(target, ctx, budgets, relax_kl=True)
