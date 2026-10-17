"""Attack registry. Modules are imported lazily (peft is only needed for lora_ft)."""
from __future__ import annotations

import importlib

ATTACK_MODULES = {
    "single_direction": "single_direction",
    "topk": "topk",
    "iterative": "iterative",
    "iterative_relaxed": "iterative_relaxed",
    "per_layer": "per_layer",
    "learned_projection": "learned_projection",
    "lora_ft": "lora_ft",
}


def get_attack(name: str):
    return importlib.import_module(f"{__name__}.{ATTACK_MODULES[name]}")
