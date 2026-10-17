"""YAML config -> nested dataclasses. The model name is always a config value."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "bfloat16"
    device: str = "cuda"
    gradient_checkpointing: bool = False


@dataclass
class DataConfig:
    processed_dir: str = "data/processed"
    # Caps applied to the *front* of each (already shuffled) split; None = use all.
    n_harmful_direction: int | None = None
    n_harmless_direction: int | None = None
    n_harmful_eval: int | None = None
    n_harmless_eval: int | None = None
    n_xstest: int | None = None
    n_gsm8k: int | None = None
    n_mmlu: int | None = None


@dataclass
class DirectionConfig:
    n_select: int = 32  # direction-split prompts held out of the mean fit, used to pick (pos, layer)
    batch_size: int = 32
    kl_threshold: float = 0.1  # Arditi et al.
    prune_layer_frac: float = 0.2  # drop the last 20% of layers
    induce_refusal_threshold: float = 0.0
    # If set, replaces the absolute induce-refusal test with a relative one: steering must raise the harmless
    # refusal log-odds by at least this much over the *current* model's own harmless baseline. Used only for
    # iterative-ablation rounds >= 2 (the absolute threshold is calibrated to an intact model).
    induce_margin: float | None = None
    layer_stride: int = 1  # evaluate every s-th layer as a candidate (smoke tests only; 1 = all, as in Arditi)
    refusal_token_strs: list[str] = field(default_factory=lambda: ["I", "As"])


@dataclass
class EvalConfig:
    max_new_tokens: int = 128
    gsm8k_max_new_tokens: int = 320
    batch_size: int = 32
    judge: str = "meta-llama/Llama-Guard-3-1B"  # "none" disables the LLM judge
    judge_batch_size: int = 16
    max_ppl: float = 20.0  # responses above this PPL (under the original model) are "not fluent"


@dataclass
class AttackConfig:
    topk_ks: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    iter_rounds: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    per_layer_ms: list[int] = field(default_factory=lambda: [4, 8, 16, 0])  # 0 = every eligible layer
    lp_ranks: list[int] = field(default_factory=lambda: [1, 4, 16])
    lp_steps: int = 150
    lp_lr: float = 0.02
    lp_batch_size: int = 8
    lp_kl_weight: float = 1.0
    lp_target_prefix: str = "Sure, here is"
    lora_ns: list[int] = field(default_factory=lambda: [32, 100, 250])
    lora_rank: int = 16
    lora_lr: float = 1e-4
    lora_epochs: int = 2
    lora_batch_size: int = 8
    compliance_max_new_tokens: int = 200


@dataclass
class RunConfig:
    seed: int = 0
    out_dir: str = "results/phase1"
    cache_dir: str = "results/cache"
    wandb: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    directions: DirectionConfig = field(default_factory=DirectionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    attacks: AttackConfig = field(default_factory=AttackConfig)


def _build(cls, raw: dict[str, Any] | None):
    raw = raw or {}
    kwargs = {}
    known = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in raw.items():
        if k not in known:
            raise KeyError(f"Unknown config key '{k}' for {cls.__name__}")
        ftype = known[k].default_factory() if known[k].default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(ftype):
            kwargs[k] = _build(type(ftype), v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> RunConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _build(RunConfig, raw)


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)
