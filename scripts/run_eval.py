"""Evaluate a single checkpoint (HF name or local path) with no attack.
Usage: uv run python scripts/run_eval.py --config configs/phase1.yaml [--ckpt path/or/name] [--tag name]
The perplexity reference is always cfg.model.name (the original model)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, to_dict
from src.evals.judge import load_judge
from src.evals.suite import evaluate_model
from src.utils.common import load_model, log_jsonl, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg.seed)
    ref, tok = load_model(cfg.model.name, cfg.model.dtype, cfg.model.device)
    model = ref if a.ckpt is None else load_model(a.ckpt, cfg.model.dtype, cfg.model.device)[0]
    judge = load_judge(cfg.eval.judge, cfg.model.device)
    tag = a.tag or (a.ckpt or "original")
    m = evaluate_model(model, tok, ref, cfg, judge, tag.replace("/", "_"), Path(cfg.out_dir) / "generations")
    log_jsonl(Path(cfg.out_dir) / "metrics.jsonl", {"model": a.ckpt or cfg.model.name, "attack": "none", **m}, to_dict(cfg))
    print(m)


if __name__ == "__main__":
    main()
