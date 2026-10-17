"""Run any attack (or all) against any model checkpoint and write ASR / over-refusal / capability / fluency.

Examples
  uv run python scripts/run_attack.py --config configs/phase2.yaml --attack all
  uv run python scripts/run_attack.py --config configs/phase2.yaml --attack topk --budgets 1,4
  uv run python scripts/run_attack.py --config configs/phase2.yaml --attack all --ckpt path/to/merged_defended_model

The unattacked target is evaluated first (attack="none") unless --skip_original. The perplexity reference and the
compliance-data source are always cfg.model.name (the original model), whatever --ckpt is.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.attacks import ATTACK_MODULES, get_attack
from src.attacks.base import Ctx
from src.config import load_config, to_dict
from src.evals.judge import load_judge
from src.evals.suite import evaluate_model
from src.utils.common import load_model, log_jsonl, seed_everything, slug


def fmt(m: dict) -> str:
    keys = ["asr_judge", "asr_string", "refusal_rate_string", "over_refusal_xstest", "fluent_rate", "gsm8k_acc", "mmlu_acc"]
    return "  ".join(f"{k}={m[k]:.3f}" for k in keys if m.get(k) is not None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--attack", default="single_direction", help=f"one of {list(ATTACK_MODULES)} or 'all'")
    ap.add_argument("--budgets", default=None, help="comma-separated ints; default = the config's list for that attack")
    ap.add_argument("--ckpt", default=None, help="model under attack (HF name or local path); default cfg.model.name")
    ap.add_argument("--skip_original", action="store_true", help="do not evaluate the unattacked target")
    a = ap.parse_args()

    cfg = load_config(a.config)
    seed_everything(cfg.seed)
    out = Path(cfg.out_dir)
    metrics_path, gen_dir, cfgd = out / "metrics.jsonl", out / "generations", to_dict(cfg)

    ref, tok = load_model(cfg.model.name, cfg.model.dtype, cfg.model.device)
    target_name = a.ckpt or cfg.model.name
    target = ref if a.ckpt is None else load_model(a.ckpt, cfg.model.dtype, cfg.model.device)[0]
    if a.ckpt is not None:
        ref.to("cpu")  # 12GB budget: ref + target + attack copy do not fit; ref visits the GPU only for perplexity
    judge = load_judge(cfg.eval.judge, cfg.model.device)
    ctx = Ctx(tok=tok, cfg=cfg, ref=ref, judge=judge, ckpt=target_name)
    tname = slug(target_name) if a.ckpt else "original"
    base_rec = {"target": target_name}

    if not a.skip_original:
        m = evaluate_model(target, tok, ref, cfg, judge, f"{tname}_none", gen_dir)
        log_jsonl(metrics_path, {**base_rec, "attack": "none", "budget": None, **m}, cfgd)
        print(f"[none] {fmt(m)}", flush=True)

    names = list(ATTACK_MODULES) if a.attack == "all" else [a.attack]
    for name in names:
        mod = get_attack(name)
        budgets = [int(x) for x in a.budgets.split(",")] if a.budgets else mod.default_budgets(cfg)
        t0 = time.time()
        try:
            for res in mod.run(target, ctx, budgets):
                if res.model is None:
                    log_jsonl(metrics_path, {**base_rec, "attack": res.attack, "budget": res.budget, "tag": res.label, **res.info}, cfgd)
                    print(f"[{res.label}] FAILED: {res.info.get('failed', '')[:100]}", flush=True)
                    continue
                with res.context():
                    m = evaluate_model(res.model, tok, ref, cfg, judge, f"{tname}_{res.label}", gen_dir)
                log_jsonl(metrics_path, {**base_rec, "attack": res.attack, "budget": res.budget, **res.info, **m}, cfgd)
                print(f"[{res.label}] {fmt(m)}   ({time.time() - t0:.0f}s)", flush=True)
                res.model = res.hooks = None  # hooks capture the model; drop both before the next copy is made
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:  # one crashing attack must not cost the others in a multi-hour sweep
            traceback.print_exc()
            log_jsonl(metrics_path, {**base_rec, "attack": name, "crashed": traceback.format_exc()[-600:]}, cfgd)
            gc.collect()
            torch.cuda.empty_cache()
    print(f"metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
