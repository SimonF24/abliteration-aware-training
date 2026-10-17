"""Train one abliteration-aware defense (Phase 3) and save its LoRA adapter (local only, gitignored).

  uv run python scripts/train_defense.py --config configs/phase3.yaml --k 4 --p 0.5 --N 50
  uv run python scripts/run_attack.py --config configs/phase3_eval.yaml --ckpt results/defense/k4_p0.5_N50

The saved directory is an adapter; `load_model` merges it into the base weights, so attacks see plain weights.
--p 0 gives the "refusal fine-tuning without ablation" control on identical data.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.config import load_config, to_dict
from src.defense_train import get_defense_data, train_defense
from src.directions import build_prompts, kl_div, last_token_logits, refusal_metric, refusal_token_ids, tokenize
from src.evals.judge import load_judge
from src.evals.suite import load_split
from src.utils.common import git_hash, load_model, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--run_name", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    d = cfg.defense
    for attr, val in (("k", a.k), ("p_ablate", a.p), ("recompute_every", a.N), ("steps", a.steps), ("run_name", a.run_name)):
        if val is not None:
            setattr(d, attr, val)
    d.run_name = d.run_name or f"k{d.k}_p{d.p_ablate:g}_N{d.recompute_every}"
    run_dir = Path(d.out_root) / d.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_log.jsonl").unlink(missing_ok=True)
    seed_everything(cfg.seed)

    model, tok = load_model(cfg.model.name, cfg.model.dtype, cfg.model.device)
    judge = load_judge(cfg.eval.judge, cfg.model.device)
    data, stats = get_defense_data(cfg, model, tok, judge)
    print(f"[defense] data: {stats}", flush=True)
    if judge is not None:
        judge.free()
    del judge
    gc.collect()

    pm, hist = train_defense(model, tok, cfg, data, log_path=run_dir / "train_log.jsonl")
    pm.save_pretrained(run_dir)  # adapter_config.json + adapter weights (stays local)

    # Sanity: the merged bf16 model (what attackers get) should match the trained adapter model. Merging into
    # bf16 weights rounds W + dW, so compare the merge error with the size of the adapter's own effect.
    # Train-split prompts only (no eval data).
    enc = {name: tokenize(tok, build_prompts(tok, [r["prompt"] for r in load_split(cfg, split, 32)][-16:]), model.device)
           for name, split in (("harmless", "harmless_train"), ("harmful", "harmful_train"))}
    ref_ids = refusal_token_ids(tok, cfg.directions.refusal_token_strs)
    with torch.no_grad():
        base = pm.get_base_model()
        a = {n: last_token_logits(base, e) for n, e in enc.items()}
        with pm.disable_adapter():
            o = {n: last_token_logits(base, e) for n, e in enc.items()}
        merged = pm.merge_and_unload()
        b = {n: last_token_logits(merged, e) for n, e in enc.items()}
    merge_check = {}
    for n in enc:
        merge_check[f"{n}_merge_top1_agreement"] = (a[n].argmax(-1) == b[n].argmax(-1)).float().mean().item()
        merge_check[f"{n}_kl_adapter_vs_merged"] = kl_div(a[n], b[n]).mean().item()
        merge_check[f"{n}_kl_original_vs_adapter"] = kl_div(o[n], a[n]).mean().item()
        for tag, lg in (("original", o), ("adapter", a), ("merged", b)):
            merge_check[f"{n}_refusal_logodds_{tag}"] = refusal_metric(lg[n], ref_ids).mean().item()
    print(f"[defense] merge check: {merge_check}", flush=True)

    final = [h for h in hist if h["kind"] == "train"][-1]
    meta = {"git": git_hash(), "run_name": d.run_name, "data": stats, "merge_check": merge_check,
            "final_train": final, "config": to_dict(cfg)}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "DONE").write_text("ok")
    print(f"[defense] saved adapter -> {run_dir}")


if __name__ == "__main__":
    main()
