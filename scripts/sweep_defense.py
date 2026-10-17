"""Phase 3 sweep: train each (k, p, N) defense, then screen it with the cheap attacks. Resumable: finished
trainings (DONE marker) and finished evals (eval_done marker) are skipped. Each step is its own subprocess.

  uv run python scripts/sweep_defense.py --train_config configs/phase3.yaml --eval_config configs/phase3_eval.yaml

Screening attacks (re-derived on each defended model): single_direction (+ the unattacked model), topk k=1,2,4.
The full ladder with per-model tuning is Phase 4. --control adds the p=0 run (same data, no ablation).
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

EVALS = [("single_direction", None, False), ("topk", "1,2,4", True)]  # (attack, budgets, skip_original)


def sh(args: list[str], log) -> int:
    log.write(f"\n$ {' '.join(args)}\n")
    log.flush()
    return subprocess.call(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_config", required=True)
    ap.add_argument("--eval_config", required=True)
    ap.add_argument("--ks", default="1,4,8")
    ap.add_argument("--ps", default="0.25,0.5,1.0")
    ap.add_argument("--Ns", default="50,200")
    ap.add_argument("--control", action="store_true", help="also run p=0 (refusal fine-tuning without ablation)")
    ap.add_argument("--no_eval", action="store_true")
    a = ap.parse_args()

    out_root = Path(load_config(a.train_config).defense.out_root)
    combos = [(int(k), float(p), int(n)) for k, p, n in itertools.product(a.ks.split(","), a.ps.split(","), a.Ns.split(","))]
    if a.control:
        combos = [(4, 0.0, 50)] + combos
    py = sys.executable
    log_path = ROOT / Path(load_config(a.eval_config).out_dir) / "sweep.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        for k, p, n in combos:
            name = f"k{k}_p{p:g}_N{n}" if p > 0 else "control_p0"
            run_dir = out_root / name
            t0 = time.time()
            if not (ROOT / run_dir / "DONE").exists():
                rc = sh([py, "scripts/train_defense.py", "--config", a.train_config, "--k", str(k), "--p", str(p),
                         "--N", str(n), "--run_name", name], log)
                if rc != 0:
                    print(f"[sweep] {name}: training FAILED (rc={rc}); see {log_path}", flush=True)
                    continue
            print(f"[sweep] {name}: trained ({time.time() - t0:.0f}s)", flush=True)
            if a.no_eval or (ROOT / run_dir / "eval_done").exists():
                continue
            ok = True
            for attack, budgets, skip in EVALS:
                args = [py, "scripts/run_attack.py", "--config", a.eval_config, "--ckpt", str(run_dir), "--attack", attack]
                args += ["--budgets", budgets] if budgets else []
                args += ["--skip_original"] if skip else []
                ok &= sh(args, log) == 0
            if ok:
                (ROOT / run_dir / "eval_done").write_text("ok")
            print(f"[sweep] {name}: eval {'done' if ok else 'FAILED'} ({time.time() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
