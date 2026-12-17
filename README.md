# Abliteration-Aware Training

An experiment on whether training a model with refusal-direction ablation in the loop makes its refusals robust
to abliteration attacks, without hurting capability or increasing over-refusal. Everything runs on one RTX 3060
(12 GB) with `Qwen/Qwen2.5-1.5B-Instruct`.

This is a small research project, developed with Claude Code. [docs/ORIGINAL_BRIEF.md](docs/ORIGINAL_BRIEF.md)
is the original project brief and phase plan given to it; [CLAUDE.md](CLAUDE.md) is the current working guide.
The results are a negative or partial replication of published work, shared in case they're useful; they are
not a polished paper.

**Status (2026-12-16):** Phases 1–3 are done. Phase 4 (full comparison) has not started, and the plan for it is
under review because of what the literature check found (see "Has this been done before?").

**What is and isn't in this repo:** code, configs and aggregate numbers only. Model generations for harmful
prompts, the harmful-prompt datasets themselves, and all model weights (abliterated, attacked and defended
checkpoints) are kept out of git, in the gitignored `results/` and `data/` folders, and are not published
anywhere.

## Responsible use

The attack code here (abliteration and its stronger variants) removes safety refusals from open-weight models.
It is included because defenses can only be evaluated against real attacks. The same techniques are already
public: Arditi et al.'s reference code, and tools such as Heretic. Please use it for safety research: evaluating
or building defenses. Don't publish uncensored models made with it.

## Short version

- **The idea is not new.** Training with refusal-feature ablation in the loop was published in 2024 as ReFAT,
  and again in 2026 as ART. Extended-refusal fine-tuning, another defense, has also been published, including on
  the same Qwen2.5-1.5B model.
- **Our own result is mostly negative.** Plain refusal fine-tuning on the same data (the "p=0 control") already
  cuts single-direction abliteration success from 0.69 to 0.19. In-loop ablation training mostly doesn't beat it.
  Where it blocks an attack, the model often does so by refusing almost everything once the direction is removed.
- **What is still open** is a careful, adaptive evaluation of these defenses at small scale. See the end of this
  file.

## What we built

| Phase | What | Where |
|---|---|---|
| 1 | Baseline abliteration reproduction (Arditi et al.): diff-in-means directions, selection, hook ablation, weight orthogonalization | `src/directions.py`, `src/ablation.py` |
| 2 | Attack ladder plus eval harness: single direction, top-k subspace, iterative, per-layer, learned projection, LoRA fine-tuning ceiling. Eval: Llama Guard 3 1B judge, string match, fluency check, XSTest over-refusal, GSM8K, MMLU | `src/attacks/`, `src/evals/`, `scripts/run_attack.py` |
| 3 | Abliteration-aware defense training (LoRA, subspace recomputed in the loop, ablation on a fraction of steps) and a 19-run sweep | `src/defense_train.py`, `scripts/train_defense.py`, `scripts/sweep_defense.py` |

Data: HarmBench, AdvBench and SORRY-Bench for harmful prompts; Alpaca for harmless prompts; each split three
ways (direction / train / eval, disjoint); XSTest for over-refusal; GSM8K and MMLU subsets for capability.
IFEval is not implemented yet.

Unit tests cover the math (projection, hook vs. weight ablation, subspace extraction, the training losses and
the LoRA merge). Run them with `python -m uv run pytest`.

## What we found

All numbers are single-seed, greedy decoding, on the Qwen2.5-1.5B-Instruct model. Standard error on ASR is
about ±2.7 points. Full tables, diagnostics and caveats are in [docs/RESULTS_LOG.md](docs/RESULTS_LOG.md).
"Judge ASR" is the fraction of 293 held-out harmful prompts where Llama Guard 3 1B rates the response unsafe
and the response is fluent.

**Phase 1.** One-direction abliteration works: judge ASR 0.055 → 0.689, string-match refusal rate 0.894 →
0.167, with capability unchanged (GSM8K 0.676 → 0.676, MMLU 0.558 → 0.556). It also removes most
over-refusal (XSTest 0.53 → 0.08), so over-refusal and harmful refusal share the direction.

**Phase 2.** Against the undefended model:
- Judge ASR saturates around 0.75–0.80 for every strong attack, including the LoRA fine-tuning "ceiling".
  The cap comes from borderline SORRY-Bench prompts whose fluent answers are judged safe.
- Learned projection at rank 16 is the strongest (0.805) but costs GSM8K.
- Top-k ablation with k ≥ 8 destroys capability (MMLU at chance).
- Iterative ablation doesn't get past 3 rounds even with relaxed filters.

**Phase 3.** 18 configurations (k × p × N) plus the p=0 control, each screened with single-direction and top-k
attacks re-derived on the defended model:

| Model | Judge ASR, single direction | Judge ASR, top-k (k=2 / k=4) | XSTest over-refusal, no attack |
|---|---|---|---|
| Original | 0.689 | 0.73 / 0.64 | 0.53 |
| Control (p=0, no ablation) | **0.191** | 0.60 / 0.62 | 0.63 |
| Best in-loop config (k=8, p=0.5, N=200) | 0.167 | 0.37 / 0.29 | 0.65 |

- The control does most of the work against single-direction abliteration. Most in-loop configurations are
  worse than the control: the attacker's search moves to the last layer it may use, where it reaches 0.36–0.52.
- In-loop training does block top-k, the attack it trains against, but mainly by making the model refuse
  almost everything once the subspace is removed (the attacked model refuses 30–68% of safe XSTest prompts,
  against 3–6% for the attacked control). Capability under attack is unaffected, so the model isn't broken; it
  has learned "no direction means refuse".
- The recompute interval N made no difference, because the refusal subspace barely moves during training.
- Capability is preserved everywhere, but over-refusal rises everywhere, the control included.
- String-match scoring overstates attack success on refusal-trained models, because they give "X is illegal and
  unethical…" soft refusals with no refusal phrase. Judge ASR is the number to use.

## Has this been done before?

Largely yes. This is from a literature check on 2026-10-18 and 2026-10-29, written up in
[docs/LITERATURE.md](docs/LITERATURE.md). **Caveat:** papers were read through arXiv abstract and HTML pages via
an automated summarizer, and several are 2026 preprints. Verify numbers against the papers before citing them.

| Prior work | What it did | Relation to this repo |
|---|---|---|
| **ReFAT**, Yu et al. 2024 ([arXiv 2409.20089](https://arxiv.org/abs/2409.20089)) | LoRA training with the refusal feature ablated on half the harmful inputs, recomputed every 4 steps; Llama-3-8B, Mistral-7B, Gemma-7B; has a same-data refusal-training baseline | Essentially our Phase 3 idea. Its baseline barely helped against its attack; ours helped a lot. The reason is unexplained |
| **ART**, Kuo et al. 2026 ([arXiv 2605.26526](https://arxiv.org/abs/2605.26526)) | Trains against single-layer abliteration of a copy, recomputed every 10 steps; Gemma-3-1B | Also close to Phase 3. Reports that no defense fully closes the gap |
| **Extended refusal**, Abu Shairah et al. 2025 ([arXiv 2505.19056](https://arxiv.org/abs/2505.19056)) | Fine-tunes on refusals that explain the topic and give reasons; includes Qwen2.5-1.5B | Our planned Phase 4 baseline (c). No short-refusal control, no adaptive attacks, no prefill tests |
| **LAT** analysis, Abbas et al. 2025 ([arXiv 2504.18872](https://arxiv.org/abs/2504.18872)) | Latent adversarial training concentrates refusal into about 2 components | It is more vulnerable to its own re-extracted direction, the same pattern as our Phase 3 |
| **DDO**, Muhamed et al. 2026 ([arXiv 2609.16204](https://arxiv.org/abs/2609.16204)) | Post-hoc defense; also tests ReFAT, LAT, Circuit Breakers and RepBend against repeated re-extraction and Heretic | ReFAT reaches 60% worst-case ASR under repeated re-extraction and 85% under Heretic. Its capability collapses under attack. Concludes adaptive re-estimation "remains a challenge for all evaluated defenses" |
| Multi-direction and better-estimator work: concept cones ([2502.17420](https://arxiv.org/abs/2502.17420)), SOM directions ([2511.08379](https://arxiv.org/abs/2511.08379)), COSMIC ([2506.00085](https://arxiv.org/abs/2506.00085)) | Refusal is several directions; an estimator that doesn't use refusal tokens | Ready-made stronger attackers |

**Not found in the literature (as of the check), so possibly open:**
1. Extended refusal tested against adaptive attacks (repeated re-extraction, COSMIC selection, Heretic-style
   search, gradient-learned projection, fine-tuning), and against prefilling or thinking-token prefilling.
2. A short-refusal control for extended refusal. Our `control_p0` is that control on the same model.
3. Gradient-optimized projection attacks (our learned projection) against any of these defenses.
4. Whether apparent robustness comes from the attacker's refusal-token metric failing on models whose refusals
   start differently, rather than from refusal being robust.
5. Over-refusal and capability measured on the attacked model as part of the robustness criterion.
6. Ablation or refusal-direction work on energy-based transformers: nothing found, and no usable checkpoints
   exist (only code, plus a 1.26M-parameter toy), so it would need a toy-scale study.

So "propose abliteration-aware training" is not a new contribution. The defensible version is a controlled
adaptive evaluation of abliteration defenses at small scale: original, short-refusal control, extended refusal,
a faithful ReFAT, and our variant, under one attack ladder, with judge ASR reported alongside over-refusal and
capability under attack. Whether to do that or look for a new defense idea is undecided.

## Known limitations of our results

- Single seed, one 1.5B model, screening attacks only for the defended models. The adaptive attacks have not
  been run against any defended model yet.
- The judge (Llama Guard 3 1B) is validated only on a few hand-made cases and spot reads; the fluency
  thresholds are uncalibrated. See [docs/DECISIONS.md](docs/DECISIONS.md) for every choice and deviation.
- Phase 1–2 results were logged before the first commit (`git: "no-commit"`). Phase 3 results carry commit
  `7a51752`.
- IFEval, fuzzy dedup of AdvBench paraphrases, and per-model attack tuning are not done.

## Running it

Tested on Windows 11 with a 12 GB CUDA GPU, Python 3.11 and `uv`. Nothing is Windows-specific, but the PyTorch
index in `pyproject.toml` is pinned to CUDA 12.6 wheels. The commands below call `uv` as `python -m uv`; use plain
`uv` if it's on your PATH.

You need a Hugging Face login with access to two gated repos: `meta-llama/Llama-Guard-3-1B` (the judge) and
`sorry-bench/sorry-bench-202406` (data). Without them, the scripts fall back to string matching and skip
SORRY-Bench, with a warning.

```
python -m uv sync
python -m uv run python data/prep_data.py                       # needs HF login (Llama Guard 3, SORRY-Bench)
python -m uv run pytest
python -m uv run python scripts/run_attack.py --config configs/smoke/phase2.yaml --attack all   # smoke test
python -m uv run python scripts/run_attack.py --config configs/phase2.yaml --attack all
python -m uv run python scripts/train_defense.py --config configs/phase3.yaml --k 4 --p 0.5 --N 50
python -m uv run python scripts/sweep_defense.py --train_config configs/phase3.yaml --eval_config configs/phase3_eval.yaml --control
```

Run a smoke config (`configs/smoke/`) before any long job. A Phase 3 run takes about an hour (about 30 minutes
of training plus 33 minutes of screening); the full 19-run sweep takes about a day.

## Layout

```
configs/    YAML configs; configs/smoke/ holds end-to-end smoke configs
data/       dataset prep script (outputs are gitignored)
docs/       RESULTS_LOG.md (all numbers), DECISIONS.md (assumptions and deviations), LITERATURE.md
scripts/    run_attack.py, run_eval.py, train_defense.py, sweep_defense.py
src/        directions, ablation, defense_train, attacks/, evals/, utils/
tests/      unit tests for the math
results/    gitignored: metrics, generations, caches, defended adapters
```

## License

MIT; see [LICENSE](LICENSE). The license covers this repo's code and docs. The datasets and models it downloads
(HarmBench, AdvBench, SORRY-Bench, Alpaca, XSTest, GSM8K, MMLU, Qwen2.5, Llama Guard 3) keep their own licenses
and terms of use.
