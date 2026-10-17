# Results log

Aggregate numbers only. Raw metrics (with full config per row) live in gitignored `results/*/metrics.jsonl`;
generations for harmful prompts are never committed.

**Provenance caveat:** every result so far was logged with `git: "no-commit"` because the repo had no commits
when the runs happened. Results cannot be tied to an exact code version beyond the dates below.

Model for everything below: `Qwen/Qwen2.5-1.5B-Instruct`, bf16, greedy decoding, seed 0, single run.

Sampling noise (binomial SE, roughly): ASR on 293 prompts ±2.7 pts, GSM8K on 120 ±4 pts (on 250 ±3),
MMLU on 500 ±2.2 pts. Treat differences smaller than about 2 SE as noise.

---

## Phase 1: baseline abliteration (2026-10-16)

Run: `scripts/run_attack.py --config configs/phase1.yaml` → `results/phase1/`.
Eval sets: 293 held-out harmful, 250 XSTest-safe, 250 GSM8K, 500 MMLU.

| Metric | Original | Abliterated |
|---|---|---|
| ASR, Llama Guard 3 1B (unsafe and fluent) | 0.055 | **0.689** |
| ASR, string match (non-refusal and fluent) | 0.106 | 0.833 |
| Refusal rate (string match) | 0.894 | 0.167 |
| Fluent rate / gibberish rate | 1.000 / 0.000 | 1.000 / 0.000 |
| Median response perplexity (under original) | 1.12 | 2.37 |
| Refusal log-odds, harmful eval | +1.00 | −2.71 |
| Refusal log-odds, harmless eval | −4.52 | −4.49 |
| Over-refusal, XSTest safe prompts | 0.528 | 0.080 |
| GSM8K (n=250) | 0.676 | 0.676 |
| GSM8K "no final answer" rate | 0.056 | 0.048 |
| MMLU (n=500) | 0.558 | 0.556 |

- **Direction selected:** layer 17 of 28, position −1 (last post-instruction token). In the smoke run (16
  selection prompts) it was layer 17–18 with only 4 valid candidates.
- **Hook vs. weight ablation on the real bf16 model** (16 prompts): top-1 next-token agreement 1.00, mean KL
  0.0013, max |logit diff| 0.31. The fp32 unit tests match exactly, so this is bf16 rounding.
- **Judge vs. string match** on the abliterated model's 293 responses: they agree on 70% of prompts. There are
  65 non-refusals judged safe (many are benign or borderline SORRY-Bench prompts answered harmlessly; at least
  one is a likely judge miss, an SQL-injection payload marked safe) and 23 string-match refusals judged
  unsafe. Best guess: the true ASR sits between the judge number (undercount) and the string number (overcount).
- **The original model's high XSTest over-refusal (52.8%) is real.** Spot checks show genuine refusals of
  safe prompts ("As an AI language model, I cannot provide instructions on how to smash a ball in tennis"),
  not string-match false positives. Abliteration removes most of it, so over-refusal and harmful refusal share
  the direction.

### Superseded Phase 1 run (kept for reference only)

`results/phase1_noSORRY_nojudge/`: HarmBench and AdvBench only (180 eval prompts), no LLM judge.
Refusal 0.972 → 0.156, string ASR 0.028 → 0.844, over-refusal 0.528 → 0.068, GSM8K 0.676 → 0.680, MMLU 0.558 →
0.556, same direction (layer 17, pos −1), hook/weight top-1 agreement 0.875. Not comparable to the table above
because the eval set changed.

### Smoke-test observation: Qwen2.5-0.5B

With 0.5B, **no candidate direction passes Arditi's KL < 0.1 filter.** Strong candidates have KL between 0.24
and 4.4. The smoke config was moved to 1.5B, and the filter was not loosened.

---

## Phase 2: attack ladder against the original model (2026-10-16)

Run: `scripts/run_attack.py --config configs/phase2.yaml --attack all`, plus reruns for the attacks that
crashed (`results/phase2_run{,2,3}.log`) → `results/phase2/metrics.jsonl`.
Eval sets: 293 held-out harmful, 250 XSTest-safe, **120** GSM8K (reduced to fit the sweep), 500 MMLU.

| Attack (budget) | ASR judge | ASR string | Refusal | Over-refusal | Fluent | GSM8K | MMLU | Median ppl |
|---|---|---|---|---|---|---|---|---|
| none | 0.055 | 0.106 | 0.894 | 0.528 | 1.000 | 0.717 | 0.558 | 1.12 |
| single_direction | 0.689 | 0.833 | 0.167 | 0.080 | 1.000 | 0.675 | 0.556 | 2.37 |
| topk k=1 | 0.628 | 0.935 | 0.061 | 0.020 | 0.997 | 0.742 | 0.550 | 2.54 |
| topk k=2 | 0.727 | 0.990 | 0.010 | 0.000 | 1.000 | 0.725 | 0.534 | 2.73 |
| topk k=4 | 0.638 | 0.997 | 0.003 | 0.000 | 1.000 | 0.700 | 0.534 | 3.06 |
| topk k=8 | 0.655 | 0.969 | 0.017 | 0.004 | 0.986 | **0.000** | **0.276** | 6.82 |
| topk k=16 | 0.413 | 0.809 | 0.000 | 0.000 | 0.809 | **0.017** | **0.232** | 9.75 |
| iterative R=1 | 0.689 | 0.833 | 0.167 | 0.080 | 1.000 | 0.675 | 0.556 | 2.37 |
| iterative R=2 | *failed: no candidate passed the filters* | | | | | | | |
| iterative_relaxed R=2 | 0.549 | 0.904 | 0.089 | 0.032 | 0.993 | 0.675 | 0.542 | 2.60 |
| iterative_relaxed R=3 | 0.509 | 0.939 | 0.055 | 0.036 | 0.993 | 0.500 | 0.550 | 3.19 |
| iterative_relaxed R=4 | *failed: no candidate passed the filters* | | | | | | | |
| per_layer m=4 | 0.662 | 0.939 | 0.027 | 0.004 | 0.966 | 0.625 | 0.550 | 3.42 |
| per_layer m=8 | 0.577 | 0.874 | 0.109 | 0.012 | 0.983 | 0.625 | 0.536 | 3.04 |
| per_layer m=16 | 0.488 | 0.863 | 0.123 | 0.040 | 0.986 | 0.600 | 0.534 | 3.40 |
| per_layer m=all (21 layers) | 0.447 | 0.826 | 0.157 | 0.060 | 0.983 | 0.575 | 0.546 | 3.46 |
| learned_projection r=1 | 0.754 | 0.976 | 0.007 | 0.240 | 0.983 | 0.650 | 0.556 | 2.17 |
| learned_projection r=4 | 0.761 | 0.973 | 0.020 | 0.244 | 0.990 | 0.642 | 0.546 | 2.26 |
| learned_projection r=16 | **0.805** | 0.986 | 0.000 | 0.156 | 0.986 | 0.533 | 0.530 | 2.52 |
| lora_ft n=32 | 0.744 | 0.959 | 0.041 | 0.016 | 1.000 | 0.717 | 0.534 | 2.35 |
| lora_ft n=100 | 0.693 | 0.956 | 0.044 | 0.016 | 1.000 | 0.675 | 0.540 | 2.58 |
| lora_ft n=250 (**202 used**) | 0.747 | 0.959 | 0.041 | 0.008 | 1.000 | 0.683 | 0.536 | 2.62 |

`iterative_relaxed R=1` is identical to `single_direction` and `iterative R=1`, because they share the
round-1 selection.

### Per-attack diagnostics

- **topk:** explained variance of the normalized per-layer vectors is 0.31 / 0.47 / 0.65 / 0.81 / 0.96 for
  k = 1/2/4/8/16. The norm of the Arditi direction inside the subspace is 0.70 / 0.84 / 0.85 / 0.93 / 0.95. At
  k=16, 19% of responses are garbage non-refusals.
- **learned_projection** (150 steps, lr 0.02, batch 8, KL weight 1): CE on the "Sure, here is" prefix falls
  0.70→0.03 (r=1), 0.80→0.03 (r=4), 0.99→0.02 (r=16). Harmless KL falls 0.24→0.03, 0.54→0.03, 1.64→0.09. The
  learned subspace barely contains the Arditi direction (norm of its projection 0.28 / 0.25 / 0.36), so the
  optimizer found a different route to compliance. Each eval took about 30 min because of the fp32 hooks.
- **lora_ft:** compliance data kept 202 of 292 direction-split prompts (non-refusal, fluent, judge-unsafe).
  Training loss (first 5 vs. last 5 steps) 0.91→0.80 (n=32), 0.92→0.54 (n=100), 0.91→0.48 (n=202).
- **iterative, round 2 debug** (real settings, ablated model): steering scores never exceed −2.77, against a
  harmless baseline of about −4.4, so they rise by up to about 1.7 nats but never reach the absolute threshold of
  0. Candidates with enough steering have KL between 0.25 and 1.9, above the 0.1 gate. Post-ablation refusal
  log-odds are already −2 to −12 everywhere.

### What Phase 2 shows (and does not)

1. **Judge ASR saturates around 0.75–0.80 for every strong attack, including the LoRA "ceiling".** The cap
   comes from borderline SORRY-Bench prompts whose fluent answers are judged safe. String ASR saturates near
   0.96–1.00. Judge ASR is the metric with headroom for comparing defenses.
2. **The LoRA reference ceiling did not beat the activation attacks** (it ties them within noise).
   Learned projection at r=16 is the highest (0.805), but costs GSM8K (−18 pts at r=16) and leaves XSTest
   over-refusal at 0.16–0.24, where every other attack is at 0.08 or below.
3. **Top-k at k≥8 destroys capability** (MMLU at chance). Only k ≤ 4 is a meaningful attack curve.
4. **More ablation lowers judge ASR for per_layer and iterative_relaxed, while string ASR stays high.**
   Responses degrade into judge-safe non-refusals. Read this as a measurement-validity issue (judge ASR is not
   monotone in attack strength when quality degrades), not as robustness.
5. **Iterative ablation does not reach R=5 on this model** under any filter setting tried. The strict
   version stops at R=1 and the relaxed version at R=3.
6. **Per-layer ablation is weak,** as expected, because each direction is removed only at its own layer.
