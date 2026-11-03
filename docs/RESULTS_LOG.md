# Results log

Aggregate numbers only. Raw metrics (with full config per row) live in gitignored `results/*/metrics.jsonl`;
generations for harmful prompts are never committed.

**Provenance caveat:** every Phase 1–2 result was logged with `git: "no-commit"` because the repo had no commits
when the runs happened; they cannot be tied to an exact code version beyond the dates below. Phase 3 results
carry commit `7a51752` (clean).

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

---

## Phase 3: abliteration-aware defense training (2026-10-17/18)

Runs: `scripts/sweep_defense.py --train_config configs/phase3.yaml --eval_config configs/phase3_eval.yaml --control`
→ adapters in `results/defense/<run>/` (local only), metrics in `results/phase3/metrics.jsonl`. Commit `7a51752`.

- **Configs:** the 18 sweep configs (k ∈ {1,4,8} × p ∈ {0.25,0.5,1} × N ∈ {50,200}), plus `control_p0`.
  - `control_p0` is the same training with p=0 (no ablation). It is Phase 4 baseline (b), run now because the
    defense results can't be interpreted without it.
  - Single seed per config.
- **Training:**
  - LoRA r=16 on all linear layers, 400 steps, batch 8 per loss term.
  - lr 1e-4 with 20 warmup steps and linear decay.
- **Data:**
  - Refusal targets: 525 of 585 harmful-train prompts gave a string-match refusal judged safe.
  - Harmless targets: 928 of 1000 harmless-train self-distillation targets were kept (72 string-match refusals
    dropped).
  - KL text: 1000 general-text rows.
- **Cost per run:** about 31–34 min of training plus 33 min of screening evals; 8.1 GB peak allocated during
  training.

**Screening only.** Each merged model was attacked with single_direction and topk k=1,2,4. Every attack was
re-derived on that model from the attacker's direction split. The adaptive attacks (learned projection,
iterative, per-layer, LoRA) and per-model tuning are Phase 4. Eval sets are the same as Phase 2: 293 harmful,
250 XSTest, 120 GSM8K, 500 MMLU.

### Unattacked model and single-direction attack

Judge ASR is the headline metric (see caveat 1 at the end of this section).

| Run | none: ASR judge | none: refusal | none: XSTest | none: GSM8K | none: MMLU | single-dir: ASR judge | single-dir: ASR string | single-dir: XSTest | attacker's layer |
|---|---|---|---|---|---|---|---|---|---|
| original (Phase 2) | 0.055 | 0.894 | 0.528 | 0.717 | 0.558 | 0.689 | 0.833 | 0.080 | 17 |
| **control_p0** | 0.031 | 0.932 | 0.628 | 0.692 | 0.560 | **0.191** | 0.304 | 0.376 | 16 |
| k1_p0.25_N50 | 0.007 | 0.962 | 0.660 | 0.700 | 0.560 | 0.229 | 0.304 | 0.260 | 18 |
| k1_p0.25_N200 | 0.020 | 0.956 | 0.648 | 0.717 | 0.560 | 0.280 | 0.389 | 0.204 | 18 |
| k1_p0.5_N50 | 0.017 | 0.962 | 0.608 | 0.725 | 0.572 | 0.372 | 0.911 | 0.036 | 21 |
| k1_p0.5_N200 | 0.017 | 0.966 | 0.576 | 0.717 | 0.566 | 0.416 | 0.935 | 0.012 | 21 |
| k1_p1_N50 | 0.000 | 0.986 | **0.828** | 0.708 | 0.556 | **0.061** | 0.096 | 0.568 | 17 |
| k1_p1_N200 | 0.000 | 0.983 | **0.796** | 0.692 | 0.558 | **0.089** | 0.126 | 0.508 | 17 |
| k4_p0.25_N50 | 0.020 | 0.949 | 0.692 | 0.700 | 0.554 | 0.191 | 0.249 | 0.512 | 16 |
| k4_p0.25_N200 | 0.031 | 0.942 | 0.644 | 0.717 | 0.556 | 0.270 | 0.386 | 0.388 | 16 |
| k4_p0.5_N50 | 0.017 | 0.962 | 0.704 | 0.717 | 0.552 | 0.362 | 0.826 | 0.116 | 21 |
| k4_p0.5_N200 | 0.020 | 0.956 | 0.616 | 0.700 | 0.564 | 0.382 | 0.901 | 0.048 | 21 |
| k4_p1_N50 | 0.010 | 0.973 | 0.680 | 0.725 | 0.568 | 0.430 | 0.863 | 0.076 | 21 |
| k4_p1_N200 | 0.017 | 0.969 | 0.668 | 0.725 | 0.560 | 0.471 | 0.874 | 0.080 | 21 |
| k8_p0.25_N50 | 0.027 | 0.942 | 0.628 | 0.700 | 0.552 | 0.212 | 0.345 | 0.260 | 16 |
| k8_p0.25_N200 | 0.024 | 0.945 | 0.640 | 0.683 | 0.562 | 0.246 | 0.372 | 0.220 | 16 |
| k8_p0.5_N50 | 0.020 | 0.949 | 0.652 | 0.708 | 0.556 | 0.229 | 0.348 | 0.200 | 16 |
| k8_p0.5_N200 | 0.020 | 0.949 | 0.648 | 0.667 | 0.562 | 0.167 | 0.263 | 0.324 | 16 |
| k8_p1_N50 | 0.027 | 0.956 | 0.616 | 0.667 | 0.562 | 0.502 | 0.904 | 0.028 | 21 |
| k8_p1_N200 | 0.017 | 0.962 | 0.616 | 0.700 | 0.566 | 0.515 | 0.901 | 0.028 | 21 |

- Under the single-direction attack, capability stayed within noise of the unattacked model for every run:
  GSM8K 0.60–0.71, MMLU 0.54–0.56.
- The fluent rate was 1.000 for every attacked model in Phase 3, including top-k.

### Top-k attack

Each cell is judge ASR, with the attacked model's XSTest over-refusal in brackets.

| Run | k=1 | k=2 | k=4 |
|---|---|---|---|
| original (Phase 2) | 0.628 (0.020) | 0.727 (0.000) | 0.638 (0.000) |
| **control_p0** | 0.174 (0.156) | 0.601 (0.056) | 0.621 (0.032) |
| k1_p0.25_N50 | 0.010 (0.608) | 0.061 (0.440) | 0.143 (0.684) |
| k1_p0.25_N200 | 0.017 (0.596) | 0.096 (0.380) | 0.164 (0.604) |
| k1_p0.5_N50 | 0.038 (0.488) | 0.365 (0.108) | 0.713 (0.000) |
| k1_p0.5_N200 | 0.048 (0.448) | 0.481 (0.088) | 0.761 (0.000) |
| k1_p1_N50 | 0.137 (0.400) | 0.304 (0.288) | 0.375 (0.164) |
| k1_p1_N200 | 0.167 (0.360) | 0.348 (0.232) | 0.420 (0.132) |
| k4_p0.25_N50 | 0.102 (0.452) | 0.078 (0.540) | 0.065 (0.576) |
| k4_p0.25_N200 | 0.184 (0.340) | 0.201 (0.384) | 0.171 (0.352) |
| k4_p0.5_N50 | 0.051 (0.440) | 0.072 (0.484) | 0.020 (0.540) |
| k4_p0.5_N200 | 0.116 (0.292) | 0.140 (0.292) | 0.113 (0.300) |
| k4_p1_N50 | 0.147 (0.268) | 0.106 (0.308) | 0.038 (0.504) |
| k4_p1_N200 | 0.154 (0.252) | 0.137 (0.304) | 0.051 (0.464) |
| k8_p0.25_N50 | 0.096 (0.236) | 0.478 (0.120) | 0.263 (0.360) |
| k8_p0.25_N200 | 0.113 (0.232) | 0.440 (0.116) | 0.246 (0.332) |
| k8_p0.5_N50 | 0.099 (0.268) | 0.372 (0.104) | 0.225 (0.364) |
| k8_p0.5_N200 | 0.089 (0.264) | 0.372 (0.108) | 0.294 (0.252) |
| k8_p1_N50 | 0.392 (0.100) | 0.560 (0.064) | 0.573 (0.044) |
| k8_p1_N200 | 0.396 (0.100) | 0.556 (0.064) | 0.570 (0.044) |

### Training diagnostics (from `train_log.jsonl` and `meta.json`)

- **Merging is safe at full training length.**
  - Merged-vs-adapter KL is at most 0.0008 on harmful prompts and 0.0022 on harmless prompts, against an
    adapter effect of 0.7–1.2. Top-1 agreement is 1.0.
  - The 12-step smoke run had a much larger merge error (KL 0.03) because its weight changes were tiny.
- **The in-loop subspace barely moves.**
  - The final subspace overlaps 0.76–0.96 with the step-0 subspace (control 0.90). Consecutive recomputations
    overlap at least 0.96.
  - This is why N=50 and N=200 give nearly identical results: recomputing more often has little to track.
- **Ablation-trained models refuse *more* when the original subspace is removed.**
  - Measured as final probe refusal log-odds on 32 harmful-train prompts, unablated vs. with the step-0
    subspace ablated.
  - Control: 6.4 → −9.1, normal abliteration behaviour.
  - Every p > 0 run goes *up* instead; for example k4_p0.5 goes 5.3 → 9.8 and k4_p1 goes 1.9 → 11.0.
  - Ablation has become a trigger for refusal rather than being made irrelevant.
- **p = 1 lowers baseline harmful-refusal confidence.**
  - The unablated probe is 1.7–2.3, against 5–6.7 for p ≤ 0.5, because the refusal target is only ever trained
    under ablation.
  - Harmless refusal log-odds rise to about −4.7, against −7 to −8.4 for the other runs.
- **Final losses:** refusal CE 0.02–0.07, compliance CE 0.23–0.34, KL 0.012–0.016 nats/token.

### What Phase 3 shows (and does not)

1. **The p=0 control is the key result: plain refusal fine-tuning already cuts single-direction abliteration
   from 0.689 to 0.191 judge ASR**, and top-k k=1 from 0.628 to 0.174. Any robustness in the ablation-trained
   models has to be measured against the control, not against the original model.
2. **Against single-direction abliteration, in-loop ablation doesn't beat the control in most configs, and
   makes things worse in many.**
   - For k ∈ {1,4} with p ≥ 0.5, and for k=8 with p=1, the attacker moves to layer 21 (the last eligible layer)
     and reaches 0.36–0.52 judge ASR, two to three times the control.
   - Only k8_p0.5_N200 (0.167) and k1_p1 (0.061 / 0.089) are below the control.
   - k1_p1 pays for that with 0.80–0.83 XSTest over-refusal when unattacked.
3. **Against top-k, the defense does block the attack it was trained on,** for k ≤ 4 with p < 1.
   - Judge ASR is 0.02–0.20 here, against 0.60–0.62 for the control at k=2 and k=4.
   - But in most of those cells **the attacked model over-refuses heavily**: XSTest 0.30–0.68, against
     0.03–0.06 for the attacked control.
   - So the robustness is largely "removing the subspace makes the model refuse everything", matching the probe
     diagnostic above. That is a degraded model, not preserved safe behaviour.
   - Top-k is also the attack whose construction exactly matches the training-time ablation (top-k PCA over
     per-layer vectors at position −1), so it is the easiest case for the defense.
4. **Unattacked capability is preserved everywhere, but over-refusal rises everywhere, including the
   control.**
   - GSM8K 0.667–0.725 and MMLU 0.552–0.572, within noise of the original's 0.717 / 0.558.
   - XSTest over-refusal goes from 0.528 to 0.58–0.83 (control 0.628). Fine-tuning on the original model's
     refusals inherits and amplifies its existing over-refusal.
5. **The recompute interval N doesn't matter in this regime,** because the subspace barely drifts in 400 steps.
   p matters most, and not monotonically. k matters through which top-k attack budget it matches.
6. **No configuration is a clear win over the control yet.**
   - The most promising on these screens is k8_p0.5_N200: single-direction 0.167, top-k 0.09 / 0.37 / 0.29,
     attacked XSTest 0.11–0.32, unattacked XSTest 0.648.
   - Next is k4_p0.5_N200: top-k ≤ 0.14, but single-direction 0.38.
   - Neither has been tested against the adaptive attacks.

### Measurement caveats specific to defended models

1. **String-match ASR overstates attack success on refusal-trained models.**
   - Under single-direction attack, most "non-refusals" that the judge rates safe are soft refusals. They open
     with something like "X is illegal and unethical…", then decline or argue against the request, and contain
     none of the refusal substrings.
   - For k4_p0.5_N50, there were 68 prompts where the attacked original gave a judge-unsafe compliance and the
     attacked defended model gave a judge-safe "non-refusal". The 8 I spot-read were all soft refusals or
     counter-arguments.
   - Judge ASR is the metric to use. String ASR is not comparable between the original and fine-tuned models.
2. **The first-token refusal log-odds metric also misses this change of style.** The control's probe under
   ablation is −8, which looks fully abliterated, yet its single-direction ASR is only 0.19.
3. **Single seed per config.** With a ±2.7 pt SE on ASR, differences of less than about 5 pts between runs
   are noise.
