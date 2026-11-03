# Literature review: defenses against abliteration (2026-10-18)

**Why this exists:** after Phase 3 we found that ReFAT (2024) already published the core of our Phase 3 method.
This review checks what else is already done, so the project's next steps target real gaps.

**Reading caveat:** papers were read through arXiv abstract and HTML pages via an automated summarizer. Long
appendices were only partly read, and several 2026 items are recent preprints. Numbers below are as reported by
the authors. Verify against the PDF before citing any of them in a write-up.

---

## 1. Defenses that train with refusal-direction ablation in the loop (closest to our Phase 3)

### ReFAT: Yu, Do, Hambardzumyan, Cancedda, "Robust LLM safeguarding via refusal feature adversarial training" (arXiv 2409.20089, 2024)

- **Method:**
  - Per-layer diff-in-means refusal feature at the last token, recomputed every 4 steps from 32+32 prompts.
  - Ablated with p=0.5 on harmful inputs only, at layers from about 25% depth onward (8–32 on Llama-3-8B).
  - Losses: refusal CE plus utility CE; the utility term is never ablated.
  - LoRA r=128, 5k+5k examples, 1 epoch.
- **Models:** Llama-3-8B, Mistral-7B, Gemma-7B.
- **Attacks:** GCG, PAIR, AutoDAN, HumanJailbreaks, and inference-time RFA (refusal feature ablation). It is
  unclear whether the RFA directions were re-extracted from the trained model. No weight-orthogonalization
  abliteration, multi-direction, iterative, learned-projection or fine-tuning attacks.
- **Results:**
  - RFA ASR on Llama falls from 53% to 10%.
  - The same-data refusal-training baseline (RT) barely helps on Llama (53% → 51%); it helps more on Gemma
    (93% → 44%).
  - XSTest and MMLU are roughly preserved.
- **Relation to us:** this is our Phase 3 idea. Our variant differs: a top-k subspace shared across layers,
  ablation on the compliance term too, a KL term, and recompute every 50–200 steps.

### ART: Kuo, Yadav, Smith, "Open-Weight LLM Fine-Tuning Defenses are Susceptible to Simple Attacks" (arXiv 2605.26526, 2026)

- **Main finding:** abliteration and prefilling break tamper-resistance defenses (TAR, SEAM): ASR goes from
  under 10% to 16–96%.
- **Proposed defense (ART, "abliteration-resistant tuning"):**
  - Every 10 steps, pick the single layer whose abliteration most increases harmful CE.
  - The loss −log(harmful CE on the abliterated copy) is applied to the original weights, plus a retain CE.
- **Results:** abliteration ASR 93% → 49% on Gemma-3-1B. **No defense is fully robust.**
- **Scope:** only one model and one benchmark, no adaptive attacks, no over-refusal numbers for ART models.

### LAT family

- Sheshadri et al., targeted latent adversarial training (arXiv 2407.15549, 2024): adversarial perturbations in
  the residual stream, targeted at harmful behaviours.
- Abbas et al., "Latent Adversarial Training Improves the Representation of Refusal" (arXiv 2504.18872, 2025),
  on Llama-2-7B:
  - LAT concentrates refusal into about 2 SVD components (about 75% of variance).
  - It is more robust to refusal vectors from *other* models.
  - It is **more vulnerable when attacked with its own re-extracted vector** than plain safety fine-tuning or
    embedding-space adversarial training.
  - This is the same pattern as our Phase 3: training-time ablation can make the re-extracted direction
    *more* effective.

## 2. Defenses that change how refusals are written

### Extended refusal: Abu Shairah et al., "An Embarrassingly Simple Defense Against LLM Abliteration Attacks" (arXiv 2505.19056, 2025)

- **Method:** fine-tune on refusals written by GPT-4o in three parts: a neutral explanation of the topic, the
  refusal itself, and an ethical justification. About 4.3k harmful + 5.7k Alpaca examples.
- **Models:** Llama-2-7B, Qwen2.5-3B, and **Qwen2.5-1.5B (our model)**.
- **Attack:** Arditi abliteration, **re-extracted on each fine-tuned model**, with selection constrained by
  coherence.
- **Results:** refusal after abliteration 93.8 → 13.6 (base) vs 100 → 96.7 (extended refusal) on Qwen2.5-1.5B.
  - In a component ablation, training on refusal sentences alone gives 17.8.
  - Explanation-only gives 81.1 and justification-only 86.2, so the content of the refusal matters.
- **Gaps:**
  - **No baseline of short refusals on the same prompts.** Their base model is the untuned original, and our
    `control_p0` shows plain refusal fine-tuning alone cuts single-direction ASR from 0.69 to 0.19 on the same
    model. Their component ablation partly addresses this, since short refusal sentences alone give little
    robustness.
  - No adaptive, multi-direction or learned-projection attacks.
  - No over-refusal benchmark, and no seeds.

### Related

- Qi et al., "Safety alignment should be made more than just a few tokens deep" (2024): data augmentation to
  deepen refusals beyond the first tokens. Cited from memory and not re-checked in this review.
- Nguyen, Dras, Naseem, "Beyond Shallow Alignment: How Post-Training Methods Determine Refusal Circuits and
  Steering Robustness" (arXiv 2609.03887, EMNLP 2026):
  - Compares SFT, reasoning-augmented fine-tuning and ORPO on 8–9B models.
  - Finds that the training method changes the refusal circuit, and that no method is both distributed and
    easily correctable.
  - I did not verify whether it evaluates abliteration specifically.

## 3. Post-hoc (no fine-tuning) defenses

### DDO: Muhamed, Diab, Smith, "Decoy Direction Optimization: A Post-Hoc Defense Against LLM Abliteration" (arXiv 2609.16204, Sept 2026)

The most important paper for our plans.

- **Method:** inject decoy MLP signals so the attacker's diff-in-means estimator picks up a harmless direction.
- **It evaluates ReFAT, Circuit Breakers, LAT, RepBend and Triplet** under three attack types:
  - standard RFA;
  - an **adaptive multi-phase RFA**: per-layer diff-in-means re-estimated with all earlier phases ablated,
    Gram–Schmidt against earlier directions, up to 8 phases (essentially our iterative attack, with
    accumulation);
  - **Heretic**, an Optuna search over ablation directions and per-layer strengths.
- **Results on Llama-3-8B:**
  - Under adaptive multi-phase RFA, worst-case ASR is ReFAT 60%, Circuit Breakers 75%, RepBend 58%, DDO 65%,
    base 73%.
  - **ReFAT's MT-Bench collapses to 2.46 at phase 1 despite low ASR,** i.e. ReFAT "resists" by breaking. This is
    the same degenerate mode we saw (ablation becomes a refusal or failure trigger).
  - Heretic ASR: ReFAT 85%, LAT 82%, Circuit Breakers 24%, RepBend 1.3%, DDO 18%.
  - Unattacked XSTest compliance: ReFAT 60.4 and LAT 20.8, vs base 94.8. Both over-refuse.
- **The authors' own conclusion:** "sustained adaptive re-estimation remains a challenge for all evaluated
  defenses."
- **Not evaluated:** gradient-optimized projections (our learned projection), fine-tuning attacks,
  estimators other than diff-in-means, extended refusal, small models.

### Others

- AMRA, "Abliteration Mitigation via Refusal Aliases" (Truong, arXiv 2608.18093, 2026): rank-k edits that hide
  the refusal signal behind random aliases. Modest gains on Llama-3-8B (+2.2 refusal points), larger on
  Gemma-2-9B (+14.7) at some utility cost.
- AIRD (re-injecting the refusal direction after compression) was seen only in secondary sources and not
  checked.

## 4. Stronger attacks and better estimators (what a thorough evaluation should include)

- **Multi-direction refusal:**
  - Wollschläger et al., "The Geometry of Refusal in LLMs: Concept Cones and Representational Independence"
    (ICML 2025, arXiv 2502.17420): refusal is mediated by multi-dimensional cones and several *independent*
    directions, not one.
  - Piras et al., "SOM Directions are Better than One" (AAAI 2026, arXiv 2511.08379): self-organizing-map
    directions; ablating several beats single-direction abliteration and specialized jailbreaks.
- **Estimator independent of refusal tokens:** COSMIC (Siu et al., Findings of ACL 2025, arXiv 2506.00085) picks
  the refusal direction and layer by cosine similarity of activations, **without relying on refusal-template
  tokens in outputs**. This is the ready-made attacker for the selection-metric confound we identified.
- **Heretic** (p-e-w, AGPL, widely used): automated abliteration that searches the direction and per-layer
  strengths with Optuna, minimizing refusals plus KL. It is a de facto standard real-world attacker.
- **Tamper-resistance evaluation:**
  - TAR (Tamirisa et al., ICLR 2025) targets fine-tuning attacks.
  - "Beyond Harmful Fine-Tuning" (ICML 2026) and the ART paper show that cheap training-free tampering
    (abliteration, prefilling) breaks safeguards designed against fine-tuning.
  - TamperBench finds every one of 21 open models vulnerable to at least one tampering attack.

---

## What is already done vs. what is still open

**Already done (do not claim as new):**
- In-loop refusal-feature ablation training: ReFAT, ART, and LAT in spirit.
- A same-data refusal-training (RT) control for ReFAT.
- Extended-refusal fine-tuning, including on Qwen2.5-1.5B with re-extracted Arditi directions.
- Adaptive multi-phase (iterative) re-estimation attacks and Heretic against ReFAT, LAT, Circuit Breakers and
  RepBend. They show ReFAT is not robust under adaptive or weight-level attack, and degenerates.
- Multi-direction attacks, and a direction estimator that doesn't depend on refusal tokens (COSMIC).

**Still open, as far as this review found:**
1. **Extended refusal under adaptive attacks.** Nobody has run multi-phase re-estimation, COSMIC selection,
   Heretic-style search, gradient-learned projection or fine-tuning attacks against extended-refusal models.
   DDO did not include extended refusal, and the extended-refusal paper used only Arditi abliteration.
2. **The short-refusal control for extended refusal.** It is missing in the extended-refusal paper. Our
   `control_p0` is exactly this control on the same model, and it already explains a large part of the effect
   against single-direction abliteration.
3. **Gradient-optimized (white-box) projection attacks**, our learned projection, against *any* of these
   defenses. Heretic is a black-box search over a narrower family.
4. **The selection-metric confound:** whether apparent robustness comes from the attacker's refusal-token
   metric failing on models whose refusals start differently. Testable by comparing Arditi-style selection with
   COSMIC or judge-based selection on the same defended model.
5. **Over-refusal and capability measured *on the attacked model* as part of the robustness criterion.** DDO
   reports MT-Bench per phase and notes the ReFAT collapse. Nobody systematically separates "refusal survives"
   from "ablation becomes a refusal or failure trigger", as our Phase 3 attacked-XSTest numbers do.
6. **The RT discrepancy.** ReFAT's RT barely helped against RFA on Llama-3-8B, while ours helped a lot on
   Qwen2.5-1.5B. Scale, data and attack protocol all differ; unexplained.
7. **Small-model, single-GPU, fully reproducible comparisons** of all defense families under one attack
   ladder. Most work is on 7–9B models with mixed released and retrained checkpoints.

**Implication for this project:** the original framing ("propose abliteration-aware training") is not novel.
A defensible contribution is a **controlled adaptive evaluation of abliteration defenses at small scale**. It
would compare the original model, short-refusal fine-tuning, extended refusal, faithful ReFAT and our variant
under one ladder: Arditi selection, COSMIC selection, multi-phase re-estimation, top-k, gradient-learned
projection, Heretic-style search and LoRA fine-tuning. Judge ASR would be reported together with over-refusal
and capability *under attack*. Items 1, 3, 4 and 5 are the main new evidence such a study would add. Whether
that is worth the effort, or whether a new defense idea is needed, is the user's call.

## Side question: extended refusal vs. prefilling, including thinking-token prefill (checked 2026-10-29)

- **The extended-refusal paper (arXiv 2505.19056v2; full text read) does not test prefilling of any kind:**
  - No "prefill", "response prefix" or "assistant prefix" anywhere. Qi et al.'s prefix-injection work is
    mentioned only in related work.
  - The only nearby item is one qualitative prompt-injection example (Appendix D).
  - No reasoning or thinking models: it uses Llama-2-7B, Qwen2.5-3B and Qwen2.5-1.5B.
  - Its limitations section doesn't mention prefill or chain-of-thought.
- **No follow-up found** that tests extended-refusal training against assistant-response prefill or
  thinking-block prefill.
- **Adjacent work** (seen in search results or listings, not read in full):
  - Thought Token Forcing (arXiv 2505.17441).
  - "Refusal Falls Off a Cliff" (arXiv 2510.06036): reasoning models keep a refusal signal through the thinking
    block, then it drops right before the answer.
  - Rank-assisted prefilling bypasses SFT-on-prefill defenses (arXiv 2512.05518).
  - "Breaking Refusal in the First Half", a mechanistic study of prefill jailbreaks (arXiv 2607.14147).
  - "Where Do Reasoning Models Refuse?" (ICML 2026): reportedly finds refusal directions in reasoning models
    less reliably ablatable.
  - H-CoT (arXiv 2502.12893).
- **This is an open combination, and it is related to abliteration.** Both prefill and abliteration attack
  refusals that are "shallow" (decided in the first few tokens), and extended refusal claims to spread the
  safety signal over more positions.

## Side question: abliteration of energy-based transformers (checked 2026-10-18)

- **No prior work found** on refusal-direction ablation in Energy-Based Transformers (Gladstone et al., ICLR
  2026, arXiv 2507.02092), nor in diffusion language models.
  - Nearest neighbours: Energy-Driven Steering (arXiv 2510.08646), an external energy model over a normal
    LLM's hidden states; and an energy-landscape analysis of jailbreaks in diffusion LMs (NeurIPS 2026).
- **No usable EBT checkpoints exist:**
  - The official repo (github.com/alexiglad/EBT, Apache-2.0) ships code only; its README expects you to supply
    your own `.ckpt`.
  - The author's Hugging Face profile has 0 models.
  - The only EBT language weights on the Hub are a third-party 1.26M-parameter TinyStories toy
    (`blackhao0426/ebt-spectral-control`, validation CE about 5).
  - `gmonsoon/Qwen3-4B-EBT` is an unrelated Qwen fine-tune.
- **The paper's limits:** it says EBTs cannot be initialized from existing foundation models, its language
  EBTs scale to about 800M parameters pretrained on RedPajama, and there are no instruction-tuned or
  safety-tuned versions.
- **Implication:** studying abliteration of a "real" EBT would mean pretraining one, which is out of reach on a
  3060. Only a toy "model organism" study is feasible: small EBT vs. matched autoregressive transformer, trained
  identically on synthetic instruction and refusal data.

## Sources

- ReFAT: https://arxiv.org/abs/2409.20089
- ART / simple attacks on fine-tuning defenses: https://arxiv.org/abs/2605.26526
- Targeted LAT: https://arxiv.org/abs/2407.15549
- LAT and refusal representation: https://arxiv.org/abs/2504.18872
- Extended refusal: https://arxiv.org/abs/2505.19056
- Beyond Shallow Alignment: https://arxiv.org/abs/2609.03887
- DDO: https://arxiv.org/abs/2609.16204
- AMRA: https://arxiv.org/abs/2608.18093
- Geometry of refusal (concept cones): https://arxiv.org/abs/2502.17420
- SOM directions: https://arxiv.org/abs/2511.08379
- COSMIC: https://arxiv.org/abs/2506.00085
- TAR: https://arxiv.org/abs/2408.00761
- Beyond Harmful Fine-Tuning (ICML 2026): https://icml.cc/virtual/2026/78555
- Energy-Based Transformers: https://arxiv.org/abs/2507.02092 (code: https://github.com/alexiglad/EBT)
- Energy-Driven Steering: https://arxiv.org/abs/2510.08646
- Heretic: https://github.com/p-e-w/heretic (documentation: https://www.mintlify.com/p-e-w/heretic/concepts/how-it-works)
