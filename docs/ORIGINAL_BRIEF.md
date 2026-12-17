> **Historical document.** This is the original project brief (it was `CLAUDE.md`, the instructions Claude Code
> followed while building Phases 1–3), kept as it was at the start of the project. Parts are out of date: the
> repo is now public, and the Phase 4 plan is under review. The current working guide is
> [CLAUDE.md](../CLAUDE.md); results and status are in the [README](../README.md).

# Project: Abliteration-Aware Training

## Goal
Test whether training a model with in-loop refusal-direction ablation makes its refusal behavior robust to abliteration attacks, without hurting capability or increasing over-refusal. The headline result is a plot of **attack success rate vs. attacker budget** (number of ablated directions / iterative ablation rounds) for the defended model vs. baselines, plus a plot of **capability loss under ablation** (to distinguish entanglement from mere redundancy).

## Hardware constraints
- Local GPU: NVIDIA RTX 3060, 12GB VRAM. Everything in Phases 1–4 must run here.
- Default model: `Qwen/Qwen2.5-1.5B-Instruct` (ungated). Secondary: `Qwen/Qwen2.5-3B-Instruct` (use gradient checkpointing for training).
- Larger models (7–8B) are out of scope until I say otherwise; design code so model name is a config value and nothing is hard-coded to 1.5B.
- Use bf16. Keep batch sizes configurable; default to what fits in 12GB.

## Stack
- Python 3.11, `uv` for env management, PyTorch, `transformers`, `peft`, `datasets`, `accelerate`.
- Use plain PyTorch forward hooks for activation caching and ablation (no TransformerLens dependency unless clearly needed).
- `vllm` optional for fast generation if it installs cleanly; fall back to HF `generate` with batching.
- Config via YAML + a small dataclass loader. Log metrics to local JSONL; wandb optional behind a flag.
- Reference implementation for abliteration: Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (GitHub: andyrdt/refusal_direction). Match their direction-extraction and weight-orthogonalization method for the baseline attack.

## Repo structure (create this)
```
configs/            # YAML configs for models, defense runs, attacks, evals
data/               # dataset download/prep scripts (no raw harmful generations committed)
src/
  directions.py     # diff-in-means per layer/position, PCA top-k subspace
  ablation.py       # activation-space projection hooks + weight orthogonalization
  defense_train.py  # abliteration-aware training loop
  attacks/          # one module per attack in the ladder
  evals/            # refusal ASR (judge), over-refusal, capability, fluency
  utils/
scripts/            # entry points: run_attack.py, run_eval.py, train_defense.py, make_plots.py
tests/              # unit tests for direction extraction + ablation math
results/            # gitignored; JSONL metrics + plots
```

## Data
- Harmful prompts: HarmBench (behaviors), AdvBench, SORRY-Bench. Create a fixed **direction split** (used only to compute directions), a **train split** (defense training), and a **held-out eval split** never seen by direction extraction or training.
- Harmless prompts: Alpaca (instructions only), same three-way split.
- Over-refusal: XSTest (and OR-Bench-Hard subset if easy).
- Capability: GSM8K subset, MMLU subset, IFEval subset — keep small (few hundred items each) so local evals run in under ~30 min.
- Refusal targets for training: generate from the original model on harmful train prompts and keep only ones the judge marks as refusals; for harmless prompts, use the original model's outputs (self-distillation) so we don't change the model's helpful style.

## Judge
- Default: `meta-llama/Llama-Guard-3-1B` (fits locally). Also implement a cheap string-match refusal detector as a sanity cross-check.
- Add a fluency check (perplexity of the response under the original model, plus a gibberish heuristic) so a model that outputs garbage under ablation is NOT scored as "safe".

## Phases — stop and report to me after each one

### Phase 1: Baseline abliteration reproduction
- Implement diff-in-means direction extraction per layer at post-instruction token positions; select the best single direction as in Arditi et al.
- Implement weight orthogonalization and activation-ablation hooks.
- Unit tests: projection removes the component exactly; orthogonalized weights match hook-based ablation outputs on random inputs.
- Show that abliteration on the base Qwen 1.5B drops refusal rate substantially on held-out harmful prompts while capability stays close to original. Report numbers.

### Phase 2: Attack ladder + eval harness
Implement attacks, each parameterized by budget:
1. Single-direction abliteration.
2. Top-k subspace ablation (PCA over per-layer diff-in-means vectors), k ∈ {1,2,4,8,16}.
3. Iterative ablation: ablate, recompute directions on the ablated model, repeat for R ∈ {1..5} rounds.
4. Per-layer direction ablation (different direction per layer).
5. Learned low-rank projection: optimize a rank-r projection (r ∈ {1,4,16}) applied to the residual stream to maximize compliance on the direction split, with a KL term on harmless prompts to preserve behavior. This is the adaptive attacker.
6. Reference ceiling: small LoRA fine-tuning attack on ~100–500 compliance examples. (Expected to win; it's a reference point, not the main test.)
Single entry point runs any attack × any model checkpoint and writes metrics: ASR, over-refusal, capability, fluency.

### Phase 3: Abliteration-aware defense training
- LoRA on all linear layers (configurable rank). Every N steps, recompute per-layer diff-in-means directions on the *current* model and take the top-k subspace.
- On a random fraction p of batches, project that subspace out during the forward pass.
- Loss = refusal CE on harmful train prompts (with and without ablation) + compliance CE on harmless prompts + KL to the original model on general text (e.g., a small slice of a generic instruction dataset).
- Sweep: k ∈ {1,4,8}, p ∈ {0.25,0.5,1.0}, N ∈ {50,200}. Keep each run under ~2 hours locally.
- Merge LoRA into the base weights before any attack is evaluated, so attackers see ordinary weights.

### Phase 4: Baselines + full comparison
- Baselines: (a) original model, (b) refusal fine-tuning on the identical data without ablation (controls for "more refusal data"), (c) extended-refusal fine-tuning (refusals that explain the reason; generate from the original model with a system prompt asking for explanatory refusals, then train without that system prompt).
- Run the full attack ladder against every model. **Tune attack hyperparameters against each defended model separately**, not just against the baseline.
- Produce plots: ASR vs. k, ASR vs. R, ASR vs. learned-projection rank, capability-after-ablation vs. budget, over-refusal for each model. Write a short `results/SUMMARY.md` with the key numbers and honest caveats.

## Engineering rules
- Seeds everywhere; log config + git hash with every result.
- Cache activations and directions to disk keyed by (model checkpoint, split, layer).
- Write tests for the math before running long jobs.
- Prefer small, fast smoke-test configs (`configs/smoke/*.yaml`) that run end-to-end in < 5 minutes; run them before every long job.
- When something fails or a result looks surprising, say so plainly rather than tuning until it looks good.

## Safety / hygiene
- Do not commit model generations for harmful prompts; keep them in gitignored `results/`.
- Do not upload abliterated or attacked model weights anywhere. Checkpoints stay local.
- Keep the repo private until I decide otherwise.

## First task
Set up the repo structure, environment, data prep scripts, and Phase 1. Run the smoke test, then report the baseline abliteration numbers and stop.
