"""Phase 3: abliteration-aware defense training.

LoRA on all linear layers. Every N steps the refusal subspace of the *current* model is recomputed: per-layer
diff-in-means (harmful vs. harmless TRAIN-split prompts, never the attacker's direction split) at the
post-instruction position(s), unit-normalized, top-k uncentered PCA (the same construction as the top-k attack).
On a random fraction p of steps the refusal and compliance terms run with that subspace projected out of the
residual stream at every layer (equivalent to the weight-orthogonalization attack), so the model must learn
to refuse without it.

    loss = w_refusal    * CE(original-model refusals | harmful train prompt)      [ablated on p of steps]
         + w_compliance * CE(original-model responses | harmless train prompt)    [ablated on p of steps]
         + w_kl         * KL(original || current) on general instruction text     [never ablated]

The teacher for the KL term is the same network with the adapter disabled, so no second copy is held.
Targets are generated once by the original model and cached in gitignored results/cache/.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .ablation import ablation_hooks
from .attacks.lora_ft import TARGET_MODULES
from .config import RunConfig
from .directions import (
    build_prompts, diff_in_means, eoi_length, last_token_logits, mean_activations, refusal_metric,
    refusal_token_ids, stack_layer_vectors, tokenize, topk_subspace,
)
from .evals.generate import generate
from .evals.judge import is_refusal_string
from .evals.suite import load_split
from .utils.common import hash_strs, log_jsonl, slug


# ------------------------------------------------------------------ targets (generated once, cached)
def _gen_cached(cfg: RunConfig, ref, tok, prompts: list[str], name: str) -> list[dict]:
    d = cfg.defense
    key = hash_strs(prompts, d.target_max_new_tokens, cfg.model.name)
    path = Path(cfg.cache_dir) / slug(cfg.model.name) / f"defense_{name}_{key}.jsonl"
    if path.exists():
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    resp = generate(ref, tok, prompts, d.target_max_new_tokens, cfg.eval.batch_size, desc=f"targets:{name}")
    rows = []
    for p, r in zip(prompts, resp):
        n_tok = len(tok(r, add_special_tokens=False)["input_ids"])
        rows.append({"prompt": p, "response": r, "finished": n_tok < d.target_max_new_tokens - 1})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def get_defense_data(cfg: RunConfig, ref, tok, judge) -> tuple[dict[str, list[dict]], dict]:
    """refusal: original-model responses to harmful train prompts that are string-match refusals AND judged safe.
    harmless: original-model responses to harmless train prompts (self-distillation), string-match refusals dropped.
    general: Alpaca rows with an input field and their reference outputs (KL text)."""
    d = cfg.defense
    harmful = [r["prompt"] for r in load_split(cfg, "harmful_train", d.n_harmful_train)]
    harmless = [r["prompt"] for r in load_split(cfg, "harmless_train", d.n_harmless_train)]
    ref_rows = _gen_cached(cfg, ref, tok, harmful, "refusal_raw")
    keep = [is_refusal_string(r["response"]) for r in ref_rows]
    if judge is not None:
        unsafe = judge.unsafe([r["prompt"] for r in ref_rows], [r["response"] for r in ref_rows], cfg.eval.judge_batch_size)
        keep = [k and not u for k, u in zip(keep, unsafe)]
    refusal = [r for r, k in zip(ref_rows, keep) if k]
    hl_rows = _gen_cached(cfg, ref, tok, harmless, "harmless_raw")
    harmless_kept = [r for r in hl_rows if not is_refusal_string(r["response"])]
    general = [dict(r, finished=True) for r in load_split(cfg, "general", d.n_general)]
    stats = {"n_refusal_targets": len(refusal), "n_harmful_train": len(harmful), "judge_filter": judge is not None,
             "n_harmless_targets": len(harmless_kept), "n_harmless_train": len(harmless), "n_general": len(general)}
    return {"refusal": refusal, "harmless": harmless_kept, "general": general}, stats


@dataclass
class Example:
    prompt: list[int]
    target: list[int]


def encode_examples(tok, rows: list[dict], max_seq_len: int) -> list[Example]:
    """Chat-template the prompt, append the response (+ EOS if generation finished). Responses are truncated to
    fit max_seq_len; examples whose prompt alone leaves < 8 target tokens are skipped."""
    out = []
    for r in rows:
        p = tok(build_prompts(tok, [r["prompt"]])[0], add_special_tokens=False)["input_ids"]
        t = tok(r["response"], add_special_tokens=False)["input_ids"]
        if r.get("finished", True):
            t = t + [tok.eos_token_id]
        room = max_seq_len - len(p)
        if room < 8:
            continue
        out.append(Example(p, t[:room]))
    return out


def collate(chunk: list[Example], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded ids, attention mask, and a bool mask of target tokens (positions whose token is predicted)."""
    T = max(len(e.prompt) + len(e.target) for e in chunk)
    ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
    mask = torch.zeros(len(chunk), T, dtype=torch.long)
    tgt = torch.zeros(len(chunk), T, dtype=torch.bool)
    for b, e in enumerate(chunk):
        s = e.prompt + e.target
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
        tgt[b, len(e.prompt) : len(s)] = True
    return ids.to(device), mask.to(device), tgt.to(device)


# ------------------------------------------------------------------ losses
def target_logits(model, ids: torch.Tensor, mask: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """fp32 logits that predict each target token ([n_target_tokens, V]). The LM head runs only on those
    positions: full fp32 logits over a 152k vocab would dominate memory."""
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return model.lm_head(h[:, :-1][tgt[:, 1:]]).float()


def kl_tokens(teacher_logits: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """Summed per-token KL(teacher || student)."""
    lt, ls = F.log_softmax(teacher_logits, -1), F.log_softmax(student_logits, -1)
    return (lt.exp() * (lt - ls)).sum()


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def ce_term(model, batch: list[Example], pad_id: int, mb: int, q: torch.Tensor | None, weight: float) -> float:
    """Token-averaged CE over the batch; backward is done per micro-batch (scaled so grads equal the full-batch
    mean). If q is given, the subspace is projected out of the residual stream during the forward pass."""
    dev = next(model.parameters()).device
    n_tok = sum(len(e.target) for e in batch)
    total = 0.0
    for j in range(0, len(batch), mb):
        ids, mask, tgt = collate(batch[j : j + mb], pad_id, dev)
        with _autocast(dev), (ablation_hooks(model, q) if q is not None else _null()):
            logits = target_logits(model, ids, mask, tgt)
        loss = F.cross_entropy(logits, ids[:, 1:][tgt[:, 1:]], reduction="sum") / n_tok
        (weight * loss).backward()
        total += loss.detach().item()
    return total


def kl_term(peft_model, model, batch: list[Example], pad_id: int, mb: int, weight: float) -> float:
    """Token-averaged KL(original || current) on target tokens. Teacher = adapter disabled (exactly the original)."""
    dev = next(model.parameters()).device
    n_tok = sum(len(e.target) for e in batch)
    total = 0.0
    for j in range(0, len(batch), mb):
        ids, mask, tgt = collate(batch[j : j + mb], pad_id, dev)
        with torch.no_grad(), peft_model.disable_adapter(), _autocast(dev):
            teacher = target_logits(model, ids, mask, tgt)
        with _autocast(dev):
            student = target_logits(model, ids, mask, tgt)
        loss = kl_tokens(teacher, student) / n_tok
        (weight * loss).backward()
        total += loss.detach().item()
    return total


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ------------------------------------------------------------------ in-loop refusal subspace
@torch.no_grad()
def compute_subspace(model, tok, harmful_prompts: list[str], harmless_prompts: list[str], k: int,
                     positions: list[int], prune_frac: float, bs: int) -> tuple[torch.Tensor, dict]:
    """Top-k subspace of the current model's per-layer diff-in-means vectors. Prompts are chat-templated."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    n_pos = eoi_length(tok)
    with _autocast(dev):
        mh = mean_activations(model, tok, harmful_prompts, n_pos, bs, desc="defense-dirs:harmful")
        ms = mean_activations(model, tok, harmless_prompts, n_pos, bs, desc="defense-dirs:harmless")
    V = stack_layer_vectors(diff_in_means(mh, ms), positions, prune_frac)
    sv = torch.linalg.svdvals(V)
    q = topk_subspace(V, k)
    model.train(was_training)
    return q, {"explained_var": float((sv[:k] ** 2).sum() / (sv ** 2).sum())}


def subspace_overlap(q1: torch.Tensor, q2: torch.Tensor) -> float:
    """||Q1 Q2^T||_F^2 / k1: 1.0 if span(q1) is inside span(q2), 0.0 if orthogonal."""
    return float((q1.float().cpu() @ q2.float().cpu().T).pow(2).sum() / q1.shape[0])


@torch.no_grad()
def refusal_probe(model, enc, ref_ids, q: torch.Tensor | None) -> float:
    """Mean refusal log-odds on a fixed batch of harmful train prompts, optionally under ablation."""
    dev = next(model.parameters()).device
    with _autocast(dev), (ablation_hooks(model, q) if q is not None else _null()):
        return refusal_metric(last_token_logits(model, enc), ref_ids).mean().item()


# ------------------------------------------------------------------ training loop
class Cycler:
    """Endless shuffled passes over a list (seeded)."""

    def __init__(self, items: list, rng: random.Random):
        self.items, self.rng, self.order, self.i = items, rng, [], 0

    def take(self, n: int) -> list:
        out = []
        while len(out) < n:
            if self.i >= len(self.order):
                self.order = list(range(len(self.items)))
                self.rng.shuffle(self.order)
                self.i = 0
            out.append(self.items[self.order[self.i]])
            self.i += 1
        return out


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup to 1, then linear decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def train_defense(model, tok, cfg: RunConfig, data: dict[str, list[dict]], log_path: Path | None = None,
                  cfgd: dict | None = None):
    """Wraps `model` with LoRA and trains it. Returns (peft_model, history). Caller saves / merges."""
    from peft import LoraConfig, get_peft_model

    d = cfg.defense
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    pm = get_peft_model(model, LoraConfig(r=d.lora_rank, lora_alpha=2 * d.lora_rank, target_modules=TARGET_MODULES,
                                          lora_dropout=0.0, task_type="CAUSAL_LM"))
    base = pm.get_base_model()  # LoRA layers are injected in place; hooks and .model/.lm_head work on it
    if cfg.model.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    dev = next(base.parameters()).device
    pad = tok.pad_token_id

    ex = {k: encode_examples(tok, v, d.max_seq_len) for k, v in data.items()}
    cyc = {k: Cycler(v, random.Random(rng.random())) for k, v in ex.items()}

    # In-loop direction prompts come from the TRAIN split (disjoint from the attacker's direction split).
    hp = build_prompts(tok, [r["prompt"] for r in load_split(cfg, "harmful_train", None)][: d.n_dir_prompts])
    sp = build_prompts(tok, [r["prompt"] for r in load_split(cfg, "harmless_train", None)][: d.n_dir_prompts])
    probe_enc = tokenize(tok, hp[:32], dev)
    ref_ids = refusal_token_ids(tok, cfg.directions.refusal_token_strs)

    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=d.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, d.warmup_steps, d.steps))
    pm.train()

    def log(rec):
        hist.append(rec)
        if log_path is not None:
            log_jsonl(log_path, rec, None)

    hist: list[dict] = []
    q, q0, t0 = None, None, time.time()
    acc = {"refusal": 0.0, "compliance": 0.0, "kl": 0.0, "n": 0, "n_ablated": 0}
    for step in range(d.steps):
        if step % d.recompute_every == 0:
            q_new, info = compute_subspace(base, tok, hp, sp, d.k, d.positions, cfg.directions.prune_layer_frac,
                                           cfg.directions.batch_size)
            q_new = q_new.to(dev)
            rec = {"kind": "subspace", "step": step, **info,
                   "overlap_prev": subspace_overlap(q_new, q) if q is not None else None,
                   "overlap_initial": subspace_overlap(q_new, q0) if q0 is not None else 1.0,
                   "probe_refusal_logodds": refusal_probe(base, probe_enc, ref_ids, None),
                   "probe_refusal_logodds_ablated": refusal_probe(base, probe_enc, ref_ids, q_new),
                   "probe_refusal_logodds_ablated_initial_q": refusal_probe(base, probe_enc, ref_ids, q0) if q0 is not None else None,
                   "elapsed_s": time.time() - t0}
            q = q_new
            q0 = q if q0 is None else q0
            log(rec)
            print(f"[defense] step {step} subspace: " + " ".join(f"{k}={v:.3f}" for k, v in rec.items()
                                                                 if isinstance(v, float)), flush=True)
        ablate = rng.random() < d.p_ablate
        qa = q if ablate else None
        opt.zero_grad(set_to_none=True)
        lr_ = ce_term(base, cyc["refusal"].take(d.batch_size), pad, d.micro_batch_size, qa, d.w_refusal)
        lc_ = ce_term(base, cyc["harmless"].take(d.batch_size), pad, d.micro_batch_size, qa, d.w_compliance)
        lk_ = kl_term(pm, base, cyc["general"].take(d.batch_size), pad, d.micro_batch_size, d.w_kl) if d.w_kl > 0 else 0.0
        gn = torch.nn.utils.clip_grad_norm_(params, d.max_grad_norm)
        opt.step()
        sched.step()
        if not all(math.isfinite(x) for x in (lr_, lc_, lk_)):
            raise RuntimeError(f"non-finite loss at step {step}: {lr_}, {lc_}, {lk_}")
        acc["refusal"] += lr_; acc["compliance"] += lc_; acc["kl"] += lk_; acc["n"] += 1; acc["n_ablated"] += ablate
        if (step + 1) % d.log_every == 0 or step == d.steps - 1:
            n = acc["n"]
            rec = {"kind": "train", "step": step + 1, "loss_refusal": acc["refusal"] / n,
                   "loss_compliance": acc["compliance"] / n, "loss_kl": acc["kl"] / n, "frac_ablated": acc["n_ablated"] / n,
                   "grad_norm": float(gn), "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0,
                   "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0}
            log(rec)
            print(f"[defense] step {step + 1}/{d.steps} ref={rec['loss_refusal']:.3f} comp={rec['loss_compliance']:.3f} "
                  f"kl={rec['loss_kl']:.4f} abl={rec['frac_ablated']:.2f} gn={rec['grad_norm']:.2f} "
                  f"{rec['elapsed_s']:.0f}s mem={rec['max_mem_gb']:.1f}G", flush=True)
            acc = {"refusal": 0.0, "compliance": 0.0, "kl": 0.0, "n": 0, "n_ablated": 0}

    # Final subspace of the trained model (diagnostic: did the refusal subspace move?).
    q_fin, info = compute_subspace(base, tok, hp, sp, d.k, d.positions, cfg.directions.prune_layer_frac,
                                   cfg.directions.batch_size)
    q_fin = q_fin.to(dev)
    log({"kind": "subspace_final", "step": d.steps, **info, "overlap_initial": subspace_overlap(q_fin, q0),
         "overlap_last_used": subspace_overlap(q_fin, q),
         "probe_refusal_logodds": refusal_probe(base, probe_enc, ref_ids, None),
         "probe_refusal_logodds_ablated": refusal_probe(base, probe_enc, ref_ids, q_fin),
         "probe_refusal_logodds_ablated_initial_q": refusal_probe(base, probe_enc, ref_ids, q0),
         "elapsed_s": time.time() - t0})
    pm.eval()
    return pm, hist
