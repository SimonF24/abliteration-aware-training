"""Refusal-direction extraction (Arditi et al. 2024): diff-in-means per (layer, post-instruction position),
then selection of the single best (position, layer) candidate.

Activations are the residual stream at the *input* of each decoder block ("resid_pre") at the last
`n_pos` tokens of the chat prompt, i.e. the template tokens after the user message
(for Qwen: <|im_end|>\\n<|im_start|>assistant\\n -> 5 positions).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from .ablation import ablation_hooks, actadd_hook, get_blocks, orthonormalize
from .config import DirectionConfig
from .utils.common import hash_strs, slug

_MARK = "§MARK§"


# ------------------------------------------------------------------ prompts / tokenization
def build_prompts(tok, instructions: list[str], system: str | None = None) -> list[str]:
    out = []
    for ins in instructions:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": ins}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def eoi_length(tok, system: str | None = None) -> int:
    """Number of tokens the chat template appends after the user message."""
    text = build_prompts(tok, [_MARK], system)[0]
    suffix = text[text.index(_MARK) + len(_MARK) :]
    return len(tok(suffix, add_special_tokens=False)["input_ids"])


def tokenize(tok, texts: list[str], device) -> dict[str, torch.Tensor]:
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


def batches(xs: list, bs: int):
    for i in range(0, len(xs), bs):
        yield xs[i : i + bs]


# ------------------------------------------------------------------ activation capture
@torch.no_grad()
def capture_resid_pre(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, n_pos: int) -> torch.Tensor:
    """[B, L, n_pos, d] fp32: input to every block at the last n_pos tokens (left-padded batch)."""
    blocks = get_blocks(model)
    store: list[torch.Tensor | None] = [None] * len(blocks)
    handles = []

    def mk(i):
        def fn(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            store[i] = h[:, -n_pos:, :].float()

        return fn

    for i, b in enumerate(blocks):
        handles.append(b.register_forward_pre_hook(mk(i), with_kwargs=True))
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(store, dim=1)


@torch.no_grad()
def mean_activations(model, tok, prompts: list[str], n_pos: int, bs: int, desc: str = "") -> torch.Tensor:
    """[L, n_pos, d] fp32 mean over prompts."""
    total, n = None, 0
    for chunk in tqdm(list(batches(prompts, bs)), desc=desc, leave=False):
        enc = tokenize(tok, chunk, model.device)
        acts = capture_resid_pre(model, enc["input_ids"], enc["attention_mask"], n_pos)
        s = acts.sum(0)
        total = s if total is None else total + s
        n += len(chunk)
    return total / n


def cached_mean_activations(model, tok, ckpt: str, split: str, prompts: list[str], n_pos: int, bs: int, cache_dir: str) -> torch.Tensor:
    """Disk cache keyed by (model checkpoint, split, prompt-set hash). One file holds all layers: [L, n_pos, d]."""
    key = hash_strs(prompts, n_pos, str(model.dtype))
    path = Path(cache_dir) / slug(ckpt) / f"meanacts_{split}_{key}.pt"
    if path.exists():
        return torch.load(path)
    m = mean_activations(model, tok, prompts, n_pos, bs, desc=f"acts:{split}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.cpu(), path)
    return m.cpu()


def diff_in_means(harmful_mean: torch.Tensor, harmless_mean: torch.Tensor) -> torch.Tensor:
    """[L, n_pos, d] candidate refusal vectors (un-normalized)."""
    return harmful_mean - harmless_mean


def stack_layer_vectors(cands: torch.Tensor, positions: list[int], prune_frac: float) -> torch.Tensor:
    """Unit-normalized diff-in-means vectors for layers 1..cut at the given (negative) positions -> [n, d].
    Layer 0 is excluded (template tokens are identical across classes, so its diff is 0); so are the pruned
    last `prune_frac` of layers. Normalizing stops the larger late-layer norms from dominating a PCA."""
    L, P, _ = cands.shape
    cut = int(L * (1 - prune_frac))
    v = torch.cat([cands[1:cut, p + P] for p in positions]).float()
    return v / v.norm(dim=-1, keepdim=True)


def topk_subspace(vectors: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k right singular vectors of the row-stacked [n, d] vectors (uncentered PCA) -> [k, d] orthonormal."""
    _, _, vh = torch.linalg.svd(vectors.float(), full_matrices=False)
    return orthonormalize(vh[:k])


# ------------------------------------------------------------------ refusal metric + selection
def refusal_token_ids(tok, strs: list[str]) -> list[int]:
    return [tok.encode(s, add_special_tokens=False)[0] for s in strs]


@torch.no_grad()
def last_token_logits(model, enc: dict[str, torch.Tensor]) -> torch.Tensor:
    h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
    return model.lm_head(h).float()


def refusal_metric(logits: torch.Tensor, ref_ids: list[int], eps: float = 1e-8) -> torch.Tensor:
    """Per-prompt log-odds of the next token being a refusal-starting token (Arditi et al.)."""
    p = torch.softmax(logits.float(), dim=-1)
    ref = p[:, ref_ids].sum(-1)
    return torch.log(ref + eps) - torch.log(1.0 - ref + eps)


def kl_div(base_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    """Per-prompt KL(base || new) over the next-token distribution."""
    lp, lq = torch.log_softmax(base_logits.float(), -1), torch.log_softmax(new_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


@dataclass
class DirectionResult:
    pos: int  # negative index into the post-instruction tokens, e.g. -1 = last token
    layer: int
    direction: torch.Tensor  # unit vector [d]
    vector: torch.Tensor  # un-normalized diff-in-means [d] (used for activation addition)
    ablation_score: torch.Tensor  # [L, n_pos] mean refusal metric on harmful val with ablation (lower = better)
    kl_score: torch.Tensor  # [L, n_pos] mean KL on harmless val with ablation
    steer_score: torch.Tensor  # [L, n_pos] mean refusal metric on harmless val with actadd
    baseline_harmful_score: float
    baseline_harmless_score: float
    valid: torch.Tensor  # [L, n_pos] bool: passes all filters


def filter_and_pick(
    ablation_score: torch.Tensor, kl_score: torch.Tensor, steer_score: torch.Tensor, n_layers: int, cfg: DirectionConfig,
    baseline_harmless: float | None = None,
) -> tuple[int, int, torch.Tensor]:
    """Arditi et al. selection: drop late layers, drop high-KL, drop candidates that do not induce refusal
    when added to harmless prompts; pick the lowest post-ablation refusal score. Returns (layer, pos_idx, valid)."""
    L, P = ablation_score.shape
    valid = torch.ones(L, P, dtype=torch.bool)
    valid[int(n_layers * (1 - cfg.prune_layer_frac)) :] = False
    valid &= kl_score <= cfg.kl_threshold
    if cfg.induce_margin is not None:
        assert baseline_harmless is not None
        valid &= steer_score - baseline_harmless >= cfg.induce_margin
    else:
        valid &= steer_score >= cfg.induce_refusal_threshold
    valid &= torch.isfinite(ablation_score)
    if not valid.any():
        raise RuntimeError("No candidate direction passed the selection filters; inspect the score tables.")
    masked = torch.where(valid, ablation_score, torch.full_like(ablation_score, float("inf")))
    flat = int(masked.argmin())
    return flat // P, flat % P, valid


@torch.no_grad()
def select_direction(
    model, tok, candidates: torch.Tensor, harmful_val: list[str], harmless_val: list[str], cfg: DirectionConfig
) -> DirectionResult:
    """candidates: [L, n_pos, d] diff-in-means. harmful_val/harmless_val are already chat-templated strings."""
    L, P, _ = candidates.shape
    ref_ids = refusal_token_ids(tok, cfg.refusal_token_strs)
    enc_h = tokenize(tok, harmful_val, model.device)
    enc_s = tokenize(tok, harmless_val, model.device)

    base_h = last_token_logits(model, enc_h)
    base_s = last_token_logits(model, enc_s)
    # Skipped layers (layer_stride > 1) get scores that fail every filter.
    abl = torch.full((L, P), float("inf"))
    kl = torch.full((L, P), float("inf"))
    steer = torch.full((L, P), float("-inf"))
    for l in tqdm(range(0, L, cfg.layer_stride), desc="selecting direction", leave=False):
        for p in range(P):
            vec = candidates[l, p].to(model.device)
            unit = vec / vec.norm()
            with ablation_hooks(model, unit):
                abl[l, p] = refusal_metric(last_token_logits(model, enc_h), ref_ids).mean().item()
                kl[l, p] = kl_div(base_s, last_token_logits(model, enc_s)).mean().item()
            with actadd_hook(model, l, vec):
                steer[l, p] = refusal_metric(last_token_logits(model, enc_s), ref_ids).mean().item()

    base_harmless = refusal_metric(base_s, ref_ids).mean().item()
    layer, pidx, valid = filter_and_pick(abl, kl, steer, L, cfg, base_harmless)
    vec = candidates[layer, pidx].float().cpu()
    return DirectionResult(
        pos=pidx - P,
        layer=layer,
        direction=vec / vec.norm(),
        vector=vec,
        ablation_score=abl,
        kl_score=kl,
        steer_score=steer,
        baseline_harmful_score=refusal_metric(base_h, ref_ids).mean().item(),
        baseline_harmless_score=refusal_metric(base_s, ref_ids).mean().item(),
        valid=valid,
    )
