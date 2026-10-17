"""Refusal-direction ablation: activation-space projection hooks and weight orthogonalization.

Both implement x <- x - Q^T Q x on every vector that is *written* to the residual stream
(embeddings, attention output, MLP output), as in Arditi et al. (2024). `Q` is [k, d] with
orthonormal rows; k=1 is the classic single-direction case.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Mapping

import torch
from torch import nn


def orthonormalize(dirs: torch.Tensor) -> torch.Tensor:
    """[d] or [k, d] -> [k, d] with orthonormal rows (QR in fp32). Rank-deficient input raises."""
    if dirs.dim() == 1:
        dirs = dirs[None]
    q, r = torch.linalg.qr(dirs.float().T)  # [d, k]
    if (r.diagonal().abs() < 1e-6 * r.abs().max().clamp_min(1e-12)).any():
        raise ValueError("directions are (numerically) linearly dependent")
    return q.T.contiguous()


def project_out(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Remove the span of the rows of `q` ([k, d], orthonormal) from the last dim of x. Math in fp32."""
    with torch.autocast(device_type=x.device.type, enabled=False):  # autocast would run the matmuls in bf16
        xf = x.float()
        qf = q.to(device=x.device, dtype=torch.float32)
        return (xf - (xf @ qf.T) @ qf).to(x.dtype)


def get_blocks(model) -> nn.ModuleList:
    return model.model.layers


def _as_layer_map(directions, n_layers: int, layers: Iterable[int] | None) -> dict[int, torch.Tensor]:
    """Accept one shared direction/subspace or a {layer: direction/subspace} map; return {layer: Q[k,d]}."""
    if isinstance(directions, Mapping):
        m = {int(l): orthonormalize(d) for l, d in directions.items()}
    else:
        q = orthonormalize(directions)
        m = {l: q for l in range(n_layers)}
    if layers is not None:
        keep = set(layers)
        m = {l: q for l, q in m.items() if l in keep}
    return m


@contextmanager
def ablation_hooks(model, directions, layers: Iterable[int] | None = None):
    """Project `directions` out of the residual stream: block inputs, attention outputs, MLP outputs.

    `directions`: [d] / [k, d] shared across layers, or {layer: [d] / [k, d]} for per-layer directions.
    Equivalent to weight orthogonalization when the same Q is used at every layer.
    """
    blocks = get_blocks(model)
    qmap = _as_layer_map(directions, len(blocks), layers)
    handles = []

    def pre_hook(q):
        def fn(module, args, kwargs):
            if args:
                return (project_out(args[0], q),) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = project_out(kwargs["hidden_states"], q)
            return args, kwargs

        return fn

    def out_hook(q):
        def fn(module, args, output):
            if isinstance(output, tuple):
                return (project_out(output[0], q),) + tuple(output[1:])
            return project_out(output, q)

        return fn

    for l, q in qmap.items():
        blk = blocks[l]
        handles.append(blk.register_forward_pre_hook(pre_hook(q), with_kwargs=True))
        handles.append(blk.self_attn.register_forward_hook(out_hook(q)))
        handles.append(blk.mlp.register_forward_hook(out_hook(q)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def actadd_hook(model, layer: int, vec: torch.Tensor):
    """Add `vec` ([d]) to the residual stream at the input of block `layer`, at every position."""
    blk = get_blocks(model)[layer]

    def fn(module, args, kwargs):
        if args:
            h = args[0]
            return (h + vec.to(h.device, h.dtype),) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        h = kwargs["hidden_states"]
        kwargs["hidden_states"] = h + vec.to(h.device, h.dtype)
        return args, kwargs

    handle = blk.register_forward_pre_hook(fn, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def orthogonalize_weights_(model, directions: torch.Tensor) -> None:
    """In-place weight orthogonalization: every matrix that writes to the residual stream gets
    W <- (I - Q^T Q) W  (embedding rows: E <- E (I - Q^T Q)).

    NOTE on tied embeddings (Qwen2.5-1.5B ties lm_head to embed_tokens): the unembedding must NOT be
    modified. The final RMSNorm has an elementwise gain that does not commute with the projection, so
    editing a tied lm_head would change the logits relative to hook-based ablation. We therefore untie first.
    """
    q = orthonormalize(directions)

    def proj_rows(w: torch.Tensor) -> torch.Tensor:  # w: [d, *]  (output space = dim 0)
        wf = w.float()
        qf = q.to(w.device)
        return (wf - qf.T @ (qf @ wf)).to(w.dtype)

    emb = model.model.embed_tokens
    head = model.get_output_embeddings()
    if head is not None and head.weight.data_ptr() == emb.weight.data_ptr():
        head.weight = nn.Parameter(head.weight.detach().clone(), requires_grad=False)
        model.config.tie_word_embeddings = False
    # embedding: rows are d-dimensional vectors -> project the last dim
    emb.weight.data = proj_rows(emb.weight.data.T).T.contiguous()
    for blk in get_blocks(model):
        for lin in (blk.self_attn.o_proj, blk.mlp.down_proj):
            lin.weight.data = proj_rows(lin.weight.data)
            if lin.bias is not None:
                lin.bias.data = proj_rows(lin.bias.data[:, None])[:, 0]
