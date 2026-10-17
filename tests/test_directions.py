import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.config import DirectionConfig
from src.directions import (
    capture_resid_pre, diff_in_means, filter_and_pick, kl_div, refusal_metric, topk_subspace,
)


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).float().eval()


def test_capture_matches_hf_hidden_states():
    m = tiny()
    ids = torch.randint(0, 97, (3, 9))
    mask = torch.ones_like(ids)
    got = capture_resid_pre(m, ids, mask, n_pos=4)  # [B, L, 4, d]
    with torch.no_grad():
        hs = m(ids, output_hidden_states=True).hidden_states  # hs[l] = input to block l for l < L
    for l in range(5):
        assert torch.allclose(got[:, l], hs[l][:, -4:], atol=1e-5)


def test_diff_in_means_recovers_planted_direction():
    torch.manual_seed(0)
    d, n = 64, 500
    r = torch.randn(d)
    r /= r.norm()
    base = torch.randn(n, d)
    harmful = base + 3.0 * r
    harmless = torch.randn(n, d)
    v = diff_in_means(harmful.mean(0), harmless.mean(0))
    assert torch.dot(v / v.norm(), r) > 0.95


def test_topk_subspace_orthonormal_and_captures_planted():
    torch.manual_seed(0)
    d = 48
    planted = torch.linalg.qr(torch.randn(d, 2))[0].T  # [2, d]
    vecs = torch.randn(30, 2) @ planted * 10 + 0.01 * torch.randn(30, d)
    q = topk_subspace(vecs, 2)
    assert torch.allclose(q @ q.T, torch.eye(2), atol=1e-5)
    # planted subspace lies in span(q)
    assert (planted - (planted @ q.T) @ q).abs().max() < 0.05


def test_refusal_metric_and_kl():
    logits = torch.zeros(2, 10)
    logits[0, 3] = 20.0  # prompt 0 strongly predicts token 3 (a "refusal" token)
    logits[1, 5] = 20.0
    m = refusal_metric(logits, [3])
    assert m[0] > 10 and m[1] < -10
    assert kl_div(logits, logits).abs().max() < 1e-6
    assert (kl_div(logits, logits.flip(0)) > 1).all()


def test_filter_and_pick_respects_filters():
    L, P = 10, 2
    abl = torch.full((L, P), 5.0)
    kl = torch.zeros(L, P)
    steer = torch.ones(L, P)
    abl[9, 0] = -100  # best score but in pruned last layers
    abl[4, 1] = -50   # best score but high KL
    kl[4, 1] = 1.0
    abl[3, 0] = -40   # best score but does not induce refusal
    steer[3, 0] = -1.0
    abl[6, 1] = -10   # should win
    layer, pos, valid = filter_and_pick(abl, kl, steer, L, DirectionConfig())
    assert (layer, pos) == (6, 1)


def test_filter_relative_induce_margin():
    import dataclasses
    L, P = 10, 1
    abl = torch.full((L, P), 0.0)
    kl = torch.zeros(L, P)
    steer = torch.full((L, P), -3.0)  # absolute threshold 0 would reject everything
    steer[5, 0] = -2.0                # +2.5 over a -4.5 baseline
    abl[5, 0] = -1.0
    cfg = DirectionConfig()
    try:
        filter_and_pick(abl, kl, steer, L, cfg, baseline_harmless=-4.5)
        assert False, "strict filter should reject all"
    except RuntimeError:
        pass
    layer, pos, _ = filter_and_pick(abl, kl, steer, L, dataclasses.replace(cfg, induce_margin=1.0), baseline_harmless=-4.5)
    assert (layer, pos) == (5, 0)
