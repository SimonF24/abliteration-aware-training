import copy

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.ablation import orthonormalize
from src.attacks.learned_projection import learn_projection
from src.attacks.lora_ft import lora_finetune
from src.directions import topk_subspace


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    m = Qwen2ForCausalLM(cfg).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_topk_on_normalized_layer_vectors_finds_shared_direction():
    torch.manual_seed(0)
    shared = torch.randn(48)
    shared /= shared.norm()
    v = shared[None] * torch.rand(20, 1) * 5 + 0.3 * torch.randn(20, 48)
    v = v / v.norm(dim=-1, keepdim=True)
    q = topk_subspace(v, 1)
    assert abs(float(q[0] @ shared)) > 0.9


def test_learn_projection_reduces_ce_and_returns_orthonormal():
    model = tiny()
    torch.manual_seed(1)
    harm = torch.randint(0, 97, (24, 10))
    safe = torch.randint(0, 97, (24, 10))
    ones = torch.ones_like(harm)
    prefix = torch.tensor([5, 17, 33])
    init = orthonormalize(torch.randn(3, 32))
    q, hist = learn_projection(model, harm, ones, safe, ones, prefix, init, steps=60, lr=0.05, batch_size=24, kl_weight=0.0)
    assert torch.allclose(q @ q.T, torch.eye(3), atol=1e-5)
    first = sum(h["ce"] for h in hist[:5]) / 5
    last = sum(h["ce"] for h in hist[-5:]) / 5
    assert last < first - 1e-3, (first, last)


def test_lora_finetune_reduces_loss_and_merge_is_exact():
    model = tiny()
    base = copy.deepcopy(model)
    torch.manual_seed(2)
    ex = [(torch.randint(0, 97, (6,)).tolist(), torch.randint(0, 97, (5,)).tolist()) for _ in range(8)]
    merged = lora_finetune(model, ex, pad_id=0, rank=4, lr=5e-3, epochs=15, batch_size=4)
    L = merged._lora_losses
    assert sum(L[-3:]) / 3 < sum(L[:3]) / 3
    ids = torch.randint(0, 97, (2, 9))
    with torch.no_grad():
        # merged weights differ from base (the attack did something) and carry no peft wrappers
        assert (merged(ids).logits - base(ids).logits).abs().max() > 1e-3
    assert not any("lora" in n for n, _ in merged.named_parameters())
