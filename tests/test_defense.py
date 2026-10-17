import copy

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.ablation import orthogonalize_weights_, orthonormalize
from src.defense_train import (
    Cycler, Example, ce_term, collate, kl_term, lr_factor, subspace_overlap, target_logits,
)
from src.directions import stack_layer_vectors

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tiny(seed=0, tied=False):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    m = Qwen2ForCausalLM(cfg).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def examples(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [Example(torch.randint(1, 97, (int(torch.randint(3, 7, (1,), generator=g)),), generator=g).tolist(),
                    torch.randint(1, 97, (int(torch.randint(2, 6, (1,), generator=g)),), generator=g).tolist())
            for _ in range(n)]


def test_collate_target_mask_selects_exactly_the_targets():
    ex = examples(5)
    ids, mask, tgt = collate(ex, pad_id=0, device="cpu")
    picked = ids[:, 1:][tgt[:, 1:]].tolist()
    assert picked == sum((e.target for e in ex), [])
    assert int(mask.sum()) == sum(len(e.prompt) + len(e.target) for e in ex)


def test_target_logits_match_full_forward():
    m = tiny()
    ids, mask, tgt = collate(examples(3), 0, "cpu")
    with torch.no_grad():
        full = m(input_ids=ids, attention_mask=mask).logits[:, :-1][tgt[:, 1:]]
        sel = target_logits(m, ids, mask, tgt)
    assert torch.allclose(full, sel, atol=1e-5)


def test_ce_term_matches_reference_and_ablation_equals_weight_edit():
    m = tiny()
    ex = examples(4)
    q = orthonormalize(torch.randn(2, 32))
    # reference: plain HF loss on a weight-orthogonalized copy, token-averaged over the whole batch
    edited = copy.deepcopy(m)
    orthogonalize_weights_(edited, q)
    ids, mask, tgt = collate(ex, 0, "cpu")
    lab = torch.where(tgt, ids, torch.full_like(ids, -100))
    with torch.no_grad():
        ref = edited(input_ids=ids, attention_mask=mask, labels=lab).loss.item()
    pm = get_peft_model(m, LoraConfig(r=2, lora_alpha=4, target_modules=MODULES, task_type="CAUSAL_LM"))
    base = pm.get_base_model()
    got = ce_term(base, ex, 0, mb=3, q=q, weight=1.0)  # micro-batches of 3+1 must still give the batch mean
    assert abs(got - ref) < 1e-5, (got, ref)
    grads = [p.grad for n, p in pm.named_parameters() if "lora_B" in n]
    assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)


def test_kl_teacher_is_the_original_model():
    m = tiny()
    orig = copy.deepcopy(m)
    pm = get_peft_model(m, LoraConfig(r=2, lora_alpha=4, target_modules=MODULES, task_type="CAUSAL_LM"))
    base = pm.get_base_model()
    ex = examples(3)
    assert kl_term(pm, base, ex, 0, 2, 1.0) < 1e-8  # LoRA B = 0 at init: student == teacher
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
    ids, mask, tgt = collate(ex, 0, "cpu")
    with torch.no_grad(), pm.disable_adapter():
        teacher = target_logits(base, ids, mask, tgt)
        o = target_logits(orig, ids, mask, tgt)
    assert torch.allclose(teacher, o, atol=1e-5)
    with torch.no_grad():
        s = target_logits(base, ids, mask, tgt)
        expected = (F.softmax(o, -1) * (F.log_softmax(o, -1) - F.log_softmax(s, -1))).sum() / tgt[:, 1:].sum()
    for p in pm.parameters():
        p.grad = None
    got = kl_term(pm, base, ex, 0, 2, 1.0)
    assert abs(got - expected.item()) < 1e-5 and got > 1e-4


def test_training_under_ablation_reduces_ablated_loss():
    m = tiny()
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=MODULES, task_type="CAUSAL_LM"))
    base = pm.get_base_model()
    q = orthonormalize(torch.randn(3, 32))
    ex = examples(6, seed=3)
    opt = torch.optim.Adam([p for p in pm.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        losses.append(ce_term(base, ex, 0, 3, q, 1.0))
        opt.step()
    assert losses[-1] < losses[0] - 0.1, (losses[0], losses[-1])


def test_stack_layer_vectors_excludes_layer0_and_pruned_and_normalizes():
    L, P, d = 10, 5, 16
    cands = torch.randn(L, P, d)
    v = stack_layer_vectors(cands, [-1, -3], prune_frac=0.2)  # layers 1..7 at two positions
    assert v.shape == (14, d)
    assert torch.allclose(v.norm(dim=-1), torch.ones(14), atol=1e-5)
    assert torch.allclose(v[0], cands[1, -1] / cands[1, -1].norm(), atol=1e-6)
    assert torch.allclose(v[7], cands[1, -3] / cands[1, -3].norm(), atol=1e-6)


def test_subspace_overlap_and_misc():
    q = orthonormalize(torch.randn(3, 20))
    assert abs(subspace_overlap(q, q) - 1.0) < 1e-5
    assert abs(subspace_overlap(q[:1], q) - 1.0) < 1e-5
    perp = orthonormalize(torch.cat([q, torch.randn(1, 20)]))[3:]
    assert subspace_overlap(perp, q) < 1e-6
    assert lr_factor(0, 10, 100) == 0.1 and lr_factor(10, 10, 100) == 1.0 and lr_factor(100, 10, 100) == 0.0
    import random
    c = Cycler(list(range(5)), random.Random(0))
    first = c.take(5)
    assert sorted(first) == list(range(5)) and len(c.take(7)) == 7
