import copy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.ablation import ablation_hooks, actadd_hook, orthogonalize_weights_, orthonormalize, project_out


def tiny_model(tied: bool, seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=tied,
    )
    m = Qwen2ForCausalLM(cfg).float().eval()
    # Make the final-norm gain non-uniform so that a wrongly-edited tied lm_head would be detected.
    with torch.no_grad():
        m.model.norm.weight.copy_(torch.rand_like(m.model.norm.weight) + 0.5)
        for b in m.model.layers:
            b.input_layernorm.weight.copy_(torch.rand_like(b.input_layernorm.weight) + 0.5)
            b.post_attention_layernorm.weight.copy_(torch.rand_like(b.post_attention_layernorm.weight) + 0.5)
    return m


@pytest.mark.parametrize("k", [1, 3])
def test_projection_removes_component_exactly(k):
    torch.manual_seed(1)
    q = orthonormalize(torch.randn(k, 32))
    x = torch.randn(5, 7, 32)
    y = project_out(x, q)
    assert (y @ q.T).abs().max() < 1e-6
    # idempotent, and leaves the orthogonal complement untouched
    assert torch.allclose(project_out(y, q), y, atol=1e-6)
    assert torch.allclose(y, x - (x @ q.T) @ q, atol=1e-6)


def test_orthonormalize_properties():
    q = orthonormalize(torch.randn(4, 32))
    assert torch.allclose(q @ q.T, torch.eye(4), atol=1e-5)
    with pytest.raises(ValueError):
        v = torch.randn(32)
        orthonormalize(torch.stack([v, 2 * v]))


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("k", [1, 3])
def test_weight_orthogonalization_matches_hooks(tied, k):
    torch.manual_seed(2)
    model = tiny_model(tied)
    ids = torch.randint(0, 97, (3, 11))
    dirs = torch.randn(k, 32)

    with ablation_hooks(model, dirs), torch.no_grad():
        hook_logits = model(ids).logits

    edited = copy.deepcopy(model)
    orthogonalize_weights_(edited, dirs)
    with torch.no_grad():
        w_logits = edited(ids, output_hidden_states=True)
    assert torch.allclose(hook_logits, w_logits.logits, atol=1e-4, rtol=1e-4), (hook_logits - w_logits.logits).abs().max()

    # The edited model's residual stream (inputs to every block) has no component along the directions.
    q = orthonormalize(dirs)
    for h in w_logits.hidden_states[:-1]:
        assert (h @ q.T).abs().max() < 1e-4

    # The unedited model clearly differs from the ablated one (the test has teeth).
    with torch.no_grad():
        assert (model(ids).logits - hook_logits).abs().max() > 1e-3


def test_tied_embedding_is_untied_not_corrupted():
    model = tiny_model(tied=True)
    before = model.get_output_embeddings().weight.detach().clone()
    orthogonalize_weights_(model, torch.randn(32))
    assert model.get_output_embeddings().weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    assert torch.equal(model.get_output_embeddings().weight, before)  # unembedding untouched


def test_per_layer_directions_hook_runs_and_differs():
    model = tiny_model(False)
    ids = torch.randint(0, 97, (2, 6))
    per_layer = {0: torch.randn(32), 2: torch.randn(32)}
    with torch.no_grad(), ablation_hooks(model, per_layer):
        a = model(ids).logits
    with torch.no_grad(), ablation_hooks(model, per_layer[0], layers=[0]):
        b = model(ids).logits
    assert not torch.allclose(a, b)


def test_actadd_adds_exact_vector():
    model = tiny_model(False)
    ids = torch.randint(0, 97, (2, 6))
    vec = torch.randn(32)
    seen = []

    def grab(module, args, kwargs):
        seen.append((args[0] if args else kwargs["hidden_states"]).clone())

    with torch.no_grad():
        h = model.model.layers[1].register_forward_pre_hook(grab, with_kwargs=True)
        model(ids)  # plain input to block 1
        with actadd_hook(model, 1, vec):  # registered after `grab`, so grab sees the post-add input
            h2 = model.model.layers[1].register_forward_pre_hook(grab, with_kwargs=True)
            model(ids)
            h2.remove()
        h.remove()
    plain, _before_add, after_add = seen  # 2nd call: `grab` (pre-add) then second `grab` (post-add)
    assert torch.allclose(_before_add, plain)
    assert torch.allclose(after_add, plain + vec, atol=1e-6)
