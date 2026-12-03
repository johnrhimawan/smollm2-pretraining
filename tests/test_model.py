import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from llm_pretraining.hf import from_hf_model, to_hf_config, to_hf_model
from llm_pretraining.model import (
    CONTEXT_LENGTH,
    PUBLISHED,
    Llama,
    ModelConfig,
    build_config,
    build_model,
)

EXPECTED_PARAMETERS = {"tiny": 15_796_480, "360m": 361_821_120, "1.7b": 1_711_376_384}

# A small model with grouped key/value heads (4 query heads share 2), like the 360m shape.
SMALL_GROUPED = ModelConfig(
    hidden_size=64,
    intermediate_size=160,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=500,
    max_position_embeddings=128,
)


@pytest.mark.parametrize("size", EXPECTED_PARAMETERS)
def test_parameter_count(size):
    model = build_model(size)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS[size]


def test_initialisation_scales():
    """0.02 everywhere, 0.02 / sqrt(2 * 32) = 0.0025 on residual-branch outputs, gains at 1."""
    torch.manual_seed(0)
    model = build_model("360m")
    seen = set()
    for name, parameter in model.named_parameters():
        kind = name.rsplit(".", 2)[-2]
        seen.add(kind)
        if kind in ("input_layernorm", "post_attention_layernorm", "norm"):
            assert (parameter == 1).all(), name
        else:
            expected = 0.0025 if kind in ("o_proj", "down_proj") else 0.02
            assert parameter.std().item() == pytest.approx(expected, rel=0.02), name
            assert abs(parameter.mean().item()) < expected * 0.02, name
    assert {"o_proj", "down_proj", "q_proj", "gate_proj", "embed_tokens"} <= seen


@pytest.mark.parametrize("size", sorted(PUBLISHED))
def test_matches_published_smollm2_config(size):
    """Our configuration equals the published SmolLM2 one, apart from the context length."""
    name, revision = PUBLISHED[size]
    published = AutoConfig.from_pretrained(name, revision=revision).to_dict()
    ours = to_hf_config(build_config(size)).to_dict()
    assert ours["max_position_embeddings"] == CONTEXT_LENGTH
    # Not architecture: context length, library metadata, and generation/chat defaults.
    ignored = {
        "max_position_embeddings",
        "transformers_version",
        "architectures",
        "dtype",
        "torch_dtype",
        "pad_token_id",
        "is_llama_config",
        "rope_interleaved",
        "transformers.js_config",
        "_name_or_path",
        "use_cache",
    }
    differing = {
        key: (published.get(key), ours.get(key))
        for key in (published.keys() | ours.keys()) - ignored
        if published.get(key) != ours.get(key)
    }
    assert not differing, differing


def test_same_logits_as_hugging_face_with_random_weights():
    torch.manual_seed(0)
    ours = Llama(SMALL_GROUPED).eval()
    reference = to_hf_model(ours).eval()
    tokens = torch.randint(0, SMALL_GROUPED.vocab_size, (2, 128))
    with torch.no_grad():
        torch.testing.assert_close(ours(tokens), reference(tokens).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("size", sorted(PUBLISHED))
def test_same_logits_as_published_smollm2(size):
    """Our code, loaded with the published SmolLM2 weights, reproduces the published model."""
    name, revision = PUBLISHED[size]
    reference = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float32
    ).eval()
    ours = from_hf_model(reference).eval()
    assert sum(p.numel() for p in ours.parameters()) == EXPECTED_PARAMETERS[size]
    torch.manual_seed(0)
    tokens = torch.randint(0, reference.config.vocab_size, (2, 256))
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = ours(tokens)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
    assert (actual.argmax(-1) == expected.argmax(-1)).all()


def test_position_cannot_see_the_future():
    """Changing a later token must leave the logits at earlier positions unchanged."""
    torch.manual_seed(0)
    model = Llama(SMALL_GROUPED).eval()
    tokens = torch.randint(0, SMALL_GROUPED.vocab_size, (1, 32))
    changed = tokens.clone()
    changed[0, 20] = (changed[0, 20] + 1) % SMALL_GROUPED.vocab_size
    with torch.no_grad():
        before, after = model(tokens), model(changed)
    torch.testing.assert_close(before[:, :20], after[:, :20])
    assert not torch.allclose(before[:, 20:], after[:, 20:])


def test_rejects_sequences_longer_than_the_context():
    model = Llama(SMALL_GROUPED)
    with pytest.raises(ValueError, match="context length"):
        model(torch.zeros((1, 129), dtype=torch.long))
