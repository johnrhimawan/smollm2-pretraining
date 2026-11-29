"""Conversion between our model and Hugging Face's Llama classes.

Our parameter names are the same as ``LlamaForCausalLM``'s, so converting is a
matter of building the matching configuration and copying the state dict. We
use this to publish checkpoints, to call ``generate()``, and to test our code
against the reference implementation.
"""

from transformers import LlamaConfig, LlamaForCausalLM

from llm_pretraining.model import END_OF_TEXT_ID, Llama, ModelConfig


def to_hf_config(config: ModelConfig) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rope_parameters={"rope_theta": config.rope_theta, "rope_type": "default"},
        rms_norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        tie_word_embeddings=True,
        bos_token_id=END_OF_TEXT_ID,
        eos_token_id=END_OF_TEXT_ID,
    )


def from_hf_config(config: LlamaConfig) -> ModelConfig:
    """Raises if the Hugging Face model uses a feature our code does not implement."""
    unsupported = {
        "attention_bias": config.attention_bias,
        "mlp_bias": config.mlp_bias,
        "attention_dropout": config.attention_dropout != 0.0,
        "untied embeddings": not config.tie_word_embeddings,
        "non-SiLU activation": config.hidden_act != "silu",
        "non-default rotary type": config.rope_parameters["rope_type"] != "default",
        "explicit head_dim": getattr(config, "head_dim", None)
        not in (None, config.hidden_size // config.num_attention_heads),
    }
    used = [name for name, present in unsupported.items() if present]
    if used:
        raise ValueError(f"configuration uses features we do not implement: {used}")
    return ModelConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=config.rope_parameters["rope_theta"],
        rms_norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
    )


def to_hf_model(model: Llama) -> LlamaForCausalLM:
    """A Hugging Face model holding a copy of our model's weights."""
    hf_model = LlamaForCausalLM(to_hf_config(model.config))
    hf_model.load_state_dict(model.state_dict(), strict=True)
    return hf_model


def from_hf_model(hf_model: LlamaForCausalLM) -> Llama:
    """Our model holding a copy of a Hugging Face model's weights."""
    model = Llama(from_hf_config(hf_model.config))
    model.load_state_dict(hf_model.state_dict(), strict=True)
    return model
