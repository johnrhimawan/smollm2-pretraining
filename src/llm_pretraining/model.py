"""Model configurations: randomly initialised Llama-style decoders."""

from transformers import LlamaConfig, LlamaForCausalLM

# Fixed across all experiments; the vocabulary (49,152) fits 16-bit token IDs.
TOKENIZER_NAME = "HuggingFaceTB/SmolLM2-360M"
TOKENIZER_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
VOCAB_SIZE = 49152
END_OF_TEXT_ID = 0  # <|endoftext|>, used as the document separator
CONTEXT_LENGTH = 2048

# name -> architecture dimensions. Head dimension is 64 throughout.
MODEL_SIZES = {
    "tiny": {
        "hidden_size": 256,
        "intermediate_size": 704,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
    },
    "300m": {
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_hidden_layers": 20,
        "num_attention_heads": 16,
    },
    "1b": {
        "hidden_size": 1536,
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 24,
    },
}


def build_config(size: str) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=CONTEXT_LENGTH,
        tie_word_embeddings=True,
        bos_token_id=END_OF_TEXT_ID,
        eos_token_id=END_OF_TEXT_ID,
        **MODEL_SIZES[size],
    )


def build_model(size: str) -> LlamaForCausalLM:
    """Return a model with freshly initialised (not pretrained) weights."""
    return LlamaForCausalLM(build_config(size))
