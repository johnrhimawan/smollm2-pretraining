"""A Llama-style decoder-only transformer, written out in plain PyTorch.

The architecture is the one SmolLM2 uses: pre-norm blocks with RMSNorm, rotary
position embeddings, grouped-query attention, a SwiGLU MLP, no biases, and an
output layer that shares its weights with the token embedding.

Parameter names match Hugging Face's ``LlamaForCausalLM`` exactly, so a state
dict moves between the two implementations unchanged. ``hf.py`` does the
conversion and ``tests/test_model.py`` checks that both produce the same logits.

Shapes in comments: B = batch, T = sequence length, D = hidden size,
H = query heads, G = key/value heads, d = head dimension (D / H).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# Fixed across all experiments; the vocabulary (49,152) fits 16-bit token IDs.
TOKENIZER_NAME = "HuggingFaceTB/SmolLM2-360M"
TOKENIZER_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
VOCAB_SIZE = 49152
END_OF_TEXT_ID = 0  # <|endoftext|>, used as the document separator
CONTEXT_LENGTH = 2048


@dataclass(frozen=True)
class ModelConfig:
    """Field names follow Hugging Face's LlamaConfig where one exists."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int = VOCAB_SIZE
    max_position_embeddings: int = CONTEXT_LENGTH
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


# name -> architecture dimensions. Head dimension is 64 throughout.
# "360m" is the published shape of SmolLM2-360M (HuggingFaceTB/SmolLM2-360M, config.json):
# 15 query heads share 5 key/value heads (grouped-query attention).
# The published models these shapes come from, used by the tests and as evaluation references.
PUBLISHED = {
    "360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
}
MODEL_SIZES = {
    "tiny": {
        "hidden_size": 256,
        "intermediate_size": 704,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
    },
    "360m": {
        "hidden_size": 960,
        "intermediate_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 15,
        "num_key_value_heads": 5,
    },
    # The published shape of SmolLM2-1.7B: no grouped-query attention, and a
    # different rotary base from the 360M model.
    "1.7b": {
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "rope_theta": 130000.0,
    },
}


class RMSNorm(nn.Module):
    """Divide each vector by its root-mean-square, then scale by a learned gain."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Computed in float32 even under bf16 autocast: squaring loses precision in bf16.
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def rotary_tables(head_dim: int, length: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosines and sines of position * frequency, each of shape (length, head_dim).

    The head dimension is split into d/2 pairs. Pair i rotates at frequency
    theta^(-2i/d): the first pairs turn quickly with position, the last slowly.
    """
    frequencies = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))  # (d/2,)
    angles = torch.arange(length).float()[:, None] * frequencies[None, :]  # (length, d/2)
    # Pair i is made of coordinates i and i + d/2, so each angle appears twice.
    angles = torch.cat((angles, angles), dim=-1)  # (length, d)
    return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate every coordinate pair (x[i], x[i + d/2]) of x by its position's angle.

    x is (B, heads, T, d); cos and sin are (T, d). A 2-D rotation of (a, b) by
    angle t gives (a cos t - b sin t, b cos t + a sin t).
    """
    a, b = x.chunk(2, dim=-1)
    rotated = torch.cat((-b, a), dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    """Causal self-attention with rotary positions and grouped key/value heads."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        d = self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * d, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * d, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * d, bias=False)
        self.o_proj = nn.Linear(self.num_heads * d, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B,H,T,d)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)  # (B,G,T,d)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)  # (B,G,T,d)

        # Position enters here and nowhere else: queries and keys are rotated, values are not.
        # Cast cos/sin to q.dtype (bfloat16 under autocast) rather than x.dtype (float32 from
        # nn.Embedding), so q and k are not upcast back to float32 before attention.
        q_cos, q_sin = cos.to(q.dtype), sin.to(q.dtype)
        q = apply_rotary(q, q_cos, q_sin)
        k = apply_rotary(k, q_cos, q_sin)

        # Each key/value head serves H/G consecutive query heads.
        repeats = self.num_heads // self.num_kv_heads
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=1)  # (B,H,T,d)
            v = v.repeat_interleave(repeats, dim=1)

        # softmax(q k^T / sqrt(d), masked so position t sees only positions <= t) v
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B,H,T,d)
        out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """SwiGLU: one projection, passed through SiLU, gates another."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-norm residual block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Decoder(nn.Module):
    """Embedding, the stack of blocks and the final norm (``model.*`` in the state dict)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        cos, sin = rotary_tables(config.head_dim, config.max_position_embeddings, config.rope_theta)
        # Fixed tables, not parameters; kept out of the state dict.
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        x = self.embed_tokens(input_ids)  # (B,T,D)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)


class Llama(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = Decoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Weight tying: the output layer and the token embedding are one matrix.
        self.lm_head.weight = self.model.embed_tokens.weight
        self.init_weights()

    def init_weights(self) -> None:
        """Depth-scaled initialisation, as in GPT-2. Norm gains stay at 1.

        Every weight matrix is drawn from Normal(0, initializer_range), except the
        last matrix of each residual branch (o_proj and down_proj), which uses
        initializer_range / sqrt(2 * layers). There are 2 * layers branches adding
        into the residual stream, and their variances add; the smaller scale makes
        all of them together contribute what one unscaled branch would.
        """
        std = self.config.initializer_range
        branch_output_std = std / math.sqrt(2 * self.config.num_hidden_layers)
        for name, parameter in self.named_parameters():
            if parameter.dim() < 2:
                continue  # norm gains
            is_branch_output = name.endswith(("o_proj.weight", "down_proj.weight"))
            nn.init.normal_(parameter, mean=0.0, std=branch_output_std if is_branch_output else std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token IDs (B,T) -> next-token logits (B,T,vocab)."""
        if input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds the context length "
                f"{self.config.max_position_embeddings}"
            )
        return self.lm_head(self.model(input_ids))


def build_config(size: str) -> ModelConfig:
    """SmolLM2's settings throughout, except that we train at a 2,048-token context."""
    return ModelConfig(**MODEL_SIZES[size])


def build_model(size: str) -> Llama:
    """Return a model with freshly initialised (not pretrained) weights."""
    return Llama(build_config(size))
