"""Decoder-only Transformer for causal language modeling.

Token ids go through embeddings, Transformer blocks, a final RMSNorm, and a
linear head. RoPE has no learned positions. Every weight is created by
PyTorch's own initialization. This module does not load an outside model.
"""

from __future__ import annotations

import math

from language.errors import LanguageError
from language.model.config import TransformerConfig, transformer_parameter_count


def build_transformer(config: TransformerConfig):
    """Create a CPU model. The parameter total must match the formula."""
    config.validated()
    torch, nn = _torch()
    torch.manual_seed(config.initialization_seed)
    model = DecoderOnlyTransformer(config, nn)
    model.to("cpu")
    counted = sum(parameter.numel() for parameter in model.parameters())
    if counted != transformer_parameter_count(config):
        raise LanguageError("parameter_mismatch", str(counted))
    return model


class DecoderOnlyTransformer:
    """GPT-style stack. Constructed by build_transformer."""

    def __init__(self, config: TransformerConfig, nn) -> None:
        torch, _nn = _torch()

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = config
                self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
                self.blocks = nn.ModuleList(_Block(config, nn) for _ in range(config.num_layers))
                self.norm = _RMSNorm(config.d_model, nn)
                self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
                cos, sin = rope_cache(config, torch)
                self.register_buffer("rope_cos", cos, persistent=False)
                self.register_buffer("rope_sin", sin, persistent=False)

            def forward(self, tokens):
                if tokens.size(1) > config.max_seq_len:
                    raise LanguageError("sequence_too_long")
                hidden = self.embedding(tokens)
                cos = self.rope_cos[: tokens.size(1)]
                sin = self.rope_sin[: tokens.size(1)]
                for block in self.blocks:
                    hidden = block(hidden, cos, sin)
                return self.head(self.norm(hidden))

        self.network = Network()
        self.config = config

    def to(self, device: str):
        self.network.to(device)
        return self

    def parameters(self):
        return self.network.parameters()

    def state_dict(self):
        return self.network.state_dict()

    def load_state_dict(self, state):
        self.network.load_state_dict(state)

    def train(self, mode: bool = True):
        self.network.train(mode)
        return self

    def eval(self):
        self.network.eval()
        return self

    def __call__(self, tokens):
        return self.network(tokens)


class _RMSNorm:
    def __new__(cls, dim: int, nn, eps: float = 1e-6):
        torch, _nn = _torch()

        class Norm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, hidden):
                return rms_normalize(hidden, self.weight, self.eps)

        return Norm()


class _SwiGLU:
    def __new__(cls, config: TransformerConfig, nn):
        class Feed(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up = nn.Linear(config.d_model, config.intermediate_size, bias=False)
                self.gate = nn.Linear(config.d_model, config.intermediate_size, bias=False)
                self.down = nn.Linear(config.intermediate_size, config.d_model, bias=False)

            def forward(self, hidden):
                return swiglu(hidden, self.up, self.gate, self.down)

        return Feed()


class _Attention:
    def __new__(cls, config: TransformerConfig, nn):
        head_dim = config.d_model // config.num_heads

        class Attention(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.heads = config.num_heads
                self.head_dim = head_dim
                self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
                self.dropout = float(config.dropout)

            def forward(self, hidden, cos, sin):
                torch, nn_local = _torch()
                batch, steps, _width = hidden.shape
                query = self._shape(self.q_proj(hidden), batch, steps)
                key = self._shape(self.k_proj(hidden), batch, steps)
                value = self._shape(self.v_proj(hidden), batch, steps)
                query = apply_rope(query, cos, sin)
                key = apply_rope(key, cos, sin)
                scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
                future = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=hidden.device), diagonal=1)
                scores = scores.masked_fill(future, float("-inf"))
                weights = torch.softmax(scores, dim=-1)
                if self.training and self.dropout:
                    weights = nn_local.functional.dropout(weights, self.dropout)
                mixed = (weights @ value).transpose(1, 2).contiguous().view(batch, steps, -1)
                return self.out_proj(mixed)

            def _shape(self, projected, batch: int, steps: int):
                return projected.view(batch, steps, self.heads, self.head_dim).transpose(1, 2)

        return Attention()


class _Block:
    def __new__(cls, config: TransformerConfig, nn):
        class Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn_norm = _RMSNorm(config.d_model, nn)
                self.attn = _Attention(config, nn)
                self.ff_norm = _RMSNorm(config.d_model, nn)
                self.ff = _SwiGLU(config, nn)

            def forward(self, hidden, cos, sin):
                hidden = hidden + self.attn(self.attn_norm(hidden), cos, sin)
                return hidden + self.ff(self.ff_norm(hidden))

        return Block()


def rms_normalize(hidden, weight, eps: float = 1e-6):
    """Scale each token to unit root-mean-square, then apply the learned weight."""
    variance = hidden.pow(2).mean(dim=-1, keepdim=True)
    torch, _nn = _torch()
    return hidden * torch.rsqrt(variance + eps) * weight


def swiglu(hidden, up, gate, down):
    """SwiGLU: down(silu(up(x)) * gate(x))."""
    torch, nn = _torch()
    return down(nn.functional.silu(up(hidden)) * gate(hidden))


def rope_cache(config: TransformerConfig, torch):
    """Cosine and sine tables for every position. They are not parameters."""
    head_dim = config.d_model // config.num_heads
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inverse = 1.0 / (config.rope_theta ** exponents)
    positions = torch.arange(config.max_seq_len, dtype=torch.float32)
    frequencies = torch.outer(positions, inverse)
    frequencies = torch.cat((frequencies, frequencies), dim=-1)
    return frequencies.cos(), frequencies.sin()


def apply_rope(states, cos, sin):
    """Rotate each head. `states` is batch, heads, sequence, head dimension."""
    cos = cos[: states.size(-2)].unsqueeze(0).unsqueeze(0)
    sin = sin[: states.size(-2)].unsqueeze(0).unsqueeze(0)
    return states * cos + _rotate_half(states) * sin


def _rotate_half(states):
    torch, _nn = _torch()
    half = states.size(-1) // 2
    first = states[..., :half]
    second = states[..., half:]
    return torch.cat((-second, first), dim=-1)


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, nn
