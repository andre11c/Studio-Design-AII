"""Model sizes. PyTorch is not imported here.

GRUConfig is the legacy recurrent layout. TransformerConfig is the decoder-only
model used for Teny pretraining.
"""

from __future__ import annotations

from dataclasses import dataclass

from language.errors import LanguageError


@dataclass(frozen=True)
class GRUConfig:
    """Sizes for an autoregressive GRU. The default device is CPU."""

    vocab_size: int
    embedding_dim: int = 64
    hidden_size: int = 128
    num_layers: int = 1
    dropout: float = 0.0
    pad_id: int = 0
    seed: int = 0

    def validated(self) -> "GRUConfig":
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size < 4:
            raise LanguageError("config_invalid", "vocab_size")
        if isinstance(self.embedding_dim, bool) or not isinstance(self.embedding_dim, int) or self.embedding_dim < 1:
            raise LanguageError("config_invalid", "embedding_dim")
        if isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int) or self.hidden_size < 1:
            raise LanguageError("config_invalid", "hidden_size")
        if isinstance(self.num_layers, bool) or not isinstance(self.num_layers, int) or self.num_layers < 1:
            raise LanguageError("config_invalid", "num_layers")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise LanguageError("config_invalid", "dropout")
        if self.num_layers == 1 and self.dropout != 0:
            raise LanguageError("config_invalid", "dropout")
        if self.num_layers > 1 and not 0 <= float(self.dropout) < 1:
            raise LanguageError("config_invalid", "dropout")
        if isinstance(self.pad_id, bool) or not isinstance(self.pad_id, int) or not 0 <= self.pad_id < self.vocab_size:
            raise LanguageError("config_invalid", "pad_id")
        return self

    def as_dict(self) -> dict:
        self.validated()
        return {
            "dropout": self.dropout,
            "embedding_dim": self.embedding_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "pad_id": self.pad_id,
            "seed": self.seed,
            "vocab_size": self.vocab_size,
        }


def parameter_count(config: GRUConfig) -> int:
    """Trainable weights for Embedding + GRU + Linear, matching PyTorch's layout."""
    config.validated()
    embedding = config.vocab_size * config.embedding_dim
    gru = 0
    for layer in range(config.num_layers):
        incoming = config.embedding_dim if layer == 0 else config.hidden_size
        hidden = config.hidden_size
        gru += 3 * hidden * incoming
        gru += 3 * hidden * hidden
        gru += 3 * hidden
        gru += 3 * hidden
    output = config.hidden_size * config.vocab_size + config.vocab_size
    return embedding + gru + output


@dataclass(frozen=True)
class TransformerConfig:
    """Decoder-only Transformer. Weights are created by random initialization."""

    vocab_size: int
    d_model: int = 320
    num_layers: int = 5
    num_heads: int = 5
    max_seq_len: int = 128
    intermediate_size: int = 640
    dropout: float = 0.0
    rope_theta: float = 10000.0
    initialization_seed: int = 0
    pad_id: int = 0
    eos_id: int = 3

    def validated(self) -> "TransformerConfig":
        _positive("vocab_size", self.vocab_size, minimum=4)
        _positive("d_model", self.d_model, minimum=1)
        _positive("num_layers", self.num_layers, minimum=1)
        _positive("num_heads", self.num_heads, minimum=1)
        _positive("max_seq_len", self.max_seq_len, minimum=2)
        _positive("intermediate_size", self.intermediate_size, minimum=1)
        if self.d_model % self.num_heads != 0:
            raise LanguageError("config_invalid", "num_heads")
        if (self.d_model // self.num_heads) % 2 != 0:
            raise LanguageError("config_invalid", "head_dim")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)) or not 0 <= float(self.dropout) < 1:
            raise LanguageError("config_invalid", "dropout")
        if isinstance(self.rope_theta, bool) or not isinstance(self.rope_theta, (int, float)) or self.rope_theta <= 0:
            raise LanguageError("config_invalid", "rope_theta")
        if isinstance(self.initialization_seed, bool) or not isinstance(self.initialization_seed, int):
            raise LanguageError("config_invalid", "initialization_seed")
        _positive("pad_id", self.pad_id, minimum=0)
        _positive("eos_id", self.eos_id, minimum=0)
        if self.pad_id >= self.vocab_size or self.eos_id >= self.vocab_size:
            raise LanguageError("config_invalid", "special_id")
        return self

    def as_dict(self) -> dict:
        self.validated()
        return {
            "d_model": self.d_model,
            "dropout": self.dropout,
            "eos_id": self.eos_id,
            "initialization_seed": self.initialization_seed,
            "intermediate_size": self.intermediate_size,
            "max_seq_len": self.max_seq_len,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "pad_id": self.pad_id,
            "rope_theta": self.rope_theta,
            "vocab_size": self.vocab_size,
        }


def nano_config(vocab_size: int = 2048) -> TransformerConfig:
    """First CPU profile. The count is checked against the live parameter total."""
    return TransformerConfig(
        vocab_size=vocab_size,
        d_model=320,
        num_layers=5,
        num_heads=5,
        max_seq_len=128,
        intermediate_size=640,
        dropout=0.0,
        rope_theta=10000.0,
        initialization_seed=0,
    ).validated()


def transformer_parameter_count(config: TransformerConfig) -> int:
    """Trainable weights: embedding, attention, RMSNorm, SwiGLU, and the LM head."""
    config.validated()
    width = config.d_model
    per_layer = 4 * width * width
    per_layer += 2 * width
    per_layer += 3 * width * config.intermediate_size
    return (
        config.vocab_size * width
        + config.num_layers * per_layer
        + width
        + width * config.vocab_size
    )


def transformer_from_dict(payload: dict) -> TransformerConfig:
    if not isinstance(payload, dict):
        raise LanguageError("config_invalid")
    try:
        config = TransformerConfig(
            vocab_size=payload["vocab_size"],
            d_model=payload["d_model"],
            num_layers=payload["num_layers"],
            num_heads=payload["num_heads"],
            max_seq_len=payload["max_seq_len"],
            intermediate_size=payload["intermediate_size"],
            dropout=payload["dropout"],
            rope_theta=payload["rope_theta"],
            initialization_seed=payload["initialization_seed"],
            pad_id=payload["pad_id"],
            eos_id=payload["eos_id"],
        )
    except KeyError as exc:
        raise LanguageError("config_invalid", str(exc.args[0])) from exc
    return config.validated()


def _positive(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LanguageError("config_invalid", name)


def config_from_dict(payload: dict) -> GRUConfig:
    if not isinstance(payload, dict):
        raise LanguageError("config_invalid")
    try:
        config = GRUConfig(
            vocab_size=payload["vocab_size"],
            embedding_dim=payload["embedding_dim"],
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            dropout=payload["dropout"],
            pad_id=payload["pad_id"],
            seed=payload["seed"],
        )
    except KeyError as exc:
        raise LanguageError("config_invalid", str(exc.args[0])) from exc
    return config.validated()
