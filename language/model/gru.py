"""Autoregressive GRU. PyTorch is imported only when a model is built."""

from __future__ import annotations

from language.errors import LanguageError
from language.model.config import GRUConfig, parameter_count


def build_model(config: GRUConfig):
    """Create the network on CPU. Calling this loads PyTorch."""
    config.validated()
    torch, nn = _torch()
    model = TenyGRU(config, nn)
    model.to("cpu")
    counted = sum(parameter.numel() for parameter in model.parameters())
    if counted != parameter_count(config):
        raise LanguageError("parameter_mismatch", str(counted))
    return model


def forward_shape(model, config: GRUConfig, batch: int = 2, steps: int = 4):
    """Run one CPU forward pass and return the logit shape."""
    torch, _nn = _torch()
    tokens = torch.randint(0, config.vocab_size, (batch, steps))
    logits = model(tokens)
    expected = (batch, steps, config.vocab_size)
    if tuple(logits.shape) != expected:
        raise LanguageError("shape_mismatch", str(tuple(logits.shape)))
    if next(model.parameters()).device.type != "cpu":
        raise LanguageError("device_mismatch")
    return expected


class TenyGRU:
    """Embedding, GRU, and a linear next-token layer. Constructed by build_model."""

    def __init__(self, config: GRUConfig, nn) -> None:
        super_calls = nn.Module

        class _Network(super_calls):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=config.pad_id)
                self.gru = nn.GRU(
                    config.embedding_dim,
                    config.hidden_size,
                    num_layers=config.num_layers,
                    dropout=config.dropout if config.num_layers > 1 else 0.0,
                    batch_first=True,
                )
                self.output = nn.Linear(config.hidden_size, config.vocab_size)

            def forward(self, tokens):
                embedded = self.embedding(tokens)
                hidden, _state = self.gru(embedded)
                return self.output(hidden)

        self.network = _Network()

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


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, nn
