"""Model configuration. Building a network loads PyTorch; importing this module does not."""

from language.model.config import GRUConfig, TransformerConfig, nano_config, parameter_count, transformer_parameter_count

__all__ = ["GRUConfig", "TransformerConfig", "nano_config", "parameter_count", "transformer_parameter_count"]
