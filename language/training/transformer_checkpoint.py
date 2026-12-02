"""Checkpoints for the decoder-only Transformer.

An infrastructure file and a randomly initialized network are not a trained
Teny model. Generation is allowed only when the file says the run was real
pretraining on a prepared corpus and the weights load.
"""

from __future__ import annotations

from pathlib import Path

from language.errors import LanguageError
from language.model.config import transformer_from_dict, transformer_parameter_count
from language.model.transformer import build_transformer

SCHEMA = "teny-transformer-checkpoint-1"


def save_transformer_checkpoint(path: Path, model, config, metadata: dict) -> None:
    """Write weights and the training state needed to resume."""
    torch, _nn = _torch()
    purpose = metadata.get("purpose")
    corpus_kind = metadata.get("corpus_kind")
    if purpose not in {"infrastructure-check", "training"}:
        raise LanguageError("checkpoint_invalid", "purpose")
    if corpus_kind not in {"synthetic", "prepared"}:
        raise LanguageError("checkpoint_invalid", "corpus_kind")
    trained = purpose == "training" and corpus_kind == "prepared"
    payload = {
        "architecture": "decoder-only-transformer",
        "config": config.as_dict(),
        "corpus": metadata.get("corpus") or {},
        "corpus_kind": corpus_kind,
        "epoch": metadata.get("epoch"),
        "metrics": metadata.get("metrics") or {},
        "optimizer": metadata.get("optimizer"),
        "parameter_count": transformer_parameter_count(config),
        "perplexity": metadata.get("perplexity"),
        "purpose": purpose,
        "rng_python": metadata.get("rng_python"),
        "rng_torch": metadata.get("rng_torch"),
        "scheduler": metadata.get("scheduler"),
        "schema": SCHEMA,
        "seed": metadata.get("seed"),
        "state_dict": model.state_dict(),
        "step": metadata.get("step"),
        "tokenizer_sha256": metadata.get("tokenizer_sha256"),
        "tokenizer_version": metadata.get("tokenizer_version"),
        "trained_model": trained,
        "validation_loss": metadata.get("validation_loss"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def inspect_transformer_checkpoint(path: Path) -> dict:
    """Rebuild the network on CPU and load the weights."""
    payload = _read(path)
    try:
        config = transformer_from_dict(payload["config"])
        model = build_transformer(config)
        model.load_state_dict(payload["state_dict"])
        counted = sum(parameter.numel() for parameter in model.parameters())
        if counted != payload.get("parameter_count"):
            raise LanguageError("checkpoint_mismatch", str(counted))
    except LanguageError:
        raise
    except Exception as exc:
        raise LanguageError("checkpoint_mismatch") from exc
    trained = (
        payload.get("purpose") == "training"
        and payload.get("trained_model") is True
        and payload.get("corpus_kind") == "prepared"
    )
    return {
        "architecture": "decoder-only-transformer",
        "corpus_kind": payload.get("corpus_kind"),
        "generation_allowed": trained,
        "model": model,
        "purpose": payload.get("purpose"),
        "shapes_match": True,
        "step": payload.get("step"),
        "tokenizer_sha256": payload.get("tokenizer_sha256"),
        "tokenizer_version": payload.get("tokenizer_version"),
        "trained_model": trained,
        "reason": "checkpoint_verified" if trained else "not_a_trained_model",
    }


def _read(path: Path) -> dict:
    torch, _nn = _torch()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise LanguageError("checkpoint_corrupt") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise LanguageError("checkpoint_corrupt")
    return payload


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, None
