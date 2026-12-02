"""Save and check GRU checkpoints. An infrastructure file is not a trained model."""

from __future__ import annotations

from pathlib import Path

from language.errors import LanguageError
from language.model.config import config_from_dict
from language.model.gru import build_model

SCHEMA = "teny-language-checkpoint-1"


def save_checkpoint(path: Path, model, config, metadata: dict) -> None:
    """Write one checkpoint. `trained_model` is true only for purpose `training`."""
    torch, _nn = _torch()
    purpose = metadata.get("purpose")
    if purpose not in {"infrastructure-check", "training"}:
        raise LanguageError("checkpoint_invalid", "purpose")
    payload = {
        "config": config.as_dict(),
        "perplexity": metadata.get("perplexity"),
        "purpose": purpose,
        "schema": SCHEMA,
        "seed": metadata.get("seed"),
        "state_dict": model.state_dict(),
        "steps": metadata.get("steps"),
        "tokenizer_sha256": metadata.get("tokenizer_sha256"),
        "tokenizer_version": metadata.get("tokenizer_version"),
        "train_loss": list(metadata.get("train_loss") or []),
        "trained_model": purpose == "training",
        "validation_loss": metadata.get("validation_loss"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def inspect_checkpoint(path: Path) -> dict:
    """Load on CPU and rebuild the network. A failed shape check is not usable."""
    torch, _nn = _torch()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise LanguageError("checkpoint_corrupt") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise LanguageError("checkpoint_corrupt")
    try:
        config = config_from_dict(payload["config"])
        model = build_model(config)
        model.load_state_dict(payload["state_dict"])
    except LanguageError:
        raise
    except Exception as exc:
        raise LanguageError("checkpoint_mismatch") from exc
    trained = payload.get("purpose") == "training" and payload.get("trained_model") is True
    return {
        "purpose": payload.get("purpose"),
        "shapes_match": True,
        "steps": payload.get("steps"),
        "tokenizer_sha256": payload.get("tokenizer_sha256"),
        "tokenizer_version": payload.get("tokenizer_version"),
        "trained_model": trained,
        "reason": "checkpoint_verified" if trained else "not_a_trained_model",
    }


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, None
