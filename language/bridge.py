"""Status Core can read. A missing or untrained checkpoint is not available."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from language.errors import LanguageError

_TRAINING = False


def set_training(active: bool) -> None:
    """Mark a real fit_transformer call. Tests and the loop are the only callers."""
    global _TRAINING
    _TRAINING = bool(active)


def core_status(checkpoint: Path | None = None) -> dict[str, str]:
    """Report the language module without loading PyTorch when no file is given."""
    if _TRAINING:
        return _status("training", "training_in_progress")
    if checkpoint is None:
        if importlib.util.find_spec("torch") is None:
            return _status("unavailable", "torch_unavailable")
        return _status("not_trained", "weights_missing")
    schema = _schema(checkpoint)
    if isinstance(schema, LanguageError):
        return _status("error", schema.reason)
    try:
        if schema == "teny-language-checkpoint-1":
            from language.training.checkpoint import inspect_checkpoint

            inspected = inspect_checkpoint(checkpoint)
            reason = "legacy_gru" if inspected["trained_model"] else "not_a_trained_model"
            return _status("not_trained", reason)
        if schema == "teny-transformer-checkpoint-1":
            from language.training.transformer_checkpoint import inspect_transformer_checkpoint

            inspected = inspect_transformer_checkpoint(checkpoint)
            if inspected["trained_model"] and inspected["shapes_match"]:
                return _status("trained", "checkpoint_verified")
            return _status("not_trained", "not_a_trained_model")
    except LanguageError as exc:
        return _status("error", exc.reason)
    return _status("error", "checkpoint_corrupt")


def _schema(path: Path):
    if not isinstance(path, Path) or not path.is_file():
        return LanguageError("weights_missing")
    try:
        import torch
    except ImportError:
        return LanguageError("torch_unavailable")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return LanguageError("checkpoint_corrupt")
    if not isinstance(payload, dict):
        return LanguageError("checkpoint_corrupt")
    return payload.get("schema")


def _status(state: str, reason: str) -> dict[str, str]:
    return {"name": "language", "kind": "language", "state": state, "reason": reason}
