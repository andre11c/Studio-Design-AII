"""Load configs/app.yaml for the local application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data_engine.yaml_subset import loads


@dataclass(frozen=True)
class AppConfig:
    """Settings for the local shell. model_state does not mean a model is loaded."""

    name: str
    version: str
    host: str
    port: int
    mode: str
    model_enabled: bool
    checkpoint: str | None
    tokenizer: str | None

    @property
    def model_state(self) -> str:
        """disabled, misconfigured, or configured. Never claims the weights are loaded."""
        if not self.model_enabled:
            return "disabled"
        if not self.checkpoint:
            return "misconfigured"
        return "configured"


def load_app_config(root: Path) -> AppConfig:
    """Read configs/app.yaml from the application root."""
    data = loads((root / "configs" / "app.yaml").read_text(encoding="utf-8"))
    app = data.get("app")
    model = data.get("model")
    if not isinstance(app, dict) or not isinstance(model, dict):
        raise ValueError("app.yaml requires app and model mappings")
    enabled = model.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("model.enabled must be true or false")
    port = app.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("app.port must be an integer from 1 to 65535")
    version = app.get("version")
    if version is None or isinstance(version, bool):
        raise ValueError("app.version must be set")
    version_text = str(version).strip()
    if not version_text:
        raise ValueError("app.version must be set")
    return AppConfig(
        name=_text(app.get("name"), "app.name"),
        version=version_text,
        host=_text(app.get("host"), "app.host"),
        port=port,
        mode=_text(app.get("mode"), "app.mode"),
        model_enabled=enabled,
        checkpoint=_optional_text(model.get("checkpoint"), "model.checkpoint"),
        tokenizer=_optional_text(model.get("tokenizer"), "model.tokenizer"),
    )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _optional_text(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a string or null")
    return value.strip()
