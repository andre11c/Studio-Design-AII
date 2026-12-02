"""Registration and load checks for replaceable Teny modules."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from core.errors import CoreError
from core.schemas import module_record

logger = logging.getLogger("teny.core")


@dataclass(frozen=True)
class ModuleSpec:
    """A module Core can call. The probe must not compute a design result."""

    name: str
    kind: str
    probe: Callable[[], None]
    experimental: bool = False


class Registry:
    """Tracks which modules may run. A failed probe is never reported as available."""

    def __init__(self) -> None:
        self._specs: dict[str, ModuleSpec] = {}
        self._enabled: dict[str, bool] = {}
        self._probed: dict[str, str] = {}

    def register(self, spec: ModuleSpec) -> None:
        if not spec.name or spec.kind not in {"vision", "design", "language"}:
            raise CoreError("module_invalid", spec.name)
        self._specs[spec.name] = spec
        self._enabled.setdefault(spec.name, True)

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Turn a module off without deleting its registration."""
        if name not in self._specs:
            raise CoreError("module_unknown", name)
        if not isinstance(enabled, bool):
            raise CoreError("module_invalid", name)
        self._enabled[name] = enabled

    def status(self, name: str) -> dict[str, str]:
        """Load-check one module. Disabled wins over a successful probe."""
        if name not in self._specs:
            if name == "language":
                return module_record("language", "language", "unavailable", "not_implemented")
            raise CoreError("module_unknown", name)
        spec = self._specs[name]
        if not self._enabled[name]:
            return module_record(spec.name, spec.kind, "disabled")
        reason = self._probe(spec)
        if reason:
            state = "unavailable" if reason == "import_failed" else "error"
            return module_record(spec.name, spec.kind, state, reason)
        if spec.experimental:
            return module_record(spec.name, spec.kind, "experimental")
        return module_record(spec.name, spec.kind, "available")

    def statuses(self) -> list[dict[str, str]]:
        records = [self.status(name) for name in sorted(self._specs)]
        if "language" not in self._specs:
            records.append(self.status("language"))
        return records

    def allows(self, name: str) -> bool:
        state = self.status(name)["state"]
        return state in {"available", "experimental"}

    def _probe(self, spec: ModuleSpec) -> str:
        cached = self._probed.get(spec.name)
        if cached is not None:
            return cached
        try:
            spec.probe()
        except ImportError:
            logger.warning("module %s import failed", spec.name)
            reason = "import_failed"
        except Exception:
            logger.exception("module %s probe failed", spec.name)
            reason = "probe_failed"
        else:
            reason = ""
        self._probed[spec.name] = reason
        return reason
