"""Response records for Teny Core. Numbers are copied from other modules, not calculated here."""

from __future__ import annotations

CORE_VERSION = "0.2.0-dev"

STATES = ("available", "disabled", "unavailable", "experimental", "error")


def module_record(name: str, kind: str, state: str, reason: str = "") -> dict[str, str]:
    """One module status. `available` is only used after a successful load check."""
    if state not in STATES:
        raise ValueError(state)
    record = {"name": name, "kind": kind, "state": state}
    if reason:
        record["reason"] = reason
    return record


def response(
    operation: str,
    request_id: str,
    status: str,
    modules: list[dict[str, str]],
    steps: list[dict],
    result: dict,
) -> dict:
    """The single envelope every Core operation returns."""
    if status not in {"ok", "partial", "error"}:
        raise ValueError(status)
    return {
        "core_version": CORE_VERSION,
        "operation": operation,
        "request_id": request_id,
        "status": status,
        "modules": modules,
        "steps": steps,
        "result": result,
    }
