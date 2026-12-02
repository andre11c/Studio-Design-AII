"""Run ordered steps. One component failure does not discard the steps already finished."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from core.errors import CoreError

logger = logging.getLogger("teny.core")


@dataclass(frozen=True)
class Step:
    """One replaceable stage. `required` marks a step the operation cannot omit."""

    name: str
    required: bool
    requires: tuple[str, ...]
    run: Callable[[dict], dict]
    skip: Callable[[dict], str] | None = None


def execute(steps: list[Step], context: dict) -> list[dict]:
    """Run steps in order. Dependents of a failed step are skipped."""
    results = []
    for step in steps:
        if step.skip is not None:
            reason = step.skip(context)
            if reason:
                record = {"name": step.name, "status": "skipped", "reason": reason}
                results.append(record)
                context[step.name] = record
                continue
        blocked = [name for name in step.requires if context.get(name, {}).get("status") != "ok"]
        if blocked:
            record = {"name": step.name, "status": "skipped", "reason": "dependency_unavailable"}
            results.append(record)
            context[step.name] = record
            continue
        try:
            value = step.run(context)
        except CoreError as exc:
            logger.info("step %s refused reason=%s", step.name, exc.reason)
            record = {"name": step.name, "status": "error", "reason": exc.reason}
            results.append(record)
            context[step.name] = record
            continue
        except Exception:
            logger.exception("step %s failed", step.name)
            record = {"name": step.name, "status": "error", "reason": "component_failed"}
            results.append(record)
            context[step.name] = record
            continue
        record = {"name": step.name, "status": "ok"}
        results.append(record)
        context[step.name] = {"status": "ok", "value": value}
    return results


def overall_status(steps: list[Step], results: list[dict]) -> str:
    """`partial` means every required step succeeded and an optional one did not."""
    by_name = {item["name"]: item for item in results}
    required_ok = all(by_name[step.name]["status"] == "ok" for step in steps if step.required)
    everything_ok = all(item["status"] == "ok" for item in results)
    if everything_ok:
        return "ok"
    if required_ok:
        return "partial"
    return "error"
