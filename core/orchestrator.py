"""Route a request to independent modules and merge their results.

This module does not calculate luminance, palettes, or text probabilities.
"""

from __future__ import annotations

import logging
import uuid

from core.errors import CoreError
from core.pipeline import Step, execute, overall_status
from core.registry import ModuleSpec, Registry
from core.schemas import response

logger = logging.getLogger("teny.core")


def build_registry() -> Registry:
    """Register the modules that exist in this tree. Language is intentionally absent."""
    registry = Registry()
    registry.register(ModuleSpec("vision", "vision", _probe_vision))
    registry.register(ModuleSpec("design", "design", _probe_design))
    return registry


def module_report(registry: Registry | None = None) -> dict:
    """Return load status without running an analysis."""
    chosen = build_registry() if registry is None else registry
    envelope = response(
        "module_status",
        _request_id(),
        "ok",
        chosen.statuses(),
        [],
        {},
    )
    logger.info("operation=module_status status=ok")
    return envelope


def analyze_image(
    data: bytes,
    *,
    filename: str = "",
    root=None,
    registry: Registry | None = None,
    max_bytes: int | None = None,
    max_edge: int | None = None,
) -> dict:
    """Vision, then design measurements. A missing language model does not stop the rest."""
    if not isinstance(data, (bytes, bytearray)):
        raise CoreError("image_invalid")
    chosen = build_registry() if registry is None else registry
    context: dict = {
        "data": bytes(data),
        "filename": filename if isinstance(filename, str) else "",
        "root": root,
        "max_bytes": max_bytes,
        "max_edge": max_edge,
        "registry": chosen,
    }
    steps = [
        Step("vision", True, (), _run_vision),
        Step("design", True, ("vision",), _run_design),
        Step("language", False, (), _run_language, skip=_skip_language),
    ]
    if root is not None:
        steps.append(Step("store", False, ("vision",), _run_store))
    results = execute(steps, context)
    status = overall_status(steps, results)
    result = {"language": _language_status()}
    if context.get("vision", {}).get("status") == "ok":
        result["vision"] = context["vision"]["value"]
    if context.get("design", {}).get("status") == "ok":
        result["design"] = context["design"]["value"]
    if context.get("store", {}).get("status") == "ok":
        result["stored"] = context["store"]["value"]
    envelope = response("analyze_image", _request_id(), status, chosen.statuses(), results, result)
    logger.info("operation=analyze_image status=%s", status)
    return envelope


def _run_vision(context: dict) -> dict:
    registry: Registry = context["registry"]
    if not registry.allows("vision"):
        raise CoreError(_refusal(registry, "vision"))
    from vision.analysis.analyze import analyze_image as measure
    from vision.errors import VisionError

    kwargs = {}
    if context["max_bytes"] is not None:
        kwargs["max_bytes"] = context["max_bytes"]
    if context["max_edge"] is not None:
        kwargs["max_edge"] = context["max_edge"]
    try:
        return measure(context["data"], filename=context["filename"], **kwargs)
    except VisionError as exc:
        raise CoreError(exc.reason) from exc


def _run_design(context: dict) -> dict:
    registry: Registry = context["registry"]
    if not registry.allows("design"):
        raise CoreError(_refusal(registry, "design"))
    from tools.design.image_metrics import evaluate_image

    return evaluate_image(context["vision"]["value"])


def model_status(checkpoint=None) -> dict:
    """Language status for the chat. No checkpoint means the weights are not loaded."""
    from language.bridge import core_status

    reported = core_status(checkpoint)
    state = _public_model_state(reported["state"])
    return {
        "generation_available": state == "model_ready",
        "reason": reported["reason"],
        "state": state,
    }


def answer_chat(messages: list, checkpoint=None) -> dict:
    """Pass one dialog to the language runtime. No tools and no invented reply."""
    from language.bridge import core_status
    from language.dialog import prepare_context

    prepared = prepare_context(messages)
    reported = core_status(checkpoint)
    public = _public_model_state(reported["state"])
    if public != "model_ready":
        return {
            "generation_available": False,
            "reason": reported["reason"],
            "reply": None,
            "state": public,
        }
    from language.inference.generate import generate

    text = generate(checkpoint, prepared["prompt"], max_new_tokens=32, temperature=0.0, top_k=0)
    return {
        "generation_available": True,
        "reason": reported["reason"],
        "reply": text,
        "state": "model_ready",
    }


def _public_model_state(state: str) -> str:
    return {
        "not_trained": "model_not_trained",
        "training": "model_loading",
        "trained": "model_ready",
        "unavailable": "model_error",
        "error": "model_error",
    }.get(state, "model_error")


def _language_status() -> dict:
    """Honest language status. This does not load a checkpoint or PyTorch."""
    from language.bridge import core_status

    return core_status(None)


def _skip_language(context: dict) -> str:
    """No generator is registered. Nothing is sampled or invented."""
    del context
    return "not_implemented"


def _run_language(context: dict) -> dict:
    del context
    raise CoreError("not_implemented")


def _run_store(context: dict) -> dict:
    from vision.errors import VisionError
    from vision.store import save_analysis

    try:
        stored = save_analysis(context["root"], context["data"], context["vision"]["value"])
    except VisionError as exc:
        raise CoreError(exc.reason) from exc
    return {"image_id": stored.image_id, "sha256": stored.sha256}


def _refusal(registry: Registry, name: str) -> str:
    record = registry.status(name)
    if record["state"] == "disabled":
        return "module_disabled"
    return record.get("reason", "unavailable")


def _probe_vision() -> None:
    from PIL import Image
    from vision.analysis.analyze import analyze_image as measure

    if Image is None or not callable(measure):
        raise ImportError("vision")


def _probe_design() -> None:
    from tools.contrast import contrast_ratio
    from tools.design.image_metrics import evaluate_image

    if not callable(contrast_ratio) or not callable(evaluate_image):
        raise ImportError("design")


def _request_id() -> str:
    return uuid.uuid4().hex
