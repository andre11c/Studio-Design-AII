"""Sidecar checks and the closed topic lists."""

from __future__ import annotations

import json
from datetime import datetime

from data_engine.errors import EngineError

GENERAL_DOMAINS = frozenset(
    {
        "general",
        "popular_science",
        "technical_documentation",
        "programming",
        "technology",
    }
)
DESIGN_DOMAINS = frozenset(
    {
        "graphic_design",
        "branding",
        "typography",
        "color_science",
        "composition",
        "ux_ui",
        "web_design",
        "packaging",
        "advertising",
        "editorial",
        "motion",
        "design_3d",
        "product_design",
        "design_history",
        "design_theory",
    }
)
DOMAINS = GENERAL_DOMAINS | DESIGN_DOMAINS
PROVENANCE = frozenset({"project_original", "external_manual"})


def topic_family(domain: str) -> str:
    """Return general, design, or unclassified. Technology is not design."""
    if domain in GENERAL_DOMAINS:
        return "general"
    if domain in DESIGN_DOMAINS:
        return "design"
    return "unclassified"


def load_sidecar(data: bytes) -> dict:
    """Parse sidecar JSON. Invalid JSON is a format refusal."""
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EngineError("sidecar_invalid") from exc
    if not isinstance(payload, dict):
        raise EngineError("sidecar_invalid")
    return payload


def validate_sidecar(payload: dict) -> None:
    """Require the metadata needed to keep splits and licenses honest."""
    for key in ("language", "domain", "source", "license"):
        if key not in payload:
            raise EngineError("schema_invalid", key)
    if payload["domain"] not in DOMAINS:
        raise EngineError("domain_invalid", str(payload["domain"]))
    source = payload["source"]
    license_block = payload["license"]
    if not isinstance(source, dict) or not isinstance(license_block, dict):
        raise EngineError("schema_invalid", "source_or_license")
    for key in ("title", "origin", "collected_at", "group"):
        if key not in source:
            raise EngineError("schema_invalid", f"source.{key}")
    title = source["title"]
    group = source["group"]
    if not isinstance(title, str) or not title.strip():
        raise EngineError("schema_invalid", "source.title")
    if not isinstance(group, str) or not group.strip():
        raise EngineError("schema_invalid", "source.group")
    if source["origin"] != "manual":
        raise EngineError("origin_not_manual", str(source["origin"]))
    if "provenance" in source and source["provenance"] not in PROVENANCE:
        raise EngineError("provenance_invalid", str(source["provenance"]))
    collected = source["collected_at"]
    if not isinstance(collected, str):
        raise EngineError("date_invalid")
    try:
        datetime.strptime(collected, "%Y-%m-%d")
    except ValueError as exc:
        raise EngineError("date_invalid") from exc
    source["group"] = group.strip()
    source["title"] = title.strip()
