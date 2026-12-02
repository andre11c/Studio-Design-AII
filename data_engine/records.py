"""Stored document records.

The shape is shared by ingest and by recovery so a rebuilt file matches a
file the pipeline would have written.
"""

from __future__ import annotations

from datetime import datetime, timezone

from data_engine.clean import PRETOKEN_METHOD, words
from data_engine.config import EngineConfig
from data_engine.schema import PROVENANCE


def utc_now() -> str:
    """UTC timestamp used in journals and document records."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def document_record(
    doc_id: str,
    raw_sha256: str,
    text: str,
    sidecar: dict,
    fingerprint: int,
    split: str,
    cluster_key: str,
    config: EngineConfig,
    ingested_at: str | None = None,
) -> dict:
    """Build the JSON object stored under datasets/processed/documents/."""
    license_block = sidecar["license"]
    token_count = len(words(text))
    return {
        "bpe_token_count": None,
        "char_count": len(text),
        "cluster_key": cluster_key,
        "doc_id": doc_id,
        "domain": sidecar["domain"],
        "ingested_at": ingested_at or utc_now(),
        "language": sidecar["language"],
        "license": {
            "conditions_accepted": license_block.get("conditions_accepted") is True,
            "distribution_attested": license_block.get("distribution_attested") is True,
            "holder": license_block.get("holder"),
            "material_kind": license_block.get("material_kind"),
            "attribution": _plain(license_block.get("attribution")),
            "license_url": _plain(license_block.get("license_url")),
            "note": license_block.get("note") if isinstance(license_block.get("note"), str) else "",
            "original_work": license_block.get("original_work") is True,
            "spdx": license_block.get("spdx"),
        },
        "pipeline_version": config.pipeline_version,
        "pretoken_count": token_count,
        "pretoken_method": PRETOKEN_METHOD,
        "raw_sha256": raw_sha256,
        "simhash": f"{fingerprint:016x}",
        "simhash_bits": config.simhash_bits,
        "source": {
            "author": _plain(sidecar["source"].get("author")),
            "collected_at": sidecar["source"]["collected_at"],
            "group": sidecar["source"]["group"],
            "origin": "manual",
            "provenance": _provenance(sidecar["source"].get("provenance")),
            "reference": _plain(sidecar["source"].get("reference")),
            "title": sidecar["source"]["title"],
        },
        "split": split,
        "text": text,
        "word_count": token_count,
    }


def _plain(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _provenance(value: object) -> str:
    """Keep only an explicit class. origin=manual is not provenance."""
    if value in PROVENANCE:
        return str(value)
    return ""
