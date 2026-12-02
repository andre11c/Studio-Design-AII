"""Append-only metadata corrections.

The document file and the raw blob stay as they were written. A correction is
a new line in corrections.jsonl. Later reads apply those lines in order.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path

from data_engine.config import EngineConfig
from data_engine.corpus import corpus_paths, linked_groups, load_documents
from data_engine.errors import EngineError
from data_engine.license import check_license
from data_engine.schema import DOMAINS
from data_engine.simhash import simhash
from data_engine.split import Member, member_clusters
from data_engine.storage import append_jsonl, corpus_lock, inspect_jsonl

ALLOWED_FIELDS = frozenset(
    {
        "source.title",
        "source.collected_at",
        "source.group",
        "license.note",
        "license.spdx",
        "license.material_kind",
        "license.distribution_attested",
        "license.holder",
        "license.conditions_accepted",
        "license.original_work",
        "domain",
    }
)

IMMUTABLE_FIELDS = frozenset(
    {
        "text",
        "split",
        "doc_id",
        "raw_sha256",
        "cluster_key",
        "simhash",
        "simhash_bits",
        "ingested_at",
        "pipeline_version",
        "bpe_token_count",
        "pretoken_count",
        "pretoken_method",
        "char_count",
        "word_count",
        "language",
        "source.origin",
    }
)

_BOOL_FIELDS = frozenset(
    {
        "license.distribution_attested",
        "license.conditions_accepted",
        "license.original_work",
    }
)


def correct_metadata(
    root: Path,
    doc_id: str,
    field: str,
    value: object,
    reason: str,
    config: EngineConfig,
) -> dict:
    """Record one metadata change. Refusals do not append a journal line."""
    if not isinstance(reason, str) or not reason.strip() or len(reason.strip()) > 500:
        raise EngineError("correction_rejected", "reason")
    with corpus_lock(root):
        from data_engine.recover import recover_unlocked

        recover_unlocked(root)
        documents = effective_documents(root)
        current = next((item for item in documents if item["doc_id"] == doc_id), None)
        if current is None:
            raise EngineError("correction_unknown_document", doc_id)
        new_value = _coerce(field, value)
        old_value = _get_path(current, field)
        if new_value == old_value:
            raise EngineError("correction_unchanged", field)
        _validate(root, config, current, field, new_value)
        row = {
            "corrected_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "doc_id": doc_id,
            "field": field,
            "new_value": new_value,
            "old_value": old_value,
            "reason": reason.strip(),
        }
        append_jsonl(corpus_paths(root)["corrections"], row)
        from data_engine.export import refresh_derived

        refresh_derived(root, config)
        return row


def effective_documents(root: Path) -> list[dict]:
    """Documents with corrections applied. The files on disk are not changed."""
    rows, problems = inspect_jsonl(corpus_paths(root)["corrections"])
    if problems:
        raise EngineError(problems[0], "corrections.jsonl")
    return apply_corrections(load_documents(root), rows)


def apply_corrections(documents: list[dict], rows: list[dict]) -> list[dict]:
    """Return copies with the allowed correction rows applied in order."""
    copied = [copy.deepcopy(document) for document in documents]
    by_id = {document["doc_id"]: document for document in copied if isinstance(document.get("doc_id"), str)}
    for row in rows:
        if not isinstance(row, dict):
            continue
        field = row.get("field")
        document = by_id.get(row.get("doc_id"))
        if document is None or field not in ALLOWED_FIELDS or "new_value" not in row:
            continue
        _set_path(document, field, row["new_value"])
    return copied


def _validate(root: Path, config: EngineConfig, document: dict, field: str, value: object) -> None:
    if field in IMMUTABLE_FIELDS or field not in ALLOWED_FIELDS:
        raise EngineError("correction_forbidden", field)
    if field == "domain":
        if value not in DOMAINS:
            raise EngineError("correction_rejected", "domain_invalid")
        return
    if field == "source.title":
        if not isinstance(value, str) or not value.strip():
            raise EngineError("correction_rejected", "source.title")
        return
    if field == "source.collected_at":
        if not isinstance(value, str):
            raise EngineError("correction_rejected", "date_invalid")
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise EngineError("correction_rejected", "date_invalid") from exc
        return
    if field == "source.group":
        if not isinstance(value, str) or not value.strip():
            raise EngineError("correction_rejected", "source.group")
        _reject_split_bridge(root, config, document, value.strip())
        return
    if field == "license.note":
        if not isinstance(value, str):
            raise EngineError("correction_rejected", "license.note")
        return
    if field.startswith("license."):
        updated = copy.deepcopy(document["license"])
        updated[field.split(".", 1)[1]] = value
        try:
            check_license(updated, config)
        except EngineError as exc:
            raise EngineError("correction_rejected", exc.reason) from exc


def _reject_split_bridge(root: Path, config: EngineConfig, document: dict, new_group: str) -> None:
    links = linked_groups(root)
    members: list[Member] = []
    for item in effective_documents(root):
        group = new_group if item["doc_id"] == document["doc_id"] else item["source"]["group"]
        groups = {group}
        groups.update(links.get(item["doc_id"], set()))
        members.append(
            Member(
                doc_id=item["doc_id"],
                language=item["language"],
                fingerprint=simhash(item["text"], config.simhash_bits, config.simhash_shingle_size),
                groups=tuple(sorted(groups)),
                split=item["split"],
                is_new=False,
            )
        )
    for cluster in member_clusters(members, config):
        if document["doc_id"] not in {member.doc_id for member in cluster}:
            continue
        splits = {member.split for member in cluster if member.split}
        if len(splits) > 1:
            raise EngineError("correction_rejected", "split_conflict")


def _coerce(field: str, value: object) -> object:
    if field in IMMUTABLE_FIELDS or field not in ALLOWED_FIELDS:
        raise EngineError("correction_forbidden", field)
    if field in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        if value == "true":
            return True
        if value == "false":
            return False
        raise EngineError("correction_rejected", field)
    if field == "source.title" or field == "source.group":
        if not isinstance(value, str):
            raise EngineError("correction_rejected", field)
        return value.strip()
    if not isinstance(value, str):
        raise EngineError("correction_rejected", field)
    return value


def _get_path(document: dict, field: str) -> object:
    if "." not in field:
        return document.get(field)
    head, tail = field.split(".", 1)
    nested = document.get(head)
    if not isinstance(nested, dict):
        return None
    return nested.get(tail)


def _set_path(document: dict, field: str, value: object) -> None:
    if "." not in field:
        document[field] = value
        return
    head, tail = field.split(".", 1)
    nested = document.get(head)
    if not isinstance(nested, dict):
        raise EngineError("correction_rejected", field)
    nested[tail] = value
