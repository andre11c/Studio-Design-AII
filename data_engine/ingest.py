"""Accept one local file into the corpus or record a refusal."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from data_engine.clean import PRETOKEN_METHOD, doc_id_for, normalize_text, sha256_bytes, words
from data_engine.config import EngineConfig
from data_engine.corpus import corpus_paths, document_path, linked_groups, load_documents
from data_engine.errors import EngineError, FileConflict
from data_engine.language import check_language
from data_engine.license import check_license
from data_engine.schema import load_sidecar, validate_sidecar
from data_engine.simhash import simhash
from data_engine.split import Member, decide
from data_engine.storage import append_jsonl, corpus_lock, read_jsonl, write_once_bytes


@dataclass(frozen=True)
class IngestResult:
    """Outcome of one ingest. status is accepted, duplicate, or quarantine."""

    status: str
    reason: str
    doc_id: str
    raw_sha256: str
    split: str


def ingest_file(
    root: Path,
    source_path: Path,
    sidecar_path: Path,
    config: EngineConfig,
    logger: logging.Logger | None = None,
) -> IngestResult:
    """Store original bytes, then admit the document only if every check passes."""
    log = logger or logging.getLogger("teny.data_engine.silent")
    raw = source_path.read_bytes()
    sidecar_bytes = sidecar_path.read_bytes()
    raw_sha256 = sha256_bytes(raw)
    with corpus_lock(root):
        result = _ingest_locked(root, raw, sidecar_bytes, raw_sha256, config, log)
        from data_engine.export import refresh_derived

        refresh_derived(root, config)
    log.info(
        "ingest status=%s reason=%s raw_sha256=%s doc_id=%s split=%s",
        result.status,
        result.reason,
        result.raw_sha256,
        result.doc_id,
        result.split,
    )
    return result


def _ingest_locked(
    root: Path,
    raw: bytes,
    sidecar_bytes: bytes,
    raw_sha256: str,
    config: EngineConfig,
    log: logging.Logger,
) -> IngestResult:
    paths = corpus_paths(root)
    try:
        write_once_bytes(paths["blobs"] / raw_sha256, raw)
    except FileConflict:
        _quarantine(root, "file_conflict", raw_sha256, "blob")
        return IngestResult("quarantine", "file_conflict", "", raw_sha256, "")
    if b"\x00" in raw:
        _quarantine(root, "binary_rejected", raw_sha256, "nul")
        return IngestResult("quarantine", "binary_rejected", "", raw_sha256, "")
    try:
        sidecar_state = write_once_bytes(paths["sidecars"] / f"{raw_sha256}.json", sidecar_bytes)
    except FileConflict:
        _quarantine(root, "sidecar_conflict", raw_sha256, "sidecar")
        log.info("quarantine reason=sidecar_conflict raw_sha256=%s", raw_sha256)
        return IngestResult("quarantine", "sidecar_conflict", "", raw_sha256, "")
    del sidecar_state
    try:
        sidecar = load_sidecar(sidecar_bytes)
        validate_sidecar(sidecar)
        check_license(sidecar["license"], config)
        text = raw.decode("utf-8")
        normalized = normalize_text(text)
        if len(normalized) < config.min_chars:
            raise EngineError("too_short", str(len(normalized)))
        check_language(normalized, sidecar["language"], config.language_script_ratio_min)
    except EngineError as exc:
        _quarantine(root, exc.reason, raw_sha256, exc.detail)
        log.info("quarantine reason=%s raw_sha256=%s", exc.reason, raw_sha256)
        return IngestResult("quarantine", exc.reason, "", raw_sha256, "")
    except UnicodeDecodeError:
        _quarantine(root, "invalid_utf8", raw_sha256, "")
        return IngestResult("quarantine", "invalid_utf8", "", raw_sha256, "")

    doc_id = doc_id_for(normalized)
    fingerprint = simhash(normalized, config.simhash_bits, config.simhash_shingle_size)
    group = sidecar["source"]["group"]
    existing = _members(root, config)
    known = {member.doc_id: member for member in existing}
    if doc_id in known:
        if _raw_already_recorded(root, raw_sha256):
            return IngestResult(
                "duplicate", "exact_duplicate", doc_id, raw_sha256, known[doc_id].split or ""
            )
        return _record_duplicate(root, known[doc_id], group, raw_sha256, sidecar, config)

    new_member = Member(doc_id, sidecar["language"], fingerprint, (group,), None, True)
    decision = decide([*existing, new_member], config)[doc_id]
    if decision.conflict or decision.split is None:
        _quarantine(root, "split_conflict", raw_sha256, decision.cluster_key)
        log.info("quarantine reason=split_conflict raw_sha256=%s", raw_sha256)
        return IngestResult("quarantine", "split_conflict", doc_id, raw_sha256, "")

    record = _document_record(
        doc_id, raw_sha256, normalized, sidecar, fingerprint, decision.split, decision.cluster_key, config
    )
    payload = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    write_once_bytes(document_path(root, doc_id), payload.encode("utf-8"))
    ingested_at = record["ingested_at"]
    append_jsonl(
        paths["manifest"],
        {
            "doc_id": doc_id,
            "domain": record["domain"],
            "ingested_at": ingested_at,
            "language": record["language"],
            "raw_sha256": raw_sha256,
            "split": decision.split,
        },
    )
    append_jsonl(
        paths["assignments"],
        {
            "assigned_at": ingested_at,
            "cluster_key": decision.cluster_key,
            "doc_id": doc_id,
            "reason": decision.reason,
            "split": decision.split,
        },
    )
    return IngestResult("accepted", decision.reason, doc_id, raw_sha256, decision.split)


def _record_duplicate(
    root: Path,
    existing: Member,
    group: str,
    raw_sha256: str,
    sidecar: dict,
    config: EngineConfig,
) -> IngestResult:
    """Keep the original document. Link a new source group only when that is safe."""
    paths = corpus_paths(root)
    if group not in existing.groups:
        occupied = {
            member.split
            for member in _members(root, config)
            if group in member.groups and member.split is not None
        }
        occupied.add(existing.split)
        if len(occupied) > 1:
            _quarantine(root, "split_conflict", raw_sha256, existing.doc_id)
            return IngestResult("quarantine", "split_conflict", existing.doc_id, raw_sha256, "")
    append_jsonl(
        paths["duplicates"],
        {
            "doc_id": existing.doc_id,
            "ingested_at": _now(),
            "license": sidecar["license"].get("spdx", ""),
            "raw_sha256": raw_sha256,
            "source_group": group,
        },
    )
    return IngestResult("duplicate", "exact_duplicate", existing.doc_id, raw_sha256, existing.split or "")


def _raw_already_recorded(root: Path, raw_sha256: str) -> bool:
    paths = corpus_paths(root)
    journals = (paths["manifest"], paths["duplicates"])
    for journal in journals:
        for record in read_jsonl(journal):
            if record.get("raw_sha256") == raw_sha256:
                return True
    return False


def _members(root: Path, config: EngineConfig) -> list[Member]:
    links = linked_groups(root)
    members = []
    for document in load_documents(root):
        groups = {document["source"]["group"]}
        groups.update(links.get(document["doc_id"], set()))
        members.append(
            Member(
                doc_id=document["doc_id"],
                language=document["language"],
                fingerprint=simhash(
                    document["text"], config.simhash_bits, config.simhash_shingle_size
                ),
                groups=tuple(sorted(groups)),
                split=document["split"],
                is_new=False,
            )
        )
    return members


def _document_record(
    doc_id: str,
    raw_sha256: str,
    text: str,
    sidecar: dict,
    fingerprint: int,
    split: str,
    cluster_key: str,
    config: EngineConfig,
) -> dict:
    license_block = sidecar["license"]
    token_count = len(words(text))
    return {
        "bpe_token_count": None,
        "char_count": len(text),
        "cluster_key": cluster_key,
        "doc_id": doc_id,
        "domain": sidecar["domain"],
        "ingested_at": _now(),
        "language": sidecar["language"],
        "license": {
            "conditions_accepted": license_block.get("conditions_accepted") is True,
            "distribution_attested": license_block.get("distribution_attested") is True,
            "holder": license_block.get("holder"),
            "material_kind": license_block.get("material_kind"),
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
            "collected_at": sidecar["source"]["collected_at"],
            "group": sidecar["source"]["group"],
            "origin": "manual",
            "title": sidecar["source"]["title"],
        },
        "split": split,
        "text": text,
        "word_count": token_count,
    }


def _quarantine(root: Path, reason: str, raw_sha256: str, detail: str) -> None:
    append_jsonl(
        corpus_paths(root)["quarantine"],
        {
            "detail": detail,
            "ingested_at": _now(),
            "raw_sha256": raw_sha256,
            "reason": reason,
        },
    )


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
