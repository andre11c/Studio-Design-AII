"""Repair interrupted Data Engine writes.

A frozen split is never rewritten. A document that disagrees with its
assignment is left in place so export can refuse it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from data_engine.clean import doc_id_filename, doc_id_for, normalize_text, sha256_bytes
from data_engine.config import EngineConfig
from data_engine.corpus import corpus_paths, document_path, load_documents
from data_engine.errors import EngineError, FileConflict
from data_engine.records import document_record
from data_engine.schema import load_sidecar, validate_sidecar
from data_engine.simhash import simhash
from data_engine.storage import append_jsonl, read_jsonl, repair_torn_tail, write_once_bytes


def recover_corpus(
    root: Path,
    config: EngineConfig,
    logger: logging.Logger | None = None,
) -> dict[str, int]:
    """Make journals and content-addressed files readable again."""
    log = logger or logging.getLogger("teny.data_engine.integrity")
    paths = corpus_paths(root)
    report = {
        "journals": 0,
        "blobs_isolated": 0,
        "sidecars_isolated": 0,
        "documents_isolated": 0,
        "documents_rebuilt": 0,
        "manifest_backfill": 0,
        "assignments_backfill": 0,
        "documents_missing": 0,
    }
    for name in ("manifest", "duplicates", "quarantine", "assignments"):
        if repair_torn_tail(paths[name]):
            report["journals"] += 1
            log.info("recover journal=%s torn_tail=removed", paths[name].name)
    report["blobs_isolated"] = _isolate_bad_blobs(paths["blobs"])
    report["sidecars_isolated"] = _isolate_bad_sidecars(paths["sidecars"])
    report["documents_isolated"] = _isolate_bad_documents(paths["documents"])

    present = {item["doc_id"] for item in load_documents(root)}
    by_doc, conflicts = _index_assignments(read_jsonl(paths["assignments"]))
    for doc_id in sorted(conflicts):
        log.info("recover assignment_conflict doc_id=%s", doc_id)
    for doc_id, row in by_doc.items():
        if doc_id in present:
            continue
        if doc_id in conflicts:
            report["documents_missing"] += 1
            log.info("recover document_missing doc_id=%s", doc_id)
            continue
        if _rebuild_document(root, doc_id, row, config, log):
            report["documents_rebuilt"] += 1
            present.add(doc_id)
        else:
            report["documents_missing"] += 1
            log.info("recover document_missing doc_id=%s", doc_id)

    manifest_ids = {
        row.get("doc_id")
        for row in read_jsonl(paths["manifest"])
        if isinstance(row.get("doc_id"), str)
    }
    assigned = set(by_doc) | conflicts
    for item in load_documents(root):
        doc_id = item["doc_id"]
        if doc_id not in assigned and doc_id not in conflicts:
            append_jsonl(
                paths["assignments"],
                {
                    "assigned_at": item["ingested_at"],
                    "cluster_key": item["cluster_key"],
                    "doc_id": doc_id,
                    "reason": "recover",
                    "split": item["split"],
                },
            )
            assigned.add(doc_id)
            report["assignments_backfill"] += 1
            log.info("recover assignment_backfill doc_id=%s split=%s", doc_id, item["split"])
        if doc_id not in manifest_ids:
            append_jsonl(
                paths["manifest"],
                {
                    "doc_id": doc_id,
                    "domain": item["domain"],
                    "ingested_at": item["ingested_at"],
                    "language": item["language"],
                    "raw_sha256": item["raw_sha256"],
                    "split": item["split"],
                },
            )
            manifest_ids.add(doc_id)
            report["manifest_backfill"] += 1
            log.info("recover manifest_backfill doc_id=%s", doc_id)
    if any(report.values()):
        log.info(
            "recover %s",
            " ".join(f"{key}={value}" for key, value in report.items()),
        )
    return report


def _rebuild_document(
    root: Path,
    doc_id: str,
    row: dict,
    config: EngineConfig,
    log: logging.Logger,
) -> bool:
    found = _find_raw(root, doc_id)
    if found is None:
        return False
    raw, raw_sha256 = found
    if b"\x00" in raw:
        return False
    sidecar_path = corpus_paths(root)["sidecars"] / f"{raw_sha256}.json"
    if not sidecar_path.is_file():
        return False
    split = row.get("split")
    if split not in {"train", "validation"}:
        return False
    cluster_key = row.get("cluster_key")
    if not isinstance(cluster_key, str) or not cluster_key.strip():
        cluster_key = doc_id
    ingested_at = row.get("assigned_at") if isinstance(row.get("assigned_at"), str) else None
    try:
        sidecar = load_sidecar(sidecar_path.read_bytes())
        validate_sidecar(sidecar)
        normalized = normalize_text(raw.decode("utf-8"))
    except (EngineError, UnicodeDecodeError, OSError):
        return False
    if doc_id_for(normalized) != doc_id:
        return False
    fingerprint = simhash(normalized, config.simhash_bits, config.simhash_shingle_size)
    record = document_record(
        doc_id,
        raw_sha256,
        normalized,
        sidecar,
        fingerprint,
        split,
        cluster_key,
        config,
        ingested_at,
    )
    payload = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        write_once_bytes(document_path(root, doc_id), payload.encode("utf-8"))
    except FileConflict:
        return False
    log.info("recover document_rebuilt doc_id=%s split=%s", doc_id, split)
    return True


def _find_raw(root: Path, doc_id: str) -> tuple[bytes, str] | None:
    paths = corpus_paths(root)
    candidates: list[str] = []
    for row in read_jsonl(paths["manifest"]):
        raw_sha256 = row.get("raw_sha256")
        if row.get("doc_id") == doc_id and isinstance(raw_sha256, str):
            candidates.append(raw_sha256)
    for raw_sha256 in candidates:
        found = _read_blob(paths["blobs"] / raw_sha256, raw_sha256)
        if found is not None and _blob_matches_doc(found[0], doc_id):
            return found
    folder = paths["blobs"]
    if not folder.exists():
        return None
    for path in sorted(folder.iterdir()):
        if not path.is_file() or not _is_sha256_hex(path.name):
            continue
        found = _read_blob(path, path.name)
        if found is not None and _blob_matches_doc(found[0], doc_id):
            return found
    return None


def _read_blob(path: Path, raw_sha256: str) -> tuple[bytes, str] | None:
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if sha256_bytes(data) != raw_sha256:
        return None
    return data, raw_sha256


def _blob_matches_doc(raw: bytes, doc_id: str) -> bool:
    if b"\x00" in raw:
        return False
    try:
        normalized = normalize_text(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return False
    return doc_id_for(normalized) == doc_id


def _index_assignments(rows: list[dict]) -> tuple[dict[str, dict], set[str]]:
    by_doc: dict[str, dict] = {}
    conflicts: set[str] = set()
    for row in rows:
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str):
            continue
        previous = by_doc.get(doc_id)
        if previous is not None and previous.get("split") != row.get("split"):
            conflicts.add(doc_id)
        by_doc[doc_id] = row
    return by_doc, conflicts


def _isolate_bad_blobs(folder: Path) -> int:
    if not folder.exists():
        return 0
    count = 0
    dest = folder.parent / "blobs_corrupt"
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if not _is_sha256_hex(path.name):
            _move_aside(path, dest)
            count += 1
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if sha256_bytes(data) != path.name:
            _move_aside(path, dest)
            count += 1
    return count


def _isolate_bad_sidecars(folder: Path) -> int:
    if not folder.exists():
        return 0
    count = 0
    dest = folder.parent / "sidecars_corrupt"
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix != ".json" or not _is_sha256_hex(path.stem):
            _move_aside(path, dest)
            count += 1
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            _move_aside(path, dest)
            count += 1
            continue
        if not isinstance(payload, dict):
            _move_aside(path, dest)
            count += 1
    return count


def _isolate_bad_documents(folder: Path) -> int:
    if not folder.exists():
        return 0
    count = 0
    dest = folder.parent / "documents_corrupt"
    for path in sorted(folder.glob("*.json")):
        if _document_is_usable(path):
            continue
        _move_aside(path, dest)
        count += 1
    return count


def _document_is_usable(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    doc_id = payload.get("doc_id")
    text = payload.get("text")
    if not isinstance(doc_id, str) or not isinstance(text, str):
        return False
    try:
        if path.stem != doc_id_filename(doc_id):
            return False
    except ValueError:
        return False
    if doc_id_for(text) != doc_id:
        return False
    if payload.get("split") not in {"train", "validation"}:
        return False
    raw_sha256 = payload.get("raw_sha256")
    if not isinstance(raw_sha256, str) or not _is_sha256_hex(raw_sha256):
        return False
    source = payload.get("source")
    if not isinstance(source, dict):
        return False
    group = source.get("group")
    if not isinstance(group, str) or not group.strip():
        return False
    for key in ("domain", "language", "cluster_key", "ingested_at"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    for key in ("char_count", "word_count", "pretoken_count"):
        if not _is_int(payload.get(key)):
            return False
    return True


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256_hex(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def _move_aside(path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / path.name
    counter = 1
    while target.exists():
        target = dest_dir / f"{path.name}.{counter}"
        counter += 1
    os.replace(path, target)
