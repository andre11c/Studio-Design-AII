"""Finish writes that a crash left incomplete.

A commit file records the document and its journal rows before those rows are
visible. Recovery publishes that commit, appends only missing journal rows,
and drops a trailing partial line. A complete document or a complete blob is
not rewritten.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from data_engine.clean import doc_id_for
from data_engine.corpus import corpus_paths, document_path, iter_document_files
from data_engine.storage import (
    append_jsonl_if_absent,
    canonical_json,
    corpus_lock,
    repair_torn_jsonl,
    replace_incomplete_file,
    write_json_atomic,
    write_once_bytes,
)

JOURNALS = ("manifest", "duplicates", "quarantine", "assignments", "corrections")


@dataclass(frozen=True)
class RecoveryReport:
    """What one recovery pass changed."""

    restored_assignments: int
    restored_manifest_rows: int
    finished_commits: int
    truncated_journals: int
    removed_partials: int
    repaired_blobs: int


def recover(root: Path) -> RecoveryReport:
    """Repair the corpus. Safe to run more than once."""
    with corpus_lock(root):
        return recover_unlocked(root)


def recover_unlocked(root: Path) -> RecoveryReport:
    """Repair while the caller already holds the corpus lock."""
    paths = corpus_paths(root)
    truncated = 0
    for name in JOURNALS:
        if repair_torn_jsonl(paths[name]):
            truncated += 1
    restored_assignments = 0
    restored_manifests = 0
    finished = 0
    commits = paths["commits"]
    if commits.exists():
        for commit_path in sorted(commits.glob("*.json")):
            outcome = _ensure_commit(root, commit_path)
            if outcome is None:
                continue
            restored_assignments += int(outcome[0])
            restored_manifests += int(outcome[1])
            finished += int(outcome[2])
    extra_assignments, extra_manifests = _restore_journals_from_documents(root)
    removed, repaired = _recover_partials(root)
    return RecoveryReport(
        restored_assignments=restored_assignments + extra_assignments,
        restored_manifest_rows=restored_manifests + extra_manifests,
        finished_commits=finished,
        truncated_journals=truncated,
        removed_partials=removed,
        repaired_blobs=repaired,
    )


def publish_admission(root: Path, record: dict, reason: str) -> None:
    """Record one admitted document, then publish its file and journal rows."""
    paths = corpus_paths(root)
    filename = record["doc_id"].split(":", 1)[1]
    commit_path = paths["commits"] / f"{filename}.json"
    assignment = {
        "assigned_at": record["ingested_at"],
        "cluster_key": record["cluster_key"],
        "doc_id": record["doc_id"],
        "reason": reason,
        "split": record["split"],
    }
    manifest = {
        "doc_id": record["doc_id"],
        "domain": record["domain"],
        "ingested_at": record["ingested_at"],
        "language": record["language"],
        "raw_sha256": record["raw_sha256"],
        "split": record["split"],
    }
    if not commit_path.exists():
        write_json_atomic(
            commit_path,
            {
                "applied": False,
                "assignment": assignment,
                "document": record,
                "manifest": manifest,
            },
        )
    _ensure_commit(root, commit_path)


def _ensure_commit(root: Path, commit_path: Path) -> tuple[bool, bool, bool] | None:
    try:
        payload = json.loads(commit_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    record = payload.get("document")
    assignment = payload.get("assignment")
    manifest = payload.get("manifest")
    if not isinstance(record, dict) or not isinstance(assignment, dict) or not isinstance(manifest, dict):
        return None
    doc_id = record.get("doc_id")
    if not isinstance(doc_id, str):
        return None
    try:
        path = document_path(root, doc_id)
    except ValueError:
        return None
    document_bytes = canonical_json(record)
    current = path.read_bytes() if path.exists() else b""
    if not (path.exists() and current == document_bytes):
        if path.exists() and _complete_document(current, doc_id):
            pass
        else:
            replace_incomplete_file(path, document_bytes)
    paths = corpus_paths(root)
    added_assignment = append_jsonl_if_absent(paths["assignments"], assignment, ("doc_id",))
    added_manifest = append_jsonl_if_absent(paths["manifest"], manifest, ("doc_id",))
    finished = payload.get("applied") is not True
    if finished:
        payload["applied"] = True
        write_json_atomic(commit_path, payload)
    return added_assignment, added_manifest, finished


def _restore_journals_from_documents(root: Path) -> tuple[int, int]:
    paths = corpus_paths(root)
    assignments = 0
    manifests = 0
    for path in iter_document_files(root):
        try:
            raw = path.read_bytes()
            document = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(document, dict):
            continue
        doc_id = document.get("doc_id")
        if not isinstance(doc_id, str) or not _complete_document(raw, doc_id):
            continue
        split = document.get("split")
        if split not in {"train", "validation"}:
            continue
        added_assignment = append_jsonl_if_absent(
            paths["assignments"],
            {
                "assigned_at": document.get("ingested_at", ""),
                "cluster_key": document.get("cluster_key", doc_id),
                "doc_id": doc_id,
                "reason": "recovered",
                "split": split,
            },
            ("doc_id",),
        )
        added_manifest = append_jsonl_if_absent(
            paths["manifest"],
            {
                "doc_id": doc_id,
                "domain": document.get("domain", ""),
                "ingested_at": document.get("ingested_at", ""),
                "language": document.get("language", ""),
                "raw_sha256": document.get("raw_sha256", ""),
                "split": split,
            },
            ("doc_id",),
        )
        assignments += int(added_assignment)
        manifests += int(added_manifest)
    return assignments, manifests


def _complete_document(data: bytes, doc_id: str) -> bool:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    text = payload.get("text")
    if not isinstance(text, str) or payload.get("doc_id") != doc_id:
        return False
    try:
        return doc_id_for(text) == doc_id
    except (TypeError, ValueError):
        return False


def _recover_partials(root: Path) -> tuple[int, int]:
    datasets = root / "datasets"
    if not datasets.exists():
        return 0, 0
    blobs = corpus_paths(root)["blobs"]
    removed = 0
    repaired = 0
    for partial in sorted(datasets.rglob("*.partial")):
        if not partial.is_file():
            continue
        data = partial.read_bytes()
        name = partial.name[: -len(".partial")]
        target = partial.with_name(name)
        digest = hashlib.sha256(data).hexdigest()
        if partial.parent == blobs and digest == name:
            state = write_once_bytes(target, data, expected_hash=name)
            if state in {"created", "repaired"}:
                repaired += 1
            if partial.exists():
                partial.unlink()
            removed += 1
            continue
        if target.exists() and target.read_bytes() == data:
            partial.unlink()
            removed += 1
            continue
        partial.unlink()
        removed += 1
    return removed, repaired
