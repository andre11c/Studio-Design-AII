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

from data_engine.clean import doc_id_filename, doc_id_for
from data_engine.corpus import commit_path, corpus_paths, document_path, iter_document_files, layout_dir, walk_files
from data_engine.errors import EngineError
from data_engine.storage import (
    append_jsonl_if_absent,
    canonical_json,
    corpus_lock,
    inspect_jsonl,
    repair_torn_jsonl,
    replace_incomplete_file,
    write_json_atomic,
    write_once_bytes,
)

JOURNALS = ("manifest", "duplicates", "quarantine", "assignments", "corrections")


@dataclass(frozen=True)
class RecoveryReport:
    """What one recovery pass changed. Conflicts are counted and left untouched."""

    restored_assignments: int
    restored_manifest_rows: int
    finished_commits: int
    truncated_journals: int
    removed_partials: int
    repaired_blobs: int
    skipped_conflicts: int


@dataclass(frozen=True)
class _CommitOutcome:
    added_assignment: bool = False
    added_manifest: bool = False
    finished: bool = False
    skipped: bool = False


def commit_is_consistent(payload: dict) -> bool:
    """True when the commit's document, split, and manifest describe one admission."""
    if not isinstance(payload, dict):
        return False
    record = payload.get("document")
    assignment = payload.get("assignment")
    manifest = payload.get("manifest")
    if not isinstance(record, dict) or not isinstance(assignment, dict) or not isinstance(manifest, dict):
        return False
    doc_id = record.get("doc_id")
    split = record.get("split")
    if not isinstance(doc_id, str) or split not in {"train", "validation"}:
        return False
    try:
        doc_id_filename(doc_id)
    except ValueError:
        return False
    if assignment.get("doc_id") != doc_id or manifest.get("doc_id") != doc_id:
        return False
    if assignment.get("split") != split or manifest.get("split") != split:
        return False
    if assignment.get("cluster_key") != record.get("cluster_key"):
        return False
    if manifest.get("raw_sha256") != record.get("raw_sha256"):
        return False
    if manifest.get("domain") != record.get("domain") or manifest.get("language") != record.get("language"):
        return False
    return True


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
    skipped = 0
    covered: set[str] = set()
    commits = paths["commits"]
    if commits.exists():
        for commit_path in sorted(commits.glob("*.json")):
            covered.add(f"sha256:{commit_path.stem}")
            outcome = _ensure_commit(root, commit_path)
            restored_assignments += int(outcome.added_assignment)
            restored_manifests += int(outcome.added_manifest)
            finished += int(outcome.finished)
            skipped += int(outcome.skipped)
    extra_assignments, extra_manifests = _restore_journals_from_documents(root, covered)
    removed, repaired = _recover_partials(root)
    return RecoveryReport(
        restored_assignments=restored_assignments + extra_assignments,
        restored_manifest_rows=restored_manifests + extra_manifests,
        finished_commits=finished,
        truncated_journals=truncated,
        removed_partials=removed,
        repaired_blobs=repaired,
        skipped_conflicts=skipped,
    )


def publish_admission(root: Path, record: dict, reason: str) -> None:
    """Record one admitted document, then publish its file and journal rows."""
    commit_file = commit_path(root, record["doc_id"])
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
    if not commit_file.exists():
        write_json_atomic(
            commit_file,
            {
                "applied": False,
                "assignment": assignment,
                "document": record,
                "manifest": manifest,
            },
        )
    outcome = _ensure_commit(root, commit_file)
    if outcome.skipped:
        raise EngineError("commit_conflict", record["doc_id"])


def _ensure_commit(root: Path, commit_path: Path) -> _CommitOutcome:
    """Finish one commit. A conflict or an ambiguous row is left as it is."""
    try:
        payload = json.loads(commit_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return _CommitOutcome(skipped=True)
    if not commit_is_consistent(payload):
        return _CommitOutcome(skipped=True)
    record = payload["document"]
    assignment = payload["assignment"]
    manifest = payload["manifest"]
    doc_id = record["doc_id"]
    try:
        path = document_path(root, doc_id)
    except ValueError:
        return _CommitOutcome(skipped=True)
    paths = corpus_paths(root)
    assignment_rows = _rows_for(paths["assignments"], doc_id)
    manifest_rows = _rows_for(paths["manifest"], doc_id)
    if len(assignment_rows) > 1 or len(manifest_rows) > 1:
        return _CommitOutcome(skipped=True)
    if assignment_rows and not _agrees(assignment_rows[0], assignment, ("doc_id", "split", "cluster_key")):
        return _CommitOutcome(skipped=True)
    if manifest_rows and not _agrees(
        manifest_rows[0], manifest, ("doc_id", "split", "raw_sha256", "domain", "language")
    ):
        return _CommitOutcome(skipped=True)
    state = _document_state(path, doc_id, record)
    if state == "conflict":
        return _CommitOutcome(skipped=True)
    if state in {"missing", "incomplete"}:
        replace_incomplete_file(path, canonical_json(record))
    added_assignment = False
    added_manifest = False
    if not assignment_rows:
        added_assignment = append_jsonl_if_absent(paths["assignments"], assignment, ("doc_id",))
    if not manifest_rows:
        added_manifest = append_jsonl_if_absent(paths["manifest"], manifest, ("doc_id",))
    finished = payload.get("applied") is not True
    if finished:
        payload["applied"] = True
        write_json_atomic(commit_path, payload)
    return _CommitOutcome(added_assignment, added_manifest, finished, False)


def _restore_journals_from_documents(root: Path, covered: set[str]) -> tuple[int, int]:
    """Backfill journals only for a complete document that has no commit."""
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
        if not isinstance(doc_id, str) or doc_id in covered or not _complete_document(raw, doc_id):
            continue
        split = document.get("split")
        if split not in {"train", "validation"}:
            continue
        existing_assignments = _rows_for(paths["assignments"], doc_id)
        existing_manifest = _rows_for(paths["manifest"], doc_id)
        if len(existing_assignments) > 1 or len(existing_manifest) > 1:
            continue
        if existing_assignments and existing_assignments[0].get("split") != split:
            continue
        if existing_manifest and existing_manifest[0].get("split") != split:
            continue
        if not existing_assignments:
            assignments += int(
                append_jsonl_if_absent(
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
            )
        if not existing_manifest:
            manifests += int(
                append_jsonl_if_absent(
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
            )
    return assignments, manifests


def _rows_for(path: Path, doc_id: str) -> list[dict]:
    rows, problems = inspect_jsonl(path)
    if "corrupt_journal" in problems:
        raise EngineError("corrupt_journal", path.name)
    return [row for row in rows if isinstance(row, dict) and row.get("doc_id") == doc_id]


def _agrees(row: dict, expected: dict, keys: tuple[str, ...]) -> bool:
    return all(row.get(key) == expected.get(key) for key in keys)


def _document_state(path: Path, doc_id: str, record: dict) -> str:
    if not path.exists():
        return "missing"
    current = path.read_bytes()
    if current == canonical_json(record):
        return "match"
    try:
        parsed = json.loads(current.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "incomplete"
    if parsed == record:
        return "match"
    if _complete_document(current, doc_id):
        return "conflict"
    return "incomplete"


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
    datasets = layout_dir(root, "datasets")
    if not datasets.exists():
        return 0, 0
    blobs = corpus_paths(root)["blobs"]
    removed = 0
    repaired = 0
    for partial in sorted(walk_files(datasets, ".partial")):
        if partial.is_symlink():
            partial.unlink()
            removed += 1
            continue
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
