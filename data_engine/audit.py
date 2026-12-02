"""Read-only integrity check. Audit never repairs and never rewrites a file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from data_engine.clean import doc_id_for, sha256_bytes, sha256_text
from data_engine.config import EngineConfig
from data_engine.corpus import blob_path, corpus_paths, iter_document_files, layout_dir, real_root, walk_files
from data_engine.correct import ALLOWED_FIELDS, apply_corrections
from data_engine.recover import commit_is_consistent
from data_engine.simhash import simhash
from data_engine.split import Member, member_clusters
from data_engine.storage import corpus_lock, inspect_jsonl


@dataclass(frozen=True)
class Finding:
    """One integrity problem. detail must not contain document text."""

    code: str
    subject: str
    detail: str


def audit_corpus(root: Path, config: EngineConfig) -> list[Finding]:
    """Report damaged files, missing rows, and split leaks. Do not change them."""
    with corpus_lock(root):
        findings = _audit_unlocked(root, config)
    return sorted(findings, key=lambda item: (item.code, item.subject, item.detail))


def _audit_unlocked(root: Path, config: EngineConfig) -> list[Finding]:
    findings: list[Finding] = []
    paths = corpus_paths(root)
    _audit_partials(root, findings)
    journals = {
        "manifest": _audit_journal(paths["manifest"], findings),
        "duplicates": _audit_journal(paths["duplicates"], findings),
        "quarantine": _audit_journal(paths["quarantine"], findings),
        "assignments": _audit_journal(paths["assignments"], findings),
        "corrections": _audit_journal(paths["corrections"], findings),
    }
    documents: dict[str, dict] = {}
    usable: list[dict] = []
    for path in iter_document_files(root):
        parsed = _read_object(path)
        if parsed is None:
            findings.append(Finding("unreadable_document", path.name, "json"))
            continue
        doc_id = parsed.get("doc_id")
        text = parsed.get("text")
        subject = doc_id if isinstance(doc_id, str) else path.name
        if not isinstance(text, str) or not isinstance(doc_id, str) or doc_id_for(text) != doc_id:
            findings.append(Finding("doc_id_mismatch", subject, path.name))
        else:
            usable.append(parsed)
        if isinstance(doc_id, str):
            documents[doc_id] = parsed
        raw_sha = parsed.get("raw_sha256")
        if isinstance(raw_sha, str):
            try:
                stored = blob_path(root, raw_sha)
            except ValueError:
                findings.append(Finding("corrupt_blob", "blob", "name"))
            else:
                _audit_blob(stored, raw_sha, findings)
    _audit_assignments(journals["assignments"], documents, findings)
    _audit_manifest(journals["manifest"], documents, findings)
    _audit_corrections(journals["corrections"], set(documents), findings)
    _audit_commits(paths["commits"], documents, findings)
    _audit_clusters(usable, journals["corrections"], journals["duplicates"], config, findings)
    _audit_export(paths["train_export"], usable, findings)
    return findings


def _audit_partials(root: Path, findings: list[Finding]) -> None:
    datasets = layout_dir(root, "datasets")
    if not datasets.exists():
        return
    anchor = real_root(root)
    for partial in sorted(walk_files(datasets, ".partial")):
        if partial.is_symlink() or not partial.is_file():
            continue
        findings.append(Finding("incomplete_partial", partial.relative_to(anchor).as_posix(), "partial"))


def _audit_journal(path: Path, findings: list[Finding]) -> list[dict]:
    records, problems = inspect_jsonl(path)
    for problem in problems:
        findings.append(Finding(problem, path.name, "journal"))
    return [record for record in records if isinstance(record, dict)]


def _read_object(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _audit_blob(path: Path, raw_sha: str, findings: list[Finding]) -> None:
    if not path.exists():
        findings.append(Finding("missing_blob", raw_sha, "blob"))
        return
    current = sha256_bytes(path.read_bytes())
    if current != raw_sha or current != path.name:
        findings.append(Finding("corrupt_blob", raw_sha, "blob"))


def _audit_assignments(rows: list[dict], documents: dict[str, dict], findings: list[Finding]) -> None:
    seen: dict[str, str] = {}
    for row in rows:
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str):
            findings.append(Finding("extra_assignment", "assignments.jsonl", "doc_id"))
            continue
        split = row.get("split")
        if doc_id in seen:
            findings.append(Finding("duplicate_assignment", doc_id, "assignments.jsonl"))
            if seen[doc_id] != split:
                findings.append(Finding("assignment_mismatch", doc_id, "assignments.jsonl"))
        seen[doc_id] = split if isinstance(split, str) else ""
        if doc_id not in documents:
            findings.append(Finding("extra_assignment", doc_id, "assignments.jsonl"))
            continue
        if documents[doc_id].get("split") != split:
            findings.append(Finding("assignment_mismatch", doc_id, "assignments.jsonl"))
    for doc_id, document in documents.items():
        if doc_id not in seen:
            findings.append(Finding("missing_assignment", doc_id, "assignments.jsonl"))
        elif document.get("split") not in {"train", "validation"}:
            findings.append(Finding("assignment_mismatch", doc_id, "split"))


def _audit_manifest(rows: list[dict], documents: dict[str, dict], findings: list[Finding]) -> None:
    seen: set[str] = set()
    for row in rows:
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str) or doc_id not in documents:
            continue
        if doc_id in seen:
            findings.append(Finding("duplicate_manifest", doc_id, "manifest.jsonl"))
        seen.add(doc_id)
        document = documents[doc_id]
        for key in ("raw_sha256", "split", "domain", "language"):
            if row.get(key) != document.get(key):
                findings.append(Finding("manifest_mismatch", doc_id, key))
                break
    for doc_id in documents:
        if doc_id not in seen:
            findings.append(Finding("missing_manifest", doc_id, "manifest.jsonl"))


def _audit_corrections(rows: list[dict], known: set[str], findings: list[Finding]) -> None:
    for row in rows:
        doc_id = row.get("doc_id")
        field = row.get("field")
        subject = doc_id if isinstance(doc_id, str) else "corrections.jsonl"
        if not isinstance(doc_id, str) or doc_id not in known:
            findings.append(Finding("correction_unknown_document", subject, "corrections.jsonl"))
        if not isinstance(field, str) or field not in ALLOWED_FIELDS:
            findings.append(Finding("correction_forbidden_field", subject, str(field or "")))


def _audit_commits(folder: Path, documents: dict[str, dict], findings: list[Finding]) -> None:
    if not folder.exists():
        return
    for path in sorted(folder.glob("*.json")):
        payload = _read_object(path)
        if payload is None:
            findings.append(Finding("unreadable_commit", path.name, "json"))
            continue
        if not commit_is_consistent(payload):
            findings.append(Finding("commit_conflict", path.name, "commit"))
        if payload.get("applied") is not True:
            findings.append(Finding("unapplied_commit", path.name, "commit"))
        record = payload.get("document")
        if not isinstance(record, dict):
            findings.append(Finding("unreadable_commit", path.name, "document"))
            continue
        doc_id = record.get("doc_id")
        if isinstance(doc_id, str) and doc_id in documents and documents[doc_id] != record:
            text = documents[doc_id].get("text")
            if isinstance(text, str) and doc_id_for(text) == doc_id:
                findings.append(Finding("commit_mismatch", doc_id, path.name))


def _audit_clusters(
    documents: list[dict],
    corrections: list[dict],
    duplicates: list[dict],
    config: EngineConfig,
    findings: list[Finding],
) -> None:
    effective = apply_corrections(documents, corrections)
    links: dict[str, set[str]] = {}
    for row in duplicates:
        group = row.get("source_group")
        doc_id = row.get("doc_id")
        if isinstance(group, str) and group and isinstance(doc_id, str):
            links.setdefault(doc_id, set()).add(group)
    members: list[Member] = []
    for document in effective:
        text = document.get("text")
        doc_id = document.get("doc_id")
        language = document.get("language")
        source = document.get("source")
        if not isinstance(text, str) or not isinstance(doc_id, str) or not isinstance(language, str):
            continue
        if not isinstance(source, dict) or not isinstance(source.get("group"), str):
            continue
        groups = {source["group"]}
        groups.update(links.get(doc_id, set()))
        members.append(
            Member(
                doc_id=doc_id,
                language=language,
                fingerprint=simhash(text, config.simhash_bits, config.simhash_shingle_size),
                groups=tuple(sorted(groups)),
                split=document.get("split") if isinstance(document.get("split"), str) else None,
                is_new=False,
            )
        )
    for cluster in member_clusters(members, config):
        splits = {member.split for member in cluster if member.split}
        if len(splits) > 1:
            key = min(member.doc_id for member in cluster)
            findings.append(Finding("split_cluster_conflict", key, "cluster"))


def _audit_export(path: Path, documents: list[dict], findings: list[Finding]) -> None:
    """Check the train export for damage, validation leaks, missing rows, and strangers."""
    train_text = {
        item["doc_id"]: sha256_text(item["text"])
        for item in documents
        if item.get("split") == "train" and isinstance(item.get("doc_id"), str) and isinstance(item.get("text"), str)
    }
    validation_ids = {item["doc_id"] for item in documents if item.get("split") == "validation"}
    validation_hashes = {
        sha256_text(item["text"])
        for item in documents
        if item.get("split") == "validation" and isinstance(item.get("text"), str)
    }
    if not path.exists():
        for doc_id in sorted(train_text):
            findings.append(Finding("export_missing", doc_id, "train.jsonl"))
        return
    rows, problems = inspect_jsonl(path)
    for problem in problems:
        code = "torn_export" if problem == "torn_journal" else "corrupt_export"
        findings.append(Finding(code, path.name, "export"))
    present: set[str] = set()
    mismatched: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            findings.append(Finding("corrupt_export", path.name, "export"))
            continue
        doc_id = row.get("doc_id") if isinstance(row.get("doc_id"), str) else ""
        text = row.get("text")
        text_hash = sha256_text(text) if isinstance(text, str) else ""
        if doc_id in validation_ids or (text_hash and text_hash in validation_hashes):
            findings.append(Finding("validation_in_export", doc_id or path.name, "train.jsonl"))
        if doc_id in train_text:
            if text_hash == train_text[doc_id]:
                present.add(doc_id)
            else:
                mismatched.add(doc_id)
                findings.append(Finding("export_mismatch", doc_id, "train.jsonl"))
        elif doc_id not in validation_ids:
            findings.append(Finding("export_foreign", doc_id or path.name, "train.jsonl"))
    for doc_id in sorted(train_text):
        if doc_id not in present and doc_id not in mismatched:
            findings.append(Finding("export_missing", doc_id, "train.jsonl"))
