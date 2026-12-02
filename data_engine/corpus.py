"""Paths and loaders for the corpus kept under datasets/."""

from __future__ import annotations

import json
from pathlib import Path

from data_engine.clean import doc_id_filename
from data_engine.errors import EngineError


def corpus_paths(root: Path) -> dict[str, Path]:
    """Locations relative to the repository root."""
    processed = root / "datasets" / "processed"
    return {
        "blobs": root / "datasets" / "raw" / "blobs",
        "sidecars": root / "datasets" / "raw" / "sidecars",
        "documents": processed / "documents",
        "manifest": processed / "manifest.jsonl",
        "duplicates": processed / "duplicates.jsonl",
        "quarantine": processed / "quarantine.jsonl",
        "assignments": processed / "splits" / "assignments.jsonl",
        "corrections": processed / "corrections.jsonl",
        "commits": processed / "commits",
        "train_export": processed / "tokenizer" / "train.jsonl",
        "stats": processed / "reports" / "corpus_stats.json",
    }


def document_path(root: Path, doc_id: str) -> Path:
    """JSON path for one document."""
    return corpus_paths(root)["documents"] / f"{doc_id_filename(doc_id)}.json"


def load_documents(root: Path) -> list[dict]:
    """Read every stored document. Order is by filename."""
    documents = []
    for path in _document_files(root):
        try:
            documents.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise EngineError("unreadable_document", path.name) from exc
    return documents


def iter_document_files(root: Path) -> list[Path]:
    """Document JSON paths, excluding incomplete temporary files."""
    return _document_files(root)


def _document_files(root: Path) -> list[Path]:
    folder = corpus_paths(root)["documents"]
    if not folder.exists():
        return []
    return sorted(path for path in folder.glob("*.json") if path.is_file())


def linked_groups(root: Path) -> dict[str, set[str]]:
    """Extra source groups attached to a document by an exact-duplicate ingest."""
    from data_engine.storage import read_jsonl

    links: dict[str, set[str]] = {}
    for record in read_jsonl(corpus_paths(root)["duplicates"]):
        group = record.get("source_group")
        doc_id = record.get("doc_id")
        if isinstance(group, str) and isinstance(doc_id, str) and group:
            links.setdefault(doc_id, set()).add(group)
    return links
