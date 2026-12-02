"""Paths and loaders for the corpus kept under datasets/."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from data_engine.clean import doc_id_filename, is_sha256_hex
from data_engine.errors import EngineError


def real_root(root: Path) -> Path:
    """The root the caller named. Only this path may itself be a symlink."""
    return root.resolve()


def layout_dir(root: Path, *parts: str) -> Path:
    """A corpus directory reached without a symlink below the chosen root."""
    current = real_root(root)
    walked: list[str] = []
    for part in parts:
        if not part or part != Path(part).name or part in {".", ".."}:
            raise EngineError("layout_symlink", "/".join(parts))
        walked.append(part)
        current = current / part
        if current.is_symlink() or is_junction(current):
            raise EngineError("layout_symlink", "/".join(walked))
        if current.exists() and not current.is_dir():
            raise EngineError("layout_not_directory", "/".join(walked))
    return current


def corpus_paths(root: Path) -> dict[str, Path]:
    """Locations relative to the repository root."""
    processed = layout_dir(root, "datasets", "processed")
    return {
        "blobs": layout_dir(root, "datasets", "raw", "blobs"),
        "sidecars": layout_dir(root, "datasets", "raw", "sidecars"),
        "documents": layout_dir(root, "datasets", "processed", "documents"),
        "manifest": processed / "manifest.jsonl",
        "duplicates": processed / "duplicates.jsonl",
        "quarantine": processed / "quarantine.jsonl",
        "assignments": layout_dir(root, "datasets", "processed", "splits") / "assignments.jsonl",
        "corrections": processed / "corrections.jsonl",
        "commits": layout_dir(root, "datasets", "processed", "commits"),
        "train_export": layout_dir(root, "datasets", "processed", "tokenizer") / "train.jsonl",
        "stats": layout_dir(root, "datasets", "processed", "reports") / "corpus_stats.json",
    }


def document_path(root: Path, doc_id: str) -> Path:
    """JSON path for one document. The name stays inside the documents directory."""
    return _direct_child(corpus_paths(root)["documents"], f"{doc_id_filename(doc_id)}.json")


def commit_path(root: Path, doc_id: str) -> Path:
    """JSON path for one admission commit."""
    return _direct_child(corpus_paths(root)["commits"], f"{doc_id_filename(doc_id)}.json")


def blob_path(root: Path, raw_sha256: str) -> Path:
    """Path of one source blob. The digest is the file name."""
    if not is_sha256_hex(raw_sha256):
        raise ValueError("blob name is not a sha256 digest")
    return _direct_child(corpus_paths(root)["blobs"], raw_sha256)


def sidecar_path(root: Path, raw_sha256: str) -> Path:
    """Path of the sidecar stored beside a source blob."""
    if not is_sha256_hex(raw_sha256):
        raise ValueError("blob name is not a sha256 digest")
    return _direct_child(corpus_paths(root)["sidecars"], f"{raw_sha256}.json")


def _direct_child(folder: Path, name: str) -> Path:
    """Return folder/name only when name is a single path component."""
    if not name or name != Path(name).name or name in {".", ".."}:
        raise ValueError("path escapes its directory")
    if folder.is_symlink() or is_junction(folder):
        raise EngineError("layout_symlink", folder.name)
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder.resolve():
        raise ValueError("path escapes its directory")
    return path


def is_junction(path: Path) -> bool:
    """True for a Windows directory junction. A symlink is reported separately."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return _stat_is_junction(info)


def _stat_is_junction(info: os.stat_result) -> bool:
    """A directory reparse point that Path.is_symlink does not report."""
    if stat.S_ISLNK(info.st_mode):
        return False
    attributes = getattr(info, "st_file_attributes", 0) or 0
    tag = getattr(info, "st_reparse_tag", 0) or 0
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if not tag and not (attributes & reparse):
        return False
    directory = getattr(stat, "FILE_ATTRIBUTE_DIRECTORY", 0x10)
    return bool(attributes & directory) or stat.S_ISDIR(info.st_mode)


def walk_files(directory: Path, suffix: str) -> list[Path]:
    """Files under a real directory. A directory symlink or junction is not entered."""
    if directory.is_symlink() or is_junction(directory) or not directory.is_dir():
        return []
    found: list[Path] = []
    for entry in os.scandir(directory):
        path = Path(entry.path)
        if is_junction(path):
            continue
        if entry.is_symlink():
            if entry.name.endswith(suffix):
                found.append(path)
            continue
        if entry.is_dir(follow_symlinks=False):
            found.extend(walk_files(path, suffix))
        elif entry.is_file(follow_symlinks=False) and entry.name.endswith(suffix):
            found.append(path)
    return found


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
