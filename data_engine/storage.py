"""Immutable files, append-only journals, and the corpus lock."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from data_engine.errors import FileConflict


def write_once_bytes(path: Path, data: bytes) -> str:
    """Create a file or keep identical bytes. Never replace different bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_bytes()
        if current != data:
            raise FileConflict(path.name)
        return "exists"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)
    return "created"


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON object as a single LF-terminated line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL journal. A missing file is an empty journal."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def write_json_atomic(path: Path, payload: dict) -> None:
    """Replace a derived JSON file. Do not use this for source documents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    """Replace a derived JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    body = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
    )
    temporary.write_text(body, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


@contextmanager
def corpus_lock(root: Path):
    """Exclusive lock for one local process. Recovery is deleting a stale lock."""
    lock_path = root / "datasets" / "processed" / ".lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    for _ in range(100):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(0.05)
    if fd is None:
        raise TimeoutError("corpus lock is held")
    try:
        yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)
