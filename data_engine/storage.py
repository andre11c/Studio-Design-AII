"""Immutable files, append-only journals, and the corpus lock.

A journal line is durable only after it ends with LF and the file is flushed.
An interrupted last line is removed on the next read or append. A lock file
stores the holder PID so a dead process does not block the corpus forever.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from data_engine.errors import EngineError, FileConflict

STALE_EMPTY_LOCK_SECONDS = 300
# Windows text mode rewrites LF. Corpus bytes must stay exact.
_BINARY_WRITE = os.O_WRONLY | getattr(os, "O_BINARY", 0)


def write_once_bytes(path: Path, data: bytes) -> str:
    """Create a file or keep identical bytes. Never replace different bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_bytes()
        if current != data:
            raise FileConflict(path.name)
        return "exists"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | _BINARY_WRITE)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return "created"


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON object as a single LF-terminated line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_torn_tail(path)
    line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    prefix = b""
    if path.exists():
        existing = path.read_bytes()
        if existing and not existing.endswith(b"\n"):
            prefix = b"\n"
    fd = os.open(path, os.O_CREAT | os.O_APPEND | _BINARY_WRITE)
    try:
        if prefix:
            _write_all(fd, prefix)
        _write_all(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL journal. A missing file is an empty journal."""
    if not path.exists():
        return []
    repair_torn_tail(path)
    records = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EngineError("journal_corrupt", f"{path.name}:{index + 1}") from exc
        if not isinstance(payload, dict):
            raise EngineError("journal_corrupt", f"{path.name}:{index + 1}")
        records.append(payload)
    return records


def repair_torn_tail(path: Path) -> bool:
    """Drop an unfinished final line. A complete line without LF is kept."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    head, separator, tail = data.rpartition(b"\n")
    try:
        json.loads(tail.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        repaired = head + separator if separator else b""
        _write_bytes_atomic(path, repaired)
        return True
    return False


def write_json_atomic(path: Path, payload: dict) -> None:
    """Replace a derived JSON file. Do not use this for source documents."""
    body = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _write_bytes_atomic(path, body.encode("utf-8"))


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    """Replace a derived JSONL file."""
    body = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
    )
    _write_bytes_atomic(path, body.encode("utf-8"))


@contextmanager
def corpus_lock(root: Path):
    """Exclusive lock for one local process. A dead holder is cleared."""
    lock_path = root / "datasets" / "processed" / ".lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    for _ in range(100):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | _BINARY_WRITE)
            break
        except FileExistsError:
            if _try_remove_stale_lock(lock_path):
                continue
            time.sleep(0.05)
    if fd is None:
        raise TimeoutError("corpus lock is held")
    try:
        _write_all(fd, f"{os.getpid()}\n".encode("utf-8"))
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | _BINARY_WRITE)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def _pid_alive(pid: int) -> bool:
    """True when the PID exists. Windows signal 0 is Ctrl+C, so it is not used."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except (OSError, OverflowError):
        return False
    return True


def _lock_is_stale(lock_path: Path) -> bool:
    """True when the holder PID is dead, or an empty lock is old."""
    try:
        text = lock_path.read_text(encoding="utf-8")
        age = time.time() - lock_path.stat().st_mtime
    except OSError:
        return False
    pid_text = text.splitlines()[0].strip() if text.splitlines() else ""
    if pid_text:
        try:
            pid = int(pid_text)
        except ValueError:
            return age > STALE_EMPTY_LOCK_SECONDS
        return not _pid_alive(pid)
    return age > STALE_EMPTY_LOCK_SECONDS


def _try_remove_stale_lock(lock_path: Path) -> bool:
    try:
        observed = lock_path.read_text(encoding="utf-8")
    except OSError:
        return False
    if not _lock_is_stale(lock_path):
        return False
    try:
        if lock_path.read_text(encoding="utf-8") != observed:
            return False
        lock_path.unlink()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True
