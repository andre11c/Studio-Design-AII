"""Immutable files, append-only journals, and the corpus lock.

Document bytes are published by writing a temporary file, syncing it, and
linking it into place. A second process waits on an OS lock that the kernel
releases if the holder dies. Source blobs are never replaced with different
bytes unless the existing file is a truncated write whose name is its hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from data_engine.corpus import is_junction, layout_dir
from data_engine.errors import EngineError, FileConflict


def write_once_bytes(path: Path, data: bytes, expected_hash: str | None = None) -> str:
    """Create a file or keep identical bytes.

    When expected_hash is set and the existing file does not hash to that
    name, a truncated earlier write is replaced with data that does.
    """
    _mkdir(path.parent)
    if path.is_symlink():
        path.unlink()
    if path.exists():
        current = path.read_bytes()
        if current == data:
            _discard_partial(path)
            return "exists"
        if (
            expected_hash
            and _sha256(current) != expected_hash
            and _sha256(data) == expected_hash
        ):
            _publish(path, data, replace_existing=True)
            return "repaired"
        raise FileConflict(path.name)
    _publish(path, data, replace_existing=False)
    return "created"


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON object and sync it. A symlink is replaced, not followed."""
    _mkdir(path.parent)
    line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd, created = _open_regular(path)
    try:
        end = os.lseek(fd, 0, os.SEEK_END)
        if end > 0:
            os.lseek(fd, -1, os.SEEK_END)
            if os.read(fd, 1) != b"\n":
                raise EngineError("torn_journal", path.name)
            os.lseek(fd, 0, os.SEEK_END)
        _write_all(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)
    if created:
        _fsync_dir(path.parent)


def append_jsonl_if_absent(path: Path, record: dict, identity: tuple[str, ...]) -> bool:
    """Append a record when no existing row has the same identity fields."""
    for existing in read_jsonl(path):
        if all(existing.get(key) == record.get(key) for key in identity):
            return False
    append_jsonl(path, record)
    return True


def read_jsonl(path: Path) -> list[dict]:
    """Read a journal whose lines are complete. A torn tail raises EngineError."""
    records, problems = inspect_jsonl(path)
    if problems:
        raise EngineError(problems[0], path.name)
    return records


def inspect_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Return records and problem codes without changing the file."""
    if path.is_symlink() or not path.exists():
        return [], []
    data = path.read_bytes()
    if not data:
        return [], []
    problems: list[str] = []
    usable = data
    if not data.endswith(b"\n"):
        problems.append("torn_journal")
        head, separator, _tail = data.rpartition(b"\n")
        usable = head + separator if separator else b""
    records = []
    text = usable.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            problems.append("corrupt_journal")
            break
    return records, problems


def repair_torn_jsonl(path: Path) -> bool:
    """Drop only a trailing partial line. A damaged earlier line is left in place.

    The repaired bytes are published with a replace, so a crash while writing
    the temporary file leaves the previous journal unchanged.
    """
    if path.is_symlink():
        path.unlink()
        return True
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
    else:
        repaired = data + b"\n"
    _replace_atomic(path, repaired)
    return True


def write_json_atomic(path: Path, payload: dict) -> None:
    """Replace a derived JSON file. Do not use this for source blobs."""
    _replace_atomic(path, canonical_json(payload))


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    """Replace a derived JSONL file."""
    body = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    _replace_atomic(path, body.encode("utf-8"))


def canonical_json(payload: dict) -> bytes:
    """Stable UTF-8 form used for documents and commit files."""
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def replace_incomplete_file(path: Path, data: bytes) -> str:
    """Publish data when the current file is missing or is an unfinished write."""
    _mkdir(path.parent)
    if path.is_symlink():
        path.unlink()
    if path.exists() and path.read_bytes() == data:
        _discard_partial(path)
        return "exists"
    if path.exists():
        _publish(path, data, replace_existing=True)
        return "repaired"
    _publish(path, data, replace_existing=False)
    return "created"


@contextmanager
def corpus_lock(root: Path, timeout_seconds: float = 30.0):
    """Exclusive lock. The kernel releases it if this process dies."""
    processed = layout_dir(root, "datasets", "processed")
    _mkdir(processed)
    if os.name == "nt":
        fd = _open_lock_file(processed / ".lock")
    else:
        _ensure_lock_marker(processed / ".lock")
        fd = os.open(processed, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        if os.name == "nt":
            _ensure_lock_byte(fd)
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                _try_lock(fd)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("corpus lock is held")
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _publish(path: Path, data: bytes, replace_existing: bool) -> None:
    temporary = _write_temp(path, data)
    try:
        os.link(temporary, path)
    except FileExistsError:
        current = path.read_bytes()
        if current == data:
            return
        if replace_existing:
            os.replace(temporary, path)
            _fsync_file(path)
            _fsync_dir(path.parent)
            return
        raise FileConflict(path.name)
    else:
        _fsync_file(path)
        _fsync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _write_temp(path: Path, data: bytes) -> Path:
    temporary = path.with_name(path.name + ".partial")
    fd = _open_partial(temporary)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_dir(path.parent)
    return temporary


def _open_partial(temporary: Path) -> int:
    """Open a regular temporary file. A symlink is removed before the open."""
    create = os.O_CREAT | os.O_EXCL | os.O_WRONLY | _binary_flag() | _nofollow_flag()
    truncate = os.O_TRUNC | os.O_WRONLY | _binary_flag() | _nofollow_flag()
    for _ in range(2):
        if temporary.is_symlink():
            temporary.unlink()
        try:
            return os.open(temporary, create, 0o644)
        except FileExistsError:
            try:
                return os.open(temporary, truncate, 0o644)
            except OSError:
                if temporary.is_symlink():
                    temporary.unlink()
                    continue
                raise
        except FileNotFoundError:
            # Windows can report this when O_NOFOLLOW is absent and the name is a dangling link.
            if temporary.is_symlink():
                temporary.unlink()
                continue
            raise
    raise OSError("partial path is not a regular file")


def _replace_atomic(path: Path, data: bytes) -> None:
    """Publish a derived file. On POSIX the parent directory is synced after replace."""
    _mkdir(path.parent)
    temporary = _write_temp(path, data)
    os.replace(temporary, path)
    _fsync_file(path)
    _fsync_dir(path.parent)


def _discard_partial(path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    if partial.is_symlink():
        partial.unlink()
        return
    if partial.is_file() and path.is_file() and not path.is_symlink() and partial.read_bytes() == path.read_bytes():
        partial.unlink()


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte. A short os.write is continued, not treated as success."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("incomplete write")
        view = view[written:]


def _ensure_lock_marker(path: Path) -> None:
    """Create a regular marker when the name is absent. Never replace or follow a symlink."""
    if path.is_symlink() or path.exists():
        return
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | _binary_flag() | _nofollow_flag()
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError:
        return
    try:
        _write_all(fd, b"\0")
        os.fsync(fd)
    finally:
        os.close(fd)


def _open_lock_file(path: Path) -> int:
    """Open the Windows lock file. An existing symlink is refused, not removed."""
    if path.is_symlink():
        raise EngineError("lock_symlink", path.name)
    create = os.O_CREAT | os.O_EXCL | os.O_RDWR | _binary_flag() | _nofollow_flag()
    existing = os.O_RDWR | _binary_flag() | _nofollow_flag()
    try:
        return os.open(path, create, 0o644)
    except FileExistsError:
        if path.is_symlink():
            raise EngineError("lock_symlink", path.name)
        return os.open(path, existing)


def _open_regular(path: Path) -> tuple[int, bool]:
    """Open a regular file. A symlink at this path is removed and not followed."""
    create = os.O_CREAT | os.O_EXCL | os.O_RDWR | _binary_flag() | _nofollow_flag()
    existing = os.O_RDWR | _binary_flag() | _nofollow_flag()
    for _ in range(2):
        if path.is_symlink():
            path.unlink()
        try:
            return os.open(path, create, 0o644), True
        except FileExistsError:
            try:
                return os.open(path, existing), False
            except OSError:
                if path.is_symlink():
                    continue
                raise
    raise OSError("path is not a regular file")


def _binary_flag() -> int:
    """Windows translates newlines unless the file is opened with O_BINARY."""
    return getattr(os, "O_BINARY", 0)


def _nofollow_flag() -> int:
    """Refuse to open a symlink where the platform can say so."""
    return getattr(os, "O_NOFOLLOW", 0)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir(path: Path) -> None:
    """Create a directory and, on POSIX, sync its parent so the entry survives a crash."""
    if path.is_symlink() or is_junction(path):
        raise EngineError("layout_symlink", path.name)
    if path.exists() or path == path.parent:
        return
    _mkdir(path.parent)
    if path.is_symlink() or is_junction(path):
        raise EngineError("layout_symlink", path.name)
    path.mkdir(exist_ok=True)
    _fsync_dir(path.parent)


def _fsync_dir(path: Path) -> None:
    """Sync a directory on POSIX. Windows has no portable directory fsync."""
    if os.name == "nt" or not path.exists():
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_lock_byte(fd: int) -> None:
    if os.lseek(fd, 0, os.SEEK_END) == 0:
        os.write(fd, b"\0")
        os.fsync(fd)


def _try_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError("corpus lock is held") from exc
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
