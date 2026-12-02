"""Save contrast checks with the existing file storage.

Records live under storage/checks/. The bytes are written by data_engine.storage,
the same helpers the corpus uses for JSON and journals. This module does not
write into datasets/.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from data_engine.errors import EngineError
from data_engine.storage import append_jsonl, read_jsonl, write_jsonl_atomic, write_once_bytes
from tools.contrast.errors import ContrastError
from tools.contrast.wcag import ContrastReport, check_contrast

SCHEMA = "contrast-check-1"
_ID = re.compile(r"^contrast-[0-9a-f]{32}$")
_FIELDS = (
    "background",
    "background_rgb",
    "bold",
    "check_id",
    "checked_at",
    "foreground",
    "foreground_luminance",
    "foreground_rgb",
    "kind",
    "passes_aa_large",
    "passes_aa_normal",
    "passes_aaa_large",
    "passes_aaa_normal",
    "point_size",
    "ratio",
    "schema",
    "summary",
    "text_size",
)


class CheckStoreError(ValueError):
    """A saved check is missing, altered, or not a contrast record."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class StoredContrast:
    """One saved check after its hash and recalculation both succeed."""

    check_id: str
    checked_at: str
    sha256: str
    point_size: float | None
    bold: bool
    report: ContrastReport


def save_contrast(
    root: Path,
    report: ContrastReport,
    *,
    point_size: float | None = None,
    bold: bool = False,
) -> StoredContrast:
    """Write one immutable check and return it after a read-back."""
    if not isinstance(report, ContrastReport):
        raise CheckStoreError("report_invalid")
    point = _point_size(point_size)
    if not isinstance(bold, bool):
        raise CheckStoreError("text_size_invalid", "bold")
    check_id = "contrast-" + uuid.uuid4().hex
    checked_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    body = _body(check_id, checked_at, report, point, bold)
    digest = content_sha256(body)
    stored = dict(body)
    stored["sha256"] = digest
    payload = json.dumps(stored, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    write_once_bytes(_record_path(root, check_id), payload.encode("utf-8"))
    append_jsonl(
        _journal_path(root),
        {
            "check_id": check_id,
            "checked_at": checked_at,
            "kind": "contrast",
            "sha256": digest,
        },
    )
    return load_contrast(root, check_id)


def load_contrast(root: Path, check_id: str) -> StoredContrast:
    """Read one check and reject it when the hash or the ratio does not match."""
    return _load_file(root, check_id)


def delete_contrast(root: Path, check_id: str) -> dict[str, object]:
    """Remove one check. Other records, the corpus, and a corrupt journal stay in place."""
    path = _record_path(root, check_id)
    journal = _journal_path(root)
    rows: list[dict] | None = None
    journal_error: CheckStoreError | None = None
    if journal.exists():
        try:
            rows = _read_journal(root)
        except CheckStoreError as exc:
            journal_error = exc
    if journal_error is not None and not path.is_file():
        raise journal_error
    if path.exists() and not path.is_file():
        raise CheckStoreError("record_corrupt", check_id)
    removed_file = False
    if path.is_file():
        path.unlink()
        removed_file = True
    dropped = False
    if rows is not None:
        kept = [row for row in rows if row.get("check_id") != check_id]
        dropped = len(kept) != len(rows)
        if dropped:
            write_jsonl_atomic(journal, kept)
    if not removed_file and not dropped:
        raise CheckStoreError("record_missing", check_id)
    return {
        "check_id": check_id,
        "deleted": True,
        "journal_updated": journal_error is None,
    }


def inspect_contrasts(root: Path) -> tuple[list[StoredContrast], list[dict[str, str]]]:
    """List readable checks and name the records that cannot be opened.

    A damaged file does not hide the others. restore_contrasts still refuses
    the whole set when a record disagrees with its journal line.
    """
    damaged: list[dict[str, str]] = []
    ordered: list[str] = []
    seen: set[str] = set()
    try:
        rows = _read_journal(root)
    except CheckStoreError as exc:
        damaged.append({"check_id": "", "reason": exc.reason})
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            damaged.append({"check_id": "", "reason": "journal_corrupt"})
            continue
        check_id = row.get("check_id")
        if not isinstance(check_id, str) or check_id in seen:
            damaged.append(
                {
                    "check_id": check_id if isinstance(check_id, str) else "",
                    "reason": "journal_duplicate" if isinstance(check_id, str) else "journal_corrupt",
                }
            )
            continue
        seen.add(check_id)
        ordered.append(check_id)
    folder = _records_dir(root)
    if folder.exists():
        for path in sorted(folder.glob("contrast-*.json")):
            if path.stem not in seen:
                seen.add(path.stem)
                ordered.append(path.stem)
    found: list[StoredContrast] = []
    for check_id in ordered:
        try:
            found.append(load_contrast(root, check_id))
        except CheckStoreError as exc:
            damaged.append({"check_id": check_id, "reason": exc.reason})
    found.sort(key=lambda item: item.checked_at, reverse=True)
    return found, damaged


def restore_contrasts(root: Path) -> list[StoredContrast]:
    """Read every check. A record file without a journal line is indexed again."""
    rows = _read_journal(root)
    found: list[StoredContrast] = []
    seen: set[str] = set()
    for row in rows:
        check_id = row.get("check_id")
        if not isinstance(check_id, str) or check_id in seen:
            detail = check_id if isinstance(check_id, str) else _journal_path(root).name
            reason = "journal_duplicate" if isinstance(check_id, str) else "journal_corrupt"
            raise CheckStoreError(reason, detail)
        seen.add(check_id)
        stored = _load_file(root, check_id)
        if row.get("sha256") != stored.sha256 or row.get("checked_at") != stored.checked_at:
            raise CheckStoreError("record_mismatch", check_id)
        if row.get("kind") != "contrast":
            raise CheckStoreError("record_mismatch", check_id)
        found.append(stored)
    folder = _records_dir(root)
    backfilled: list[StoredContrast] = []
    if folder.exists():
        for path in sorted(folder.glob("contrast-*.json")):
            if path.stem in seen:
                continue
            stored = _load_file(root, path.stem)
            append_jsonl(
                _journal_path(root),
                {
                    "check_id": stored.check_id,
                    "checked_at": stored.checked_at,
                    "kind": "contrast",
                    "sha256": stored.sha256,
                },
            )
            backfilled.append(stored)
    backfilled.sort(key=lambda item: (item.checked_at, item.check_id))
    return found + backfilled


def content_sha256(fields: dict) -> str:
    """SHA-256 of the canonical check fields. sha256 itself is not included."""
    if set(fields) != set(_FIELDS):
        raise CheckStoreError("record_corrupt", "fields")
    encoded = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _body(
    check_id: str,
    checked_at: str,
    report: ContrastReport,
    point_size: float | None,
    bold: bool,
) -> dict:
    return {
        "background": report.background,
        "background_rgb": list(report.background_rgb),
        "bold": bold,
        "check_id": check_id,
        "checked_at": checked_at,
        "foreground": report.foreground,
        "foreground_luminance": f"{report.foreground_luminance:.10f}",
        "foreground_rgb": list(report.foreground_rgb),
        "kind": "contrast",
        "passes_aa_large": report.passes_aa_large,
        "passes_aa_normal": report.passes_aa_normal,
        "passes_aaa_large": report.passes_aaa_large,
        "passes_aaa_normal": report.passes_aaa_normal,
        "point_size": point_size,
        "ratio": f"{report.ratio:.10f}",
        "schema": SCHEMA,
        "summary": report.summary,
        "text_size": report.text_size,
    }


def _load_file(root: Path, check_id: str) -> StoredContrast:
    path = _record_path(root, check_id)
    if not path.is_file():
        raise CheckStoreError("record_missing", check_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckStoreError("record_corrupt", check_id) from exc
    if not isinstance(payload, dict):
        raise CheckStoreError("record_corrupt", check_id)
    digest = payload.get("sha256")
    fields = {key: payload.get(key) for key in _FIELDS}
    if set(payload) != set(_FIELDS) | {"sha256"} or not isinstance(digest, str):
        raise CheckStoreError("record_corrupt", check_id)
    if payload.get("schema") != SCHEMA or payload.get("check_id") != check_id:
        raise CheckStoreError("record_corrupt", check_id)
    if payload.get("kind") != "contrast":
        raise CheckStoreError("record_corrupt", check_id)
    try:
        expected = content_sha256(fields)
    except CheckStoreError as exc:
        raise CheckStoreError("record_corrupt", check_id) from exc
    if expected != digest:
        raise CheckStoreError("record_corrupt", check_id)
    _require_time(payload.get("checked_at"), check_id)
    report = _recalculate(payload, check_id)
    point_size = payload.get("point_size")
    if point_size is not None and isinstance(point_size, bool):
        raise CheckStoreError("record_corrupt", check_id)
    if not isinstance(payload.get("bold"), bool):
        raise CheckStoreError("record_corrupt", check_id)
    return StoredContrast(
        check_id=check_id,
        checked_at=payload["checked_at"],
        sha256=digest,
        point_size=point_size,
        bold=payload["bold"],
        report=report,
    )


def _recalculate(payload: dict, check_id: str) -> ContrastReport:
    text_size = payload.get("text_size")
    if text_size not in {"normal", "large"}:
        raise CheckStoreError("record_corrupt", check_id)
    try:
        fresh = check_contrast(payload.get("foreground"), payload.get("background"), text_size=text_size)
    except ContrastError as exc:
        raise CheckStoreError("record_mismatch", check_id) from exc
    expected = {
        "background": fresh.background,
        "background_rgb": list(fresh.background_rgb),
        "foreground": fresh.foreground,
        "foreground_luminance": f"{fresh.foreground_luminance:.10f}",
        "foreground_rgb": list(fresh.foreground_rgb),
        "passes_aa_large": fresh.passes_aa_large,
        "passes_aa_normal": fresh.passes_aa_normal,
        "passes_aaa_large": fresh.passes_aaa_large,
        "passes_aaa_normal": fresh.passes_aaa_normal,
        "ratio": f"{fresh.ratio:.10f}",
        "summary": fresh.summary,
        "text_size": fresh.text_size,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise CheckStoreError("record_mismatch", check_id)
    return fresh


def _require_time(value: object, check_id: str) -> None:
    if not isinstance(value, str):
        raise CheckStoreError("record_corrupt", check_id)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise CheckStoreError("record_corrupt", check_id) from exc
    if parsed.tzinfo is None:
        raise CheckStoreError("record_corrupt", check_id)


def _point_size(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckStoreError("text_size_invalid", "point_size")
    if value != value or value <= 0:
        raise CheckStoreError("text_size_invalid", "point_size")
    return value


def _records_dir(root: Path) -> Path:
    return root / "storage" / "checks" / "records"


def _journal_path(root: Path) -> Path:
    return root / "storage" / "checks" / "journal.jsonl"


def _record_path(root: Path, check_id: str) -> Path:
    if not isinstance(check_id, str) or not _ID.fullmatch(check_id):
        raise CheckStoreError("check_id_invalid", str(check_id))
    folder = _records_dir(root).resolve()
    path = (folder / f"{check_id}.json").resolve()
    if path.parent != folder:
        raise CheckStoreError("check_id_invalid", check_id)
    return path


def _read_journal(root: Path) -> list[dict]:
    try:
        return read_jsonl(_journal_path(root))
    except EngineError as exc:
        raise CheckStoreError(exc.reason, exc.detail) from exc
