"""Save color palettes with the same file helpers the contrast checks use.

Records live under storage/palettes/. They are not part of the text corpus.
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
from tools.color.errors import ColorError
from tools.color.models import TONE_LIGHTNESS, palette, parse_hex

SCHEMA = "palette-1"
_ID = re.compile(r"^palette-[0-9a-f]{32}$")
_FIELDS = (
    "analogous",
    "complementary",
    "created_at",
    "hex",
    "hsl",
    "kind",
    "palette_id",
    "rgb",
    "schema",
    "split_complementary",
    "tones",
    "triadic",
)


class PaletteStoreError(ValueError):
    """A saved palette is missing, altered, or not a palette record."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class StoredPalette:
    """One palette after its hash matches a fresh calculation from its HEX color."""

    palette_id: str
    created_at: str
    sha256: str
    payload: dict


def save_palette(root: Path, text: str) -> StoredPalette:
    """Calculate one palette and write it. The caller does not supply the harmony colors."""
    try:
        color = parse_hex(text)
    except ColorError as exc:
        raise PaletteStoreError(exc.reason, exc.detail) from exc
    palette_id = "palette-" + uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    body = _body(palette_id, created_at, color.hex)
    digest = content_sha256(body)
    stored = dict(body)
    stored["sha256"] = digest
    payload = json.dumps(stored, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    write_once_bytes(_record_path(root, palette_id), payload.encode("utf-8"))
    append_jsonl(
        _journal_path(root),
        {"created_at": created_at, "kind": "palette", "palette_id": palette_id, "sha256": digest},
    )
    return load_palette(root, palette_id)


def load_palette(root: Path, palette_id: str) -> StoredPalette:
    """Read one palette and reject it when the hash or the harmony no longer matches."""
    path = _record_path(root, palette_id)
    if not path.is_file():
        raise PaletteStoreError("record_missing", palette_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PaletteStoreError("record_corrupt", palette_id) from exc
    if not isinstance(payload, dict):
        raise PaletteStoreError("record_corrupt", palette_id)
    digest = payload.get("sha256")
    fields = {key: payload.get(key) for key in _FIELDS}
    if set(payload) != set(_FIELDS) | {"sha256"} or not isinstance(digest, str):
        raise PaletteStoreError("record_corrupt", palette_id)
    if payload.get("schema") != SCHEMA or payload.get("palette_id") != palette_id:
        raise PaletteStoreError("record_corrupt", palette_id)
    if payload.get("kind") != "palette":
        raise PaletteStoreError("record_corrupt", palette_id)
    try:
        expected = content_sha256(fields)
    except PaletteStoreError as exc:
        raise PaletteStoreError("record_corrupt", palette_id) from exc
    if expected != digest:
        raise PaletteStoreError("record_corrupt", palette_id)
    _require_time(payload.get("created_at"), palette_id)
    fresh = _body(palette_id, payload["created_at"], payload.get("hex"))
    for key in _FIELDS:
        if key in {"palette_id", "created_at"}:
            continue
        if payload.get(key) != fresh[key]:
            raise PaletteStoreError("record_mismatch", palette_id)
    return StoredPalette(palette_id=palette_id, created_at=payload["created_at"], sha256=digest, payload=fresh)


def inspect_palettes(root: Path) -> tuple[list[StoredPalette], list[dict[str, str]]]:
    """List readable palettes. One damaged file does not hide the others."""
    damaged: list[dict[str, str]] = []
    ordered: list[str] = []
    seen: set[str] = set()
    try:
        rows = _read_journal(root)
    except PaletteStoreError as exc:
        damaged.append({"palette_id": "", "reason": exc.reason})
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            damaged.append({"palette_id": "", "reason": "journal_corrupt"})
            continue
        palette_id = row.get("palette_id")
        if not isinstance(palette_id, str) or palette_id in seen:
            damaged.append(
                {
                    "palette_id": palette_id if isinstance(palette_id, str) else "",
                    "reason": "journal_duplicate" if isinstance(palette_id, str) else "journal_corrupt",
                }
            )
            continue
        seen.add(palette_id)
        ordered.append(palette_id)
    folder = _records_dir(root)
    if folder.exists():
        for path in sorted(folder.glob("palette-*.json")):
            if path.stem not in seen:
                seen.add(path.stem)
                ordered.append(path.stem)
    found: list[StoredPalette] = []
    for palette_id in ordered:
        try:
            found.append(load_palette(root, palette_id))
        except PaletteStoreError as exc:
            damaged.append({"palette_id": palette_id, "reason": exc.reason})
    found.sort(key=lambda item: item.created_at, reverse=True)
    return found, damaged


def delete_palette(root: Path, palette_id: str) -> dict[str, object]:
    """Remove one palette. A corrupt journal is not rewritten."""
    path = _record_path(root, palette_id)
    journal = _journal_path(root)
    rows: list[dict] | None = None
    journal_error: PaletteStoreError | None = None
    if journal.exists():
        try:
            rows = _read_journal(root)
        except PaletteStoreError as exc:
            journal_error = exc
    if journal_error is not None and not path.is_file():
        raise journal_error
    if path.exists() and not path.is_file():
        raise PaletteStoreError("record_corrupt", palette_id)
    removed_file = False
    if path.is_file():
        path.unlink()
        removed_file = True
    dropped = False
    if rows is not None:
        kept = [row for row in rows if row.get("palette_id") != palette_id]
        dropped = len(kept) != len(rows)
        if dropped:
            write_jsonl_atomic(journal, kept)
    if not removed_file and not dropped:
        raise PaletteStoreError("record_missing", palette_id)
    return {"deleted": True, "journal_updated": journal_error is None, "palette_id": palette_id}


def content_sha256(fields: dict) -> str:
    """SHA-256 of the canonical palette fields. sha256 itself is not included."""
    if set(fields) != set(_FIELDS):
        raise PaletteStoreError("record_corrupt", "fields")
    encoded = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _body(palette_id: str, created_at: str, text: object) -> dict:
    if not isinstance(text, str):
        raise PaletteStoreError("record_mismatch", palette_id)
    try:
        color = parse_hex(text)
        groups = palette(color)
    except ColorError as exc:
        raise PaletteStoreError("record_mismatch", palette_id) from exc
    hue, saturation, lightness = color.hsl()
    tones = [
        {"hex": item.hex, "lightness": step}
        for item, step in zip(groups["tones"], TONE_LIGHTNESS, strict=True)
    ]
    return {
        "analogous": [item.hex for item in groups["analogous"]],
        "complementary": [item.hex for item in groups["complementary"]],
        "created_at": created_at,
        "hex": color.hex,
        "hsl": [f"{hue:.1f}", f"{saturation:.1f}", f"{lightness:.1f}"],
        "kind": "palette",
        "palette_id": palette_id,
        "rgb": list(color.rgb),
        "schema": SCHEMA,
        "split_complementary": [item.hex for item in groups["split_complementary"]],
        "tones": tones,
        "triadic": [item.hex for item in groups["triadic"]],
    }


def _require_time(value: object, palette_id: str) -> None:
    if not isinstance(value, str):
        raise PaletteStoreError("record_corrupt", palette_id)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise PaletteStoreError("record_corrupt", palette_id) from exc
    if parsed.tzinfo is None:
        raise PaletteStoreError("record_corrupt", palette_id)


def _records_dir(root: Path) -> Path:
    return root / "storage" / "palettes" / "records"


def _journal_path(root: Path) -> Path:
    return root / "storage" / "palettes" / "journal.jsonl"


def _record_path(root: Path, palette_id: str) -> Path:
    if not isinstance(palette_id, str) or not _ID.fullmatch(palette_id):
        raise PaletteStoreError("palette_id_invalid", str(palette_id))
    folder = _records_dir(root).resolve()
    path = (folder / f"{palette_id}.json").resolve()
    if path.parent != folder:
        raise PaletteStoreError("palette_id_invalid", palette_id)
    return path


def _read_journal(root: Path) -> list[dict]:
    try:
        return read_jsonl(_journal_path(root))
    except EngineError as exc:
        raise PaletteStoreError(exc.reason, exc.detail) from exc
