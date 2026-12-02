"""Store original images and vision reports outside the training corpus.

Original bytes and the analysis record are separate files. Nothing here writes
to datasets/. A second save of the same analysis returns the first record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from data_engine.errors import EngineError, FileConflict
from data_engine.storage import append_jsonl, write_once_bytes
from vision.errors import VisionError

SCHEMA = "vision-analysis-1"
_ID = re.compile(r"^image-[0-9a-f]{32}$")
_FIELDS = (
    "analysis_version",
    "brightness",
    "byte_sha256",
    "color_distribution",
    "contrast",
    "created_at",
    "dominant_colors",
    "format",
    "image_dimensions",
    "image_id",
    "kind",
    "saturation",
    "schema",
    "visual_features",
    "warnings",
)


@dataclass(frozen=True)
class StoredAnalysis:
    image_id: str
    sha256: str
    record: dict


def save_analysis(root: Path, data: bytes, analysis: dict) -> StoredAnalysis:
    """Write the original once and the report once. Differing bytes for the same id conflict."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise VisionError("image_invalid")
    image_id = analysis.get("image_id")
    path = _record_path(root, image_id)
    digest = hashlib.sha256(bytes(data)).hexdigest()
    if analysis.get("byte_sha256") != digest:
        raise VisionError("record_mismatch", image_id)
    original = _original_path(root, digest)
    try:
        write_once_bytes(original, bytes(data))
    except FileConflict as exc:
        raise VisionError("file_conflict", image_id) from exc
    if path.is_file():
        stored = load_analysis(root, image_id)
        if _scientific(stored.record) == _scientific(_body(analysis, stored.record["created_at"])):
            return stored
        raise VisionError("record_conflict", image_id)
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    body = _body(analysis, created_at)
    content_hash = content_sha256(body)
    payload = dict(body)
    payload["sha256"] = content_hash
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        write_once_bytes(path, encoded)
        append_jsonl(
            _journal_path(root),
            {"image_id": image_id, "byte_sha256": digest, "sha256": content_hash, "created_at": created_at},
        )
    except FileConflict as exc:
        raise VisionError("file_conflict", image_id) from exc
    except EngineError as exc:
        raise VisionError(exc.reason, image_id) from exc
    return load_analysis(root, image_id)


def load_analysis(root: Path, image_id: str) -> StoredAnalysis:
    """Read one report and check its hash. The original file must still match byte_sha256."""
    path = _record_path(root, image_id)
    if not path.is_file():
        raise VisionError("record_missing", image_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VisionError("record_corrupt", image_id) from exc
    if not isinstance(payload, dict):
        raise VisionError("record_corrupt", image_id)
    digest = payload.get("sha256")
    if set(payload) != set(_FIELDS) | {"sha256"} or not isinstance(digest, str):
        raise VisionError("record_corrupt", image_id)
    fields = {key: payload[key] for key in _FIELDS}
    if content_sha256(fields) != digest:
        raise VisionError("record_corrupt", image_id)
    original = _original_path(root, str(payload.get("byte_sha256")))
    if not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest() != payload.get("byte_sha256"):
        raise VisionError("original_missing", image_id)
    return StoredAnalysis(image_id, digest, payload)


def inspect_analyses(root: Path) -> dict:
    """List readable reports. One damaged file does not hide the others."""
    folder = _records_dir(root)
    valid = []
    damaged = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            image_id = path.stem
            if not _ID.fullmatch(image_id):
                damaged.append({"image_id": path.name, "reason": "image_id_invalid"})
                continue
            try:
                valid.append(load_analysis(root, image_id).record)
            except VisionError as exc:
                damaged.append({"image_id": image_id, "reason": exc.reason})
    return {"analyses": valid, "damaged": damaged}


def content_sha256(fields: dict) -> str:
    if set(fields) != set(_FIELDS):
        raise VisionError("record_corrupt", "fields")
    encoded = json.dumps(fields, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _body(analysis: dict, created_at: str) -> dict:
    body = {
        "analysis_version": analysis.get("analysis_version"),
        "brightness": analysis.get("brightness"),
        "byte_sha256": analysis.get("byte_sha256"),
        "color_distribution": analysis.get("color_distribution"),
        "contrast": analysis.get("contrast"),
        "created_at": created_at,
        "dominant_colors": analysis.get("dominant_colors"),
        "format": analysis.get("format"),
        "image_dimensions": analysis.get("image_dimensions"),
        "image_id": analysis.get("image_id"),
        "kind": "vision",
        "saturation": analysis.get("saturation"),
        "schema": SCHEMA,
        "visual_features": analysis.get("visual_features"),
        "warnings": list(analysis.get("warnings") or []),
    }
    if set(body) != set(_FIELDS):
        raise VisionError("record_corrupt", "fields")
    return body


def _scientific(record: dict) -> dict:
    return {key: record[key] for key in _FIELDS if key != "created_at"}


def _records_dir(root: Path) -> Path:
    return root / "storage" / "images" / "analyses"


def _journal_path(root: Path) -> Path:
    return root / "storage" / "images" / "journal.jsonl"


def _original_path(root: Path, digest: str) -> Path:
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise VisionError("image_id_invalid")
    folder = (root / "storage" / "images" / "originals").resolve()
    path = (folder / digest).resolve()
    if path.parent != folder:
        raise VisionError("image_id_invalid")
    return path


def _record_path(root: Path, image_id: object) -> Path:
    if not isinstance(image_id, str) or not _ID.fullmatch(image_id):
        raise VisionError("image_id_invalid", str(image_id))
    folder = _records_dir(root).resolve()
    path = (folder / f"{image_id}.json").resolve()
    if path.parent != folder:
        raise VisionError("image_id_invalid", image_id)
    return path

