"""Text normalization and content hashes.

Normalization keeps case and punctuation. It only removes encoding noise and
unstable whitespace so the same material produces one document id.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)
PRETOKEN_METHOD = "unicode_words_v1"


def normalize_text(text: str) -> str:
    """Return the canonical form used for hashing, dedup, and export."""
    text = unicodedata.normalize("NFC", text).replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for character in text:
        code = ord(character)
        if character in "\n\t":
            kept.append(character)
        elif code < 32 or code == 127:
            continue
        else:
            kept.append(character)
    lines = [line.rstrip(" \t") for line in "".join(kept).split("\n")]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= 2:
                collapsed.append(line)
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()


def words(text: str) -> list[str]:
    """Split text on Unicode word boundaries."""
    return WORD_PATTERN.findall(text)


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Hex SHA-256 of UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def doc_id_for(text: str) -> str:
    """Stable document id. The filename form omits the colon."""
    return "sha256:" + sha256_text(text)


def doc_id_filename(doc_id: str) -> str:
    """Filesystem name for a document id."""
    prefix = "sha256:"
    if not doc_id.startswith(prefix) or len(doc_id) != len(prefix) + 64:
        raise ValueError("document id is not a sha256 id")
    return doc_id[len(prefix) :]
