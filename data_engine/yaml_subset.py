"""A small YAML subset reader for the Data Engine config.

Supported syntax: comments, scalar mappings, and lists of scalars. Tabs are
rejected. The reader does not fetch anything and does not implement the full
YAML specification.
"""

from __future__ import annotations

import re


class YamlSubsetError(ValueError):
    """The config text uses syntax this reader does not accept."""


def loads(text: str) -> dict:
    """Parse a YAML subset document into a dictionary."""
    lines = text.splitlines()
    root: dict = {}
    index = 0
    while index < len(lines):
        raw = lines[index]
        if "\t" in raw:
            raise YamlSubsetError(f"tabs are not allowed, line {index + 1}")
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        if raw.startswith(" "):
            raise YamlSubsetError(f"unexpected indent, line {index + 1}")
        key, value, has_value = _split_key(raw, index)
        if key in root:
            raise YamlSubsetError(f"duplicate key {key}, line {index + 1}")
        if not has_value:
            items: list = []
            index += 1
            while index < len(lines):
                item_line = lines[index]
                if "\t" in item_line:
                    raise YamlSubsetError(f"tabs are not allowed, line {index + 1}")
                item_stripped = item_line.strip()
                if not item_stripped or item_stripped.startswith("#"):
                    index += 1
                    continue
                if item_stripped.startswith("- "):
                    if not item_line.startswith("  "):
                        raise YamlSubsetError(f"list items must be indented, line {index + 1}")
                    items.append(parse_scalar(_strip_comment(item_stripped[2:]).strip(), index))
                    index += 1
                    continue
                break
            root[key] = items
            continue
        root[key] = parse_scalar(value, index)
        index += 1
    return root


def parse_scalar(token: str, line_index: int = 0):
    """Parse one scalar token. line_index is reserved for callers that report positions."""
    del line_index
    if token == "" or token in {"null", "Null", "NULL", "~"}:
        return None
    if token in {"true", "True", "TRUE"}:
        return True
    if token in {"false", "False", "FALSE"}:
        return False
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {'"', "'"}:
        return token[1:-1]
    if re.fullmatch(r"[+-]?\d+", token):
        return int(token)
    if re.fullmatch(r"[+-]?(?:\d+\.\d+|\d+\.|\.\d+)", token):
        return float(token)
    return token


def _split_key(raw: str, index: int) -> tuple[str, str, bool]:
    if ":" not in raw:
        raise YamlSubsetError(f"missing colon, line {index + 1}")
    key, rest = raw.split(":", 1)
    key = key.strip()
    if not key or any(character.isspace() for character in key):
        raise YamlSubsetError(f"invalid key, line {index + 1}")
    value = _strip_comment(rest).strip()
    return key, value, bool(value)


def _strip_comment(text: str) -> str:
    quote: str | None = None
    for position, character in enumerate(text):
        if character in {'"', "'"}:
            quote = None if quote == character else character if quote is None else quote
            continue
        if character == "#" and quote is None:
            return text[:position]
    return text
