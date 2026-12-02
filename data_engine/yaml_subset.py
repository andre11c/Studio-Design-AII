"""A small YAML subset reader.

Supported syntax: comments, scalar mappings, nested mappings, and lists of
scalars. Tabs are rejected. The reader does not fetch anything and does not
implement the full YAML specification.
"""

from __future__ import annotations

import re


class YamlSubsetError(ValueError):
    """The config text uses syntax this reader does not accept."""


def loads(text: str) -> dict:
    """Parse a YAML subset document into a dictionary."""
    lines = text.splitlines()
    for index, raw in enumerate(lines):
        if "\t" in raw:
            raise YamlSubsetError(f"tabs are not allowed, line {index + 1}")
    parsed, next_index = _parse_mapping(lines, 0, 0)
    while next_index < len(lines) and _is_ignorable(lines[next_index]):
        next_index += 1
    if next_index < len(lines):
        raw = lines[next_index]
        if raw.startswith(" "):
            raise YamlSubsetError(f"unexpected indent, line {next_index + 1}")
        raise YamlSubsetError(f"missing colon, line {next_index + 1}")
    return parsed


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


def _parse_mapping(lines: list[str], index: int, indent: int) -> tuple[dict, int]:
    result: dict = {}
    while index < len(lines):
        raw = lines[index]
        if _is_ignorable(raw):
            index += 1
            continue
        current = _indent_of(raw)
        if current < indent:
            break
        if current > indent:
            raise YamlSubsetError(f"unexpected indent, line {index + 1}")
        stripped = raw.strip()
        if stripped.startswith("- "):
            break
        key, value, has_value = _split_key(stripped, index)
        if key in result:
            raise YamlSubsetError(f"duplicate key {key}, line {index + 1}")
        index += 1
        if has_value:
            result[key] = parse_scalar(value, index - 1)
            continue
        look = index
        while look < len(lines) and _is_ignorable(lines[look]):
            look += 1
        if look < len(lines) and lines[look].strip().startswith("- ") and _indent_of(lines[look]) <= indent:
            raise YamlSubsetError(f"list items must be indented, line {look + 1}")
        if look >= len(lines) or _indent_of(lines[look]) <= indent:
            result[key] = []
            index = look
            continue
        child_indent = _indent_of(lines[look])
        if child_indent < indent + 2:
            raise YamlSubsetError(f"unexpected indent, line {look + 1}")
        if lines[look].strip().startswith("- "):
            items, index = _parse_list(lines, look, child_indent)
            result[key] = items
            continue
        nested, index = _parse_mapping(lines, look, child_indent)
        result[key] = nested
    return result, index


def _parse_list(lines: list[str], index: int, indent: int) -> tuple[list, int]:
    if indent < 2:
        raise YamlSubsetError(f"list items must be indented, line {index + 1}")
    items: list = []
    while index < len(lines):
        raw = lines[index]
        if _is_ignorable(raw):
            index += 1
            continue
        current = _indent_of(raw)
        if current < indent:
            break
        if current != indent:
            raise YamlSubsetError(f"unexpected indent, line {index + 1}")
        stripped = raw.strip()
        if not stripped.startswith("- "):
            break
        token = _strip_comment(stripped[2:]).strip()
        items.append(parse_scalar(token, index))
        index += 1
    return items, index


def _is_ignorable(raw: str) -> bool:
    stripped = raw.strip()
    return not stripped or stripped.startswith("#")


def _indent_of(raw: str) -> int:
    return len(raw) - len(raw.lstrip(" "))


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
