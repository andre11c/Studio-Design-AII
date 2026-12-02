"""Local language check based on letter scripts.

This is not a language model. It only checks that a declared language agrees
with the dominant script of the letters in the text.
"""

from __future__ import annotations

import unicodedata

from data_engine.errors import EngineError


def script_ratios(text: str) -> tuple[float, float]:
    """Return the share of Cyrillic and Latin letters among all letters."""
    cyrillic = 0
    latin = 0
    letters = 0
    for character in text:
        if not character.isalpha():
            continue
        letters += 1
        try:
            name = unicodedata.name(character)
        except ValueError:
            continue
        if "CYRILLIC" in name:
            cyrillic += 1
        elif "LATIN" in name:
            latin += 1
    if letters == 0:
        return 0.0, 0.0
    return cyrillic / letters, latin / letters


def check_language(text: str, declared: str, minimum_ratio: float) -> None:
    """Raise EngineError when the declared language does not match the script."""
    if declared not in {"ru", "en"}:
        raise EngineError("language_unsupported", declared)
    cyrillic, latin = script_ratios(text)
    detail = f"cyrillic={cyrillic:.3f},latin={latin:.3f}"
    if declared == "ru" and cyrillic < minimum_ratio:
        raise EngineError("language_mismatch", detail)
    if declared == "en" and latin < minimum_ratio:
        raise EngineError("language_mismatch", detail)
