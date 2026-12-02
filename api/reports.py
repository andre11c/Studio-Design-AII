"""Downloadable copies of a saved contrast check.

The numbers are already calculated. This module only formats them.
"""

from __future__ import annotations

import html
import json
import re

_HEX = re.compile(r"^#[0-9A-F]{6}$")


def contrast_json(payload: dict) -> bytes:
    """UTF-8 JSON. The file is the saved check, not a new calculation."""
    body = {
        "background": payload["background"],
        "background_rgb": payload["background_rgb"],
        "check_id": payload["check_id"],
        "checked_at": payload["checked_at"],
        "foreground": payload["foreground"],
        "foreground_rgb": payload["foreground_rgb"],
        "non_text_summary": payload["non_text_summary"],
        "passes_aa_large": payload["passes_aa_large"],
        "passes_aa_normal": payload["passes_aa_normal"],
        "passes_aaa_large": payload["passes_aaa_large"],
        "passes_aaa_normal": payload["passes_aaa_normal"],
        "passes_non_text": payload["passes_non_text"],
        "ratio": payload["ratio"],
        "ratio_text": payload["ratio_text"],
        "schema": "teny-contrast-export-1",
        "summary": payload["summary"],
        "text_size": payload["text_size"],
    }
    return (json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def contrast_html(payload: dict) -> bytes:
    """A single HTML file. It does not load scripts, fonts, or remote images."""
    foreground = _color(payload.get("foreground"))
    background = _color(payload.get("background"))
    rows = "".join(
        "<li><span>{label}</span><strong>{mark}</strong></li>".format(
            label=html.escape(label),
            mark=html.escape("Проходит" if payload.get(key) is True else "Не проходит"),
        )
        for key, label in (
            ("passes_aa_normal", "Обычный текст, AA"),
            ("passes_aaa_normal", "Обычный текст, AAA"),
            ("passes_aa_large", "Крупный текст, AA"),
            ("passes_aaa_large", "Крупный текст, AAA"),
            ("passes_non_text", "Нетекстовые элементы, 1.4.11"),
        )
    )
    document = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Отчёт контраста {html.escape(str(payload.get("check_id", "")))}</title>
  <style>
    body {{ margin: 0; padding: 40px; font-family: "Segoe UI", sans-serif; color: #202631; background: #f5f7fa; }}
    main {{ max-width: 720px; margin: 0 auto; background: #fff; border: 1px solid #e4e8ee; border-radius: 8px; padding: 28px; }}
    .sample {{ margin: 20px 0; padding: 24px; border: 1px solid #e4e8ee; border-radius: 8px; background: {background}; color: {foreground}; }}
    ul {{ list-style: none; padding: 0; }}
    li {{ display: flex; justify-content: space-between; gap: 16px; border-top: 1px solid #e4e8ee; padding: 10px 0; }}
  </style>
</head>
<body>
  <main>
    <p>Teny 0.1.0 · локальный отчёт</p>
    <h1>{html.escape(str(payload.get("foreground", "")))} на {html.escape(str(payload.get("background", "")))}</h1>
    <p class="ratio">{html.escape(str(payload.get("ratio_text", "")))}</p>
    <p>{html.escape(str(payload.get("checked_at", "")))}</p>
    <div class="sample"><p>Образец текста</p></div>
    <p>{html.escape(str(payload.get("summary", "")))}</p>
    <p>{html.escape(str(payload.get("non_text_summary", "")))}</p>
    <ul>{rows}</ul>
  </main>
</body>
</html>
"""
    return document.encode("utf-8")


def _color(value: object) -> str:
    if isinstance(value, str) and _HEX.fullmatch(value):
        return value
    return "#FFFFFF"
