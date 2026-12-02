"""Turn contrast and color tools into values the web API can return.

The numbers come from tools.contrast and tools.color. This module does not
calculate luminance or harmony angles itself.
"""

from __future__ import annotations

from pathlib import Path

from tools.color import TONE_LIGHTNESS, palette, parse_hex
from tools.color.store import (
    PaletteStoreError,
    StoredPalette,
    delete_palette,
    inspect_palettes,
    load_palette,
    save_palette,
)
from tools.contrast import ContrastError, check_contrast
from tools.contrast.store import (
    CheckStoreError,
    StoredContrast,
    delete_contrast,
    inspect_contrasts,
    load_contrast,
    save_contrast,
)

_CONTRAST_FIELDS = {"foreground", "background", "text_size", "point_size", "bold"}
_COLOR_FIELDS = {"hex"}


def run_contrast(root: Path, payload: dict) -> dict:
    """Validate one request, calculate it, and store the check."""
    _reject_unknown(payload, _CONTRAST_FIELDS)
    foreground = _text(payload, "foreground")
    background = _text(payload, "background")
    text_size = _optional_choice(payload, "text_size", {"normal", "large"})
    point_size = _optional_number(payload, "point_size")
    bold = _optional_bool(payload, "bold")
    report = check_contrast(
        foreground,
        background,
        text_size=text_size,
        point_size=point_size,
        bold=bold if bold is not None else False,
    )
    stored = save_contrast(
        root,
        report,
        point_size=point_size,
        bold=bold if bold is not None else False,
    )
    return contrast_payload(stored)


def list_contrasts(root: Path) -> dict:
    """Read storage/checks. Damaged records stay in the response without a ratio."""
    found, damaged = inspect_contrasts(root)
    return {
        "checks": [contrast_payload(item) for item in found],
        "damaged": damaged,
    }


def open_contrast(root: Path, check_id: str) -> dict:
    """Read one saved check back from disk."""
    if not isinstance(check_id, str) or len(check_id) > 64:
        raise CheckStoreError("check_id_invalid", "check_id")
    return contrast_payload(load_contrast(root, check_id))


def remove_contrast(root: Path, check_id: str, payload: dict) -> dict:
    """Delete one check after an explicit confirmation. Other files stay."""
    _require_confirmation(payload)
    if not isinstance(check_id, str) or len(check_id) > 64:
        raise CheckStoreError("check_id_invalid", "check_id")
    return delete_contrast(root, check_id)


def run_color(payload: dict) -> dict:
    """Convert one HEX color and return the harmonies from tools.color."""
    return _color_payload(parse_hex(_color_text(payload)))


def save_color(root: Path, payload: dict) -> dict:
    """Calculate a palette and store that result."""
    text = _color_text(payload)
    stored = save_palette(root, text)
    return palette_payload(stored)


def list_palettes(root: Path) -> dict:
    """Read storage/palettes. Damaged records stay in the response."""
    found, damaged = inspect_palettes(root)
    return {
        "damaged": damaged,
        "palettes": [palette_payload(item) for item in found],
    }


def open_palette(root: Path, palette_id: str) -> dict:
    """Read one saved palette back from disk."""
    if not isinstance(palette_id, str) or len(palette_id) > 64:
        raise PaletteStoreError("palette_id_invalid", "palette_id")
    return palette_payload(load_palette(root, palette_id))


def remove_palette(root: Path, palette_id: str, payload: dict) -> dict:
    """Delete one palette after an explicit confirmation."""
    _require_confirmation(payload)
    if not isinstance(palette_id, str) or len(palette_id) > 64:
        raise PaletteStoreError("palette_id_invalid", "palette_id")
    return delete_palette(root, palette_id)


def _color_text(payload: dict) -> str:
    _reject_unknown(payload, _COLOR_FIELDS)
    return _text(payload, "hex")


def _color_payload(color) -> dict:
    groups = palette(color)
    hue, saturation, lightness = color.hsl()
    return {
        "harmonies": {
            name: [item.hex for item in groups[name]]
            for name in ("complementary", "analogous", "triadic", "split_complementary")
        },
        "hex": color.hex,
        "hsl": [hue, saturation, lightness],
        "hsl_text": f"{hue:.1f}° · {saturation:.1f}% · {lightness:.1f}%",
        "rgb": list(color.rgb),
        "rgb_text": f"{color.red}, {color.green}, {color.blue}",
        "tones": [
            {"hex": item.hex, "lightness": step}
            for item, step in zip(groups["tones"], TONE_LIGHTNESS, strict=True)
        ],
    }


def palette_payload(stored: StoredPalette) -> dict:
    """JSON for a palette that has been recalculated from its source color."""
    body = dict(stored.payload)
    hue, saturation, lightness = (float(item) for item in body["hsl"])
    return {
        "created_at": stored.created_at,
        "harmonies": {
            "analogous": body["analogous"],
            "complementary": body["complementary"],
            "split_complementary": body["split_complementary"],
            "triadic": body["triadic"],
        },
        "hex": body["hex"],
        "hsl": [hue, saturation, lightness],
        "hsl_text": f"{hue:.1f}° · {saturation:.1f}% · {lightness:.1f}%",
        "palette_id": stored.palette_id,
        "rgb": body["rgb"],
        "rgb_text": ", ".join(str(channel) for channel in body["rgb"]),
        "tones": body["tones"],
    }


def contrast_payload(stored: StoredContrast) -> dict:
    """JSON for a check that has already been recalculated from its colors."""
    report = stored.report
    return {
        "background": report.background,
        "background_rgb": list(report.background_rgb),
        "bold": stored.bold,
        "check_id": stored.check_id,
        "checked_at": stored.checked_at,
        "foreground": report.foreground,
        "foreground_rgb": list(report.foreground_rgb),
        "passes_aa_large": report.passes_aa_large,
        "passes_aa_normal": report.passes_aa_normal,
        "passes_aaa_large": report.passes_aaa_large,
        "passes_aaa_normal": report.passes_aaa_normal,
        "point_size": stored.point_size,
        "non_text_summary": report.non_text_summary,
        "passes_non_text": report.passes_non_text,
        "ratio": report.ratio,
        "ratio_text": f"{report.ratio:.2f}:1",
        "summary": report.summary,
        "text_size": report.text_size,
    }


def _require_confirmation(payload: dict) -> None:
    _reject_unknown(payload, {"confirm"})
    if payload.get("confirm") is not True:
        raise ContrastError("confirmation_required")


def _reject_unknown(payload: dict, allowed: set[str]) -> None:
    if not isinstance(payload, dict):
        raise ContrastError("json_invalid")
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ContrastError("field_invalid", unknown[0])


def _text(payload: dict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 32:
        raise ContrastError("field_invalid", key)
    return value.strip()


def _optional_choice(payload: dict, key: str, allowed: set[str]) -> str | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if not isinstance(value, str) or value not in allowed:
        raise ContrastError("field_invalid", key)
    return value


def _optional_number(payload: dict, key: str) -> float | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContrastError("field_invalid", key)
    return float(value)


def _optional_bool(payload: dict, key: str) -> bool | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if not isinstance(value, bool):
        raise ContrastError("field_invalid", key)
    return value


__all__ = [
    "list_contrasts",
    "list_palettes",
    "open_contrast",
    "open_palette",
    "remove_contrast",
    "remove_palette",
    "run_color",
    "run_contrast",
    "save_color",
]
