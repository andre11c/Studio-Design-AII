"""WCAG 2.2 contrast ratio.

The steps are the ones in the WCAG definition: sRGB to linear, relative
luminance, then (Lighter + 0.05) / (Darker + 0.05). Thresholds are
1.4.3 (AA) and 1.4.6 (AAA). Large text is 18pt, or 14pt when bold.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.color.errors import ColorError
from tools.color.models import parse_hex as parse_color_hex
from tools.color.models import parse_rgb as parse_color_rgb
from tools.contrast.errors import ContrastError

AA_MINIMUM = {"normal": 4.5, "large": 3.0}
AAA_MINIMUM = {"normal": 7.0, "large": 4.5}
NON_TEXT_MINIMUM = 3.0


@dataclass(frozen=True)
class ContrastReport:
    """One pair, both text sizes, and a sentence for the requested size."""

    foreground: str
    background: str
    foreground_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    foreground_luminance: float
    background_luminance: float
    ratio: float
    text_size: str
    passes_aa_normal: bool
    passes_aaa_normal: bool
    passes_aa_large: bool
    passes_aaa_large: bool
    summary: str

    @property
    def passes_aa(self) -> bool:
        """AA for the requested text size."""
        if self.text_size == "large":
            return self.passes_aa_large
        return self.passes_aa_normal

    @property
    def passes_aaa(self) -> bool:
        """AAA for the requested text size."""
        if self.text_size == "large":
            return self.passes_aaa_large
        return self.passes_aaa_normal

    @property
    def passes_non_text(self) -> bool:
        """WCAG 2.2 criterion 1.4.11. The threshold is 3:1."""
        return self.ratio >= NON_TEXT_MINIMUM

    @property
    def non_text_summary(self) -> str:
        """Russian sentence for graphical objects and user-interface components."""
        shown = f"{self.ratio:.2f}"
        if self.passes_non_text:
            return f"Контраст {shown}:1 проходит WCAG 2.2 1.4.11 для нетекстовых элементов."
        return (
            f"Контраст {shown}:1 не проходит WCAG 2.2 1.4.11: "
            f"нужно не меньше {NON_TEXT_MINIMUM:.1f}:1."
        )


def linearize_channel(channel: int) -> float:
    """Convert one sRGB channel, 0–255, to the WCAG linear value."""
    if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255:
        raise ContrastError("rgb_invalid", str(channel))
    value = channel / 255
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    """WCAG relative luminance for an 8-bit sRGB triple."""
    red, green, blue = rgb
    return (
        0.2126 * linearize_channel(red)
        + 0.7152 * linearize_channel(green)
        + 0.0722 * linearize_channel(blue)
    )


def contrast_ratio(foreground: tuple[int, int, int], background: tuple[int, int, int]) -> float:
    """Contrast ratio. The lighter color is always the numerator."""
    lighter = max(relative_luminance(foreground), relative_luminance(background))
    darker = min(relative_luminance(foreground), relative_luminance(background))
    return (lighter + 0.05) / (darker + 0.05)


def parse_hex(text: str) -> tuple[int, int, int]:
    """Read #RGB or #RRGGBB. Alpha forms are refused."""
    try:
        return parse_color_hex(text).rgb
    except ColorError as exc:
        raise ContrastError(exc.reason, exc.detail) from exc


def format_hex(rgb: tuple[int, int, int]) -> str:
    """Canonical #RRGGBB."""
    red, green, blue = rgb
    return f"#{red:02X}{green:02X}{blue:02X}"


def resolve_text_size(
    text_size: str | None = None,
    point_size: float | None = None,
    bold: bool = False,
) -> str:
    """Return normal or large. 18pt is large. 14pt is large only when bold."""
    if not isinstance(bold, bool):
        raise ContrastError("text_size_invalid", "bold")
    if text_size is not None and point_size is not None:
        raise ContrastError("text_size_conflict")
    if text_size is not None:
        if text_size not in {"normal", "large"}:
            raise ContrastError("text_size_invalid", str(text_size))
        return text_size
    if point_size is None:
        return "normal"
    if isinstance(point_size, bool) or not isinstance(point_size, (int, float)):
        raise ContrastError("text_size_invalid", str(point_size))
    if point_size != point_size or point_size <= 0:
        raise ContrastError("text_size_invalid", str(point_size))
    if point_size >= 18 or (bold and point_size >= 14):
        return "large"
    return "normal"


def check_contrast(
    foreground: object,
    background: object,
    *,
    text_size: str | None = None,
    point_size: float | None = None,
    bold: bool = False,
) -> ContrastReport:
    """Calculate one pair and both WCAG text thresholds."""
    size = resolve_text_size(text_size, point_size, bold)
    foreground_rgb = coerce_color(foreground)
    background_rgb = coerce_color(background)
    foreground_luminance = relative_luminance(foreground_rgb)
    background_luminance = relative_luminance(background_rgb)
    ratio = contrast_ratio(foreground_rgb, background_rgb)
    passes = _passes(ratio)
    aa_minimum = AA_MINIMUM[size]
    aaa_minimum = AAA_MINIMUM[size]
    return ContrastReport(
        foreground=format_hex(foreground_rgb),
        background=format_hex(background_rgb),
        foreground_rgb=foreground_rgb,
        background_rgb=background_rgb,
        foreground_luminance=foreground_luminance,
        background_luminance=background_luminance,
        ratio=ratio,
        text_size=size,
        passes_aa_normal=passes["aa_normal"],
        passes_aaa_normal=passes["aaa_normal"],
        passes_aa_large=passes["aa_large"],
        passes_aaa_large=passes["aaa_large"],
        summary=_summary(ratio, size, passes[f"aa_{size}"], passes[f"aaa_{size}"], aa_minimum, aaa_minimum),
    )


def check_pairs(
    pairs: object,
    *,
    text_size: str | None = None,
    point_size: float | None = None,
    bold: bool = False,
) -> list[ContrastReport]:
    """Calculate every foreground/background pair. One bad pair stops the batch."""
    if not isinstance(pairs, list):
        raise ContrastError("batch_invalid")
    if not pairs:
        raise ContrastError("batch_empty")
    reports = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ContrastError("pair_invalid", str(index))
        try:
            reports.append(
                check_contrast(
                    pair[0],
                    pair[1],
                    text_size=text_size,
                    point_size=point_size,
                    bold=bold,
                )
            )
        except ContrastError as exc:
            raise ContrastError(exc.reason, f"{index}: {exc.detail}".strip()) from exc
    return reports


def coerce_color(color: object) -> tuple[int, int, int]:
    """Accept #RGB, #RRGGBB, an RGB triple, or an object with an rgb triple."""
    if isinstance(color, str):
        return parse_hex(color)
    rgb = getattr(color, "rgb", None)
    if rgb is not None and not isinstance(color, (bytes, bytearray)):
        return parse_rgb(rgb)
    if isinstance(color, (tuple, list)):
        return parse_rgb(color)
    raise ContrastError("color_invalid", type(color).__name__)


def parse_rgb(rgb: object) -> tuple[int, int, int]:
    """Require three integers in 0–255. Boolean values are refused."""
    try:
        return parse_color_rgb(rgb).rgb
    except ColorError as exc:
        raise ContrastError(exc.reason, exc.detail) from exc


def _passes(ratio: float) -> dict[str, bool]:
    return {
        "aa_normal": ratio >= AA_MINIMUM["normal"],
        "aaa_normal": ratio >= AAA_MINIMUM["normal"],
        "aa_large": ratio >= AA_MINIMUM["large"],
        "aaa_large": ratio >= AAA_MINIMUM["large"],
    }


def _summary(
    ratio: float,
    text_size: str,
    passes_aa: bool,
    passes_aaa: bool,
    aa_minimum: float,
    aaa_minimum: float,
) -> str:
    label = "Крупный текст" if text_size == "large" else "Обычный текст"
    shown = f"{ratio:.2f}"
    if passes_aaa:
        return f"Контраст {shown}:1. {label} проходит WCAG 2.2 AA и AAA."
    if passes_aa:
        return (
            f"Контраст {shown}:1. {label} проходит WCAG 2.2 AA "
            f"и не проходит AAA: нужно не меньше {aaa_minimum:.1f}:1."
        )
    return (
        f"Контраст {shown}:1. {label} не проходит WCAG 2.2 AA: "
        f"нужно не меньше {aa_minimum:.1f}:1."
    )
