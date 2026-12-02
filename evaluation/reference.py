"""Fixed inputs for the contrast and color checks.

The expected contrast figures are the two-decimal WCAG ratios for these pairs.
Harmony hex values follow the angles in tools.color.models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContrastPair:
    """One reference pair and the four text-threshold results."""

    name: str
    foreground: str
    background: str
    ratio: str
    aa_normal: bool
    aaa_normal: bool
    aa_large: bool
    aaa_large: bool


CONTRAST_PAIRS = (
    ContrastPair("black-on-white", "#000000", "#FFFFFF", "21.00", True, True, True, True),
    ContrastPair("white-on-black", "#FFFFFF", "#000000", "21.00", True, True, True, True),
    ContrastPair("white-on-white", "#FFFFFF", "#FFFFFF", "1.00", False, False, False, False),
    ContrastPair("black-on-black", "#000000", "#000000", "1.00", False, False, False, False),
    ContrastPair("gray-767676-on-white", "#767676", "#FFFFFF", "4.54", True, False, True, True),
    ContrastPair("gray-777777-on-white", "#777777", "#FFFFFF", "4.48", False, False, True, False),
)

INVALID_CONTRAST = (
    ("#gg0000", "#000000", "hex_invalid"),
    ("#12", "#000000", "hex_invalid"),
    ("#1234", "#000000", "alpha_not_supported"),
    ("#12345678", "#FFFFFF", "alpha_not_supported"),
    ("", "#000000", "hex_invalid"),
)

TEXT_SIZE_BOUNDARIES = (
    (18, False, "large"),
    (17.9, False, "normal"),
    (14, True, "large"),
    (14, False, "normal"),
    (13.9, True, "normal"),
)

RED_HARMONIES = {
    "complementary": ("#FF0000", "#00FFFF"),
    "analogous": ("#FF0000", "#FF0080", "#FF8000"),
    "triadic": ("#FF0000", "#00FF00", "#0000FF"),
    "split_complementary": ("#FF0000", "#00FF80", "#0080FF"),
}

PRIMARY_HSL = (
    ("#FF0000", (0.0, 100.0, 50.0)),
    ("#00FF00", (120.0, 100.0, 50.0)),
    ("#0000FF", (240.0, 100.0, 50.0)),
    ("#FFFFFF", (0.0, 0.0, 100.0)),
    ("#000000", (0.0, 0.0, 0.0)),
)

INVALID_COLOR = (
    ("hex", "#gg0000", "hex_invalid"),
    ("hex", "#12345678", "alpha_not_supported"),
    ("rgb", (256, 0, 0), "rgb_invalid"),
    ("rgb", (True, 0, 0), "rgb_invalid"),
    ("rgb", (-1, 0, 0), "rgb_invalid"),
    ("hsl", (-1, 0, 0), "component_invalid"),
    ("hsl", (0, 101, 50), "component_invalid"),
    ("hsl", (0, 50, float("nan")), "component_invalid"),
)
