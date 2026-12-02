"""HEX, RGB and HSL conversions, plus fixed hue harmonies.

Angles are part of the result, not a style choice made at runtime:
complementary is 180 degrees, analogous is 30 degrees on either side,
triadic is 120 and 240, split-complementary is 150 and 210.
Tonal steps use lightness 10, 30, 50, 70 and 90 at the source hue
and saturation. The base color in a harmony keeps its original RGB.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from tools.color.errors import ColorError

HARMONY_DEGREES = {
    "complementary": (180,),
    "analogous": (-30, 30),
    "triadic": (120, 240),
    "split_complementary": (150, 210),
}
TONE_LIGHTNESS = (10, 30, 50, 70, 90)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class Color:
    """One opaque sRGB color."""

    red: int
    green: int
    blue: int

    def __post_init__(self) -> None:
        for channel in (self.red, self.green, self.blue):
            _byte_component(channel)

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.red, self.green, self.blue)

    @property
    def hex(self) -> str:
        return f"#{self.red:02X}{self.green:02X}{self.blue:02X}"

    def hsl(self) -> tuple[float, float, float]:
        """Hue in degrees, saturation and lightness in percent."""
        return rgb_to_hsl(self.rgb)


def parse_hex(text: str) -> Color:
    """Read #RGB or #RRGGBB. Alpha forms are refused."""
    if not isinstance(text, str):
        raise ColorError("color_invalid", type(text).__name__)
    raw = text.strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if any(character not in _HEX_DIGITS for character in raw):
        raise ColorError("hex_invalid", text.strip())
    if len(raw) in {4, 8}:
        raise ColorError("alpha_not_supported", text.strip())
    if len(raw) == 3:
        raw = "".join(character * 2 for character in raw)
    if len(raw) != 6:
        raise ColorError("hex_invalid", text.strip())
    return Color(*(int(raw[index : index + 2], 16) for index in (0, 2, 4)))


def parse_rgb(rgb: object) -> Color:
    """Read three integers in 0–255."""
    if isinstance(rgb, (str, bytes)) or not isinstance(rgb, Sequence) or len(rgb) != 3:
        raise ColorError("rgb_invalid", str(rgb))
    return Color(*(_byte_component(channel) for channel in rgb))


def color_from_rgb(red: object, green: object, blue: object) -> Color:
    """Build a color from three channel values."""
    return Color(_byte_component(red), _byte_component(green), _byte_component(blue))


def color_from_hsl(hue: object, saturation: object, lightness: object) -> Color:
    """Build a color from degrees and two percentages. 360 degrees is 0."""
    hue_value = _number(hue, "hue", 0, 360)
    if hue_value == 360:
        hue_value = 0.0
    saturation_value = _number(saturation, "saturation", 0, 100)
    lightness_value = _number(lightness, "lightness", 0, 100)
    return Color(*hsl_to_rgb(hue_value, saturation_value, lightness_value))


def rgb_to_hsl(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert 8-bit sRGB to HSL. Gray colors use hue 0."""
    red, green, blue = (channel / 255 for channel in rgb)
    max_channel = max(red, green, blue)
    min_channel = min(red, green, blue)
    lightness = (max_channel + min_channel) / 2
    if max_channel == min_channel:
        return 0.0, 0.0, lightness * 100
    delta = max_channel - min_channel
    if lightness > 0.5:
        saturation = delta / (2 - max_channel - min_channel)
    else:
        saturation = delta / (max_channel + min_channel)
    if max_channel == red:
        hue = (green - blue) / delta
        if green < blue:
            hue += 6
    elif max_channel == green:
        hue = (blue - red) / delta + 2
    else:
        hue = (red - green) / delta + 4
    return (hue * 60) % 360, saturation * 100, lightness * 100


def hsl_to_rgb(hue: float, saturation: float, lightness: float) -> tuple[int, int, int]:
    """Convert HSL percentages to 8-bit sRGB, rounding half up."""
    saturation_unit = saturation / 100
    lightness_unit = lightness / 100
    chroma = (1 - abs(2 * lightness_unit - 1)) * saturation_unit
    sector = (hue % 360) / 60
    second = chroma * (1 - abs(sector % 2 - 1))
    if sector < 1:
        red, green, blue = chroma, second, 0.0
    elif sector < 2:
        red, green, blue = second, chroma, 0.0
    elif sector < 3:
        red, green, blue = 0.0, chroma, second
    elif sector < 4:
        red, green, blue = 0.0, second, chroma
    elif sector < 5:
        red, green, blue = second, 0.0, chroma
    else:
        red, green, blue = chroma, 0.0, second
    match = lightness_unit - chroma / 2
    return (
        _scale(red + match),
        _scale(green + match),
        _scale(blue + match),
    )


def harmony(color: Color, name: str) -> tuple[Color, ...]:
    """Return the source color, then the harmony colors in offset order."""
    if not isinstance(color, Color):
        raise ColorError("color_invalid", type(color).__name__)
    offsets = HARMONY_DEGREES.get(name)
    if offsets is None:
        raise ColorError("harmony_invalid", str(name))
    hue, saturation, lightness = color.hsl()
    return (color,) + tuple(
        color_from_hsl((hue + offset) % 360, saturation, lightness) for offset in offsets
    )


def palette(color: Color) -> dict[str, tuple[Color, ...]]:
    """Harmonies and the five fixed lightness steps."""
    if not isinstance(color, Color):
        raise ColorError("color_invalid", type(color).__name__)
    hue, saturation, _lightness = color.hsl()
    tones = tuple(color_from_hsl(hue, saturation, step) for step in TONE_LIGHTNESS)
    return {
        "analogous": harmony(color, "analogous"),
        "complementary": harmony(color, "complementary"),
        "split_complementary": harmony(color, "split_complementary"),
        "tones": tones,
        "triadic": harmony(color, "triadic"),
    }


def _byte_component(channel: object) -> int:
    if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255:
        raise ColorError("rgb_invalid", str(channel))
    return channel


def _number(value: object, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ColorError("component_invalid", label)
    if value != value or value < low or value > high:
        raise ColorError("component_invalid", label)
    return float(value)


def _scale(component: float) -> int:
    rounded = math.floor(component * 255 + 0.5)
    if rounded < 0:
        return 0
    if rounded > 255:
        return 255
    return rounded
