"""Deterministic WCAG 2.2 contrast. This package does not call a model."""

from tools.contrast.errors import ContrastError
from tools.contrast.wcag import (
    NON_TEXT_MINIMUM,
    ContrastReport,
    check_contrast,
    check_pairs,
    contrast_ratio,
    format_hex,
    linearize_channel,
    parse_hex,
    parse_rgb,
    relative_luminance,
    resolve_text_size,
)

__all__ = [
    "NON_TEXT_MINIMUM",
    "ContrastError",
    "ContrastReport",
    "check_contrast",
    "check_pairs",
    "contrast_ratio",
    "format_hex",
    "linearize_channel",
    "parse_hex",
    "parse_rgb",
    "relative_luminance",
    "resolve_text_size",
]
