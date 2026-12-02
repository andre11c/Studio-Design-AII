"""Measurements derived from a vision report.

Each metric has a definition, a method, inputs, a value, and a limitation.
None of them is a design-quality percentage.
"""

from __future__ import annotations

from tools.contrast import contrast_ratio, parse_hex

BRIGHTNESS_DARK = 0.20
BRIGHTNESS_LIGHT = 0.70
PALETTE_SHARE = 0.05


def evaluate_image(analysis: dict) -> dict:
    """Turn vision fields into named measurements. Missing fields are refused."""
    colors = analysis.get("dominant_colors")
    brightness = analysis.get("brightness", {}).get("mean") if isinstance(analysis.get("brightness"), dict) else None
    density = (
        analysis.get("visual_features", {}).get("edge_density")
        if isinstance(analysis.get("visual_features"), dict)
        else None
    )
    if not isinstance(colors, list) or not isinstance(brightness, str) or not isinstance(density, str):
        raise ValueError("vision_result_invalid")
    return {
        "metrics": [
            _palette_contrast(colors),
            _brightness_band(brightness),
            _palette_size(analysis.get("color_distribution")),
            _edge_presence(density),
        ],
        "limitations": [
            "These values are measurements. They are not a percentage score of design quality.",
            "Palette contrast uses the quantized colors from Vision, not every pixel.",
        ],
    }


def _palette_contrast(colors: list[dict]) -> dict:
    pairs = []
    for index, left in enumerate(colors):
        for right in colors[index + 1 :]:
            ratio = contrast_ratio(parse_hex(left["hex"]), parse_hex(right["hex"]))
            pairs.append((ratio, left["hex"], right["hex"]))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    value = None
    if pairs:
        ratio, left, right = pairs[0]
        value = {"ratio": f"{ratio:.10f}", "colors": [left, right]}
    return _metric(
        "strongest_palette_contrast",
        "Largest WCAG contrast ratio among the dominant colors.",
        "tools.contrast.contrast_ratio for every pair of dominant colors.",
        ["dominant_colors"],
        value,
        "A single dominant color has no pair, so the value is empty.",
    )


def _brightness_band(mean: str) -> dict:
    value = float(mean)
    if value < BRIGHTNESS_DARK:
        band = "dark"
    elif value > BRIGHTNESS_LIGHT:
        band = "light"
    else:
        band = "mid"
    return _metric(
        "brightness_band",
        "A label for the mean WCAG relative luminance.",
        f"dark below {BRIGHTNESS_DARK:.2f}, light above {BRIGHTNESS_LIGHT:.2f}, otherwise mid.",
        ["brightness.mean"],
        band,
        "The label is a threshold on the mean. It does not judge the design.",
    )


def _palette_size(distribution: object) -> dict:
    count = 0
    if isinstance(distribution, list):
        count = sum(1 for item in distribution if float(item.get("share", 0)) >= PALETTE_SHARE)
    return _metric(
        "palette_size",
        "How many quantized colors cover at least five percent of the analyzed pixels.",
        "Count of color_distribution bins whose share is at least 0.05.",
        ["color_distribution"],
        count,
        "Median-cut quantization can merge colors that a person would still distinguish.",
    )


def _edge_presence(density: str) -> dict:
    return _metric(
        "edge_density",
        "Share of analyzed pixels whose Sobel edge exceeds the vision threshold.",
        "The value is copied from Vision. Design Engine does not recompute the gradient.",
        ["visual_features.edge_density"],
        density,
        "Edge density counts strong luminance changes. It does not find objects or alignment.",
    )


def _metric(name: str, definition: str, method: str, inputs: list[str], value, limitation: str) -> dict:
    return {
        "name": name,
        "definition": definition,
        "method": method,
        "inputs": inputs,
        "value": value,
        "limitations": limitation,
    }
