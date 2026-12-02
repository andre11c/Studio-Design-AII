"""Pixel measurements. These are statistics, not an understanding of the picture.

Relative luminance uses the same sRGB constants as tools.contrast. The endpoint
contrast ratio is calculated by tools.contrast.contrast_ratio.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from tools.contrast import contrast_ratio, format_hex

PALETTE_COLORS = 5
DOMINANT_SHARE = 0.05
EDGE_THRESHOLD = 0.50


def measure(image: Image.Image) -> dict:
    """Measure one RGB image. The caller has already bounded its size."""
    rgb = np.asarray(image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb")
    luminance = relative_luminance_image(rgb)
    bins = palette_bins(image)
    low, high = _percentile_colors(rgb, luminance)
    ratio = contrast_ratio(low, high)
    density = edge_density(luminance)
    center_x, center_y = centroid(luminance)
    return {
        "dominant_colors": _dominant(bins),
        "color_distribution": [_public_bin(item) for item in bins],
        "brightness": {
            "mean": f"{float(luminance.mean()):.10f}",
            "method": "Mean WCAG relative luminance of the analyzed pixels.",
        },
        "saturation": {
            "mean": f"{mean_saturation(rgb):.4f}",
            "method": "Mean HSL saturation, the same channel formula as tools.color.rgb_to_hsl.",
        },
        "contrast": {
            "luminance_std": f"{float(luminance.std()):.10f}",
            "endpoint_ratio": f"{ratio:.10f}",
            "endpoint_colors": [format_hex(low), format_hex(high)],
            "method": (
                "endpoint_ratio is tools.contrast.contrast_ratio between the colors at "
                "the 5th and 95th percentiles of relative luminance."
            ),
        },
        "visual_features": {
            "edge_density": f"{density:.6f}",
            "edge_method": (
                f"Fraction of pixels whose Sobel magnitude on relative luminance "
                f"exceeds {EDGE_THRESHOLD:.2f}."
            ),
            "luminance_centroid": [f"{center_x:.4f}", f"{center_y:.4f}"],
            "analyzed_width": int(rgb.shape[1]),
            "analyzed_height": int(rgb.shape[0]),
        },
    }


def relative_luminance_image(rgb: np.ndarray) -> np.ndarray:
    """WCAG relative luminance for every pixel."""
    red = _linearize(rgb[:, :, 0])
    green = _linearize(rgb[:, :, 1])
    blue = _linearize(rgb[:, :, 2])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def mean_saturation(rgb: np.ndarray) -> float:
    """Mean HSL saturation on the 0–100 scale."""
    value = rgb.astype(np.float64) / 255.0
    max_channel = value.max(axis=2)
    min_channel = value.min(axis=2)
    delta = max_channel - min_channel
    lightness = (max_channel + min_channel) / 2.0
    denominator = np.where(lightness > 0.5, 2.0 - max_channel - min_channel, max_channel + min_channel)
    saturation = np.zeros(delta.shape, dtype=np.float64)
    mask = delta != 0
    saturation[mask] = delta[mask] / denominator[mask]
    return float(saturation.mean() * 100.0)


def palette_bins(image: Image.Image, colors: int = PALETTE_COLORS) -> list[dict]:
    """Median-cut palette. Counts are pixels of the analyzed image, not a ranking of meaning."""
    quantized = image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw = quantized.getpalette() or []
    counted = quantized.getcolors()
    if not counted:
        raise ValueError("palette")
    total = sum(count for count, _index in counted)
    bins = []
    for count, index in counted:
        start = index * 3
        triple = (int(raw[start]), int(raw[start + 1]), int(raw[start + 2]))
        bins.append(
            {
                "hex": format_hex(triple),
                "rgb": [triple[0], triple[1], triple[2]],
                "count": int(count),
                "share": f"{(count / total):.6f}",
            }
        )
    bins.sort(key=lambda item: (-item["count"], item["hex"]))
    return bins


def edge_density(luminance: np.ndarray) -> float:
    """Share of pixels with a strong Sobel edge. A flat image is zero."""
    padded = np.pad(luminance, 1, mode="edge")
    horizontal = (
        padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[1:-1, :-2] - padded[2:, :-2]
    )
    vertical = (
        padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
    )
    magnitude = np.hypot(horizontal, vertical)
    return float(np.mean(magnitude > EDGE_THRESHOLD))


def centroid(luminance: np.ndarray) -> tuple[float, float]:
    """Luminance center of mass, normalized to 0–1. A black image uses the geometric center."""
    total = float(luminance.sum())
    height, width = luminance.shape
    if total == 0:
        return 0.5, 0.5
    rows, columns = np.indices(luminance.shape)
    x_value = float((columns * luminance).sum() / total)
    y_value = float((rows * luminance).sum() / total)
    x_norm = 0.5 if width == 1 else x_value / (width - 1)
    y_norm = 0.5 if height == 1 else y_value / (height - 1)
    return x_norm, y_norm


def _linearize(channel: np.ndarray) -> np.ndarray:
    value = channel.astype(np.float64) / 255.0
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def _percentile_colors(rgb: np.ndarray, luminance: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    flat_lum = luminance.reshape(-1)
    flat_rgb = rgb.reshape(-1, 3)
    order = np.argsort(flat_lum, kind="mergesort")
    last = len(order) - 1
    low = flat_rgb[order[int(last * 0.05)]]
    high = flat_rgb[order[int(last * 0.95)]]
    return _triple(low), _triple(high)


def _triple(channels) -> tuple[int, int, int]:
    return int(channels[0]), int(channels[1]), int(channels[2])


def _dominant(bins: list[dict]) -> list[dict]:
    chosen = [item for item in bins if float(item["share"]) >= DOMINANT_SHARE]
    if not chosen:
        chosen = bins[:1]
    return [_public_bin(item) for item in chosen]


def _public_bin(item: dict) -> dict:
    return {"hex": item["hex"], "rgb": list(item["rgb"]), "count": item["count"], "share": item["share"]}
