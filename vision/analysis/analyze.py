"""Build one structured vision report from image bytes."""

from __future__ import annotations

import hashlib

from vision.features.measure import measure
from vision.preprocessing.decode import ANALYSIS_LONG_EDGE, decode_image

ANALYSIS_VERSION = "vision-1"


def analyze_image(data: bytes, *, filename: str = "", max_bytes: int | None = None, max_edge: int | None = None) -> dict:
    """Decode, measure, and return the public report. The original bytes are not modified."""
    kwargs = {}
    if max_bytes is not None:
        kwargs["max_bytes"] = max_bytes
    if max_edge is not None:
        kwargs["max_edge"] = max_edge
    decoded = decode_image(data, filename, **kwargs)
    measured = measure(decoded["image"])
    digest = hashlib.sha256(bytes(data)).hexdigest()
    aspect = decoded["width"] / decoded["height"]
    if aspect > 1:
        orientation = "landscape"
    elif aspect < 1:
        orientation = "portrait"
    else:
        orientation = "square"
    return {
        "image_id": f"image-{digest[:32]}",
        "byte_sha256": digest,
        "analysis_version": ANALYSIS_VERSION,
        "format": decoded["format"],
        "image_dimensions": {
            "width": decoded["width"],
            "height": decoded["height"],
            "aspect_ratio": f"{aspect:.4f}",
            "orientation": orientation,
        },
        "dominant_colors": measured["dominant_colors"],
        "color_distribution": measured["color_distribution"],
        "brightness": measured["brightness"],
        "saturation": measured["saturation"],
        "contrast": measured["contrast"],
        "visual_features": measured["visual_features"],
        "warnings": list(decoded["warnings"]),
        "analysis_limits": {
            "long_edge": ANALYSIS_LONG_EDGE,
            "statement": "Features describe pixels. They do not identify objects or layout meaning.",
        },
    }
