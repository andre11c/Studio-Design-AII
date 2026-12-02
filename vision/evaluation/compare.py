"""Check that two vision reports describe the same measurements."""

COMPARABLE = (
    "image_id",
    "byte_sha256",
    "analysis_version",
    "format",
    "image_dimensions",
    "dominant_colors",
    "color_distribution",
    "brightness",
    "saturation",
    "contrast",
    "visual_features",
    "warnings",
)


def same_measurements(left: dict, right: dict) -> bool:
    """True when every published measurement matches. This is not a quality score."""
    return all(left.get(key) == right.get(key) for key in COMPARABLE)
