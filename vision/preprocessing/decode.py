"""Open PNG, JPEG, and WEBP bytes and make a bounded RGB copy for measurement.

The copy is not a semantic interpretation of the picture. Dimensions in the
report stay the original ones. Alpha is dropped, not composited onto a background.
"""

from __future__ import annotations

from io import BytesIO

from PIL import Image, UnidentifiedImageError

from vision.errors import VisionError

MAX_BYTES = 8 * 1024 * 1024
MAX_EDGE = 8192
MAX_PIXELS = 20_000_000
ANALYSIS_LONG_EDGE = 256
SUPPORTED = {"PNG": (".png",), "JPEG": (".jpg", ".jpeg"), "WEBP": (".webp",)}


def decode_image(data: bytes, filename: str = "", *, max_bytes: int = MAX_BYTES, max_edge: int = MAX_EDGE):
    """Return the original size, warnings, and the RGB image used for features."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise VisionError("image_invalid")
    if len(data) > max_bytes:
        raise VisionError("file_too_large")
    image, fmt = _open(bytes(data))
    if fmt not in SUPPORTED:
        raise VisionError("format_unsupported")
    width, height = image.size
    if width < 1 or height < 1:
        raise VisionError("image_invalid")
    if width > max_edge or height > max_edge or width * height > MAX_PIXELS:
        raise VisionError("image_too_large")
    warnings = []
    if "A" in image.getbands():
        warnings.append("alpha_discarded")
        channels = image.convert("RGBA").split()
        rgb = Image.merge("RGB", channels[:3])
    else:
        rgb = image.convert("RGB")
    if max(width, height) > ANALYSIS_LONG_EDGE:
        rgb.thumbnail((ANALYSIS_LONG_EDGE, ANALYSIS_LONG_EDGE), Image.Resampling.LANCZOS)
        warnings.append("resized_for_analysis")
    suffix = _suffix(filename)
    if suffix and suffix not in SUPPORTED[fmt]:
        warnings.append("extension_mismatch")
    aspect = width / height
    if aspect >= 5 or aspect <= 0.2:
        warnings.append("extreme_aspect")
    return {
        "format": fmt,
        "width": width,
        "height": height,
        "warnings": warnings,
        "image": rgb,
    }


def _open(data: bytes):
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        try:
            with Image.open(BytesIO(data)) as probe:
                fmt = probe.format
                probe.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()
                return image.copy(), fmt
        except Image.DecompressionBombError as exc:
            raise VisionError("image_too_large") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise VisionError("image_invalid") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def _suffix(filename: str) -> str:
    if not isinstance(filename, str) or "." not in filename:
        return ""
    return "." + filename.rsplit(".", 1)[-1].lower()
