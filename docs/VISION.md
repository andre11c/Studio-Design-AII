# Teny Vision

Vision measures pixels. It does not name objects, read layout, or score a design as a percentage.

The web page in Teny 0.1.0 does not upload images. The functions below are called from Python: `vision.analysis.analyze.analyze_image` and `core.orchestrator.analyze_image`.

## Input

Accepted content is PNG, JPEG, or WEBP. The format is read from the file, not from the name. A mismatched extension adds the warning `extension_mismatch`.

Limits, checked before the palette is built:

- file size at most 8 MB;
- width and height at most 8192 pixels;
- at most 20 million pixels.

A larger file is refused. Alpha is removed by dropping the alpha channel. It is not composited onto black or white. For measurement, the long side is reduced to 256 pixels. The report still shows the original width and height, and the warning `resized_for_analysis`.

## Report

`analysis_version` is `vision-1`. The id is `image-` plus the first 32 hex characters of the SHA-256 of the original bytes.

| Field | Method | Limitation |
| --- | --- | --- |
| dominant_colors | Pillow median-cut, up to 5 colors, no dither. A color is dominant when its share is at least 0.05. | Quantization merges colors a person might still separate. |
| color_distribution | Pixel counts of those same bins. | Shares are rounded to 6 decimals. |
| brightness.mean | Mean WCAG relative luminance. The sRGB constants match `tools.contrast`. | One number for the whole analyzed image. |
| saturation.mean | Mean HSL saturation, the same channel formula as `tools.color.rgb_to_hsl`. | A flat color matches that function. A photograph is an average. |
| contrast.endpoint_ratio | `tools.contrast.contrast_ratio` between the colors at the 5th and 95th luminance percentiles. | This is not a text-contrast check against a chosen background. |
| visual_features.edge_density | Fraction of pixels whose Sobel magnitude on relative luminance exceeds 0.50. | A flat image is 0. The count is not an object count. |
| visual_features.luminance_centroid | Center of mass of relative luminance, normalized to 0–1. A black image uses the geometric center. | It does not find a subject. |

## Design measurements

`tools.design.image_metrics.evaluate_image` reads the vision report. It does not invent a second luminance.

- `strongest_palette_contrast` — largest WCAG ratio among dominant colors. One color has no pair.
- `brightness_band` — `dark` below 0.20, `light` above 0.70, otherwise `mid`.
- `palette_size` — bins whose share is at least 0.05.
- `edge_density` — copied from Vision.

## Storage

Original bytes go to `storage/images/originals/<sha256>`. The report goes to `storage/images/analyses/image-<32 hex>.json`. The report hash excludes its own `sha256` field. Reading the report checks that hash and checks that the original file still has the recorded byte hash. These files are not written into `datasets/`.

Pillow and NumPy are listed in `requirements-vision.txt`. They are not imported by `api/main.py`. PyTorch is not a dependency of this layer.
