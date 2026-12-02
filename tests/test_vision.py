"""Image decoding, measurements, and storage outside the training corpus."""

import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from tools.color import rgb_to_hsl
from tools.contrast import linearize_channel, relative_luminance
from vision.analysis.analyze import analyze_image
from vision.errors import VisionError
from vision.evaluation.compare import same_measurements
from vision.features.measure import _linearize
from vision.store import inspect_analyses, load_analysis, save_analysis
import numpy as np


def _png(colors, size=(32, 32), mode="RGB") -> bytes:
    image = Image.new(mode, size, colors)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class DecodeTests(unittest.TestCase):
    def test_png_jpeg_and_webp_are_accepted(self) -> None:
        red = Image.new("RGB", (16, 16), (255, 0, 0))
        for fmt, name in (("PNG", "a.png"), ("JPEG", "a.jpg"), ("WEBP", "a.webp")):
            buffer = BytesIO()
            red.save(buffer, format=fmt)
            report = analyze_image(buffer.getvalue(), filename=name)
            self.assertEqual(report["format"], fmt)
            self.assertEqual(report["image_dimensions"]["width"], 16)

    def test_a_gif_and_a_truncated_file_are_refused(self) -> None:
        buffer = BytesIO()
        Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="GIF")
        with self.assertRaises(VisionError) as gif:
            analyze_image(buffer.getvalue(), filename="a.gif")
        self.assertEqual(gif.exception.reason, "format_unsupported")
        with self.assertRaises(VisionError) as broken:
            analyze_image(b"\x89PNG\r\nnot-an-image", filename="a.png")
        self.assertEqual(broken.exception.reason, "image_invalid")

    def test_size_and_edge_limits_stop_before_a_measurement(self) -> None:
        data = _png((255, 0, 0), size=(8, 8))
        with self.assertRaises(VisionError) as large:
            analyze_image(data, max_bytes=16)
        self.assertEqual(large.exception.reason, "file_too_large")
        with self.assertRaises(VisionError) as edge:
            analyze_image(data, max_edge=4)
        self.assertEqual(edge.exception.reason, "image_too_large")

    def test_alpha_is_dropped_without_darkening_the_color(self) -> None:
        report = analyze_image(_png((255, 0, 0, 128), mode="RGBA"), filename="red.png")
        self.assertIn("alpha_discarded", report["warnings"])
        self.assertEqual(report["dominant_colors"][0]["hex"], "#FF0000")

    def test_a_large_image_keeps_its_original_dimensions(self) -> None:
        report = analyze_image(_png((10, 20, 30), size=(400, 200)), filename="wide.png")
        self.assertIn("resized_for_analysis", report["warnings"])
        self.assertEqual(report["image_dimensions"]["width"], 400)
        self.assertEqual(report["image_dimensions"]["height"], 200)
        self.assertEqual(report["visual_features"]["analyzed_width"], 256)
        self.assertEqual(report["image_dimensions"]["orientation"], "landscape")


class MeasurementTests(unittest.TestCase):
    def test_linearization_matches_the_contrast_engine_on_every_channel(self) -> None:
        for channel in range(256):
            got = float(_linearize(np.array([channel]))[0])
            self.assertAlmostEqual(got, linearize_channel(channel), places=12)

    def test_a_flat_red_image_matches_the_color_and_contrast_engines(self) -> None:
        report = analyze_image(_png((255, 0, 0)))
        hue, saturation, lightness = rgb_to_hsl((255, 0, 0))
        self.assertEqual(hue, 0.0)
        self.assertEqual(report["saturation"]["mean"], f"{saturation:.4f}")
        self.assertEqual(lightness, 50.0)
        self.assertEqual(report["brightness"]["mean"], f"{relative_luminance((255, 0, 0)):.10f}")
        self.assertEqual(report["contrast"]["endpoint_ratio"], f"{1.0:.10f}")
        self.assertEqual(report["visual_features"]["edge_density"], "0.000000")
        self.assertEqual(report["visual_features"]["luminance_centroid"], ["0.5000", "0.5000"])
        self.assertIn("do not identify objects", report["analysis_limits"]["statement"])

    def test_a_black_and_white_split_has_full_contrast_and_an_edge(self) -> None:
        image = Image.new("RGB", (32, 32), (0, 0, 0))
        for x in range(16, 32):
            for y in range(32):
                image.putpixel((x, y), (255, 255, 255))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        report = analyze_image(buffer.getvalue())
        colors = {item["hex"] for item in report["dominant_colors"]}
        self.assertEqual(colors, {"#000000", "#FFFFFF"})
        self.assertEqual(report["contrast"]["endpoint_ratio"], f"{21.0:.10f}")
        self.assertGreater(float(report["visual_features"]["edge_density"]), 0)
        self.assertGreater(float(report["visual_features"]["luminance_centroid"][0]), 0.7)

    def test_the_same_bytes_produce_the_same_report(self) -> None:
        data = _png((0, 128, 255), size=(48, 24))
        self.assertTrue(same_measurements(analyze_image(data), analyze_image(data)))

    def test_a_mismatched_extension_is_only_a_warning(self) -> None:
        report = analyze_image(_png((0, 0, 0)), filename="photo.jpg")
        self.assertEqual(report["format"], "PNG")
        self.assertIn("extension_mismatch", report["warnings"])


class StorageTests(unittest.TestCase):
    def test_the_original_and_the_report_survive_and_a_bad_neighbor_does_not_hide_them(self) -> None:
        data = _png((0, 0, 255))
        report = analyze_image(data)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stored = save_analysis(root, data, report)
            again = save_analysis(root, data, report)
            self.assertEqual(stored.sha256, again.sha256)
            original = root / "storage" / "images" / "originals" / hashlib.sha256(data).hexdigest()
            self.assertEqual(original.read_bytes(), data)
            self.assertFalse((root / "datasets").exists())
            loaded = load_analysis(root, report["image_id"])
            self.assertEqual(loaded.record["brightness"], report["brightness"])
            neighbor = root / "storage" / "images" / "analyses" / ("image-" + "ab" * 16 + ".json")
            neighbor.write_text("{", encoding="utf-8")
            listed = inspect_analyses(root)
            self.assertEqual(len(listed["analyses"]), 1)
            self.assertEqual(listed["damaged"][0]["reason"], "record_corrupt")
            text = (root / "storage" / "images" / "analyses" / f"{report['image_id']}.json").read_text(encoding="utf-8")
            payload = json.loads(text)
            payload["sha256"] = "0" * 64
            (root / "storage" / "images" / "analyses" / f"{report['image_id']}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            with self.assertRaises(VisionError) as broken:
                load_analysis(root, report["image_id"])
            self.assertEqual(broken.exception.reason, "record_corrupt")
            self.assertTrue(original.is_file())


if __name__ == "__main__":
    unittest.main()
