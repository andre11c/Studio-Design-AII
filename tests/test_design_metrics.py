"""Design measurements taken from a vision report. No quality percentage."""

import unittest

from tools.design.image_metrics import evaluate_image
from vision.analysis.analyze import analyze_image
from tests.test_vision import _png


class ImageMetricTests(unittest.TestCase):
    def test_black_on_white_reports_the_wcag_ratio_and_a_brightness_label(self) -> None:
        from PIL import Image
        from io import BytesIO

        image = Image.new("RGB", (32, 32), (255, 255, 255))
        for x in range(16):
            for y in range(32):
                image.putpixel((x, y), (0, 0, 0))
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        analysis = analyze_image(buffer.getvalue())
        report = evaluate_image(analysis)
        by_name = {item["name"]: item for item in report["metrics"]}
        for item in report["metrics"]:
            self.assertIn("definition", item)
            self.assertIn("method", item)
            self.assertIn("inputs", item)
            self.assertIn("limitations", item)
        self.assertEqual(by_name["strongest_palette_contrast"]["value"]["ratio"], "21.0000000000")
        self.assertEqual(by_name["brightness_band"]["value"], "mid")
        self.assertEqual(by_name["palette_size"]["value"], 2)
        self.assertNotIn("%", str(by_name["brightness_band"]["value"]))

    def test_a_white_field_is_light_and_has_no_palette_pair(self) -> None:
        report = evaluate_image(analyze_image(_png((255, 255, 255))))
        by_name = {item["name"]: item for item in report["metrics"]}
        self.assertEqual(by_name["brightness_band"]["value"], "light")
        self.assertIsNone(by_name["strongest_palette_contrast"]["value"])
        self.assertIn("percentage", " ".join(report["limitations"]))


if __name__ == "__main__":
    unittest.main()
