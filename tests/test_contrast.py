"""WCAG 2.2 contrast arithmetic."""

from __future__ import annotations

import unittest

from tools.contrast import (
    ContrastError,
    check_contrast,
    check_pairs,
    contrast_ratio,
    linearize_channel,
    parse_hex,
    relative_luminance,
    resolve_text_size,
)


class ConversionTests(unittest.TestCase):
    def test_hex_and_endpoints(self) -> None:
        self.assertEqual(parse_hex("#abc"), (0xAA, 0xBB, 0xCC))
        self.assertEqual(parse_hex("fff"), (255, 255, 255))
        self.assertEqual(parse_hex("#000000"), (0, 0, 0))
        self.assertEqual(linearize_channel(0), 0.0)
        self.assertEqual(linearize_channel(255), 1.0)
        self.assertEqual(relative_luminance((255, 255, 255)), 1.0)
        self.assertEqual(relative_luminance((0, 0, 0)), 0.0)

    def test_black_and_white_are_exact_endpoints(self) -> None:
        black = (0, 0, 0)
        white = (255, 255, 255)
        self.assertEqual(contrast_ratio(black, white), 21.0)
        self.assertEqual(contrast_ratio(white, black), 21.0)
        self.assertEqual(contrast_ratio(white, white), 1.0)
        self.assertEqual(contrast_ratio(black, black), 1.0)


class ThresholdTests(unittest.TestCase):
    def test_published_gray_pairs_against_white(self) -> None:
        passes = check_contrast("#767676", "#FFFFFF")
        fails = check_contrast("#777777", "#FFFFFF")
        self.assertGreaterEqual(passes.ratio, 4.5)
        self.assertLess(fails.ratio, 4.5)
        self.assertEqual(f"{passes.ratio:.2f}", "4.54")
        self.assertEqual(f"{fails.ratio:.2f}", "4.48")
        self.assertTrue(passes.passes_aa_normal)
        self.assertFalse(passes.passes_aaa_normal)
        self.assertTrue(passes.passes_aa_large)
        self.assertTrue(passes.passes_aaa_large)
        self.assertFalse(fails.passes_aa)
        self.assertIn("не проходит WCAG 2.2 AA", fails.summary)
        self.assertIn("4.5:1", fails.summary)

    def test_black_on_white_passes_both_levels(self) -> None:
        report = check_contrast((0, 0, 0), "#ffffff", text_size="large")
        self.assertEqual(report.foreground, "#000000")
        self.assertEqual(report.background, "#FFFFFF")
        self.assertEqual(report.ratio, 21.0)
        self.assertTrue(report.passes_aaa)
        self.assertIn("Крупный текст", report.summary)
        self.assertIn("AA и AAA", report.summary)
        self.assertTrue(report.passes_non_text)
        self.assertIn("1.4.11", report.non_text_summary)

    def test_non_text_contrast_uses_the_three_to_one_threshold(self) -> None:
        from tools.contrast import NON_TEXT_MINIMUM

        self.assertEqual(NON_TEXT_MINIMUM, 3.0)
        passes = check_contrast("#767676", "#FFFFFF")
        fails = check_contrast("#CCCCCC", "#FFFFFF")
        self.assertGreaterEqual(passes.ratio, 3.0)
        self.assertTrue(passes.passes_non_text)
        self.assertLess(fails.ratio, 3.0)
        self.assertFalse(fails.passes_non_text)
        self.assertIn("не проходит WCAG 2.2 1.4.11", fails.non_text_summary)
        self.assertIn("3.0:1", fails.non_text_summary)
        self.assertNotIn("1.4.11", passes.summary)

    def test_text_size_boundaries(self) -> None:
        self.assertEqual(resolve_text_size(point_size=18), "large")
        self.assertEqual(resolve_text_size(point_size=17.9), "normal")
        self.assertEqual(resolve_text_size(point_size=14, bold=True), "large")
        self.assertEqual(resolve_text_size(point_size=14, bold=False), "normal")
        self.assertEqual(resolve_text_size(point_size=13.9, bold=True), "normal")
        large = check_contrast("#777777", "#FFFFFF", point_size=18)
        normal = check_contrast("#777777", "#FFFFFF", point_size=14, bold=False)
        self.assertTrue(large.passes_aa)
        self.assertFalse(normal.passes_aa)
        self.assertEqual(large.ratio, normal.ratio)

    def test_same_ratio_reports_both_sizes(self) -> None:
        report = check_contrast("#777777", "#FFFFFF", text_size="normal")
        self.assertFalse(report.passes_aa_normal)
        self.assertTrue(report.passes_aa_large)
        self.assertFalse(report.passes_aaa_large)


class RejectionTests(unittest.TestCase):
    def test_invalid_colors_have_reasons(self) -> None:
        cases = (
            ("#gg0000", "hex_invalid"),
            ("#12", "hex_invalid"),
            ("#1234", "alpha_not_supported"),
            ("#12345678", "alpha_not_supported"),
            ("", "hex_invalid"),
        )
        for text, reason in cases:
            with self.subTest(text=text):
                with self.assertRaises(ContrastError) as caught:
                    check_contrast(text, "#000000")
                self.assertEqual(caught.exception.reason, reason)
        with self.assertRaises(ContrastError) as rgb:
            check_contrast((256, 0, 0), "#000000")
        self.assertEqual(rgb.exception.reason, "rgb_invalid")
        with self.assertRaises(ContrastError) as boolean:
            check_contrast((True, 0, 0), "#000000")
        self.assertEqual(boolean.exception.reason, "rgb_invalid")
        with self.assertRaises(ContrastError) as negative:
            check_contrast((-1, 0, 0), "#000000")
        self.assertEqual(negative.exception.reason, "rgb_invalid")

    def test_text_size_conflicts_and_bad_numbers(self) -> None:
        with self.assertRaises(ContrastError) as conflict:
            check_contrast("#000000", "#FFFFFF", text_size="large", point_size=18)
        self.assertEqual(conflict.exception.reason, "text_size_conflict")
        with self.assertRaises(ContrastError) as bad:
            resolve_text_size(point_size=0)
        self.assertEqual(bad.exception.reason, "text_size_invalid")
        with self.assertRaises(ContrastError) as flag:
            resolve_text_size(point_size=18, bold="yes")  # type: ignore[arg-type]
        self.assertEqual(flag.exception.reason, "text_size_invalid")


class BatchTests(unittest.TestCase):
    def test_batch_keeps_order_and_stops_on_a_bad_pair(self) -> None:
        reports = check_pairs(
            [("#000000", "#FFFFFF"), ("#FFFFFF", "#FFFFFF")],
            text_size="normal",
        )
        self.assertEqual([item.ratio for item in reports], [21.0, 1.0])
        self.assertTrue(reports[0].passes_aaa)
        self.assertFalse(reports[1].passes_aa)
        with self.assertRaises(ContrastError) as empty:
            check_pairs([])
        self.assertEqual(empty.exception.reason, "batch_empty")
        with self.assertRaises(ContrastError) as bad:
            check_pairs([("#000000", "#FFFFFF"), ("nope", "#000000")])
        self.assertEqual(bad.exception.reason, "hex_invalid")
        self.assertIn("1:", bad.exception.detail)


if __name__ == "__main__":
    unittest.main()
