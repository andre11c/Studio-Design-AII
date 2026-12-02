"""Reproducible HEX, RGB and HSL conversions."""

from __future__ import annotations

import unittest

from tools.color import (
    TONE_LIGHTNESS,
    ColorError,
    color_from_hsl,
    color_from_rgb,
    harmony,
    palette,
    parse_hex,
    parse_rgb,
)


class ConversionTests(unittest.TestCase):
    def test_hex_rgb_and_primary_hsl(self) -> None:
        self.assertEqual(parse_hex("#abc").rgb, (0xAA, 0xBB, 0xCC))
        self.assertEqual(parse_hex("fff").hex, "#FFFFFF")
        self.assertEqual(color_from_rgb(255, 0, 0).hsl(), (0.0, 100.0, 50.0))
        self.assertEqual(parse_hex("#00FF00").hsl(), (120.0, 100.0, 50.0))
        self.assertEqual(parse_hex("#0000FF").hsl(), (240.0, 100.0, 50.0))
        self.assertEqual(parse_hex("#FFFFFF").hsl(), (0.0, 0.0, 100.0))
        self.assertEqual(parse_hex("#000000").hsl(), (0.0, 0.0, 0.0))
        self.assertEqual(color_from_hsl(360, 100, 50), color_from_hsl(0, 100, 50))
        self.assertEqual(parse_rgb((1, 2, 3)).rgb, (1, 2, 3))

    def test_same_input_returns_the_same_color(self) -> None:
        first = palette(parse_hex("#336699"))
        second = palette(parse_hex("#336699"))
        self.assertEqual(first, second)

    def test_grid_roundtrip_stays_within_one_channel(self) -> None:
        worst = 0
        for red in range(0, 256, 15):
            for green in range(0, 256, 15):
                for blue in range(0, 256, 15):
                    original = color_from_rgb(red, green, blue)
                    hue, saturation, lightness = original.hsl()
                    back = color_from_hsl(hue, saturation, lightness)
                    worst = max(
                        worst,
                        abs(back.red - red),
                        abs(back.green - green),
                        abs(back.blue - blue),
                    )
        self.assertLessEqual(worst, 1)


class HarmonyTests(unittest.TestCase):
    def test_red_harmonies_use_fixed_angles(self) -> None:
        red = parse_hex("#FF0000")
        self.assertEqual(
            tuple(item.hex for item in harmony(red, "complementary")),
            ("#FF0000", "#00FFFF"),
        )
        self.assertEqual(
            tuple(item.hex for item in harmony(red, "analogous")),
            ("#FF0000", "#FF0080", "#FF8000"),
        )
        self.assertEqual(
            tuple(item.hex for item in harmony(red, "triadic")),
            ("#FF0000", "#00FF00", "#0000FF"),
        )
        self.assertEqual(
            tuple(item.hex for item in harmony(red, "split_complementary")),
            ("#FF0000", "#00FF80", "#0080FF"),
        )
        self.assertEqual(harmony(red, "triadic")[1], color_from_hsl(120, 100, 50))
        self.assertEqual(harmony(red, "split_complementary")[1], color_from_hsl(150, 100, 50))

    def test_palette_tones_keep_hue_and_use_fixed_lightness(self) -> None:
        tones = palette(parse_hex("#FF0000"))["tones"]
        self.assertEqual(len(tones), len(TONE_LIGHTNESS))
        for tone, lightness in zip(tones, TONE_LIGHTNESS):
            self.assertEqual(tone, color_from_hsl(0, 100, lightness))
        gray = palette(parse_hex("#808080"))["tones"]
        self.assertTrue(all(item.red == item.green == item.blue for item in gray))


class ColorRejectionTests(unittest.TestCase):
    def test_invalid_values_keep_their_reason(self) -> None:
        with self.assertRaises(ColorError) as hex_error:
            parse_hex("#gg0000")
        self.assertEqual(hex_error.exception.reason, "hex_invalid")
        with self.assertRaises(ColorError) as alpha:
            parse_hex("#12345678")
        self.assertEqual(alpha.exception.reason, "alpha_not_supported")
        with self.assertRaises(ColorError) as channel:
            color_from_rgb(256, 0, 0)
        self.assertEqual(channel.exception.reason, "rgb_invalid")
        with self.assertRaises(ColorError) as boolean:
            color_from_rgb(True, 0, 0)
        self.assertEqual(boolean.exception.reason, "rgb_invalid")
        with self.assertRaises(ColorError) as hue:
            color_from_hsl(-1, 0, 0)
        self.assertEqual(hue.exception.reason, "component_invalid")
        with self.assertRaises(ColorError) as saturation:
            color_from_hsl(0, 100.1, 50)
        self.assertEqual(saturation.exception.reason, "component_invalid")
        with self.assertRaises(ColorError) as name:
            harmony(parse_hex("#000000"), "monochrome")
        self.assertEqual(name.exception.reason, "harmony_invalid")


if __name__ == "__main__":
    unittest.main()
