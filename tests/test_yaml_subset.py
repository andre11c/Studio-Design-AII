"""Parser checks for the YAML subset used by the shipped configs."""

from __future__ import annotations

import unittest
from pathlib import Path

from data_engine.yaml_subset import YamlSubsetError, loads

ROOT = Path(__file__).resolve().parents[1]


class YamlSubsetTests(unittest.TestCase):
    def test_shipped_data_engine_config_keeps_lists_and_scalars(self) -> None:
        data = loads((ROOT / "configs" / "data_engine.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["min_chars"], 200)
        self.assertEqual(data["validation_ratio"], 0.1)
        self.assertEqual(data["split_salt"], "teny-data-engine-0.1")
        self.assertEqual(
            data["creative_commons"],
            ["CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"],
        )
        self.assertEqual(data["internal_holder"], "Project Studio Design")

    def test_nested_mappings_match_the_app_config(self) -> None:
        data = loads((ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["app"]["name"], "Teny")
        self.assertEqual(data["app"]["version"], "0.1.0")
        self.assertEqual(data["app"]["port"], 8000)
        self.assertIs(data["model"]["enabled"], False)
        self.assertIsNone(data["model"]["checkpoint"])

    def test_comments_quotes_empty_list_and_rejections(self) -> None:
        self.assertEqual(loads("port: 8000 # local\n"), {"port": 8000})
        self.assertEqual(loads('note: "keep # this"\n'), {"note": "keep # this"})
        self.assertEqual(loads("alone:\n"), {"alone": []})
        with self.assertRaises(YamlSubsetError) as tabs:
            loads("name:\tTeny\n")
        self.assertIn("tabs are not allowed", str(tabs.exception))
        with self.assertRaises(YamlSubsetError) as items:
            loads("key:\n- item\n")
        self.assertIn("list items must be indented", str(items.exception))
        with self.assertRaises(YamlSubsetError) as duplicate:
            loads("name: A\nname: B\n")
        self.assertIn("duplicate key", str(duplicate.exception))
        with self.assertRaises(YamlSubsetError) as indent:
            loads("  name: Teny\n")
        self.assertIn("unexpected indent", str(indent.exception))


if __name__ == "__main__":
    unittest.main()
