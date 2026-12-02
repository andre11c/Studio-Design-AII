"""Save a contrast check and read the same numbers back."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from data_engine.storage import read_jsonl
from tools.contrast import check_contrast
from tools.contrast.store import (
    CheckStoreError,
    content_sha256,
    load_contrast,
    restore_contrasts,
    save_contrast,
)


class ContrastStoreTests(unittest.TestCase):
    def test_save_load_and_restore_keep_the_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = check_contrast("#000000", "#FFFFFF", point_size=18, bold=False)
            first = save_contrast(root, report, point_size=18, bold=False)
            second = save_contrast(root, check_contrast("#777777", "#FFFFFF"))
            self.assertNotEqual(first.check_id, second.check_id)
            self.assertRegex(first.check_id, r"^contrast-[0-9a-f]{32}$")
            loaded = load_contrast(root, first.check_id)
            self.assertEqual(loaded.sha256, first.sha256)
            self.assertEqual(loaded.report, report)
            self.assertEqual(loaded.point_size, 18)
            self.assertFalse(loaded.bold)
            self.assertEqual(loaded.report.foreground, "#000000")
            self.assertEqual(loaded.report.background, "#FFFFFF")
            self.assertEqual(loaded.report.ratio, 21.0)
            parsed = datetime.fromisoformat(loaded.checked_at)
            self.assertIsNotNone(parsed.tzinfo)
            restored = restore_contrasts(root)
            self.assertEqual([item.check_id for item in restored], [first.check_id, second.check_id])
            self.assertFalse((root / "datasets").exists())
            self.assertEqual(len(read_jsonl(root / "storage" / "checks" / "journal.jsonl")), 2)

    def test_a_missing_journal_line_is_rebuilt_from_the_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            saved = save_contrast(root, check_contrast("#767676", "#FFFFFF"))
            journal = root / "storage" / "checks" / "journal.jsonl"
            journal.unlink()
            restored = restore_contrasts(root)
            self.assertEqual(restored[0].check_id, saved.check_id)
            self.assertEqual(restored[0].report.ratio, saved.report.ratio)
            self.assertEqual(read_jsonl(journal)[0]["sha256"], saved.sha256)
            again = restore_contrasts(root)
            self.assertEqual(len(again), 1)
            self.assertEqual(len(read_jsonl(journal)), 1)

    def test_changed_bytes_and_a_forged_ratio_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            saved = save_contrast(root, check_contrast("#000000", "#FFFFFF"))
            path = root / "storage" / "checks" / "records" / f"{saved.check_id}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["ratio"] = "1.0000000000"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(CheckStoreError) as corrupt:
                load_contrast(root, saved.check_id)
            self.assertEqual(corrupt.exception.reason, "record_corrupt")
            fields = {key: value for key, value in payload.items() if key != "sha256"}
            payload["sha256"] = content_sha256(fields)
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(CheckStoreError) as mismatch:
                load_contrast(root, saved.check_id)
            self.assertEqual(mismatch.exception.reason, "record_mismatch")

    def test_unknown_id_and_bad_id_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(CheckStoreError) as missing:
                load_contrast(root, "contrast-" + "ab" * 16)
            self.assertEqual(missing.exception.reason, "record_missing")
            with self.assertRaises(CheckStoreError) as bad:
                load_contrast(root, "../contrast-" + "ab" * 16)
            self.assertEqual(bad.exception.reason, "check_id_invalid")


if __name__ == "__main__":
    unittest.main()
