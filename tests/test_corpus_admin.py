"""Corpus report, topics, and holdout.

Temporary texts in this module are fixtures. They are not a training corpus
and they are not written into the repository datasets.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_engine.clean import doc_id_filename, doc_id_for, normalize_text, sha256_text
from data_engine.config import load_config
from data_engine.corpus import corpus_paths, document_path, load_documents
from data_engine.errors import EngineError
from data_engine.ingest import ingest_file
from data_engine.language import check_language
from data_engine.license import check_license
from data_engine.schema import topic_family, validate_sidecar
from language.admin import add_holdout, confirm_topic, report_data, report_text
from language.corpus import load_prepared_corpus
from language.errors import LanguageError
from language.training.loop import train

ROOT = Path(__file__).resolve().parents[1]


def sidecar(group: str, language: str = "en", domain: str = "typography", spdx: str = "CC-BY-4.0") -> dict:
    return {
        "language": language,
        "domain": domain,
        "source": {
            "title": "Fixture",
            "origin": "manual",
            "collected_at": "2026-12-02",
            "group": group,
        },
        "license": {"spdx": spdx, "note": ""},
    }


class TopicTests(unittest.TestCase):
    def test_technology_is_general_and_unknown_domains_stay_out(self) -> None:
        self.assertEqual(topic_family("technology"), "general")
        self.assertEqual(topic_family("programming"), "general")
        self.assertEqual(topic_family("typography"), "design")
        self.assertEqual(topic_family("composition"), "design")
        self.assertEqual(topic_family("advertising"), "design")
        self.assertEqual(topic_family("photography"), "unclassified")
        with self.assertRaises(EngineError) as refused:
            validate_sidecar(sidecar("group", domain="photography"))
        self.assertEqual(refused.exception.reason, "domain_invalid")
        validate_sidecar(sidecar("group", domain="technology"))

    def test_language_and_license_checks_refuse_a_mismatch(self) -> None:
        check_language("Привет мир " * 30, "ru", 0.6)
        with self.assertRaises(EngineError) as language:
            check_language("hello world " * 30, "ru", 0.6)
        self.assertEqual(language.exception.reason, "language_mismatch")
        config = load_config(ROOT)
        with self.assertRaises(EngineError) as license_error:
            check_license({"spdx": "unknown"}, config)
        self.assertEqual(license_error.exception.reason, "license_not_allowed")


class ReportTests(unittest.TestCase):
    def test_repository_report_uses_the_stored_files(self) -> None:
        stored = load_documents(ROOT)
        data = report_data(ROOT)
        text = report_text(ROOT)
        self.assertFalse(data["starts_training"])
        self.assertFalse(data["quality_guaranteed"])
        self.assertEqual(data["minimum_documents"], 1000)
        self.assertEqual(data["minimum_characters"], 1_000_000)
        self.assertEqual(sum(data["documents"].values()), len(stored))
        self.assertIn("Teny Corpus Report", text)
        self.assertIn("Training: not started", text)
        if not stored:
            self.assertEqual(data["documents"], {"train": 0, "validation": 0, "test": 0})
            self.assertEqual(data["characters"], {"train": 0, "validation": 0, "test": 0})
            self.assertEqual(data["tokens"], {"train": 0, "validation": 0, "test": 0})
            self.assertEqual(data["domains"], {"general": 0, "design": 0})
            self.assertEqual(data["corpus_status"], "insufficient")
            self.assertIn("Corpus status: insufficient", text)
            self.assertIn("Train: 0", text)

    def test_ready_for_review_does_not_start_training(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "datasets" / "processed" / "documents"
            folder.mkdir(parents=True)
            for index in range(1000):
                text = normalize_text(f"{index:04d}-" + ("ab " * 400))[:1000]
                doc_id = doc_id_for(text)
                payload = {
                    "doc_id": doc_id,
                    "text": text,
                    "split": "train",
                    "language": "en",
                    "domain": "general",
                    "source": {
                        "title": f"Fixture {index}",
                        "group": f"group-{index}",
                        "collected_at": "2026-12-02",
                        "provenance": "external_manual",
                        "reference": "operator-fixture",
                    },
                    "license": {"spdx": "CC0-1.0"},
                    "bpe_token_count": None,
                }
                path = folder / f"{doc_id_filename(doc_id)}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
            data = report_data(root)
            self.assertEqual(data["corpus_status"], "ready_for_review")
            self.assertGreaterEqual(data["documents"]["train"], 1000)
            self.assertGreaterEqual(data["characters"]["train"], 1_000_000)
            self.assertEqual(data["domains"]["general"], 1000)
            self.assertEqual(data["domains"]["design"], 0)
            self.assertFalse(data["starts_training"])
            self.assertIn("ready_for_review", report_text(root))
            self.assertIn("Training: not started", report_text(root))
            self.assertNotIn('texts("test")', inspect.getsource(train))
            self.assertIn("texts_for_optimizer", inspect.getsource(train))

    def test_quality_flags_keep_the_original_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._root(Path(temporary))
            repeated = "\n".join(["repeated fragment alpha beta gamma delta"] * 4)
            mixed = ("word " * 80) + ("слово " * 30)
            first = self._ingest(root, "repeated", repeated, "repeat-group", "typography")
            second = self._ingest(root, "mixed", mixed, "mixed-group", "technology")
            data = report_data(root, suspicious_characters=30)
            reasons = {flag["reason"] for flag in data["quality_flags"]}
            self.assertIn("repeated_fragment", reasons)
            self.assertIn("mixed_script", reasons)
            self.assertIn("suspicious_length", reasons)
            self.assertTrue(document_path(root, first.doc_id).is_file())
            self.assertTrue(document_path(root, second.doc_id).is_file())
            self.assertEqual(data["domains"]["general"], 1)
            self.assertEqual(data["domains"]["design"], 1)
            confirmed = confirm_topic(root, second.doc_id)
            self.assertEqual(confirmed["family"], "general")
            self.assertEqual(report_data(root)["topic_unconfirmed"], 1)

    def test_duplicates_bad_bytes_and_unknown_license_stay_out(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._root(Path(temporary))
            text = " ".join(f"unique{index}" for index in range(30))
            accepted = self._ingest(root, "one", text, "same-group", "typography")
            again = self._ingest(root, "two", text + "\r\n", "same-group", "typography")
            self.assertEqual(again.status, "duplicate")
            empty = root / "empty.txt"
            empty.write_text("", encoding="utf-8")
            empty_meta = root / "empty.json"
            empty_meta.write_text(json.dumps(sidecar("empty-group")), encoding="utf-8")
            empty_result = ingest_file(root, empty, empty_meta, load_config(root))
            self.assertEqual(empty_result.reason, "too_short")
            broken = root / "broken.txt"
            broken.write_bytes(b"\xff\xfe" + b"broken")
            broken_meta = root / "broken.json"
            broken_meta.write_text(json.dumps(sidecar("broken-group")), encoding="utf-8")
            broken_result = ingest_file(root, broken, broken_meta, load_config(root))
            self.assertEqual(broken_result.reason, "invalid_utf8")
            blocked = root / "blocked.txt"
            blocked.write_text(text + " extra words for a second document", encoding="utf-8")
            blocked_meta = root / "blocked.json"
            blocked_meta.write_text(json.dumps(sidecar("blocked-group", spdx="unknown")), encoding="utf-8")
            blocked_result = ingest_file(root, blocked, blocked_meta, load_config(root))
            self.assertEqual(blocked_result.reason, "license_not_allowed")
            data = report_data(root)
            self.assertEqual(data["duplicates"], 1)
            self.assertEqual(data["documents"]["train"] + data["documents"]["validation"], 1)
            self.assertGreater(data["empty_share"], 0)
            self.assertEqual(data["import_errors"]["invalid_utf8"], 1)
            self.assertEqual(data["import_errors"]["license_not_allowed"], 1)
            self.assertTrue((corpus_paths(root)["blobs"] / empty_result.raw_sha256).is_file())
            self.assertTrue((corpus_paths(root)["blobs"] / broken_result.raw_sha256).is_file())
            self.assertTrue((corpus_paths(root)["blobs"] / blocked_result.raw_sha256).is_file())
            self.assertTrue(document_path(root, accepted.doc_id).is_file())
            self.assertFalse(list(corpus_paths(root)["documents"].glob(f"*{blocked_result.raw_sha256}*")))

    def test_holdout_does_not_rewrite_the_stored_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._root(Path(temporary))
            text = " ".join(f"hold{index}" for index in range(40))
            accepted = self._ingest(root, "hold", text, "hold-group", "programming")
            stored = json.loads(document_path(root, accepted.doc_id).read_text(encoding="utf-8"))
            result = add_holdout(root, accepted.doc_id)
            reread = json.loads(document_path(root, accepted.doc_id).read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "added")
            self.assertEqual(reread["split"], stored["split"])
            prepared = load_prepared_corpus(root)
            self.assertEqual(prepared.texts("test"), [normalize_text(text)])
            self.assertNotIn(normalize_text(text), prepared.texts("train"))
            self.assertNotIn(normalize_text(text), prepared.texts("validation"))
            self.assertEqual(report_data(root)["documents"]["test"], 1)

    def test_holdout_refuses_a_text_that_remains_in_another_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            text = "same normalized text for two records"
            folder = root / "datasets" / "processed" / "documents"
            folder.mkdir(parents=True)
            ids = []
            for index, split in enumerate(("train", "validation")):
                doc_id = "sha256:" + f"{index}" * 64
                ids.append(doc_id)
                payload = {"doc_id": doc_id, "text": text, "split": split}
                (folder / f"{doc_id_filename(doc_id)}.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(LanguageError) as leak:
                add_holdout(root, ids[0])
            self.assertEqual(leak.exception.reason, "split_leak")
            for doc_id, split in zip(ids, ("train", "validation")):
                saved = json.loads((folder / f"{doc_id_filename(doc_id)}.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["split"], split)
            self.assertFalse((root / "datasets" / "processed" / "splits" / "test_holdout.jsonl").exists())

    def test_command_line_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self._root(Path(temporary))
            report = self._command(root, "report")
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertIn("Corpus status: insufficient", report.stdout)
            topics = self._command(root, "topics", "list")
            self.assertEqual(topics.returncode, 0, topics.stderr)
            self.assertIn("technology", topics.stdout)
            self.assertIn("typography", topics.stdout)
            refused = self._command(root, "holdout", "add", "--doc-id", "sha256:" + "ab" * 32)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("holdout_unknown", refused.stderr)

    def _command(self, root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "data_engine", "--root", str(root), *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

    def _root(self, directory: Path) -> Path:
        config_dir = directory / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        text = (ROOT / "configs" / "data_engine.yaml").read_text(encoding="utf-8")
        (config_dir / "data_engine.yaml").write_text(text.replace("min_chars: 200", "min_chars: 20", 1), encoding="utf-8")
        return directory

    def _ingest(self, root: Path, name: str, text: str, group: str, domain: str):
        source = root / f"{name}.txt"
        meta = root / f"{name}.json"
        source.write_bytes(text.encode("utf-8"))
        meta.write_text(json.dumps(sidecar(group, domain=domain)), encoding="utf-8")
        return ingest_file(root, source, meta, load_config(root))


class HashTests(unittest.TestCase):
    def test_duplicate_detection_uses_normalized_text(self) -> None:
        left = normalize_text("Teny\r\nline")
        right = normalize_text("Teny\nline")
        self.assertEqual(sha256_text(left), sha256_text(right))
        self.assertEqual(doc_id_for(left), doc_id_for(right))


if __name__ == "__main__":
    unittest.main()
