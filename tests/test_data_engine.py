"""Tests for the local Data Engine.

Strings in this module are fixtures for the code. They are not a training corpus
and the tests write them only under a temporary directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from data_engine.clean import doc_id_for, normalize_text, words
from data_engine.errors import EngineError
from data_engine.schema import validate_sidecar
from data_engine.config import load_config
from data_engine.corpus import corpus_paths, document_path
from data_engine.ingest import ingest_file
from data_engine.license import check_license
from data_engine.simhash import hamming_distance, is_near_duplicate, simhash
from data_engine.split import Member, assignment_for_key, decide
from data_engine.storage import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def far_text(seed: int, count: int = 40) -> str:
    return " ".join(f"s{seed}w{index}" for index in range(count))


def near_pair() -> tuple[str, str]:
    tokens = [f"w{index}" for index in range(400)]
    original = " ".join(tokens)
    tokens[200] = "changed"
    return original, " ".join(tokens)


def sidecar(group: str, language: str = "en", domain: str = "typography", **license_fields) -> dict:
    license_block = {"spdx": "CC-BY-4.0", "note": ""}
    license_block.update(license_fields)
    return {
        "language": language,
        "domain": domain,
        "source": {
            "title": "Fixture",
            "origin": "manual",
            "collected_at": "2026-12-02",
            "group": group,
        },
        "license": license_block,
    }


class CorpusCase(unittest.TestCase):
    def make_root(self, directory: Path, min_chars: int = 20) -> Path:
        config_dir = directory / "configs"
        config_dir.mkdir(parents=True)
        text = (ROOT / "configs" / "data_engine.yaml").read_text(encoding="utf-8")
        text = text.replace("min_chars: 200", f"min_chars: {min_chars}", 1)
        (config_dir / "data_engine.yaml").write_text(text, encoding="utf-8")
        return directory

    def write_pair(self, directory: Path, name: str, text: str, group: str, **license_fields) -> tuple[Path, Path]:
        source = directory / f"{name}.txt"
        meta = directory / f"{name}.sidecar.json"
        source.write_bytes(text.encode("utf-8"))
        payload = sidecar(group, **license_fields)
        meta.write_text(json.dumps(payload), encoding="utf-8")
        return source, meta

    def ingest(self, directory: Path, name: str, text: str, group: str, **license_fields):
        source, meta = self.write_pair(directory, name, text, group, **license_fields)
        return ingest_file(directory, source, meta, load_config(directory))


class CleanTests(unittest.TestCase):
    def test_normalization_is_stable_and_keeps_case(self) -> None:
        raw = "\ufeffTeny\r\nline\x01\r\n\r\n\r\n\r\nend  "
        cleaned = normalize_text(raw)
        self.assertEqual(cleaned, "Teny\nline\n\n\nend")
        self.assertEqual(doc_id_for(cleaned), doc_id_for(normalize_text(cleaned)))
        self.assertEqual(words("one two three"), ["one", "two", "three"])


class ConfigTests(unittest.TestCase):
    def test_shipped_config_matches_the_confirmed_rules(self) -> None:
        config = load_config(ROOT)
        self.assertEqual(config.simhash_bits, 64)
        self.assertEqual(config.simhash_hamming_threshold, 3)
        self.assertEqual(config.validation_ratio, 0.1)
        self.assertEqual(config.validation_threshold, 100)
        self.assertEqual(config.creative_commons, ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"))
        self.assertEqual(config.software_licenses, ("MIT", "Apache-2.0"))
        self.assertEqual(config.internal_license, "project-studio-design-internal")
        self.assertEqual(config.min_chars, 200)


class LicenseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(ROOT)

    def test_creative_commons_and_rejections(self) -> None:
        check_license({"spdx": "CC0-1.0"}, self.config)
        check_license({"spdx": "CC-BY-SA-4.0"}, self.config)
        with self.assertRaises(Exception) as missing:
            check_license({"spdx": ""}, self.config)
        self.assertEqual(missing.exception.reason, "license_missing")
        with self.assertRaises(Exception) as blocked:
            check_license({"spdx": "unknown"}, self.config)
        self.assertEqual(blocked.exception.reason, "license_not_allowed")

    def test_software_licenses_need_a_real_software_distribution(self) -> None:
        with self.assertRaises(Exception) as purpose:
            check_license({"spdx": "MIT", "material_kind": "prose"}, self.config)
        self.assertEqual(purpose.exception.reason, "license_purpose")
        with self.assertRaises(Exception) as attested:
            check_license(
                {"spdx": "Apache-2.0", "material_kind": "software", "distribution_attested": False},
                self.config,
            )
        self.assertEqual(attested.exception.reason, "license_attestation")
        check_license(
            {"spdx": "MIT", "material_kind": "software_documentation", "distribution_attested": True},
            self.config,
        )

    def test_internal_license_requires_its_conditions(self) -> None:
        with self.assertRaises(Exception) as refused:
            check_license({"spdx": "project-studio-design-internal"}, self.config)
        self.assertEqual(refused.exception.reason, "license_conditions")
        check_license(
            {
                "spdx": "project-studio-design-internal",
                "holder": "Project Studio Design",
                "original_work": True,
                "conditions_accepted": True,
            },
            self.config,
        )

    def test_download_origin_and_unknown_domain_are_refused(self) -> None:
        downloaded = sidecar("group")
        downloaded["source"]["origin"] = "download"
        with self.assertRaises(EngineError) as origin:
            validate_sidecar(downloaded)
        self.assertEqual(origin.exception.reason, "origin_not_manual")
        unknown_domain = sidecar("group")
        unknown_domain["domain"] = "photography"
        with self.assertRaises(EngineError) as domain:
            validate_sidecar(unknown_domain)
        self.assertEqual(domain.exception.reason, "domain_invalid")


class SimhashTests(unittest.TestCase):
    def test_distance_and_threshold(self) -> None:
        original, edited = near_pair()
        distance = hamming_distance(simhash(original), simhash(edited))
        self.assertLessEqual(distance, 3)
        self.assertEqual(hamming_distance(simhash(original), simhash(original)), 0)
        far = hamming_distance(simhash(far_text(1)), simhash(far_text(2)))
        self.assertGreater(far, 3)
        self.assertTrue(is_near_duplicate(simhash(original), simhash(edited), 3))
        self.assertFalse(is_near_duplicate(simhash(original), simhash(edited), 0))


class SplitTests(unittest.TestCase):
    def test_same_group_and_near_duplicates_share_one_split(self) -> None:
        config = load_config(ROOT)
        original, edited = near_pair()
        near_left = simhash(original)
        near_right = simhash(edited)
        shared = decide(
            [
                Member("sha256:" + "a" * 64, "en", 1, ("series",), None, True),
                Member("sha256:" + "b" * 64, "en", 1 << 40, ("series",), None, True),
            ],
            config,
        )
        self.assertEqual(shared["sha256:" + "a" * 64].split, shared["sha256:" + "b" * 64].split)
        inherited = decide(
            [
                Member("sha256:" + "a" * 64, "en", near_left, ("alpha",), "validation", False),
                Member("sha256:" + "c" * 64, "en", near_right, ("beta",), None, True),
            ],
            config,
        )
        self.assertEqual(inherited["sha256:" + "c" * 64].split, "validation")
        self.assertEqual(inherited["sha256:" + "c" * 64].reason, "inherit")

    def test_a_cluster_that_already_spans_both_splits_rejects_the_new_document(self) -> None:
        config = load_config(ROOT)
        new_id = "sha256:" + "c" * 64
        decisions = decide(
            [
                Member("sha256:" + "a" * 64, "en", 7, ("alpha",), "train", False),
                Member("sha256:" + "b" * 64, "en", 7, ("beta",), "validation", False),
                Member(new_id, "en", 7, ("beta",), None, True),
            ],
            config,
        )
        self.assertTrue(decisions[new_id].conflict)

    def test_threshold_zero_does_not_merge_a_small_edit(self) -> None:
        config = replace(load_config(ROOT), simhash_hamming_threshold=0)
        original, edited = near_pair()
        left = "sha256:" + "1" * 64
        right = "sha256:" + "2" * 64
        decisions = decide(
            [
                Member(left, "en", simhash(original), ("alpha",), None, True),
                Member(right, "en", simhash(edited), ("beta",), None, True),
            ],
            config,
        )
        self.assertNotEqual(decisions[left].cluster_key, decisions[right].cluster_key)

    def test_hash_assignment_is_stable(self) -> None:
        config = load_config(ROOT)
        key = "sha256:" + "ab" * 32
        self.assertEqual(assignment_for_key(key, config), assignment_for_key(key, config))
        self.assertIn(assignment_for_key(key, config), {"train", "validation"})


class IngestTests(CorpusCase):
    def test_bytes_groups_and_train_export(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            first = self.ingest(root, "one", far_text(1), "series")
            self.assertEqual(first.status, "accepted")
            blob = corpus_paths(root)["blobs"] / first.raw_sha256
            original_blob = blob.read_bytes()
            document = document_path(root, first.doc_id).read_bytes()
            assignments = corpus_paths(root)["assignments"].read_bytes()
            again = self.ingest(root, "one-again", far_text(1), "series")
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(blob.read_bytes(), original_blob)
            self.assertEqual(read_jsonl(corpus_paths(root)["duplicates"]), [])
            second = self.ingest(root, "two", far_text(2), "series")
            self.assertEqual(second.split, first.split)
            self.assertTrue(corpus_paths(root)["assignments"].read_bytes().startswith(assignments))
            self.assertEqual(document_path(root, first.doc_id).read_bytes(), document)
            russian = " ".join(f"слово{index}" for index in range(30))
            bilingual = self.ingest(root, "ru", russian, "series", language="ru")
            self.assertEqual(bilingual.status, "accepted")
            self.assertEqual(bilingual.split, first.split)

            unix = far_text(3) + "\n"
            windows = far_text(3) + "\r\n"
            crlf = self.ingest(root, "crlf", windows, "line-endings")
            same = self.ingest(root, "lf", unix, "line-endings-copy")
            self.assertEqual(crlf.status, "accepted")
            self.assertEqual(same.status, "duplicate")
            self.assertEqual(same.doc_id, crlf.doc_id)
            self.assertTrue((corpus_paths(root)["blobs"] / crlf.raw_sha256).exists())
            self.assertTrue((corpus_paths(root)["blobs"] / same.raw_sha256).exists())

            validation_text = ""
            validation_id = ""
            for seed in range(10, 80):
                text = far_text(seed)
                result = self.ingest(root, f"seed-{seed}", text, f"group-{seed}")
                self.assertEqual(result.status, "accepted")
                if result.split == "validation":
                    validation_text = text
                    validation_id = result.doc_id
                    break
            else:
                self.fail("hash assignment did not produce a validation document")
            export = corpus_paths(root)["train_export"].read_text(encoding="utf-8")
            self.assertNotIn(validation_id, export)
            self.assertNotIn(validation_text, export)
            for line in export.splitlines():
                self.assertNotEqual(json.loads(line)["doc_id"], validation_id)
            report = json.loads(corpus_paths(root)["stats"].read_text(encoding="utf-8"))
            self.assertIsNone(report["bpe_tokens"])
            self.assertGreater(report["documents"]["train"], 0)
            self.assertGreater(report["documents"]["validation"], 0)
            self.assertEqual(report["pretokens"]["method"], "unicode_words_v1")

    def test_near_duplicate_cannot_join_the_other_split(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            original, edited = near_pair()
            anchor = self.ingest(root, "anchor", original, "anchor-group")
            self.assertEqual(anchor.status, "accepted")
            opposite_group = ""
            for seed in range(1000, 1100):
                group = f"far-{seed}"
                result = self.ingest(root, f"far-{seed}", far_text(seed), group)
                if result.split != anchor.split:
                    opposite_group = group
                    break
            self.assertTrue(opposite_group)
            document = document_path(root, anchor.doc_id).read_bytes()
            assignments = corpus_paths(root)["assignments"].read_bytes()
            blocked = self.ingest(root, "bridge", edited, opposite_group)
            self.assertEqual(blocked.status, "quarantine")
            self.assertEqual(blocked.reason, "split_conflict")
            self.assertFalse(document_path(root, blocked.doc_id).exists())
            self.assertEqual(document_path(root, anchor.doc_id).read_bytes(), document)
            self.assertTrue(corpus_paths(root)["assignments"].read_bytes().startswith(assignments))
            export = corpus_paths(root)["train_export"].read_text(encoding="utf-8")
            self.assertNotIn(edited, export)

    def test_refusals_keep_the_blob_and_skip_the_corpus(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary), min_chars=200)
            short = self.ingest(root, "short", "too short", "short-group")
            self.assertEqual(short.status, "quarantine")
            self.assertEqual(short.reason, "too_short")
            self.assertTrue((corpus_paths(root)["blobs"] / short.raw_sha256).exists())
            self.assertFalse(corpus_paths(root)["documents"].exists())
            binary = self.ingest(root, "binary", "abc\x00" + ("word " * 40), "binary-group")
            self.assertEqual(binary.reason, "binary_rejected")
            self.assertTrue((corpus_paths(root)["blobs"] / binary.raw_sha256).exists())
            mismatched = self.ingest(root, "lang", far_text(4, 80), "lang-group", language="ru")
            self.assertEqual(mismatched.reason, "language_mismatch")
            refused = self.ingest(root, "lic", far_text(5, 80), "lic-group", spdx="unknown")
            self.assertEqual(refused.reason, "license_not_allowed")
            for record in read_jsonl(corpus_paths(root)["quarantine"]):
                self.assertNotIn("too short", record["detail"])
                self.assertNotIn("s4w0", record["detail"])
            source, meta = self.write_pair(root, "stable", far_text(6, 80), "stable-group")
            accepted = ingest_file(root, source, meta, load_config(root))
            sidecar_file = corpus_paths(root)["sidecars"] / f"{accepted.raw_sha256}.json"
            stored = sidecar_file.read_bytes()
            meta.write_text(json.dumps(sidecar("other-group")), encoding="utf-8")
            conflict = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(conflict.reason, "sidecar_conflict")
            self.assertEqual(sidecar_file.read_bytes(), stored)
            internal = self.ingest(
                root,
                "internal",
                far_text(7, 80),
                "internal-group",
                spdx="project-studio-design-internal",
                holder="Project Studio Design",
                original_work=True,
                conditions_accepted=True,
            )
            self.assertEqual(internal.status, "accepted")


class IsolationTests(unittest.TestCase):
    def test_package_does_not_import_network_or_model_libraries(self) -> None:
        banned = ("urllib", "requests", "httpx", "socket", "torch", "openai", "sqlite3")
        for path in (ROOT / "data_engine").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for name in banned:
                self.assertNotIn(f"import {name}", text)
                self.assertNotIn(f"from {name}", text)

    def test_command_line_on_a_temporary_root(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "configs"
            config_dir.mkdir()
            text = (ROOT / "configs" / "data_engine.yaml").read_text(encoding="utf-8")
            (config_dir / "data_engine.yaml").write_text(
                text.replace("min_chars: 200", "min_chars: 20", 1), encoding="utf-8"
            )
            source = root / "item.txt"
            meta = root / "item.json"
            source.write_text(far_text(9), encoding="utf-8")
            meta.write_text(json.dumps(sidecar("cli-group")), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data_engine",
                    "--root",
                    str(root),
                    "ingest",
                    "--input",
                    str(source),
                    "--sidecar",
                    str(meta),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("accepted", completed.stdout)


if __name__ == "__main__":
    unittest.main()
