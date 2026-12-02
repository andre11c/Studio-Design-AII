"""Holdout isolation, license attestation, and corpus status.

Temporary texts here are fixtures. They are not training documents and they
are not written into the repository corpus.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_engine.clean import doc_id_filename, doc_id_for, normalize_text, sha256_text
from data_engine.errors import EngineError
from data_engine.export import export_train
from data_engine.license import check_license
from data_engine.provenance import eligibility_gaps, training_eligible
from data_engine.schema import validate_sidecar
from data_engine.config import load_config
from language.admin import add_holdout, report_data
from language.corpus import load_prepared_corpus, texts_for_optimizer
from language.errors import LanguageError
from language.tokenizer.bpe import TOKENIZER_VERSION, load_tokenizer, train_bpe
from language.training.loop import train
from language.training.transformer_loop import _config_for

ROOT = Path(__file__).resolve().parents[1]


def near_pair() -> tuple[str, str]:
    tokens = [f"w{index}" for index in range(400)]
    original = " ".join(tokens)
    tokens[200] = "changed"
    return original, " ".join(tokens)


def write_document(root: Path, text: str, split: str, group: str, *, license_block: dict | None = None, source: dict | None = None) -> str:
    cleaned = normalize_text(text)
    doc_id = doc_id_for(cleaned)
    payload = {
        "doc_id": doc_id,
        "text": cleaned,
        "split": split,
        "language": "en",
        "domain": "general",
        "source": {
            "title": "Fixture",
            "group": group,
            "collected_at": "2026-12-02",
            "origin": "manual",
            "provenance": "external_manual",
            "reference": "operator-record",
        },
        "license": {"spdx": "CC0-1.0"},
    }
    if source:
        payload["source"].update(source)
    if license_block:
        payload["license"] = license_block
    folder = root / "datasets" / "processed" / "documents"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{doc_id_filename(doc_id)}.json").write_text(json.dumps(payload), encoding="utf-8")
    return doc_id


def hold(root: Path, doc_id: str) -> None:
    path = root / "datasets" / "processed" / "splits" / "test_holdout.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"doc_id": doc_id}) + "\n", encoding="utf-8")


class HoldoutIsolationTests(unittest.TestCase):
    def test_a_train_document_in_the_holdout_leaves_training_and_bpe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            held = write_document(root, "held out train text for the final check", "train", "held-group")
            kept = write_document(root, "this sentence stays available for training", "train", "kept-group")
            hold(root, held)
            before = json.loads((root / "datasets" / "processed" / "documents" / f"{doc_id_filename(held)}.json").read_text(encoding="utf-8"))
            corpus = load_prepared_corpus(root)
            documents = [json.loads(path.read_text(encoding="utf-8")) for path in (root / "datasets" / "processed" / "documents").glob("*.json")]
            train_texts, validation_texts = texts_for_optimizer(corpus, documents)
            held_text = normalize_text("held out train text for the final check")
            self.assertEqual(corpus.texts("test"), [held_text])
            self.assertNotIn(held_text, corpus.texts("train"))
            self.assertNotIn(held_text, corpus.texts("validation"))
            self.assertNotIn(held_text, train_texts)
            self.assertNotIn(held_text, validation_texts)
            self.assertIn(normalize_text("this sentence stays available for training"), train_texts)
            tokenizer = train_bpe(train_texts, 64)
            self.assertNotIn(sha256_text(held_text), tokenizer.trained_on)
            self.assertNotIn(sha256_text(held_text), [sha256_text(text) for text in validation_texts])
            export_train(root)
            export = (root / "datasets" / "processed" / "tokenizer" / "train.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(held, export)
            self.assertNotIn(held_text, export)
            after = json.loads((root / "datasets" / "processed" / "documents" / f"{doc_id_filename(held)}.json").read_text(encoding="utf-8"))
            self.assertEqual(after["split"], before["split"])
            self.assertEqual(after["split"], "train")
            self.assertTrue(doc_id_filename(kept))

    def test_a_validation_document_in_the_holdout_is_not_scored_as_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            held = write_document(root, "validation sentence reserved for the final check", "validation", "val-group")
            write_document(root, "separate train sentence with other words", "train", "train-group")
            hold(root, held)
            corpus = load_prepared_corpus(root)
            held_text = normalize_text("validation sentence reserved for the final check")
            self.assertEqual(corpus.texts("test"), [held_text])
            self.assertNotIn(held_text, corpus.texts("validation"))
            self.assertNotIn(held_text, corpus.texts("train"))
            stored = json.loads((root / "datasets" / "processed" / "documents" / f"{doc_id_filename(held)}.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["split"], "validation")

    def test_the_same_normalized_text_with_two_ids_is_a_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            text = "one paragraph shared by two ids"
            folder = root / "datasets" / "processed" / "documents"
            folder.mkdir(parents=True)
            ids = []
            for index, split in enumerate(("train", "validation")):
                doc_id = "sha256:" + f"{index}" * 64
                ids.append((doc_id, split))
                payload = {"doc_id": doc_id, "text": text, "split": split, "source": {"title": "A", "group": f"g{index}"}, "license": {"spdx": "CC0-1.0"}}
                (folder / f"{doc_id_filename(doc_id)}.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(LanguageError) as leak:
                load_prepared_corpus(root)
            self.assertEqual(leak.exception.reason, "split_leak")
            report = report_data(root)
            self.assertEqual(report["corpus_status"], "integrity_failed")
            self.assertEqual(report["leakage"]["exact"], 1)
            self.assertFalse(report["pretraining_allowed"])
            for doc_id, split in ids:
                saved = json.loads((folder / f"{doc_id_filename(doc_id)}.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["split"], split)

    def test_a_near_duplicate_of_a_holdout_cannot_stay_in_train(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, edited = near_pair()
            held = write_document(root, original, "train", "original-group")
            other = write_document(root, edited, "train", "edited-group")
            hold(root, held)
            corpus = load_prepared_corpus(root)
            edited_text = normalize_text(edited)
            self.assertNotIn(edited_text, corpus.texts("train"))
            self.assertNotIn(edited_text, corpus.texts("validation"))
            self.assertNotIn(edited_text, corpus.texts("test"))
            self.assertIn("near_duplicate_cross_split", {item["reason"] for item in corpus.rejected})
            stored = json.loads((root / "datasets" / "processed" / "documents" / f"{doc_id_filename(other)}.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["split"], "train")
            self.assertEqual(report_data(root)["corpus_status"], "integrity_failed")
            with self.assertRaises(LanguageError) as refused:
                add_holdout(root, held)
            self.assertEqual(refused.exception.reason, "near_duplicate_cross_split")

    def test_one_member_of_a_source_group_cannot_be_held_out_alone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = write_document(root, "first part of the same work about grids", "train", "one-work")
            second = write_document(root, "second part of the same work about color", "train", "one-work")
            with self.assertRaises(LanguageError) as refused:
                add_holdout(root, first)
            self.assertEqual(refused.exception.reason, "group_holdout")
            hold(root, first)
            corpus = load_prepared_corpus(root)
            self.assertNotIn(normalize_text("second part of the same work about color"), corpus.texts("train"))
            for doc_id in (first, second):
                saved = json.loads((root / "datasets" / "processed" / "documents" / f"{doc_id_filename(doc_id)}.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["split"], "train")


class TokenizerBoundaryTests(unittest.TestCase):
    def test_retraining_changes_the_artifact_hash_and_unknown_symbols_stay_unknown(self) -> None:
        first = train_bpe(["alpha alpha", "alpha alpha"], 48)
        second = train_bpe(["beta beta beta", "beta beta beta"], 48)
        self.assertEqual(first.version, TOKENIZER_VERSION)
        self.assertEqual(second.version, TOKENIZER_VERSION)
        self.assertNotEqual(first.sha256, second.sha256)
        self.assertIn(first.unk_id, first.encode("Ω"))
        config = _config_for("tiny", len(first.vocab), 1)
        self.assertEqual(config.vocab_size, len(first.vocab))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tokenizer.json"
            first.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["sha256"] = "ab" * 32
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(LanguageError) as broken:
                load_tokenizer(path)
            self.assertEqual(broken.exception.reason, "tokenizer_corrupt")


class LicenseAndStatusTests(unittest.TestCase):
    def test_spdx_without_attribution_or_provenance_stays_out_of_training(self) -> None:
        document = {
            "license": {"spdx": "CC-BY-4.0"},
            "source": {"title": "Work", "origin": "manual", "collected_at": "2026-12-02", "group": "g"},
        }
        gaps = eligibility_gaps(document)
        self.assertIn("author", gaps)
        self.assertIn("license_url", gaps)
        self.assertIn("attribution", gaps)
        self.assertIn("reference", gaps)
        self.assertIn("provenance", gaps)
        self.assertFalse(training_eligible(document))
        config = load_config(ROOT)
        check_license({"spdx": "CC-BY-4.0"}, config)
        with self.assertRaises(EngineError) as software:
            check_license({"spdx": "MIT", "material_kind": "prose", "distribution_attested": True}, config)
        self.assertEqual(software.exception.reason, "license_purpose")
        with self.assertRaises(EngineError) as attested:
            check_license({"spdx": "Apache-2.0", "material_kind": "software", "distribution_attested": False}, config)
        self.assertEqual(attested.exception.reason, "license_attestation")
        sidecar = {
            "language": "en",
            "domain": "general",
            "source": {
                "title": "Work",
                "origin": "manual",
                "collected_at": "2026-12-02",
                "group": "g",
                "provenance": "manual",
            },
            "license": {"spdx": "CC0-1.0"},
        }
        with self.assertRaises(EngineError) as provenance:
            validate_sidecar(sidecar)
        self.assertEqual(provenance.exception.reason, "provenance_invalid")

    def test_status_separates_an_empty_corpus_from_a_failed_one(self) -> None:
        self.assertEqual(report_data(ROOT)["corpus_status"], "insufficient")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_document(
                root,
                "short eligible fixture text",
                "train",
                "only",
                license_block={"spdx": "CC-BY-4.0"},
                source={"provenance": "", "reference": ""},
            )
            report = report_data(root)
            self.assertEqual(report["corpus_status"], "integrity_failed")
            self.assertGreater(report["attribution_gaps"], 0)
            self.assertGreater(report["provenance_unconfirmed"], 0)
            self.assertFalse(report["pretraining_allowed"])
            with self.assertRaises(LanguageError) as refused:
                train(root, root / "run")
            self.assertEqual(refused.exception.reason, "integrity_failed")
            self.assertFalse((root / "run" / "checkpoint.pt").exists())


if __name__ == "__main__":
    unittest.main()
