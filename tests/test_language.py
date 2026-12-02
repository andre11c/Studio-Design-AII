"""Corpus gate, BPE, GRU shapes, checkpoints, and the refusal to pretend a model exists."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from language.bridge import core_status
from language.corpus import accept_documents, load_prepared_corpus
from language.errors import LanguageError
from language.evaluation.metrics import convergence, perplexity
from language.model.config import GRUConfig, parameter_count
from language.model.gru import build_model, forward_shape
from language.tokenizer.bpe import load_tokenizer, train_bpe
from language.training.checkpoint import inspect_checkpoint
from language.training.loop import infrastructure_check, train

PROJECT = Path(__file__).resolve().parents[1]
TRAIN = "дизайн дизайн дизайн, цвет и шрифт."
VALIDATION = "Проверка validation остаётся отдельной."


def _document(text: str, split: str, suffix: str, spdx: str = "CC-BY-4.0") -> dict:
    return {
        "doc_id": f"sha256:{suffix}",
        "text": text,
        "split": split,
        "language": "ru",
        "source": {"title": "Заметка", "group": "notes", "collected_at": "2026-12-02"},
        "license": {"spdx": spdx, "holder": "Project Studio Design"},
    }


class CorpusTests(unittest.TestCase):
    def test_the_repository_has_no_corpus_large_enough_to_train(self) -> None:
        corpus = load_prepared_corpus(PROJECT)
        self.assertFalse(corpus.sufficient_for_training)
        self.assertEqual(corpus.statistics["test_split"], "absent_from_data_engine")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(LanguageError) as refused:
                train(Path(temporary), Path(temporary) / "run")
            self.assertEqual(refused.exception.reason, "corpus_insufficient")
            self.assertFalse((Path(temporary) / "run" / "checkpoint.pt").exists())

    def test_format_unicode_duplicates_and_split_isolation(self) -> None:
        documents = [
            _document("Цвет и форма.", "train", "a" * 64),
            _document("   ", "train", "b" * 64),
            _document("Цвет и форма.", "train", "c" * 64),
            _document("Контрольная выборка.", "test", "d" * 64, "CC0-1.0"),
            {"image_id": "image-" + "ab" * 16, "kind": "vision", "text": "не учебный текст"},
            {"doc_id": "missing", "text": "без лицензии", "split": "train", "source": {"title": "A"}, "license": {}},
        ]
        corpus = accept_documents(documents)
        self.assertEqual(corpus.statistics["documents"]["train"], 1)
        self.assertEqual(corpus.statistics["documents"]["test"], 1)
        self.assertEqual(corpus.statistics["documents"]["validation"], 0)
        self.assertEqual(corpus.statistics["rejected"]["empty_document"], 1)
        self.assertEqual(corpus.statistics["rejected"]["duplicate"], 1)
        self.assertEqual(corpus.statistics["rejected"]["not_a_text_document"], 1)
        self.assertEqual(corpus.statistics["rejected"]["license_invalid"], 1)
        self.assertEqual(corpus.statistics["licenses"]["CC-BY-4.0"], 1)
        self.assertEqual(corpus.texts("test"), ["Контрольная выборка."])
        self.assertEqual(corpus.documents[0].source["title"], "Заметка")
        composed = _document("и\u0306", "validation", "e" * 64)
        direct = _document("й", "train", "f" * 64)
        with self.assertRaises(LanguageError) as leak:
            accept_documents([direct, composed])
        self.assertEqual(leak.exception.reason, "split_leak")


class TokenizerTests(unittest.TestCase):
    def test_cyrillic_latin_punctuation_and_symbols_round_trip(self) -> None:
        samples = [
            "Типографика и цвет.",
            "Design, color, and type.",
            "«Кавычки», тире — и точка.",
            "10% + 5°",
        ]
        tokenizer = train_bpe(samples * 3, vocab_size=128)
        self.assertTrue(tokenizer.merges)
        for sample in samples:
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)
        wrapped = tokenizer.encode(samples[0], add_special=True)
        self.assertEqual(wrapped[0], tokenizer.bos_id)
        self.assertEqual(wrapped[-1], tokenizer.eos_id)
        self.assertEqual(tokenizer.decode(wrapped), samples[0])
        unknown = tokenizer.encode("Ω")
        self.assertIn(tokenizer.unk_id, unknown)
        self.assertNotIn("Ω", tokenizer.decode(unknown))

    def test_the_saved_vocabulary_reloads_and_a_bad_hash_is_refused(self) -> None:
        tokenizer = train_bpe([TRAIN, TRAIN], vocab_size=80)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tokenizer.json"
            tokenizer.save(path)
            loaded = load_tokenizer(path)
            self.assertEqual(loaded.sha256, tokenizer.sha256)
            self.assertEqual(loaded.encode(TRAIN), tokenizer.encode(TRAIN))
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["sha256"] = "0" * 64
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(LanguageError) as broken:
                load_tokenizer(path)
            self.assertEqual(broken.exception.reason, "tokenizer_corrupt")


class ModelTests(unittest.TestCase):
    def test_shapes_parameter_count_and_cpu(self) -> None:
        config = GRUConfig(vocab_size=32, embedding_dim=8, hidden_size=8, num_layers=1, dropout=0.0).validated()
        model = build_model(config)
        counted = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(counted, parameter_count(config))
        self.assertEqual(forward_shape(model, config), (2, 4, 32))
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        with self.assertRaises(LanguageError):
            GRUConfig(vocab_size=32, embedding_dim=8, hidden_size=8, num_layers=1, dropout=0.2).validated()

    def test_infrastructure_check_is_reproducible_and_is_not_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = infrastructure_check([TRAIN, TRAIN], [VALIDATION], root / "a", steps=4, seed=7)
            second = infrastructure_check([TRAIN, TRAIN], [VALIDATION], root / "b", steps=4, seed=7)
            self.assertEqual(first["train_loss"], second["train_loss"])
            self.assertEqual(first["validation_loss"], second["validation_loss"])
            self.assertEqual(first["device"], "cpu")
            self.assertFalse(first["trained_model"])
            self.assertTrue(first["convergence"]["compared"])
            self.assertGreater(first["perplexity"], 1)
            self.assertNotIn(hashlib_text(VALIDATION), first["tokenizer_trained_on"])
            inspected = inspect_checkpoint(root / "a" / "checkpoint.pt")
            self.assertTrue(inspected["shapes_match"])
            self.assertFalse(inspected["trained_model"])
            status = core_status(root / "a" / "checkpoint.pt")
            self.assertEqual(status["state"], "not_trained")
            self.assertNotEqual(status["state"], "available")
            self.assertNotEqual(status["state"], "available")
            self.assertIn(CHECK_PHRASE, (root / "a" / "train.jsonl").read_text(encoding="utf-8"))
            (root / "a" / "checkpoint.pt").write_bytes(b"broken")
            with self.assertRaises(LanguageError):
                inspect_checkpoint(root / "a" / "checkpoint.pt")

    def test_validation_text_cannot_enter_the_check(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(LanguageError) as leak:
                infrastructure_check([TRAIN], [TRAIN], Path(temporary), steps=1)
            self.assertEqual(leak.exception.reason, "validation_leak")
            self.assertFalse((Path(temporary) / "checkpoint.pt").exists())

    def test_perplexity_and_convergence_are_explicit(self) -> None:
        self.assertAlmostEqual(perplexity(0), 1.0)
        self.assertEqual(convergence([2.0, 1.5])["decreased"], True)
        self.assertEqual(convergence([1.0, 1.2])["decreased"], False)
        with self.assertRaises(LanguageError):
            perplexity(float("nan"))


class IsolationTests(unittest.TestCase):
    def test_importing_the_package_does_not_load_pytorch_or_the_page(self) -> None:
        log_path = Path(tempfile.gettempdir()) / "teny-language-import.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-c", "import language, sys; raise SystemExit(0 if 'torch' not in sys.modules else 1)"],
                cwd=PROJECT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            code = process.wait(timeout=60)
        self.assertEqual(code, 0, log_path.read_text(encoding="utf-8"))
        source = (PROJECT / "api" / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("torch", source)
        self.assertNotIn("import language", source)
        self.assertNotIn("from language", source)
        self.assertEqual(core_status(None)["reason"], "weights_missing")
        self.assertEqual(core_status(None)["state"], "not_trained")
        self.assertNotEqual(core_status(None)["state"], "available")


CHECK_PHRASE = "infrastructure-check"


def hashlib_text(text: str) -> str:
    import hashlib

    from data_engine.clean import normalize_text

    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    unittest.main()
