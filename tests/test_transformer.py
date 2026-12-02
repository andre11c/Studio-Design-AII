"""Decoder-only Transformer: shapes, training mechanics, and the refusal to call it Teny."""

import tempfile
import unittest
from pathlib import Path

from data_engine.clean import sha256_text
from language.benchmark import run_benchmark
from language.bridge import core_status, set_training
from language.corpus import PreparedCorpus, PreparedDocument, accept_documents, apply_test_holdout, load_prepared_corpus, readiness_report
from language.errors import LanguageError
from language.inference.generate import generate, generate_from_model, sample_ids
from language.model.config import TransformerConfig, nano_config, transformer_parameter_count
from language.model.transformer import apply_rope, build_transformer, rms_normalize, rope_cache, swiglu
from language.tokenizer.bpe import load_tokenizer, train_bpe
from language.training.transformer_checkpoint import inspect_transformer_checkpoint, save_transformer_checkpoint
from language.training.transformer_loop import fit_transformer

PROJECT = Path(__file__).resolve().parents[1]
TRAIN = "дизайн дизайн дизайн, цвет и шрифт."
VALIDATION = "Проверка validation остаётся отдельной."


def _config_for_vocab(vocab_size: int) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=vocab_size,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        intermediate_size=64,
        dropout=0.0,
        rope_theta=10000.0,
        initialization_seed=5,
    ).validated()


def _tiny() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=64,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        intermediate_size=64,
        dropout=0.0,
        rope_theta=10000.0,
        initialization_seed=5,
    ).validated()


def _document(text: str, split: str, suffix: str, domain: str = "") -> dict:
    return {
        "doc_id": f"sha256:{suffix}",
        "text": text,
        "split": split,
        "language": "ru",
        "domain": domain,
        "source": {"title": "Заметка", "group": "notes", "collected_at": "2026-12-02"},
        "license": {"spdx": "CC-BY-4.0", "holder": "Project Studio Design"},
    }


class ConfigTests(unittest.TestCase):
    def test_nano_formula_matches_a_built_network(self) -> None:
        config = nano_config()
        counted = transformer_parameter_count(config)
        self.assertGreaterEqual(counted, 5_000_000)
        self.assertLessEqual(counted, 10_000_000)
        model = build_transformer(config)
        live = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(live, counted)
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_invalid_head_size_is_refused(self) -> None:
        with self.assertRaises(LanguageError) as refused:
            TransformerConfig(vocab_size=32, d_model=6, num_heads=2, intermediate_size=8).validated()
        self.assertEqual(refused.exception.reason, "config_invalid")


class BlockTests(unittest.TestCase):
    def test_rope_is_a_rotation_and_depends_on_position(self) -> None:
        import torch

        config = _tiny()
        cos, sin = rope_cache(config, torch)
        states = torch.randn(1, 1, 4, config.d_model // config.num_heads)
        rotated = apply_rope(states, cos, sin)
        original = states.norm(dim=-1)
        result = rotated.norm(dim=-1)
        self.assertTrue(torch.allclose(original, result, atol=1e-5))
        self.assertFalse(torch.allclose(states[0, 0, 1], rotated[0, 0, 1]))

    def test_rmsnorm_and_swiglu_shapes(self) -> None:
        import torch
        from torch import nn

        hidden = torch.tensor([[1.0, 3.0, 1.0, 3.0]])
        weight = torch.ones(4)
        normalized = rms_normalize(hidden, weight)
        self.assertTrue(torch.allclose(normalized.pow(2).mean(), torch.tensor(1.0), atol=1e-5))
        feed = swiglu(hidden, nn.Linear(4, 8, bias=False), nn.Linear(4, 8, bias=False), nn.Linear(8, 4, bias=False))
        self.assertEqual(tuple(feed.shape), (1, 4))
        self.assertTrue(torch.isfinite(feed).all())

    def test_future_tokens_do_not_change_earlier_logits(self) -> None:
        import torch

        model = build_transformer(_tiny())
        model.eval()
        left = torch.tensor([[1, 2, 3, 4]])
        right = torch.tensor([[1, 2, 9, 8]])
        with torch.no_grad():
            first = model(left)
            second = model(right)
        self.assertEqual(tuple(first.shape), (1, 4, 64))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.allclose(first[0, 0], second[0, 0], atol=1e-5))
        self.assertTrue(torch.allclose(first[0, 1], second[0, 1], atol=1e-5))
        self.assertFalse(torch.allclose(first[0, 2], second[0, 2], atol=1e-4))

    def test_backward_changes_weights(self) -> None:
        import torch
        from torch import nn

        model = build_transformer(_tiny())
        before = [parameter.detach().clone() for parameter in model.parameters()]
        tokens = torch.tensor([[1, 2, 3, 4]])
        loss = nn.functional.cross_entropy(model(tokens[:, :-1]).reshape(-1, 64), tokens[:, 1:].reshape(-1))
        loss.backward()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        optimizer.step()
        changed = any(not torch.equal(old, parameter) for old, parameter in zip(before, model.parameters()))
        self.assertTrue(changed)
        self.assertTrue(torch.isfinite(loss))


class TrainingTests(unittest.TestCase):
    def test_synthetic_fit_validates_saves_and_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = fit_transformer([TRAIN, TRAIN], [VALIDATION], root / "a", steps=2, seed=11)
            second = fit_transformer([TRAIN, TRAIN], [VALIDATION], root / "b", steps=2, seed=11)
            self.assertFalse(first["trained_model"])
            self.assertEqual(first["architecture"], "decoder-only-transformer")
            self.assertEqual(first["train_loss"], second["train_loss"])
            self.assertGreater(first["perplexity"], 0)
            tokenizer = load_tokenizer(root / "a" / "tokenizer.json")
            self.assertNotIn(VALIDATION, tokenizer.trained_on)
            inspected = inspect_transformer_checkpoint(root / "a" / "checkpoint.pt")
            self.assertEqual(inspected["model"].config.vocab_size, len(tokenizer.vocab))
            self.assertFalse(inspected["generation_allowed"])
            self.assertEqual(core_status(root / "a" / "checkpoint.pt")["state"], "not_trained")

    def test_resume_matches_a_continuous_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full = fit_transformer([TRAIN, TRAIN], [VALIDATION], root / "full", steps=4, total_steps=4, seed=13)
            fit_transformer([TRAIN, TRAIN], [VALIDATION], root / "part", steps=2, total_steps=4, seed=13)
            resumed = fit_transformer([TRAIN, TRAIN], [VALIDATION], root / "part", steps=2, seed=13, resume=True)
            self.assertEqual(len(resumed["train_loss"]), len(full["train_loss"]))
            for left, right in zip(full["train_loss"], resumed["train_loss"]):
                self.assertAlmostEqual(left, right, places=5)
            self.assertFalse(resumed["trained_model"])

    def test_validation_text_is_not_trained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(LanguageError) as refused:
                fit_transformer([TRAIN], [TRAIN], Path(temporary), steps=1)
            self.assertEqual(refused.exception.reason, "validation_leak")

    def test_status_is_training_only_while_fit_runs(self) -> None:
        seen = []
        with tempfile.TemporaryDirectory() as temporary:
            fit_transformer([TRAIN], [VALIDATION], Path(temporary), steps=1, status_probe=seen.append)
        self.assertEqual(seen[0]["state"], "training")
        self.assertEqual(core_status(None)["state"], "not_trained")
        set_training(True)
        try:
            self.assertEqual(core_status(None)["state"], "training")
        finally:
            set_training(False)


class GenerationTests(unittest.TestCase):
    def test_missing_and_synthetic_weights_do_not_generate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(LanguageError) as missing:
                generate(root / "missing.pt", TRAIN)
            self.assertEqual(missing.exception.reason, "weights_missing")
            fit_transformer([TRAIN], [VALIDATION], root / "run", steps=1, seed=1)
            with self.assertRaises(LanguageError) as refused:
                generate(root / "run" / "checkpoint.pt", TRAIN)
            self.assertEqual(refused.exception.reason, "weights_missing")

    def test_decoding_stops_on_eos_and_can_sample(self) -> None:
        import torch

        class _Stub:
            def __init__(self, index: int) -> None:
                self.config = type("Config", (), {"max_seq_len": 8})()
                self.index = index

            def eval(self):
                return self

            def __call__(self, tokens):
                logits = torch.full((1, tokens.size(1), 6), -1e9)
                logits[:, :, self.index] = 0
                return logits

        stopped = sample_ids(_Stub(3), [1, 2], max_new_tokens=5, temperature=0.0, top_k=0, eos_id=3)
        self.assertEqual(stopped, [1, 2, 3])
        torch.manual_seed(0)
        sampled = sample_ids(_Stub(4), [1], max_new_tokens=3, temperature=0.8, top_k=1, eos_id=3)
        self.assertEqual(sampled, [1, 4, 4, 4])
        tokenizer = train_bpe([TRAIN, TRAIN], 64)
        config = _config_for_vocab(len(tokenizer.vocab))
        model = build_transformer(config)
        text = generate_from_model(model, tokenizer, "дизайн", max_new_tokens=3, temperature=0.0)
        self.assertIsInstance(text, str)
        prepared = build_transformer(config)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            tokenizer.save(directory / "tokenizer.json")
            save_transformer_checkpoint(
                directory / "checkpoint.pt",
                prepared,
                config,
                _prepared_metadata(tokenizer),
            )
            self.assertEqual(core_status(directory / "checkpoint.pt")["state"], "trained")
            produced = generate(directory / "checkpoint.pt", "дизайн", max_new_tokens=2, temperature=0.0)
            self.assertIsInstance(produced, str)
        self.assertFalse(load_prepared_corpus(PROJECT).sufficient_for_training)


class CorpusReportTests(unittest.TestCase):
    def test_repository_corpus_is_empty_and_the_minimum_is_not_quality(self) -> None:
        corpus = load_prepared_corpus(PROJECT)
        report = readiness_report(corpus)
        self.assertEqual(report["documents"]["train"], 0)
        self.assertEqual(report["documents"]["validation"], 0)
        self.assertEqual(report["documents"]["test"], 0)
        self.assertEqual(report["characters"]["train"], 0)
        self.assertEqual(report["sources"], 0)
        self.assertFalse(report["technical_minimum_met"])
        self.assertFalse(report["quality_guaranteed"])
        self.assertIn("does not guarantee", report["statement"])

    def test_holdout_is_explicit_and_does_not_rewrite_the_stored_split(self) -> None:
        doc_id = "sha256:" + "ab" * 32
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "datasets" / "processed" / "documents"
            folder.mkdir(parents=True)
            stored = _document("Типографика и сетка.", "train", "ab" * 32, "typography")
            stored["doc_id"] = doc_id
            (folder / f"{'ab' * 32}.json").write_text(__import__("json").dumps(stored), encoding="utf-8")
            manifest = root / "datasets" / "processed" / "splits" / "test_holdout.jsonl"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"doc_id": "%s"}\n' % doc_id, encoding="utf-8")
            corpus = load_prepared_corpus(root)
            self.assertEqual(corpus.texts("test"), ["Типографика и сетка."])
            self.assertEqual(corpus.texts("train"), [])
            self.assertEqual(corpus.statistics["test_split"], "holdout_manifest")
            self.assertEqual(corpus.statistics["design_documents"], 1)
            reread = __import__("json").loads((folder / f"{'ab' * 32}.json").read_text(encoding="utf-8"))
            self.assertEqual(reread["split"], "train")
        shared = "один и тот же абзац"
        digest = sha256_text(shared)
        left = _prepared(shared, "train", "cd" * 32, digest)
        right = _prepared(shared, "train", "ef" * 32, digest)
        corpus = PreparedCorpus((left, right), (), {})
        with self.assertRaises(LanguageError) as leak:
            apply_test_holdout(corpus, {left.doc_id})
        self.assertEqual(leak.exception.reason, "split_leak")
        counted = accept_documents([
            _document("Общий язык.", "train", "11" * 32, "general"),
            _document("Сетка и модуль.", "train", "22" * 32, "typography"),
        ])
        self.assertEqual(counted.statistics["general_documents"], 1)
        self.assertEqual(counted.statistics["design_documents"], 1)


class BenchmarkTests(unittest.TestCase):
    def test_nano_benchmark_uses_synthetic_tokens(self) -> None:
        report = run_benchmark()
        self.assertFalse(report["trained_model"])
        self.assertEqual(report["corpus"], "synthetic")
        self.assertTrue(report["parameters_match_formula"])
        self.assertTrue(report["finite"])
        self.assertGreater(report["parameters"], 0)
        self.assertIsNotNone(report["rss_after_bytes"])


def _prepared(text: str, split: str, suffix: str, digest: str) -> PreparedDocument:
    return PreparedDocument(
        f"sha256:{suffix}",
        text,
        digest,
        split,
        "ru",
        {"title": "Заметка", "group": "notes", "collected_at": "2026-12-02"},
        {"spdx": "CC-BY-4.0", "holder": "Project Studio Design"},
        "general",
    )


def _prepared_metadata(tokenizer) -> dict:
    import random

    import torch

    optimizer = torch.optim.AdamW([torch.zeros(1)], lr=1e-3)
    return {
        "purpose": "training",
        "corpus_kind": "prepared",
        "seed": 1,
        "step": 1,
        "epoch": 0,
        "perplexity": 1.0,
        "validation_loss": 0.0,
        "metrics": {"train_loss": [0.0], "validation_loss": 0.0, "perplexity": 1.0},
        "optimizer": optimizer.state_dict(),
        "scheduler": {"base_lr": 1e-3, "min_lr": 0.0, "step_num": 1, "total": 1, "warmup": 0},
        "rng_torch": torch.get_rng_state(),
        "rng_python": random.getstate(),
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_version": tokenizer.version,
        "corpus": {"kind": "gate-check"},
    }


if __name__ == "__main__":
    unittest.main()
