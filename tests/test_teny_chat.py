"""Teny Chat status, refusal without weights, and dialog context."""

from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from api.main import app
from api.services.teny import NOT_TRAINED_MESSAGE
from language.dialog import MAX_CONTEXT_CHARS, prepare_context
from language.errors import LanguageError

PROJECT = Path(__file__).resolve().parents[1]


def invoke(method: str, path: str, body: bytes | None = None):
    raw_headers = []
    if body is not None:
        raw_headers.append((b"content-type", b"application/json"))
        raw_headers.append((b"content-length", str(len(body)).encode("ascii")))
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body or b"", "more_body": False}

    messages = []

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000),
        "app": app,
    }

    async def run():
        await app(scope, receive, send)

    asyncio.run(run())
    status = next(message["status"] for message in messages if message["type"] == "http.response.start")
    payload = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
    return status, payload


class PageTests(unittest.TestCase):
    def test_the_chat_section_is_in_the_existing_page(self) -> None:
        status, raw = invoke("GET", "/")
        self.assertEqual(status, 200)
        html = raw.decode("utf-8")
        self.assertIn("Персональный AI-помощник в области дизайна.", html)
        self.assertIn(NOT_TRAINED_MESSAGE, html)
        self.assertIn("Объясни принципы построения визуальной иерархии.", html)
        self.assertIn('id="chat-send" type="submit" disabled', html)
        script = (PROJECT / "web" / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("event.shiftKey", script)
        self.assertIn("teny.chat.v1", script)
        self.assertIn("model_not_trained", script)
        self.assertIn("Не удалось связаться с сервером.", script)
        self.assertIn("renderMarkdown", script)
        self.assertNotIn("datasets/", script)
        css = (PROJECT / "web" / "static" / "css" / "app.css").read_text(encoding="utf-8")
        self.assertIn(".chat-compose { flex-direction: column;", css)
        self.assertNotIn("display: none", css)
        self.assertNotIn("display:none", css)


class StatusTests(unittest.TestCase):
    def tearDown(self) -> None:
        if hasattr(app.state, "teny_checkpoint"):
            del app.state.teny_checkpoint

    def test_status_is_not_trained_and_importing_the_app_does_not_load_torch(self) -> None:
        status, raw = invoke("GET", "/api/teny/status")
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual(payload["state"], "model_not_trained")
        self.assertFalse(payload["generation_available"])
        self.assertEqual(payload["architecture"], "decoder-only-transformer")
        self.assertNotIn("reply", payload)
        log_path = Path(tempfile.gettempdir()) / "teny-chat-import.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-c", "import api.main, sys; raise SystemExit(0 if 'torch' not in sys.modules else 1)"],
                cwd=PROJECT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            code = process.wait(timeout=60)
        self.assertEqual(code, 0, log_path.read_text(encoding="utf-8"))

    def test_chat_refuses_without_weights_and_does_not_write_a_corpus(self) -> None:
        previous = app.state.checks_root
        try:
            with tempfile.TemporaryDirectory() as temporary:
                app.state.checks_root = Path(temporary)
                body = json.dumps(
                    {"conversation_id": "chat-1", "messages": [{"role": "user", "content": "Что такое иерархия?"}]}
                ).encode()
                status, raw = invoke("POST", "/api/teny/chat", body)
                self.assertEqual(status, 409, raw)
                payload = json.loads(raw)
                self.assertEqual(payload["error"], "model_not_trained")
                self.assertEqual(payload["message"], NOT_TRAINED_MESSAGE)
                self.assertNotIn("reply", payload)
                self.assertFalse((Path(temporary) / "datasets").exists())
        finally:
            app.state.checks_root = previous

    def test_invalid_input_and_length_are_refused(self) -> None:
        status, raw = invoke("POST", "/api/teny/chat", b"")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"], "body_empty")
        status, raw = invoke("POST", "/api/teny/chat", b"[]")
        self.assertEqual(json.loads(raw)["error"], "json_invalid")
        status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": [{"role": "system", "content": "x"}]}).encode())
        self.assertEqual(status, 400, raw)
        self.assertEqual(json.loads(raw)["error"], "role_invalid")
        status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": [{"role": "user", "content": " "}]}).encode())
        self.assertEqual(json.loads(raw)["error"], "message_empty")
        long_text = "а" * 4001
        status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": [{"role": "user", "content": long_text}]}).encode())
        self.assertEqual(json.loads(raw)["error"], "message_too_long")
        history = [{"role": "user", "content": "а"} for _ in range(21)]
        status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": history}).encode())
        self.assertEqual(json.loads(raw)["error"], "history_too_long")
        status, raw = invoke("POST", "/api/teny/chat", b'{"messages": []}' + b" " * 70000)
        self.assertEqual(status, 413, raw)

    def test_missing_corrupt_and_untrained_checkpoints_do_not_generate(self) -> None:
        import torch

        from language.model.config import TransformerConfig
        from language.model.transformer import build_transformer
        from language.tokenizer.bpe import train_bpe
        from language.training.transformer_checkpoint import save_transformer_checkpoint
        from language.training.transformer_loop import fit_transformer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            app.state.teny_checkpoint = root / "missing.pt"
            status, raw = invoke("GET", "/api/teny/status")
            self.assertEqual(json.loads(raw)["state"], "model_error")
            torch.save({"schema": "teny-transformer-checkpoint-1", "config": {}}, root / "broken.pt")
            app.state.teny_checkpoint = root / "broken.pt"
            status, raw = invoke("GET", "/api/teny/status")
            self.assertEqual(json.loads(raw)["state"], "model_error")
            fit_transformer(["дизайн и цвет."], ["проверка отдельно."], root / "synthetic", steps=1, seed=1)
            app.state.teny_checkpoint = root / "synthetic" / "checkpoint.pt"
            status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": [{"role": "user", "content": "Иерархия"}]}).encode())
            self.assertEqual(status, 409, raw)
            self.assertNotIn("reply", json.loads(raw))
            tokenizer = train_bpe(["дизайн и цвет."], 64)
            config = TransformerConfig(
                vocab_size=len(tokenizer.vocab),
                d_model=32,
                num_layers=2,
                num_heads=4,
                max_seq_len=16,
                intermediate_size=64,
                dropout=0.0,
                initialization_seed=1,
            ).validated()
            directory = root / "prepared"
            directory.mkdir()
            tokenizer.save(directory / "tokenizer.json")
            save_transformer_checkpoint(directory / "checkpoint.pt", build_transformer(config), config, _metadata(tokenizer))
            app.state.teny_checkpoint = directory / "checkpoint.pt"
            status, raw = invoke("GET", "/api/teny/status")
            self.assertEqual(json.loads(raw)["state"], "model_ready")
            status, raw = invoke("POST", "/api/teny/chat", json.dumps({"messages": [{"role": "user", "content": "Иерархия"}]}).encode())
            self.assertEqual(status, 200, raw)
            payload = json.loads(raw)
            self.assertIsInstance(payload["reply"], str)
            self.assertNotEqual(payload["reply"], NOT_TRAINED_MESSAGE)
            folder = PROJECT / "datasets" / "processed" / "documents"
            stored = list(folder.glob("*.json")) if folder.exists() else []
            self.assertEqual(stored, [])


class DialogTests(unittest.TestCase):
    def test_context_keeps_roles_and_drops_the_oldest_text(self) -> None:
        messages = [
            {"role": "user", "content": "А" * 300},
            {"role": "assistant", "content": "Б" * 300},
            {"role": "user", "content": "В" * 100},
        ]
        prepared = prepare_context(messages)
        self.assertLessEqual(sum(len(item["content"]) for item in prepared["messages"]), MAX_CONTEXT_CHARS)
        self.assertEqual(prepared["messages"][-1]["role"], "user")
        self.assertTrue(prepared["prompt"].startswith("User:") or prepared["prompt"].startswith("Teny:"))
        self.assertIn("В" * 100, prepared["prompt"])
        self.assertNotIn("А" * 300, prepared["prompt"])
        with self.assertRaises(LanguageError):
            prepare_context([{"role": "assistant", "content": "только ответ"}])


def _metadata(tokenizer) -> dict:
    import torch

    return {
        "purpose": "training",
        "corpus_kind": "prepared",
        "seed": 1,
        "step": 1,
        "epoch": 0,
        "perplexity": 1.0,
        "validation_loss": 0.0,
        "metrics": {"train_loss": [0.0], "validation_loss": 0.0, "perplexity": 1.0},
        "optimizer": torch.optim.AdamW([torch.zeros(1)], lr=1e-3).state_dict(),
        "scheduler": {"base_lr": 1e-3, "min_lr": 0.0, "step_num": 1, "total": 1, "warmup": 0},
        "rng_torch": torch.get_rng_state(),
        "rng_python": random.getstate(),
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_version": tokenizer.version,
        "corpus": {"kind": "gate-check"},
    }


if __name__ == "__main__":
    unittest.main()
