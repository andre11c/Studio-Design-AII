"""Local application config, health, and error responses."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from starlette.requests import Request

from api.config import load_app_config
from api.logging_setup import configure_logging
from api.main import health, unhandled_exception

ROOT = Path(__file__).resolve().parents[1]


def _request(path: str) -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000),
    }
    return Request(scope)


class AppConfigTests(unittest.TestCase):
    def test_shipped_config_disables_the_model(self) -> None:
        config = load_app_config(ROOT)
        self.assertEqual(config.name, "Teny")
        self.assertEqual(config.version, "0.1.0")
        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 8000)
        self.assertEqual(config.mode, "local")
        self.assertFalse(config.model_enabled)
        self.assertIsNone(config.checkpoint)
        self.assertEqual(config.model_state, "disabled")

    def test_enabled_without_a_checkpoint_is_misconfigured(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "configs"
            config_dir.mkdir()
            (config_dir / "app.yaml").write_text(
                "\n".join(
                    [
                        "app:",
                        "  name: Teny",
                        "  version: 0.1.0",
                        "  host: 127.0.0.1",
                        "  port: 8000",
                        "  mode: local",
                        "model:",
                        "  enabled: true",
                        "  checkpoint: null",
                        "  tokenizer: null",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config = load_app_config(root)
            self.assertTrue(config.model_enabled)
            self.assertEqual(config.model_state, "misconfigured")

    def test_port_zero_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "configs"
            config_dir.mkdir()
            text = (ROOT / "configs" / "app.yaml").read_text(encoding="utf-8")
            (config_dir / "app.yaml").write_text(text.replace("port: 8000", "port: 0", 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(root)


class HealthTests(unittest.TestCase):
    def test_health_reports_the_model_as_disabled(self) -> None:
        payload = asyncio.run(health())
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "teny-web")
        self.assertEqual(payload["model"], "disabled")
        self.assertFalse(payload["model_enabled"])
        self.assertEqual(payload["version"], "0.1.0")

    def test_unhandled_errors_hide_the_exception_text(self) -> None:
        response = asyncio.run(unhandled_exception(_request("/boom"), RuntimeError("secret-token")))
        self.assertEqual(response.status_code, 500)
        body = json.loads(response.body)
        self.assertEqual(body, {"error": "internal_error"})
        self.assertNotIn(b"secret-token", response.body)

    def test_the_shell_does_not_pretend_the_model_is_trained(self) -> None:
        from api.services.teny import NOT_TRAINED_MESSAGE

        html = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
        self.assertIn(NOT_TRAINED_MESSAGE, html)
        self.assertNotIn("собственная модель", html.lower())
        self.assertNotIn("модель обучена", html.lower())


class LoggingTests(unittest.TestCase):
    def test_messages_go_to_the_log_file(self) -> None:
        root = Path(tempfile.mkdtemp())
        logger = configure_logging(root)
        try:
            logger.info("pipeline ready")
            for handler in logger.handlers:
                handler.flush()
            text = (root / "logs" / "teny.log").read_text(encoding="utf-8")
            self.assertIn("pipeline ready", text)
        finally:
            for handler in list(logger.handlers):
                filename = getattr(handler, "baseFilename", "")
                if filename and Path(filename).resolve().is_relative_to(root.resolve()):
                    handler.close()
                    logger.removeHandler(handler)
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
