"""Browser API for contrast checks, saved history, and color harmonies."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from api.main import app
from tools.color import palette, parse_hex
from tools.contrast import check_contrast

PROJECT = Path(__file__).resolve().parents[1]


def invoke(method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
    """Call the ASGI app without an extra HTTP client."""
    raw_headers = []
    if body is not None and (headers is None or "content-type" not in {key.lower() for key in headers}):
        raw_headers.append((b"content-type", b"application/json"))
    if headers:
        for key, value in headers.items():
            raw_headers.append((key.lower().encode("latin-1"), value.encode("latin-1")))
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body or b"", "more_body": False}

    messages = []

    async def send(message):
        messages.append(message)

    query = b""
    if "?" in path:
        path, query_text = path.split("?", 1)
        query = query_text.encode("ascii")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query,
        "headers": raw_headers,
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000),
    }

    async def run():
        await app(scope, receive, send)

    asyncio.run(run())
    status = next(message["status"] for message in messages if message["type"] == "http.response.start")
    payload = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
    return status, payload


class DesignApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = app.state.checks_root
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        app.state.checks_root = self.root

    def tearDown(self) -> None:
        app.state.checks_root = self.previous
        self.temporary.cleanup()

    def test_contrast_check_is_saved_and_reread(self) -> None:
        report = check_contrast("#000000", "#FFFFFF", text_size="normal")
        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#000000", "background": "#FFFFFF", "text_size": "normal"}).encode(),
        )
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual(payload["ratio"], 21.0)
        self.assertEqual(payload["ratio"], report.ratio)
        self.assertEqual(payload["summary"], report.summary)
        self.assertEqual(payload["ratio_text"], "21.00:1")
        self.assertTrue(payload["passes_aa_normal"])
        self.assertTrue(payload["passes_aaa_normal"])
        self.assertTrue(payload["passes_aa_large"])
        self.assertTrue(payload["passes_aaa_large"])
        self.assertIn("Обычный текст", payload["summary"])
        check_id = payload["check_id"]

        status, raw = invoke("GET", "/api/contrast")
        self.assertEqual(status, 200, raw)
        listed = json.loads(raw)
        self.assertEqual([item["check_id"] for item in listed["checks"]], [check_id])
        self.assertEqual(listed["checks"][0]["ratio"], 21.0)
        self.assertEqual(listed["damaged"], [])

        status, raw = invoke("GET", f"/api/contrast/{check_id}")
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["ratio"], 21.0)
        self.assertFalse((self.root / "datasets").exists())

    def test_a_new_process_reads_the_saved_check(self) -> None:
        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#000", "background": "#fff"}).encode(),
        )
        self.assertEqual(status, 200, raw)
        check_id = json.loads(raw)["check_id"]
        script = self.root / "reread.py"
        script.write_text(
            "\n".join(
                [
                    "import asyncio, json, sys",
                    "from pathlib import Path",
                    f"sys.path.insert(0, {str(PROJECT)!r})",
                    "from api.main import app",
                    f"app.state.checks_root = Path({str(self.root)!r})",
                    "MESSAGES = []",
                    "async def receive():",
                    "    return {'type': 'http.request', 'body': b'', 'more_body': False}",
                    "async def send(message):",
                    "    MESSAGES.append(message)",
                    "async def main():",
                    "    scope = {",
                    "        'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',",
                    f"        'method': 'GET', 'scheme': 'http', 'path': '/api/contrast/{check_id}',",
                    f"        'raw_path': b'/api/contrast/{check_id}', 'query_string': b'',",
                    "        'headers': [], 'client': ('127.0.0.1', 9), 'server': ('127.0.0.1', 8000),",
                    "    }",
                    "    await app(scope, receive, send)",
                    "    body = b''.join(item.get('body', b'') for item in MESSAGES if item['type'] == 'http.response.body')",
                    "    print(body.decode('utf-8'))",
                    "asyncio.run(main())",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        completed = subprocess.run(
            [sys.executable, str(script)],
            cwd=PROJECT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        reopened = json.loads(completed.stdout)
        self.assertEqual(reopened["check_id"], check_id)
        self.assertEqual(reopened["ratio"], 21.0)
        self.assertNotIn("Traceback", completed.stdout)

    def test_gray_pair_uses_the_wcag_thresholds(self) -> None:
        report = check_contrast("#767676", "#FFFFFF")
        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#767676", "background": "#FFFFFF", "text_size": "large"}).encode(),
        )
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual(payload["ratio"], report.ratio)
        self.assertGreaterEqual(payload["ratio"], 4.5)
        self.assertLess(payload["ratio"], 7)
        self.assertTrue(payload["passes_aa_normal"])
        self.assertFalse(payload["passes_aaa_normal"])
        self.assertEqual(payload["text_size"], "large")
        self.assertIn("Крупный текст", payload["summary"])

    def test_invalid_contrast_input_stays_on_the_page_contract(self) -> None:
        cases = [
            ({"foreground": "<script>alert(1)</script>", "background": "#FFFFFF"}, "hex_invalid"),
            ({"foreground": "nope", "background": "#FFFFFF"}, "hex_invalid"),
            ({"foreground": "#FFFF", "background": "#FFFFFF"}, "alpha_not_supported"),
            ({"foreground": "#000000", "background": "#FFFFFF", "text_size": "normal", "point_size": 18}, "text_size_conflict"),
            ({"foreground": "#000000", "background": "#FFFFFF", "note": "<script>"}, "field_invalid"),
            ({}, "field_invalid"),
        ]
        for payload, reason in cases:
            with self.subTest(payload=payload):
                status, raw = invoke("POST", "/api/contrast", json.dumps(payload).encode())
                self.assertEqual(status, 400, raw)
                body = json.loads(raw)
                self.assertEqual(body["error"], reason)
                self.assertNotIn("<script>", raw.decode("utf-8"))
                self.assertNotIn("Traceback", raw.decode("utf-8"))
                self.assertNotIn("store.py", raw.decode("utf-8"))

        status, raw = invoke("POST", "/api/contrast", b"")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"], "body_empty")
        status, raw = invoke("POST", "/api/contrast", b"[1]")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"], "json_invalid")
        status, raw = invoke("POST", "/api/contrast", b"{", {"content-type": "text/plain"})
        self.assertEqual(status, 415)
        status, raw = invoke("POST", "/api/contrast", b"{}", {"content-length": "5000"})
        self.assertEqual(status, 413)
        self.assertEqual(json.loads(raw)["error"], "body_too_large")
        status, raw = invoke("POST", "/api/contrast", b'{"foreground":"#000","background":"#fff","pad":"' + b"A" * 5000 + b'"}')
        self.assertEqual(status, 413)

    def test_history_reports_a_damaged_record_and_keeps_the_valid_one(self) -> None:
        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#000000", "background": "#FFFFFF"}).encode(),
        )
        check_id = json.loads(raw)["check_id"]
        bad_id = "contrast-" + ("ab" * 16)
        folder = self.root / "storage" / "checks" / "records"
        (folder / f"{bad_id}.json").write_text("{", encoding="utf-8")
        journal = self.root / "storage" / "checks" / "journal.jsonl"
        journal.write_text(journal.read_text(encoding="utf-8") + "not-json\n", encoding="utf-8")

        status, raw = invoke("GET", "/api/contrast")
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual([item["check_id"] for item in payload["checks"]], [check_id])
        reasons = {item["reason"] for item in payload["damaged"]}
        self.assertIn("journal_corrupt", reasons)
        self.assertIn("record_corrupt", reasons)

        status, raw = invoke("GET", f"/api/contrast/{bad_id}")
        self.assertEqual(status, 409, raw)
        self.assertEqual(json.loads(raw)["error"], "record_corrupt")
        self.assertNotIn("Traceback", raw.decode("utf-8"))
        status, raw = invoke("GET", f"/api/contrast/{check_id}")
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["ratio"], 21.0)

        status, raw = invoke("GET", "/api/contrast/contrast-" + "0" * 32)
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(raw)["error"], "record_missing")
        status, raw = invoke("GET", "/api/contrast/not-an-id")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"], "check_id_invalid")

    def test_color_studio_returns_the_python_palette(self) -> None:
        color = parse_hex("#FF0000")
        expected = palette(color)
        status, raw = invoke("POST", "/api/color", json.dumps({"hex": "#FF0000"}).encode())
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual(payload["hex"], "#FF0000")
        self.assertEqual(payload["rgb"], [255, 0, 0])
        self.assertIn("#00FFFF", payload["harmonies"]["complementary"])
        for name in ("complementary", "analogous", "triadic", "split_complementary"):
            self.assertEqual(payload["harmonies"][name], [item.hex for item in expected[name]])
        self.assertEqual([item["hex"] for item in payload["tones"]], [item.hex for item in expected["tones"]])
        self.assertEqual([item["lightness"] for item in payload["tones"]], [10, 30, 50, 70, 90])

        status, raw = invoke("POST", "/api/color", json.dumps({"hex": "<script>"}).encode())
        self.assertEqual(status, 400, raw)
        self.assertEqual(json.loads(raw)["error"], "hex_invalid")
        self.assertNotIn("<script>", raw.decode("utf-8"))
        self.assertNotIn("Traceback", raw.decode("utf-8"))

    def test_the_page_calls_the_api_instead_of_reimplementing_contrast(self) -> None:
        status, raw = invoke("GET", "/")
        self.assertEqual(status, 200, raw)
        html = raw.decode("utf-8")
        self.assertIn("Проверить и сохранить", html)
        self.assertIn('id="history-list"', html)
        self.assertIn('id="color-hex"', html)
        self.assertIn("Обученные веса ещё не созданы", html)
        self.assertNotIn("модель обучена", html.lower())
        script = (PROJECT / "web" / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("0.2126", script)
        self.assertNotIn("12.92", script)
        self.assertNotIn("**2.4", script)
        css = (PROJECT / "web" / "static" / "css" / "app.css").read_text(encoding="utf-8")
        self.assertNotIn("display: none", css)
        self.assertNotIn("display:none", css)
        self.assertIn("Сохранить палитру", html)
        self.assertIn("confirm-dialog", html)

    def test_non_text_export_and_confirmed_delete(self) -> None:
        from api.reports import contrast_html

        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#000000", "background": "#FFFFFF"}).encode(),
        )
        first = json.loads(raw)
        self.assertTrue(first["passes_non_text"])
        self.assertIn("1.4.11", first["non_text_summary"])
        status, raw = invoke(
            "POST",
            "/api/contrast",
            json.dumps({"foreground": "#CCCCCC", "background": "#FFFFFF"}).encode(),
        )
        second = json.loads(raw)
        self.assertFalse(second["passes_non_text"])
        check_id = first["check_id"]
        other_id = second["check_id"]

        status, raw = invoke("GET", f"/api/contrast/{check_id}/export?format=json")
        self.assertEqual(status, 200, raw)
        exported = json.loads(raw)
        self.assertEqual(exported["ratio"], 21.0)
        self.assertEqual(exported["schema"], "teny-contrast-export-1")
        status, raw = invoke("GET", f"/api/contrast/{check_id}/export?format=html")
        self.assertEqual(status, 200, raw)
        self.assertIn(b"21.00:1", raw)
        self.assertIn("1.4.11", raw.decode("utf-8"))
        self.assertNotIn(b"<script", raw.lower())
        status, raw = invoke("GET", f"/api/contrast/{check_id}/export?format=xml")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"], "export_invalid")

        escaped = contrast_html({"summary": "<script>alert(1)</script>", "foreground": "#000000", "background": "#FFFFFF"})
        self.assertNotIn(b"<script>", escaped)
        self.assertIn(b"&lt;script&gt;", escaped)

        before = invoke("GET", f"/api/contrast/{check_id}")
        status, raw = invoke("DELETE", f"/api/contrast/{check_id}", json.dumps({"confirm": False}).encode())
        self.assertEqual(status, 400, raw)
        self.assertEqual(json.loads(raw)["error"], "confirmation_required")
        self.assertNotIn(b"Traceback", raw)
        status, raw = invoke("GET", f"/api/contrast/{check_id}")
        self.assertEqual(status, before[0])
        status, raw = invoke("DELETE", f"/api/contrast/{check_id}", b"")
        self.assertEqual(status, 400)
        status, raw = invoke("DELETE", f"/api/contrast/{check_id}", json.dumps({"confirm": True}).encode())
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["deleted"])
        status, raw = invoke("GET", f"/api/contrast/{check_id}")
        self.assertEqual(status, 404)
        status, raw = invoke("GET", f"/api/contrast/{other_id}")
        self.assertEqual(status, 200, raw)
        self.assertFalse((self.root / "datasets").exists())

    def test_palette_history_survives_a_damaged_neighbor(self) -> None:
        status, raw = invoke("POST", "/api/palettes", json.dumps({"hex": "#FF0000"}).encode())
        self.assertEqual(status, 200, raw)
        saved = json.loads(raw)
        self.assertIn("#00FFFF", saved["harmonies"]["complementary"])
        palette_id = saved["palette_id"]
        status, raw = invoke("GET", f"/api/palettes/{palette_id}")
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["hex"], "#FF0000")
        bad_id = "palette-" + ("cd" * 16)
        folder = self.root / "storage" / "palettes" / "records"
        (folder / f"{bad_id}.json").write_text("{", encoding="utf-8")
        status, raw = invoke("GET", "/api/palettes")
        self.assertEqual(status, 200, raw)
        payload = json.loads(raw)
        self.assertEqual([item["palette_id"] for item in payload["palettes"]], [palette_id])
        self.assertIn("record_corrupt", {item["reason"] for item in payload["damaged"]})
        status, raw = invoke("DELETE", f"/api/palettes/{palette_id}", json.dumps({"confirm": True}).encode())
        self.assertEqual(status, 200, raw)
        status, raw = invoke("GET", "/api/palettes")
        self.assertEqual(json.loads(raw)["palettes"], [])
        self.assertTrue((folder / f"{bad_id}.json").is_file())
