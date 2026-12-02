"""Startup, shutdown, data location, and offline behavior of the local app."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from api.runtime import port_available, prepare_data_root, resolve_data_root

PROJECT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _request(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    except (TimeoutError, OSError, http.client.HTTPException):
        return 0, b""
    finally:
        connection.close()


def _wait_for_health(port: int) -> dict:
    deadline = time.time() + 20
    last = b""
    while time.time() < deadline:
        status, raw = _request(port, "GET", "/health")
        last = raw
        if status == 200:
            return json.loads(raw.decode("utf-8"))
        time.sleep(0.2)
    raise AssertionError(last.decode("utf-8", errors="replace"))


class DataRootTests(unittest.TestCase):
    def test_packaged_data_stays_outside_the_install_and_temp_directories(self) -> None:
        local = Path("C:/Users/studio/AppData/Local")
        root = resolve_data_root(
            Path("C:/Program Files/Teny"),
            frozen=True,
            environ={"LOCALAPPDATA": str(local), "TENY_DATA_ROOT": ""},
        )
        self.assertEqual(root, (local / "Project Studio Design" / "Teny").resolve())
        self.assertNotIn("Program Files", str(root))
        self.assertNotEqual(root, Path(tempfile.gettempdir()).resolve())

    def test_an_explicit_data_root_is_accepted_and_a_relative_one_is_refused(self) -> None:
        chosen = Path(tempfile.gettempdir()) / "teny-data-root-test"
        root = resolve_data_root(PROJECT, frozen=False, environ={"TENY_DATA_ROOT": str(chosen)})
        self.assertEqual(root, chosen.resolve())
        with self.assertRaises(ValueError):
            resolve_data_root(PROJECT, environ={"TENY_DATA_ROOT": "storage"})

    def test_preparing_the_data_root_does_not_remove_an_existing_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = root / "storage" / "checks" / "records" / "keep.json"
            record.parent.mkdir(parents=True)
            record.write_text('{"keep": true}\n', encoding="utf-8")
            prepare_data_root(root)
            prepare_data_root(root)
            self.assertEqual(record.read_text(encoding="utf-8"), '{"keep": true}\n')
            self.assertTrue((root / "logs").is_dir())
            self.assertTrue((root / "storage" / "palettes" / "records").is_dir())
            self.assertFalse((root / "datasets").exists())


class ServerLifecycleTests(unittest.TestCase):
    def test_a_busy_port_stops_before_a_second_server_starts(self) -> None:
        port = _free_port()
        held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        held.bind(("127.0.0.1", port))
        held.listen(1)
        self.addCleanup(held.close)
        self.assertFalse(port_available("127.0.0.1", port))
        log_path = Path(tempfile.gettempdir()) / f"teny-busy-{port}.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-c", "from run_web import main; main()"],
                cwd=PROJECT,
                env={**os.environ, "TENY_PORT": str(port), "TENY_RELOAD": "0"},
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                code = process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
                code = process.returncode
        text = log_path.read_text(encoding="utf-8")
        self.assertEqual(code, 1, text)
        self.assertIn("уже занят", text)
        self.assertNotIn("Traceback", text)

    def test_restart_keeps_history_and_export_works_without_a_network(self) -> None:
        port = _free_port()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = {**os.environ, "TENY_DATA_ROOT": str(root)}
            first = self._start(port, env)
            try:
                health = _wait_for_health(port)
                self.assertEqual(health["version"], "0.1.0")
                self.assertEqual(health["model"], "disabled")
                status, raw = _request(
                    port,
                    "POST",
                    "/api/contrast",
                    json.dumps({"foreground": "#000000", "background": "#FFFFFF"}).encode(),
                )
                self.assertEqual(status, 200, raw)
                check_id = json.loads(raw)["check_id"]
            finally:
                self._stop(first)
            self.assertTrue(port_available("127.0.0.1", port))
            second = self._start(port, env)
            try:
                _wait_for_health(port)
                status, raw = _request(port, "GET", f"/api/contrast/{check_id}")
                self.assertEqual(status, 200, raw)
                self.assertEqual(json.loads(raw)["ratio"], 21.0)
                status, raw = _request(port, "GET", f"/api/contrast/{check_id}/export?format=html")
                self.assertEqual(status, 200, raw)
                self.assertIn(b"21.00:1", raw)
                damaged = "contrast-" + ("ab" * 16)
                folder = root / "storage" / "checks" / "records"
                (folder / f"{damaged}.json").write_text("{", encoding="utf-8")
                status, raw = _request(port, "GET", "/api/contrast")
                self.assertEqual(status, 200, raw)
                payload = json.loads(raw)
                self.assertEqual([item["check_id"] for item in payload["checks"]], [check_id])
                self.assertTrue(any(item["reason"] == "record_corrupt" for item in payload["damaged"]))
            finally:
                self._stop(second)
            self.assertTrue((root / "storage" / "checks" / "records" / f"{check_id}.json").is_file())

    def _start(self, port: int, env: dict[str, str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=PROJECT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def _stop(self, process: subprocess.Popen[bytes]) -> None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
