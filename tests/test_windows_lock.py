"""Windows lock run for Data Engine.

Run on Windows 10 or 11:

    python -m unittest tests.test_windows_lock -v

The tests call corpus_lock, which uses msvcrt.locking when os.name is nt.
On any other operating system the module is skipped. A skip is not a Windows
result and must not be reported as one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from data_engine.audit import audit_corpus
from data_engine.config import load_config
from data_engine.corpus import corpus_paths
from data_engine.storage import corpus_lock
from tests.test_data_engine import ROOT, CorpusCase, far_text

WINDOWS_ONLY = "not executed: msvcrt locking requires Windows (os.name == 'nt')"


@unittest.skipUnless(os.name == "nt", WINDOWS_ONLY)
class WindowsLockTests(CorpusCase):
    def test_msvcrt_lock_blocks_a_second_process_and_releases_when_the_holder_dies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            ready = root / "ready"
            script = (
                "import sys\n"
                "import time\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, sys.argv[3])\n"
                "from data_engine.storage import corpus_lock\n"
                "root = Path(sys.argv[1])\n"
                "ready = Path(sys.argv[2])\n"
                "with corpus_lock(root, timeout_seconds=5):\n"
                "    ready.write_text('held', encoding='utf-8')\n"
                "    time.sleep(30)\n"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", script, str(root), str(ready), str(ROOT)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if ready.exists():
                        break
                    if process.poll() is not None:
                        self.fail(process.stderr.read() if process.stderr is not None else "child exited")
                    time.sleep(0.05)
                else:
                    self.fail("child did not acquire the msvcrt lock")
                with self.assertRaises(TimeoutError):
                    with corpus_lock(root, timeout_seconds=0.4):
                        pass
                process.kill()
                process.wait(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
            with corpus_lock(root, timeout_seconds=2):
                pass
            accepted = self.ingest(root, "after-kill", far_text(31), "windows-after-kill")
            self.assertEqual(accepted.status, "accepted")

    def test_two_windows_processes_ingest_without_losing_a_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            left_source, left_meta = self.write_pair(root, "left", far_text(32), "windows-left")
            right_source, right_meta = self.write_pair(root, "right", far_text(33), "windows-right")
            processes = [
                subprocess.Popen(
                    self._ingest_command(root, source, meta),
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for source, meta in ((left_source, left_meta), (right_source, right_meta))
            ]
            try:
                for process in processes:
                    stdout, stderr = process.communicate(timeout=60)
                    self.assertEqual(process.returncode, 0, stderr)
                    self.assertIn("accepted", stdout)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
            documents = list(corpus_paths(root)["documents"].glob("*.json"))
            self.assertEqual(len(documents), 2)
            assignments = corpus_paths(root)["assignments"].read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(assignments), 2)
            self.assertEqual(audit_corpus(root, load_config(root)), [])
            self.assertEqual(
                {json.loads(path.read_text(encoding="utf-8"))["doc_id"] for path in documents},
                {json.loads(line)["doc_id"] for line in assignments},
            )

    def _ingest_command(self, root: Path, source: Path, meta: Path) -> list[str]:
        return [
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
        ]


if __name__ == "__main__":
    unittest.main(verbosity=2)
