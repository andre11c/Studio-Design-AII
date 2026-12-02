"""Recovery after an interrupted local Data Engine write."""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from data_engine.cli import main
from data_engine.config import load_config
from data_engine.corpus import corpus_paths, document_path
from data_engine.errors import EngineError
from data_engine.export import refresh_derived
from data_engine.ingest import ingest_file
from data_engine.integrity import recover_corpus
from data_engine.storage import (
    _lock_is_stale,
    append_jsonl,
    corpus_lock,
    read_jsonl,
    repair_torn_tail,
    write_jsonl_atomic,
)
from tests.test_data_engine import CorpusCase, far_text


class JournalTests(unittest.TestCase):
    def test_a_torn_tail_is_removed_and_a_complete_line_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "journal.jsonl"
            path.write_text('{"a": 1}\n{"b":', encoding="utf-8")
            self.assertTrue(repair_torn_tail(path))
            self.assertEqual(read_jsonl(path), [{"a": 1}])
            path.write_text('{"a": 1}', encoding="utf-8")
            append_jsonl(path, {"b": 2})
            self.assertEqual(read_jsonl(path), [{"a": 1}, {"b": 2}])

    def test_a_broken_middle_line_stops_the_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "journal.jsonl"
            path.write_text('{"a": 1}\nNOTJSON\n{"b": 2}\n', encoding="utf-8")
            with self.assertRaises(EngineError) as caught:
                read_jsonl(path)
            self.assertEqual(caught.exception.reason, "journal_corrupt")


class LockTests(unittest.TestCase):
    def test_a_dead_pid_is_replaced_and_a_live_pid_is_kept(self) -> None:
        self.assertFalse(_pid_alive_for_test(2_000_000_000))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lock = root / "datasets" / "processed" / ".lock"
            lock.parent.mkdir(parents=True)
            lock.write_text("2000000000\n", encoding="utf-8")
            with corpus_lock(root):
                self.assertEqual(int(lock.read_text(encoding="utf-8").strip()), os.getpid())
            self.assertFalse(lock.exists())
            lock.write_text(f"{os.getpid()}\n", encoding="utf-8")
            old = time.time() - 10_000
            os.utime(lock, (old, old))
            self.assertFalse(_lock_is_stale(lock))
            lock.write_text("", encoding="utf-8")
            self.assertFalse(_lock_is_stale(lock))
            os.utime(lock, (old, old))
            self.assertTrue(_lock_is_stale(lock))
            with corpus_lock(root):
                self.assertEqual(int(lock.read_text(encoding="utf-8").strip()), os.getpid())


class RecoveryTests(CorpusCase):
    def test_torn_quarantine_does_not_block_the_next_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            self.ingest(root, "one", far_text(1), "series")
            quarantine = corpus_paths(root)["quarantine"]
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            previous = quarantine.read_text(encoding="utf-8") if quarantine.exists() else ""
            if previous and not previous.endswith("\n"):
                previous += "\n"
            quarantine.write_text(previous + '{"reason":', encoding="utf-8")
            second = self.ingest(root, "two", far_text(2), "other")
            self.assertEqual(second.status, "accepted")
            self.assertNotIn('{"reason":', quarantine.read_text(encoding="utf-8"))

    def test_interrupted_document_is_rebuilt_from_the_blob(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            first = self.ingest(root, "one", far_text(1), "series")
            path = document_path(root, first.doc_id)
            original = json.loads(path.read_text(encoding="utf-8"))
            path.write_text("{", encoding="utf-8")
            report = recover_corpus(root, load_config(root))
            self.assertEqual(report["documents_isolated"], 1)
            self.assertEqual(report["documents_rebuilt"], 1)
            restored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(restored, original)
            rows = [row for row in read_jsonl(corpus_paths(root)["assignments"]) if row["doc_id"] == first.doc_id]
            self.assertEqual(len(rows), 1)
            self.assertTrue((root / "datasets" / "processed" / "documents_corrupt").exists())

    def test_missing_assignment_is_backfilled_from_the_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            first = self.ingest(root, "one", far_text(3), "series")
            assignments = corpus_paths(root)["assignments"]
            write_jsonl_atomic(assignments, [])
            report = recover_corpus(root, load_config(root))
            self.assertEqual(report["assignments_backfill"], 1)
            restored = read_jsonl(assignments)
            self.assertEqual(restored[0]["doc_id"], first.doc_id)
            self.assertEqual(restored[0]["split"], first.split)
            self.assertEqual(restored[0]["reason"], "recover")

    def test_corrupt_blob_is_replaced_on_the_next_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            text = far_text(4)
            first = self.ingest(root, "one", text, "series")
            blob = corpus_paths(root)["blobs"] / first.raw_sha256
            blob.write_bytes(b"corrupt")
            again = self.ingest(root, "again", text, "series")
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(blob.read_bytes(), text.encode("utf-8"))
            isolated = list((root / "datasets" / "raw" / "blobs_corrupt").iterdir())
            self.assertEqual(len(isolated), 1)

    def test_unreadable_sidecar_does_not_block_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            source, meta = self.write_pair(root, "one", far_text(5), "series")
            accepted = ingest_file(root, source, meta, load_config(root))
            stored = corpus_paths(root)["sidecars"] / f"{accepted.raw_sha256}.json"
            stored.write_text("{", encoding="utf-8")
            again = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(stored.read_bytes(), meta.read_bytes())

    def test_a_split_disagreement_is_not_rewritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            first = self.ingest(root, "one", far_text(6), "series")
            path = document_path(root, first.doc_id)
            payload = json.loads(path.read_text(encoding="utf-8"))
            flipped = "validation" if payload["split"] == "train" else "train"
            payload["split"] = flipped
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(EngineError) as caught:
                refresh_derived(root, load_config(root))
            self.assertEqual(caught.exception.reason, "assignment_mismatch")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["split"], flipped)

    def test_missing_input_returns_a_controlled_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            try:
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    code = main(
                        [
                            "--root",
                            str(root),
                            "ingest",
                            "--input",
                            str(root / "missing.txt"),
                            "--sidecar",
                            str(root / "missing.json"),
                        ]
                    )
                self.assertEqual(code, 2)
                self.assertIn("file_not_found", stderr.getvalue())
            finally:
                _close_logs_under(root)


def _close_logs_under(root: Path) -> None:
    """Release log files so Windows can delete the temporary directory."""
    base = root.resolve()
    for candidate in logging.Logger.manager.loggerDict.values():
        if not isinstance(candidate, logging.Logger):
            continue
        for handler in list(candidate.handlers):
            filename = getattr(handler, "baseFilename", "")
            if not filename:
                continue
            try:
                inside = Path(filename).resolve().is_relative_to(base)
            except OSError:
                inside = False
            if inside:
                handler.close()
                candidate.removeHandler(handler)


def _pid_alive_for_test(pid: int) -> bool:
    from data_engine.storage import _pid_alive

    return _pid_alive(pid)


if __name__ == "__main__":
    unittest.main()
