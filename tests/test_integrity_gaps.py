"""Durability, export completeness, and conflict recovery.

Fixtures stay in a temporary directory. They are not a training corpus.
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
from unittest.mock import patch

from data_engine.audit import audit_corpus
from data_engine.clean import doc_id_filename, doc_id_for
from data_engine.config import load_config
from data_engine.correct import correct_metadata
from data_engine.corpus import blob_path, corpus_paths, document_path
from data_engine.errors import EngineError
from data_engine.recover import commit_is_consistent, recover
from data_engine.storage import (
    _binary_flag,
    _fsync_dir,
    _write_temp,
    append_jsonl,
    corpus_lock,
    read_jsonl,
    write_once_bytes,
    repair_torn_jsonl,
    write_json_atomic,
)
from tests.test_data_engine import CorpusCase, far_text


def _codes(findings) -> set[str]:
    return {item.code for item in findings}


def _rewrite(path: Path, rows: list[dict]) -> None:
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8")


class DirectorySyncTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "directory fsync is only required on POSIX")
    def test_replace_and_new_journal_sync_the_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            derived = root / "derived"
            derived.mkdir()
            journal = root / "journals" / "manifest.jsonl"
            synced: list[Path] = []
            original = _fsync_dir

            def record(path: Path) -> None:
                synced.append(Path(path))
                original(path)

            with patch("data_engine.storage._fsync_dir", side_effect=record):
                write_json_atomic(derived / "stats.json", {"documents": 1})
                self.assertIn(derived, synced)
                synced.clear()
                append_jsonl(journal, {"doc_id": "sha256:" + "ab" * 32, "split": "train"})
            self.assertTrue((derived / "stats.json").is_file())
            self.assertIn(journal.parent, synced)
            self.assertEqual(read_jsonl(journal)[0]["split"], "train")
            again = read_jsonl(journal)
            append_jsonl(journal, {"doc_id": "sha256:" + "cd" * 32, "split": "validation"})
            self.assertEqual(len(read_jsonl(journal)), 2)
            self.assertEqual(again[0]["doc_id"], read_jsonl(journal)[0]["doc_id"])


class DurableWriteTests(unittest.TestCase):
    def test_partial_write_keeps_newline_bytes_and_requests_binary_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "document.json"
            data = b'{"text":"a\\nb"}\r\n'
            self.assertEqual(_write_temp(target, data).read_bytes(), data)
            captured: list[int] = []
            real_open = os.open
            injected = not hasattr(os, "O_BINARY")
            binary = 0x8000 if injected else os.O_BINARY

            def spy(path, flags, mode=0o777, *args, **kwargs):
                if str(path).endswith(".partial"):
                    captured.append(flags)
                call_flags = flags & ~binary if injected else flags
                return real_open(path, call_flags, mode, *args, **kwargs)

            with patch("data_engine.storage.os.O_BINARY", binary, create=True):
                with patch("data_engine.storage.os.open", side_effect=spy):
                    written = _write_temp(target, data)
            self.assertEqual(written.read_bytes(), data)
            self.assertTrue(captured)
            self.assertEqual(captured[0] & binary, binary)
            self.assertEqual(_binary_flag() & binary, 0 if injected else binary)

    def test_failed_journal_repair_keeps_every_complete_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            journal = Path(temporary) / "corrections.jsonl"
            complete = b'{"doc_id":"sha256:' + b"ab" * 32 + b'","field":"source.title"}\n'
            torn = complete + b'{"doc_id":"sha'
            journal.write_bytes(torn)
            with patch("data_engine.storage.os.replace", side_effect=OSError("crash before replace")):
                with self.assertRaises(OSError):
                    repair_torn_jsonl(journal)
            self.assertEqual(journal.read_bytes(), torn)
            self.assertTrue(repair_torn_jsonl(journal))
            self.assertEqual(journal.read_bytes(), complete)
            missing_newline = complete.rstrip(b"\n")
            journal.write_bytes(missing_newline)
            with patch("data_engine.storage.os.replace", side_effect=OSError("crash before replace")):
                with self.assertRaises(OSError):
                    repair_torn_jsonl(journal)
            self.assertEqual(journal.read_bytes(), missing_newline)
            self.assertTrue(repair_torn_jsonl(journal))
            self.assertEqual(journal.read_bytes(), complete)

    def test_partial_symlink_is_removed_instead_of_followed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            outside = base / "outside.txt"
            outside.write_bytes(b"keep\n")
            folder = base / "corpus"
            folder.mkdir()
            journal = folder / "corrections.jsonl"
            journal.write_bytes(b'{"ok":true}\n{"torn"')
            partial = journal.with_name(journal.name + ".partial")
            try:
                partial.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks are not available")
            self.assertTrue(repair_torn_jsonl(journal))
            self.assertEqual(outside.read_bytes(), b"keep\n")
            self.assertFalse(journal.is_symlink())
            self.assertEqual(journal.read_bytes(), b'{"ok":true}\n')
            self.assertFalse(partial.exists())
            partial.write_bytes(b"old")
            written = _write_temp(journal, b"new\n")
            self.assertFalse(written.is_symlink())
            self.assertEqual(written.read_bytes(), b"new\n")

            root = base / "root"
            blobs = root / "datasets" / "raw" / "blobs"
            blobs.mkdir(parents=True)
            planted = blobs / ("ab" * 32 + ".partial")
            planted.symlink_to(outside)
            recover(root)
            self.assertFalse(planted.exists())
            self.assertFalse((blobs / ("ab" * 32)).exists())
            self.assertEqual(outside.read_bytes(), b"keep\n")

    def test_journal_and_lock_symlinks_are_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            outside_dir = base / "outside"
            outside_dir.mkdir()
            dangling = outside_dir / "assignments.jsonl"
            existing = outside_dir / "manifest.jsonl"
            existing.write_bytes(b"keep\n")
            empty = outside_dir / "lock"
            empty.write_bytes(b"")
            root = base / "corpus"
            processed = root / "datasets" / "processed"
            processed.mkdir(parents=True)
            assignments = processed / "assignments.jsonl"
            manifest = processed / "manifest.jsonl"
            lock = processed / ".lock"
            try:
                assignments.symlink_to(dangling)
                manifest.symlink_to(existing)
                lock.symlink_to(empty)
            except OSError:
                self.skipTest("symlinks are not available")
            append_jsonl(assignments, {"doc_id": "sha256:" + "ab" * 32, "split": "train"})
            append_jsonl(manifest, {"doc_id": "sha256:" + "ab" * 32, "split": "train"})
            if os.name == "nt":
                with self.assertRaises(EngineError) as caught:
                    with corpus_lock(root):
                        pass
                self.assertEqual(caught.exception.reason, "lock_symlink")
            else:
                with corpus_lock(root):
                    pass
            self.assertFalse(dangling.exists())
            self.assertEqual(existing.read_bytes(), b"keep\n")
            self.assertEqual(empty.read_bytes(), b"")
            self.assertFalse(assignments.is_symlink())
            self.assertFalse(manifest.is_symlink())
            self.assertTrue(lock.is_symlink())
            self.assertEqual(read_jsonl(assignments)[0]["split"], "train")

    def test_dangling_partial_symlink_is_removed_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            folder = base / "corpus"
            folder.mkdir()
            target = folder / "document.json"
            partial = target.with_name(target.name + ".partial")
            missing = base / "missing" / "outside.txt"
            missing.parent.mkdir()
            try:
                partial.symlink_to(missing)
            except OSError:
                self.skipTest("symlinks are not available")
            opened_while_link: list[bool] = []
            real_open = os.open

            def spy(path, flags, mode=0o777, *args, **kwargs):
                if str(path).endswith(".partial"):
                    opened_while_link.append(Path(path).is_symlink())
                return real_open(path, flags, mode)

            with patch("data_engine.storage._nofollow_flag", return_value=0):
                with patch("data_engine.storage.os.open", side_effect=spy):
                    written = _write_temp(target, b"corpus\n")
            self.assertEqual(opened_while_link, [False])
            self.assertFalse(missing.exists())
            self.assertFalse(written.is_symlink())
            self.assertEqual(written.read_bytes(), b"corpus\n")

    def test_short_journal_write_is_finished_before_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            journal = Path(temporary) / "corrections.jsonl"
            real_write = os.write

            def one_byte(fd: int, data: bytes) -> int:
                return real_write(fd, data[:1])

            with patch("data_engine.storage.os.write", side_effect=one_byte):
                append_jsonl(journal, {"doc_id": "sha256:" + "ab" * 32, "split": "train"})
            self.assertEqual(read_jsonl(journal)[0]["split"], "train")
            self.assertTrue(journal.read_bytes().endswith(b"\n"))

    def test_symlink_lock_does_not_follow_and_stays_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            outside = base / "outside"
            outside.write_bytes(b"")
            root = base / "corpus"
            processed = root / "datasets" / "processed"
            processed.mkdir(parents=True)
            lock = processed / ".lock"
            try:
                lock.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks are not available")
            if os.name == "nt":
                with self.assertRaises(EngineError) as caught:
                    with corpus_lock(root, timeout_seconds=1):
                        pass
                self.assertEqual(caught.exception.reason, "lock_symlink")
                self.assertEqual(outside.read_bytes(), b"")
                self.assertTrue(lock.is_symlink())
                return
            ready = base / "ready"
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
                [sys.executable, "-c", script, str(root), str(ready), str(Path(__file__).resolve().parents[1])],
                cwd=Path(__file__).resolve().parents[1],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not ready.exists():
                    if process.poll() is not None:
                        self.fail(process.stderr.read())
                    time.sleep(0.05)
                self.assertTrue(ready.exists())
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    with corpus_lock(root, timeout_seconds=0.3):
                        pass
                self.assertLess(time.monotonic() - started, 2)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
            self.assertEqual(outside.read_bytes(), b"")
            self.assertTrue(lock.is_symlink())
            with corpus_lock(root, timeout_seconds=2):
                pass

    def test_windows_lock_refuses_a_symlink_without_following_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            outside = base / "outside"
            outside.write_bytes(b"")
            root = base / "corpus"
            processed = root / "datasets" / "processed"
            processed.mkdir(parents=True)
            lock = processed / ".lock"
            try:
                lock.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks are not available")
            with patch("data_engine.storage.os.name", "nt"):
                with self.assertRaises(EngineError) as caught:
                    with corpus_lock(root):
                        pass
            self.assertEqual(caught.exception.reason, "lock_symlink")
            self.assertEqual(outside.read_bytes(), b"")
            self.assertTrue(lock.is_symlink())

    def test_layout_directory_symlink_is_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            outside = base / "outside"
            outside.mkdir()
            secret = outside / "keep.partial"
            secret.write_bytes(b"secret")
            root = base / "corpus"
            root.mkdir()
            try:
                (root / "datasets").symlink_to(outside)
            except OSError:
                self.skipTest("symlinks are not available")
            with self.assertRaises(EngineError) as caught:
                recover(root)
            self.assertEqual(caught.exception.reason, "layout_symlink")
            self.assertEqual(secret.read_bytes(), b"secret")
            self.assertFalse((outside / ".lock").exists())

            nested = base / "nested"
            nested.mkdir()
            (nested / "datasets" / "raw").mkdir(parents=True)
            (nested / "datasets" / "elsewhere").symlink_to(outside)
            report = recover(nested)
            self.assertEqual(report.removed_partials, 0)
            self.assertEqual(secret.read_bytes(), b"secret")

            planted = base / "planted"
            target = base / "target"
            target.mkdir()
            raw = planted / "datasets" / "raw"
            raw.mkdir(parents=True)
            documents = planted / "datasets" / "processed"
            documents.mkdir(parents=True)
            digest = "ab" * 32
            try:
                (raw / "blobs").symlink_to(target)
                (documents / "documents").symlink_to(target)
            except OSError:
                self.skipTest("symlinks are not available")
            with self.assertRaises(EngineError) as caught:
                write_once_bytes(blob_path(planted, digest), b"nope", expected_hash=digest)
            self.assertEqual(caught.exception.reason, "layout_symlink")
            with self.assertRaises(EngineError) as caught:
                document_path(planted, "sha256:" + digest)
            self.assertEqual(caught.exception.reason, "layout_symlink")
            self.assertEqual(list(target.iterdir()), [])

    def test_windows_junction_does_not_redirect_a_layout_directory(self) -> None:
        import stat as stat_module
        from types import SimpleNamespace

        from data_engine.corpus import _stat_is_junction, layout_dir, walk_files
        from data_engine.storage import _mkdir

        reparse = getattr(stat_module, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        directory = getattr(stat_module, "FILE_ATTRIBUTE_DIRECTORY", 0x10)
        junction = SimpleNamespace(
            st_mode=stat_module.S_IFDIR,
            st_file_attributes=directory | reparse,
            st_reparse_tag=getattr(stat_module, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
        )
        ordinary = SimpleNamespace(
            st_mode=stat_module.S_IFDIR,
            st_file_attributes=directory,
            st_reparse_tag=0,
        )
        link = SimpleNamespace(st_mode=stat_module.S_IFLNK, st_file_attributes=reparse, st_reparse_tag=0)
        self.assertTrue(_stat_is_junction(junction))
        self.assertFalse(_stat_is_junction(ordinary))
        self.assertFalse(_stat_is_junction(link))

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            nested = base / "nested"
            elsewhere = nested / "datasets" / "elsewhere"
            elsewhere.mkdir(parents=True)
            secret = elsewhere / "keep.partial"
            secret.write_bytes(b"secret")

            def elsewhere_junction(path: Path) -> bool:
                return Path(path).name == "elsewhere"

            with patch("data_engine.corpus.is_junction", side_effect=elsewhere_junction):
                self.assertEqual(walk_files(nested / "datasets", ".partial"), [])
                report = recover(nested)
            self.assertEqual(report.removed_partials, 0)
            self.assertEqual(secret.read_bytes(), b"secret")

            planted = base / "planted"
            (planted / "datasets" / "raw").mkdir(parents=True)

            def blobs_junction(path: Path) -> bool:
                return Path(path).name == "blobs"

            with patch("data_engine.corpus.is_junction", side_effect=blobs_junction):
                with self.assertRaises(EngineError) as caught:
                    layout_dir(planted, "datasets", "raw", "blobs")
            self.assertEqual(caught.exception.reason, "layout_symlink")

            folder = base / "folder"
            folder.mkdir()
            with patch("data_engine.storage.is_junction", return_value=True):
                with self.assertRaises(EngineError) as caught:
                    _mkdir(folder)
            self.assertEqual(caught.exception.reason, "layout_symlink")
            self.assertTrue(folder.is_dir())


class CrashGapTests(CorpusCase):
    def test_each_gap_between_writes_is_finished_from_a_consistent_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(21), "gap-group")
            paths = corpus_paths(root)
            document = document_path(root, accepted.doc_id)
            blob = paths["blobs"] / accepted.raw_sha256
            original_document = document.read_bytes()
            original_blob = blob.read_bytes()
            commit_path = paths["commits"] / f"{accepted.doc_id.split(':', 1)[1]}.json"

            document.unlink()
            self._set_applied(commit_path, False)
            manifest_bytes = paths["manifest"].read_bytes()
            assignment_bytes = paths["assignments"].read_bytes()
            report = recover(root)
            self.assertEqual(report.skipped_conflicts, 0)
            self.assertEqual(document.read_bytes(), original_document)
            self.assertEqual(paths["manifest"].read_bytes(), manifest_bytes)
            self.assertEqual(paths["assignments"].read_bytes(), assignment_bytes)
            self.assertEqual(blob.read_bytes(), original_blob)

            paths["manifest"].write_bytes(b"")
            paths["assignments"].write_bytes(b"")
            self._set_applied(commit_path, False)
            report = recover(root)
            self.assertEqual(report.restored_assignments, 1)
            self.assertEqual(report.restored_manifest_rows, 1)
            self.assertEqual(report.skipped_conflicts, 0)
            self.assertEqual(document.read_bytes(), original_document)
            self.assertEqual(read_jsonl(paths["assignments"])[0]["split"], accepted.split)
            self.assertEqual(blob.read_bytes(), original_blob)

            assignment_after_manifest = paths["assignments"].read_bytes()
            paths["assignments"].write_bytes(b"")
            manifest_bytes = paths["manifest"].read_bytes()
            self._set_applied(commit_path, False)
            report = recover(root)
            self.assertEqual(report.restored_assignments, 1)
            self.assertEqual(report.restored_manifest_rows, 0)
            self.assertEqual(paths["manifest"].read_bytes(), manifest_bytes)
            self.assertEqual(document.read_bytes(), original_document)
            self.assertEqual(paths["assignments"].read_bytes(), assignment_after_manifest)
            self.assertEqual(blob.read_bytes(), original_blob)
            self.assertEqual(audit_corpus(root, load_config(root)), [])

    def _set_applied(self, commit_path: Path, applied: bool) -> None:
        payload = json.loads(commit_path.read_text(encoding="utf-8"))
        payload["applied"] = applied
        commit_path.write_text(json.dumps(payload), encoding="utf-8")

    def test_conflicting_records_are_not_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            config = load_config(root)
            accepted = self.ingest(root, "one", far_text(22), "conflict-group")
            paths = corpus_paths(root)
            document = document_path(root, accepted.doc_id)
            blob = paths["blobs"] / accepted.raw_sha256
            original_blob = blob.read_bytes()
            correct_metadata(
                root, accepted.doc_id, "source.title", "Corrected title", "keep this history", config
            )
            corrections = paths["corrections"].read_bytes()
            document_bytes = document.read_bytes()
            rows = read_jsonl(paths["assignments"])
            rows[0]["split"] = "validation" if rows[0]["split"] == "train" else "train"
            _rewrite(paths["assignments"], rows)
            conflicting_assignment = paths["assignments"].read_bytes()
            manifest_bytes = paths["manifest"].read_bytes()
            report = recover(root)
            self.assertGreaterEqual(report.skipped_conflicts, 1)
            self.assertEqual(report.restored_assignments, 0)
            self.assertEqual(paths["assignments"].read_bytes(), conflicting_assignment)
            self.assertEqual(paths["manifest"].read_bytes(), manifest_bytes)
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(paths["corrections"].read_bytes(), corrections)
            self.assertEqual(blob.read_bytes(), original_blob)
            self.assertIn("assignment_mismatch", _codes(audit_corpus(root, config)))

            _rewrite(paths["assignments"], read_jsonl(paths["assignments"]))
            # The conflicting split is still there. Restore the original split from the document
            # only in this test fixture, so the next case starts from one disagreement.
            stored = json.loads(document_bytes.decode("utf-8"))
            fixed = read_jsonl(paths["assignments"])
            fixed[0]["split"] = stored["split"]
            _rewrite(paths["assignments"], fixed)
            manifest_rows = read_jsonl(paths["manifest"])
            manifest_rows[0]["split"] = "validation" if manifest_rows[0]["split"] == "train" else "train"
            _rewrite(paths["manifest"], manifest_rows)
            conflicting_manifest = paths["manifest"].read_bytes()
            assignment_bytes = paths["assignments"].read_bytes()
            report = recover(root)
            self.assertGreaterEqual(report.skipped_conflicts, 1)
            self.assertEqual(paths["manifest"].read_bytes(), conflicting_manifest)
            self.assertEqual(paths["assignments"].read_bytes(), assignment_bytes)
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(paths["corrections"].read_bytes(), corrections)
            self.assertIn("manifest_mismatch", _codes(audit_corpus(root, config)))

    def test_inconsistent_commit_does_not_rebuild_a_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(23), "internal-group")
            paths = corpus_paths(root)
            document = document_path(root, accepted.doc_id)
            blob = paths["blobs"] / accepted.raw_sha256
            original_blob = blob.read_bytes()
            commit_path = paths["commits"] / f"{accepted.doc_id.split(':', 1)[1]}.json"
            payload = json.loads(commit_path.read_text(encoding="utf-8"))
            payload["applied"] = False
            payload["assignment"]["split"] = "validation" if payload["assignment"]["split"] == "train" else "train"
            commit_path.write_text(json.dumps(payload), encoding="utf-8")
            document.unlink()
            paths["assignments"].write_bytes(b"")
            paths["manifest"].write_bytes(b"")
            report = recover(root)
            self.assertGreaterEqual(report.skipped_conflicts, 1)
            self.assertFalse(document.exists())
            self.assertEqual(paths["assignments"].read_bytes(), b"")
            self.assertEqual(paths["manifest"].read_bytes(), b"")
            self.assertEqual(blob.read_bytes(), original_blob)
            findings = audit_corpus(root, load_config(root))
            self.assertIn("commit_conflict", _codes(findings))
            self.assertNotIn(far_text(23).split()[0], " ".join(item.detail for item in findings))

    def test_complete_document_that_disagrees_does_not_receive_new_journal_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(24), "edit-group")
            paths = corpus_paths(root)
            document = document_path(root, accepted.doc_id)
            payload = json.loads(document.read_text(encoding="utf-8"))
            payload["source"]["title"] = "Hand edited"
            edited = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
            document.write_bytes(edited)
            paths["assignments"].write_bytes(b"")
            paths["manifest"].write_bytes(b"")
            report = recover(root)
            self.assertGreaterEqual(report.skipped_conflicts, 1)
            self.assertEqual(report.restored_assignments, 0)
            self.assertEqual(report.restored_manifest_rows, 0)
            self.assertEqual(document.read_bytes(), edited)
            self.assertEqual(paths["assignments"].read_bytes(), b"")
            self.assertEqual(paths["manifest"].read_bytes(), b"")
            self.assertIn("commit_mismatch", _codes(audit_corpus(root, load_config(root))))


class PathContainmentTests(CorpusCase):
    def test_document_ids_are_lowercase_sha256_names(self) -> None:
        digest = doc_id_for("Teny")[len("sha256:") :]
        self.assertEqual(doc_id_filename("sha256:" + digest), digest)
        escape, _filename = _escape_id()
        for bad in (
            "sha256:" + digest.upper(),
            "sha256:" + digest[:-1] + "g",
            escape,
            "sha256:" + ("\\" * 64),
            "sha256:" + digest[:-1],
        ):
            with self.assertRaises(ValueError):
                doc_id_filename(bad)

    def test_hostile_commit_cannot_write_outside_the_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "corpus"
            root.mkdir()
            self.make_root(root)
            doc_id, filename = _escape_id()
            outside = base / f"{filename.split('/')[-1]}.json"
            outside.write_bytes(b"keep\n")
            secret = base / "secret"
            secret.mkdir()
            commits = corpus_paths(root)["commits"]
            commits.mkdir(parents=True)
            payload = {
                "applied": False,
                "assignment": {"cluster_key": doc_id, "doc_id": doc_id, "split": "train"},
                "document": {
                    "cluster_key": doc_id,
                    "doc_id": doc_id,
                    "domain": "typography",
                    "language": "en",
                    "raw_sha256": "../../../../secret",
                    "split": "train",
                    "text": "planted",
                },
                "manifest": {
                    "doc_id": doc_id,
                    "domain": "typography",
                    "language": "en",
                    "raw_sha256": "../../../../secret",
                    "split": "train",
                },
            }
            self.assertFalse(commit_is_consistent(payload))
            (commits / "planted.json").write_text(json.dumps(payload), encoding="utf-8")
            documents = corpus_paths(root)["documents"]
            documents.mkdir(parents=True)
            (documents / f"{'ab' * 32}.json").write_text(
                json.dumps(
                    {
                        "doc_id": "sha256:" + "ab" * 32,
                        "raw_sha256": "../../../../secret",
                        "text": "no",
                    }
                ),
                encoding="utf-8",
            )
            report = recover(root)
            findings = audit_corpus(root, load_config(root))
            self.assertGreaterEqual(report.skipped_conflicts, 1)
            self.assertEqual(outside.read_bytes(), b"keep\n")
            self.assertTrue(secret.is_dir())
            self.assertEqual([path.name for path in base.iterdir() if path.is_file()], [outside.name])
            self.assertIn("commit_conflict", _codes(findings))
            self.assertNotIn("planted", " ".join(item.detail for item in findings))
            joined = " ".join(f"{item.subject} {item.detail}" for item in findings)
            self.assertNotIn("../", joined)


def _escape_id() -> tuple[str, str]:
    """A 71-character id whose filename would leave datasets/processed/documents."""
    leaf = "escaped"
    relative = ("../" * 4) + leaf
    filename = relative + ("x" * (64 - len(relative)))
    if len(filename) != 64 or "/" not in filename:
        raise AssertionError("escape fixture is not 64 characters")
    return "sha256:" + filename, filename


class ExportAuditTests(CorpusCase):
    def test_torn_corrupt_missing_and_foreign_export_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            config = load_config(root)
            train, validation, validation_text = self._opposite_pair(root)
            export = corpus_paths(root)["train_export"]
            original = export.read_bytes()
            self.assertEqual(audit_corpus(root, config), [])

            with export.open("ab") as handle:
                handle.write(b'{"torn"')
            torn = audit_corpus(root, config)
            self.assertIn("torn_export", _codes(torn))
            self._assert_details_omit(torn, validation_text)
            export.write_bytes(original)

            with export.open("ab") as handle:
                handle.write(b"NOTJSON\n")
            corrupt = audit_corpus(root, config)
            self.assertIn("corrupt_export", _codes(corrupt))
            self._assert_details_omit(corrupt, validation_text)
            export.write_bytes(original)

            kept = [
                row
                for row in (json.loads(line) for line in original.decode("utf-8").splitlines())
                if row["doc_id"] != train.doc_id
            ]
            _rewrite(export, kept)
            missing = audit_corpus(root, config)
            self.assertIn("export_missing", _codes(missing))
            self.assertTrue(any(item.subject == train.doc_id and item.code == "export_missing" for item in missing))
            self.assertNotIn(validation.doc_id, export.read_text(encoding="utf-8"))
            export.write_bytes(original)

            rows = [json.loads(line) for line in original.decode("utf-8").splitlines()]
            for row in rows:
                if row["doc_id"] == train.doc_id:
                    row["text"] = "marker"
            _rewrite(export, rows)
            mismatched = audit_corpus(root, config)
            self.assertIn("export_mismatch", _codes(mismatched))
            self._assert_details_omit(mismatched, validation_text)
            export.write_bytes(original)

            with export.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "doc_id": "sha256:" + "ab" * 32,
                            "domain": "typography",
                            "language": "en",
                            "text": "marker",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            foreign = audit_corpus(root, config)
            self.assertIn("export_foreign", _codes(foreign))
            self.assertNotIn("validation_in_export", _codes(foreign))
            self._assert_details_omit(foreign, validation_text)

    def _opposite_pair(self, root: Path):
        first = self.ingest(root, "seed-1", far_text(1), "group-1")
        self.assertEqual(first.status, "accepted")
        for seed in range(2, 80):
            result = self.ingest(root, f"seed-{seed}", far_text(seed), f"group-{seed}")
            self.assertEqual(result.status, "accepted")
            if result.split != first.split:
                train = first if first.split == "train" else result
                validation = result if train is first else first
                validation_text = far_text(1) if validation.doc_id == first.doc_id else far_text(seed)
                return train, validation, validation_text
        self.fail("hash assignment did not produce both splits")

    def _assert_details_omit(self, findings, text: str) -> None:
        token = text.split()[0]
        for item in findings:
            self.assertNotIn(text, item.detail)
            self.assertNotIn(text, item.subject)
            self.assertNotIn(token, item.detail)
            self.assertNotIn(token, item.subject)


if __name__ == "__main__":
    unittest.main()
