"""Crash, recovery, concurrency, correction, and audit tests.

Fixtures here exercise the engine. They are not a training corpus and stay
inside a temporary directory.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from data_engine import __version__
from data_engine.audit import audit_corpus
from data_engine.config import load_config
from data_engine.correct import correct_metadata
from data_engine.corpus import corpus_paths, document_path
from data_engine.errors import EngineError
from data_engine.export import refresh_derived
from data_engine.ingest import ingest_file
from data_engine.recover import recover
from data_engine.storage import append_jsonl, canonical_json, corpus_lock, read_jsonl
from tests.test_data_engine import ROOT, CorpusCase, far_text


def _codes(findings) -> set[str]:
    return {item.code for item in findings}


def _rewrite(path: Path, rows: list[dict]) -> None:
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8")


class ReliabilityTests(CorpusCase):
    def test_version(self) -> None:
        self.assertEqual(__version__, "0.1.1")

    def test_recovery_restores_journals_without_rewriting_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            source, meta = self.write_pair(root, "one", far_text(1), "series")
            accepted = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(accepted.status, "accepted")
            paths = corpus_paths(root)
            blob = paths["blobs"] / accepted.raw_sha256
            document = document_path(root, accepted.doc_id)
            blob_bytes = blob.read_bytes()
            document_bytes = document.read_bytes()
            assignment_bytes = paths["assignments"].read_bytes()
            healthy = recover(root)
            self.assertEqual(healthy.restored_assignments, 0)
            self.assertEqual(healthy.finished_commits, 0)
            self.assertEqual(paths["assignments"].read_bytes(), assignment_bytes)
            self.assertEqual(blob.read_bytes(), blob_bytes)
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(audit_corpus(root, load_config(root)), [])

            paths["assignments"].write_bytes(b"")
            paths["manifest"].write_bytes(b"")
            restored = recover(root)
            self.assertEqual(restored.restored_assignments, 1)
            self.assertEqual(restored.restored_manifest_rows, 1)
            rows = read_jsonl(paths["assignments"])
            self.assertEqual(rows[0]["doc_id"], accepted.doc_id)
            self.assertEqual(rows[0]["split"], accepted.split)
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(blob.read_bytes(), blob_bytes)
            stable = paths["assignments"].read_bytes()
            second = recover(root)
            self.assertEqual(second.restored_assignments, 0)
            self.assertEqual(paths["assignments"].read_bytes(), stable)
            self.assertEqual(audit_corpus(root, load_config(root)), [])

            again = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(blob.read_bytes(), blob_bytes)
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(len(read_jsonl(paths["assignments"])), 1)

    def test_torn_journal_is_truncated_and_ingest_continues(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(1), "series")
            manifest = corpus_paths(root)["manifest"]
            kept = manifest.read_bytes()
            with manifest.open("ab") as handle:
                handle.write(b'{"torn"')
            torn = audit_corpus(root, load_config(root))
            self.assertIn("torn_journal", _codes(torn))
            report = recover(root)
            self.assertGreaterEqual(report.truncated_journals, 1)
            self.assertEqual(manifest.read_bytes(), kept)
            self.assertNotIn("torn_journal", _codes(audit_corpus(root, load_config(root))))
            follow = self.ingest(root, "two", far_text(2), "series-two")
            self.assertEqual(follow.status, "accepted")
            self.assertTrue(document_path(root, accepted.doc_id).exists())

    def test_middle_of_journal_damage_is_reported_and_not_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            self.ingest(root, "one", far_text(1), "series")
            manifest = corpus_paths(root)["manifest"]
            damaged = manifest.read_bytes() + b"NOTJSON\n"
            manifest.write_bytes(damaged)
            self.assertIn("corrupt_journal", _codes(audit_corpus(root, load_config(root))))
            with self.assertRaises(EngineError) as raised:
                recover(root)
            self.assertEqual(raised.exception.reason, "corrupt_journal")
            self.assertEqual(manifest.read_bytes(), damaged)
            self.assertIn("corrupt_journal", _codes(audit_corpus(root, load_config(root))))

    def test_incomplete_blob_is_repaired_from_the_source_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            source, meta = self.write_pair(root, "one", far_text(3), "blob-group")
            accepted = ingest_file(root, source, meta, load_config(root))
            blob = corpus_paths(root)["blobs"] / accepted.raw_sha256
            original = blob.read_bytes()
            document = document_path(root, accepted.doc_id).read_bytes()
            sidecar = (corpus_paths(root)["sidecars"] / f"{accepted.raw_sha256}.json").read_bytes()
            blob.write_bytes(b"short")
            self.assertIn("corrupt_blob", _codes(audit_corpus(root, load_config(root))))
            recover(root)
            self.assertEqual(blob.read_bytes(), b"short")
            again = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(blob.read_bytes(), original)
            self.assertEqual(document_path(root, accepted.doc_id).read_bytes(), document)
            self.assertEqual((corpus_paths(root)["sidecars"] / f"{accepted.raw_sha256}.json").read_bytes(), sidecar)
            self.assertNotIn("corrupt_blob", _codes(audit_corpus(root, load_config(root))))

    def test_blob_partial_and_document_partial(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(4), "partial-group")
            paths = corpus_paths(root)
            blob = paths["blobs"] / accepted.raw_sha256
            original = blob.read_bytes()
            document = document_path(root, accepted.doc_id)
            document_bytes = document.read_bytes()
            blob.write_bytes(b"short")
            partial = blob.with_name(blob.name + ".partial")
            partial.write_bytes(original)
            garbage = paths["documents"] / "notes.json.partial"
            garbage.write_bytes(b"not-json")
            report = recover(root)
            self.assertGreaterEqual(report.repaired_blobs, 1)
            self.assertGreaterEqual(report.removed_partials, 1)
            self.assertEqual(blob.read_bytes(), original)
            self.assertFalse(partial.exists())
            self.assertFalse(garbage.exists())
            self.assertEqual(document.read_bytes(), document_bytes)
            self.assertEqual(audit_corpus(root, load_config(root)), [])

    def test_unapplied_commit_materializes_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(5), "commit-group")
            document = document_path(root, accepted.doc_id)
            original = document.read_bytes()
            filename = accepted.doc_id.split(":", 1)[1]
            commit_path = corpus_paths(root)["commits"] / f"{filename}.json"
            payload = json.loads(commit_path.read_text(encoding="utf-8"))
            self.assertIs(payload["applied"], True)
            document.unlink()
            corpus_paths(root)["assignments"].write_bytes(b"")
            corpus_paths(root)["manifest"].write_bytes(b"")
            payload["applied"] = False
            commit_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIn("unapplied_commit", _codes(audit_corpus(root, load_config(root))))
            report = recover(root)
            self.assertEqual(report.finished_commits, 1)
            self.assertEqual(document.read_bytes(), original)
            rows = read_jsonl(corpus_paths(root)["assignments"])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["split"], accepted.split)
            self.assertIs(json.loads(commit_path.read_text(encoding="utf-8"))["applied"], True)
            again = recover(root)
            self.assertEqual(again.restored_assignments, 0)
            self.assertEqual(len(read_jsonl(corpus_paths(root)["assignments"])), 1)
            self.assertEqual(document.read_bytes(), original)
            self.assertEqual(audit_corpus(root, load_config(root)), [])

    def test_damaged_document_text_is_restored_from_the_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(6), "damage-group")
            document = document_path(root, accepted.doc_id)
            original = document.read_bytes()
            payload = json.loads(original.decode("utf-8"))
            payload["text"] = payload["text"] + " tail"
            document.write_bytes(canonical_json(payload))
            self.assertIn("doc_id_mismatch", _codes(audit_corpus(root, load_config(root))))
            recover(root)
            self.assertEqual(document.read_bytes(), original)
            self.assertNotIn("doc_id_mismatch", _codes(audit_corpus(root, load_config(root))))

    def test_complete_document_disagreement_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            accepted = self.ingest(root, "one", far_text(7), "edit-group")
            document = document_path(root, accepted.doc_id)
            payload = json.loads(document.read_text(encoding="utf-8"))
            payload["source"]["title"] = "Hand edited"
            edited = canonical_json(payload)
            document.write_bytes(edited)
            self.assertIn("commit_mismatch", _codes(audit_corpus(root, load_config(root))))
            recover(root)
            self.assertEqual(document.read_bytes(), edited)
            self.assertEqual(json.loads(edited.decode("utf-8"))["source"]["title"], "Hand edited")

    def test_metadata_correction_keeps_history_and_validation_out_of_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            config = load_config(root)
            train, validation, validation_text = self._opposite_pair(root)
            train_document = document_path(root, train.doc_id)
            validation_document = document_path(root, validation.doc_id)
            train_bytes = train_document.read_bytes()
            validation_bytes = validation_document.read_bytes()
            first = correct_metadata(
                root, validation.doc_id, "source.title", "Corrected title", "the title was incomplete", config
            )
            self.assertEqual(first["old_value"], "Fixture")
            self.assertEqual(first["new_value"], "Corrected title")
            second = correct_metadata(
                root, validation.doc_id, "source.title", "Second title", "a later correction", config
            )
            self.assertEqual(second["old_value"], "Corrected title")
            domain = correct_metadata(
                root, train.doc_id, "domain", "color_science", "domain was recorded in the wrong class", config
            )
            self.assertEqual(domain["old_value"], "typography")
            attested = correct_metadata(
                root,
                train.doc_id,
                "license.distribution_attested",
                "true",
                "record the attestation flag",
                config,
            )
            self.assertIs(attested["new_value"], True)
            self.assertEqual(train_document.read_bytes(), train_bytes)
            self.assertEqual(validation_document.read_bytes(), validation_bytes)
            stored_train = json.loads(train_bytes.decode("utf-8"))
            self.assertEqual(stored_train["domain"], "typography")
            self.assertIs(stored_train["license"]["distribution_attested"], False)
            rows = read_jsonl(corpus_paths(root)["corrections"])
            self.assertEqual(len(rows), 4)
            self.assertEqual([row["reason"] for row in rows[:2]], ["the title was incomplete", "a later correction"])
            export = corpus_paths(root)["train_export"].read_text(encoding="utf-8")
            self.assertNotIn(validation.doc_id, export)
            self.assertNotIn(validation_text, export)
            exported = [json.loads(line) for line in export.splitlines()]
            train_row = next(row for row in exported if row["doc_id"] == train.doc_id)
            self.assertEqual(train_row["domain"], "color_science")
            self.assertEqual(audit_corpus(root, config), [])

            count = len(rows)
            with self.assertRaises(EngineError) as forbidden:
                correct_metadata(root, train.doc_id, "split", "validation", "do not move the split", config)
            self.assertEqual(forbidden.exception.reason, "correction_forbidden")
            with self.assertRaises(EngineError) as license_error:
                correct_metadata(root, train.doc_id, "license.spdx", "MIT", "this is not software", config)
            self.assertEqual(license_error.exception.reason, "correction_rejected")
            with self.assertRaises(EngineError) as bridge:
                correct_metadata(
                    root,
                    train.doc_id,
                    "source.group",
                    json.loads(validation_bytes.decode("utf-8"))["source"]["group"],
                    "do not join the other split",
                    config,
                )
            self.assertEqual(bridge.exception.detail, "split_conflict")
            with self.assertRaises(EngineError) as unchanged:
                correct_metadata(root, validation.doc_id, "source.title", "Second title", "same title", config)
            self.assertEqual(unchanged.exception.reason, "correction_unchanged")
            self.assertEqual(len(read_jsonl(corpus_paths(root)["corrections"])), count)
            self.assertEqual(train_document.read_bytes(), train_bytes)
            self.assertEqual(validation_document.read_bytes(), validation_bytes)
            export = corpus_paths(root)["train_export"].read_text(encoding="utf-8")
            self.assertNotIn(validation_text, export)

    def test_audit_finds_conflicts_and_export_rebuild_removes_the_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            config = load_config(root)
            train, validation, validation_text = self._opposite_pair(root)
            self.assertEqual(audit_corpus(root, config), [])
            assignments = corpus_paths(root)["assignments"]
            saved_assignments = assignments.read_bytes()
            assignments.write_bytes(b"")
            missing = audit_corpus(root, config)
            self.assertIn("missing_assignment", _codes(missing))
            self._assert_details_omit(missing, validation_text)
            recover(root)
            self.assertEqual(audit_corpus(root, config), [])
            self.assertNotEqual(assignments.read_bytes(), b"")

            rows = read_jsonl(assignments)
            flipped = dict(rows[0])
            flipped["split"] = "validation" if flipped["split"] == "train" else "train"
            _rewrite(assignments, [flipped, *rows[1:]])
            mismatched = audit_corpus(root, config)
            self.assertIn("assignment_mismatch", _codes(mismatched))
            recover(root)
            self.assertIn("assignment_mismatch", _codes(audit_corpus(root, config)))
            assignments.write_bytes(saved_assignments)

            manifest = corpus_paths(root)["manifest"]
            manifest_rows = read_jsonl(manifest)
            changed = dict(manifest_rows[0])
            changed["split"] = "validation" if changed["split"] == "train" else "train"
            _rewrite(manifest, [changed, *manifest_rows[1:]])
            self.assertIn("manifest_mismatch", _codes(audit_corpus(root, config)))
            recover(root)
            self.assertIn("manifest_mismatch", _codes(audit_corpus(root, config)))
            _rewrite(manifest, manifest_rows)

            duplicate = dict(rows[0])
            append_jsonl(assignments, duplicate)
            self.assertIn("duplicate_assignment", _codes(audit_corpus(root, config)))
            recover(root)
            self.assertIn("duplicate_assignment", _codes(audit_corpus(root, config)))
            _rewrite(assignments, rows)

            extra = dict(rows[0])
            extra["doc_id"] = "sha256:" + "ab" * 32
            append_jsonl(assignments, extra)
            self.assertIn("extra_assignment", _codes(audit_corpus(root, config)))
            _rewrite(assignments, rows)

            planted_group = json.loads(document_path(root, validation.doc_id).read_text(encoding="utf-8"))["source"]["group"]
            append_jsonl(
                corpus_paths(root)["corrections"],
                {
                    "corrected_at": "2026-12-02T00:00:00+00:00",
                    "doc_id": train.doc_id,
                    "field": "source.group",
                    "new_value": planted_group,
                    "old_value": "group-1",
                    "reason": "planted",
                },
            )
            conflict = audit_corpus(root, config)
            self.assertIn("split_cluster_conflict", _codes(conflict))
            self._assert_details_omit(conflict, validation_text)
            corpus_paths(root)["corrections"].unlink()

            append_jsonl(
                corpus_paths(root)["corrections"],
                {
                    "corrected_at": "2026-12-02T00:00:00+00:00",
                    "doc_id": train.doc_id,
                    "field": "text",
                    "new_value": "planted",
                    "old_value": "",
                    "reason": "planted",
                },
            )
            self.assertIn("correction_forbidden_field", _codes(audit_corpus(root, config)))
            append_jsonl(
                corpus_paths(root)["corrections"],
                {
                    "corrected_at": "2026-12-02T00:00:00+00:00",
                    "doc_id": "sha256:" + "cd" * 32,
                    "field": "source.title",
                    "new_value": "Missing",
                    "old_value": "",
                    "reason": "planted",
                },
            )
            self.assertIn("correction_unknown_document", _codes(audit_corpus(root, config)))
            corpus_paths(root)["corrections"].unlink()

            export = corpus_paths(root)["train_export"]
            with export.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "doc_id": validation.doc_id,
                            "domain": "typography",
                            "language": "en",
                            "text": "marker",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            leaked = audit_corpus(root, config)
            self.assertIn("validation_in_export", _codes(leaked))
            self._assert_details_omit(leaked, validation_text)
            refresh_derived(root, config)
            self.assertEqual(audit_corpus(root, config), [])
            rebuilt = export.read_text(encoding="utf-8")
            self.assertNotIn(validation.doc_id, rebuilt)
            self.assertNotIn(validation_text, rebuilt)

            documents = corpus_paths(root)["documents"]
            (documents / "broken.json").write_text("{", encoding="utf-8")
            self.assertIn("unreadable_document", _codes(audit_corpus(root, config)))
            with self.assertRaises(EngineError) as raised:
                self.ingest(root, "three", far_text(80), "after-broken")
            self.assertEqual(raised.exception.reason, "unreadable_document")

    def test_missing_blob_is_reported_until_the_source_is_imported_again(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            source, meta = self.write_pair(root, "one", far_text(8), "missing-blob")
            accepted = ingest_file(root, source, meta, load_config(root))
            blob = corpus_paths(root)["blobs"] / accepted.raw_sha256
            original = blob.read_bytes()
            blob.unlink()
            self.assertIn("missing_blob", _codes(audit_corpus(root, load_config(root))))
            recover(root)
            self.assertFalse(blob.exists())
            again = ingest_file(root, source, meta, load_config(root))
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(blob.read_bytes(), original)

    def test_two_processes_ingest_without_losing_a_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            left_source, left_meta = self.write_pair(root, "left", far_text(11), "left-group")
            right_source, right_meta = self.write_pair(root, "right", far_text(12), "right-group")
            commands = [
                self._ingest_command(root, left_source, left_meta),
                self._ingest_command(root, right_source, right_meta),
            ]
            processes = [
                subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for command in commands
            ]
            outputs = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=60)
                outputs.append((process.returncode, stdout, stderr))
            for returncode, stdout, stderr in outputs:
                self.assertEqual(returncode, 0, stderr)
                self.assertIn("accepted", stdout)
            documents = list(corpus_paths(root)["documents"].glob("*.json"))
            self.assertEqual(len(documents), 2)
            assignments = read_jsonl(corpus_paths(root)["assignments"])
            self.assertEqual(len(assignments), 2)
            self.assertEqual(
                {item["doc_id"] for item in assignments},
                {json.loads(path.read_text(encoding="utf-8"))["doc_id"] for path in documents},
            )
            self.assertTrue((root / "datasets" / "processed" / ".lock").exists())
            self.assertEqual(audit_corpus(root, load_config(root)), [])

    def test_killed_lock_holder_does_not_block_the_next_process(self) -> None:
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
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if ready.exists():
                        break
                    if process.poll() is not None:
                        self.fail(process.stderr.read())
                    time.sleep(0.05)
                else:
                    self.fail("child did not acquire the lock")
                os.kill(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            finally:
                if process.poll() is None:
                    os.kill(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
            started = time.monotonic()
            with corpus_lock(root, timeout_seconds=2):
                waited = time.monotonic() - started
            self.assertLess(waited, 2)
            self.assertTrue((root / "datasets" / "processed" / ".lock").exists())
            accepted = self.ingest(root, "after-kill", far_text(13), "after-kill")
            self.assertEqual(accepted.status, "accepted")

    def test_command_line_recover_audit_and_correct(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_root(Path(temporary))
            source, meta = self.write_pair(root, "one", far_text(9), "cli-group")
            ingested = subprocess.run(self._ingest_command(root, source, meta), cwd=ROOT, check=False, capture_output=True, text=True)
            self.assertEqual(ingested.returncode, 0, ingested.stderr)
            parts = ingested.stdout.split()
            doc_id = parts[2]
            split = parts[3]
            audited = subprocess.run(
                [sys.executable, "-m", "data_engine", "--root", str(root), "audit"],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(audited.returncode, 0, audited.stderr)
            self.assertEqual(audited.stdout, "")
            recovered = subprocess.run(
                [sys.executable, "-m", "data_engine", "--root", str(root), "recover"],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            self.assertIn("assignments=0", recovered.stdout)
            corrected = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data_engine",
                    "--root",
                    str(root),
                    "correct",
                    "--doc-id",
                    doc_id,
                    "--field",
                    "domain",
                    "--value",
                    "editorial",
                    "--reason",
                    "domain was recorded in the wrong class",
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(corrected.returncode, 0, corrected.stderr)
            stored = json.loads(document_path(root, doc_id).read_text(encoding="utf-8"))
            self.assertEqual(stored["domain"], "typography")
            exported = subprocess.run(
                [sys.executable, "-m", "data_engine", "--root", str(root), "export"],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(exported.returncode, 0, exported.stderr)
            export_text = corpus_paths(root)["train_export"].read_text(encoding="utf-8")
            if split == "validation":
                self.assertNotIn(doc_id, export_text)
                self.assertNotIn(far_text(9), export_text)
            else:
                self.assertIn("editorial", export_text)
                self.assertIn(doc_id, export_text)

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

    def _assert_details_omit(self, findings, text: str) -> None:
        token = text.split()[0]
        for item in findings:
            self.assertNotIn(text, item.detail)
            self.assertNotIn(text, item.subject)
            self.assertNotIn(token, item.detail)
            self.assertNotIn(token, item.subject)


if __name__ == "__main__":
    unittest.main()
