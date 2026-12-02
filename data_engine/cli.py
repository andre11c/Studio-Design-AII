"""Command line for local ingest, export, recovery, correction, and audit."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from data_engine.audit import audit_corpus
from data_engine.config import load_config
from data_engine.correct import correct_metadata
from data_engine.errors import EngineError
from data_engine.export import refresh_derived
from data_engine.ingest import ingest_file
from data_engine.recover import recover, recover_unlocked
from data_engine.storage import corpus_lock


def main(argv: list[str] | None = None) -> int:
    """Run one local command. Network access is not used."""
    parser = argparse.ArgumentParser(prog="data_engine")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("--input", type=Path, required=True)
    ingest.add_argument("--sidecar", type=Path, required=True)
    commands.add_parser("export")
    commands.add_parser("stats")
    commands.add_parser("recover")
    commands.add_parser("audit")
    correct = commands.add_parser("correct")
    correct.add_argument("--doc-id", required=True)
    correct.add_argument("--field", required=True)
    correct.add_argument("--value", required=True)
    correct.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = load_config(root)
    logger = _logger(root)
    try:
        if args.command == "ingest":
            result = ingest_file(root, args.input, args.sidecar, config, logger)
            print(f"{result.status} {result.reason} {result.doc_id} {result.split}")
            return 0 if result.status in {"accepted", "duplicate"} else 2
        if args.command == "recover":
            report = recover(root)
            print(
                "assignments={restored_assignments} manifest={restored_manifest_rows} "
                "commits={finished_commits} journals={truncated_journals} "
                "partials={removed_partials} blobs={repaired_blobs} "
                "skipped={skipped_conflicts}".format(**report.__dict__)
            )
            return 0
        if args.command == "audit":
            findings = audit_corpus(root, config)
            for item in findings:
                print(f"{item.code} {item.subject} {item.detail}".rstrip())
            return 0 if not findings else 3
        if args.command == "correct":
            correct_metadata(root, args.doc_id, args.field, args.value, args.reason, config)
            print(f"corrected {args.doc_id} {args.field}")
            return 0
        with corpus_lock(root):
            recover_unlocked(root)
            report = refresh_derived(root, config)
    except EngineError as exc:
        print(exc.reason if not exc.detail else f"{exc.reason} {exc.detail}", file=sys.stderr)
        return 2
    print(
        "train={train} validation={validation} quarantine={quarantine} bpe_tokens=null".format(
            **report["documents"]
        )
    )
    return 0


def _logger(root: Path) -> logging.Logger:
    path = root / "logs" / "data_engine.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"teny.data_engine.{root}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    already_logging = any(
        isinstance(handler, logging.FileHandler) and handler.baseFilename == str(path)
        for handler in logger.handlers
    )
    if not already_logging:
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


if __name__ == "__main__":
    raise SystemExit(main())
