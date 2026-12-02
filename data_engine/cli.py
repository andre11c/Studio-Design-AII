"""Command line for local ingest, export, and statistics."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from data_engine.config import load_config
from data_engine.errors import EngineError
from data_engine.export import refresh_derived
from data_engine.ingest import ingest_file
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
    commands.add_parser("report")
    holdout = commands.add_parser("holdout")
    holdout_commands = holdout.add_subparsers(dest="holdout_command", required=True)
    holdout_add = holdout_commands.add_parser("add")
    holdout_add.add_argument("--doc-id", required=True)
    holdout_commands.add_parser("list")
    topics = commands.add_parser("topics")
    topic_commands = topics.add_subparsers(dest="topics_command", required=True)
    topic_commands.add_parser("list")
    topic_confirm = topic_commands.add_parser("confirm")
    topic_confirm.add_argument("--doc-id", required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        config = load_config(root)
        logger = _logger(root)
        if args.command == "ingest":
            result = ingest_file(root, args.input, args.sidecar, config, logger)
            print(f"{result.status} {result.reason} {result.doc_id} {result.split}")
            return 0 if result.status in {"accepted", "duplicate"} else 2
        if args.command == "report":
            from language.admin import report_text
            from language.errors import LanguageError

            try:
                print(report_text(root), end="")
            except LanguageError as exc:
                detail = f" {exc.detail}" if exc.detail else ""
                print(f"error {exc.reason}{detail}", file=sys.stderr)
                return 2
            return 0
        if args.command in {"holdout", "topics"}:
            return _admin(root, args)
        with corpus_lock(root):
            report = refresh_derived(root, config, logger)
        print(
            "train={train} validation={validation} quarantine={quarantine} bpe_tokens=null".format(
                **report["documents"]
            )
        )
        return 0
    except EngineError as exc:
        detail = f" {exc.detail}" if exc.detail else ""
        print(f"error {exc.reason}{detail}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error file_not_found {exc.filename or 'path'}", file=sys.stderr)
        return 2
    except TimeoutError as exc:
        print(f"error lock_timeout {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error config_invalid {exc}", file=sys.stderr)
        return 2


def _admin(root: Path, args: argparse.Namespace) -> int:
    """Topic list, topic confirmation, and the test holdout. No ingest."""
    from language.admin import add_holdout, confirm_topic, list_holdout, list_topics
    from language.errors import LanguageError

    try:
        if args.command == "topics" and args.topics_command == "list":
            catalog = list_topics()
            print("general " + " ".join(catalog["general"]))
            print("design " + " ".join(catalog["design"]))
            return 0
        if args.command == "holdout" and args.holdout_command == "list":
            for doc_id in list_holdout(root):
                print(doc_id)
            return 0
        with corpus_lock(root):
            if args.command == "holdout":
                result = add_holdout(root, args.doc_id)
                print(f"{result['status']} {result['doc_id']} {result['stored_split']}")
            else:
                result = confirm_topic(root, args.doc_id)
                print(f"{result['status']} {result['doc_id']} {result['domain']}")
        return 0
    except LanguageError as exc:
        detail = f" {exc.detail}" if exc.detail else ""
        print(f"error {exc.reason}{detail}", file=sys.stderr)
        return 2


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
