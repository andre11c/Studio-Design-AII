"""Command line for local ingest, export, and statistics."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from data_engine.config import load_config
from data_engine.export import refresh_derived
from data_engine.ingest import ingest_file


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
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = load_config(root)
    logger = _logger(root)
    if args.command == "ingest":
        result = ingest_file(root, args.input, args.sidecar, config, logger)
        print(f"{result.status} {result.reason} {result.doc_id} {result.split}")
        return 0 if result.status in {"accepted", "duplicate"} else 2
    report = refresh_derived(root, config)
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
