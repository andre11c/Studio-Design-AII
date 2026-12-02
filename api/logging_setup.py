"""File logging for the local Teny process."""

from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(root: Path) -> logging.Logger:
    """Append operational messages to logs/teny.log. Document text is not written."""
    path = (root / "logs" / "teny.log").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("teny")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    already = any(
        isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == path
        for handler in logger.handlers
    )
    if not already:
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger
