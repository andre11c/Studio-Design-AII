"""Locations and startup checks for the local Teny process.

User records and logs stay outside the install directory and outside the
temporary directory. Development keeps them in the repository root.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

DATA_DIR_NAME = Path("Project Studio Design") / "Teny"


def application_root() -> Path:
    """Directory that contains configs/ and web/."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def resolve_data_root(app_root: Path, *, frozen: bool | None = None, environ: dict[str, str] | None = None) -> Path:
    """Where storage/ and logs/ are written."""
    env = os.environ if environ is None else environ
    override = env.get("TENY_DATA_ROOT", "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError("TENY_DATA_ROOT must be an absolute path")
        return path.resolve()
    packaged = getattr(sys, "frozen", False) if frozen is None else frozen
    if packaged:
        local = env.get("LOCALAPPDATA", "").strip()
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return (base / DATA_DIR_NAME).resolve()
    return app_root.resolve()


def prepare_data_root(root: Path) -> None:
    """Create the data and log folders. Existing files are left untouched."""
    for relative in (
        "logs",
        "storage/checks/records",
        "storage/palettes/records",
        "storage/images/originals",
        "storage/images/analyses",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)


def port_available(host: str, port: int) -> bool:
    """True when this process can bind the address. The socket is closed again."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError:
        return False
    return True
