"""Start the local Teny web application."""

import os
import sys

import uvicorn

from api.config import load_app_config
from api.runtime import application_root, port_available


def selected_port(config_port: int) -> int:
    """The configured port, unless TENY_PORT names another local port."""
    raw = os.environ.get("TENY_PORT", "").strip()
    if not raw:
        return config_port
    if not raw.isdigit() or not 1 <= int(raw) <= 65535:
        print("TENY_PORT должен быть портом от 1 до 65535.", file=sys.stderr)
        raise SystemExit(1)
    return int(raw)


def main() -> None:
    """Bind the local port and serve until the console is closed."""
    config = load_app_config(application_root())
    port = selected_port(config.port)
    if not port_available(config.host, port):
        print(
            f"Порт {port} уже занят. Закройте другой экземпляр Teny и запустите снова.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if getattr(sys, "frozen", False):
        from api.main import app

        uvicorn.run(app, host=config.host, port=port, reload=False, log_level="info")
        return
    # Reload is opt-in. On Windows the reloader broadcasts Ctrl+C to the console.
    reload = os.environ.get("TENY_RELOAD", "").strip() == "1"
    uvicorn.run(
        "api.main:app",
        host=config.host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    main()
