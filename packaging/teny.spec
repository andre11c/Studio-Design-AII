# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the local Teny 0.1.0 executable.

Build from the repository root with Python 3.12:
py -3.12 -m PyInstaller packaging/teny.spec --noconfirm --distpath dist --workpath build/pyinstaller
"""

import os

from PyInstaller.utils.hooks import collect_submodules

# Paths in a spec are relative to the spec file, which lives in packaging/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(SPEC)))

hidden = []
for package in ("uvicorn", "fastapi", "starlette", "anyio", "pydantic"):
    hidden.extend(collect_submodules(package))

a = Analysis(
    [os.path.join(ROOT, "run_web.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[
        (os.path.join(ROOT, "web", "templates"), "web/templates"),
        (os.path.join(ROOT, "web", "static"), "web/static"),
        (os.path.join(ROOT, "configs", "app.yaml"), "configs"),
    ],
    hiddenimports=hidden
    + [
        "api.main",
        "api.routes.design",
        "api.services.design",
        "api.reports",
        "api.runtime",
        "api.config",
        "api.logging_setup",
        "tools.contrast.store",
        "tools.color.store",
        "data_engine.storage",
        "jinja2",
        "multipart",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "PIL", "numpy", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Teny",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Teny",
)
