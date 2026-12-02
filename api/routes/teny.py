"""HTTP routes for Teny Chat. Importing this module does not load PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from starlette.requests import Request

from api.services.teny import MAX_CHAT_BYTES, chat_for, model_message, status_for
from language.errors import LanguageError

router = APIRouter()


@router.get("/api/teny/status")
async def teny_status(request: Request):
    return status_for(_checkpoint(request))


@router.post("/api/teny/chat")
async def teny_chat(request: Request):
    payload = await _read_json(request)
    try:
        status, body = chat_for(payload, _checkpoint(request))
    except LanguageError as exc:
        raise _error(400 if exc.reason not in {"model_error"} else 503, exc.reason) from exc
    if status != 200:
        raise _error(status, body["error"])
    return body


def _checkpoint(request: Request) -> Path | None:
    override = getattr(request.app.state, "teny_checkpoint", None)
    if isinstance(override, Path):
        return override
    from api.config import load_app_config
    from api.runtime import application_root

    config = load_app_config(application_root())
    if not config.model_enabled or not config.checkpoint:
        return None
    return Path(config.checkpoint)


async def _read_json(request: Request) -> dict:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError as exc:
            raise _error(400, "json_invalid") from exc
        if size > MAX_CHAT_BYTES:
            raise _error(413, "body_too_large")
    raw = await request.body()
    if len(raw) > MAX_CHAT_BYTES:
        raise _error(413, "body_too_large")
    if not raw.strip():
        raise _error(400, "body_empty")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _error(400, "json_invalid") from exc
    if not isinstance(payload, dict):
        raise _error(400, "json_invalid")
    return payload


def _error(status: int, code: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": code, "message": model_message(code)})
