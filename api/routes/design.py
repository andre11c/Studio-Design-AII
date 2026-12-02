"""HTTP routes for contrast checks and color harmonies."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from starlette.requests import Request

from api.reports import contrast_html, contrast_json
from api.services.design import (
    list_contrasts,
    list_palettes,
    open_contrast,
    open_palette,
    remove_contrast,
    remove_palette,
    run_color,
    run_contrast,
    save_color,
)
from tools.color import ColorError
from tools.color.store import PaletteStoreError
from tools.contrast import ContrastError
from tools.contrast.store import CheckStoreError

MAX_JSON_BYTES = 4096
router = APIRouter()
logger = logging.getLogger("teny")

_MESSAGES = {
    "alpha_not_supported": "Цвет с альфа-каналом не поддерживается.",
    "body_empty": "Тело запроса пустое.",
    "body_too_large": "Запрос слишком большой.",
    "check_id_invalid": "Идентификатор проверки не распознан.",
    "confirmation_required": "Удаление нужно подтвердить.",
    "export_invalid": "Отчёт можно скачать в JSON или HTML.",
    "color_invalid": "Цвет не распознан.",
    "component_invalid": "Компонент цвета указан неверно.",
    "field_invalid": "Проверьте заполненные поля.",
    "harmony_invalid": "Такая гармония не поддерживается.",
    "hex_invalid": "Введите цвет в виде HEX: #RGB или #RRGGBB.",
    "journal_corrupt": "Журнал записей повреждён.",
    "journal_duplicate": "В журнале есть повторяющаяся запись.",
    "json_invalid": "Тело запроса не является JSON-объектом.",
    "record_corrupt": "Запись повреждена и не открывается.",
    "record_mismatch": "Запись не совпадает с пересчётом и не открывается.",
    "palette_id_invalid": "Идентификатор палитры не распознан.",
    "palette_missing": "Палитра не найдена.",
    "record_missing": "Проверка не найдена.",
    "rgb_invalid": "Компонент RGB должен быть целым числом от 0 до 255.",
    "store_failed": "Проверку не удалось записать.",
    "text_size_conflict": "Укажите либо вид текста, либо кегль в пунктах.",
    "text_size_invalid": "Размер текста указан неверно.",
}
_FIELDS = {
    "background": "Фон",
    "bold": "Насыщенность",
    "foreground": "Текст",
    "hex": "Цвет",
    "point_size": "Кегль",
    "text_size": "Вид текста",
}


def checks_root(request: Request) -> Path:
    """Directory that holds storage/checks. Tests can point this at a temp root."""
    root = getattr(request.app.state, "checks_root", None)
    if isinstance(root, Path):
        return root
    return Path(__file__).resolve().parents[2]


@router.post("/api/contrast")
async def create_contrast(request: Request):
    payload = await read_json_object(request)
    try:
        return run_contrast(checks_root(request), payload)
    except ContrastError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, exc.detail)) from exc
    except CheckStoreError as exc:
        logger.warning("contrast store failed reason=%s", exc.reason)
        raise api_error(500, "store_failed", _MESSAGES["store_failed"]) from exc


@router.get("/api/contrast")
async def contrast_history(request: Request):
    return list_contrasts(checks_root(request))


@router.get("/api/contrast/{check_id}")
async def contrast_detail(check_id: str, request: Request):
    try:
        return open_contrast(checks_root(request), check_id)
    except CheckStoreError as exc:
        raise stored_error(exc) from exc


@router.get("/api/contrast/{check_id}/export")
async def export_contrast(
    check_id: str,
    request: Request,
    report_format: str = Query(default="json", alias="format"),
):
    if report_format not in {"json", "html"}:
        raise api_error(400, "export_invalid", _MESSAGES["export_invalid"])
    try:
        payload = open_contrast(checks_root(request), check_id)
    except CheckStoreError as exc:
        raise stored_error(exc) from exc
    if report_format == "html":
        body = contrast_html(payload)
        media = "text/html; charset=utf-8"
        filename = f"{payload['check_id']}.html"
    else:
        body = contrast_json(payload)
        media = "application/json; charset=utf-8"
        filename = f"{payload['check_id']}.json"
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/api/contrast/{check_id}")
async def delete_saved_contrast(check_id: str, request: Request):
    payload = await read_json_object(request)
    try:
        return remove_contrast(checks_root(request), check_id, payload)
    except ContrastError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, exc.detail)) from exc
    except CheckStoreError as exc:
        raise stored_error(exc) from exc


@router.get("/api/palettes")
async def palette_history(request: Request):
    return list_palettes(checks_root(request))


@router.post("/api/palettes")
async def create_palette(request: Request):
    payload = await read_json_object(request)
    try:
        return save_color(checks_root(request), payload)
    except ColorError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, "")) from exc
    except ContrastError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, exc.detail)) from exc
    except PaletteStoreError as exc:
        status = 400 if exc.reason in {"hex_invalid", "alpha_not_supported", "color_invalid"} else 500
        code = exc.reason if status == 400 else "store_failed"
        logger.warning("palette store failed reason=%s", exc.reason)
        raise api_error(status, code, _message(code, "")) from exc


@router.get("/api/palettes/{palette_id}")
async def palette_detail(palette_id: str, request: Request):
    try:
        return open_palette(checks_root(request), palette_id)
    except PaletteStoreError as exc:
        raise stored_error(exc, missing="palette_missing") from exc


@router.delete("/api/palettes/{palette_id}")
async def delete_saved_palette(palette_id: str, request: Request):
    payload = await read_json_object(request)
    try:
        return remove_palette(checks_root(request), palette_id, payload)
    except ContrastError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, exc.detail)) from exc
    except PaletteStoreError as exc:
        raise stored_error(exc, missing="palette_missing") from exc


@router.post("/api/color")
async def create_color(request: Request):
    payload = await read_json_object(request)
    try:
        return run_color(payload)
    except ColorError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, "")) from exc
    except ContrastError as exc:
        raise api_error(400, exc.reason, _message(exc.reason, exc.detail)) from exc


async def read_json_object(request: Request) -> dict:
    """Read a small JSON object. Large or empty bodies are refused."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError as exc:
            raise api_error(400, "json_invalid", _MESSAGES["json_invalid"]) from exc
        if size > MAX_JSON_BYTES:
            raise api_error(413, "body_too_large", _MESSAGES["body_too_large"])
    content_type = request.headers.get("content-type", "")
    media = content_type.split(";")[0].strip().casefold()
    if media and media != "application/json":
        raise api_error(415, "json_invalid", _MESSAGES["json_invalid"])
    raw = await request.body()
    if len(raw) > MAX_JSON_BYTES:
        raise api_error(413, "body_too_large", _MESSAGES["body_too_large"])
    if not raw.strip():
        raise api_error(400, "body_empty", _MESSAGES["body_empty"])
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise api_error(400, "json_invalid", _MESSAGES["json_invalid"]) from exc
    if not isinstance(payload, dict):
        raise api_error(400, "json_invalid", _MESSAGES["json_invalid"])
    return payload


def stored_error(exc: CheckStoreError | PaletteStoreError, missing: str = "record_missing") -> HTTPException:
    """Map a storage failure to a status. The response does not include a path."""
    if exc.reason == "record_missing":
        return api_error(404, missing, _MESSAGES[missing])
    if exc.reason in {"check_id_invalid", "palette_id_invalid"}:
        return api_error(400, exc.reason, _message(exc.reason, ""))
    return api_error(409, exc.reason, _message(exc.reason, ""))


def api_error(status: int, code: str, message: str) -> HTTPException:
    """Stable error body. The message is a fixed sentence, not a traceback."""
    return HTTPException(status_code=status, detail={"error": code, "message": message})


def _message(reason: str, detail: str) -> str:
    if reason == "field_invalid" and detail in _FIELDS:
        return f"Поле «{_FIELDS[detail]}» заполнено неверно."
    return _MESSAGES.get(reason, _MESSAGES["field_invalid"])
