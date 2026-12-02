"""Chat status and one generation call. This module does not import PyTorch."""

from __future__ import annotations

import concurrent.futures
import logging
import re
from pathlib import Path

from language.errors import LanguageError

NOT_TRAINED_MESSAGE = (
    "Языковая модель Teny пока находится в разработке. "
    "Обученные веса ещё не созданы. "
    "Чат подготовлен, но генерация ответов пока недоступна."
)
MAX_CHAT_BYTES = 65536
GENERATION_TIMEOUT_SECONDS = 30

MESSAGES = {
    "body_empty": "Тело запроса пустое.",
    "body_too_large": "Запрос слишком большой.",
    "conversation_invalid": "Идентификатор диалога указан неверно.",
    "generation_failed": "Генерация не выполнена.",
    "generation_timeout": "Генерация не успела завершиться.",
    "history_too_long": "История диалога слишком длинная.",
    "json_invalid": "Тело запроса не является JSON-объектом.",
    "message_empty": "Сообщение пустое.",
    "message_invalid": "Последнее сообщение должно быть текстом пользователя.",
    "message_too_long": "Сообщение длиннее допустимого.",
    "messages_invalid": "Нужен список сообщений.",
    "model_error": "Состояние языковой модели прочитать не удалось.",
    "model_loading": "Обучение ещё выполняется. Генерация ответов пока недоступна.",
    "model_not_trained": NOT_TRAINED_MESSAGE,
    "role_invalid": "У сообщения должна быть роль user или assistant.",
}
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
logger = logging.getLogger("teny")


def status_for(checkpoint: Path | None) -> dict:
    """Read the language status. A missing path does not load a checkpoint."""
    from core.orchestrator import model_status

    reported = model_status(checkpoint)
    state = reported["state"]
    return {
        "architecture": "decoder-only-transformer",
        "generation_available": reported["generation_available"],
        "message": MESSAGES.get(state, MESSAGES["model_error"]),
        "state": state,
    }


def chat_for(payload: dict, checkpoint: Path | None, *, timeout: float = GENERATION_TIMEOUT_SECONDS) -> tuple[int, dict]:
    """Validate the dialog and generate only when the checkpoint is trained."""
    from core.orchestrator import answer_chat

    conversation_id = _conversation_id(payload.get("conversation_id", None))
    messages = payload.get("messages")
    try:
        result = _wait(lambda: answer_chat(messages, checkpoint), timeout)
    except LanguageError as exc:
        return _failure(exc.reason)
    except TimeoutError:
        logger.info("operation=teny_chat state=generation_timeout")
        return _failure("generation_timeout")
    except MemoryError:
        logger.info("operation=teny_chat state=generation_failed")
        return _failure("generation_failed")
    except Exception as exc:
        logger.info("operation=teny_chat state=generation_failed error=%s", type(exc).__name__)
        return _failure("generation_failed")
    if not result["generation_available"] or not isinstance(result.get("reply"), str):
        logger.info("operation=teny_chat state=%s", result["state"])
        return _failure(result["state"])
    body = {
        "generation_available": True,
        "reply": result["reply"],
        "state": "model_ready",
    }
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    logger.info("operation=teny_chat state=model_ready")
    return 200, body


def _conversation_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise LanguageError("conversation_invalid")
    return value


def _failure(reason: str) -> tuple[int, dict]:
    code = reason if reason in MESSAGES else "model_error"
    status = 400
    if code in {"model_not_trained", "model_loading"}:
        status = 409
    elif code == "generation_timeout":
        status = 504
    elif code in {"model_error", "generation_failed"}:
        status = 503
    return status, {"error": code, "message": MESSAGES[code]}


def _wait(function, timeout: float):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(function)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError("generation_timeout") from exc


def model_message(reason: str) -> str:
    return MESSAGES.get(reason, MESSAGES["model_error"])
