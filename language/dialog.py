"""Turn a short dialog into a prompt. This is not memory and not instruction tuning.

The caller passes the messages. Nothing here reads or writes the training corpus.
"""

from __future__ import annotations

from language.errors import LanguageError

MAX_MESSAGES = 20
MAX_MESSAGE_CHARS = 4000
MAX_CONTEXT_CHARS = 480


def prepare_context(messages: object) -> dict:
    """Keep the newest turns that fit the Nano context budget."""
    if not isinstance(messages, list) or not messages:
        raise LanguageError("messages_invalid")
    if len(messages) > MAX_MESSAGES:
        raise LanguageError("history_too_long")
    cleaned = [_message(item) for item in messages]
    if cleaned[-1]["role"] != "user":
        raise LanguageError("message_invalid")
    original = len(cleaned)
    while len(cleaned) > 1 and _length(cleaned) > MAX_CONTEXT_CHARS:
        cleaned.pop(0)
    if _length(cleaned) > MAX_CONTEXT_CHARS:
        tail = cleaned[-1]["content"][-MAX_CONTEXT_CHARS:]
        cleaned[-1] = {"role": "user", "content": tail}
    lines = []
    for item in cleaned:
        speaker = "User" if item["role"] == "user" else "Teny"
        lines.append(f"{speaker}: {item['content']}")
    return {
        "messages": cleaned,
        "prompt": "\n".join(lines),
        "truncated": len(cleaned) != original or _length(cleaned) < _length([_message(item) for item in messages]),
    }


def _message(item: object) -> dict[str, str]:
    if not isinstance(item, dict):
        raise LanguageError("messages_invalid")
    role = item.get("role")
    content = item.get("content")
    if role not in {"user", "assistant"}:
        raise LanguageError("role_invalid")
    if not isinstance(content, str):
        raise LanguageError("message_invalid")
    text = content.strip()
    if not text:
        raise LanguageError("message_empty")
    if len(text) > MAX_MESSAGE_CHARS:
        raise LanguageError("message_too_long")
    return {"role": role, "content": text}


def _length(messages: list[dict[str, str]]) -> int:
    return sum(len(item["content"]) for item in messages)
