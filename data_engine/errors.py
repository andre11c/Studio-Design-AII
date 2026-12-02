"""Errors that keep a file out of the corpus or stop a local operation."""


class EngineError(Exception):
    """A controlled refusal. detail must not contain document text."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)


class FileConflict(EngineError):
    """An existing immutable file differs from the bytes just offered."""

    def __init__(self, name: str):
        super().__init__("file_conflict", name)
