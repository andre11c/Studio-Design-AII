"""Controlled failures for orchestration. Component tracebacks stay in the log."""


class CoreError(Exception):
    """A refused or failed step. The reason is a short code, not an exception text."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)
