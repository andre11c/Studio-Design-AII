"""Controlled refusals for the language foundation."""


class LanguageError(ValueError):
    """A refused language operation. detail is a code, not document text."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)
