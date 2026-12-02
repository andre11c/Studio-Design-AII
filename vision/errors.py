"""Refusals from image decoding and image storage."""


class VisionError(ValueError):
    """A controlled image refusal. detail is a code, not a filesystem path."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)
