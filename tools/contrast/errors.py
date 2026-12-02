"""Input errors for the contrast calculation.

The calculation is WCAG arithmetic. These errors are refused inputs, not model outputs.
"""


class ContrastError(ValueError):
    """A color or text-size input cannot be calculated."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)
