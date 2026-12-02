"""Input errors for color conversion.

Conversions are arithmetic. A refused value is not replaced with a nearby color.
"""


class ColorError(ValueError):
    """A color component or harmony name cannot be used."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)
