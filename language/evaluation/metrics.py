"""Loss, perplexity, and a plain reading of whether loss fell.

These figures describe one run. They do not certify a language model.
"""

from __future__ import annotations

import math

from language.errors import LanguageError


def perplexity(mean_loss: float) -> float:
    """exp(mean cross-entropy). The loss is in nats."""
    if isinstance(mean_loss, bool) or not isinstance(mean_loss, (int, float)):
        raise LanguageError("loss_invalid")
    if mean_loss != mean_loss or mean_loss < 0 or mean_loss > 100:
        raise LanguageError("loss_invalid")
    return math.exp(float(mean_loss))


def convergence(losses: list[float]) -> dict:
    """Compare the first and last recorded training loss. Two points are required."""
    if not isinstance(losses, list) or len(losses) < 2:
        return {"compared": False, "decreased": False, "first": None, "last": None}
    first = float(losses[0])
    last = float(losses[-1])
    return {"compared": True, "decreased": last < first, "first": first, "last": last}
