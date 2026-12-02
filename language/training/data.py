"""In-memory batches for next-token training. Tensors are created by the loop."""

from __future__ import annotations

from language.errors import LanguageError


def sequences_for(tokenizer, texts: list[str]) -> list[list[int]]:
    """Encode texts with the boundary tokens. Empty results are refused."""
    rows = []
    for text in texts:
        encoded = tokenizer.encode(text, add_special=True)
        if len(encoded) < 2:
            raise LanguageError("empty_document")
        rows.append(encoded)
    if not rows:
        raise LanguageError("corpus_insufficient")
    return rows


def batches(rows: list[list[int]], batch_size: int, pad_id: int, steps: int) -> list[list[list[int]]]:
    """Repeat the rows until `steps` padded batches have been produced."""
    if not rows or isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise LanguageError("corpus_insufficient")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise LanguageError("steps_invalid")
    groups = [rows[index : index + batch_size] for index in range(0, len(rows), batch_size)]
    produced = []
    while len(produced) < steps:
        produced.append(_pad(groups[len(produced) % len(groups)], pad_id))
    return produced


def _pad(group: list[list[int]], pad_id: int) -> list[list[int]]:
    width = max(len(row) for row in group)
    return [row + [pad_id] * (width - len(row)) for row in group]
