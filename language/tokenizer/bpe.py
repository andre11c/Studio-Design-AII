"""Character-pair BPE for Teny.

The vocabulary is learned from the texts passed in. Special tokens are reserved
and are not produced by merges. Decoding concatenates tokens, so a text made of
known characters round-trips. This is not a trained language model.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from data_engine.clean import normalize_text
from data_engine.storage import write_json_atomic
from language.errors import LanguageError

TOKENIZER_VERSION = "bpe-1"
SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")


@dataclass(frozen=True)
class Tokenizer:
    version: str
    vocab: dict[str, int]
    merges: tuple[tuple[str, str], ...]
    trained_on: tuple[str, ...]
    sha256: str

    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.vocab["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.vocab["<eos>"]

    def encode(self, text: str, *, add_special: bool = False) -> list[int]:
        normalized = normalize_text(text)
        if not normalized:
            raise LanguageError("empty_document")
        symbols = tuple(normalized)
        for left, right in self.merges:
            symbols = _merge(symbols, left, right, left + right)
        ids = [self.vocab.get(symbol, self.unk_id) for symbol in symbols]
        if add_special:
            return [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        inverse = {index: token for token, index in self.vocab.items()}
        parts = []
        for index in ids:
            token = inverse.get(index)
            if token is None:
                raise LanguageError("token_unknown")
            if skip_special and token in SPECIALS:
                continue
            parts.append(token)
        return "".join(parts)

    def save(self, path: Path) -> None:
        write_json_atomic(path, _payload(self))


def train_bpe(texts: list[str], vocab_size: int, *, trained_on: list[str] | None = None) -> Tokenizer:
    """Learn merges from these texts only. Validation text must not be included."""
    if not isinstance(texts, list) or not texts:
        raise LanguageError("corpus_insufficient")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < len(SPECIALS) + 1:
        raise LanguageError("vocab_invalid")
    normalized = []
    hashes = []
    for text in texts:
        if not isinstance(text, str):
            raise LanguageError("format_invalid", "text")
        cleaned = normalize_text(text)
        if not cleaned:
            raise LanguageError("empty_document")
        normalized.append(cleaned)
        hashes.append(hashlib.sha256(cleaned.encode("utf-8")).hexdigest())
    sequences = [tuple(text) for text in normalized]
    characters = sorted({character for sequence in sequences for character in sequence})
    merges: list[tuple[str, str]] = []
    target = vocab_size - len(SPECIALS) - len(characters)
    while len(merges) < max(target, 0):
        counts = _pair_counts(sequences)
        if not counts:
            break
        pair = max(counts, key=lambda item: (counts[item], item[0], item[1]))
        if counts[pair] < 2:
            break
        sequences = [_merge(sequence, pair[0], pair[1], pair[0] + pair[1]) for sequence in sequences]
        merges.append(pair)
    vocab = {token: index for index, token in enumerate(SPECIALS)}
    next_id = len(SPECIALS)
    for character in characters:
        vocab[character] = next_id
        next_id += 1
    for left, right in merges:
        token = left + right
        if token not in vocab:
            vocab[token] = next_id
            next_id += 1
    recorded = tuple(trained_on) if trained_on is not None else tuple(hashes)
    digest = _hash(TOKENIZER_VERSION, vocab, merges, recorded)
    return Tokenizer(TOKENIZER_VERSION, vocab, tuple(merges), recorded, digest)


def load_tokenizer(path: Path) -> Tokenizer:
    """Load a saved vocabulary and reject a file whose hash does not match."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LanguageError("tokenizer_corrupt") from exc
    if not isinstance(payload, dict) or payload.get("version") != TOKENIZER_VERSION:
        raise LanguageError("tokenizer_version")
    vocab = payload.get("vocab")
    merges = payload.get("merges")
    trained_on = payload.get("trained_on")
    digest = payload.get("sha256")
    if not isinstance(vocab, dict) or not isinstance(merges, list) or not isinstance(trained_on, list):
        raise LanguageError("tokenizer_corrupt")
    if not isinstance(digest, str):
        raise LanguageError("tokenizer_corrupt")
    pair_list = []
    for item in merges:
        if not isinstance(item, list) or len(item) != 2 or not all(isinstance(part, str) for part in item):
            raise LanguageError("tokenizer_corrupt")
        pair_list.append((item[0], item[1]))
    clean_vocab = {}
    for token, index in vocab.items():
        if not isinstance(token, str) or isinstance(index, bool) or not isinstance(index, int):
            raise LanguageError("tokenizer_corrupt")
        clean_vocab[token] = index
    for token in SPECIALS:
        if token not in clean_vocab:
            raise LanguageError("tokenizer_corrupt")
    recorded = tuple(item for item in trained_on if isinstance(item, str))
    if len(recorded) != len(trained_on):
        raise LanguageError("tokenizer_corrupt")
    expected = _hash(TOKENIZER_VERSION, clean_vocab, pair_list, recorded)
    if expected != digest:
        raise LanguageError("tokenizer_corrupt")
    return Tokenizer(TOKENIZER_VERSION, clean_vocab, tuple(pair_list), recorded, digest)


def _pair_counts(sequences: list[tuple[str, ...]]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for sequence in sequences:
        for index in range(len(sequence) - 1):
            pair = (sequence[index], sequence[index + 1])
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(sequence: tuple[str, ...], left: str, right: str, token: str) -> tuple[str, ...]:
    merged = []
    index = 0
    while index < len(sequence):
        if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
            merged.append(token)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return tuple(merged)


def _hash(version: str, vocab: dict[str, int], merges: list[tuple[str, str]], trained_on: tuple[str, ...]) -> str:
    body = {
        "merges": [list(pair) for pair in merges],
        "trained_on": list(trained_on),
        "version": version,
        "vocab": vocab,
    }
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _payload(tokenizer: Tokenizer) -> dict:
    return {
        "merges": [list(pair) for pair in tokenizer.merges],
        "sha256": tokenizer.sha256,
        "trained_on": list(tokenizer.trained_on),
        "version": tokenizer.version,
        "vocab": tokenizer.vocab,
    }
