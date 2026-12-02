"""64-bit SimHash over word shingles.

The bit width and the Hamming threshold come from configuration. The default
shipped with Teny is 64 bits and distance 3.
"""

from __future__ import annotations

import hashlib

from data_engine.clean import words


def simhash(text: str, bits: int = 64, shingle_size: int = 5) -> int:
    """Hash a text to an integer of the requested width."""
    if not 1 <= bits <= 64:
        raise ValueError("bits must be from 1 to 64")
    tokens = words(text)
    if not tokens:
        return 0
    if len(tokens) < shingle_size:
        shingles = [" ".join(tokens)]
    else:
        shingles = [
            " ".join(tokens[index : index + shingle_size])
            for index in range(len(tokens) - shingle_size + 1)
        ]
    vector = [0] * bits
    for shingle in shingles:
        digest = hashlib.sha256(shingle.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big")
        for bit in range(bits):
            if value & (1 << bit):
                vector[bit] += 1
            else:
                vector[bit] -= 1
    fingerprint = 0
    for bit, weight in enumerate(vector):
        if weight > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(left: int, right: int) -> int:
    """Count differing bits."""
    return (left ^ right).bit_count()


def is_near_duplicate(left: int, right: int, threshold: int) -> bool:
    """True when two fingerprints are within the configured distance."""
    return hamming_distance(left, right) <= threshold
