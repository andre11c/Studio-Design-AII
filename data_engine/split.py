"""Frozen Train/Validation assignment.

A cluster is one split. Near-duplicates in the same language and documents
that share a source group are one cluster, including the transitive closure.
An existing assignment is never rewritten.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from data_engine.config import EngineConfig
from data_engine.simhash import hamming_distance


@dataclass
class Member:
    """One document, already stored or waiting to be stored."""

    doc_id: str
    language: str
    fingerprint: int
    groups: tuple[str, ...]
    split: str | None
    is_new: bool


@dataclass(frozen=True)
class Decision:
    """Split chosen for a new document, or a conflict that keeps it out."""

    doc_id: str
    split: str | None
    cluster_key: str
    reason: str
    conflict: bool


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def assignment_for_key(cluster_key: str, config: EngineConfig) -> str:
    """Map a new cluster key to train or validation. The salt is part of the hash."""
    digest = hashlib.sha256(f"{config.split_salt}\n{cluster_key}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    if value % config.validation_modulus < config.validation_threshold:
        return "validation"
    return "train"


def decide(members: list[Member], config: EngineConfig) -> dict[str, Decision]:
    """Assign every new member. Existing members contribute their frozen split."""
    clusters = _clusters(members, config)
    decisions: dict[str, Decision] = {}
    for group in clusters:
        frozen = {member.split for member in group if member.split is not None}
        cluster_key = min(member.doc_id for member in group)
        if len(frozen) > 1:
            for member in group:
                if member.is_new:
                    decisions[member.doc_id] = Decision(
                        member.doc_id, None, cluster_key, "split_conflict", True
                    )
            continue
        if len(frozen) == 1:
            split = next(iter(frozen))
            reason = "inherit"
        else:
            split = assignment_for_key(cluster_key, config)
            reason = "hash"
        for member in group:
            if member.is_new:
                decisions[member.doc_id] = Decision(
                    member.doc_id, split, cluster_key, reason, False
                )
    return decisions


def _clusters(members: list[Member], config: EngineConfig) -> list[list[Member]]:
    union = _UnionFind()
    for member in members:
        union.add(member.doc_id)
        for group in member.groups:
            union.union(member.doc_id, f"group:{group}")
    by_language: dict[str, list[Member]] = {}
    for member in members:
        by_language.setdefault(member.language, []).append(member)
    threshold = config.simhash_hamming_threshold
    for language_members in by_language.values():
        for left_index, left in enumerate(language_members):
            for right in language_members[left_index + 1 :]:
                if hamming_distance(left.fingerprint, right.fingerprint) <= threshold:
                    union.union(left.doc_id, right.doc_id)
    grouped: dict[str, list[Member]] = {}
    for member in members:
        grouped.setdefault(union.find(member.doc_id), []).append(member)
    return list(grouped.values())


def member_clusters(members: list[Member], config: EngineConfig) -> list[list[Member]]:
    """Public view of the same clusters used for split assignment."""
    return _clusters(members, config)
