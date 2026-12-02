"""Derived Train export and corpus statistics.

The tokenizer export is rebuildable. Validation text is not written there.
bpe_tokens stays null until Teny has its own tokenizer.
"""

from __future__ import annotations

from pathlib import Path

from data_engine.clean import sha256_text
from data_engine.config import EngineConfig
from data_engine.corpus import corpus_paths
from data_engine.correct import effective_documents
from data_engine.errors import EngineError
from data_engine.storage import read_jsonl, write_json_atomic, write_jsonl_atomic


def refresh_derived(root: Path, config: EngineConfig) -> dict:
    """Rewrite the train export and the statistics report from stored documents."""
    documents = effective_documents(root)
    _assert_assignments_match(root, documents)
    export_train(root, documents)
    report = build_stats(root, documents, config)
    write_json_atomic(corpus_paths(root)["stats"], report)
    return report


def export_train(root: Path, documents: list[dict] | None = None) -> Path:
    """Write tokenizer/train.jsonl containing only split=train."""
    documents = effective_documents(root) if documents is None else documents
    validation_ids = {item["doc_id"] for item in documents if item["split"] == "validation"}
    validation_hashes = {sha256_text(item["text"]) for item in documents if item["split"] == "validation"}
    rows = []
    for item in documents:
        if item["split"] != "train":
            continue
        if item["doc_id"] in validation_ids or sha256_text(item["text"]) in validation_hashes:
            raise EngineError("validation_leak", item["doc_id"])
        rows.append(
            {
                "doc_id": item["doc_id"],
                "domain": item["domain"],
                "language": item["language"],
                "text": item["text"],
            }
        )
    rows.sort(key=lambda row: row["doc_id"])
    path = corpus_paths(root)["train_export"]
    write_jsonl_atomic(path, rows)
    return path


def build_stats(root: Path, documents: list[dict], config: EngineConfig) -> dict:
    """Count documents, characters, words, and pretokens. BPE counts stay null."""
    paths = corpus_paths(root)
    splits = ("train", "validation")
    documents_by_split = {name: 0 for name in splits}
    chars = {name: 0 for name in splits}
    word_counts = {name: 0 for name in splits}
    pretokens = {name: 0 for name in splits}
    by_domain: dict[str, dict[str, int]] = {}
    by_language: dict[str, dict[str, int]] = {}
    for item in documents:
        split = item["split"]
        if split not in documents_by_split:
            raise EngineError("split_invalid", split)
        documents_by_split[split] += 1
        chars[split] += int(item["char_count"])
        word_counts[split] += int(item["word_count"])
        pretokens[split] += int(item["pretoken_count"])
        by_domain.setdefault(item["domain"], {"train": 0, "validation": 0})
        by_domain[item["domain"]][split] += 1
        by_language.setdefault(item["language"], {"train": 0, "validation": 0})
        by_language[item["language"]][split] += 1
    return {
        "bpe_tokens": None,
        "by_domain": by_domain,
        "by_language": by_language,
        "chars": chars,
        "documents": {
            "duplicates": len(read_jsonl(paths["duplicates"])),
            "quarantine": len(read_jsonl(paths["quarantine"])),
            "train": documents_by_split["train"],
            "validation": documents_by_split["validation"],
        },
        "pipeline_version": config.pipeline_version,
        "pretokens": {"method": "unicode_words_v1", **pretokens},
        "words": word_counts,
    }


def _assert_assignments_match(root: Path, documents: list[dict]) -> None:
    assignments = read_jsonl(corpus_paths(root)["assignments"])
    by_id = {row["doc_id"]: row["split"] for row in assignments}
    for item in documents:
        recorded = by_id.get(item["doc_id"])
        if recorded != item["split"]:
            raise EngineError("assignment_mismatch", item["doc_id"])
