"""Read a corpus the Data Engine has already prepared.

This module does not ingest files, rewrite stored splits, or copy images into
the training set. The engine assigns only train and validation. A document
already marked test is held out. An optional holdout manifest can move named
documents into the language test view without editing those files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from data_engine.clean import normalize_text, sha256_text
from data_engine.schema import topic_family
from language.errors import LanguageError

HOLDOUT_NAME = "test_holdout.jsonl"
SMALL_CORPUS_STATEMENT = (
    "Meeting the document and character minimum does not guarantee a useful language model."
)

SPLITS = ("train", "validation", "test")
MIN_TRAIN_DOCUMENTS = 1000
MIN_TRAIN_CHARACTERS = 1_000_000


@dataclass(frozen=True)
class PreparedDocument:
    doc_id: str
    text: str
    text_hash: str
    split: str
    language: str
    source: dict
    license: dict
    domain: str = ""


@dataclass(frozen=True)
class PreparedCorpus:
    documents: tuple[PreparedDocument, ...]
    rejected: tuple[dict, ...]
    statistics: dict

    def texts(self, split: str) -> list[str]:
        if split not in SPLITS:
            raise LanguageError("split_invalid", split)
        return [item.text for item in self.documents if item.split == split]

    @property
    def sufficient_for_training(self) -> bool:
        return bool(self.statistics["sufficient_for_training"])


def load_prepared_corpus(root: Path) -> PreparedCorpus:
    """Load datasets/processed/documents without writing anything back."""
    from data_engine.corpus import load_documents

    corpus = accept_documents(load_documents(root))
    manifest = holdout_path(root)
    near = _near_settings(root)
    if not manifest.is_file():
        return _withhold_overlapping(corpus, near)
    return apply_test_holdout(corpus, read_holdout_ids(manifest), near=near)


def holdout_path(root: Path) -> Path:
    """Language-side test list. Data Engine does not write this file."""
    return root / "datasets" / "processed" / "splits" / HOLDOUT_NAME


def read_holdout_ids(path: Path) -> set[str]:
    """Read explicit document ids. An empty file selects nothing."""
    selected = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LanguageError("holdout_invalid") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("doc_id"), str) or not payload["doc_id"]:
            raise LanguageError("holdout_invalid")
        selected.add(payload["doc_id"])
    return selected


def apply_test_holdout(
    corpus: PreparedCorpus,
    doc_ids: set[str],
    *,
    near: tuple[int, int, int] = (64, 5, 3),
) -> PreparedCorpus:
    """Move named documents to test in this view. Stored files are not edited."""
    if not isinstance(doc_ids, set):
        raise LanguageError("holdout_invalid")
    known = {item.doc_id for item in corpus.documents}
    rejected = list(corpus.rejected)
    for doc_id in sorted(doc_ids):
        if doc_id not in known:
            rejected.append({"doc_id": doc_id, "reason": "holdout_unknown"})
    moved = []
    changed = False
    for item in corpus.documents:
        if item.doc_id in doc_ids and item.split != "test":
            moved.append(
                PreparedDocument(
                    item.doc_id,
                    item.text,
                    item.text_hash,
                    "test",
                    item.language,
                    item.source,
                    item.license,
                    item.domain,
                )
            )
            changed = True
        else:
            moved.append(item)
    seen: dict[str, str] = {}
    for item in moved:
        previous = seen.get(item.text_hash)
        if previous is not None and previous != item.split:
            raise LanguageError("split_leak", item.split)
        seen.setdefault(item.text_hash, item.split)
    statistics = _statistics(moved, rejected, "holdout" if changed else "stored")
    return _withhold_overlapping(PreparedCorpus(tuple(moved), tuple(rejected), statistics), near)


def texts_for_optimizer(corpus: PreparedCorpus, documents: list[dict]) -> tuple[list[str], list[str]]:
    """Train and validation texts that may reach BPE and the Transformer batches.

    Test text is omitted. A document whose normalized text matches a test
    document is refused. Eligibility is a second gate: SPDX alone is not enough.
    """
    from data_engine.provenance import training_eligible
    from data_engine.simhash import is_near_duplicate, simhash

    eligible = {
        item.get("doc_id")
        for item in documents
        if isinstance(item, dict) and training_eligible(item)
    }
    test_items = [item for item in corpus.documents if item.split == "test"]
    test_hashes = {item.text_hash for item in test_items}
    selected = {"train": [], "validation": []}
    for item in corpus.documents:
        if item.split not in selected or item.doc_id not in eligible:
            continue
        if item.text_hash in test_hashes:
            raise LanguageError("split_leak", item.split)
        selected[item.split].append(item.text)
    test_prints = [simhash(item.text, 64, 5) for item in test_items]
    for split, texts in selected.items():
        for text in texts:
            fingerprint = simhash(text, 64, 5)
            if any(is_near_duplicate(fingerprint, other, 3) for other in test_prints):
                raise LanguageError("near_duplicate_cross_split", split)
    return selected["train"], selected["validation"]


def integrity_problems(root: Path, corpus: PreparedCorpus, documents: list[dict]) -> list[str]:
    """Integrity failures. An empty corpus has none."""
    from data_engine.provenance import eligibility_gaps

    problems = []
    reasons = {item.get("reason") for item in corpus.rejected}
    if "near_duplicate_cross_split" in reasons:
        problems.append("near_duplicate_cross_split")
    if "group_holdout" in reasons:
        problems.append("group_holdout")
    if any(eligibility_gaps(item) for item in documents):
        problems.append("attribution_or_provenance")
    test_hashes = {item.text_hash for item in corpus.documents if item.split == "test"}
    for item in corpus.documents:
        if item.split != "test" and item.text_hash in test_hashes:
            problems.append("holdout_text_in_training_split")
            break
    if _export_contains_test(root, corpus):
        problems.append("holdout_in_export")
    return problems


def accept_documents(documents: list[dict]) -> PreparedCorpus:
    """Check format, normalize, drop empties and duplicates, and refuse split leaks."""
    if not isinstance(documents, list):
        raise LanguageError("corpus_invalid")
    accepted: list[PreparedDocument] = []
    rejected: list[dict] = []
    seen: dict[str, str] = {}
    for index, raw in enumerate(documents):
        label = _label(raw, index)
        if _looks_like_image(raw):
            rejected.append({"doc_id": label, "reason": "not_a_text_document"})
            continue
        try:
            prepared = _prepare(raw)
        except LanguageError as exc:
            rejected.append({"doc_id": label, "reason": exc.reason})
            continue
        previous = seen.get(prepared.text_hash)
        if previous is not None:
            if previous != prepared.split:
                raise LanguageError("split_leak", prepared.split)
            rejected.append({"doc_id": prepared.doc_id, "reason": "duplicate"})
            continue
        seen[prepared.text_hash] = prepared.split
        accepted.append(prepared)
    statistics = _statistics(accepted, rejected)
    return PreparedCorpus(tuple(accepted), tuple(rejected), statistics)


def _prepare(raw: dict) -> PreparedDocument:
    if not isinstance(raw, dict):
        raise LanguageError("format_invalid")
    for key in ("doc_id", "text", "split", "source", "license"):
        if key not in raw:
            raise LanguageError("format_invalid", key)
    if raw["split"] not in SPLITS:
        raise LanguageError("split_invalid", str(raw["split"]))
    if not isinstance(raw["text"], str):
        raise LanguageError("format_invalid", "text")
    text = normalize_text(raw["text"])
    if not text:
        raise LanguageError("empty_document")
    source = raw["source"]
    license_block = raw["license"]
    if not isinstance(source, dict) or not isinstance(source.get("title"), str) or not source["title"].strip():
        raise LanguageError("source_invalid")
    if not isinstance(license_block, dict) or not isinstance(license_block.get("spdx"), str) or not license_block["spdx"]:
        raise LanguageError("license_invalid")
    language = raw.get("language") if isinstance(raw.get("language"), str) else ""
    domain = raw.get("domain") if isinstance(raw.get("domain"), str) else ""
    return PreparedDocument(
        str(raw["doc_id"]),
        text,
        sha256_text(text),
        raw["split"],
        language,
        {
            "title": source["title"].strip(),
            "group": source.get("group") if isinstance(source.get("group"), str) else "",
            "collected_at": source.get("collected_at") if isinstance(source.get("collected_at"), str) else "",
        },
        {"spdx": license_block["spdx"], "holder": license_block.get("holder") if isinstance(license_block.get("holder"), str) else ""},
        domain,
    )


def _statistics(documents: list[PreparedDocument], rejected: list[dict], test_origin: str = "stored") -> dict:
    counts = {split: 0 for split in SPLITS}
    chars = {split: 0 for split in SPLITS}
    licenses: dict[str, int] = {}
    languages: dict[str, int] = {}
    domains: dict[str, int] = {}
    titles: set[str] = set()
    general = 0
    design = 0
    unclassified = 0
    for item in documents:
        counts[item.split] += 1
        chars[item.split] += len(item.text)
        licenses[item.license["spdx"]] = licenses.get(item.license["spdx"], 0) + 1
        if item.language:
            languages[item.language] = languages.get(item.language, 0) + 1
        label = item.domain or "unclassified"
        domains[label] = domains.get(label, 0) + 1
        family = topic_family(item.domain)
        if family == "design":
            design += 1
        elif family == "general":
            general += 1
        else:
            unclassified += 1
        if item.source.get("title"):
            titles.add(item.source["title"])
    reasons: dict[str, int] = {}
    for item in rejected:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    train_docs = counts["train"]
    train_chars = chars["train"]
    if counts["test"] and test_origin == "holdout":
        test_split = "holdout_manifest"
    elif counts["test"]:
        test_split = "present"
    else:
        test_split = "absent_from_data_engine"
    return {
        "documents": counts,
        "characters": chars,
        "tokens": None,
        "licenses": licenses,
        "languages": languages,
        "domains": domains,
        "general_documents": general,
        "design_documents": design,
        "unclassified_documents": unclassified,
        "sources": len(titles),
        "rejected": reasons,
        "duplicates": reasons.get("duplicate", 0),
        "excluded": sum(reasons.values()),
        "split_leaks": 0,
        "test_split": test_split,
        "minimum_train_documents": MIN_TRAIN_DOCUMENTS,
        "minimum_train_characters": MIN_TRAIN_CHARACTERS,
        "sufficient_for_training": train_docs >= MIN_TRAIN_DOCUMENTS and train_chars >= MIN_TRAIN_CHARACTERS,
        "technical_minimum_met": train_docs >= MIN_TRAIN_DOCUMENTS and train_chars >= MIN_TRAIN_CHARACTERS,
        "quality_guaranteed": False,
        "statement": SMALL_CORPUS_STATEMENT,
    }


def readiness_report(corpus: PreparedCorpus, tokenizer=None) -> dict:
    """Counts plus a token pass. The minimum is not a quality claim."""
    statistics = dict(corpus.statistics)
    tokens = {split: None for split in SPLITS}
    if tokenizer is not None:
        for split in SPLITS:
            tokens[split] = sum(len(tokenizer.encode(text)) for text in corpus.texts(split))
    statistics["tokens"] = tokens
    statistics["quality_guaranteed"] = False
    statistics["statement"] = SMALL_CORPUS_STATEMENT
    return statistics


def _withhold_overlapping(corpus: PreparedCorpus, near: tuple[int, int, int]) -> PreparedCorpus:
    """Drop train and validation rows that would leak into or out of test.

    The stored document and its recorded split are not edited.
    """
    from data_engine.simhash import is_near_duplicate, simhash

    bits, shingle, threshold = near
    items = list(corpus.documents)
    if len({item.split for item in items}) < 2:
        return corpus
    fingerprints = {item.doc_id: simhash(item.text, bits, shingle) for item in items}
    blocked: dict[str, str] = {}
    for index, left in enumerate(items):
        for right in items[index + 1 :]:
            if left.split == right.split:
                continue
            group = left.source.get("group")
            same_group = isinstance(group, str) and bool(group) and group == right.source.get("group")
            close = is_near_duplicate(fingerprints[left.doc_id], fingerprints[right.doc_id], threshold)
            if same_group:
                _block_training_side(blocked, left, right, "group_holdout")
            if close:
                _block_training_side(blocked, left, right, "near_duplicate_cross_split")
    if not blocked:
        return corpus
    kept = []
    rejected = list(corpus.rejected)
    for item in items:
        if item.doc_id in blocked:
            rejected.append({"doc_id": item.doc_id, "reason": blocked[item.doc_id]})
        else:
            kept.append(item)
    origin = "holdout" if corpus.statistics.get("test_split") == "holdout_manifest" else "stored"
    return PreparedCorpus(tuple(kept), tuple(rejected), _statistics(kept, rejected, origin))


def _block_training_side(blocked: dict[str, str], left: PreparedDocument, right: PreparedDocument, reason: str) -> None:
    for item in (left, right):
        if item.split != "test":
            blocked.setdefault(item.doc_id, reason)


def _near_settings(root: Path) -> tuple[int, int, int]:
    try:
        from data_engine.config import load_config

        config = load_config(root)
    except (OSError, ValueError):
        return (64, 5, 3)
    return (config.simhash_bits, config.simhash_shingle_size, config.simhash_hamming_threshold)


def _export_contains_test(root: Path, corpus: PreparedCorpus) -> bool:
    from data_engine.corpus import corpus_paths

    path = corpus_paths(root)["train_export"]
    if not path.is_file():
        return False
    test_ids = {item.doc_id for item in corpus.documents if item.split == "test"}
    test_hashes = {item.text_hash for item in corpus.documents if item.split == "test"}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return True
        if row.get("doc_id") in test_ids:
            return True
        text = row.get("text")
        if isinstance(text, str) and sha256_text(normalize_text(text)) in test_hashes:
            return True
    return False


def _looks_like_image(raw: object) -> bool:
    return isinstance(raw, dict) and (raw.get("kind") == "vision" or "image_id" in raw or "byte_sha256" in raw)


def _label(raw: object, index: int) -> str:
    if isinstance(raw, dict) and isinstance(raw.get("doc_id"), str):
        return raw["doc_id"]
    return f"index-{index}"
