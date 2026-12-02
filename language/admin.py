"""Corpus report, topic confirmation, and the test holdout list.

This module reads what the Data Engine stored. It does not ingest files,
rewrite a document split, or start training.
"""

from __future__ import annotations

import json
from pathlib import Path

from data_engine.clean import normalize_text, sha256_text
from data_engine.corpus import load_documents
from data_engine.language import script_ratios
from data_engine.schema import DESIGN_DOMAINS, GENERAL_DOMAINS, topic_family
from data_engine.storage import append_jsonl, read_jsonl
from language.corpus import (
    MIN_TRAIN_CHARACTERS,
    MIN_TRAIN_DOCUMENTS,
    SMALL_CORPUS_STATEMENT,
    accept_documents,
    holdout_path,
    integrity_problems,
    load_prepared_corpus,
)
from language.errors import LanguageError

SUSPICIOUS_CHARACTERS = 1_000_000
REPEATED_LINE_LENGTH = 40
REPEATED_LINE_COUNT = 4
MIXED_SCRIPT_RATIO = 0.2
LANGUAGE_NAMES = {"ru": "Russian", "en": "English"}


def report_data(root: Path, *, suspicious_characters: int = SUSPICIOUS_CHARACTERS) -> dict:
    """Count the stored corpus. Empty means zero, not an estimate."""
    documents = load_documents(root)
    quarantine = _journal(root, "quarantine")
    duplicates = _journal(root, "duplicates")
    leaked = False
    try:
        prepared = load_prepared_corpus(root)
    except LanguageError as exc:
        if exc.reason != "split_leak":
            raise
        leaked = True
        prepared = accept_documents([])
    stats = prepared.statistics
    tokens = _tokens(documents, prepared)
    flags = _flags(documents, suspicious_characters)
    confirmed = _confirmations(root)
    unconfirmed = [
        item["doc_id"]
        for item in documents
        if isinstance(item.get("doc_id"), str) and confirmed.get(item["doc_id"]) != item.get("domain")
    ]
    reasons: dict[str, int] = {}
    empty_excluded = 0
    for row in quarantine:
        reason = str(row.get("reason") or "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1
        if reason == "too_short" and str(row.get("detail")) == "0":
            empty_excluded += 1
    for item in documents:
        text = item.get("text") if isinstance(item.get("text"), str) else ""
        if not normalize_text(text):
            empty_excluded += 1
    denominator = len(documents) + len(quarantine)
    duplicate_denominator = len(documents) + len(duplicates) + len(quarantine)
    problems = ["split_leak"] if leaked else []
    if not leaked:
        problems.extend(integrity_problems(root, prepared, documents))
    eligible = _eligible_train(documents, prepared)
    if problems:
        status = "integrity_failed"
    elif eligible["documents"] < MIN_TRAIN_DOCUMENTS or eligible["characters"] < MIN_TRAIN_CHARACTERS:
        status = "insufficient"
    else:
        status = "ready_for_review"
    return {
        "characters": stats["characters"],
        "corpus_status": status,
        "documents": stats["documents"],
        "domains": {"design": stats["design_documents"], "general": stats["general_documents"]},
        "attribution_gaps": _gap_count(documents),
        "duplicate_share": (len(duplicates) / duplicate_denominator) if duplicate_denominator else 0.0,
        "duplicates": len(duplicates),
        "eligible_train": eligible,
        "empty_share": (empty_excluded / denominator) if denominator else 0.0,
        "excluded": len(quarantine),
        "excluded_share": (len(quarantine) / duplicate_denominator) if duplicate_denominator else 0.0,
        "integrity": problems,
        "leakage": {**_leakage(prepared), "exact": 1 if leaked else 0},
        "import_errors": reasons,
        "languages": _language_names(stats["languages"]),
        "licenses": stats["licenses"],
        "topics": stats["domains"],
        "minimum_characters": MIN_TRAIN_CHARACTERS,
        "minimum_documents": MIN_TRAIN_DOCUMENTS,
        "quality_flags": flags,
        "quality_guaranteed": False,
        "statement": SMALL_CORPUS_STATEMENT,
        "pretraining_allowed": False,
        "provenance_unconfirmed": _provenance_gap_count(documents),
        "starts_training": False,
        "tokens": tokens,
        "topic_unconfirmed": len(unconfirmed),
    }


def report_text(root: Path, *, suspicious_characters: int = SUSPICIOUS_CHARACTERS) -> str:
    """Render the operator report. ready_for_review does not start training."""
    data = report_data(root, suspicious_characters=suspicious_characters)
    lines = ["Teny Corpus Report", "", "Documents:"]
    for name in ("train", "validation", "test"):
        lines.append(f"{name.capitalize()}: {data['documents'][name]}")
    lines.extend(["", "Characters:"])
    for name in ("train", "validation", "test"):
        lines.append(f"{name.capitalize()}: {data['characters'][name]}")
    lines.extend(["", "Tokens:"])
    for name in ("train", "validation", "test"):
        value = data["tokens"][name]
        lines.append(f"{name.capitalize()}: {value if value is not None else 'not_counted'}")
    lines.extend(
        [
            "",
            "Domains:",
            f"General: {data['domains']['general']}",
            f"Design: {data['domains']['design']}",
            "",
            "Topics:",
        ]
    )
    if data["topics"]:
        for name, count in sorted(data["topics"].items()):
            lines.append(f"{name}: {count}")
    else:
        lines.append("none")
    lines.extend(["", "Languages:"])
    if data["languages"]:
        for name, count in sorted(data["languages"].items()):
            lines.append(f"{name}: {count}")
    else:
        lines.append("none")
    lines.extend(["", "Licenses:"])
    if data["licenses"]:
        for name, count in sorted(data["licenses"].items()):
            lines.append(f"{name}: {count}")
    else:
            lines.append("none")
    lines.extend(["", "Quality:"])
    if data["quality_flags"]:
        for flag in data["quality_flags"]:
            lines.append(f"- {flag['reason']} {flag['doc_id']}")
    else:
        lines.append("none")
    lines.extend(
        [
            "",
            "Readiness:",
            f"- Minimum documents: {data['minimum_documents']}",
            f"- Minimum characters: {data['minimum_characters']}",
            f"- Corpus status: {data['corpus_status']}",
            f"- Pretraining: not allowed",
            f"- Excluded: {data['excluded']}",
            f"- Excluded share: {data['excluded_share']:.3f}",
            f"- Duplicates: {data['duplicates']}",
            f"- Duplicate share: {data['duplicate_share']:.3f}",
            f"- Attribution gaps: {data['attribution_gaps']}",
            f"- Provenance unconfirmed: {data['provenance_unconfirmed']}",
            f"- Leakage exact: {data['leakage']['exact']}",
            f"- Leakage near: {data['leakage']['near']}",
            f"- Eligible train documents: {data['eligible_train']['documents']}",
            f"- Import errors: {sum(data['import_errors'].values())}",
            f"- Empty share: {data['empty_share']:.3f}",
            f"- Topic unconfirmed: {data['topic_unconfirmed']}",
            "- Training: not started",
        ]
    )
    return "\n".join(lines) + "\n"


def add_holdout(root: Path, doc_id: str) -> dict:
    """Record a test id. The stored document split is left unchanged."""
    from data_engine.clean import doc_id_filename

    try:
        doc_id_filename(doc_id)
    except (TypeError, ValueError):
        raise LanguageError("holdout_invalid") from None
    documents = load_documents(root)
    match = [item for item in documents if item.get("doc_id") == doc_id]
    if len(match) != 1:
        raise LanguageError("holdout_unknown")
    chosen = match[0]
    digest = sha256_text(normalize_text(str(chosen.get("text") or "")))
    group = chosen.get("source", {}).get("group") if isinstance(chosen.get("source"), dict) else ""
    bits, shingle, threshold = _near_settings(root)
    from data_engine.simhash import is_near_duplicate, simhash

    fingerprint = simhash(str(chosen.get("text") or ""), bits, shingle)
    for item in documents:
        if item.get("doc_id") == doc_id:
            continue
        other_text = str(item.get("text") or "")
        if sha256_text(normalize_text(other_text)) == digest:
            raise LanguageError("split_leak")
        other_group = item.get("source", {}).get("group") if isinstance(item.get("source"), dict) else ""
        if isinstance(group, str) and group and other_group == group:
            raise LanguageError("group_holdout")
        if is_near_duplicate(fingerprint, simhash(other_text, bits, shingle), threshold):
            raise LanguageError("near_duplicate_cross_split")
    path = holdout_path(root)
    selected = set()
    if path.is_file():
        from language.corpus import read_holdout_ids

        selected = read_holdout_ids(path)
    stored_split = chosen.get("split")
    if doc_id in selected:
        return {"doc_id": doc_id, "status": "present", "stored_split": stored_split}
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, {"doc_id": doc_id})
    reread = json.loads(Path(_document_file(root, doc_id)).read_text(encoding="utf-8"))
    if reread.get("split") != stored_split:
        raise LanguageError("split_rewrite")
    return {"doc_id": doc_id, "status": "added", "stored_split": stored_split}


def list_holdout(root: Path) -> list[str]:
    path = holdout_path(root)
    if not path.is_file():
        return []
    from language.corpus import read_holdout_ids

    return sorted(read_holdout_ids(path))


def list_topics() -> dict[str, list[str]]:
    return {"design": sorted(DESIGN_DOMAINS), "general": sorted(GENERAL_DOMAINS)}


def confirm_topic(root: Path, doc_id: str) -> dict:
    """Record that an operator accepts the domain already stored on the document."""
    documents = load_documents(root)
    match = [item for item in documents if item.get("doc_id") == doc_id]
    if len(match) != 1:
        raise LanguageError("document_missing")
    domain = match[0].get("domain")
    if not isinstance(domain, str) or topic_family(domain) == "unclassified":
        raise LanguageError("domain_invalid")
    path = root / "datasets" / "processed" / "topics" / "confirmations.jsonl"
    current = _confirmations(root)
    if current.get(doc_id) == domain:
        return {"doc_id": doc_id, "domain": domain, "status": "present"}
    if doc_id in current:
        raise LanguageError("topic_conflict")
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, {"doc_id": doc_id, "domain": domain})
    return {"doc_id": doc_id, "domain": domain, "family": topic_family(domain), "status": "confirmed"}


def _tokens(documents: list[dict], prepared) -> dict[str, int | None]:
    totals = {"train": 0, "validation": 0, "test": 0}
    if not documents:
        return totals
    seen = False
    by_id = {item.doc_id: item.split for item in prepared.documents}
    for item in documents:
        value = item.get("bpe_token_count")
        split = by_id.get(item.get("doc_id"), item.get("split"))
        if split not in totals or not isinstance(value, int):
            continue
        totals[split] += value
        seen = True
    if not seen:
        return {"train": None, "validation": None, "test": None}
    return totals


def _flags(documents: list[dict], suspicious_characters: int) -> list[dict[str, str]]:
    flags = []
    for item in documents:
        doc_id = str(item.get("doc_id") or "")
        text = item.get("text") if isinstance(item.get("text"), str) else ""
        if len(text) >= suspicious_characters:
            flags.append({"doc_id": doc_id, "reason": "suspicious_length"})
        if _repeated_line(text):
            flags.append({"doc_id": doc_id, "reason": "repeated_fragment"})
        cyrillic, latin = script_ratios(text)
        if cyrillic >= MIXED_SCRIPT_RATIO and latin >= MIXED_SCRIPT_RATIO:
            flags.append({"doc_id": doc_id, "reason": "mixed_script"})
    return flags


def _repeated_line(text: str) -> bool:
    counts: dict[str, int] = {}
    for line in text.split("\n"):
        stripped = line.strip()
        if len(stripped) < REPEATED_LINE_LENGTH:
            continue
        counts[stripped] = counts.get(stripped, 0) + 1
        if counts[stripped] >= REPEATED_LINE_COUNT:
            return True
    return False


def _confirmations(root: Path) -> dict[str, str]:
    path = root / "datasets" / "processed" / "topics" / "confirmations.jsonl"
    if not path.is_file():
        return {}
    found = {}
    for row in read_jsonl(path):
        doc_id = row.get("doc_id")
        domain = row.get("domain")
        if isinstance(doc_id, str) and isinstance(domain, str):
            found[doc_id] = domain
    return found


def _journal(root: Path, name: str) -> list[dict]:
    from data_engine.corpus import corpus_paths

    path = corpus_paths(root)[name]
    if not path.is_file():
        return []
    return read_jsonl(path)


def _eligible_train(documents: list[dict], prepared) -> dict[str, int]:
    from data_engine.provenance import training_eligible

    allowed = {item.get("doc_id") for item in documents if isinstance(item, dict) and training_eligible(item)}
    count = 0
    characters = 0
    for item in prepared.documents:
        if item.split == "train" and item.doc_id in allowed:
            count += 1
            characters += len(item.text)
    return {"characters": characters, "documents": count}


def _gap_count(documents: list[dict]) -> int:
    from data_engine.provenance import eligibility_gaps

    return sum(1 for item in documents if eligibility_gaps(item))


def _provenance_gap_count(documents: list[dict]) -> int:
    from data_engine.provenance import eligibility_gaps

    return sum(1 for item in documents if "provenance" in eligibility_gaps(item))


def _leakage(prepared) -> dict[str, int]:
    reasons = [item.get("reason") for item in prepared.rejected]
    return {
        "exact": 0,
        "group": reasons.count("group_holdout"),
        "near": reasons.count("near_duplicate_cross_split"),
    }


def _near_settings(root: Path) -> tuple[int, int, int]:
    try:
        from data_engine.config import load_config

        config = load_config(root)
    except (OSError, ValueError):
        return (64, 5, 3)
    return (config.simhash_bits, config.simhash_shingle_size, config.simhash_hamming_threshold)


def _language_names(counts: dict) -> dict[str, int]:
    named = {}
    for code, count in counts.items():
        named[LANGUAGE_NAMES.get(code, code)] = count
    return named


def _document_file(root: Path, doc_id: str) -> Path:
    from data_engine.clean import doc_id_filename
    from data_engine.corpus import corpus_paths

    return corpus_paths(root)["documents"] / f"{doc_id_filename(doc_id)}.json"
