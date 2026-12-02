"""Training gate and the legacy GRU infrastructure check.

`train` uses the decoder-only Transformer and refuses to start when the
prepared corpus is below the documented minimum. `infrastructure_check` is the
old GRU path. It is not the Teny model.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from data_engine.storage import append_jsonl
from language.corpus import load_prepared_corpus
from language.errors import LanguageError
from language.evaluation.metrics import convergence, perplexity
from language.model.config import GRUConfig
from language.model.gru import build_model
from language.tokenizer.bpe import TOKENIZER_VERSION, train_bpe
from language.training.checkpoint import save_checkpoint
from language.training.data import batches, sequences_for

CHECK_STATEMENT = "Infrastructure check only. This file is not a Teny language model."


def train(root: Path, directory: Path, *, steps: int = 1, seed: int = 0) -> dict:
    """Train only from eligible train text after the holdout has been removed."""
    from data_engine.corpus import load_documents
    from language.corpus import integrity_problems, texts_for_optimizer

    documents = load_documents(root)
    corpus = load_prepared_corpus(root)
    problems = integrity_problems(root, corpus, documents)
    if problems:
        raise LanguageError("integrity_failed", problems[0])
    if not corpus.sufficient_for_training:
        raise LanguageError("corpus_insufficient")
    train_texts, validation_texts = texts_for_optimizer(corpus, documents)
    from language.training.transformer_loop import fit_transformer

    return fit_transformer(
        train_texts,
        validation_texts,
        directory,
        steps=steps,
        seed=seed,
        purpose="training",
        corpus_kind="prepared",
        profile="nano",
        corpus_meta={
            "characters": corpus.statistics["characters"],
            "documents": corpus.statistics["documents"],
            "version": _corpus_version(corpus),
        },
    )


def _corpus_version(corpus) -> str:
    joined = "\n".join(sorted(hashlib.sha256(item.text.encode("utf-8")).hexdigest() for item in corpus.documents if item.split == "train"))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def infrastructure_check(
    train_texts: list[str],
    validation_texts: list[str],
    directory: Path,
    *,
    vocab_size: int = 64,
    steps: int = 4,
    seed: int = 7,
    embedding_dim: int = 16,
    hidden_size: int = 16,
) -> dict:
    """Exercise the loop on caller-supplied text. The checkpoint is not a model release."""
    report = _fit(
        train_texts,
        validation_texts,
        directory,
        steps=steps,
        seed=seed,
        purpose="infrastructure-check",
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
    )
    report["trained_model"] = False
    report["statement"] = CHECK_STATEMENT
    return report


def _fit(
    train_texts: list[str],
    validation_texts: list[str],
    directory: Path,
    *,
    steps: int,
    seed: int,
    purpose: str,
    vocab_size: int = 64,
    embedding_dim: int = 16,
    hidden_size: int = 16,
) -> dict:
    _refuse_overlap(train_texts, validation_texts)
    if not validation_texts:
        raise LanguageError("validation_missing")
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = train_bpe(list(train_texts), vocab_size, trained_on=_hashes(train_texts))
    tokenizer.save(directory / "tokenizer.json")
    config = GRUConfig(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=1,
        dropout=0.0,
        pad_id=tokenizer.pad_id,
        seed=seed,
    ).validated()
    _set_seed(seed)
    model = build_model(config)
    torch, nn = _torch()
    train_rows = sequences_for(tokenizer, train_texts)
    val_rows = sequences_for(tokenizer, validation_texts)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    log_path = directory / "train.jsonl"
    model.train()
    for index, batch in enumerate(batches(train_rows, 2, tokenizer.pad_id, steps)):
        tokens = torch.tensor(batch, dtype=torch.long)
        loss = _loss(model, tokens, tokenizer.pad_id, nn)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        losses.append(value)
        append_jsonl(log_path, {"step": index, "train_loss": value, "purpose": purpose})
    model.eval()
    with torch.no_grad():
        val_losses = [_loss(model, torch.tensor([row], dtype=torch.long), tokenizer.pad_id, nn).item() for row in val_rows]
    validation_loss = float(sum(val_losses) / len(val_losses))
    score = perplexity(validation_loss)
    save_checkpoint(
        directory / "checkpoint.pt",
        model,
        config,
        {
            "purpose": purpose,
            "seed": seed,
            "steps": steps,
            "train_loss": losses,
            "validation_loss": validation_loss,
            "perplexity": score,
            "tokenizer_sha256": tokenizer.sha256,
            "tokenizer_version": TOKENIZER_VERSION,
        },
    )
    return {
        "convergence": convergence(losses),
        "perplexity": score,
        "purpose": purpose,
        "seed": seed,
        "steps": steps,
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_trained_on": list(tokenizer.trained_on),
        "train_loss": losses,
        "trained_model": purpose == "training",
        "validation_loss": validation_loss,
        "device": next(model.parameters()).device.type,
    }


def _loss(model, tokens, pad_id: int, nn):
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    logits = model(inputs)
    return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=pad_id)


def _refuse_overlap(train_texts: list[str], validation_texts: list[str]) -> None:
    train_hashes = set(_hashes(train_texts))
    for text in validation_texts:
        if hashlib.sha256(_clean(text).encode("utf-8")).hexdigest() in train_hashes:
            raise LanguageError("validation_leak")


def _hashes(texts: list[str]) -> list[str]:
    return [hashlib.sha256(_clean(text).encode("utf-8")).hexdigest() for text in texts]


def _clean(text: str) -> str:
    from data_engine.clean import normalize_text

    return normalize_text(text)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch, _nn = _torch()
    torch.manual_seed(seed)


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, nn
