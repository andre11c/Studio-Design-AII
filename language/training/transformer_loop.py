"""Causal language-model training for the decoder-only Transformer.

Validation is scored and never used to learn weights or the BPE vocabulary.
Synthetic text is recorded as synthetic. It is not a Teny corpus.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

from data_engine.storage import append_jsonl
from language.errors import LanguageError
from language.evaluation.metrics import convergence, perplexity
from language.model.config import TransformerConfig, nano_config
from language.model.transformer import build_transformer
from language.tokenizer.bpe import TOKENIZER_VERSION, train_bpe
from language.training.data import batches, sequences_for
from language.training.transformer_checkpoint import save_transformer_checkpoint

CHECK_STATEMENT = "Synthetic or infrastructure run. This file is not a trained Teny model."


def fit_transformer(
    train_texts: list[str],
    validation_texts: list[str],
    directory: Path,
    *,
    steps: int,
    seed: int = 0,
    purpose: str = "infrastructure-check",
    corpus_kind: str = "synthetic",
    vocab_size: int = 64,
    profile: str = "tiny",
    batch_size: int = 2,
    accumulation_steps: int = 1,
    learning_rate: float = 1e-2,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    warmup_steps: int = 0,
    total_steps: int | None = None,
    resume: bool = False,
    corpus_meta: dict | None = None,
    status_probe=None,
) -> dict:
    """Run optimizer steps. `steps` is how many updates to perform now."""
    from language.bridge import core_status, set_training

    _refuse_overlap(train_texts, validation_texts)
    if not validation_texts:
        raise LanguageError("validation_missing")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise LanguageError("steps_invalid")
    if isinstance(accumulation_steps, bool) or not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise LanguageError("steps_invalid", "accumulation")
    directory.mkdir(parents=True, exist_ok=True)
    set_training(True)
    try:
        if status_probe is not None:
            status_probe(core_status(None))
        tokenizer = train_bpe(list(train_texts), vocab_size, trained_on=_hashes(train_texts))
        tokenizer.save(directory / "tokenizer.json")
        config = _config_for(profile, len(tokenizer.vocab), seed)
        torch, nn = _torch()
        planned = steps if total_steps is None else total_steps
        if resume:
            model, optimizer, scheduler, start, restored = _resume(directory, config, learning_rate, weight_decay)
            planned = scheduler.total
        else:
            _set_seed(seed)
            model = build_transformer(config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            scheduler = WarmupCosine(optimizer, warmup_steps, planned, learning_rate)
            start = 0
            restored = []
        train_rows = _clip(sequences_for(tokenizer, train_texts), config.max_seq_len)
        val_rows = _clip(sequences_for(tokenizer, validation_texts), config.max_seq_len)
        schedule = batches(train_rows, batch_size, tokenizer.pad_id, (start + steps) * accumulation_steps)
        losses = list(restored)
        model.train()
        optimizer.zero_grad()
        pending = 0
        completed = start
        for index, batch in enumerate(schedule):
            if index < start * accumulation_steps:
                continue
            tokens = torch.tensor(batch, dtype=torch.long)
            loss = _loss(model, tokens, tokenizer.pad_id, nn) / accumulation_steps
            loss.backward()
            pending += 1
            if pending < accumulation_steps:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            pending = 0
            completed += 1
            value = float(loss.detach()) * accumulation_steps
            losses.append(value)
            append_jsonl(
                directory / "train.jsonl",
                {"step": completed, "train_loss": value, "purpose": purpose, "corpus_kind": corpus_kind},
            )
            if completed >= start + steps:
                break
        validation_loss = _validation_loss(model, val_rows, tokenizer.pad_id, torch, nn)
        score = perplexity(validation_loss)
        groups = max(1, (len(train_rows) + batch_size - 1) // batch_size)
        epoch = completed // groups
        trained = purpose == "training" and corpus_kind == "prepared"
        save_transformer_checkpoint(
            directory / "checkpoint.pt",
            model,
            config,
            {
                "purpose": purpose,
                "corpus_kind": corpus_kind,
                "seed": seed,
                "step": completed,
                "epoch": epoch,
                "perplexity": score,
                "validation_loss": validation_loss,
                "metrics": {"train_loss": losses, "validation_loss": validation_loss, "perplexity": score},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_torch": torch.get_rng_state(),
                "rng_python": random.getstate(),
                "tokenizer_sha256": tokenizer.sha256,
                "tokenizer_version": TOKENIZER_VERSION,
                "corpus": corpus_meta or {"kind": corpus_kind},
            },
        )
    finally:
        set_training(False)
    return {
        "architecture": "decoder-only-transformer",
        "convergence": convergence(losses),
        "corpus_kind": corpus_kind,
        "device": next(model.parameters()).device.type,
        "epoch": epoch,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "perplexity": score,
        "purpose": purpose,
        "seed": seed,
        "statement": None if trained else CHECK_STATEMENT,
        "step": completed,
        "tokenizer_sha256": tokenizer.sha256,
        "tokenizer_trained_on": list(tokenizer.trained_on),
        "train_loss": losses,
        "trained_model": trained,
        "validation_loss": validation_loss,
    }


class WarmupCosine:
    """Linear warmup, then cosine decay. The step counter is saved with the checkpoint."""

    def __init__(self, optimizer, warmup: int, total: int, base_lr: float, min_lr: float = 0.0) -> None:
        self.optimizer = optimizer
        self.warmup = warmup
        self.total = total
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.step_num = 0

    def step(self) -> None:
        self.step_num += 1
        lr = self.lr_at(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def lr_at(self, step: int) -> float:
        if self.warmup and step <= self.warmup:
            return self.base_lr * step / self.warmup
        span = max(1, self.total - self.warmup)
        progress = min(1.0, (step - self.warmup) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def state_dict(self) -> dict:
        return {
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "step_num": self.step_num,
            "total": self.total,
            "warmup": self.warmup,
        }

    def load_state_dict(self, state: dict) -> None:
        self.base_lr = state["base_lr"]
        self.min_lr = state["min_lr"]
        self.step_num = state["step_num"]
        self.total = state["total"]
        self.warmup = state["warmup"]


def _resume(directory: Path, config: TransformerConfig, learning_rate: float, weight_decay: float):
    torch, _nn = _torch()
    path = directory / "checkpoint.pt"
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise LanguageError("checkpoint_corrupt") from exc
    if not isinstance(payload, dict) or payload.get("schema") != "teny-transformer-checkpoint-1":
        raise LanguageError("checkpoint_corrupt")
    model = build_transformer(config)
    try:
        model.load_state_dict(payload["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler = WarmupCosine(optimizer, 0, 1, learning_rate)
        scheduler.load_state_dict(payload["scheduler"])
        torch.set_rng_state(payload["rng_torch"])
        random.setstate(payload["rng_python"])
    except LanguageError:
        raise
    except Exception as exc:
        raise LanguageError("checkpoint_mismatch") from exc
    losses = list((payload.get("metrics") or {}).get("train_loss") or [])
    return model, optimizer, scheduler, int(payload.get("step") or 0), losses


def _config_for(profile: str, vocab_size: int, seed: int) -> TransformerConfig:
    base = nano_config(vocab_size) if profile == "nano" else _tiny_config(vocab_size)
    fields = base.as_dict()
    fields["initialization_seed"] = seed
    return TransformerConfig(**fields).validated()


def _tiny_config(vocab_size: int) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=vocab_size,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=32,
        intermediate_size=64,
        dropout=0.0,
        rope_theta=10000.0,
        initialization_seed=0,
    ).validated()


def _clip(rows: list[list[int]], limit: int) -> list[list[int]]:
    clipped = []
    for row in rows:
        row = row[:limit]
        if len(row) < 2:
            raise LanguageError("sequence_too_short")
        clipped.append(row)
    return clipped


def _validation_loss(model, rows, pad_id: int, torch, nn) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for row in rows:
            losses.append(float(_loss(model, torch.tensor([row], dtype=torch.long), pad_id, nn)))
    return float(sum(losses) / len(losses))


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
