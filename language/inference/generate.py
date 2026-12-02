"""Autoregressive generation from a verified training checkpoint.

A missing file, an infrastructure checkpoint, and a synthetic run all refuse.
`generate_from_model` is the decoding mechanic used by tests. Calling it does
not mark a network as Teny.
"""

from __future__ import annotations

from pathlib import Path

from language.errors import LanguageError
from language.tokenizer.bpe import load_tokenizer
from language.training.transformer_checkpoint import inspect_transformer_checkpoint


def generate(
    checkpoint: Path,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int = 0,
) -> str:
    """Decode text only when the checkpoint is prepared-corpus pretraining."""
    if not isinstance(checkpoint, Path) or not checkpoint.is_file():
        raise LanguageError("weights_missing")
    inspected = inspect_transformer_checkpoint(checkpoint)
    if not inspected["generation_allowed"]:
        raise LanguageError("weights_missing", inspected["reason"])
    tokenizer_path = checkpoint.parent / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise LanguageError("weights_missing", "tokenizer")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.sha256 != inspected["tokenizer_sha256"]:
        raise LanguageError("checkpoint_mismatch", "tokenizer")
    return generate_from_model(
        inspected["model"],
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )


def generate_from_model(model, tokenizer, prompt: str, *, max_new_tokens: int = 32, temperature: float = 0.0, top_k: int = 0) -> str:
    """Continue `prompt` with the given network. This does not certify the weights."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise LanguageError("steps_invalid", "max_new_tokens")
    ids = tokenizer.encode(prompt, add_special=True)
    if ids and ids[-1] == tokenizer.eos_id:
        ids = ids[:-1]
    produced = sample_ids(
        model,
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=tokenizer.eos_id,
    )
    return tokenizer.decode(produced)


def sample_ids(model, prompt_ids: list[int], *, max_new_tokens: int, temperature: float, top_k: int, eos_id: int) -> list[int]:
    """Greedy when temperature is 0. Otherwise sample, optionally within top-k."""
    torch, nn = _torch()
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise LanguageError("config_invalid", "temperature")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise LanguageError("config_invalid", "top_k")
    model.eval()
    ids = list(prompt_ids)
    limit = model.config.max_seq_len
    if len(ids) > limit:
        ids = ids[-limit:]
    inference = torch.inference_mode if hasattr(torch, "inference_mode") else torch.no_grad
    with inference():
        for _ in range(max_new_tokens):
            window = ids[-limit:]
            logits = model(torch.tensor([window], dtype=torch.long))[0, -1]
            if temperature == 0:
                nxt = int(torch.argmax(logits))
            else:
                scaled = logits / float(temperature)
                if top_k:
                    k = min(top_k, scaled.numel())
                    values, indices = torch.topk(scaled, k)
                    choice = int(torch.multinomial(nn.functional.softmax(values, dim=-1), 1))
                    nxt = int(indices[choice])
                else:
                    nxt = int(torch.multinomial(nn.functional.softmax(scaled, dim=-1), 1))
            ids.append(nxt)
            if nxt == eos_id:
                break
    return ids


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise LanguageError("torch_unavailable") from exc
    return torch, nn
