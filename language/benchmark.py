"""One forward pass and one optimizer step for the Nano profile.

The tokens are random ids. They are not a corpus, and this run is not training.
"""

from __future__ import annotations

import json
import time

from language.model.config import nano_config, transformer_parameter_count
from language.model.transformer import build_transformer

NOTE = "Synthetic token ids. This is not a corpus and not a trained model."


def run_benchmark() -> dict:
    """Measure the Nano profile on CPU. Nothing is written to the corpus."""
    torch, nn = _torch()
    config = nano_config(2048)
    before = _rss_bytes()
    started = time.perf_counter()
    model = build_transformer(config)
    build_seconds = time.perf_counter() - started
    counted = sum(parameter.numel() for parameter in model.parameters())
    tokens = torch.randint(1, config.vocab_size, (2, config.max_seq_len))
    model.eval()
    with torch.no_grad():
        started = time.perf_counter()
        logits = model(tokens)
        forward_seconds = time.perf_counter() - started
    finite = bool(torch.isfinite(logits).all())
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    started = time.perf_counter()
    loss = nn.functional.cross_entropy(logits_of(model, inputs).reshape(-1, config.vocab_size), targets.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step_seconds = time.perf_counter() - started
    token_count = int(tokens.numel())
    after = _rss_bytes()
    return {
        "batch_size": 2,
        "build_seconds": build_seconds,
        "context": config.max_seq_len,
        "corpus": "synthetic",
        "cuda": bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False,
        "device": "cpu",
        "finite": finite and bool(torch.isfinite(loss)),
        "forward_seconds": forward_seconds,
        "note": NOTE,
        "parameter_bytes": counted * 4,
        "parameters": counted,
        "parameters_match_formula": counted == transformer_parameter_count(config),
        "profile": "nano",
        "rss_after_bytes": after,
        "rss_before_bytes": before,
        "train_step_seconds": step_seconds,
        "trained_model": False,
        "tokens": token_count,
        "tokens_per_second_forward": token_count / forward_seconds if forward_seconds else None,
    }


def logits_of(model, tokens):
    return model(tokens)


def _rss_bytes() -> int | None:
    if __import__("os").name != "nt":
        return None
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    ok = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        return None
    return int(counters.WorkingSetSize)


def _torch():
    import torch
    from torch import nn

    return torch, nn


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
