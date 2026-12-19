"""Model loading and Fail-Fast calibration input builders (no silent fallback)."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import torch
import torch.nn as nn


def _resolve_torch_dtype(dtype: str) -> torch.dtype:
    norm = dtype.lower()
    if norm == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported dtype='{dtype}'. Expected 'auto', 'bf16', 'fp16', or 'fp32'.")
    return mapping[norm]


def load_model_for_evaluation(
    model_path: str,
    dtype: str = "auto",
    device_map: str | None = "auto",
    revision: str = "main",
    trust_remote_code: bool = False,
) -> nn.Module:
    """Load a Hugging Face causal LM safely with or without `accelerate` installed."""
    from transformers import AutoModelForCausalLM

    resolved_dtype = _resolve_torch_dtype(dtype)
    has_accelerate = importlib.util.find_spec("accelerate") is not None
    load_kwargs: dict[str, Any] = {
        "dtype": resolved_dtype,
        "revision": revision,
        "trust_remote_code": trust_remote_code,
    }
    use_device_map = device_map is not None and has_accelerate and torch.cuda.is_available()
    if use_device_map:
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if not use_device_map and torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model


def _load_real_texts(dataset: str) -> list[str]:
    """Load real calibration text samples via `datasets` (Fail-Fast: never silently falls back)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"Calibration dataset '{dataset}' requires the `datasets` package, which is not installed. "
            "Install it with `pip install 'autoamq[calib]'` or pass `--synthetic-calib` (`synthetic=True`)."
        ) from exc

    norm = dataset.lower().strip()
    try:
        if norm in ("wikitext2", "wikitext-2", "wikitext"):
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        elif norm in ("c4", "allenai/c4"):
            ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        else:
            ds = load_dataset(dataset, split="test")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to load calibration dataset '{dataset}': {exc}. "
            "Verify the dataset name / network access, or pass `--synthetic-calib` (`synthetic=True`)."
        ) from exc

    texts: list[str] = []
    limit = 128 if norm in ("c4", "allenai/c4") else None
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if txt:
            texts.append(txt)
            if limit is not None and len(texts) >= limit:
                break

    if not texts:
        raise RuntimeError(
            f"Calibration dataset '{dataset}' returned 0 non-empty text rows. "
            "Pass a valid dataset name or `--synthetic-calib` (`synthetic=True`)."
        )
    return texts


def build_calibration_inputs(
    model_path: str | None = None,
    dataset: str = "wikitext2",
    num_samples: int = 8,
    seq_len: int = 512,
    seed: int = 42,
    synthetic: bool = False,
    vocab_size: int = 32000,
    device: Any = "cpu",
    revision: str = "main",
    trust_remote_code: bool = False,
) -> tuple[list[torch.Tensor], str]:
    """Build `[1, seq_len]` calibration token batches (Fail-Fast before model loading)."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")

    if synthetic:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        samples = [
            torch.randint(0, max(1, vocab_size), (1, seq_len), generator=gen, dtype=torch.long).to(
                device
            )
            for _ in range(num_samples)
        ]
        return samples, f"synthetic-{num_samples}x{seq_len}(seed={seed})"

    if not model_path:
        raise RuntimeError(
            "Non-synthetic calibration requires `model_path` for tokenizer loading. "
            "Pass `--synthetic-calib` (or `synthetic=True`) for seeded synthetic tokens."
        )

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real calibration requires `transformers`. Install `pip install 'autoamq[torch]'` "
            "or pass `--synthetic-calib` (`synthetic=True`)."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer from '{model_path}': {exc}. "
            "Ensure valid tokenizer files exist or pass `--synthetic-calib` (`synthetic=True`)."
        ) from exc

    texts = _load_real_texts(dataset)
    joined = "\n\n".join(texts)
    encoded = tokenizer(joined, return_tensors="pt", add_special_tokens=False)["input_ids"]
    token_stream = encoded.reshape(-1).to(dtype=torch.long)
    if token_stream.numel() == 0:
        raise RuntimeError(
            f"Tokenizer produced 0 tokens from dataset '{dataset}' for '{model_path}'."
        )

    needed = num_samples * seq_len
    if token_stream.numel() < needed:
        repeats = math.ceil(needed / token_stream.numel())
        token_stream = token_stream.repeat(repeats)

    max_offset = token_stream.numel() - needed
    gen = torch.Generator(device="cpu").manual_seed(seed)
    start = (
        int(torch.randint(0, max_offset + 1, (1,), generator=gen).item()) if max_offset > 0 else 0
    )

    samples = [
        token_stream[start + i * seq_len : start + (i + 1) * seq_len]
        .unsqueeze(0)
        .contiguous()
        .to(device)
        for i in range(num_samples)
    ]
    return samples, f"{dataset}-{num_samples}x{seq_len}(seed={seed})"
