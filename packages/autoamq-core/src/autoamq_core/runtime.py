"""Shared model loading, calibration input building, and synthetic model helpers."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoamq_core.ir.plan import QuantPlan

_BUILTIN_CALIB_TEXTS: tuple[str, ...] = (
    "Large language models achieve strong compression-accuracy trade-offs when mixed-precision "
    "quantization assigns higher bitwidths to sensitive attention and router layers while keeping "
    "feed-forward blocks compact.",
    "In numerical linear algebra, singular value decomposition factorizes a real or complex matrix "
    "into orthogonal components, enabling low-rank approximation, pseudoinverse computation, and "
    "condition-number analysis across ill-conditioned systems.",
    "def binary_search(items: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(items) - 1\n"
    "    while lo <= hi:\n"
    "        mid = lo + (hi - lo) // 2\n"
    "        if items[mid] == target:\n"
    "            return mid\n"
    "        if items[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n",
    "State-space models such as Mamba maintain a fixed-size recurrent hidden state whose memory "
    "footprint scales linearly with batch size rather than sequence length, distinguishing hybrid "
    "SSM-attention architectures from pure KV-cache transformers.",
    "SELECT layer_id, AVG(jsd_loss) AS mean_jsd FROM calibration_runs "
    "WHERE vram_gb <= 24.0 GROUP BY layer_id ORDER BY mean_jsd DESC LIMIT 10;",
    "Thermodynamic entropy quantifies the multiplicity of microstates consistent with macroscopic "
    "observables. In information theory, Shannon entropy and Jensen-Shannon divergence measure "
    "uncertainty and distributional discrepancy symmetrically.",
)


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
        "torch_dtype": resolved_dtype,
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


def _load_real_texts(dataset: str) -> tuple[list[str], bool]:
    """Attempt to load real calibration text samples via `datasets`, else use built-in corpus."""
    try:
        from datasets import load_dataset
    except ImportError:
        return list(_BUILTIN_CALIB_TEXTS), False

    norm = dataset.lower().strip()
    try:
        if norm in ("wikitext2", "wikitext-2", "wikitext"):
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        elif norm in ("c4", "allenai/c4"):
            ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        else:
            ds = load_dataset(dataset, split="test")

        texts: list[str] = []
        limit = 128 if norm in ("c4", "allenai/c4") else None
        for row in ds:
            txt = str(row.get("text", "")).strip()
            if txt:
                texts.append(txt)
                if limit is not None and len(texts) >= limit:
                    break
        if texts:
            return texts, True
    except Exception:
        pass

    return list(_BUILTIN_CALIB_TEXTS), False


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
    """Build `[1, seq_len]` calibration token batches from real text or seeded random IDs."""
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
            "Cannot build non-synthetic calibration inputs without `model_path` for tokenizer loading. "
            "Pass `--synthetic-calib` (or `synthetic=True`) to use seeded synthetic token IDs."
        )

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real calibration requires `transformers` with a valid tokenizer. "
            "Install `transformers` or pass `--synthetic-calib`."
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
            "Ensure valid tokenizer files exist or pass `--synthetic-calib`."
        ) from exc

    texts, used_hf_dataset = _load_real_texts(dataset)
    joined = "\n\n".join(texts)
    encoded = tokenizer(joined, return_tensors="pt", add_special_tokens=False)["input_ids"]
    token_stream = encoded.reshape(-1).to(dtype=torch.long)
    if token_stream.numel() == 0:
        raise RuntimeError(
            f"Tokenizer produced 0 tokens from calibration texts for '{model_path}'. "
            "Pass `--synthetic-calib` to fall back to seeded synthetic tokens."
        )

    needed = num_samples * seq_len
    if token_stream.numel() < needed:
        repeats = math.ceil(needed / token_stream.numel())
        token_stream = token_stream.repeat(repeats)

    max_offset = token_stream.numel() - needed
    gen = torch.Generator(device="cpu").manual_seed(seed)
    start = int(torch.randint(0, max_offset + 1, (1,), generator=gen).item()) if max_offset > 0 else 0

    samples = [
        token_stream[start + i * seq_len : start + (i + 1) * seq_len]
        .unsqueeze(0)
        .contiguous()
        .to(device)
        for i in range(num_samples)
    ]
    source_tag = dataset if used_hf_dataset else f"{dataset}(builtin-fallback)"
    return samples, f"{source_tag}-{num_samples}x{seq_len}(seed={seed})"


def _adapt_last_dim(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    cur = x.shape[-1]
    if cur == target_dim:
        return x
    if cur > target_dim:
        return x[..., :target_dim]
    pad = torch.zeros((*x.shape[:-1], target_dim - cur), dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=-1)


def _ensure_parent_module(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    curr = root
    for part in parts[:-1]:
        child = getattr(curr, part, None)
        if child is None or not isinstance(child, nn.Module):
            child = nn.Module()
            setattr(curr, part, child)
        curr = child
    return curr, parts[-1]


class _SyntheticPlanModel(nn.Module):
    """Tiny CPU PyTorch model matching a `QuantPlan`'s target FQN hierarchy."""

    def __init__(self, plan: QuantPlan) -> None:
        super().__init__()
        torch.manual_seed(0)

        max_dim = max((d for t in plan.model.targets for d in t.shape), default=0)
        small_mode = max_dim <= 64

        def _cap(dim: int, limit: int) -> int:
            return max(1, dim if small_mode else min(dim, limit))

        self._synth_hidden = 16
        self._embed_name: str | None = None
        self._lm_head_name: str | None = None
        self._exec_targets: list[tuple[str, str]] = []

        for target in plan.model.targets:
            parent, leaf = _ensure_parent_module(self, target.name)
            shape = target.shape

            if target.module_type == "Embedding":
                vocab_dim = _cap(shape[0] if len(shape) >= 1 else 64, 128)
                emb_dim = _cap(shape[1] if len(shape) >= 2 else 16, 32)
                mod = nn.Embedding(vocab_dim, emb_dim)
                nn.init.normal_(mod.weight, mean=0.0, std=0.05)
                setattr(parent, leaf, mod)
                if self._embed_name is None:
                    self._embed_name = target.name
                    self._synth_hidden = emb_dim
            elif target.module_type == "Linear":
                is_head = target.role == "lm_head"
                out_f = _cap(shape[0] if len(shape) >= 1 else 16, 128 if is_head else 32)
                in_f = _cap(shape[1] if len(shape) >= 2 else 16, 32)
                mod = nn.Linear(in_f, out_f, bias=False)
                nn.init.normal_(mod.weight, mean=0.0, std=0.05)
                setattr(parent, leaf, mod)
                if is_head and self._lm_head_name is None:
                    self._lm_head_name = target.name
                else:
                    self._exec_targets.append((target.name, "Linear"))
            elif target.module_type == "Conv1d":
                out_c = _cap(shape[0] if len(shape) >= 1 else 16, 32)
                in_c_pg = _cap(shape[1] if len(shape) >= 2 else 1, 32)
                k_size = _cap(shape[2] if len(shape) >= 3 else 3, 4)
                groups = out_c if in_c_pg == 1 else 1
                in_c = out_c if groups == out_c else in_c_pg
                mod = nn.Conv1d(in_c, out_c, kernel_size=k_size, padding=k_size // 2, groups=groups, bias=False)
                nn.init.normal_(mod.weight, mean=0.0, std=0.05)
                setattr(parent, leaf, mod)
                self._exec_targets.append((target.name, "Conv1d"))
            elif target.module_type == "FusedExpert":
                n_exp = _cap(shape[0] if len(shape) >= 1 else 2, 4)
                out_f = _cap(shape[1] if len(shape) >= 2 else 16, 32)
                in_f = _cap(shape[2] if len(shape) >= 3 else 16, 32)
                param = nn.Parameter(torch.randn(n_exp, out_f, in_f) * 0.05)
                parent.register_parameter(leaf, param)
                self._exec_targets.append((target.name, "FusedExpert"))
            else:
                capped = tuple(_cap(d, 32) for d in (shape or [16]))
                param = nn.Parameter(torch.randn(*capped) * 0.05)
                parent.register_parameter(leaf, param)
                self._exec_targets.append((target.name, "Param"))

        if self._embed_name is None:
            self._fallback_embed = nn.Embedding(128, self._synth_hidden)
        else:
            self._fallback_embed = None

        if self._lm_head_name is None:
            self._fallback_head = nn.Linear(self._synth_hidden, 128, bias=False)
        else:
            self._fallback_head = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._embed_name is not None:
            emb = self.get_submodule(self._embed_name)
            vocab = emb.weight.shape[0]
            h = emb(input_ids % vocab)
        else:
            assert self._fallback_embed is not None
            h = self._fallback_embed(input_ids % 128)
        h = _adapt_last_dim(h, self._synth_hidden)

        seq_len = h.shape[1]
        for fqn, kind in self._exec_targets:
            if kind == "Linear":
                lin = self.get_submodule(fqn)
                y = lin(_adapt_last_dim(h, lin.weight.shape[1]))
                h = h + 0.05 * torch.tanh(_adapt_last_dim(y, self._synth_hidden))
            elif kind == "Conv1d":
                conv = self.get_submodule(fqn)
                in_c = conv.in_channels  # type: ignore[attr-defined]
                x = _adapt_last_dim(h, in_c).transpose(1, 2)
                y = conv(x)[..., :seq_len].transpose(1, 2)
                h = h + 0.05 * torch.tanh(_adapt_last_dim(y, self._synth_hidden))
            elif kind == "FusedExpert":
                w3d = self.get_parameter(fqn)
                w2d = w3d.mean(dim=0)
                y = F.linear(_adapt_last_dim(h, w2d.shape[1]), w2d)
                h = h + 0.05 * torch.tanh(_adapt_last_dim(y, self._synth_hidden))
            elif kind == "Param":
                p = self.get_parameter(fqn)
                h = h * (1.0 + 0.01 * torch.tanh(p.mean()))

        if self._lm_head_name is not None:
            head = self.get_submodule(self._lm_head_name)
            return head(_adapt_last_dim(h, head.weight.shape[1]))
        assert self._fallback_head is not None
        return self._fallback_head(h)


def build_synthetic_model_from_plan(plan: QuantPlan) -> nn.Module:
    """Build a tiny CPU PyTorch `nn.Module` matching `plan.model.targets` for live testing."""
    model = _SyntheticPlanModel(plan)
    model.eval()
    return model
