"""Track A: Pure PyTorch + Safetensors streaming RTN quantizer and bit-packer."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from autoamq_core.introspect import discover_safetensors_shards
from autoamq_core.ir import QuantPlan, QuantSpec, QuantTarget
from autoamq_core.proxy.rtn import quantize_weight_with_params
from autoamq_exporters.base import ExportResult
from autoamq_exporters.compressed_tensors.config_builder import (
    build_compressed_tensors_config,
    is_target_skipped,
    resolve_plan_assignments,
    resolve_spec,
)
from autoamq_exporters.compressed_tensors.validator import validate_vllm_compatibility

HAS_COMPRESSED_TENSORS = importlib.util.find_spec("compressed_tensors") is not None
_ct_pack_to_int32: Any = None
if HAS_COMPRESSED_TENSORS:
    try:
        from compressed_tensors.compressors.quantized_compressors.pack_quantized import (
            pack_to_int32 as _ct_pack_to_int32,
        )
    except ImportError:
        try:
            from compressed_tensors.compressors.pack_quantized.base import (
                pack_to_int32 as _ct_pack_to_int32,
            )
        except ImportError:
            _ct_pack_to_int32 = None

_FP16_MIN_SCALE = 1e-5

_FP4_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_VALUES = _FP4_MAGS + tuple(-v for v in _FP4_MAGS)

_TOKENIZER_EXACT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)


def _pack_3bit_to_int32(q: torch.Tensor) -> torch.Tensor:
    orig_cols = q.shape[-1]
    num_words = math.ceil(orig_cols * 3 / 32)
    pad_cols = (-orig_cols) % 32
    q_pad = F.pad(q, (0, pad_cols)) if pad_cols > 0 else q
    chunks = q_pad.reshape(*q.shape[:-1], -1, 32).to(torch.int64) & 0x7

    word0 = (chunks[..., 10] & 0x3) << 30
    for idx in range(10):
        word0 = word0 | (chunks[..., idx] << (3 * idx))

    word1 = ((chunks[..., 10] >> 2) & 0x1) | ((chunks[..., 21] & 0x1) << 31)
    for idx in range(10):
        word1 = word1 | (chunks[..., 11 + idx] << (1 + 3 * idx))

    word2 = (chunks[..., 21] >> 1) & 0x3
    for idx in range(10):
        word2 = word2 | (chunks[..., 22 + idx] << (2 + 3 * idx))

    words = torch.stack([word0, word1, word2], dim=-1).reshape(*q.shape[:-1], -1)
    return words[..., :num_words].to(torch.int32)


def _unpack_int32_to_3bit(packed: torch.Tensor, orig_cols: int) -> torch.Tensor:
    num_words = packed.shape[-1]
    pad_words = (-num_words) % 3
    p_pad = F.pad(packed, (0, pad_words)) if pad_words > 0 else packed
    chunks = p_pad.reshape(*packed.shape[:-1], -1, 3).to(torch.int64)
    w0, w1, w2 = chunks[..., 0], chunks[..., 1], chunks[..., 2]

    cols: list[torch.Tensor] = []
    for idx in range(10):
        cols.append((w0 >> (3 * idx)) & 0x7)
    cols.append(((w0 >> 30) & 0x3) | ((w1 & 0x1) << 2))
    for idx in range(10):
        cols.append((w1 >> (1 + 3 * idx)) & 0x7)
    cols.append(((w1 >> 31) & 0x1) | ((w2 & 0x3) << 1))
    for idx in range(10):
        cols.append((w2 >> (2 + 3 * idx)) & 0x7)

    unpacked = torch.stack(cols, dim=-1).reshape(*packed.shape[:-1], -1)
    return unpacked[..., :orig_cols].to(torch.int32)


def pack_int_to_int32(
    q: torch.Tensor,
    bits: int,
    packed_dim: int = -1,
) -> torch.Tensor:
    """Pack an unsigned integer tensor `[0, 2^bits - 1]` along `packed_dim` into `int32`."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit width {bits}; expected 2, 3, 4, or 8.")
    if q.ndim < 1:
        raise ValueError(f"Expected at least 1D tensor for packing, got shape {tuple(q.shape)}.")

    norm_dim = packed_dim if packed_dim >= 0 else q.ndim + packed_dim
    if norm_dim < 0 or norm_dim >= q.ndim:
        raise ValueError(f"packed_dim={packed_dim} out of range for tensor shape {tuple(q.shape)}.")

    q_work = q if norm_dim == q.ndim - 1 else torch.movedim(q, norm_dim, -1)

    if bits == 3:
        packed = _pack_3bit_to_int32(q_work)
    else:
        pack_factor = 32 // bits
        orig_cols = q_work.shape[-1]
        pad_cols = (-orig_cols) % pack_factor
        q_pad = F.pad(q_work, (0, pad_cols)) if pad_cols > 0 else q_work
        q_reshaped = q_pad.reshape(*q_work.shape[:-1], -1, pack_factor).to(torch.int64)
        mask = (1 << bits) - 1
        shifts = torch.arange(pack_factor, device=q_work.device, dtype=torch.int64) * bits
        packed = ((q_reshaped & mask) << shifts).sum(dim=-1).to(torch.int32)

    if norm_dim != q.ndim - 1:
        return torch.movedim(packed, -1, norm_dim)
    return packed


def unpack_int32_to_int(
    packed: torch.Tensor,
    bits: int,
    orig_cols: int,
    packed_dim: int = -1,
) -> torch.Tensor:
    """Unpack an `int32` packed tensor along `packed_dim` back to `[0, 2^bits - 1]`."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit width {bits}; expected 2, 3, 4, or 8.")
    if packed.ndim < 1:
        raise ValueError(
            f"Expected at least 1D tensor for unpacking, got shape {tuple(packed.shape)}."
        )

    norm_dim = packed_dim if packed_dim >= 0 else packed.ndim + packed_dim
    if norm_dim < 0 or norm_dim >= packed.ndim:
        raise ValueError(
            f"packed_dim={packed_dim} out of range for tensor shape {tuple(packed.shape)}."
        )

    p_work = packed if norm_dim == packed.ndim - 1 else torch.movedim(packed, norm_dim, -1)

    if bits == 3:
        unpacked = _unpack_int32_to_3bit(p_work, orig_cols)
    else:
        pack_factor = 32 // bits
        mask = (1 << bits) - 1
        shifts = torch.arange(pack_factor, device=p_work.device, dtype=torch.int64) * bits
        unpacked = ((p_work.to(torch.int64).unsqueeze(-1) >> shifts) & mask).reshape(
            *p_work.shape[:-1], -1
        )
        unpacked = unpacked[..., :orig_cols].to(torch.int32)

    if norm_dim != packed.ndim - 1:
        return torch.movedim(unpacked, -1, norm_dim)
    return unpacked


def _call_ct_pack_to_int32(q_uint8: torch.Tensor, bits: int, packed_dim: int) -> torch.Tensor:
    sig = inspect.signature(_ct_pack_to_int32)
    params = sig.parameters
    if "packed_dim" in params:
        return _ct_pack_to_int32(q_uint8, bits, packed_dim=packed_dim)
    if len(params) >= 3:
        return _ct_pack_to_int32(q_uint8, bits, packed_dim)
    if packed_dim not in (1, q_uint8.ndim - 1):
        raise ValueError("Installed compressed_tensors.pack_to_int32 does not accept packed_dim.")
    return _ct_pack_to_int32(q_uint8, bits)


def _pack_with_ct_or_fallback(
    q_unsigned: torch.Tensor,
    bits: int,
    packed_dim: int = -1,
) -> torch.Tensor:
    """Delegate int32 packing to `compressed_tensors.pack_to_int32` when available."""
    norm_dim = packed_dim if packed_dim >= 0 else q_unsigned.ndim + packed_dim
    if HAS_COMPRESSED_TENSORS and _ct_pack_to_int32 is not None and bits in (2, 4, 8):
        try:
            q_uint8 = q_unsigned.to(torch.uint8)
            if q_uint8.ndim == 2 and norm_dim in (0, 1):
                return _call_ct_pack_to_int32(q_uint8, bits, norm_dim)
            moved = torch.movedim(q_uint8, norm_dim, -1)
            orig_leading = moved.shape[:-1]
            flat_2d = moved.reshape(-1, moved.shape[-1])
            packed_2d = _call_ct_pack_to_int32(flat_2d, bits, 1)
            packed_moved = packed_2d.reshape(*orig_leading, packed_2d.shape[-1])
            return torch.movedim(packed_moved, -1, norm_dim)
        except (ValueError, TypeError, RuntimeError, NotImplementedError):
            pass

    return pack_int_to_int32(q_unsigned, bits, packed_dim=packed_dim)


def _scale_torch_dtype(spec: QuantSpec) -> torch.dtype:
    mapping: dict[str, torch.dtype] = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "e8m0": torch.uint8,
    }
    if spec.scale_dtype == "fp8_e4m3":
        return getattr(torch, "float8_e4m3fn", torch.uint8)
    if spec.scale_dtype is None:
        return torch.float16
    return mapping[spec.scale_dtype]


def _clamp_fp16_scale(scale: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    if scale_dtype == torch.float16:
        return scale.clamp(min=_FP16_MIN_SCALE)
    return scale


def _pack_fp4_values_to_nibbles(q_fp: torch.Tensor) -> torch.Tensor:
    """Encode quantized FP4 E2M1 float grid values into packed `uint8` nibble pairs."""
    mags = torch.tensor(_FP4_MAGS, dtype=torch.float32, device=q_fp.device)
    orig_cols = q_fp.shape[-1]
    sign = (q_fp < 0).to(torch.uint8)
    ax = q_fp.abs().clamp(max=6.0)
    mag_idx = torch.argmin((ax.unsqueeze(-1) - mags).abs(), dim=-1).to(torch.uint8)
    codes = torch.where(mag_idx == 0, torch.zeros_like(mag_idx), (sign << 3) | mag_idx)

    if orig_cols % 2 != 0:
        codes = F.pad(codes, (0, 1))
    pairs = codes.reshape(*codes.shape[:-1], -1, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)


def unpack_uint8_to_fp4(packed: torch.Tensor, orig_cols: int) -> torch.Tensor:
    """Unpack `uint8` FP4 nibble pairs back to float32 E2M1 values."""
    low = (packed & 0x0F).to(torch.long)
    high = ((packed >> 4) & 0x0F).to(torch.long)
    codes = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)[..., :orig_cols]
    lut = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=packed.device)
    return lut[codes]


def quantize_and_pack_tensor(weight: torch.Tensor, spec: QuantSpec) -> dict[str, torch.Tensor]:
    """Quantize and bit-pack a single weight tensor according to `spec`."""
    if spec.is_unquantized:
        return {"weight": weight}

    fmt = spec.compressed_tensors_format()
    orig_shape = list(weight.shape)
    weight_shape = torch.tensor(orig_shape, dtype=torch.int32)
    scale_dtype = _scale_torch_dtype(spec)

    q_val, scale, zp = quantize_weight_with_params(weight, spec)

    if fmt == "pack-quantized":
        bits = spec.weight_bits
        scale_clamped = _clamp_fp16_scale(scale, scale_dtype)
        if spec.weight_symmetric:
            offset = 1 << (bits - 1)
            q_unsigned = q_val.to(torch.int32) + offset
            return {
                "weight_packed": _pack_with_ct_or_fallback(q_unsigned, bits, packed_dim=-1),
                "weight_scale": scale_clamped.to(scale_dtype),
                "weight_shape": weight_shape,
            }

        q_unsigned = q_val.to(torch.int32)
        if zp is None:
            raise ValueError(f"Asymmetric QuantSpec '{spec.id}' did not return a zero_point.")
        zp_packed_dim = -2 if zp.ndim >= 2 else -1
        return {
            "weight_packed": _pack_with_ct_or_fallback(q_unsigned, bits, packed_dim=-1),
            "weight_scale": scale_clamped.to(scale_dtype),
            "weight_zero_point": _pack_with_ct_or_fallback(
                zp.to(torch.int32), bits, packed_dim=zp_packed_dim
            ),
            "weight_shape": weight_shape,
        }

    if fmt == "int-quantized":
        scale_clamped = _clamp_fp16_scale(scale, scale_dtype)
        return {
            "weight": q_val.clamp(-128, 127).to(torch.int8),
            "weight_scale": scale_clamped.to(scale_dtype),
        }

    if fmt == "float-quantized":
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        w_fp8 = q_val.to(fp8_dtype) if fp8_dtype is not None else q_val.to(torch.uint8)
        scale_clamped = _clamp_fp16_scale(scale, scale_dtype)
        return {
            "weight": w_fp8,
            "weight_scale": scale_clamped.to(scale_dtype),
        }

    if fmt == "nvfp4-pack-quantized":
        amax_global = weight.detach().to(torch.float32).abs().max()
        raw_max_scale = (amax_global / 6.0).clamp(min=1e-12)
        global_scale_val = (raw_max_scale / 448.0).clamp(min=1e-12)
        global_scale = torch.tensor(
            [global_scale_val.item()], dtype=torch.float32, device=weight.device
        )

        block_scale_f32 = (scale / global_scale_val).clamp(min=1e-12, max=448.0)
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        block_scale_stored = (
            block_scale_f32.to(fp8_dtype)
            if fp8_dtype is not None
            else block_scale_f32.to(torch.uint8)
        )
        packed = _pack_fp4_values_to_nibbles(q_val)
        return {
            "weight_packed": packed,
            "weight_scale": block_scale_stored,
            "weight_shape": weight_shape,
            "weight_global_scale": global_scale,
        }

    if fmt == "mxfp4-pack-quantized":
        exp = torch.round(torch.log2(scale.clamp(min=2.0**-127))).clamp(-127, 127).to(torch.int32)
        e8m0_code = (exp + 127).to(torch.uint8)
        packed = _pack_fp4_values_to_nibbles(q_val)
        return {
            "weight_packed": packed,
            "weight_scale": e8m0_code,
            "weight_shape": weight_shape,
        }

    raise ValueError(f"Unsupported compressed-tensors format '{fmt}' for spec '{spec.id}'.")


def _has_existing_checkpoint_files(dst_dir: Path) -> bool:
    if not dst_dir.exists():
        return False
    if (dst_dir / "model.safetensors.index.json").exists() or (dst_dir / "config.json").exists():
        return True
    return any(dst_dir.glob("*.safetensors"))


def _read_safetensors_manifest(shards: list[Path]) -> dict[str, list[int]]:
    """Read tensor names and shapes from safetensors shards without loading weights."""
    tensor_shapes: dict[str, list[int]] = {}
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key not in tensor_shapes:
                    tensor_shapes[key] = list(reader.get_slice(key).get_shape())
    return tensor_shapes


def _resolve_target_tensor_key(
    target: QuantTarget,
    tensor_shapes: dict[str, list[int]],
    tie_word_embeddings: bool,
) -> tuple[str | None, str]:
    """Resolve the source safetensors key for `target`, returning `(found_key, expected_key)`."""
    if target.module_type in ("FusedExpert", "Param"):
        expected = target.name
        if expected in tensor_shapes:
            return expected, expected
        return None, expected

    expected = target.name if target.name.endswith(".weight") else f"{target.name}.weight"
    if expected in tensor_shapes:
        return expected, expected
    if target.name in tensor_shapes:
        return target.name, expected

    tied_to = target.extra.get("tied_to")
    if isinstance(tied_to, str) and tied_to:
        tied_candidates = (
            [tied_to] if tied_to.endswith(".weight") else [f"{tied_to}.weight", tied_to]
        )
        for cand in tied_candidates:
            if cand in tensor_shapes:
                return cand, expected

    is_lm_head = (
        target.role == "lm_head"
        or target.name == "lm_head"
        or target.name.endswith(".lm_head")
    )
    if tie_word_embeddings and is_lm_head:
        for cand in ("model.embed_tokens.weight", "embed_tokens.weight"):
            if cand in tensor_shapes:
                return cand, expected

    return None, expected


def _validate_source_checkpoint(
    plan: QuantPlan,
    tensor_shapes: dict[str, list[int]],
    tie_word_embeddings: bool,
) -> None:
    """Verify every QuantPlan target exists in source safetensors with matching shape."""
    errors: list[str] = []
    for target in plan.model.targets:
        resolved_key, expected_key = _resolve_target_tensor_key(
            target, tensor_shapes, tie_word_embeddings
        )
        if resolved_key is None:
            errors.append(
                f"missing '{expected_key}' for target '{target.name}' "
                f"(expected shape {list(target.shape)})"
            )
            continue
        actual_shape = tensor_shapes[resolved_key]
        expected_shape = list(target.shape)
        if expected_shape and actual_shape != expected_shape:
            errors.append(
                f"shape mismatch for target '{target.name}' (tensor '{resolved_key}'): "
                f"expected {expected_shape}, got {actual_shape}"
            )

    if errors:
        raise ValueError(
            "Source checkpoint verification failed against QuantPlan: " + "; ".join(errors)
        )


def _build_quantized_target_map(
    plan: QuantPlan,
    solution_id: str | None,
) -> dict[str, QuantSpec]:
    assignments = resolve_plan_assignments(plan, solution_id)
    target_map: dict[str, QuantSpec] = {}
    for target in plan.model.targets:
        if is_target_skipped(plan, target):
            continue
        spec_id = assignments.get(target.name)
        if spec_id is None:
            continue
        spec = resolve_spec(plan, spec_id)
        if spec is None or spec.is_unquantized:
            continue
        target_map[target.name] = spec
    return target_map


def _map_packed_keys(
    tensor_name: str, packed_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    mapped: dict[str, torch.Tensor] = {}
    for suffix, val in packed_dict.items():
        if suffix == "weight":
            mapped[tensor_name] = val
        else:
            # Replace leading "weight" (e.g. "weight_packed" -> "<tensor_name>_packed")
            mapped[f"{tensor_name}{suffix[6:]}"] = val
    return mapped


def _copy_auxiliary_files(model_path: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    if model_path.resolve() == output_dir.resolve():
        return copied

    candidates: list[Path] = []
    candidates.extend(sorted(model_path.glob("tokenizer*")))
    for fname in _TOKENIZER_EXACT_FILES:
        p = model_path / fname
        if p.is_file() and p not in candidates:
            candidates.append(p)

    for src in candidates:
        if src.is_file():
            dst = output_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    return copied


class StreamingRTNPacker:
    """Streaming safetensors quantizer & bit-packer for vLLM `compressed-tensors`."""

    def pack(
        self,
        plan: QuantPlan,
        model_path: str | Path,
        output_dir: str | Path,
        solution_id: str | None = None,
        max_shard_size_bytes: int = 4 * 1024**3,
        overwrite: bool = False,
    ) -> ExportResult:
        """Stream tensors from `model_path`, quantize/pack in-flight, and write to `output_dir`."""
        src_dir = Path(model_path)
        dst_dir = Path(output_dir)

        if src_dir.resolve() == dst_dir.resolve():
            raise ValueError("Source model directory and output directory cannot be the same.")

        if dst_dir.exists() and not overwrite and _has_existing_checkpoint_files(dst_dir):
            raise FileExistsError(
                f"Output directory '{dst_dir}' already contains checkpoint files. "
                "Pass overwrite=True to replace."
            )

        issues = validate_vllm_compatibility(plan, solution_id)
        errors = [issue for issue in issues if issue.severity == "error"]
        if errors:
            summary = "; ".join(f"[{e.code}] {e.message}" for e in errors)
            raise ValueError(f"QuantPlan failed vLLM compatibility validation: {summary}")

        quant_config = build_compressed_tensors_config(plan, solution_id)
        target_specs = _build_quantized_target_map(plan, solution_id)
        shards = discover_safetensors_shards(src_dir)

        src_config_path = src_dir / "config.json"
        if src_config_path.is_file():
            model_config: dict[str, Any] = json.loads(
                src_config_path.read_text(encoding="utf-8")
            )
        else:
            model_config = dict(plan.model.config_snapshot)
        tie_word_embeddings = bool(model_config.get("tie_word_embeddings", False))

        tensor_shapes = _read_safetensors_manifest(shards)
        _validate_source_checkpoint(plan, tensor_shapes, tie_word_embeddings=tie_word_embeddings)

        parent_dir = dst_dir.resolve().parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        files_written: list[str] = []

        with tempfile.TemporaryDirectory(
            dir=parent_dir,
            prefix=f".{dst_dir.name}.tmp.",
        ) as tmp_dir_str:
            stage_dir = Path(tmp_dir_str)
            current_tensors: dict[str, torch.Tensor] = {}
            current_bytes = 0
            temp_shards: list[tuple[Path, list[str], int]] = []
            seen_tensors: set[str] = set()
            expected_output_keys: set[str] = set()

            def _flush_shard() -> None:
                nonlocal current_tensors, current_bytes
                if not current_tensors:
                    return
                shard_idx = len(temp_shards) + 1
                tmp_path = stage_dir / f"model-shard-{shard_idx:05d}.safetensors"
                save_file(current_tensors, str(tmp_path), metadata={"format": "pt"})
                temp_shards.append((tmp_path, list(current_tensors.keys()), current_bytes))
                current_tensors = {}
                current_bytes = 0

            for shard_path in shards:
                with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
                    for tensor_name in reader.keys():
                        if tensor_name in seen_tensors:
                            continue
                        seen_tensors.add(tensor_name)

                        tensor = reader.get_tensor(tensor_name)
                        target_fqn = (
                            tensor_name[:-7] if tensor_name.endswith(".weight") else tensor_name
                        )
                        spec = target_specs.get(target_fqn)
                        if spec is not None:
                            packed_parts = _map_packed_keys(
                                tensor_name, quantize_and_pack_tensor(tensor, spec)
                            )
                        else:
                            packed_parts = {tensor_name: tensor}

                        expected_output_keys.update(packed_parts.keys())
                        part_bytes = sum(t.numel() * t.element_size() for t in packed_parts.values())
                        if (
                            current_tensors
                            and current_bytes + part_bytes > max_shard_size_bytes
                        ):
                            _flush_shard()

                        current_tensors.update(packed_parts)
                        current_bytes += part_bytes

            _flush_shard()

            staged_relative_names: list[str] = []
            staged_shards: list[Path] = []
            num_shards = len(temp_shards)
            if num_shards == 1:
                tmp_path, _, _ = temp_shards[0]
                final_stage_path = stage_dir / "model.safetensors"
                tmp_path.replace(final_stage_path)
                staged_shards.append(final_stage_path)
                staged_relative_names.append("model.safetensors")
            elif num_shards > 1:
                weight_map: dict[str, str] = {}
                total_size = 0
                for idx, (tmp_path, keys, shard_bytes) in enumerate(temp_shards, start=1):
                    final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
                    final_stage_path = stage_dir / final_name
                    tmp_path.replace(final_stage_path)
                    staged_shards.append(final_stage_path)
                    staged_relative_names.append(final_name)
                    total_size += shard_bytes
                    for k in keys:
                        weight_map[k] = final_name

                index_path = stage_dir / "model.safetensors.index.json"
                index_payload = {
                    "metadata": {"total_size": total_size},
                    "weight_map": weight_map,
                }
                index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
                staged_relative_names.append("model.safetensors.index.json")

            # Verify staged shard manifest covers all expected output tensors before commit
            written_keys: set[str] = set()
            for shard_file in staged_shards:
                with safe_open(str(shard_file), framework="pt", device="cpu") as reader:
                    written_keys.update(reader.keys())
            missing_written = expected_output_keys - written_keys
            if missing_written:
                raise RuntimeError(
                    "Staged checkpoint verification failed; missing output tensors: "
                    f"{sorted(missing_written)}"
                )

            staged_model_config = dict(model_config)
            staged_model_config["quantization_config"] = quant_config
            stage_config_path = stage_dir / "config.json"
            stage_config_path.write_text(
                json.dumps(staged_model_config, indent=2), encoding="utf-8"
            )
            staged_relative_names.append("config.json")

            copied_aux = _copy_auxiliary_files(src_dir, stage_dir)
            for aux_path in copied_aux:
                staged_relative_names.append(Path(aux_path).name)

            # Commit staged artifacts atomically into dst_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            if overwrite:
                for stale_shard in dst_dir.glob("*.safetensors"):
                    if stale_shard.is_file():
                        stale_shard.unlink()
                stale_index = dst_dir / "model.safetensors.index.json"
                if stale_index.is_file():
                    stale_index.unlink()

            for rel_name in staged_relative_names:
                final_dst = dst_dir / rel_name
                (stage_dir / rel_name).replace(final_dst)
                files_written.append(str(final_dst))

        return ExportResult(
            backend="compressed-tensors",
            output_dir=str(dst_dir),
            config_dict=quant_config,
            issues=issues,
            files_written=files_written,
        )
