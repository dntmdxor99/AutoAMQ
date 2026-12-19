"""On-the-Fly RTN fake-quantization (Pure PyTorch + optional Triton CUDA kernels)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F

from autoamq_core.ir.specs import QuantSpec
from autoamq_core.proxy.triton_rtn import (
    _try_triton_activation,
    _try_triton_weight,
    is_triton_available,
    triton_fake_quant_activation,
    triton_fake_quant_weight,
)

RTNBackend = Literal["auto", "triton", "pytorch"]
RTNKernelFn = Callable[..., torch.Tensor]
_RTN_KERNEL_REGISTRY: dict[str, RTNKernelFn] = {}

_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN_NORMAL = 2.0**-6  # 0.015625
_FP8_E4M3_MIN_SUBNORMAL = 2.0**-9  # 1 / 512

_FP4_E2M1_MAX = 6.0
_FP4_E2M1_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def register_rtn_kernel(name: str, fn: RTNKernelFn) -> None:
    """Register a custom RTN kernel hook (e.g., Triton/CUDA plugin for v1.1+)."""
    if not name:
        raise ValueError("Kernel name must be a non-empty string.")
    if not callable(fn):
        raise TypeError(f"Kernel '{name}' must be callable.")
    _RTN_KERNEL_REGISTRY[name] = fn


def get_rtn_kernel(name: str) -> RTNKernelFn | None:
    """Retrieve a registered RTN kernel hook by name, or None if not registered."""
    return _RTN_KERNEL_REGISTRY.get(name)


def _resolve_backend(backend: str) -> RTNBackend:
    resolved = (
        os.environ.get("AUTOAMQ_RTN_BACKEND", "auto").lower()
        if backend == "auto"
        else backend.lower()
    )
    if resolved not in ("auto", "triton", "pytorch"):
        raise ValueError(
            f"Unsupported RTN backend '{resolved}'. Expected 'auto', 'triton', or 'pytorch'."
        )
    return resolved  # type: ignore[return-value]


def _masked_abs_max(grouped: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """Compute per-group absolute max ignoring padded tail elements when `valid_mask` is set."""
    abs_grouped = grouped.abs()
    if valid_mask is not None:
        abs_grouped = torch.where(valid_mask, abs_grouped, torch.zeros_like(abs_grouped))
    return abs_grouped.amax(dim=-1, keepdim=True)


def _mse_grid_search(
    grouped: torch.Tensor,
    valid_mask: torch.Tensor | None,
    eval_step: Callable[[torch.Tensor], tuple[torch.Tensor, tuple[torch.Tensor, ...]]],
) -> tuple[torch.Tensor, ...]:
    """Run 16-step 1D MSE clipping grid search and return best per-group parameters."""
    best_params: tuple[torch.Tensor, ...] | None = None
    best_mse = torch.full(
        (grouped.shape[0],), float("inf"), device=grouped.device, dtype=torch.float32
    )
    denom = valid_mask.sum(dim=-1).clamp(min=1) if valid_mask is not None else grouped.shape[-1]
    for alpha in torch.linspace(0.70, 1.00, steps=16, device=grouped.device, dtype=torch.float32):
        deq, params = eval_step(alpha)
        err = (grouped - deq) ** 2
        if valid_mask is not None:
            err = torch.where(valid_mask, err, torch.zeros_like(err))
        mse = err.sum(dim=-1) / denom
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        if best_params is None:
            best_params = params
        else:
            best_params = tuple(
                torch.where(better.unsqueeze(-1), new_p, old_p)
                for new_p, old_p in zip(params, best_params)
            )
    assert best_params is not None
    return best_params


def _quantize_fp8_e4m3_values(x: torch.Tensor) -> torch.Tensor:
    """Simulate finite FP8 E4M3fn rounding on scaled values in [-448, 448]."""
    clamped = x.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return clamped.to(torch.float8_e4m3fn).to(torch.float32)
        except (RuntimeError, TypeError):
            pass

    signs = torch.sign(clamped)
    abs_x = clamped.abs()
    is_subnormal = abs_x < _FP8_E4M3_MIN_NORMAL

    safe_abs = torch.clamp(abs_x, min=_FP8_E4M3_MIN_NORMAL)
    exp = torch.floor(torch.log2(safe_abs)).clamp(-6.0, 8.0)
    normal_step = torch.pow(2.0, exp - 3.0)
    q_normal = torch.round(abs_x / normal_step) * normal_step

    q_subnormal = torch.round(abs_x / _FP8_E4M3_MIN_SUBNORMAL) * _FP8_E4M3_MIN_SUBNORMAL
    q_mag = torch.where(is_subnormal, q_subnormal, q_normal).clamp(max=_FP8_E4M3_MAX)
    return signs * q_mag


def _quantize_fp4_e2m1_values(x: torch.Tensor) -> torch.Tensor:
    """Snap scaled values to the exact signed FP4 E2M1 grid."""
    grid = torch.tensor(_FP4_E2M1_POS_GRID, device=x.device, dtype=torch.float32)
    signs = torch.sign(x)
    abs_x = x.abs()
    idx = (abs_x.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    return signs * grid[idx]


def _compute_fp_scale(
    grouped: torch.Tensor,
    bits: int,
    scale_dtype: str | None,
    clip_method: str,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-group scale for FP8 E4M3 or FP4 E2M1."""
    max_repr = _FP8_E4M3_MAX if bits == 8 else _FP4_E2M1_MAX
    abs_max = _masked_abs_max(grouped, valid_mask)

    if clip_method == "mse_grid" and bits == 8:

        def _fp8_step(alpha: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            cand_scale = ((abs_max * alpha) / max_repr).clamp(min=1e-5)
            deq = _quantize_fp8_e4m3_values(grouped / cand_scale) * cand_scale
            return deq, (cand_scale,)

        (scale,) = _mse_grid_search(grouped, valid_mask, _fp8_step)
        return scale

    if bits == 4 and scale_dtype == "e8m0":
        raw = (abs_max / _FP4_E2M1_MAX).clamp(min=2.0**-127)
        exp = torch.ceil(torch.log2(raw)).clamp(-127.0, 127.0)
        return torch.pow(2.0, exp)

    min_scale = 1e-5 if bits == 8 else 1e-12
    scale = (abs_max / max_repr).clamp(min=min_scale)
    if bits == 4 and scale_dtype == "fp8_e4m3":
        global_scale = (scale.amax() / _FP8_E4M3_MAX).clamp(min=1e-12)
        scale = _quantize_fp8_e4m3_values(scale / global_scale) * global_scale
        scale = scale.clamp(min=1e-12)
    return scale


def _quantize_grouped_int(
    grouped: torch.Tensor,
    bits: int,
    symmetric: bool,
    clip_method: str,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize and dequantize a 2D `(num_groups, group_size)` float32 tensor in INT format."""
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        abs_max = _masked_abs_max(grouped, valid_mask)

        if clip_method == "mse_grid":

            def _sym_step(alpha: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
                cand_scale = ((abs_max * alpha) / qmax).clamp(min=1e-5)
                q_cand = torch.clamp(torch.round(grouped / cand_scale), qmin, qmax)
                return q_cand * cand_scale, (cand_scale,)

            (scale,) = _mse_grid_search(grouped, valid_mask, _sym_step)
        else:
            scale = (abs_max / qmax).clamp(min=1e-5)

        q = torch.clamp(torch.round(grouped / scale), qmin, qmax)
        return q.to(torch.int32), scale, None, q * scale

    qmin = 0
    qmax = (1 << bits) - 1
    if valid_mask is not None:
        pos_inf = torch.full_like(grouped, float("inf"))
        neg_inf = torch.full_like(grouped, float("-inf"))
        w_min = torch.where(valid_mask, grouped, pos_inf).amin(dim=-1, keepdim=True)
        w_max = torch.where(valid_mask, grouped, neg_inf).amax(dim=-1, keepdim=True)
        w_min = torch.where(torch.isfinite(w_min), w_min, torch.zeros_like(w_min))
        w_max = torch.where(torch.isfinite(w_max), w_max, torch.zeros_like(w_max))
    else:
        w_min = grouped.amin(dim=-1, keepdim=True)
        w_max = grouped.amax(dim=-1, keepdim=True)

    # Guard constant non-zero blocks by anchoring 0 into range
    is_const = (w_max - w_min) < 1e-12
    w_min = torch.where(is_const, torch.minimum(w_min, torch.zeros_like(w_min)), w_min)
    w_max = torch.where(is_const, torch.maximum(w_max, torch.zeros_like(w_max)), w_max)

    def _asym_params(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        span = (hi - lo).clamp(min=1e-5)
        sc = (span / qmax).clamp(min=1e-5)
        zp = torch.clamp(torch.round(-lo / sc), qmin, qmax)
        return sc, zp

    if clip_method == "mse_grid":
        mid = 0.5 * (w_min + w_max)
        half_span = 0.5 * (w_max - w_min)

        def _asym_step(alpha: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            cand_sc, cand_zp = _asym_params(mid - half_span * alpha, mid + half_span * alpha)
            q_cand = torch.clamp(torch.round(grouped / cand_sc + cand_zp), qmin, qmax)
            return (q_cand - cand_zp) * cand_sc, (cand_sc, cand_zp)

        scale, zero_point = _mse_grid_search(grouped, valid_mask, _asym_step)
    else:
        scale, zero_point = _asym_params(w_min, w_max)

    q = torch.clamp(torch.round(grouped / scale + zero_point), qmin, qmax)
    return q.to(torch.int32), scale, zero_point.to(torch.int32), (q - zero_point) * scale


def _quantize_grouped_fp(
    grouped: torch.Tensor,
    bits: int,
    scale_dtype: str | None,
    clip_method: str,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize and dequantize a 2D `(num_groups, group_size)` float32 tensor in FP8/FP4 format."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported floating-point quantization bits={bits}; expected 4 or 8.")
    scale = _compute_fp_scale(grouped, bits, scale_dtype, clip_method, valid_mask=valid_mask)
    scaled = grouped / scale
    q_fp = _quantize_fp8_e4m3_values(scaled) if bits == 8 else _quantize_fp4_e2m1_values(scaled)
    return q_fp, scale, None, q_fp * scale


def _reshape_for_group_or_channel(
    tensor: torch.Tensor,
    group_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None, int, tuple[int, ...], int]:
    """Reshape arbitrary tensor into `(num_groups, group_elems)` with optional tail mask."""
    orig_shape = tuple(tensor.shape)
    fp32 = tensor.detach().to(torch.float32)

    if group_size is not None:
        last_dim = orig_shape[-1] if orig_shape else 1
        if not orig_shape:
            fp32 = fp32.unsqueeze(0)
        pad_len = (group_size - (last_dim % group_size)) % group_size
        if pad_len > 0:
            padded = F.pad(fp32, (0, pad_len), mode="constant", value=0.0)
            mask_row = torch.cat(
                [
                    torch.ones(last_dim, device=fp32.device, dtype=torch.bool),
                    torch.zeros(pad_len, device=fp32.device, dtype=torch.bool),
                ]
            )
            num_rows = padded.numel() // (last_dim + pad_len)
            mask = mask_row.unsqueeze(0).expand(num_rows, -1).reshape(-1, group_size)
        else:
            padded = fp32
            mask = None
        return padded.reshape(-1, group_size), mask, pad_len, orig_shape, group_size

    # Per-channel along all leading dimensions (*orig_shape[:-1], orig_shape[-1])
    grouped = fp32.reshape(1, -1) if fp32.ndim <= 1 else fp32.reshape(-1, orig_shape[-1])
    return grouped, None, 0, orig_shape, 0


def _unshape_from_group_or_channel(
    tensor_2d: torch.Tensor,
    pad_len: int,
    orig_shape: tuple[int, ...],
    group_size: int,
) -> torch.Tensor:
    """Restore `(num_groups, group_elems)` back to `orig_shape` (unpadding last dim if needed)."""
    if not orig_shape:
        return tensor_2d.reshape(())
    if group_size > 0:
        last_dim = orig_shape[-1]
        restored = tensor_2d.reshape((*orig_shape[:-1], last_dim + pad_len))
        return restored[..., :last_dim] if pad_len > 0 else restored
    return tensor_2d.reshape(orig_shape)


def _quantize_weight_grouped(
    weight: torch.Tensor,
    spec: QuantSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int, tuple[int, ...], int]:
    """Shared grouping and INT/FP quantization dispatch for weight tensors."""
    eff_group_size = spec.weight_group_size
    if spec.weight_dtype == "fp" and spec.weight_bits == 4 and eff_group_size is None:
        eff_group_size = 32 if spec.scale_dtype == "e8m0" else 16

    grouped, valid_mask, pad_len, orig_shape, gsize = _reshape_for_group_or_channel(
        weight, eff_group_size
    )
    if spec.weight_dtype == "int":
        q_2d, scale_2d, zp_2d, deq_2d = _quantize_grouped_int(
            grouped,
            bits=spec.weight_bits,
            symmetric=spec.weight_symmetric,
            clip_method=spec.clip_method,
            valid_mask=valid_mask,
        )
    elif spec.weight_dtype == "fp":
        q_2d, scale_2d, zp_2d, deq_2d = _quantize_grouped_fp(
            grouped,
            bits=spec.weight_bits,
            scale_dtype=spec.scale_dtype,
            clip_method=spec.clip_method,
            valid_mask=valid_mask,
        )
    else:
        raise ValueError(f"Unsupported weight_dtype '{spec.weight_dtype}' in QuantSpec '{spec.id}'.")
    return q_2d, scale_2d, zp_2d, deq_2d, pad_len, orig_shape, gsize


def quantize_weight_with_params(
    weight: torch.Tensor,
    spec: QuantSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a weight tensor and return `(q_values, scale, zero_point)`."""
    if spec.weight_dtype in ("bf16", "fp16"):
        target_dtype = torch.bfloat16 if spec.weight_dtype == "bf16" else torch.float16
        unit_scale = torch.ones((1,), dtype=torch.float32, device=weight.device)
        return weight.detach().to(target_dtype), unit_scale, None

    q_2d, scale_2d, zp_2d, _, pad_len, orig_shape, gsize = _quantize_weight_grouped(weight, spec)
    q_restored = _unshape_from_group_or_channel(q_2d, pad_len, orig_shape, gsize)
    if gsize > 0 and orig_shape:
        scale_shape = (*orig_shape[:-1], math.ceil(orig_shape[-1] / gsize))
        return (
            q_restored,
            scale_2d.reshape(scale_shape),
            zp_2d.reshape(scale_shape) if zp_2d is not None else None,
        )
    if len(orig_shape) >= 2:
        scale_shape = (*orig_shape[:-1], 1)
        return (
            q_restored,
            scale_2d.reshape(scale_shape),
            zp_2d.reshape(scale_shape) if zp_2d is not None else None,
        )
    return q_restored, scale_2d, zp_2d


def rtn_fake_quant_weight(
    weight: torch.Tensor,
    spec: QuantSpec,
    out: torch.Tensor | None = None,
    backend: RTNBackend = "auto",
) -> torch.Tensor:
    """Apply On-the-Fly RTN fake-quantization to a weight tensor (Triton CUDA or PyTorch)."""
    if out is not None and tuple(out.shape) != tuple(weight.shape):
        raise ValueError(
            f"Scratch buffer shape {tuple(out.shape)} does not match weight shape {tuple(weight.shape)}."
        )

    custom_kernel = get_rtn_kernel(spec.id)
    if custom_kernel is not None:
        return custom_kernel(weight, spec, out=out)

    resolved_backend = _resolve_backend(backend)
    if resolved_backend == "triton":
        return triton_fake_quant_weight(weight, spec, out=out)
    if resolved_backend == "auto" and weight.is_cuda and is_triton_available():
        try:
            triton_res = _try_triton_weight(weight, spec, out=out)
            if triton_res is not None:
                return triton_res
        except Exception:
            pass

    target_out_dtype = out.dtype if out is not None else weight.dtype

    if spec.is_unquantized or spec.weight_dtype in ("bf16", "fp16"):
        cast_dtype = torch.bfloat16 if spec.weight_dtype == "bf16" else torch.float16
        res = weight.to(cast_dtype).to(target_out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res.clone() if res.data_ptr() == weight.data_ptr() else res

    _, _, _, dequant_2d, pad_len, orig_shape, gsize = _quantize_weight_grouped(weight, spec)
    restored = _unshape_from_group_or_channel(dequant_2d, pad_len, orig_shape, gsize).to(
        target_out_dtype
    )
    if out is not None:
        out.copy_(restored)
        return out
    return restored


def rtn_fake_quant_activation(
    x: torch.Tensor,
    spec: QuantSpec,
    backend: RTNBackend = "auto",
) -> torch.Tensor:
    """Apply dynamic On-the-Fly RTN fake-quantization to an activation tensor."""
    if spec.act_dtype == "none" or spec.act_bits >= 16:
        return x

    resolved_backend = _resolve_backend(backend)
    if resolved_backend == "triton":
        return triton_fake_quant_activation(x, spec)
    if resolved_backend == "auto" and x.is_cuda and is_triton_available():
        try:
            triton_res = _try_triton_activation(x, spec)
            if triton_res is not None:
                return triton_res
        except Exception:
            pass

    orig_dtype = x.dtype
    orig_shape = tuple(x.shape)
    fp32 = x.to(torch.float32)

    if spec.act_granularity == "per_tensor":
        grouped, valid_mask, pad_len, gsize = fp32.reshape(1, -1), None, 0, 0
    elif spec.act_granularity == "per_token":
        last_dim = orig_shape[-1] if orig_shape else 1
        grouped, valid_mask, pad_len, gsize = fp32.reshape(-1, last_dim), None, 0, 0
    elif spec.act_granularity == "per_group":
        group_size = spec.act_group_size or (32 if spec.scale_dtype == "e8m0" else 16)
        grouped, valid_mask, pad_len, orig_shape, gsize = _reshape_for_group_or_channel(
            fp32, group_size
        )
    else:
        raise ValueError(f"Unsupported act_granularity '{spec.act_granularity}'.")

    if spec.act_dtype == "int":
        _, _, _, dequant_2d = _quantize_grouped_int(
            grouped,
            bits=spec.act_bits,
            symmetric=True,
            clip_method="minmax",
            valid_mask=valid_mask,
        )
    elif spec.act_dtype == "fp":
        _, _, _, dequant_2d = _quantize_grouped_fp(
            grouped,
            bits=spec.act_bits,
            scale_dtype=spec.scale_dtype,
            clip_method="minmax",
            valid_mask=valid_mask,
        )
    else:
        raise ValueError(f"Unsupported act_dtype '{spec.act_dtype}'.")

    restored = (
        _unshape_from_group_or_channel(dequant_2d, pad_len, orig_shape, gsize)
        if gsize > 0
        else dequant_2d.reshape(orig_shape)
    )
    return restored.to(orig_dtype)
