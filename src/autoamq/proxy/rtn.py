"""Pure PyTorch On-the-Fly RTN QDQ aligned with upstream `compressed-tensors`."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

from autoamq.ir.specs import QuantSpec

RTNKernelFn = Callable[[torch.Tensor, QuantSpec], torch.Tensor]
_RTN_KERNEL_REGISTRY: dict[str, RTNKernelFn] = {}

_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN_NORMAL = 2.0**-6
_FP8_E4M3_MIN_SUBNORMAL = 2.0**-9
_FP4_E2M1_MAX = 6.0
_NVFP4_GLOBAL_MAX = _FP8_E4M3_MAX * _FP4_E2M1_MAX  # 2688.0
_MXFP4_ELEM_OFFSET = 2  # floor(log2(6.0))
_FP32_TINY = float(torch.finfo(torch.float32).tiny)


def register_rtn_kernel(name: str, fn: RTNKernelFn) -> None:
    """Register an optional custom RTN kernel hook (plugin point for v2.1+)."""
    if not name:
        raise ValueError("Kernel name must be a non-empty string.")
    if not callable(fn):
        raise TypeError(f"Kernel '{name}' must be callable.")
    _RTN_KERNEL_REGISTRY[name] = fn


def get_rtn_kernel(name: str) -> RTNKernelFn | None:
    """Retrieve a registered custom RTN kernel hook by spec ID."""
    return _RTN_KERNEL_REGISTRY.get(name)


def _cast_scale_dtype(scale: torch.Tensor, scale_dtype: str | None) -> torch.Tensor:
    """Apply scale quantization rounding matching `compressed-tensors`."""
    if scale_dtype == "fp16":
        finfo = torch.finfo(torch.float16)
        return scale.clamp(finfo.min, finfo.max).to(torch.float16).to(torch.float32)
    if scale_dtype == "bf16":
        finfo = torch.finfo(torch.bfloat16)
        return scale.clamp(finfo.min, finfo.max).to(torch.bfloat16).to(torch.float32)
    if scale_dtype == "fp8_e4m3":
        return _quantize_fp8_e4m3_values(scale)
    return scale


def _scale_eps(scale_dtype: str | None) -> float:
    if scale_dtype == "fp16":
        return float(torch.finfo(torch.float16).eps)
    if scale_dtype == "bf16":
        return float(torch.finfo(torch.bfloat16).eps)
    if scale_dtype == "fp8_e4m3":
        return float(torch.finfo(torch.float8_e4m3fn).eps) if hasattr(torch, "float8_e4m3fn") else 0.0625
    return float(torch.finfo(torch.float32).eps)


def _quantize_fp8_e4m3_values(x: torch.Tensor) -> torch.Tensor:
    """Round scaled values to exact finite FP8 E4M3fn representable values in [-448, 448]."""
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
    """O(1)-memory FP4 E2M1 rounding matching `compressed_tensors.quantization.utils.fp4_utils.cast_to_fp4`.

    Uses exact IEEE round-to-nearest-even thresholds without allocating an 8x broadcast tensor:
        [0, 0.25] -> 0.0, (0.25, 0.75) -> 0.5, [0.75, 1.25] -> 1.0, (1.25, 1.75) -> 1.5,
        [1.75, 2.5] -> 2.0, (2.5, 3.5) -> 3.0, [3.5, 5.0] -> 4.0, > 5.0 -> 6.0.
    """
    signs = torch.sign(x)
    abs_x = x.abs()
    out = torch.zeros_like(abs_x)
    out = torch.where((abs_x > 0.25) & (abs_x < 0.75), 0.5, out)
    out = torch.where((abs_x >= 0.75) & (abs_x <= 1.25), 1.0, out)
    out = torch.where((abs_x > 1.25) & (abs_x < 1.75), 1.5, out)
    out = torch.where((abs_x >= 1.75) & (abs_x <= 2.5), 2.0, out)
    out = torch.where((abs_x > 2.5) & (abs_x < 3.5), 3.0, out)
    out = torch.where((abs_x >= 3.5) & (abs_x <= 5.0), 4.0, out)
    out = torch.where(abs_x > 5.0, 6.0, out)
    return signs * out


def _round_to_power_2_fp32(x: torch.Tensor, elem_mantissa: int = 1) -> torch.Tensor:
    """Match `compressed_tensors.quantization.utils.mxfp_utils.round_to_power_2` in float32."""
    x_fp32 = x.to(torch.float32).contiguous()
    bits = x_fp32.view(torch.uint32).to(torch.int64)
    val_to_add = 1 << (23 - elem_mantissa - 1)  # 1 << 21 for FP4 (mantissa=1)
    sign_exp_mask = ((1 << 9) - 1) << 23  # 0xFF800000
    rounded_bits = torch.bitwise_and(bits + val_to_add, sign_exp_mask)
    return rounded_bits.to(torch.uint32).view(torch.float32)


def _compute_mxfp4_scale(abs_max: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(float_scale, e8m0_uint8)` matching `compressed_tensors` `generate_mx_scales`."""
    safe_max = abs_max.clamp(min=_FP32_TINY)
    scale_p2 = _round_to_power_2_fp32(safe_max, elem_mantissa=1)
    # Handle zero blocks safely before log2
    is_zero = abs_max == 0
    safe_p2 = torch.where(is_zero, torch.ones_like(scale_p2), scale_p2.clamp(min=_FP32_TINY))
    raw_exp = 127.0 + torch.floor(torch.log2(safe_p2)) - _MXFP4_ELEM_OFFSET
    raw_exp = torch.where(is_zero, torch.zeros_like(raw_exp), raw_exp)
    e8m0 = torch.clamp(torch.round(raw_exp), 0.0, 255.0).to(torch.uint8)
    float_scale = torch.pow(2.0, e8m0.to(torch.int32).to(torch.float32) - 127.0)
    return float_scale, e8m0


def _compute_nvfp4_scales(
    abs_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(effective_scale, fp8_local_scale, fp32_global_scale)` matching `compressed_tensors`.

    Upstream NVFP4 convention:
        global_scale = (448.0 * 6.0) / tensor_amax = 2688.0 / tensor_amax
        local_scale  = round_to_fp8(global_scale * (group_amax / 6.0))
        effective_scale = local_scale / global_scale
    """
    tensor_amax = abs_max.amax().clamp(min=_FP32_TINY)
    global_scale = torch.nan_to_num(
        torch.tensor(_NVFP4_GLOBAL_MAX, device=abs_max.device, dtype=torch.float32) / tensor_amax,
        nan=1.0,
        posinf=1.0,
        neginf=1.0,
    )
    raw_local = global_scale * (abs_max / _FP4_E2M1_MAX)
    local_scale = _quantize_fp8_e4m3_values(raw_local)
    fp8_eps = _scale_eps("fp8_e4m3")
    local_scale = torch.where(local_scale == 0, torch.full_like(local_scale, fp8_eps), local_scale)
    effective_scale = local_scale / global_scale
    return effective_scale, local_scale, global_scale


def _masked_min_max(
    grouped: torch.Tensor, valid_mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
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
    # 0-anchoring required by compressed-tensors (`calculate_qparams`)
    w_min = torch.minimum(w_min, torch.zeros_like(w_min))
    w_max = torch.maximum(w_max, torch.zeros_like(w_max))
    return w_min, w_max


def _quantize_grouped_int(
    grouped: torch.Tensor,
    bits: int,
    symmetric: bool,
    scale_dtype: str | None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize and dequantize `(num_groups, group_size)` float32 in INT format matching `compressed-tensors`."""
    qmax = float((1 << (bits - 1)) - 1)
    qmin = float(-(1 << (bits - 1)))
    bit_range = qmax - qmin  # 15.0 for INT4, 255.0 for INT8

    w_min, w_max = _masked_min_max(grouped, valid_mask)
    eps = _scale_eps(scale_dtype)

    if symmetric:
        max_val_pos = torch.maximum(w_min.abs(), w_max.abs())
        scale = max_val_pos / (bit_range / 2.0)  # 7.5 for INT4, 127.5 for INT8
        scale = _cast_scale_dtype(scale, scale_dtype)
        scale = torch.where(scale == 0, torch.full_like(scale, eps), scale)
        q = torch.clamp(torch.round(grouped / scale), qmin, qmax)
        return q.to(torch.int32), scale, None, q * scale

    # Asymmetric signed range [-2^(b-1), 2^(b-1)-1] with 0-anchoring (exact compressed-tensors math)
    scale = (w_max - w_min) / bit_range
    safe_div_scale = torch.where(scale == 0, torch.full_like(scale, eps), scale)
    zp = torch.clamp(qmin - (w_min / safe_div_scale), qmin, qmax)
    zp = torch.round(zp)
    scale = _cast_scale_dtype(scale, scale_dtype)
    scale = torch.where(scale == 0, torch.full_like(scale, eps), scale)
    q = torch.clamp(torch.round(grouped / scale + zp), qmin, qmax)
    return q.to(torch.int32), scale, zp.to(torch.int32), (q - zp) * scale


def _quantize_grouped_fp(
    grouped: torch.Tensor,
    bits: int,
    scale_dtype: str | None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize and dequantize `(num_groups, group_size)` float32 in FP8/MXFP4/NVFP4 format."""
    w_min, w_max = _masked_min_max(grouped, valid_mask)
    abs_max = torch.maximum(w_min.abs(), w_max.abs())

    if bits == 8:
        eps = _scale_eps(scale_dtype)
        scale = abs_max / _FP8_E4M3_MAX
        scale = _cast_scale_dtype(scale, scale_dtype)
        scale = torch.where(scale == 0, torch.full_like(scale, eps), scale)
        q_fp = _quantize_fp8_e4m3_values(grouped / scale)
        return q_fp, scale, None, q_fp * scale

    if bits == 4:
        if scale_dtype == "e8m0":
            scale, _ = _compute_mxfp4_scale(abs_max)
        else:
            scale, _, _ = _compute_nvfp4_scales(abs_max)
        q_fp = _quantize_fp4_e2m1_values(grouped / scale)
        return q_fp, scale, None, q_fp * scale

    raise ValueError(f"Unsupported floating-point quantization bits={bits}; expected 4 or 8.")


def _quantize_block_fp8(
    weight: torch.Tensor,
    block_structure: tuple[int, int],
    scale_dtype: str | None,
) -> torch.Tensor:
    """2D block-wise FP8 E4M3 quantization (e.g. DeepSeek-V3 `FP8_BLOCK` [128, 128])."""
    br, bc = block_structure
    fp32 = weight.detach().to(torch.float32)
    orig_shape = tuple(fp32.shape)
    if fp32.ndim < 2:
        grouped = fp32.reshape(1, -1)
        _, _, _, deq = _quantize_grouped_fp(grouped, bits=8, scale_dtype=scale_dtype)
        return deq.reshape(orig_shape)

    leading = orig_shape[:-2]
    rows, cols = orig_shape[-2], orig_shape[-1]
    mat = fp32.reshape(-1, rows, cols)
    pad_r = (br - (rows % br)) % br
    pad_c = (bc - (cols % bc)) % bc
    if pad_r > 0 or pad_c > 0:
        mat = F.pad(mat, (0, pad_c, 0, pad_r), mode="constant", value=0.0)

    n_b, r_pad, c_pad = mat.shape
    blocks = (
        mat.reshape(n_b, r_pad // br, br, c_pad // bc, bc)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, br * bc)
    )
    _, _, _, deq_blocks = _quantize_grouped_fp(blocks, bits=8, scale_dtype=scale_dtype)
    restored = (
        deq_blocks.reshape(n_b, r_pad // br, c_pad // bc, br, bc)
        .permute(0, 1, 3, 2, 4)
        .reshape(n_b, r_pad, c_pad)
    )
    return restored[:, :rows, :cols].reshape(orig_shape)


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

    grouped = fp32.reshape(1, -1) if fp32.ndim <= 1 else fp32.reshape(-1, orig_shape[-1])
    return grouped, None, 0, orig_shape, 0


def _unshape_from_group_or_channel(
    tensor_2d: torch.Tensor,
    pad_len: int,
    orig_shape: tuple[int, ...],
    group_size: int,
) -> torch.Tensor:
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
    eff_group_size = spec.weight_group_size
    if spec.weight_dtype == "fp" and spec.weight_bits == 4 and eff_group_size is None:
        eff_group_size = 32 if spec.is_mxfp4 else 16

    grouped, valid_mask, pad_len, orig_shape, gsize = _reshape_for_group_or_channel(
        weight, eff_group_size
    )
    if spec.weight_dtype == "int":
        q_2d, scale_2d, zp_2d, deq_2d = _quantize_grouped_int(
            grouped,
            bits=spec.weight_bits,
            symmetric=spec.weight_symmetric,
            scale_dtype=spec.scale_dtype,
            valid_mask=valid_mask,
        )
    elif spec.weight_dtype == "fp":
        q_2d, scale_2d, zp_2d, deq_2d = _quantize_grouped_fp(
            grouped,
            bits=spec.weight_bits,
            scale_dtype=spec.scale_dtype,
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
) -> torch.Tensor:
    """Apply Pure PyTorch non-destructive On-the-Fly RTN QDQ to a weight tensor."""
    custom_kernel = get_rtn_kernel(spec.id)
    if custom_kernel is not None:
        return custom_kernel(weight, spec)

    orig_dtype = weight.dtype
    if spec.is_unquantized or spec.weight_dtype in ("bf16", "fp16"):
        cast_dtype = torch.bfloat16 if spec.weight_dtype == "bf16" else torch.float16
        res = weight.to(cast_dtype).to(orig_dtype)
        return res.clone() if res.data_ptr() == weight.data_ptr() else res

    if spec.weight_block_structure is not None and spec.weight_dtype == "fp" and spec.weight_bits == 8:
        return _quantize_block_fp8(weight, spec.weight_block_structure, spec.scale_dtype).to(
            orig_dtype
        )

    _, _, _, dequant_2d, pad_len, orig_shape, gsize = _quantize_weight_grouped(weight, spec)
    return _unshape_from_group_or_channel(dequant_2d, pad_len, orig_shape, gsize).to(orig_dtype)


def rtn_fake_quant_activation(
    x: torch.Tensor,
    spec: QuantSpec,
) -> torch.Tensor:
    """Apply dynamic Pure PyTorch On-the-Fly RTN QDQ to an activation tensor."""
    if spec.act_dtype == "none" or spec.act_bits >= 16:
        return x

    orig_dtype = x.dtype
    orig_shape = tuple(x.shape)
    fp32 = x.to(torch.float32)

    if spec.act_granularity == "per_tensor":
        grouped, valid_mask, pad_len, gsize = fp32.reshape(1, -1), None, 0, 0
    elif spec.act_granularity == "per_token":
        last_dim = orig_shape[-1] if orig_shape else 1
        grouped, valid_mask, pad_len, gsize = fp32.reshape(-1, last_dim), None, 0, 0
    elif spec.act_granularity == "per_group":
        group_size = spec.act_group_size or (32 if spec.is_mxfp4 else 16)
        grouped, valid_mask, pad_len, orig_shape, gsize = _reshape_for_group_or_channel(
            fp32, group_size
        )
    else:
        raise ValueError(f"Unsupported act_granularity '{spec.act_granularity}'.")

    act_scale_dtype = "e8m0" if (spec.act_bits == 4 and spec.is_mxfp4) else (
        "fp8_e4m3" if (spec.act_bits == 4 and spec.is_nvfp4) else "fp32"
    )
    if spec.act_dtype == "int":
        _, _, _, dequant_2d = _quantize_grouped_int(
            grouped,
            bits=spec.act_bits,
            symmetric=True,
            scale_dtype="fp32",
            valid_mask=valid_mask,
        )
    elif spec.act_dtype == "fp":
        _, _, _, dequant_2d = _quantize_grouped_fp(
            grouped,
            bits=spec.act_bits,
            scale_dtype=act_scale_dtype,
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
