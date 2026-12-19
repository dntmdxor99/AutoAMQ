"""Triton fused On-the-Fly RTN dequantization kernels for CUDA execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from autoamq_core.ir.specs import QuantSpec

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

MAX_TRITON_GROUP_SIZE = 8192

_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0


def is_triton_available() -> bool:
    """Return True if Triton is importable and a CUDA device is available."""
    return bool(HAS_TRITON and torch.cuda.is_available())


if HAS_TRITON:

    @triton.jit
    def _round_nearest(x):
        return tl.where(x >= 0.0, tl.floor(x + 0.5), tl.ceil(x - 0.5))

    @triton.jit
    def _round_fp8_e4m3_triton(x):
        clamped = tl.minimum(tl.maximum(x, -448.0), 448.0)
        signs = tl.where(clamped > 0.0, 1.0, tl.where(clamped < 0.0, -1.0, 0.0))
        abs_x = tl.abs(clamped)
        is_subnormal = abs_x < 0.015625
        safe_abs = tl.maximum(abs_x, 0.015625)
        exp = tl.minimum(tl.maximum(tl.floor(tl.log2(safe_abs)), -6.0), 8.0)
        normal_step = tl.exp2(exp - 3.0)
        q_normal = _round_nearest(abs_x / normal_step) * normal_step
        q_subnormal = _round_nearest(abs_x / 0.001953125) * 0.001953125  # 2^-9
        q_mag = tl.minimum(tl.where(is_subnormal, q_subnormal, q_normal), 448.0)
        return signs * q_mag

    @triton.jit
    def _int_rtn_dequant_kernel(
        x_ptr,
        out_ptr,
        n_cols,
        stride_row,
        qmin: tl.constexpr,
        qmax: tl.constexpr,
        SYMMETRIC: tl.constexpr,
        USE_MSE_GRID: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GROUPS_PER_ROW: tl.constexpr = 1,
        TAIL_COLS: tl.constexpr = 0,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        if TAIL_COLS > 0:
            col_limit = tl.where((pid % GROUPS_PER_ROW) == (GROUPS_PER_ROW - 1), TAIL_COLS, n_cols)
        else:
            col_limit = n_cols
        mask = offs < col_limit

        x = tl.load(x_ptr + pid * stride_row + offs, mask=mask, other=0.0).to(tl.float32)

        if SYMMETRIC:
            abs_x = tl.where(mask, tl.abs(x), 0.0)
            abs_max = tl.max(abs_x, axis=0)
            scale = tl.maximum(abs_max / qmax, 1e-5)

            if USE_MSE_GRID:
                best_scale = scale
                best_err = tl.full((), float("inf"), dtype=tl.float32)
                for i in range(16):
                    alpha = 0.70 + 0.02 * i
                    cand_scale = tl.maximum((abs_max * alpha) / qmax, 1e-5)
                    q_cand = tl.minimum(tl.maximum(_round_nearest(x / cand_scale), qmin), qmax)
                    deq = q_cand * cand_scale
                    diff = tl.where(mask, x - deq, 0.0)
                    err = tl.sum(diff * diff, axis=0)
                    better = err < best_err
                    best_err = tl.where(better, err, best_err)
                    best_scale = tl.where(better, cand_scale, best_scale)
                scale = best_scale

            q = tl.minimum(tl.maximum(_round_nearest(x / scale), qmin), qmax)
            dequant = q * scale
        else:
            w_min = tl.min(tl.where(mask, x, float("inf")), axis=0)
            w_max = tl.max(tl.where(mask, x, float("-inf")), axis=0)
            is_const = (w_max - w_min) < 1e-12
            w_min = tl.where(is_const, tl.minimum(w_min, 0.0), w_min)
            w_max = tl.where(is_const, tl.maximum(w_max, 0.0), w_max)

            span = tl.maximum(w_max - w_min, 1e-5)
            scale = tl.maximum(span / qmax, 1e-5)
            zp = tl.minimum(tl.maximum(_round_nearest(-w_min / scale), qmin), qmax)

            if USE_MSE_GRID:
                mid = 0.5 * (w_min + w_max)
                half_span = 0.5 * (w_max - w_min)
                best_scale = scale
                best_zp = zp
                best_err = tl.full((), float("inf"), dtype=tl.float32)
                for i in range(16):
                    alpha = 0.70 + 0.02 * i
                    lo = mid - half_span * alpha
                    hi = mid + half_span * alpha
                    cand_span = tl.maximum(hi - lo, 1e-5)
                    cand_sc = tl.maximum(cand_span / qmax, 1e-5)
                    cand_zp = tl.minimum(tl.maximum(_round_nearest(-lo / cand_sc), qmin), qmax)
                    q_cand = tl.minimum(tl.maximum(_round_nearest(x / cand_sc + cand_zp), qmin), qmax)
                    deq = (q_cand - cand_zp) * cand_sc
                    diff = tl.where(mask, x - deq, 0.0)
                    err = tl.sum(diff * diff, axis=0)
                    better = err < best_err
                    best_err = tl.where(better, err, best_err)
                    best_scale = tl.where(better, cand_sc, best_scale)
                    best_zp = tl.where(better, cand_zp, best_zp)
                scale = best_scale
                zp = best_zp

            q = tl.minimum(tl.maximum(_round_nearest(x / scale + zp), qmin), qmax)
            dequant = (q - zp) * scale

        tl.store(out_ptr + pid * stride_row + offs, dequant.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp4_e2m1_rtn_dequant_kernel(
        x_ptr,
        out_ptr,
        n_cols,
        stride_row,
        IS_MXFP4: tl.constexpr,
        GLOBAL_SCALE,
        BLOCK_SIZE: tl.constexpr,
        GROUPS_PER_ROW: tl.constexpr = 1,
        TAIL_COLS: tl.constexpr = 0,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        if TAIL_COLS > 0:
            col_limit = tl.where((pid % GROUPS_PER_ROW) == (GROUPS_PER_ROW - 1), TAIL_COLS, n_cols)
        else:
            col_limit = n_cols
        mask = offs < col_limit

        x = tl.load(x_ptr + pid * stride_row + offs, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.where(mask, tl.abs(x), 0.0)
        abs_max = tl.max(abs_x, axis=0)

        if IS_MXFP4:
            raw = tl.maximum(abs_max / 6.0, 2.0**-127)
            exp = tl.minimum(tl.maximum(tl.ceil(tl.log2(raw)), -127.0), 127.0)
            effective_scale = tl.exp2(exp)
        else:
            block_scale = tl.maximum(abs_max / 6.0, 1e-12)
            gs = tl.maximum(GLOBAL_SCALE, 1e-12)
            q_block_scale = _round_fp8_e4m3_triton(block_scale / gs)
            effective_scale = tl.maximum(q_block_scale * gs, 1e-12)

        scaled = x / effective_scale
        s_abs = tl.abs(scaled)
        sign = tl.where(scaled > 0.0, 1.0, tl.where(scaled < 0.0, -1.0, 0.0))
        q_mag = tl.where(
            s_abs > 5.0,
            6.0,
            tl.where(
                s_abs > 3.5,
                4.0,
                tl.where(
                    s_abs > 2.5,
                    3.0,
                    tl.where(
                        s_abs > 1.75,
                        2.0,
                        tl.where(
                            s_abs > 1.25,
                            1.5,
                            tl.where(s_abs > 0.75, 1.0, tl.where(s_abs > 0.25, 0.5, 0.0)),
                        ),
                    ),
                ),
            ),
        )
        dequant = sign * q_mag * effective_scale
        tl.store(out_ptr + pid * stride_row + offs, dequant.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp8_e4m3_rtn_dequant_kernel(
        x_ptr,
        out_ptr,
        n_cols,
        stride_row,
        USE_MSE_GRID: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GROUPS_PER_ROW: tl.constexpr = 1,
        TAIL_COLS: tl.constexpr = 0,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        if TAIL_COLS > 0:
            col_limit = tl.where((pid % GROUPS_PER_ROW) == (GROUPS_PER_ROW - 1), TAIL_COLS, n_cols)
        else:
            col_limit = n_cols
        mask = offs < col_limit

        x = tl.load(x_ptr + pid * stride_row + offs, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.where(mask, tl.abs(x), 0.0)
        abs_max = tl.max(abs_x, axis=0)
        scale = tl.maximum(abs_max / 448.0, 1e-5)

        if USE_MSE_GRID:
            best_scale = scale
            best_err = tl.full((), float("inf"), dtype=tl.float32)
            for i in range(16):
                alpha = 0.70 + 0.02 * i
                cand_scale = tl.maximum((abs_max * alpha) / 448.0, 1e-5)
                q_val = _round_fp8_e4m3_triton(x / cand_scale)
                deq = q_val * cand_scale
                diff = tl.where(mask, x - deq, 0.0)
                err = tl.sum(diff * diff, axis=0)
                better = err < best_err
                best_err = tl.where(better, err, best_err)
                best_scale = tl.where(better, cand_scale, best_scale)
            scale = best_scale

        q = _round_fp8_e4m3_triton(x / scale)
        dequant = q * scale
        tl.store(out_ptr + pid * stride_row + offs, dequant.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_triton_grouped(
    tensor: torch.Tensor,
    dtype_kind: str,
    bits: int,
    group_size: int | None,
    symmetric: bool,
    scale_dtype: str | None,
    clip_method: str,
    out: torch.Tensor | None = None,
    per_tensor: bool = False,
) -> torch.Tensor | None:
    """Launch fused Triton RTN kernel; return None if group length exceeds `MAX_TRITON_GROUP_SIZE`."""
    orig_shape = tuple(tensor.shape)
    target_dtype = out.dtype if out is not None else tensor.dtype

    if per_tensor:
        last_dim = max(1, tensor.numel())
        src = tensor.detach().contiguous().reshape(1, last_dim)
        group_len = last_dim
        pad_len = 0
        groups_per_row = 1
        tail_cols = 0
    elif group_size is not None:
        last_dim = orig_shape[-1] if orig_shape else 1
        src = tensor.detach() if orig_shape else tensor.detach().unsqueeze(0)
        pad_len = (group_size - (last_dim % group_size)) % group_size
        if pad_len > 0:
            src = F.pad(src, (0, pad_len), mode="constant", value=0.0)
        src = src.contiguous().reshape(-1, group_size)
        group_len = group_size
        groups_per_row = (last_dim + group_size - 1) // group_size
        tail_cols = (last_dim % group_size) if pad_len > 0 else 0
    else:
        last_dim = orig_shape[-1] if orig_shape else 1
        src = tensor.detach().contiguous().reshape(-1, last_dim)
        group_len = last_dim
        pad_len = 0
        groups_per_row = 1
        tail_cols = 0

    if group_len > MAX_TRITON_GROUP_SIZE:
        return None

    num_groups = src.shape[0]
    block_size = max(16, triton.next_power_of_2(group_len))
    use_mse = clip_method == "mse_grid"

    direct_out = out is not None and pad_len == 0 and out.is_contiguous() and not per_tensor
    if direct_out:
        assert out is not None
        out_2d = out.view(num_groups, group_len)
    else:
        out_2d = torch.empty_like(src, dtype=target_dtype)

    grid = (num_groups,)
    if dtype_kind == "int":
        if symmetric:
            qmax = (1 << (bits - 1)) - 1
            qmin = -(1 << (bits - 1))
        else:
            qmin = 0
            qmax = (1 << bits) - 1
        _int_rtn_dequant_kernel[grid](
            src,
            out_2d,
            group_len,
            src.stride(0),
            qmin=qmin,
            qmax=qmax,
            SYMMETRIC=symmetric,
            USE_MSE_GRID=use_mse,
            BLOCK_SIZE=block_size,
            GROUPS_PER_ROW=groups_per_row,
            TAIL_COLS=tail_cols,
        )
    elif dtype_kind == "fp" and bits == 8:
        _fp8_e4m3_rtn_dequant_kernel[grid](
            src,
            out_2d,
            group_len,
            src.stride(0),
            USE_MSE_GRID=use_mse,
            BLOCK_SIZE=block_size,
            GROUPS_PER_ROW=groups_per_row,
            TAIL_COLS=tail_cols,
        )
    elif dtype_kind == "fp" and bits == 4:
        is_mxfp4 = scale_dtype == "e8m0"
        if is_mxfp4:
            global_scale = 1.0
        else:
            amax = float(tensor.detach().float().abs().amax().item()) if tensor.numel() > 0 else 0.0
            global_scale = max(max(amax / _FP4_E2M1_MAX, 1e-12) / _FP8_E4M3_MAX, 1e-12)
        _fp4_e2m1_rtn_dequant_kernel[grid](
            src,
            out_2d,
            group_len,
            src.stride(0),
            IS_MXFP4=is_mxfp4,
            GLOBAL_SCALE=global_scale,
            BLOCK_SIZE=block_size,
            GROUPS_PER_ROW=groups_per_row,
            TAIL_COLS=tail_cols,
        )
    else:
        raise ValueError(f"Unsupported Triton quantization format: dtype={dtype_kind}, bits={bits}.")

    if direct_out:
        assert out is not None
        return out

    if not orig_shape:
        restored = out_2d.reshape(())
    elif pad_len > 0:
        last_dim = orig_shape[-1]
        restored = out_2d.reshape(*orig_shape[:-1], last_dim + pad_len)[..., :last_dim]
    else:
        restored = out_2d.reshape(orig_shape)

    if out is not None:
        out.copy_(restored)
        return out
    return restored


def _try_triton_weight(
    weight: torch.Tensor,
    spec: QuantSpec,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Attempt Triton weight fake-quant; return None if group size exceeds `MAX_TRITON_GROUP_SIZE`."""
    if not is_triton_available() or not weight.is_cuda or (out is not None and not out.is_cuda):
        raise RuntimeError("Triton CUDA backend is not available.")

    if out is not None and tuple(out.shape) != tuple(weight.shape):
        raise ValueError(
            f"Scratch buffer shape {tuple(out.shape)} does not match weight shape {tuple(weight.shape)}."
        )

    target_out_dtype = out.dtype if out is not None else weight.dtype
    if spec.is_unquantized or spec.weight_dtype in ("bf16", "fp16"):
        cast_dtype = torch.bfloat16 if spec.weight_dtype == "bf16" else torch.float16
        res = weight.to(cast_dtype).to(target_out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res.clone() if res.data_ptr() == weight.data_ptr() else res

    eff_group_size = spec.weight_group_size
    if spec.weight_dtype == "fp" and spec.weight_bits == 4 and eff_group_size is None:
        eff_group_size = 32 if spec.scale_dtype == "e8m0" else 16

    return _launch_triton_grouped(
        tensor=weight,
        dtype_kind=spec.weight_dtype,
        bits=spec.weight_bits,
        group_size=eff_group_size,
        symmetric=spec.weight_symmetric,
        scale_dtype=spec.scale_dtype,
        clip_method=spec.clip_method,
        out=out,
        per_tensor=False,
    )


def _try_triton_activation(x: torch.Tensor, spec: QuantSpec) -> torch.Tensor | None:
    """Attempt Triton activation fake-quant; return None if length exceeds `MAX_TRITON_GROUP_SIZE`."""
    if not is_triton_available() or not x.is_cuda:
        raise RuntimeError("Triton CUDA backend is not available.")

    if spec.act_dtype == "none" or spec.act_bits >= 16:
        return x

    if spec.act_granularity == "per_tensor":
        group_size = None
        per_tensor = True
    elif spec.act_granularity == "per_token":
        group_size = None
        per_tensor = False
    elif spec.act_granularity == "per_group":
        group_size = spec.act_group_size or (32 if spec.scale_dtype == "e8m0" else 16)
        per_tensor = False
    else:
        raise ValueError(f"Unsupported act_granularity '{spec.act_granularity}'.")

    return _launch_triton_grouped(
        tensor=x,
        dtype_kind=spec.act_dtype,
        bits=spec.act_bits,
        group_size=group_size,
        symmetric=True,
        scale_dtype=spec.scale_dtype,
        clip_method="minmax",
        out=None,
        per_tensor=per_tensor,
    )


def triton_fake_quant_weight(
    weight: torch.Tensor,
    spec: QuantSpec,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Triton fused On-the-Fly RTN fake-quantization to a CUDA weight tensor."""
    res = _try_triton_weight(weight, spec, out=out)
    if res is None:
        from autoamq_core.proxy.rtn import rtn_fake_quant_weight

        return rtn_fake_quant_weight(weight, spec, out=out, backend="pytorch")
    return res


def triton_fake_quant_activation(x: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Apply Triton fused dynamic On-the-Fly RTN fake-quantization to a CUDA activation tensor."""
    res = _try_triton_activation(x, spec)
    if res is None:
        from autoamq_core.proxy.rtn import rtn_fake_quant_activation

        return rtn_fake_quant_activation(x, spec, backend="pytorch")
    return res
