"""Tests for Pure PyTorch On-the-Fly RTN weight/activation fake-quantization."""

from __future__ import annotations

import math

import pytest
import torch

from autoamq_core.ir import QuantSpec, get_preset_specs
from autoamq_core.proxy import (
    get_rtn_kernel,
    quantize_weight_with_params,
    register_rtn_kernel,
    rtn_fake_quant_activation,
    rtn_fake_quant_weight,
)


@pytest.mark.parametrize(
    "bits,symmetric,group_size",
    [
        (2, True, 64),
        (2, False, 64),
        (3, True, 128),
        (3, False, 128),
        (4, True, 128),
        (4, False, 64),
        (8, True, None),
        (8, False, None),
    ],
)
def test_int_quantize_params_and_bounds(bits: int, symmetric: bool, group_size: int | None) -> None:
    torch.manual_seed(0)
    # Non-divisible last dim (150) exercises padding/unpadding when group_size is set
    weight = torch.randn(16, 150, dtype=torch.float32)
    spec = QuantSpec(
        id=f"int{bits}_{'sym' if symmetric else 'asym'}",
        weight_dtype="int",
        weight_bits=bits,
        weight_group_size=group_size,
        weight_symmetric=symmetric,
        scale_dtype="fp16",
    )

    q, scale, zp = quantize_weight_with_params(weight, spec)
    assert q.shape == weight.shape
    assert not q.is_floating_point()

    if symmetric:
        assert zp is None
        qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        assert zp is not None
        assert zp.shape == scale.shape
        qmin, qmax = 0, (1 << bits) - 1

    assert int(q.min().item()) >= qmin
    assert int(q.max().item()) <= qmax

    if group_size is not None:
        expected_groups = math.ceil(150 / group_size)
        assert scale.shape == (16, expected_groups)
    else:
        assert scale.shape == (16, 1)

    out_buf = torch.empty_like(weight)
    fq = rtn_fake_quant_weight(weight, spec, out=out_buf)
    assert fq.data_ptr() == out_buf.data_ptr()
    assert fq.shape == weight.shape
    assert torch.isfinite(fq).all()

    # Higher bits should reconstruct more accurately than 2-bit
    if bits == 8:
        mse = float(((weight - fq) ** 2).mean().item())
        assert mse < 1e-3


def test_fp8_nvfp4_and_mxfp4_formats() -> None:
    torch.manual_seed(1)
    weight = torch.randn(8, 64, dtype=torch.float32)
    presets = get_preset_specs(["w8a8_fp8", "nvfp4", "mxfp4", "bf16"])

    fq_fp8 = rtn_fake_quant_weight(weight, presets["w8a8_fp8"])
    assert fq_fp8.shape == weight.shape
    assert float(((weight - fq_fp8) ** 2).mean().item()) < 5e-3

    # NVFP4 uses group_size=16 and fp8_e4m3 scale
    q_nv, sc_nv, zp_nv = quantize_weight_with_params(weight, presets["nvfp4"])
    assert zp_nv is None
    assert sc_nv.shape == (8, 4)
    allowed_fp4 = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    unique_mags = {round(float(v), 4) for v in q_nv.abs().unique().tolist()}
    assert unique_mags.issubset(allowed_fp4)

    # MXFP4 uses group_size=32 and exact power-of-two e8m0 scales
    q_mx, sc_mx, zp_mx = quantize_weight_with_params(weight, presets["mxfp4"])
    assert zp_mx is None
    assert sc_mx.shape == (8, 2)
    exponents = torch.log2(sc_mx)
    assert torch.allclose(exponents, torch.round(exponents), atol=1e-6)

    # Unquantized bf16 writes cleanly to out buffer
    out_buf = torch.empty_like(weight)
    fq_bf16 = rtn_fake_quant_weight(weight, presets["bf16"], out=out_buf)
    assert fq_bf16.data_ptr() == out_buf.data_ptr()
    assert torch.allclose(fq_bf16, weight.to(torch.bfloat16).to(torch.float32))


def test_mse_grid_clipping_beats_minmax_on_outliers() -> None:
    torch.manual_seed(2)
    weight = torch.randn(4, 128) * 0.1
    weight[:, 0] = 15.0  # strong outlier per row

    spec_minmax = QuantSpec(
        id="w4_minmax",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        clip_method="minmax",
    )
    spec_mse = QuantSpec(
        id="w4_mse",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        clip_method="mse_grid",
    )
    mse_minmax = float(((weight - rtn_fake_quant_weight(weight, spec_minmax)) ** 2).mean().item())
    mse_grid = float(((weight - rtn_fake_quant_weight(weight, spec_mse)) ** 2).mean().item())
    assert mse_grid <= mse_minmax + 1e-8


def test_activation_fake_quant_granularities() -> None:
    torch.manual_seed(3)
    x = torch.randn(2, 6, 40, dtype=torch.float32)

    spec_none = get_preset_specs(["w4a16_int_g128"])["w4a16_int_g128"]
    x_none = rtn_fake_quant_activation(x, spec_none)
    assert x_none is x

    spec_tok_int8 = get_preset_specs(["w8a8_int8"])["w8a8_int8"]
    x_int8 = rtn_fake_quant_activation(x, spec_tok_int8)
    assert x_int8.shape == x.shape
    assert float(((x - x_int8) ** 2).mean().item()) < 1e-3

    spec_tensor_fp8 = QuantSpec(
        id="w8a8_fp8_tensor",
        weight_dtype="fp",
        weight_bits=8,
        act_dtype="fp",
        act_bits=8,
        act_granularity="per_tensor",
    )
    x_fp8 = rtn_fake_quant_activation(x, spec_tensor_fp8)
    assert x_fp8.shape == x.shape
    assert float(((x - x_fp8) ** 2).mean().item()) < 5e-3

    spec_nvfp4 = get_preset_specs(["nvfp4"])["nvfp4"]
    x_fp4 = rtn_fake_quant_activation(x, spec_nvfp4)
    assert x_fp4.shape == x.shape
    assert torch.isfinite(x_fp4).all()


def test_kernel_hook_registry() -> None:
    called = {"count": 0}

    def custom_kernel(weight: torch.Tensor, spec: QuantSpec, out: torch.Tensor | None = None) -> torch.Tensor:
        called["count"] += 1
        res = weight * 0.5
        if out is not None:
            out.copy_(res)
            return out
        return res

    hook_name = "custom_test_spec_v11"
    register_rtn_kernel(hook_name, custom_kernel)
    assert get_rtn_kernel(hook_name) is custom_kernel
    assert get_rtn_kernel("nonexistent_kernel") is None

    spec = QuantSpec(id=hook_name, weight_dtype="int", weight_bits=4)
    w = torch.ones(4, 4)
    out = rtn_fake_quant_weight(w, spec)
    assert called["count"] == 1
    assert torch.allclose(out, torch.full_like(w, 0.5))


def test_3d_moe_per_channel_fp8_scale_shape() -> None:
    torch.manual_seed(4)
    w3d = torch.randn(4, 128, 256, dtype=torch.float32)
    fp8_spec = get_preset_specs(["w8a8_fp8"])["w8a8_fp8"]
    q, scale, zp = quantize_weight_with_params(w3d, fp8_spec)
    assert zp is None
    assert q.shape == (4, 128, 256)
    assert scale.shape == (4, 128, 1)


def test_constant_value_asymmetric_w3_scale_no_fp16_underflow() -> None:
    w3_spec = get_preset_specs(["w3a16_int_g128"])["w3a16_int_g128"]
    zeros = torch.zeros(2, 128, dtype=torch.float32)
    q, scale, zp = quantize_weight_with_params(zeros, w3_spec)
    assert q.shape == zeros.shape
    assert zp is not None
    assert torch.all(scale >= 1e-5)
    assert torch.all(scale.to(torch.float16) > 0)

    const_nonzero = torch.full((2, 128), 1e-9, dtype=torch.float32)
    _, scale_tiny, _ = quantize_weight_with_params(const_nonzero, w3_spec)
    assert torch.all(scale_tiny >= 1e-5)
    assert torch.all(scale_tiny.to(torch.float16) > 0)
