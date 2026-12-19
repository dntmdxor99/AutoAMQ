"""Tests for Triton Fused RTN kernels and PyTorch fallback behavior."""

from __future__ import annotations

import pytest
import torch

from autoamq_core.ir import QuantSpec, get_preset_specs
from autoamq_core.proxy import (
    SingleScratchBuffer,
    is_triton_available,
    rtn_fake_quant_activation,
    rtn_fake_quant_weight,
    triton_fake_quant_activation,
    triton_fake_quant_weight,
)
from autoamq_core.proxy.triton_rtn import MAX_TRITON_GROUP_SIZE

_HAS_CUDA_TRITON = bool(torch.cuda.is_available() and is_triton_available())


def test_cpu_auto_fallback_and_explicit_triton_error(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 128, dtype=torch.float32)
    x = torch.randn(2, 4, 64, dtype=torch.float32)
    presets = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "nvfp4", "mxfp4"])

    for spec in presets.values():
        out_auto = rtn_fake_quant_weight(w, spec, backend="auto")
        out_pt = rtn_fake_quant_weight(w, spec, backend="pytorch")
        assert torch.equal(out_auto, out_pt)

        act_auto = rtn_fake_quant_activation(x, spec, backend="auto")
        act_pt = rtn_fake_quant_activation(x, spec, backend="pytorch")
        assert torch.equal(act_auto, act_pt)

    monkeypatch.setenv("AUTOAMQ_RTN_BACKEND", "pytorch")
    assert torch.equal(
        rtn_fake_quant_weight(w, presets["w4a16_int_g128"]),
        rtn_fake_quant_weight(w, presets["w4a16_int_g128"], backend="pytorch"),
    )

    with pytest.raises(RuntimeError, match="Triton CUDA backend"):
        rtn_fake_quant_weight(w, presets["w4a16_int_g128"], backend="triton")

    with pytest.raises(RuntimeError, match="Triton CUDA backend"):
        triton_fake_quant_weight(w, presets["w4a16_int_g128"])

    with pytest.raises(RuntimeError, match="Triton CUDA backend"):
        rtn_fake_quant_activation(x, presets["w8a8_fp8"], backend="triton")

    with pytest.raises(RuntimeError, match="Triton CUDA backend"):
        triton_fake_quant_activation(x, presets["w8a8_fp8"])


@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="Requires CUDA + Triton")
@pytest.mark.parametrize(
    "bits,symmetric,group_size,clip_method,cols",
    [
        (2, True, 64, "minmax", 128),
        (2, False, 64, "minmax", 150),
        (3, True, 128, "minmax", 256),
        (3, False, 128, "mse_grid", 150),
        (4, True, 128, "minmax", 256),
        (4, True, 128, "mse_grid", 256),
        (4, False, 64, "minmax", 128),
        (8, True, None, "minmax", 128),
        (8, False, None, "mse_grid", 128),
    ],
)
def test_cuda_triton_int_parity(
    bits: int,
    symmetric: bool,
    group_size: int | None,
    clip_method: str,
    cols: int,
) -> None:
    torch.manual_seed(10)
    w = torch.randn(16, cols, device="cuda", dtype=torch.bfloat16)
    spec = QuantSpec(
        id=f"int{bits}_{'sym' if symmetric else 'asym'}_{clip_method}",
        weight_dtype="int",
        weight_bits=bits,
        weight_group_size=group_size,
        weight_symmetric=symmetric,
        clip_method=clip_method,  # type: ignore[arg-type]
    )
    out_pt = rtn_fake_quant_weight(w, spec, backend="pytorch")
    out_tr = rtn_fake_quant_weight(w, spec, backend="triton")
    assert out_tr.dtype == w.dtype
    assert out_tr.shape == w.shape
    assert torch.allclose(out_tr.float(), out_pt.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="Requires CUDA + Triton")
def test_cuda_triton_fp8_nvfp4_mxfp4_and_scratch_parity() -> None:
    torch.manual_seed(20)
    w = torch.randn(8, 128, device="cuda", dtype=torch.float32)
    presets = get_preset_specs(["w8a8_fp8", "nvfp4", "mxfp4", "bf16"])
    fp8_mse = QuantSpec(
        id="fp8_mse",
        weight_dtype="fp",
        weight_bits=8,
        clip_method="mse_grid",
    )

    scratch = SingleScratchBuffer()
    for spec in [*presets.values(), fp8_mse]:
        out_pt = rtn_fake_quant_weight(w, spec, backend="pytorch")
        buf = scratch.get_buffer(w.shape, w.dtype, w.device)
        out_tr = triton_fake_quant_weight(w, spec, out=buf)
        assert out_tr.data_ptr() == buf.data_ptr()
        assert torch.allclose(out_tr, out_pt, atol=1e-2, rtol=1e-2)

    # Oversized per-channel width falls back cleanly on auto
    w_wide = torch.randn(2, MAX_TRITON_GROUP_SIZE + 64, device="cuda", dtype=torch.float32)
    out_wide_auto = rtn_fake_quant_weight(w_wide, presets["w8a8_fp8"], backend="auto")
    out_wide_pt = rtn_fake_quant_weight(w_wide, presets["w8a8_fp8"], backend="pytorch")
    assert torch.allclose(out_wide_auto, out_wide_pt, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="Requires CUDA + Triton")
def test_cuda_triton_activation_parity() -> None:
    torch.manual_seed(30)
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.float16)
    specs = [
        get_preset_specs(["w8a8_int8"])["w8a8_int8"],
        get_preset_specs(["w8a8_fp8"])["w8a8_fp8"],
        get_preset_specs(["nvfp4"])["nvfp4"],
        get_preset_specs(["mxfp4"])["mxfp4"],
        QuantSpec(
            id="fp8_tensor",
            weight_dtype="fp",
            weight_bits=8,
            act_dtype="fp",
            act_bits=8,
            act_granularity="per_tensor",
        ),
    ]
    for spec in specs:
        out_pt = rtn_fake_quant_activation(x, spec, backend="pytorch")
        out_tr = triton_fake_quant_activation(x, spec)
        assert out_tr.dtype == x.dtype
        assert out_tr.shape == x.shape
        assert torch.allclose(out_tr.float(), out_pt.float(), atol=5e-2, rtol=5e-2)
