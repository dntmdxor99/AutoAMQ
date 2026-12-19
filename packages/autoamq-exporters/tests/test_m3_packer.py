"""Unit tests for Track A streaming RTN packer and bit-packing utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantSpec,
    QuantTarget,
)
from autoamq_core.proxy.rtn import rtn_fake_quant_weight
from autoamq_exporters import CompressedTensorsExporter
from autoamq_exporters.compressed_tensors.packer import (
    StreamingRTNPacker,
    pack_int_to_int32,
    quantize_and_pack_tensor,
    unpack_int32_to_int,
    unpack_uint8_to_fp4,
)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("cols", [5, 11, 22, 32, 65, 128])
def test_pack_unpack_roundtrip_all_bit_widths(bits: int, cols: int) -> None:
    torch.manual_seed(42)
    high = 1 << bits
    q = torch.randint(0, high, (7, cols), dtype=torch.int32)
    packed = pack_int_to_int32(q, bits)
    assert packed.dtype == torch.int32
    unpacked = unpack_int32_to_int(packed, bits, orig_cols=cols)
    assert torch.equal(q, unpacked)


def test_pack_unpack_3d_fused_expert_roundtrip() -> None:
    torch.manual_seed(7)
    q = torch.randint(0, 16, (4, 16, 64), dtype=torch.int32)
    packed = pack_int_to_int32(q, 4)
    assert packed.shape == (4, 16, 8)
    unpacked = unpack_int32_to_int(packed, 4, orig_cols=64)
    assert torch.equal(q, unpacked)


def test_quantize_and_pack_tensor_pack_quantized_sym_and_asym() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 128, dtype=torch.bfloat16)

    packed_w4 = quantize_and_pack_tensor(w, PRESET_CATALOG["w4a16_int_g128"])
    assert set(packed_w4.keys()) == {"weight_packed", "weight_scale", "weight_shape"}
    assert packed_w4["weight_packed"].dtype == torch.int32
    assert packed_w4["weight_packed"].shape == (32, 16)
    assert packed_w4["weight_scale"].dtype == torch.float16
    assert packed_w4["weight_scale"].shape == (32, 1)
    assert torch.equal(packed_w4["weight_shape"], torch.tensor([32, 128], dtype=torch.int32))

    # Dequantize and check reasonable reconstruction error
    q_unpacked = unpack_int32_to_int(packed_w4["weight_packed"], 4, 128).to(torch.float32) - 8.0
    w_hat = q_unpacked * packed_w4["weight_scale"].to(torch.float32)
    assert torch.nn.functional.mse_loss(w.to(torch.float32), w_hat).item() < 0.05

    # Asymmetric 3-bit includes weight_zero_point
    packed_w3 = quantize_and_pack_tensor(w, PRESET_CATALOG["w3a16_int_g128"])
    assert set(packed_w3.keys()) == {
        "weight_packed",
        "weight_scale",
        "weight_zero_point",
        "weight_shape",
    }
    assert packed_w3["weight_zero_point"].dtype == torch.int32


def test_quantize_and_pack_tensor_fp8_nvfp4_mxfp4() -> None:
    torch.manual_seed(1)
    w = torch.randn(16, 64, dtype=torch.float32)

    fp8_out = quantize_and_pack_tensor(w, PRESET_CATALOG["w8a8_fp8"])
    assert set(fp8_out.keys()) == {"weight", "weight_scale"}
    assert fp8_out["weight"].shape == (16, 64)
    assert fp8_out["weight_scale"].dtype == torch.float32
    assert fp8_out["weight_scale"].shape == (16, 1)

    nvfp4_out = quantize_and_pack_tensor(w, PRESET_CATALOG["nvfp4"])
    assert set(nvfp4_out.keys()) == {
        "weight_packed",
        "weight_scale",
        "weight_shape",
        "weight_global_scale",
    }
    assert nvfp4_out["weight_packed"].dtype == torch.uint8
    assert nvfp4_out["weight_packed"].shape == (16, 32)
    assert nvfp4_out["weight_scale"].shape == (16, 4)
    assert nvfp4_out["weight_global_scale"].dtype == torch.float32
    fp4_vals = unpack_uint8_to_fp4(nvfp4_out["weight_packed"], 64)
    assert fp4_vals.shape == (16, 64)

    mxfp4_out = quantize_and_pack_tensor(w, PRESET_CATALOG["mxfp4"])
    assert set(mxfp4_out.keys()) == {"weight_packed", "weight_scale", "weight_shape"}
    assert mxfp4_out["weight_packed"].dtype == torch.uint8
    assert mxfp4_out["weight_packed"].shape == (16, 32)
    assert mxfp4_out["weight_scale"].dtype == torch.uint8
    assert mxfp4_out["weight_scale"].shape == (16, 2)


def test_streaming_rtn_packer_end_to_end(tmp_path: Path) -> None:
    model_dir = tmp_path / "src_model"
    out_dir = tmp_path / "packed_model"
    model_dir.mkdir()

    torch.manual_seed(123)
    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(128, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 128, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(32, 128, dtype=torch.bfloat16),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 128}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LlamaTokenizer"}),
        encoding="utf-8",
    )

    plan = QuantPlan(
        recipe_id="test/e2e-pack",
        model=ModelMetadata(
            repo_id=str(model_dir),
            targets=[
                QuantTarget(
                    name="model.embed_tokens",
                    role="embed",
                    module_type="Embedding",
                    shape=[32, 128],
                    param_count=32 * 128,
                ),
                QuantTarget(
                    name="model.layers.0.self_attn.q_proj",
                    layer_idx=0,
                    role="attention",
                    module_type="Linear",
                    shape=[128, 128],
                    param_count=128 * 128,
                ),
                QuantTarget(
                    name="model.layers.0.mlp.gate_proj",
                    layer_idx=0,
                    role="mlp",
                    module_type="Linear",
                    shape=[256, 128],
                    param_count=256 * 128,
                ),
                QuantTarget(
                    name="lm_head",
                    role="lm_head",
                    module_type="Linear",
                    shape=[32, 128],
                    param_count=32 * 128,
                ),
            ],
        ),
        quant_catalog={
            "w4a16_int_g128": PRESET_CATALOG["w4a16_int_g128"],
            "w8a8_fp8": PRESET_CATALOG["w8a8_fp8"],
            "bf16": PRESET_CATALOG["bf16"],
        },
        constraints={"lm_head": ConstraintRule(mode="skip")},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=5.0,
                weight_gb=0.01,
                pred_jsd=0.002,
                assignments={
                    "model.embed_tokens": "bf16",
                    "model.layers.0.self_attn.q_proj": "w8a8_fp8",
                    "model.layers.0.mlp.gate_proj": "w4a16_int_g128",
                },
            )
        ],
        active_solution_id="p_01",
    )

    result = StreamingRTNPacker().pack(plan, model_dir, out_dir)
    assert result.backend == "compressed-tensors"
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["model_type"] == "llama"
    assert saved_cfg["quantization_config"]["format"] == "mixed-precision"
    assert saved_cfg["quantization_config"]["ignore"] == ["lm_head", "model.embed_tokens"]

    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "model.layers.0.mlp.gate_proj.weight_packed" in keys
        assert "model.layers.0.mlp.gate_proj.weight_scale" in keys
        assert "model.layers.0.mlp.gate_proj.weight_shape" in keys
        assert "model.layers.0.self_attn.q_proj.weight" in keys
        assert "model.layers.0.self_attn.q_proj.weight_scale" in keys
        assert "model.layers.0.self_attn.q_proj.bias" in keys
        assert torch.equal(
            f.get_tensor("model.layers.0.self_attn.q_proj.bias"),
            tensors["model.layers.0.self_attn.q_proj.bias"],
        )
        assert torch.equal(f.get_tensor("lm_head.weight"), tensors["lm_head.weight"])
        assert torch.equal(
            f.get_tensor("model.embed_tokens.weight"), tensors["model.embed_tokens.weight"]
        )


def test_streaming_rtn_packer_multi_shard_index(tmp_path: Path) -> None:
    model_dir = tmp_path / "src_sharded"
    out_dir = tmp_path / "out_sharded"
    model_dir.mkdir()

    tensors = {
        "model.layers.0.mlp.gate_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
        "model.layers.1.mlp.gate_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    plan = QuantPlan(
        recipe_id="test/sharded",
        model=ModelMetadata(
            repo_id=str(model_dir),
            targets=[
                QuantTarget(
                    name="model.layers.0.mlp.gate_proj",
                    layer_idx=0,
                    role="mlp",
                    module_type="Linear",
                    shape=[128, 128],
                    param_count=128 * 128,
                ),
                QuantTarget(
                    name="model.layers.1.mlp.gate_proj",
                    layer_idx=1,
                    role="mlp",
                    module_type="Linear",
                    shape=[128, 128],
                    param_count=128 * 128,
                ),
            ],
        ),
        quant_catalog={"w4a16_int_g128": PRESET_CATALOG["w4a16_int_g128"]},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=4.1,
                weight_gb=0.01,
                pred_jsd=0.001,
                assignments={
                    "model.layers.0.mlp.gate_proj": "w4a16_int_g128",
                    "model.layers.1.mlp.gate_proj": "w4a16_int_g128",
                },
            )
        ],
        active_solution_id="p_01",
    )

    result = StreamingRTNPacker().pack(
        plan, model_dir, out_dir, max_shard_size_bytes=1024
    )
    index_path = out_dir / "model.safetensors.index.json"
    assert index_path.is_file()
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    assert "model.layers.0.mlp.gate_proj.weight_packed" in index_data["weight_map"]
    assert "model.layers.1.mlp.gate_proj.weight_packed" in index_data["weight_map"]
    assert str(index_path) in result.files_written


def _make_simple_ckpt_and_plan(
    model_dir: Path,
    *,
    active_solution_id: str | None = "p_01",
    tie_word_embeddings: bool = False,
    omit_lm_head_weight: bool = False,
    wrong_gate_shape: bool = False,
    extra_only_foo: bool = False,
) -> QuantPlan:
    model_dir.mkdir(parents=True, exist_ok=True)
    if extra_only_foo:
        tensors = {"foo.weight": torch.randn(32, 32, dtype=torch.bfloat16)}
    else:
        gate_shape = (64, 128) if wrong_gate_shape else (128, 128)
        tensors = {
            "model.embed_tokens.weight": torch.randn(32, 128, dtype=torch.bfloat16),
            "model.layers.0.mlp.gate_proj.weight": torch.randn(*gate_shape, dtype=torch.bfloat16),
        }
        if not omit_lm_head_weight:
            tensors["lm_head.weight"] = torch.randn(32, 128, dtype=torch.bfloat16)

    save_file(tensors, str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "tie_word_embeddings": tie_word_embeddings}),
        encoding="utf-8",
    )

    return QuantPlan(
        recipe_id="test/regression",
        model=ModelMetadata(
            repo_id=str(model_dir),
            targets=[
                QuantTarget(
                    name="model.embed_tokens",
                    role="embed",
                    module_type="Embedding",
                    shape=[32, 128],
                    param_count=32 * 128,
                ),
                QuantTarget(
                    name="model.layers.0.mlp.gate_proj",
                    layer_idx=0,
                    role="mlp",
                    module_type="Linear",
                    shape=[128, 128],
                    param_count=128 * 128,
                ),
                QuantTarget(
                    name="lm_head",
                    role="lm_head",
                    module_type="Linear",
                    shape=[32, 128],
                    param_count=32 * 128,
                ),
            ],
        ),
        quant_catalog={
            "w4a16_int_g128": PRESET_CATALOG["w4a16_int_g128"],
            "bf16": PRESET_CATALOG["bf16"],
        },
        constraints={"lm_head": ConstraintRule(mode="skip")},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=4.5,
                weight_gb=0.01,
                pred_jsd=0.001,
                assignments={
                    "model.embed_tokens": "bf16",
                    "model.layers.0.mlp.gate_proj": "w4a16_int_g128",
                },
            )
        ],
        active_solution_id=active_solution_id,
    )


def test_streaming_rtn_packer_rejects_mismatched_source_before_writing(tmp_path: Path) -> None:
    src_missing = tmp_path / "src_missing"
    out_missing = tmp_path / "out_missing"
    plan_missing = _make_simple_ckpt_and_plan(src_missing, extra_only_foo=True)

    with pytest.raises(ValueError, match="Source checkpoint verification failed"):
        StreamingRTNPacker().pack(plan_missing, src_missing, out_missing)
    assert not out_missing.exists()

    src_shape = tmp_path / "src_shape"
    out_shape = tmp_path / "out_shape"
    plan_shape = _make_simple_ckpt_and_plan(src_shape, wrong_gate_shape=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        StreamingRTNPacker().pack(plan_shape, src_shape, out_shape)
    assert not out_shape.exists()


def test_streaming_rtn_packer_allows_tied_lm_head(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_tied"
    out_dir = tmp_path / "out_tied"
    plan = _make_simple_ckpt_and_plan(
        src_dir, tie_word_embeddings=True, omit_lm_head_weight=True
    )
    result = StreamingRTNPacker().pack(plan, src_dir, out_dir)
    assert (out_dir / "model.safetensors").is_file()
    assert result.backend == "compressed-tensors"


def test_streaming_rtn_packer_solution_lookup_errors(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_sol"
    out_dir = tmp_path / "out_sol"
    plan = _make_simple_ckpt_and_plan(src_dir, active_solution_id=None)

    with pytest.raises(KeyError):
        StreamingRTNPacker().pack(plan, src_dir, out_dir, solution_id="does_not_exist")
    assert not out_dir.exists()

    with pytest.raises(ValueError, match="no active budget-feasible solution"):
        StreamingRTNPacker().pack(plan, src_dir, out_dir)
    assert not out_dir.exists()

    # Passing an explicit valid solution_id succeeds even when active_solution_id is None
    result = StreamingRTNPacker().pack(plan, src_dir, out_dir, solution_id="p_01")
    assert result.output_dir == str(out_dir)
    assert (out_dir / "model.safetensors").is_file()


def test_streaming_rtn_packer_same_dir_and_overwrite_guard(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_guard"
    out_dir = tmp_path / "out_guard"
    plan = _make_simple_ckpt_and_plan(src_dir)
    exporter = CompressedTensorsExporter()

    with pytest.raises(ValueError, match="cannot be the same"):
        exporter.pack_checkpoint(plan, src_dir, src_dir)

    # First export creates checkpoint files
    exporter.pack_checkpoint(plan, src_dir, out_dir, max_shard_size_bytes=1024)
    assert (out_dir / "model.safetensors.index.json").is_file()

    # Re-exporting without overwrite=True raises FileExistsError
    with pytest.raises(FileExistsError, match="overwrite=True"):
        exporter.pack_checkpoint(plan, src_dir, out_dir)

    # Re-exporting with overwrite=True replaces stale shards and index
    result = exporter.pack_checkpoint(plan, src_dir, out_dir, overwrite=True)
    assert (out_dir / "model.safetensors").is_file()
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert str(out_dir / "model.safetensors") in result.files_written


def test_quantize_and_pack_mse_grid_vs_minmax_matches_rtn_proxy() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 128, dtype=torch.float32)
    w[:, 0] = 45.0  # Strong outlier to differentiate mse_grid from minmax

    spec_minmax = QuantSpec(
        id="w4_minmax",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        scale_dtype="fp16",
        clip_method="minmax",
    )
    spec_mse = QuantSpec(
        id="w4_mse",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        scale_dtype="fp16",
        clip_method="mse_grid",
    )

    packed_minmax = quantize_and_pack_tensor(w, spec_minmax)
    packed_mse = quantize_and_pack_tensor(w, spec_mse)

    assert not torch.equal(packed_minmax["weight_scale"], packed_mse["weight_scale"])
    assert not torch.equal(packed_minmax["weight_packed"], packed_mse["weight_packed"])

    q_unpacked = unpack_int32_to_int(packed_mse["weight_packed"], 4, 128).to(torch.float32) - 8.0
    w_packed_dequant = q_unpacked * packed_mse["weight_scale"].to(torch.float32)
    w_proxy = rtn_fake_quant_weight(w, spec_mse)
    assert torch.allclose(w_packed_dequant, w_proxy, atol=1e-2, rtol=1e-2)


def test_quantize_and_pack_3d_moe_fp8_per_channel_scale_shape() -> None:
    torch.manual_seed(9)
    w_moe = torch.randn(4, 128, 256, dtype=torch.bfloat16)
    packed = quantize_and_pack_tensor(w_moe, PRESET_CATALOG["w8a8_fp8"])
    assert set(packed.keys()) == {"weight", "weight_scale"}
    assert packed["weight"].shape == (4, 128, 256)
    assert packed["weight_scale"].shape == (4, 128, 1)
    assert packed["weight_scale"].dtype == torch.float32


def test_quantize_and_pack_constant_asymmetric_w3_nonzero_fp16_scale() -> None:
    w_zeros = torch.zeros((16, 128), dtype=torch.bfloat16)
    w_tiny = torch.full((16, 128), 1e-7, dtype=torch.float32)
    w_const = torch.full((16, 128), 0.25, dtype=torch.bfloat16)

    for w in (w_zeros, w_tiny, w_const):
        packed = quantize_and_pack_tensor(w, PRESET_CATALOG["w3a16_int_g128"])
        assert packed["weight_scale"].dtype == torch.float16
        assert torch.all(packed["weight_scale"] > 0)
        assert packed["weight_zero_point"].dtype == torch.int32
        zp_unpacked = unpack_int32_to_int(
            packed["weight_zero_point"], 3, orig_cols=16, packed_dim=0
        )
        assert zp_unpacked.shape == (16, 1)


def test_pack_with_ct_or_fallback_delegates_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoamq_exporters.compressed_tensors.packer as packer_mod

    calls: list[tuple[tuple[int, ...], torch.dtype, int, int]] = []

    def fake_ct_pack_to_int32(
        value: torch.Tensor, num_bits: int, packed_dim: int = -1
    ) -> torch.Tensor:
        calls.append((tuple(value.shape), value.dtype, num_bits, packed_dim))
        return pack_int_to_int32(value.to(torch.int32), num_bits, packed_dim=packed_dim)

    monkeypatch.setattr(packer_mod, "HAS_COMPRESSED_TENSORS", True)
    monkeypatch.setattr(packer_mod, "_ct_pack_to_int32", fake_ct_pack_to_int32)

    spec_asym_w4 = QuantSpec(
        id="w4_asym_g64",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=64,
        weight_symmetric=False,
        scale_dtype="fp16",
    )
    w = torch.randn(16, 128, dtype=torch.float32)
    packed = quantize_and_pack_tensor(w, spec_asym_w4)
    assert len(calls) == 2
    assert calls[0] == ((16, 128), torch.uint8, 4, 1)
    assert calls[1] == ((16, 2), torch.uint8, 4, 0)
    assert packed["weight_packed"].shape == (16, 16)
    assert packed["weight_zero_point"].shape == (2, 2)
