"""Unit tests for Stage 0 IR schemas (`QuantSpec`, `QuantPlan`, `ServingConfig`, `VRAMBreakdown`)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantSpec,
    QuantTarget,
    ServingConfig,
    VRAMBreakdown,
    get_preset_specs,
)


def test_preset_catalog_and_subset_lookup() -> None:
    all_specs = get_preset_specs()
    assert set(all_specs.keys()) == set(PRESET_CATALOG.keys())
    subset = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    assert list(subset.keys()) == ["w4a16_int_g128", "w8a8_fp8", "bf16"]

    with pytest.raises(KeyError):
        get_preset_specs(["nonexistent_spec"])


def test_quantspec_validation_errors() -> None:
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_bf16", weight_dtype="bf16", weight_bits=8)
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_bits", weight_dtype="int", weight_bits=5)
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_group", weight_dtype="int", weight_bits=4, weight_group_size=0)
    with pytest.raises(ValidationError):
        QuantSpec(
            id="bad_act_group",
            weight_dtype="fp",
            weight_bits=4,
            act_dtype="fp",
            act_bits=4,
            act_granularity="per_group",
            act_group_size=None,
        )


def test_quantspec_formats_and_byte_estimation() -> None:
    bf16 = PRESET_CATALOG["bf16"]
    assert bf16.is_unquantized is True
    assert bf16.compressed_tensors_format() == "unquantized"
    w_b, m_b = bf16.estimate_param_bytes(1024, num_rows=32)
    assert w_b == 2048.0
    assert m_b == 0.0

    w4 = PRESET_CATALOG["w4a16_int_g128"]
    assert w4.compressed_tensors_format() == "pack-quantized"
    w_b, m_b = w4.estimate_param_bytes(1024, num_rows=16)
    assert w_b == 512.0
    assert m_b == 8 * 2.0  # 8 groups * fp16 scale

    w2 = PRESET_CATALOG["w2a16_int_g64"]
    w_b, m_b = w2.estimate_param_bytes(1024, num_rows=16)
    assert w_b == 256.0
    assert m_b == 16 * (2.0 + 0.25)  # 16 groups * (fp16 scale + asym 2-bit zp)

    nvfp4 = PRESET_CATALOG["nvfp4"]
    assert nvfp4.compressed_tensors_format() == "nvfp4-pack-quantized"
    w_b, m_b = nvfp4.estimate_param_bytes(1024, num_rows=16)
    assert w_b == 512.0
    assert m_b == 64 * 1.0 + 4.0  # fp8 per-16 scales + fp32 global scale

    mxfp4 = PRESET_CATALOG["mxfp4"]
    assert mxfp4.compressed_tensors_format() == "mxfp4-pack-quantized"


def test_quantplan_decision_vars_and_resolution() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.self_attn.q_proj",
            layer_idx=0,
            role="attention",
            shape=[64, 64],
            param_count=4096,
            co_assign_group_id="L00_qkv",
        ),
        QuantTarget(
            name="model.layers.0.self_attn.k_proj",
            layer_idx=0,
            role="attention",
            shape=[32, 64],
            param_count=2048,
            co_assign_group_id="L00_qkv",
        ),
        QuantTarget(
            name="lm_head",
            role="lm_head",
            shape=[256, 64],
            param_count=16384,
        ),
    ]
    plan = QuantPlan(
        recipe_id="test/tiny",
        model=ModelMetadata(
            repo_id="test/tiny",
            targets=targets,
            co_assign_groups={
                "L00_qkv": [
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                ]
            },
        ),
        quant_catalog=get_preset_specs(["w4a16_int_g128", "bf16"]),
        constraints={"lm_head": ConstraintRule(mode="skip", reason="head")},
        pareto_frontier=[
            ParetoPoint(
                id="p_00",
                avg_bpw=4.5,
                weight_gb=0.01,
                pred_jsd=0.002,
                assignments={"L00_qkv": "w4a16_int_g128"},
            )
        ],
        active_solution_id="p_00",
    )

    assert plan.decision_variable_ids() == ["L00_qkv", "lm_head"]
    resolved = plan.resolve_target_assignments()
    assert resolved == {
        "model.layers.0.self_attn.q_proj": "w4a16_int_g128",
        "model.layers.0.self_attn.k_proj": "w4a16_int_g128",
        "lm_head": "bf16",
    }

    assert plan.model.total_params == 4096 + 2048 + 16384
    auto_t = QuantTarget(name="t", shape=[16, 32])
    assert auto_t.param_count == 512
    auto_meta = ModelMetadata(repo_id="test/auto", targets=[auto_t], non_target_params=64)
    assert auto_meta.total_params == 576

    roundtrip = QuantPlan.model_validate_json(plan.model_dump_json())
    assert roundtrip == plan


def test_serving_config_and_vram_breakdown_validation() -> None:
    cfg = ServingConfig(context_length=8192, batch_size=2, vram_budget_gb=24.0)
    assert cfg.gpu_memory_utilization == 0.90

    with pytest.raises(ValidationError):
        ServingConfig(context_length=0)
    with pytest.raises(ValidationError):
        ServingConfig(gpu_memory_utilization=1.2)

    bd = VRAMBreakdown(
        weights_gb=10.0,
        metadata_gb=0.5,
        kv_cache_gb=2.0,
        ssm_state_gb=0.0,
        activation_gb=0.2,
        runtime_overhead_gb=1.1,
        total_gb=13.8,
        effective_budget_gb=21.6,
        fits_budget=True,
        avg_bpw=4.5,
        cache_mode="mha_gqa",
    )
    assert bd.fits_budget is True
