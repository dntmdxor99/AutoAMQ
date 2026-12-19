"""Unit tests for vLLM `compressed-tensors` compatibility validator and registry."""

from __future__ import annotations

import pytest

from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantTarget,
)
from autoamq_exporters import (
    CompressedTensorsExporter,
    get_exporter,
    list_exporters,
)
from autoamq_exporters.compressed_tensors.validator import validate_vllm_compatibility


def _make_plan(
    targets: list[QuantTarget],
    assignments: dict[str, str],
    co_assign_groups: dict[str, list[str]] | None = None,
    constraints: dict[str, ConstraintRule] | None = None,
) -> QuantPlan:
    catalog = {
        k: PRESET_CATALOG[k]
        for k in (
            "w2a16_int_g64",
            "w3a16_int_g128",
            "w4a16_int_g128",
            "w8a8_fp8",
            "bf16",
        )
    }
    return QuantPlan(
        recipe_id="test/validator",
        model=ModelMetadata(
            repo_id="test/model",
            arch_family="hybrid",
            model_type="qwen_hybrid",
            targets=targets,
            co_assign_groups=co_assign_groups or {},
        ),
        quant_catalog=catalog,
        constraints=constraints or {},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=4.5,
                weight_gb=1.0,
                pred_jsd=0.01,
                assignments=assignments,
            )
        ],
        active_solution_id="p_01",
    )


def test_exporter_registry_contains_compressed_tensors() -> None:
    assert "compressed-tensors" in list_exporters()
    exporter = get_exporter("compressed-tensors")
    assert isinstance(exporter, CompressedTensorsExporter)


def test_validator_clean_plan_has_no_issues() -> None:
    targets = [
        QuantTarget(
            name="model.embed_tokens",
            role="embed",
            module_type="Embedding",
            shape=[32000, 256],
            param_count=32000 * 256,
        ),
        QuantTarget(
            name="model.layers.0.self_attn.q_proj",
            layer_idx=0,
            role="attention",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
            co_assign_group_id="L00_qkv",
        ),
        QuantTarget(
            name="model.layers.0.self_attn.k_proj",
            layer_idx=0,
            role="attention",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
            co_assign_group_id="L00_qkv",
        ),
        QuantTarget(
            name="model.layers.0.ssm.conv1d",
            layer_idx=0,
            role="ssm",
            module_type="Conv1d",
            shape=[256, 1, 4],
            param_count=1024,
        ),
        QuantTarget(
            name="lm_head",
            role="lm_head",
            module_type="Linear",
            shape=[32000, 256],
            param_count=32000 * 256,
        ),
    ]
    plan = _make_plan(
        targets=targets,
        assignments={
            "L00_qkv": "w4a16_int_g128",
            "model.embed_tokens": "bf16",
            "model.layers.0.ssm.conv1d": "bf16",
            "lm_head": "bf16",
        },
        co_assign_groups={
            "L00_qkv": [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
            ]
        },
        constraints={
            "lm_head": ConstraintRule(mode="skip", reason="head_protection"),
        },
    )
    issues = validate_vllm_compatibility(plan)
    assert issues == []


def test_validator_fused_group_mismatch_error() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.self_attn.q_proj",
            layer_idx=0,
            role="attention",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
            co_assign_group_id="L00_qkv",
        ),
        QuantTarget(
            name="model.layers.0.self_attn.k_proj",
            layer_idx=0,
            role="attention",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
            co_assign_group_id="L00_qkv",
        ),
    ]
    plan = _make_plan(
        targets=targets,
        assignments={
            "model.layers.0.self_attn.q_proj": "w8a8_fp8",
            "model.layers.0.self_attn.k_proj": "w4a16_int_g128",
        },
        co_assign_groups={
            "L00_qkv": [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
            ]
        },
    )
    issues = validate_vllm_compatibility(plan)
    errors = [i for i in issues if i.code == "FUSED_GROUP_MISMATCH"]
    assert len(errors) == 1
    assert errors[0].severity == "error"
    assert set(errors[0].targets) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
    }
    assert errors[0].suggestion is not None


def test_validator_sub4_warning_and_group_alignment_warning() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.mlp.gate_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[256, 200],  # 200 not divisible by 128
            param_count=256 * 200,
        ),
        QuantTarget(
            name="model.layers.0.mlp.down_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
        ),
    ]
    plan = _make_plan(
        targets=targets,
        assignments={
            "model.layers.0.mlp.gate_proj": "w3a16_int_g128",
            "model.layers.0.mlp.down_proj": "w2a16_int_g64",
        },
    )
    issues = validate_vllm_compatibility(plan)
    by_code = {i.code: i for i in issues}

    assert "SUB4_KERNEL_SUPPORT" in by_code
    assert by_code["SUB4_KERNEL_SUPPORT"].severity == "warning"
    assert set(by_code["SUB4_KERNEL_SUPPORT"].targets) == {
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.down_proj",
    }

    assert "GROUP_SIZE_ALIGNMENT" in by_code
    assert by_code["GROUP_SIZE_ALIGNMENT"].severity == "warning"
    assert by_code["GROUP_SIZE_ALIGNMENT"].targets == ["model.layers.0.mlp.gate_proj"]


def test_validator_non_linear_and_protected_targets() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.ssm.conv1d",
            layer_idx=0,
            role="ssm",
            module_type="Conv1d",
            shape=[256, 1, 4],
            param_count=1024,
        ),
        QuantTarget(
            name="model.layers.0.ssm.A_log",
            layer_idx=0,
            role="ssm",
            module_type="Param",
            shape=[16],
            param_count=16,
        ),
        QuantTarget(
            name="model.embed_tokens",
            role="embed",
            module_type="Embedding",
            shape=[1000, 128],
            param_count=128000,
        ),
        QuantTarget(
            name="model.layers.0.mlp.gate",
            layer_idx=0,
            role="moe_router",
            module_type="Linear",
            shape=[8, 128],
            param_count=1024,
        ),
        QuantTarget(
            name="lm_head",
            role="lm_head",
            module_type="Linear",
            shape=[1000, 128],
            param_count=128000,
        ),
    ]
    plan = _make_plan(
        targets=targets,
        assignments={t.name: "w8a8_fp8" for t in targets},
    )
    issues = validate_vllm_compatibility(plan)
    by_code = {i.code: i for i in issues}

    assert "NON_LINEAR_TARGET_QUANTIZED" in by_code
    assert by_code["NON_LINEAR_TARGET_QUANTIZED"].severity == "error"
    assert set(by_code["NON_LINEAR_TARGET_QUANTIZED"].targets) == {
        "model.layers.0.ssm.conv1d",
        "model.layers.0.ssm.A_log",
        "model.embed_tokens",
    }

    assert "PROTECTED_ROLE_QUANTIZED" in by_code
    assert by_code["PROTECTED_ROLE_QUANTIZED"].severity == "warning"
    assert set(by_code["PROTECTED_ROLE_QUANTIZED"].targets) == {
        "model.layers.0.mlp.gate",
        "lm_head",
    }


def test_validator_strict_solution_lookup() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.mlp.gate_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[256, 256],
            param_count=256 * 256,
        ),
    ]
    plan = _make_plan(
        targets=targets,
        assignments={"model.layers.0.mlp.gate_proj": "w4a16_int_g128"},
    )
    with pytest.raises(KeyError):
        validate_vllm_compatibility(plan, solution_id="unknown_solution")

    over_budget = plan.model_copy(update={"active_solution_id": None})
    with pytest.raises(ValueError, match="no active budget-feasible solution"):
        validate_vllm_compatibility(over_budget)
    assert validate_vllm_compatibility(over_budget, solution_id="p_01") == []
