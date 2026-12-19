"""Unit tests for vLLM `compressed-tensors` config_builder."""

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
from autoamq_exporters.compressed_tensors.config_builder import (
    build_compressed_tensors_config,
)


def _sample_targets() -> list[QuantTarget]:
    return [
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
            name="model.layers.0.mlp.gate_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[512, 256],
            param_count=512 * 256,
        ),
        QuantTarget(
            name="model.layers.0.mlp.down_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[256, 512],
            param_count=256 * 512,
        ),
        QuantTarget(
            name="model.layers.0.mlp.gate",
            layer_idx=0,
            role="moe_router",
            module_type="Linear",
            shape=[8, 256],
            param_count=8 * 256,
        ),
        QuantTarget(
            name="lm_head",
            role="lm_head",
            module_type="Linear",
            shape=[32000, 256],
            param_count=32000 * 256,
        ),
    ]


def test_build_mixed_precision_config_w4a16_fp8_bf16_ignore() -> None:
    plan = QuantPlan(
        recipe_id="test/mixed",
        model=ModelMetadata(
            repo_id="test/qwen-moe",
            arch_family="moe",
            model_type="qwen3_moe",
            targets=_sample_targets(),
            co_assign_groups={
                "L00_qkv": [
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                ]
            },
        ),
        quant_catalog={
            "w4a16_int_g128": PRESET_CATALOG["w4a16_int_g128"],
            "w8a8_fp8": PRESET_CATALOG["w8a8_fp8"],
            "bf16": PRESET_CATALOG["bf16"],
        },
        constraints={
            "lm_head": ConstraintRule(mode="skip", reason="head_protection"),
            r"re:.*\.mlp\.gate$": ConstraintRule(mode="lock", spec_id="bf16", reason="router"),
        },
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=5.1,
                weight_gb=1.2,
                pred_jsd=0.005,
                assignments={
                    "L00_qkv": "w8a8_fp8",
                    "model.layers.0.mlp.gate_proj": "w4a16_int_g128",
                    "model.layers.0.mlp.down_proj": "w4a16_int_g128",
                    "model.layers.0.mlp.gate": "bf16",
                    "model.embed_tokens": "bf16",
                },
            )
        ],
        active_solution_id="p_01",
    )

    cfg = build_compressed_tensors_config(plan)
    assert cfg["quant_method"] == "compressed-tensors"
    assert cfg["format"] == "mixed-precision"
    assert cfg["quantization_status"] == "compressed"
    assert cfg["ignore"] == [
        "lm_head",
        "model.embed_tokens",
        "model.layers.0.mlp.gate",
    ]

    groups = cfg["config_groups"]
    assert set(groups.keys()) == {"group_w4a16_int_g128", "group_w8a8_fp8"}

    g_w4 = groups["group_w4a16_int_g128"]
    assert g_w4["format"] == "pack-quantized"
    assert g_w4["targets"] == [
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.gate_proj",
    ]
    assert g_w4["weights"] == {
        "num_bits": 4,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": 128,
        "dynamic": False,
    }
    assert g_w4["input_activations"] is None

    g_fp8 = groups["group_w8a8_fp8"]
    assert g_fp8["format"] == "float-quantized"
    assert g_fp8["targets"] == [
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.q_proj",
    ]
    assert g_fp8["weights"] == {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "channel",
        "dynamic": False,
    }
    assert g_fp8["input_activations"] == {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "token",
        "dynamic": True,
    }


def test_build_single_group_nvfp4_uses_group_format() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.mlp.gate_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[64, 64],
            param_count=4096,
        ),
    ]
    plan = QuantPlan(
        recipe_id="test/nvfp4",
        model=ModelMetadata(repo_id="test/dense", targets=targets),
        quant_catalog={"nvfp4": PRESET_CATALOG["nvfp4"]},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=4.5,
                weight_gb=0.1,
                pred_jsd=0.01,
                assignments={"model.layers.0.mlp.gate_proj": "nvfp4"},
            )
        ],
        active_solution_id="p_01",
    )

    cfg = build_compressed_tensors_config(plan)
    assert cfg["format"] == "nvfp4-pack-quantized"
    assert cfg["ignore"] == []
    grp = cfg["config_groups"]["group_nvfp4"]
    assert grp["input_activations"] == {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "group",
        "group_size": 16,
        "dynamic": True,
    }


def test_build_config_strict_solution_lookup() -> None:
    targets = [
        QuantTarget(
            name="model.layers.0.mlp.gate_proj",
            layer_idx=0,
            role="mlp",
            module_type="Linear",
            shape=[64, 64],
            param_count=4096,
        ),
    ]
    plan = QuantPlan(
        recipe_id="test/strict-sol",
        model=ModelMetadata(repo_id="test/dense", targets=targets),
        quant_catalog={"nvfp4": PRESET_CATALOG["nvfp4"]},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=4.5,
                weight_gb=0.1,
                pred_jsd=0.01,
                assignments={"model.layers.0.mlp.gate_proj": "nvfp4"},
            )
        ],
        active_solution_id=None,
    )

    with pytest.raises(KeyError):
        build_compressed_tensors_config(plan, solution_id="missing_id")

    with pytest.raises(ValueError, match="no active budget-feasible solution"):
        build_compressed_tensors_config(plan)

    cfg = build_compressed_tensors_config(plan, solution_id="p_01")
    assert cfg["format"] == "nvfp4-pack-quantized"
