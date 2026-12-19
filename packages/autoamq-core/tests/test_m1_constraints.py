"""Unit tests for Milestone 1 Constraint Engine."""

from __future__ import annotations

from typing import Any

from autoamq_core.constraints import ConstraintEngine
from autoamq_core.introspect import ModelGraphIntrospector
from autoamq_core.ir import ConstraintRule, get_preset_specs


def test_default_guards_and_co_assignment_dense(tiny_dense_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    catalog = get_preset_specs(["w2a16_int_g64", "w3a16_int_g128", "w4a16_int_g128", "w8a8_fp8", "bf16"])
    engine = ConstraintEngine(catalog, protect_edge_blocks=False)

    space = engine.resolve(meta)
    assert "model.embed_tokens" in space.skipped_targets
    assert "lm_head" in space.skipped_targets
    assert space.locked_specs["model.embed_tokens"] == "bf16"
    assert space.locked_specs["lm_head"] == "bf16"
    assert "L00_qkv" in space.decision_vars
    assert len(space.var_to_targets["L00_qkv"]) == 3
    assert set(space.allowed_specs["L01_qkv"]) == set(catalog.keys())


def test_default_guards_moe_router_and_mamba_non_linear(
    tiny_moe_model: Any,
    tiny_mamba_model: Any,
) -> None:
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    engine = ConstraintEngine(catalog)

    moe_meta = ModelGraphIntrospector().introspect_from_module(tiny_moe_model, repo_id="test/moe")
    moe_space = engine.resolve(moe_meta)
    assert moe_space.locked_specs["model.layers.0.mlp.gate"] == "bf16"
    assert "model.layers.0.mlp.gate" not in moe_space.skipped_targets

    mamba_meta = ModelGraphIntrospector().introspect_from_module(tiny_mamba_model, repo_id="test/mamba")
    mamba_space = engine.resolve(mamba_meta)
    assert "backbone.layers.0.mixer.conv1d" in mamba_space.skipped_targets
    assert "backbone.layers.0.mixer.A_log" in mamba_space.skipped_targets
    assert "backbone.layers.0.mixer.D" in mamba_space.skipped_targets
    assert "backbone.layers.0.mixer.in_proj" not in mamba_space.skipped_targets


def test_prior_knowledge_pruning_and_safety_fallback(tiny_dense_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    catalog = get_preset_specs(["w2a16_int_g64", "w3a16_int_g128", "w4a16_int_g128", "bf16"])
    engine = ConstraintEngine(
        catalog,
        prior_prune_top_k_ratio=0.25,
        protect_edge_blocks=True,
    )

    sensitivity = {"L01_qkv": 0.95, "L02_gate_up": 0.05}
    space = engine.resolve(meta, sensitivity=sensitivity)

    assert "w2a16_int_g64" not in space.allowed_specs["L00_qkv"]
    assert "w3a16_int_g128" not in space.allowed_specs["L00_qkv"]
    assert "w4a16_int_g128" in space.allowed_specs["L00_qkv"]

    assert "w2a16_int_g64" not in space.allowed_specs["L03_gate_up"]
    assert "w2a16_int_g64" not in space.allowed_specs["L01_qkv"]
    assert "w2a16_int_g64" in space.allowed_specs["L02_gate_up"]

    low_bit_only = get_preset_specs(["w2a16_int_g64", "w3a16_int_g128"])
    low_space = ConstraintEngine(low_bit_only, protect_edge_blocks=True).resolve(meta)
    assert len(low_space.allowed_specs["L00_qkv"]) == 2


def test_user_overrides_priority_and_validation_clamping(tiny_dense_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    catalog = get_preset_specs(["w2a16_int_g64", "w4a16_int_g128", "w8a8_fp8", "bf16"])
    engine = ConstraintEngine(catalog, protect_edge_blocks=True)

    user_constraints = {
        "model.embed_tokens": ConstraintRule(mode="free", reason="experiment"),
        "model.layers.1.self_attn.q_proj": ConstraintRule(
            mode="range", allowed_specs=["w4a16_int_g128", "w8a8_fp8"]
        ),
        "re:.*\\.o_proj$": ConstraintRule(mode="lock", spec_id="w8a8_fp8"),
        "L00_gate_up": ConstraintRule(mode="lock", spec_id="w2a16_int_g64"),
        "model.layers.2.mlp.down_proj": ConstraintRule(mode="skip"),
    }

    space = engine.resolve(meta, user_constraints=user_constraints)
    assert "model.embed_tokens" not in space.skipped_targets
    assert set(space.allowed_specs["model.embed_tokens"]) == set(catalog.keys())
    assert space.allowed_specs["L01_qkv"] == ["w4a16_int_g128", "w8a8_fp8"]
    assert space.locked_specs["model.layers.0.self_attn.o_proj"] == "w8a8_fp8"
    assert space.locked_specs["L00_gate_up"] == "w2a16_int_g64"
    assert "model.layers.2.mlp.down_proj" in space.skipped_targets

    errors = space.validate_assignment(
        {
            "L01_qkv": "w2a16_int_g64",
            "unknown_var": "bf16",
        }
    )
    assert len(errors) == 2

    clamped = space.clamp_assignment({"L01_qkv": "w2a16_int_g64", "L00_gate_up": "w8a8_fp8"})
    assert space.validate_assignment(clamped) == []
    assert clamped["L01_qkv"] == "w4a16_int_g128"
    assert clamped["L00_gate_up"] == "w2a16_int_g64"


def test_single_spec_catalog_keeps_effective_bf16_for_guards(tiny_dense_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    catalog = get_preset_specs(["w4a16_int_g128"])
    space = ConstraintEngine(catalog, protect_edge_blocks=False).resolve(meta)

    assert "bf16" in space.effective_catalog
    assert "w4a16_int_g128" in space.effective_catalog
    assert space.locked_specs["model.embed_tokens"] == "bf16"
    assert space.locked_specs["lm_head"] == "bf16"
    assert space.allowed_specs["L00_qkv"] == ["w4a16_int_g128"]
