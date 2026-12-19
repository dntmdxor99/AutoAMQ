"""Unit tests for Milestone 1 Hub recipe utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoamq_core.hub import (
    compute_model_fingerprint,
    load_quant_plan,
    merge_user_constraints,
    save_quant_plan,
    select_solution_by_vram,
    verify_fingerprint,
)
from autoamq_core.introspect import ModelGraphIntrospector
from autoamq_core.ir import ConstraintRule, ParetoPoint, QuantPlan, get_preset_specs


def test_fingerprint_determinism_and_verification(tiny_dense_model: Any) -> None:
    meta_a = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/a")
    meta_b = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/b")

    fp_a = compute_model_fingerprint(meta_a)
    fp_b = compute_model_fingerprint(meta_b)
    assert len(fp_a) == 64
    assert fp_a == fp_b

    plan = QuantPlan(
        recipe_id="test/recipe",
        model=meta_a,
        quant_catalog=get_preset_specs(["w4a16_int_g128", "bf16"]),
    )
    assert verify_fingerprint(plan, meta_b) is True

    mutated = meta_b.model_copy(deep=True)
    mutated.targets[0].shape = [999, 64]
    assert verify_fingerprint(plan, mutated) is False


def test_save_load_merge_and_select_solution(
    tmp_path: Path,
    tiny_dense_model: Any,
) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    p1 = ParetoPoint(
        id="p_01",
        avg_bpw=3.2,
        weight_gb=4.0,
        total_vram_gb=6.0,
        pred_jsd=0.04,
        assignments={"L00_qkv": "w4a16_int_g128"},
    )
    p2 = ParetoPoint(
        id="p_02",
        avg_bpw=4.5,
        weight_gb=6.0,
        total_vram_gb=8.0,
        pred_jsd=0.01,
        assignments={"L00_qkv": "w8a8_fp8"},
    )
    p3 = ParetoPoint(
        id="p_03",
        avg_bpw=8.0,
        weight_gb=10.0,
        total_vram_gb=12.5,
        pred_jsd=0.002,
        assignments={"L00_qkv": "bf16"},
    )
    plan = QuantPlan(
        recipe_id="test/dense-plan",
        model=meta,
        quant_catalog=get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"]),
        constraints={"lm_head": ConstraintRule(mode="skip")},
        pareto_frontier=[p1, p2, p3],
        active_solution_id="p_02",
    )

    out_path = save_quant_plan(plan, tmp_path / "nested" / "recipe.amq.json")
    assert out_path.is_file()
    loaded = load_quant_plan(out_path)
    assert loaded == plan

    merged = merge_user_constraints(
        plan,
        {"L00_qkv": ConstraintRule(mode="lock", spec_id="bf16", reason="manual")},
    )
    assert "L00_qkv" in merged.constraints
    assert "lm_head" in merged.constraints
    assert "L00_qkv" not in plan.constraints

    assert select_solution_by_vram(plan, max_vram_gb=8.0) == p2
    assert select_solution_by_vram(plan, max_vram_gb=7.0) == p1
    assert select_solution_by_vram(plan, max_vram_gb=5.0) is None
