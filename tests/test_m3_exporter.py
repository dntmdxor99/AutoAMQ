"""M3 tests: CompressedTensorsExporter schema validation, validator rules, Track A/B delegation."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import yaml
from compressed_tensors.quantization import QuantizationConfig

from autoamq.exporters.compressed_tensors import (
    CompressedTensorsExporter,
    build_compressed_tensors_config,
    export_llm_compressor_yaml,
    validate_vllm_compatibility,
)
from autoamq.ir import (
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantTarget,
    get_preset_specs,
)


def _sample_plan(
    assignments: dict[str, str],
    spec_ids: list[str],
    *,
    tie_word_embeddings: bool = False,
    arch_family: str = "dense",
    constraints: dict[str, ConstraintRule] | None = None,
) -> QuantPlan:
    targets = [
        QuantTarget(name="model.embed_tokens", role="embed", module_type="Embedding", shape=[128, 256]),
        QuantTarget(name="model.layers.0.self_attn.q_proj", layer_idx=0, role="attention", shape=[256, 256], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.self_attn.k_proj", layer_idx=0, role="attention", shape=[256, 256], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.self_attn.v_proj", layer_idx=0, role="attention", shape=[256, 256], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.self_attn.o_proj", layer_idx=0, role="attention", shape=[256, 256]),
        QuantTarget(name="model.layers.0.mlp.gate_proj", layer_idx=0, role="mlp", shape=[512, 256], co_assign_group_id="L000_gate_up"),
        QuantTarget(name="model.layers.0.mlp.up_proj", layer_idx=0, role="mlp", shape=[512, 256], co_assign_group_id="L000_gate_up"),
        QuantTarget(name="model.layers.0.mlp.down_proj", layer_idx=0, role="mlp", shape=[256, 512]),
        QuantTarget(name="lm_head", role="lm_head", shape=[128, 256]),
    ]
    meta = ModelMetadata(
        repo_id="test/llama",
        arch_family=arch_family,  # type: ignore[arg-type]
        config_snapshot={"tie_word_embeddings": tie_word_embeddings},
        targets=targets,
    )
    catalog = get_preset_specs(spec_ids)
    base_constraints = {
        "model.embed_tokens": ConstraintRule(mode="skip"),
        "lm_head": ConstraintRule(mode="skip"),
    }
    if constraints:
        base_constraints.update(constraints)
    return QuantPlan(
        recipe_id="test/export",
        model=meta,
        quant_catalog=catalog,
        constraints=base_constraints,
        pareto_frontier=[
            ParetoPoint(
                id="p_00",
                avg_bpw=5.0,
                weight_gb=1.0,
                pred_jsd=0.01,
                assignments=assignments,
            )
        ],
        active_solution_id="p_00",
    )


def test_all_vllm_formats_pass_compressed_tensors_pydantic_validation() -> None:
    specs = [
        "w4a16_int_g128",
        "w8a8_fp8",
        "fp8_block",
        "mxfp4",
        "nvfp4",
        "bf16",
    ]
    plan = _sample_plan(
        assignments={
            "L000_qkv": "w8a8_fp8",
            "model.layers.0.self_attn.o_proj": "fp8_block",
            "L000_gate_up": "w4a16_int_g128",
            "model.layers.0.mlp.down_proj": "nvfp4",
        },
        spec_ids=specs,
    )
    issues = validate_vllm_compatibility(plan)
    assert not [i for i in issues if i.severity == "error"], issues

    cfg = build_compressed_tensors_config(plan)
    assert cfg["format"] == "mixed-precision"
    # Direct upstream QuantizationConfig deserialization must succeed!
    qc = QuantizationConfig.model_validate(cfg)
    assert qc.format == "mixed-precision"
    nv_grp = cfg["config_groups"]["group_nvfp4"]
    assert nv_grp["weights"]["strategy"] == "tensor_group"
    assert nv_grp["weights"]["scale_dtype"] == "torch.float8_e4m3fn"
    assert nv_grp["input_activations"]["dynamic"] == "local"

    # Dense (all unquantized) uses "dense", never non-standard "unquantized"
    dense_plan = _sample_plan(
        assignments={
            "L000_qkv": "bf16",
            "model.layers.0.self_attn.o_proj": "bf16",
            "L000_gate_up": "bf16",
            "model.layers.0.mlp.down_proj": "bf16",
        },
        spec_ids=["bf16"],
    )
    dense_cfg = build_compressed_tensors_config(dense_plan)
    assert dense_cfg["format"] == "dense"
    QuantizationConfig.model_validate(dense_cfg)


def test_validator_rules_bf16_skip_equivalence_tied_lm_head_and_lock() -> None:
    # bf16 + skip in same fused group must NOT trigger FUSED_GROUP_MISMATCH
    plan_ok = _sample_plan(
        assignments={"L000_qkv": "bf16", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "bf16", "model.layers.0.mlp.down_proj": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "bf16"],
        constraints={"model.layers.0.self_attn.q_proj": ConstraintRule(mode="skip")},
    )
    codes_ok = {i.code for i in validate_vllm_compatibility(plan_ok) if i.severity == "error"}
    assert "FUSED_GROUP_MISMATCH" not in codes_ok

    # Tied lm_head quantized -> hard error
    plan_tied = _sample_plan(
        assignments={"L000_qkv": "w4a16_int_g128", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "w4a16_int_g128", "model.layers.0.mlp.down_proj": "w4a16_int_g128", "lm_head": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "bf16"],
        tie_word_embeddings=True,
        constraints={"lm_head": ConstraintRule(mode="free")},
    )
    tied_errs = {i.code for i in validate_vllm_compatibility(plan_tied) if i.severity == "error"}
    assert "TIED_LM_HEAD_QUANTIZED" in tied_errs

    # Lock violation -> hard error
    plan_lock = _sample_plan(
        assignments={"L000_qkv": "w4a16_int_g128", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "w4a16_int_g128", "model.layers.0.mlp.down_proj": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "w8a8_fp8", "bf16"],
        constraints={"L000_qkv": ConstraintRule(mode="lock", spec_id="w8a8_fp8")},
    )
    lock_errs = {i.code for i in validate_vllm_compatibility(plan_lock) if i.severity == "error"}
    assert "CONSTRAINT_VIOLATION" in lock_errs


def test_track_b_awq_chaining_and_moe_hints(tmp_path: Path) -> None:
    plan = _sample_plan(
        assignments={"L000_qkv": "w8a8_fp8", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "w8a8_fp8", "model.layers.0.mlp.down_proj": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "w8a8_fp8", "bf16"],
        arch_family="moe",
    )
    yaml_text = export_llm_compressor_yaml(plan, algorithm="awq")
    assert "pipeline='sequential'" in yaml_text
    assert "moe_calibrate_all_experts=True" in yaml_text
    parsed = yaml.safe_load(yaml_text)
    assert "execution_hints" not in parsed["quant_stage"]
    modifiers = parsed["quant_stage"]["quant_modifiers"]
    # AWQModifier MUST be chained with QuantizationModifier
    assert "AWQModifier" in modifiers
    assert "QuantizationModifier" in modifiers

    # Export Track B writes recipe.yaml + quantization_config.json only (no fragile auto-script)
    out_dir = tmp_path / "track_b_out"
    res = CompressedTensorsExporter().export(
        plan=plan,
        model_path=tmp_path / "src_model",
        output_dir=out_dir,
        track="track_b",
        algorithm="awq",
    )
    assert (out_dir / "recipe.yaml").is_file()
    assert (out_dir / "quantization_config.json").is_file()
    assert not (out_dir / "quantize_llmcompressor.py").exists()
    assert len(res.files_written) == 2

    # Overwrite guard rejects non-empty dir unless overwrite=True
    with pytest.raises(FileExistsError):
        CompressedTensorsExporter().export(plan, tmp_path / "src_model", out_dir, track="track_b")


def test_track_a_delegates_to_llm_compressor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    fake_mod = types.ModuleType("llmcompressor")

    def _fake_model_free_ptq(**kwargs):
        calls.append({"fn": "model_free_ptq", **kwargs})
        Path(kwargs["save_directory"]).joinpath("config.json").write_text(json.dumps({"ok": True}))

    def _fake_oneshot(**kwargs):
        calls.append({"fn": "oneshot", **kwargs})
        Path(kwargs["output_dir"]).joinpath("config.json").write_text(json.dumps({"ok": True}))

    fake_mod.model_free_ptq = _fake_model_free_ptq  # type: ignore[attr-defined]
    fake_mod.oneshot = _fake_oneshot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llmcompressor", fake_mod)

    # 1. Mixed-precision (2+ groups) MUST route to oneshot(recipe=..., pipeline="datafree")
    mixed_plan = _sample_plan(
        assignments={"L000_qkv": "w8a8_fp8", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "w8a8_fp8", "model.layers.0.mlp.down_proj": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "w8a8_fp8", "bf16"],
    )
    mixed_dir = tmp_path / "packed_mixed"
    res_mixed = CompressedTensorsExporter().export(
        plan=mixed_plan,
        model_path=tmp_path / "src_model",
        output_dir=mixed_dir,
        track="track_a",
        algorithm="rtn",
    )
    assert res_mixed.track == "track_a"
    assert calls[-1]["fn"] == "oneshot"
    assert calls[-1]["pipeline"] == "datafree"
    assert (mixed_dir / "config.json").is_file()

    # 2. Single-scheme data-free RTN routes to model_free_ptq with single scheme dict
    single_plan = _sample_plan(
        assignments={"L000_qkv": "w4a16_int_g128", "L000_gate_up": "w4a16_int_g128", "model.layers.0.self_attn.o_proj": "w4a16_int_g128", "model.layers.0.mlp.down_proj": "w4a16_int_g128"},
        spec_ids=["w4a16_int_g128", "bf16"],
    )
    single_dir = tmp_path / "packed_single"
    res_single = CompressedTensorsExporter().export(
        plan=single_plan,
        model_path=tmp_path / "src_model",
        output_dir=single_dir,
        track="track_a",
        algorithm="rtn",
    )
    assert res_single.track == "track_a"
    assert calls[-1]["fn"] == "model_free_ptq"
    assert isinstance(calls[-1]["scheme"], dict)
    assert "format" in calls[-1]["scheme"]
    assert (single_dir / "config.json").is_file()
