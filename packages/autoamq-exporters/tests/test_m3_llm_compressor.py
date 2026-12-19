"""Unit tests for Track B `llm-compressor` recipe and script generator."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantTarget,
)
from autoamq_exporters import CompressedTensorsExporter
from autoamq_exporters.compressed_tensors.llm_compressor import (
    build_llm_compressor_recipe_dict,
    export_llm_compressor_python,
    export_llm_compressor_yaml,
)


def _sample_plan() -> QuantPlan:
    return QuantPlan(
        recipe_id="test/track-b",
        model=ModelMetadata(
            repo_id="Qwen/Qwen3-0.6B",
            targets=[
                QuantTarget(
                    name="model.layers.0.self_attn.q_proj",
                    layer_idx=0,
                    role="attention",
                    module_type="Linear",
                    shape=[256, 256],
                    param_count=256 * 256,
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
                    name="lm_head",
                    role="lm_head",
                    module_type="Linear",
                    shape=[32000, 256],
                    param_count=32000 * 256,
                ),
            ],
        ),
        quant_catalog={
            "w4a16_int_g128": PRESET_CATALOG["w4a16_int_g128"],
            "w8a8_fp8": PRESET_CATALOG["w8a8_fp8"],
        },
        constraints={"lm_head": ConstraintRule(mode="skip")},
        pareto_frontier=[
            ParetoPoint(
                id="p_01",
                avg_bpw=5.0,
                weight_gb=0.5,
                pred_jsd=0.004,
                assignments={
                    "model.layers.0.self_attn.q_proj": "w8a8_fp8",
                    "model.layers.0.mlp.gate_proj": "w4a16_int_g128",
                },
            )
        ],
        active_solution_id="p_01",
    )


@pytest.mark.parametrize(
    ("algorithm", "modifier_name"),
    [
        ("rtn", "QuantizationModifier"),
        ("gptq", "GPTQModifier"),
        ("awq", "AWQModifier"),
    ],
)
def test_build_recipe_dict_and_yaml(algorithm: str, modifier_name: str) -> None:
    plan = _sample_plan()
    recipe_dict = build_llm_compressor_recipe_dict(plan, algorithm=algorithm)  # type: ignore[arg-type]
    modifiers = recipe_dict["quant_stage"]["quant_modifiers"]
    assert modifier_name in modifiers
    assert modifiers[modifier_name]["ignore"] == ["lm_head"]
    assert set(modifiers[modifier_name]["config_groups"].keys()) == {
        "group_w4a16_int_g128",
        "group_w8a8_fp8",
    }

    yaml_text = export_llm_compressor_yaml(plan, algorithm=algorithm)  # type: ignore[arg-type]
    parsed = yaml.safe_load(yaml_text)
    assert parsed == recipe_dict


@pytest.mark.parametrize(
    ("algorithm", "modifier_name"),
    [
        ("rtn", "QuantizationModifier"),
        ("gptq", "GPTQModifier"),
        ("awq", "AWQModifier"),
    ],
)
def test_export_python_script_is_valid_python(algorithm: str, modifier_name: str) -> None:
    plan = _sample_plan()
    script = export_llm_compressor_python(
        plan,
        model_id_override="local/qwen-model",
        output_dir="/tmp/out-qwen",
        algorithm=algorithm,  # type: ignore[arg-type]
    )
    tree = ast.parse(script)
    assert tree is not None
    assert modifier_name in script
    assert "local/qwen-model" in script
    assert "save_compressed=True" in script
    if algorithm in ("gptq", "awq"):
        assert "num_calibration_samples" in script


def test_exporter_track_b_writes_recipe_files(tmp_path: Path) -> None:
    plan = _sample_plan()
    out_dir = tmp_path / "track_b_out"
    exporter = CompressedTensorsExporter()
    result = exporter.pack_checkpoint(
        plan,
        model_path="Qwen/Qwen3-0.6B",
        output_dir=out_dir,
        track="track_b",
        algorithm="gptq",
    )
    assert result.backend == "compressed-tensors"
    assert (out_dir / "recipe.yaml").is_file()
    assert (out_dir / "quantize_llmcompressor.py").is_file()
    assert (out_dir / "quantization_config.json").is_file()
    assert "GPTQModifier" in (out_dir / "recipe.yaml").read_text(encoding="utf-8")
