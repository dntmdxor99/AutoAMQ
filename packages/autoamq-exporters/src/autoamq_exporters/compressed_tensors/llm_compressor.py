"""Track B: `llm-compressor` recipe YAML and Python script generator."""

from __future__ import annotations

import pprint
from typing import Any, Literal

import yaml

from autoamq_core.ir import QuantPlan
from autoamq_exporters.compressed_tensors.config_builder import build_compressed_tensors_config

LLMCompressorAlgorithm = Literal["rtn", "gptq", "awq"]

_ALGORITHM_MODIFIER_MAP: dict[str, tuple[str, str]] = {
    "rtn": ("llmcompressor.modifiers.quantization", "QuantizationModifier"),
    "gptq": ("llmcompressor.modifiers.quantization", "GPTQModifier"),
    "awq": ("llmcompressor.modifiers.awq", "AWQModifier"),
}


def _validate_algorithm(algorithm: str) -> tuple[str, str]:
    if algorithm not in _ALGORITHM_MODIFIER_MAP:
        supported = ", ".join(sorted(_ALGORITHM_MODIFIER_MAP))
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected one of: {supported}.")
    return _ALGORITHM_MODIFIER_MAP[algorithm]


def build_llm_compressor_recipe_dict(
    plan: QuantPlan,
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
) -> dict[str, Any]:
    """Build an `llm-compressor` recipe dictionary from a `QuantPlan`."""
    _, modifier_cls = _validate_algorithm(algorithm)
    ct_config = build_compressed_tensors_config(plan, solution_id)

    modifier_body: dict[str, Any] = {
        "ignore": ct_config["ignore"],
        "config_groups": ct_config["config_groups"],
    }
    return {
        "quant_stage": {
            "quant_modifiers": {
                modifier_cls: modifier_body,
            }
        }
    }


def export_llm_compressor_yaml(
    plan: QuantPlan,
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
) -> str:
    """Serialize an `llm-compressor` quantization recipe as YAML."""
    recipe_dict = build_llm_compressor_recipe_dict(plan, solution_id=solution_id, algorithm=algorithm)
    return yaml.safe_dump(recipe_dict, sort_keys=False)


def export_llm_compressor_python(
    plan: QuantPlan,
    model_id_override: str | None = None,
    output_dir: str = "./quantized-model",
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
) -> str:
    """Generate a standalone Python script to quantize a model via `llmcompressor.oneshot`."""
    modifier_module, modifier_cls = _validate_algorithm(algorithm)
    ct_config = build_compressed_tensors_config(plan, solution_id)

    model_id = model_id_override or plan.model.repo_id
    ignore_literal = pprint.pformat(ct_config["ignore"], indent=4, width=100)
    groups_literal = pprint.pformat(ct_config["config_groups"], indent=4, width=100)

    calibration_block = ""
    oneshot_cal_args = ""
    if algorithm in ("gptq", "awq"):
        dataset_name = plan.provenance.calibration_dataset or "HuggingFaceH4/ultrachat_200k"
        calibration_block = (
            f"DATASET_ID = {dataset_name!r}\n"
            "NUM_CALIBRATION_SAMPLES = 256\n"
            "MAX_SEQUENCE_LENGTH = 2048\n\n"
        )
        oneshot_cal_args = (
            "    dataset=DATASET_ID,\n"
            "    num_calibration_samples=NUM_CALIBRATION_SAMPLES,\n"
            "    max_seq_length=MAX_SEQUENCE_LENGTH,\n"
        )

    script = (
        f'"""AutoAMQ generated llm-compressor ({algorithm.upper()}) quantization script."""\n\n'
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from llmcompressor import oneshot\n"
        f"from {modifier_module} import {modifier_cls}\n\n"
        f"MODEL_ID = {model_id!r}\n"
        f"OUTPUT_DIR = {output_dir!r}\n"
        f"{calibration_block}"
        f"IGNORE_TARGETS = {ignore_literal}\n\n"
        f"CONFIG_GROUPS = {groups_literal}\n\n"
        f"recipe = {modifier_cls}(\n"
        "    ignore=IGNORE_TARGETS,\n"
        "    config_groups=CONFIG_GROUPS,\n"
        ")\n\n"
        'model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="auto", device_map="auto")\n'
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)\n\n"
        "oneshot(\n"
        "    model=model,\n"
        "    recipe=recipe,\n"
        f"{oneshot_cal_args}"
        "    output_dir=OUTPUT_DIR,\n"
        "    save_compressed=True,\n"
        ")\n\n"
        "tokenizer.save_pretrained(OUTPUT_DIR)\n"
    )
    return script
