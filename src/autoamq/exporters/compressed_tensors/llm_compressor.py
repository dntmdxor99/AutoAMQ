"""`llm-compressor` integration for Track B recipe YAML and Track A checkpoint delegation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml

from autoamq.exporters.compressed_tensors.config_builder import build_compressed_tensors_config
from autoamq.ir import QuantPlan

LLMCompressorAlgorithm = Literal["rtn", "gptq", "awq"]

_SUPPORTED_ALGORITHMS = frozenset({"rtn", "gptq", "awq"})


def _validate_algorithm(algorithm: str) -> None:
    if algorithm not in _SUPPORTED_ALGORITHMS:
        supported = ", ".join(sorted(_SUPPORTED_ALGORITHMS))
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected one of: {supported}.")


def build_llm_compressor_recipe_dict(
    plan: QuantPlan,
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
) -> dict[str, Any]:
    """Build an `llm-compressor` recipe dictionary from a `QuantPlan`.

    Fixes the upstream `AWQModifier` bug: `AWQModifier` is a smoothing modifier and MUST
    be chained before `QuantizationModifier(config_groups=..., ignore=...)`.
    """
    _validate_algorithm(algorithm)
    ct_config = build_compressed_tensors_config(plan, solution_id)

    modifier_body: dict[str, Any] = {
        "ignore": ct_config["ignore"],
        "config_groups": ct_config["config_groups"],
    }

    if algorithm == "rtn":
        modifiers: dict[str, Any] = {
            "QuantizationModifier": modifier_body,
        }
    elif algorithm == "gptq":
        modifiers = {
            "GPTQModifier": modifier_body,
        }
    else:
        # Upstream llm-compressor requires AWQModifier + QuantizationModifier chaining!
        modifiers = {
            "AWQModifier": {
                "ignore": ct_config["ignore"],
                "config_groups": ct_config["config_groups"],
            },
            "QuantizationModifier": modifier_body,
        }

    recipe: dict[str, Any] = {
        "quant_stage": {
            "quant_modifiers": modifiers,
        }
    }

    return recipe


def export_llm_compressor_yaml(
    plan: QuantPlan,
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
) -> str:
    """Serialize an `llm-compressor` quantization recipe as YAML."""
    recipe_dict = build_llm_compressor_recipe_dict(
        plan, solution_id=solution_id, algorithm=algorithm
    )
    header = ""
    if plan.model.arch_family in ("moe", "hybrid"):
        header = (
            "# Recommended llm-compressor oneshot kwargs for MoE/Hybrid models:\n"
            "#   pipeline='sequential', moe_calibrate_all_experts=True\n"
        )
    return header + yaml.safe_dump(recipe_dict, sort_keys=False)


def _needs_calibration(plan: QuantPlan, ct_config: dict[str, Any], algorithm: str) -> bool:
    """Return True if quantization requires calibration data (GPTQ, AWQ, or static/local W4A4)."""
    if algorithm in ("gptq", "awq"):
        return True
    for group in ct_config.get("config_groups", {}).values():
        act = group.get("input_activations")
        if isinstance(act, dict) and act.get("dynamic") in (False, "local"):
            return True
    return False


def delegate_pack_to_llm_compressor(
    plan: QuantPlan,
    model_path: str | Path,
    output_dir: str | Path,
    solution_id: str | None = None,
    algorithm: LLMCompressorAlgorithm = "rtn",
    dataset: str | None = None,
    num_calibration_samples: int = 128,
    max_seq_length: int = 2048,
    trust_remote_code: bool = False,
) -> list[str]:
    """Delegate Track A checkpoint packing directly to upstream `llm-compressor`.

    - Uses `llmcompressor.model_free_ptq` (when available) or `oneshot` for data-free RTN.
    - Uses `oneshot(..., pipeline="sequential", moe_calibrate_all_experts=True)` for
      calibrated algorithms (GPTQ, AWQ, W4A4 NVFP4) or MoE/Hybrid architectures.
    """
    _validate_algorithm(algorithm)
    try:
        import llmcompressor
        from llmcompressor import oneshot
    except ImportError as exc:
        raise ImportError(
            "Track A checkpoint packing delegates to `llm-compressor`, which is not installed. "
            "Install with: pip install 'autoamq[vllm]' (or use `--track track_b` to emit recipe.yaml)."
        ) from exc

    ct_config = build_compressed_tensors_config(plan, solution_id=solution_id)
    recipe_yaml = export_llm_compressor_yaml(plan, solution_id=solution_id, algorithm=algorithm)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = dst_dir / "recipe.yaml"
    recipe_path.write_text(recipe_yaml, encoding="utf-8")

    requires_calib = _needs_calibration(plan, ct_config, algorithm)
    model_free_fn = getattr(llmcompressor, "model_free_ptq", None)
    config_groups = ct_config.get("config_groups") or {}
    is_single_scheme = (
        len(config_groups) == 1
        and ct_config.get("format") not in ("mixed-precision", "dense")
    )

    if not requires_calib and callable(model_free_fn) and is_single_scheme:
        # Data-free single-scheme streaming PTQ path (zero calibration required, minimal VRAM)
        single_scheme = next(iter(config_groups.values()))
        model_free_fn(
            model_stub=str(model_path),
            save_directory=str(dst_dir),
            scheme=single_scheme,
            ignore=ct_config["ignore"],
        )
    else:
        if requires_calib and not dataset:
            raise ValueError(
                f"Algorithm '{algorithm}' or static/NVFP4 activation format requires a calibration "
                "dataset. Pass `dataset='wikitext'` (or another HF dataset ID) for Track A, "
                "or export a Track B recipe."
            )
        oneshot_kwargs: dict[str, Any] = {
            "model": str(model_path),
            "recipe": str(recipe_path),
            "output_dir": str(dst_dir),
            "trust_remote_code_model": trust_remote_code,
            "pipeline": "sequential" if requires_calib else "datafree",
        }
        if requires_calib:
            oneshot_kwargs["dataset"] = dataset
            oneshot_kwargs["num_calibration_samples"] = num_calibration_samples
            oneshot_kwargs["max_seq_length"] = max_seq_length
        if plan.model.arch_family in ("moe", "hybrid"):
            oneshot_kwargs["moe_calibrate_all_experts"] = True

        oneshot(**oneshot_kwargs)

    written = sorted(str(p) for p in dst_dir.iterdir() if p.is_file())
    return written
