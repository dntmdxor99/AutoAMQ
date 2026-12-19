"""Direct `CompressedTensorsExporter` for vLLM `compressed-tensors` deployment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from autoamq.exporters.compressed_tensors.config_builder import build_compressed_tensors_config
from autoamq.exporters.compressed_tensors.llm_compressor import (
    LLMCompressorAlgorithm,
    delegate_pack_to_llm_compressor,
    export_llm_compressor_yaml,
)
from autoamq.exporters.compressed_tensors.models import ExportResult, ValidationIssue
from autoamq.exporters.compressed_tensors.validator import validate_vllm_compatibility
from autoamq.ir import QuantPlan

ExportTrack = Literal["track_a", "track_b"]


class CompressedTensorsExporter:
    """vLLM `compressed-tensors` exporter.

    - Track A: validates against vLLM/`compressed-tensors` and delegates checkpoint packing
      to upstream `llm-compressor` (`model_free_ptq` / `oneshot`), eliminating manual
      bit-packing divergence.
    - Track B: writes `recipe.yaml` + `quantization_config.json` with zero GPU/weight IO.
    """

    name: str = "compressed-tensors"

    def validate(self, plan: QuantPlan, solution_id: str | None = None) -> list[ValidationIssue]:
        """Validate `QuantPlan` compatibility with vLLM `compressed-tensors`."""
        return validate_vllm_compatibility(plan, solution_id=solution_id)

    def export_config(self, plan: QuantPlan, solution_id: str | None = None) -> dict[str, Any]:
        """Build `compressed-tensors` `quantization_config` dictionary."""
        return build_compressed_tensors_config(plan, solution_id=solution_id)

    def export(
        self,
        plan: QuantPlan,
        model_path: str | Path,
        output_dir: str | Path,
        *,
        solution_id: str | None = None,
        track: ExportTrack = "track_b",
        algorithm: LLMCompressorAlgorithm = "rtn",
        overwrite: bool = False,
        dataset: str | None = None,
        num_calibration_samples: int = 128,
        max_seq_length: int = 2048,
        trust_remote_code: bool = False,
    ) -> ExportResult:
        """Export a vLLM checkpoint (`track_a`) or `llm-compressor` recipe (`track_b`)."""
        if track not in ("track_a", "track_b"):
            raise ValueError(f"Unsupported export track '{track}'. Expected 'track_a' or 'track_b'.")

        issues = self.validate(plan, solution_id=solution_id)
        errors = [issue for issue in issues if issue.severity == "error"]
        if errors:
            summary = "; ".join(f"[{e.code}] {e.message}" for e in errors)
            raise ValueError(f"QuantPlan failed vLLM compatibility validation: {summary}")

        dst_dir = Path(output_dir)
        src_path = Path(model_path)
        if src_path.exists() and dst_dir.resolve() == src_path.resolve():
            raise ValueError("Export `output_dir` must not be the same directory as `model_path`.")
        if dst_dir.exists() and any(dst_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory '{dst_dir}' is not empty. Pass `overwrite=True` (or `--overwrite`) to proceed."
            )

        config_dict = self.export_config(plan, solution_id=solution_id)

        if track == "track_b":
            dst_dir.mkdir(parents=True, exist_ok=True)
            yaml_str = export_llm_compressor_yaml(
                plan, solution_id=solution_id, algorithm=algorithm
            )
            yaml_path = dst_dir / "recipe.yaml"
            cfg_path = dst_dir / "quantization_config.json"
            yaml_path.write_text(yaml_str, encoding="utf-8")
            cfg_path.write_text(json.dumps(config_dict, indent=2) + "\n", encoding="utf-8")
            return ExportResult(
                backend=self.name,
                track="track_b",
                output_dir=str(dst_dir),
                config_dict=config_dict,
                issues=issues,
                files_written=[str(yaml_path), str(cfg_path)],
            )

        files_written = delegate_pack_to_llm_compressor(
            plan=plan,
            model_path=model_path,
            output_dir=dst_dir,
            solution_id=solution_id,
            algorithm=algorithm,
            dataset=dataset,
            num_calibration_samples=num_calibration_samples,
            max_seq_length=max_seq_length,
            trust_remote_code=trust_remote_code,
        )
        return ExportResult(
            backend=self.name,
            track="track_a",
            output_dir=str(dst_dir),
            config_dict=config_dict,
            issues=issues,
            files_written=files_written,
        )
