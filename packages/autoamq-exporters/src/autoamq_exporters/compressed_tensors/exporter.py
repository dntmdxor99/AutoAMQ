"""`CompressedTensorsExporter` implementing `BaseExporter` for vLLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from autoamq_core.ir import QuantPlan
from autoamq_exporters.base import BaseExporter, ExportResult, ValidationIssue
from autoamq_exporters.compressed_tensors.config_builder import build_compressed_tensors_config
from autoamq_exporters.compressed_tensors.llm_compressor import (
    export_llm_compressor_python,
    export_llm_compressor_yaml,
)
from autoamq_exporters.compressed_tensors.packer import StreamingRTNPacker
from autoamq_exporters.compressed_tensors.validator import validate_vllm_compatibility

ExportTrack = Literal["track_a", "track_b"]


class CompressedTensorsExporter(BaseExporter):
    """vLLM `compressed-tensors` exporter supporting Track A (streaming RTN) and Track B (`llm-compressor`)."""

    name: str = "compressed-tensors"

    def validate(self, plan: QuantPlan, solution_id: str | None = None) -> list[ValidationIssue]:
        """Validate `QuantPlan` compatibility with vLLM `compressed-tensors`."""
        return validate_vllm_compatibility(plan, solution_id=solution_id)

    def export_config(self, plan: QuantPlan, solution_id: str | None = None) -> dict[str, Any]:
        """Build `compressed-tensors` `quantization_config` dictionary."""
        return build_compressed_tensors_config(plan, solution_id=solution_id)

    def pack_checkpoint(
        self,
        plan: QuantPlan,
        model_path: str | Path,
        output_dir: str | Path,
        solution_id: str | None = None,
        **kwargs: Any,
    ) -> ExportResult:
        """Export either a packed checkpoint (`track_a`, default) or `llm-compressor` recipe (`track_b`)."""
        track: ExportTrack = kwargs.get("track", "track_a")

        if track == "track_a":
            max_shard_size_bytes = kwargs.get("max_shard_size_bytes", 4 * 1024**3)
            overwrite = bool(kwargs.get("overwrite", False))
            return StreamingRTNPacker().pack(
                plan=plan,
                model_path=model_path,
                output_dir=output_dir,
                solution_id=solution_id,
                max_shard_size_bytes=max_shard_size_bytes,
                overwrite=overwrite,
            )

        if track == "track_b":
            issues = self.validate(plan, solution_id=solution_id)
            errors = [issue for issue in issues if issue.severity == "error"]
            if errors:
                summary = "; ".join(f"[{e.code}] {e.message}" for e in errors)
                raise ValueError(f"QuantPlan failed vLLM compatibility validation: {summary}")

            dst_dir = Path(output_dir)
            dst_dir.mkdir(parents=True, exist_ok=True)
            algorithm = kwargs.get("algorithm", "rtn")
            model_id_override = kwargs.get("model_id_override") or str(model_path)

            config_dict = self.export_config(plan, solution_id=solution_id)
            yaml_str = export_llm_compressor_yaml(
                plan, solution_id=solution_id, algorithm=algorithm
            )
            py_str = export_llm_compressor_python(
                plan,
                model_id_override=model_id_override,
                output_dir=str(dst_dir),
                solution_id=solution_id,
                algorithm=algorithm,
            )

            yaml_path = dst_dir / "recipe.yaml"
            py_path = dst_dir / "quantize_llmcompressor.py"
            cfg_path = dst_dir / "quantization_config.json"

            yaml_path.write_text(yaml_str, encoding="utf-8")
            py_path.write_text(py_str, encoding="utf-8")
            cfg_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

            return ExportResult(
                backend=self.name,
                output_dir=str(dst_dir),
                config_dict=config_dict,
                issues=issues,
                files_written=[str(yaml_path), str(py_path), str(cfg_path)],
            )

        raise ValueError(f"Unsupported export track '{track}'. Expected 'track_a' or 'track_b'.")
