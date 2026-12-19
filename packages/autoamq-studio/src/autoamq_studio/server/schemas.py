"""Pydantic request and response DTOs for the AutoAMQ Studio server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from autoamq_core.ir import QuantPlan, ServingConfig, VRAMBreakdown


class HealthResponse(BaseModel):
    """Health check payload reporting server and GPU runtime capabilities."""

    status: Literal["ok"] = "ok"
    version: str = "1.0.0"
    torch_available: bool = False
    live_gpu: bool = False
    cuda_device_name: str | None = None


class RecipeSummary(BaseModel):
    """Lightweight summary metadata for bundled or saved `*.amq.json` recipes."""

    id: str
    recipe_id: str
    filename: str
    repo_id: str
    arch_family: str
    model_type: str
    total_params: int
    num_targets: int
    num_pareto_points: int
    active_solution_id: str | None = None


class IntrospectRequest(BaseModel):
    """Request to introspect a Hugging Face / local model or raw tensor shape map."""

    repo_id: str | None = None
    revision: str = "main"
    tensor_shapes: dict[str, list[int]] | None = None
    config: dict[str, Any] | None = None
    preset_specs: list[str] | None = None
    serving: ServingConfig = Field(default_factory=ServingConfig)
    vllm_fused_grouping: bool = True
    moe_granularity: Literal["per_layer_moe", "per_expert"] = "per_layer_moe"


class IntrospectResponse(BaseModel):
    """Initial `QuantPlan` and baseline `VRAMBreakdown` produced by introspection."""

    plan: QuantPlan
    vram: VRAMBreakdown


class VRAMEstimateRequest(BaseModel):
    """Request to recompute serving VRAM breakdown for a plan and serving config."""

    plan: QuantPlan
    serving: ServingConfig = Field(default_factory=ServingConfig)
    solution_id: str | None = None
    assignments_override: dict[str, str] | None = None


class _BaseSearchRequest(BaseModel):
    """Shared parameters for asynchronous AMQ search and re-optimization jobs."""

    plan: QuantPlan
    serving: ServingConfig = Field(default_factory=ServingConfig)
    model_path: str | None = None
    calibration_dataset: str = "wikitext2"
    num_calibration_samples: int = Field(default=32, ge=1)
    seq_len: int = Field(default=512, ge=16)
    population_size: int = Field(default=24, ge=4)
    generations: int = Field(default=15, ge=1)
    vram_budget_gb: float | None = Field(default=None, gt=0.0)
    use_synthetic: bool = False


class SearchStartRequest(_BaseSearchRequest):
    """Request to launch an asynchronous AMQ mixed-precision search job."""

    candidate_specs: list[str] | None = None


class ReoptimizeRequest(_BaseSearchRequest):
    """Request to re-optimize unlocked decision variables while respecting user locks."""

    solution_id: str | None = None
    generations: int = Field(default=10, ge=1)
    population_size: int = Field(default=20, ge=4)


class SearchJobStatus(BaseModel):
    """Snapshot of a background search or re-optimization job."""

    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    mode: Literal["search", "reoptimize"]
    generation: int = 0
    total_generations: int = 0
    progress: float = 0.0
    message: str | None = None
    error: str | None = None
    events: list[dict[str, Any]] = Field(default_factory=list)
    plan: QuantPlan | None = None


class VerifyExactRequest(BaseModel):
    """Request to evaluate exact On-the-Fly RTN JSD/PPL for a candidate assignment."""

    plan: QuantPlan
    solution_id: str | None = None
    assignments_override: dict[str, str] | None = None
    model_path: str | None = None
    calibration_dataset: str = "wikitext2"
    num_samples: int = Field(default=16, ge=1)
    seq_len: int = Field(default=512, ge=16)
    use_synthetic: bool = False


class VerifyExactResponse(BaseModel):
    """Structured result of exact proxy verification."""

    status: Literal["verified", "unavailable", "failed"]
    exact_jsd: float | None = None
    exact_ppl: float | None = None
    pred_jsd: float | None = None
    message: str


class ValidationIssueDTO(BaseModel):
    """Serializable vLLM compatibility validation issue."""

    severity: str
    code: str
    message: str
    target: str | None = None


class ExportRequest(BaseModel):
    """Request to validate, export `compressed-tensors` config/YAML, or pack a checkpoint."""

    plan: QuantPlan
    solution_id: str | None = None
    assignments_override: dict[str, str] | None = None
    model_path: str | None = None
    output_dir: str | None = None
    include_yaml: bool = True
    overwrite: bool = False


class ExportResponse(BaseModel):
    """Export result with vLLM validation status, `quantization_config`, and optional YAML/path."""

    valid: bool
    issues: list[ValidationIssueDTO] = Field(default_factory=list)
    quantization_config: dict[str, Any]
    llm_compressor_yaml: str | None = None
    packed_output_dir: str | None = None
