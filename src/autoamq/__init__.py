"""AutoAMQ v2 — Top-level Python API facade (lightweight import, no forced torch dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoamq.constraints import ConstraintEngine, ResolvedSearchSpace
from autoamq.exporters.compressed_tensors import (
    CompressedTensorsExporter,
    ExportResult,
    ExportTrack,
    LLMCompressorAlgorithm,
    ValidationIssue,
)
from autoamq.hub import (
    compute_model_fingerprint,
    load_quant_plan,
    merge_user_constraints,
    save_quant_plan,
    select_solution_by_vram,
    verify_fingerprint,
)
from autoamq.graph import ModelGraphIntrospector, remap_constraints_to_runtime_meta
from autoamq.ir import (
    BLACKWELL_OPTIN_SPECS,
    DEFAULT_SEARCH_SPECS,
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    QuantSpec,
    QuantTarget,
    ServingConfig,
    VRAMBreakdown,
    get_preset_specs,
)
from autoamq.vram import VRAMEstimator

__version__ = "2.0.0"


def introspect(
    model: str | Path | Any,
    *,
    specs: list[str] | tuple[str, ...] | None = None,
    vllm_fused: bool = True,
    revision: str = "main",
    trust_remote_code: bool = False,
) -> QuantPlan:
    """Introspect a model (HF repo ID, local checkpoint path, or `nn.Module`) into a `QuantPlan`."""
    inspector = ModelGraphIntrospector(vllm_fused_grouping=vllm_fused)
    if isinstance(model, (str, Path)):
        model_meta = inspector.introspect_pretrained(
            str(model),
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
    else:
        repo_id = getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
        model_meta = inspector.introspect_from_module(model, repo_id=str(repo_id), revision=revision)

    catalog = get_preset_specs(specs)
    space = ConstraintEngine(catalog=catalog).resolve(model=model_meta)
    slug = model_meta.repo_id.rstrip("/").split("/")[-1].lower().replace(" ", "-")
    return QuantPlan(
        recipe_id=f"autoamq/{slug}-introspect",
        model=model_meta,
        quant_catalog=space.effective_catalog,
        constraints=space.to_constraint_rules(),
    )


def estimate_vram(
    plan: QuantPlan,
    *,
    serving: ServingConfig | None = None,
    solution_id: str | None = None,
    assignments_override: dict[str, str] | None = None,
) -> VRAMBreakdown:
    """Estimate per-GPU serving VRAM breakdown for a `QuantPlan`."""
    assignments = plan.resolve_target_assignments(
        solution_id=solution_id,
        assignments_override=assignments_override,
    )
    return VRAMEstimator().estimate(
        model=plan.model,
        catalog=plan.quant_catalog,
        assignments=assignments,
        serving=serving or ServingConfig(),
    )


def search(
    model: str | Path | Any,
    *,
    plan: QuantPlan | None = None,
    specs: list[str] | tuple[str, ...] = DEFAULT_SEARCH_SPECS,
    serving: ServingConfig | None = None,
    user_constraints: dict[str, ConstraintRule] | None = None,
    calib_inputs: list[Any] | None = None,
    calibration_dataset: str = "wikitext2",
    num_calib_samples: int = 8,
    calib_seq_len: int = 512,
    synthetic_calib: bool = False,
    generations: int = 20,
    population_size: int = 40,
    candidate_wave_size: int = 8,
    seed: int = 42,
    vllm_fused: bool = True,
    revision: str = "main",
    trust_remote_code: bool = False,
    progress_cb: Any = None,
) -> QuantPlan:
    """Run On-the-Fly RTN AMQ mixed-precision search (Fail-Fast before weight loading)."""
    from autoamq.runtime import build_calibration_inputs, load_model_for_evaluation
    from autoamq.optimizer import AMQSearchEngine, SearchConfig

    catalog = get_preset_specs(specs)
    merged_constraints: dict[str, ConstraintRule] = {}
    if plan is not None and plan.constraints:
        merged_constraints.update(plan.constraints)
    if user_constraints:
        merged_constraints.update(user_constraints)

    # Fail-Fast: validate calibration & tokenizer BEFORE loading full model weights when given a path.
    is_path_or_id = isinstance(model, (str, Path))
    model_str = str(model) if is_path_or_id else None
    calib_desc: str | None = None

    if calib_inputs is None:
        vocab_hint = 32000
        if plan is not None:
            vocab_hint = int(plan.model.config_snapshot.get("vocab_size") or vocab_hint)
        elif not is_path_or_id:
            vocab_hint = int(getattr(getattr(model, "config", None), "vocab_size", vocab_hint))
        elif model_str is not None:
            cfg_file = Path(model_str) / "config.json"
            if cfg_file.is_file():
                import json

                vocab_hint = int(json.loads(cfg_file.read_text(encoding="utf-8")).get("vocab_size") or vocab_hint)
        calib_inputs, calib_desc = build_calibration_inputs(
            model_path=model_str,
            dataset=calibration_dataset,
            num_samples=num_calib_samples,
            seq_len=calib_seq_len,
            seed=seed,
            synthetic=synthetic_calib,
            vocab_size=vocab_hint,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )

    if is_path_or_id:
        assert model_str is not None
        inspector = ModelGraphIntrospector(vllm_fused_grouping=vllm_fused)
        prelim_meta = (
            plan.model
            if plan is not None
            else inspector.introspect_pretrained(
                model_str, revision=revision, trust_remote_code=trust_remote_code
            )
        )
        # Validate constraints early before loading heavy weights
        if merged_constraints:
            ConstraintEngine(catalog=catalog).resolve(
                model=prelim_meta, user_constraints=merged_constraints
            )
        torch_model = load_model_for_evaluation(
            model_str, revision=revision, trust_remote_code=trust_remote_code
        )
        # Align targets & constraints to the loaded runtime nn.Module graph
        # (fixes transformers 5.x unfused safetensors -> fused 3D MoE expert mismatches).
        model_meta = inspector.introspect_from_module(
            torch_model, repo_id=model_str, revision=revision
        )
        if merged_constraints:
            merged_constraints = remap_constraints_to_runtime_meta(
                merged_constraints, prelim_meta, model_meta
            )
    else:
        torch_model = model
        inspector = ModelGraphIntrospector(vllm_fused_grouping=vllm_fused)
        repo_id = (
            getattr(getattr(torch_model, "config", None), "_name_or_path", None)
            or type(torch_model).__name__
        )
        if plan is not None:
            runtime_meta = inspector.introspect_from_module(
                torch_model, repo_id=str(plan.model.repo_id or repo_id), revision=revision
            )
            if merged_constraints:
                merged_constraints = remap_constraints_to_runtime_meta(
                    merged_constraints, plan.model, runtime_meta
                )
            model_meta = runtime_meta
        else:
            model_meta = inspector.introspect_from_module(
                torch_model, repo_id=str(repo_id), revision=revision
            )

    device = next(torch_model.parameters()).device
    moved_calib = [
        batch.to(device) if hasattr(batch, "to") else batch for batch in calib_inputs
    ]

    search_cfg = SearchConfig(
        population_size=population_size,
        generations=generations,
        candidate_wave_size=candidate_wave_size,
        seed=seed,
        calibration_dataset=calib_desc,
    )
    engine = AMQSearchEngine()
    return engine.search(
        model=torch_model,
        model_meta=model_meta,
        calib_inputs=moved_calib,
        catalog=catalog,
        serving=serving or ServingConfig(),
        user_constraints=merged_constraints or None,
        search_config=search_cfg,
        progress_cb=progress_cb,
    )


def export(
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
    """Validate and export a `QuantPlan` to vLLM `compressed-tensors` (Track A or Track B)."""
    return CompressedTensorsExporter().export(
        plan=plan,
        model_path=model_path,
        output_dir=output_dir,
        solution_id=solution_id,
        track=track,
        algorithm=algorithm,
        overwrite=overwrite,
        dataset=dataset,
        num_calibration_samples=num_calibration_samples,
        max_seq_length=max_seq_length,
        trust_remote_code=trust_remote_code,
    )


load_plan = load_quant_plan
save_plan = save_quant_plan

__all__ = [
    "BLACKWELL_OPTIN_SPECS",
    "CompressedTensorsExporter",
    "ConstraintEngine",
    "ConstraintRule",
    "DEFAULT_SEARCH_SPECS",
    "ExportResult",
    "ModelGraphIntrospector",
    "ModelMetadata",
    "PRESET_CATALOG",
    "ParetoPoint",
    "Provenance",
    "QuantPlan",
    "QuantSpec",
    "QuantTarget",
    "ResolvedSearchSpace",
    "ServingConfig",
    "VRAMBreakdown",
    "VRAMEstimator",
    "ValidationIssue",
    "__version__",
    "compute_model_fingerprint",
    "estimate_vram",
    "export",
    "get_preset_specs",
    "introspect",
    "load_plan",
    "load_quant_plan",
    "merge_user_constraints",
    "save_plan",
    "save_quant_plan",
    "search",
    "select_solution_by_vram",
    "verify_fingerprint",
]
