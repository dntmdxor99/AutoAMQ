"""FastAPI REST and WebSocket routes for AutoAMQ Studio Live Server (Python SSOT)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from autoamq.constraints import ConstraintEngine
from autoamq.exporters.compressed_tensors import (
    CompressedTensorsExporter,
    build_compressed_tensors_config,
    export_llm_compressor_yaml,
    validate_vllm_compatibility,
)
from autoamq.graph import ModelGraphIntrospector, remap_constraints_to_runtime_meta
from autoamq.ir import (
    DEFAULT_SEARCH_SPECS,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    QuantSpec,
    ServingConfig,
    VRAMBreakdown,
    get_preset_specs,
)
from autoamq.studio.server.jobs import SearchJobManager
from autoamq.studio.server.schemas import (
    ExportRequest,
    ExportResponse,
    HealthResponse,
    IntrospectRequest,
    IntrospectResponse,
    ReoptimizeRequest,
    SearchJobStatus,
    SearchStartRequest,
    ValidationIssueDTO,
    VerifyExactRequest,
    VerifyExactResponse,
    VRAMEstimateRequest,
)
from autoamq.vram import VRAMEstimator


def _torch_runtime_info() -> tuple[bool, bool, str | None]:
    if importlib.util.find_spec("torch") is None:
        return False, False, None
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        dev_name = str(torch.cuda.get_device_name(0)) if has_cuda else None
        return True, has_cuda, dev_name
    except Exception:  # noqa: BLE001
        return False, False, None


def _estimate_vram(
    plan: QuantPlan,
    serving: ServingConfig,
    solution_id: str | None = None,
    assignments_override: dict[str, str] | None = None,
) -> VRAMBreakdown:
    assignments = plan.resolve_target_assignments(
        solution_id=solution_id,
        assignments_override=assignments_override,
    )
    return VRAMEstimator().estimate(
        model=plan.model,
        catalog=plan.quant_catalog,
        assignments=assignments,
        serving=serving,
    )


def _apply_override_to_plan(
    plan: QuantPlan,
    solution_id: str | None,
    assignments_override: dict[str, str] | None,
) -> tuple[QuantPlan, str]:
    """Return a plan copy and target solution_id reflecting any UI assignment overrides."""
    if assignments_override is None:
        sol = plan.get_solution(solution_id)
        return plan, (sol.id if sol is not None else "custom")

    updated = plan.model_copy(deep=True)
    custom_id = solution_id or updated.active_solution_id or "custom"
    try:
        base_sol = updated.get_solution(custom_id)
    except KeyError:
        base_sol = None
    merged = dict(base_sol.assignments) if base_sol is not None else {}
    merged.update(assignments_override)

    for idx, pt in enumerate(updated.pareto_frontier):
        if pt.id == custom_id:
            updated.pareto_frontier[idx] = pt.model_copy(update={"assignments": merged})
            updated.active_solution_id = custom_id
            return updated, custom_id

    updated.pareto_frontier.append(
        ParetoPoint(
            id=custom_id,
            avg_bpw=0.0,
            weight_gb=0.0,
            pred_jsd=0.0,
            assignments=merged,
        )
    )
    updated.active_solution_id = custom_id
    return updated, custom_id


def _introspect_model(req: IntrospectRequest) -> ModelMetadata:
    if not req.repo_id and not req.tensor_shapes:
        raise HTTPException(
            status_code=422,
            detail="Either 'repo_id' (HF repo or local checkpoint path) or 'tensor_shapes' must be provided.",
        )
    introspector = ModelGraphIntrospector(vllm_fused_grouping=req.vllm_fused_grouping)
    if req.tensor_shapes is not None:
        return introspector.introspect_from_state_shapes(
            tensor_shapes=req.tensor_shapes,
            repo_id=req.repo_id or "custom/tensor-shapes",
            config=req.config,
            revision=req.revision,
        )
    assert req.repo_id is not None
    try:
        return introspector.introspect_pretrained(
            model_id_or_path=req.repo_id,
            revision=req.revision,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _normalize_issue(issue: Any) -> ValidationIssueDTO:
    if isinstance(issue, ValidationIssueDTO):
        return issue
    targets = getattr(issue, "targets", None)
    target = getattr(issue, "target", None)
    if target is None and isinstance(targets, list) and targets:
        target = str(targets[0])
    return ValidationIssueDTO(
        severity=str(getattr(issue, "severity", "warning")),
        code=str(getattr(issue, "code", "validation_issue")),
        message=str(getattr(issue, "message", str(issue))),
        target=target,
    )


def _filter_catalog(
    plan_catalog: dict[str, QuantSpec],
    candidate_specs: list[str] | None,
) -> dict[str, QuantSpec]:
    if not candidate_specs:
        return dict(plan_catalog)

    presets = get_preset_specs(include_blackwell_optin=True)
    selected: dict[str, QuantSpec] = {}
    for spec_id in candidate_specs:
        if spec_id in plan_catalog:
            selected[spec_id] = plan_catalog[spec_id]
        elif spec_id in presets:
            selected[spec_id] = presets[spec_id]

    if not selected:
        raise ValueError(f"None of candidate_specs={candidate_specs!r} exist in catalog or presets.")

    for fallback_id in ("bf16", "fp16"):
        if fallback_id in plan_catalog and fallback_id not in selected:
            selected[fallback_id] = plan_catalog[fallback_id]
    return selected


def _check_path_confined(path_str: str, env_var: str = "AUTOAMQ_EXPORT_ROOT") -> Path:
    resolved = Path(path_str).resolve()
    root_raw = os.environ.get(env_var, "").strip()
    if root_raw:
        allowed_root = Path(root_raw).resolve()
        if not resolved.is_relative_to(allowed_root):
            raise HTTPException(
                status_code=403,
                detail=f"Path '{path_str}' is outside allowed {env_var}.",
            )
    return resolved


def create_router(job_manager: SearchJobManager) -> APIRouter:
    """Create the FastAPI `APIRouter` mounted under `/api`."""
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        torch_ok, cuda_ok, dev_name = _torch_runtime_info()
        return HealthResponse(
            status="ok",
            version="2.0.0",
            torch_available=torch_ok,
            live_gpu=cuda_ok,
            cuda_device_name=dev_name,
        )

    @router.post("/introspect", response_model=IntrospectResponse)
    def introspect(req: IntrospectRequest) -> IntrospectResponse:
        metadata = _introspect_model(req)
        try:
            catalog: dict[str, QuantSpec] = get_preset_specs(
                req.preset_specs or list(DEFAULT_SEARCH_SPECS)
            )
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        space = ConstraintEngine(catalog=catalog).resolve(model=metadata)
        constraints = space.to_constraint_rules()

        default_quant = "w4a16_int_g128" if "w4a16_int_g128" in catalog else next(iter(catalog))
        baseline_assignments: dict[str, str] = {
            var_id: space.locked_specs.get(
                var_id,
                default_quant
                if default_quant in space.allowed_specs[var_id]
                else space.allowed_specs[var_id][0],
            )
            for var_id in space.decision_vars
        }

        safe_slug = (metadata.repo_id or "custom").lower().replace("/", "-")
        plan = QuantPlan(
            recipe_id=f"autoamq/{safe_slug}",
            model=metadata,
            quant_catalog=space.effective_catalog,
            constraints=constraints,
            sensitivity={},
            pareto_frontier=[
                ParetoPoint(
                    id="p_00",
                    avg_bpw=4.0,
                    weight_gb=0.0,
                    pred_jsd=0.0,
                    assignments=baseline_assignments,
                )
            ],
            active_solution_id="p_00",
            provenance=Provenance(notes="Introspected baseline QuantPlan"),
        )
        vram = _estimate_vram(plan, req.serving, solution_id="p_00")
        plan.pareto_frontier[0] = plan.pareto_frontier[0].model_copy(
            update={
                "avg_bpw": vram.avg_bpw,
                "weight_gb": round(vram.weights_gb + vram.metadata_gb, 4),
                "total_vram_gb": vram.total_gb,
            }
        )
        return IntrospectResponse(plan=plan, vram=vram)

    @router.post("/vram/estimate", response_model=VRAMBreakdown)
    def estimate_vram(req: VRAMEstimateRequest) -> VRAMBreakdown:
        try:
            return _estimate_vram(
                plan=req.plan,
                serving=req.serving,
                solution_id=req.solution_id,
                assignments_override=req.assignments_override,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _validate_search_preconditions(model_path: str | None) -> None:
        torch_ok, _, _ = _torch_runtime_info()
        if not torch_ok:
            raise HTTPException(
                status_code=400,
                detail="PyTorch is not installed. Install `pip install 'autoamq[torch,studio]'`.",
            )
        if not model_path:
            raise HTTPException(
                status_code=400,
                detail="A local or Hugging Face 'model_path' is required for Live mode search.",
            )

    def _launch_search_job(
        mode: Literal["search", "reoptimize"],
        req: SearchStartRequest | ReoptimizeRequest,
    ) -> SearchJobStatus:
        _validate_search_preconditions(req.model_path)
        job_id = job_manager.create_job(mode, req.plan, req.generations)

        def _worker(emit: Any, cancel_event: Any) -> QuantPlan:
            from autoamq.optimizer import (
                AMQSearchEngine,
                SearchCancelledError,
                SearchConfig,
                SearchProgressEvent,
            )
            from autoamq.runtime import build_calibration_inputs, load_model_for_evaluation

            if cancel_event.is_set():
                raise SearchCancelledError("Search cancelled before loading model.")

            assert req.model_path is not None
            vocab_hint = int(req.plan.model.config_snapshot.get("vocab_size") or 32000)
            calib_inputs, calib_desc = build_calibration_inputs(
                model_path=req.model_path,
                dataset=req.calibration_dataset,
                num_samples=req.num_calibration_samples,
                seq_len=req.seq_len,
                synthetic=req.synthetic_calib,
                vocab_size=vocab_hint,
            )
            if cancel_event.is_set():
                raise SearchCancelledError("Search cancelled before loading model.")

            model = load_model_for_evaluation(req.model_path)
            if cancel_event.is_set():
                raise SearchCancelledError("Search cancelled after loading model.")

            device = next(model.parameters()).device
            calib_inputs = [b.to(device) for b in calib_inputs]

            # Align metadata & constraints to the loaded runtime nn.Module graph (TF 5.x MoE).
            runtime_meta = ModelGraphIntrospector(vllm_fused_grouping=True).introspect_from_module(
                model, repo_id=req.plan.model.repo_id, revision=req.plan.model.revision
            )
            remapped_constraints = (
                remap_constraints_to_runtime_meta(
                    req.plan.constraints, req.plan.model, runtime_meta
                )
                if req.plan.constraints
                else {}
            )

            search_cfg = SearchConfig(
                population_size=req.population_size,
                generations=req.generations,
                candidate_wave_size=req.candidate_wave_size,
                calibration_dataset=calib_desc,
            )
            serving = req.serving.model_copy(
                update={"vram_budget_gb": req.vram_budget_gb or req.serving.vram_budget_gb}
            )

            def _on_progress(evt: SearchProgressEvent) -> None:
                emit(evt.model_dump(mode="json"))

            engine = AMQSearchEngine()
            if mode == "search":
                assert isinstance(req, SearchStartRequest)
                catalog = _filter_catalog(req.plan.quant_catalog, req.candidate_specs)
                return engine.search(
                    model=model,
                    model_meta=runtime_meta,
                    calib_inputs=calib_inputs,
                    catalog=catalog,
                    serving=serving,
                    user_constraints=remapped_constraints or None,
                    search_config=search_cfg,
                    progress_cb=_on_progress,
                    cancel_check=cancel_event.is_set,
                )
            aligned_plan = req.plan.model_copy(
                update={"model": runtime_meta, "constraints": remapped_constraints}
            )
            return engine.reoptimize_unlocked(
                plan=aligned_plan,
                model=model,
                calib_inputs=calib_inputs,
                serving=serving,
                search_config=search_cfg,
                progress_cb=_on_progress,
                cancel_check=cancel_event.is_set,
            )

        job_manager.launch(job_id, _worker)
        status = job_manager.get_status(job_id)
        assert status is not None
        return status

    @router.post("/search/start", response_model=SearchJobStatus)
    async def start_search(req: SearchStartRequest) -> SearchJobStatus:
        return _launch_search_job("search", req)

    @router.post("/search/reoptimize", response_model=SearchJobStatus)
    async def reoptimize(req: ReoptimizeRequest) -> SearchJobStatus:
        return _launch_search_job("reoptimize", req)

    @router.get("/search/status/{job_id}", response_model=SearchJobStatus)
    def search_status(job_id: str) -> SearchJobStatus:
        status = job_manager.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return status

    @router.delete("/search/{job_id}", response_model=SearchJobStatus)
    def cancel_search(job_id: str) -> SearchJobStatus:
        status = job_manager.cancel_job(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return status

    @router.websocket("/search/ws/{job_id}")
    async def search_ws(websocket: WebSocket, job_id: str) -> None:
        if job_manager.get_status(job_id) is None:
            await websocket.close(code=4404, reason="Job not found")
            return

        await websocket.accept()
        queue = job_manager.subscribe(job_id)
        status = job_manager.get_status(job_id)
        if queue is None or status is None:
            if queue is not None:
                job_manager.unsubscribe(job_id, queue)
            await websocket.close(code=4404, reason="Job not found")
            return

        try:
            await websocket.send_text(
                json.dumps({"type": "snapshot", **status.model_dump(mode="json")})
            )
            if status.status in ("completed", "failed", "cancelled"):
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    await websocket.send_text(json.dumps(event))
                    if event.get("status") in ("completed", "failed", "cancelled"):
                        break
                except asyncio.TimeoutError:
                    await websocket.send_text(json.dumps({"type": "heartbeat"}))
        except WebSocketDisconnect:
            pass
        finally:
            job_manager.unsubscribe(job_id, queue)

    @router.post("/verify/exact", response_model=VerifyExactResponse)
    async def verify_exact(req: VerifyExactRequest) -> VerifyExactResponse:
        pred_jsd: float | None = None
        if req.plan.surrogate_predictor is not None:
            try:
                from autoamq.optimizer.predictor import RidgeSurrogatePredictor

                predictor = RidgeSurrogatePredictor.from_ir(req.plan.surrogate_predictor)
                sol = req.plan.get_solution(req.solution_id)
                asgn = dict(sol.assignments) if sol is not None else {}
                if req.assignments_override:
                    asgn.update(req.assignments_override)
                pred_jsd = float(predictor.predict(asgn))
            except Exception:  # noqa: BLE001
                pred_jsd = None

        torch_ok, _, _ = _torch_runtime_info()
        if not torch_ok or not req.model_path:
            return VerifyExactResponse(
                status="unavailable",
                pred_jsd=pred_jsd,
                message=(
                    "Exact verification requires PyTorch and 'model_path'. "
                    "Returning Ridge surrogate prediction instead."
                ),
            )

        def _run_verify() -> float:
            from autoamq.proxy import OnTheFlyProxyEvaluator
            from autoamq.runtime import build_calibration_inputs, load_model_for_evaluation

            assert req.model_path is not None
            vocab_hint = int(req.plan.model.config_snapshot.get("vocab_size") or 32000)
            calib_inputs, _ = build_calibration_inputs(
                model_path=req.model_path,
                dataset=req.calibration_dataset,
                num_samples=req.num_samples,
                seq_len=req.seq_len,
                synthetic=req.synthetic_calib,
                vocab_size=vocab_hint,
            )
            model = load_model_for_evaluation(req.model_path)
            device = next(model.parameters()).device
            calib_inputs = [b.to(device) for b in calib_inputs]

            runtime_meta = ModelGraphIntrospector(vllm_fused_grouping=True).introspect_from_module(
                model, repo_id=req.plan.model.repo_id, revision=req.plan.model.revision
            )
            remapped_constraints = (
                remap_constraints_to_runtime_meta(
                    req.plan.constraints, req.plan.model, runtime_meta
                )
                if req.plan.constraints
                else {}
            )
            aligned_plan = req.plan.model_copy(
                update={"model": runtime_meta, "constraints": remapped_constraints}
            )
            resolved = aligned_plan.resolve_target_assignments(
                solution_id=req.solution_id,
                assignments_override=req.assignments_override,
            )
            skipped_targets = set(
                ConstraintEngine(catalog=req.plan.quant_catalog or get_preset_specs())
                .resolve(model=runtime_meta, user_constraints=remapped_constraints)
                .skipped_targets
            )
            evaluator = OnTheFlyProxyEvaluator()
            ref_cache = evaluator.extract_reference(model, calib_inputs)
            return evaluator.evaluate_single(
                model=model,
                calib_inputs=calib_inputs,
                ref_cache=ref_cache,
                target_assignments=resolved,
                catalog=req.plan.quant_catalog,
                skipped_targets=skipped_targets,
            )

        try:
            async with job_manager.gpu_semaphore:
                loop = asyncio.get_running_loop()
                exact_jsd = await loop.run_in_executor(None, _run_verify)
            return VerifyExactResponse(
                status="verified",
                exact_jsd=round(float(exact_jsd), 8),
                pred_jsd=pred_jsd,
                message="Exact On-the-Fly RTN verification completed.",
            )
        except Exception as exc:  # noqa: BLE001
            return VerifyExactResponse(
                status="failed",
                pred_jsd=pred_jsd,
                message=f"Exact verification failed: {exc}",
            )

    @router.post("/export/compressed-tensors", response_model=ExportResponse)
    async def export_compressed_tensors(req: ExportRequest) -> ExportResponse:
        if req.output_dir:
            resolved_out = _check_path_confined(req.output_dir, env_var="AUTOAMQ_EXPORT_ROOT")
            if req.model_path and resolved_out == Path(req.model_path).resolve():
                raise HTTPException(
                    status_code=422,
                    detail="Export 'output_dir' must not be the same directory as 'model_path'.",
                )

        try:
            effective_plan, effective_sol_id = _apply_override_to_plan(
                req.plan, req.solution_id, req.assignments_override
            )
            raw_issues = validate_vllm_compatibility(
                plan=effective_plan,
                solution_id=effective_sol_id,
            )
            issues = [_normalize_issue(item) for item in (raw_issues or [])]
            has_error = any(i.severity.lower() == "error" for i in issues)

            ct_config = build_compressed_tensors_config(
                plan=effective_plan,
                solution_id=effective_sol_id,
            )
            yaml_text: str | None = None
            if req.include_yaml:
                yaml_text = export_llm_compressor_yaml(
                    plan=effective_plan,
                    solution_id=effective_sol_id,
                    algorithm=req.algorithm,
                )

            pack_job_id: str | None = None
            if req.output_dir and req.model_path:
                if has_error:
                    raise HTTPException(
                        status_code=422,
                        detail="Cannot pack checkpoint while vLLM validation errors exist.",
                    )
                # Asynchronous job under gpu_semaphore instead of blocking HTTP handler
                pack_job_id = job_manager.create_job("export", effective_plan, total_generations=1)

                def _pack_worker(_emit: Any, cancel_event: Any) -> str:
                    if cancel_event.is_set():
                        from autoamq.optimizer import SearchCancelledError

                        raise SearchCancelledError("Export pack cancelled before starting.")
                    res = CompressedTensorsExporter().export(
                        plan=effective_plan,
                        model_path=req.model_path or "",
                        output_dir=req.output_dir or "",
                        solution_id=effective_sol_id,
                        track="track_a",
                        algorithm=req.algorithm,
                        overwrite=req.overwrite,
                    )
                    return res.output_dir or str(req.output_dir)

                job_manager.launch(pack_job_id, _pack_worker)

            return ExportResponse(
                valid=not has_error,
                issues=issues,
                quantization_config=ct_config,
                llm_compressor_yaml=yaml_text,
                pack_job_id=pack_job_id,
            )
        except HTTPException:
            raise
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return router
