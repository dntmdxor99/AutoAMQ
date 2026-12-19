"""AMQ Search Engine orchestrating Introspection, Fixed-Probe Sensitivity, Ridge Surrogate, and NSGA-II + Exact Archive."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from autoamq.constraints import ConstraintEngine
from autoamq.hub import select_solution_by_vram
from autoamq.ir.plan import (
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    expand_target_assignments,
)
from autoamq.ir.specs import QuantSpec, pick_unquantized_spec_id
from autoamq.ir.vram import ServingConfig, VRAMBreakdown
from autoamq.proxy.evaluator import CapturedStreamingContext, OnTheFlyProxyEvaluator
from autoamq.proxy.logits import TopKReferenceCache
from autoamq.optimizer.nsga2 import ConstraintAwareNSGA2, NSGA2State, fast_non_dominated_sort
from autoamq.optimizer.predictor import RidgeSurrogatePredictor
from autoamq.optimizer.sensitivity import SensitivityAnalyzer
from autoamq.vram import VRAMEstimator


class SearchConfig(BaseModel):
    """Hyperparameters governing sensitivity analysis, Ridge surrogate, and NSGA-II search."""

    population_size: int = Field(default=40, ge=2)
    generations: int = Field(default=20, ge=1)
    exact_eval_per_gen: int = Field(default=4, ge=1)
    candidate_wave_size: int = Field(default=8, ge=1)
    top_k_logits: int = Field(default=256, ge=1)
    ridge_alpha: float = Field(default=1.0, gt=0.0)
    min_protected_bits: int | None = Field(default=None, ge=1)
    prior_prune_top_k_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    protect_edge_blocks: bool = False
    seed: int = 42
    calibration_dataset: str | None = None


class SearchCancelledError(RuntimeError):
    """Raised cooperatively when a running AMQ search job is cancelled."""


class SearchProgressEvent(BaseModel):
    """Progress event emitted to CLI or Studio WebSocket listeners during AMQ search."""

    generation: int
    total_generations: int
    phase: Literal["introspect", "sensitivity", "search", "finalize"]
    message: str
    pareto_frontier: list[ParetoPoint] = Field(default_factory=list)


def _compute_constraint_violation(vram: VRAMBreakdown) -> float:
    """Compute non-negative VRAM budget violation in GiB."""
    if vram.effective_budget_gb is not None:
        return max(0.0, float(vram.total_gb - vram.effective_budget_gb))
    return 0.0


class AMQSearchEngine:
    """AutoML mixed-precision search engine with Ridge surrogate and Exact Archive protection."""

    def __init__(
        self,
        evaluator: OnTheFlyProxyEvaluator | None = None,
        sensitivity_analyzer: SensitivityAnalyzer | None = None,
    ) -> None:
        self.evaluator = evaluator or OnTheFlyProxyEvaluator()
        self.sensitivity_analyzer = sensitivity_analyzer or SensitivityAnalyzer(self.evaluator)

    def search(
        self,
        model: nn.Module,
        model_meta: ModelMetadata,
        calib_inputs: list[Any],
        catalog: dict[str, QuantSpec],
        serving: ServingConfig,
        user_constraints: dict[str, ConstraintRule] | None = None,
        search_config: SearchConfig | None = None,
        progress_cb: Callable[[SearchProgressEvent], None] | None = None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]] | None]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> QuantPlan:
        """Run full AutoAMQ pipeline: Constraints -> Fixed-Probe Sensitivity -> Ridge + NSGA-II + Exact Archive."""
        if not catalog:
            raise ValueError("QuantSpec catalog must not be empty.")
        cfg = search_config or SearchConfig()
        slug = model_meta.repo_id.rstrip("/").split("/")[-1].lower().replace(" ", "-")
        return self._execute_search(
            recipe_id=f"autoamq/{slug}-mixed",
            model=model,
            model_meta=model_meta,
            calib_inputs=calib_inputs,
            catalog=catalog,
            serving=serving,
            user_constraints=user_constraints,
            cfg=cfg,
            initial_sensitivity=None,
            seed_solutions=None,
            introspect_message="Extracting reference logits and capturing per-layer templates",
            progress_cb=progress_cb,
            streaming_blocks=streaming_blocks,
            initial_hidden_states=initial_hidden_states,
            lm_head_fn=lm_head_fn,
            cancel_check=cancel_check,
        )

    def reoptimize_unlocked(
        self,
        plan: QuantPlan,
        model: nn.Module,
        calib_inputs: list[Any],
        serving: ServingConfig,
        search_config: SearchConfig | None = None,
        progress_cb: Callable[[SearchProgressEvent], None] | None = None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]] | None]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> QuantPlan:
        """Preserve all constraint rules in `plan.constraints` and re-search unlocked variables."""
        if not plan.quant_catalog:
            raise ValueError("QuantPlan.quant_catalog must not be empty.")
        cfg = search_config or SearchConfig()
        seed_solutions = [dict(pt.assignments) for pt in plan.pareto_frontier if pt.assignments]
        updated = self._execute_search(
            recipe_id=plan.recipe_id,
            model=model,
            model_meta=plan.model,
            calib_inputs=calib_inputs,
            catalog=plan.quant_catalog,
            serving=serving,
            user_constraints=plan.constraints,
            cfg=cfg,
            initial_sensitivity=dict(plan.sensitivity) if plan.sensitivity else None,
            seed_solutions=seed_solutions,
            introspect_message="Extracting reference logits and preserving existing constraints",
            progress_cb=progress_cb,
            streaming_blocks=streaming_blocks,
            initial_hidden_states=initial_hidden_states,
            lm_head_fn=lm_head_fn,
            cancel_check=cancel_check,
        )
        if plan.constraints:
            updated.constraints = dict(plan.constraints)
        return updated

    def _execute_search(
        self,
        recipe_id: str,
        model: nn.Module,
        model_meta: ModelMetadata,
        calib_inputs: list[Any],
        catalog: dict[str, QuantSpec],
        serving: ServingConfig,
        user_constraints: dict[str, ConstraintRule] | None,
        cfg: SearchConfig,
        initial_sensitivity: dict[str, float] | None,
        seed_solutions: list[dict[str, str]] | None,
        introspect_message: str,
        progress_cb: Callable[[SearchProgressEvent], None] | None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]] | None]]
        | None,
        initial_hidden_states: list[torch.Tensor] | None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> QuantPlan:
        def _check_cancelled() -> None:
            if cancel_check is not None and cancel_check():
                raise SearchCancelledError("Search cancelled by request.")

        if streaming_blocks is not None and (initial_hidden_states is None or lm_head_fn is None):
            raise ValueError(
                "streaming_blocks requires both initial_hidden_states and lm_head_fn."
            )
        _check_cancelled()

        if progress_cb is not None:
            progress_cb(
                SearchProgressEvent(
                    generation=0,
                    total_generations=cfg.generations,
                    phase="introspect",
                    message=introspect_message,
                )
            )

        # Phase 0: Try Per-Layer Catcher auto-discovery for Block Streaming if caller didn't supply manual blocks.
        auto_ctx: CapturedStreamingContext | None = None
        if streaming_blocks is None:
            auto_ctx = self.evaluator.capture_reference_and_layers(
                model, calib_inputs, top_k=cfg.top_k_logits
            )

        ref_cache = (
            auto_ctx.ref_cache
            if auto_ctx is not None
            else self.evaluator.extract_reference(model, calib_inputs, top_k=cfg.top_k_logits)
        )
        _check_cancelled()

        # Fixed-probe sensitivity BEFORE optional pruning.
        sensitivity = initial_sensitivity
        if sensitivity is None:
            base_space = ConstraintEngine(
                catalog=catalog,
                min_protected_bits=None,
                prior_prune_top_k_ratio=0.0,
                protect_edge_blocks=False,
            ).resolve(model=model_meta, user_constraints=user_constraints)
            if progress_cb is not None:
                progress_cb(
                    SearchProgressEvent(
                        generation=0,
                        total_generations=cfg.generations,
                        phase="sensitivity",
                        message="Analyzing per-group fixed-probe JSD sensitivity",
                    )
                )
            sensitivity = self.sensitivity_analyzer.analyze(
                model=model,
                model_meta=model_meta,
                calib_inputs=calib_inputs,
                catalog=base_space.effective_catalog,
                search_space=base_space,
                top_k=cfg.top_k_logits,
                ref_cache=ref_cache,
                streaming_ctx=auto_ctx,
                skipped_targets=set(base_space.skipped_targets),
                cancel_check=cancel_check,
            )

        _check_cancelled()
        final_space = ConstraintEngine(
            catalog=catalog,
            min_protected_bits=cfg.min_protected_bits,
            prior_prune_top_k_ratio=cfg.prior_prune_top_k_ratio,
            protect_edge_blocks=cfg.protect_edge_blocks,
        ).resolve(model=model_meta, user_constraints=user_constraints, sensitivity=sensitivity)

        group_order = list(final_space.decision_vars)
        allowed_specs = {
            var_id: (
                [final_space.locked_specs[var_id]]
                if var_id in final_space.locked_specs
                else list(final_space.allowed_specs[var_id])
            )
            for var_id in group_order
        }
        effective_constraints = final_space.to_constraint_rules(user_constraints)

        return self._run_search_loop(
            recipe_id=recipe_id,
            model=model,
            model_meta=model_meta,
            calib_inputs=calib_inputs,
            catalog=final_space.effective_catalog,
            serving=serving,
            group_order=group_order,
            allowed_specs=allowed_specs,
            locked_specs=dict(final_space.locked_specs),
            skipped_targets=set(final_space.skipped_targets),
            effective_constraints=effective_constraints,
            sensitivity=sensitivity,
            ref_cache=ref_cache,
            cfg=cfg,
            seed_solutions=seed_solutions,
            progress_cb=progress_cb,
            streaming_blocks=streaming_blocks,
            initial_hidden_states=initial_hidden_states,
            lm_head_fn=lm_head_fn,
            auto_ctx=auto_ctx,
            cancel_check=cancel_check,
        )

    def _run_search_loop(
        self,
        recipe_id: str,
        model: nn.Module,
        model_meta: ModelMetadata,
        calib_inputs: list[Any],
        catalog: dict[str, QuantSpec],
        serving: ServingConfig,
        group_order: list[str],
        allowed_specs: dict[str, list[str]],
        locked_specs: dict[str, str],
        skipped_targets: set[str],
        effective_constraints: dict[str, ConstraintRule],
        sensitivity: dict[str, float],
        ref_cache: TopKReferenceCache,
        cfg: SearchConfig,
        seed_solutions: list[dict[str, str]] | None,
        progress_cb: Callable[[SearchProgressEvent], None] | None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]] | None]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        auto_ctx: CapturedStreamingContext | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> QuantPlan:
        active_spec_ids = {sid for specs in allowed_specs.values() for sid in specs} or set(
            catalog.keys()
        )
        spec_order = sorted(
            active_spec_ids,
            key=lambda s: (
                catalog[s].weight_bits,
                catalog[s].act_bits,
                catalog[s].weight_group_size or 10**9,
                s,
            ),
        )
        default_spec = pick_unquantized_spec_id(catalog, default=spec_order[-1])

        # Exclude locked/skipped constant columns from Ridge surrogate features!
        active_groups = [
            var_id
            for var_id in group_order
            if var_id not in locked_specs and len(allowed_specs[var_id]) > 1
        ]

        vram_estimator = VRAMEstimator()
        nsga2 = ConstraintAwareNSGA2(
            group_order=group_order,
            allowed_specs=allowed_specs,
            locked_specs=locked_specs,
            seed=cfg.seed,
        )
        predictor = RidgeSurrogatePredictor(
            spec_order=spec_order,
            active_groups=active_groups,
            ridge_alpha=cfg.ridge_alpha,
        )

        # ExactArchive preserves every exact-evaluated candidate so surrogate mispredictions
        # can never dominate or evict verified high-quality exact solutions (e.g. all-w8a8_fp8).
        exact_cache: dict[tuple[tuple[str, str], ...], float] = {}
        exact_ind_by_key: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
        exact_samples: list[dict[str, str]] = []
        exact_targets: list[float] = []
        vram_cache: dict[tuple[tuple[str, str], ...], VRAMBreakdown] = {}

        def _cand_key(assign: dict[str, str]) -> tuple[tuple[str, str], ...]:
            return tuple((g, assign[g]) for g in group_order)

        def _get_vram(assign: dict[str, str]) -> VRAMBreakdown:
            key = _cand_key(assign)
            cached = vram_cache.get(key)
            if cached is not None:
                return cached
            expanded = expand_target_assignments(model_meta.targets, assign, default_spec)
            breakdown = vram_estimator.estimate(
                model=model_meta,
                catalog=catalog,
                assignments=expanded,
                serving=serving,
            )
            vram_cache[key] = breakdown
            return breakdown

        def _exact_eval_batch(inds: list[dict[str, str]]) -> list[float]:
            to_eval_keys: list[tuple[tuple[str, str], ...]] = []
            to_eval_inds: list[dict[str, str]] = []
            to_eval_expanded: list[dict[str, str]] = []
            seen_batch: set[tuple[tuple[str, str], ...]] = set()

            for ind in inds:
                key = _cand_key(ind)
                if key in exact_cache or key in seen_batch:
                    continue
                seen_batch.add(key)
                to_eval_keys.append(key)
                to_eval_inds.append(dict(ind))
                to_eval_expanded.append(
                    expand_target_assignments(model_meta.targets, ind, default_spec)
                )

            if to_eval_inds:
                if streaming_blocks is not None:
                    assert initial_hidden_states is not None and lm_head_fn is not None
                    jsds = self.evaluator.evaluate_candidates_streaming(
                        blocks=streaming_blocks,
                        initial_hidden_states=initial_hidden_states,
                        lm_head_fn=lm_head_fn,
                        ref_cache=ref_cache,
                        candidates=to_eval_expanded,
                        catalog=catalog,
                        skipped_targets=skipped_targets,
                        candidate_wave_size=cfg.candidate_wave_size,
                    )
                elif auto_ctx is not None:
                    blocks = [
                        (prefix, blk_mod, None)
                        for prefix, blk_mod in zip(
                            auto_ctx.block_prefixes, auto_ctx.block_modules
                        )
                    ]
                    jsds = self.evaluator.evaluate_candidates_streaming(
                        blocks=blocks,
                        initial_hidden_states=auto_ctx.initial_hidden_states,
                        lm_head_fn=auto_ctx.lm_head_fn,
                        ref_cache=ref_cache,
                        candidates=to_eval_expanded,
                        catalog=catalog,
                        skipped_targets=skipped_targets,
                        layer_templates=auto_ctx.layer_templates,
                        candidate_wave_size=cfg.candidate_wave_size,
                    )
                else:
                    jsds = [
                        self.evaluator.evaluate_single(
                            model=model,
                            calib_inputs=calib_inputs,
                            ref_cache=ref_cache,
                            target_assignments=expanded,
                            catalog=catalog,
                            skipped_targets=skipped_targets,
                        )
                        for expanded in to_eval_expanded
                    ]

                for key, ind, jsd in zip(to_eval_keys, to_eval_inds, jsds):
                    exact_cache[key] = jsd
                    exact_ind_by_key[key] = ind
                    exact_samples.append(ind)
                    exact_targets.append(jsd)

            return [exact_cache[_cand_key(ind)] for ind in inds]

        pop = nsga2.sample_initial_population(
            cfg.population_size,
            catalog=catalog,
            seed_individuals=seed_solutions,
        )

        # Warm-up exact evaluations (includes all uniform anchors first so extreme specs like all-w8a8_fp8 are verified!).
        warmup_count = min(len(pop), max(len(spec_order) + 2, cfg.exact_eval_per_gen * 2))
        seen_warmup: set[tuple[tuple[str, str], ...]] = set()
        warmup_cands: list[dict[str, str]] = []
        for ind in pop:
            key = _cand_key(ind)
            if key not in seen_warmup:
                seen_warmup.add(key)
                warmup_cands.append(ind)
                if len(warmup_cands) >= warmup_count:
                    break
        _exact_eval_batch(warmup_cands)
        predictor.fit(exact_samples, exact_targets)

        def _eval_batch(batch: list[dict[str, str]]) -> tuple[list[tuple[float, float]], list[float]]:
            preds = predictor.predict_batch(batch)
            objs: list[tuple[float, float]] = []
            cvs: list[float] = []
            for ind, pred_jsd in zip(batch, preds):
                vram = _get_vram(ind)
                key = _cand_key(ind)
                qual_obj = exact_cache[key] if key in exact_cache else max(0.0, float(pred_jsd))
                objs.append((float(vram.weights_gb + vram.metadata_gb), qual_obj))
                cvs.append(_compute_constraint_violation(vram))
            return objs, cvs

        def _exact_archive_non_dominated() -> list[dict[str, str]]:
            """Return non-dominated solutions from the verified ExactArchive alone."""
            if not exact_ind_by_key:
                return []
            archive_inds = list(exact_ind_by_key.values())
            archive_objs: list[tuple[float, float]] = []
            archive_cvs: list[float] = []
            for ind in archive_inds:
                vram = _get_vram(ind)
                archive_objs.append(
                    (float(vram.weights_gb + vram.metadata_gb), exact_cache[_cand_key(ind)])
                )
                archive_cvs.append(_compute_constraint_violation(vram))
            fronts = fast_non_dominated_sort(archive_objs, archive_cvs)
            return [archive_inds[i] for i in fronts[0]] if fronts else []

        def _build_frontier(state: NSGA2State, *, include_exact_archive: bool = True) -> list[ParetoPoint]:
            # Combine rank-0 population solutions with exact-archive non-dominated solutions
            # so unverified surrogate under-predictions can NEVER evict a verified exact solution.
            pool_by_key: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
            if include_exact_archive:
                for ind in _exact_archive_non_dominated():
                    pool_by_key[_cand_key(ind)] = ind

            feasible_indices = [
                i
                for i, (r, cv) in enumerate(zip(state.ranks, state.constraint_violations))
                if r == 0 and cv <= 0.0
            ]
            indices = (
                feasible_indices
                if feasible_indices
                else [i for i, r in enumerate(state.ranks) if r == 0]
            )
            for i in indices:
                ind = state.population[i]
                pool_by_key.setdefault(_cand_key(ind), ind)

            # Separate exact-verified points (always preserved if non-dominated among exact)
            # and unverified surrogate points (kept only if not dominated by exact points).
            exact_keys = [k for k in pool_by_key if k in exact_cache]
            surr_keys = [k for k in pool_by_key if k not in exact_cache]

            kept_keys: list[tuple[tuple[str, str], ...]] = list(exact_keys)
            if surr_keys:
                all_keys = exact_keys + surr_keys
                all_objs: list[tuple[float, float]] = []
                all_cvs: list[float] = []
                for k in all_keys:
                    ind = pool_by_key[k]
                    vram = _get_vram(ind)
                    q_val = exact_cache[k] if k in exact_cache else predictor.predict(ind)
                    all_objs.append((float(vram.weights_gb + vram.metadata_gb), q_val))
                    all_cvs.append(_compute_constraint_violation(vram))
                fronts = fast_non_dominated_sort(all_objs, all_cvs)
                rank0_keys = {all_keys[i] for i in (fronts[0] if fronts else [])}
                for k in surr_keys:
                    if k in rank0_keys:
                        kept_keys.append(k)

            # Prefer feasible points if any exist
            feasible_keys = [
                k for k in kept_keys if _compute_constraint_violation(_get_vram(pool_by_key[k])) <= 0.0
            ]
            final_keys = feasible_keys if feasible_keys else kept_keys
            final_keys.sort(key=lambda k: _get_vram(pool_by_key[k]).weights_gb + _get_vram(pool_by_key[k]).metadata_gb)

            points: list[ParetoPoint] = []
            for p_idx, key in enumerate(final_keys):
                ind = pool_by_key[key]
                vram = _get_vram(ind)
                pred_val = max(0.0, float(predictor.predict(ind)))
                points.append(
                    ParetoPoint(
                        id=f"p_{p_idx:02d}",
                        avg_bpw=round(vram.avg_bpw, 4),
                        weight_gb=round(vram.weights_gb + vram.metadata_gb, 6),
                        total_vram_gb=round(vram.total_gb, 6),
                        pred_jsd=round(pred_val, 8),
                        exact_jsd=round(exact_cache[key], 8) if key in exact_cache else None,
                        assignments=dict(ind),
                    )
                )
            return points

        init_objs, init_cvs = _eval_batch(pop)
        state = nsga2.select_next_generation(pop, init_objs, init_cvs, cfg.population_size)

        for gen in range(1, cfg.generations + 1):
            if cancel_check is not None and cancel_check():
                raise SearchCancelledError("Search cancelled by request.")
            state = nsga2.step(state, _eval_batch)

            unseen: list[tuple[float, dict[str, str]]] = []
            seen_cand_keys: set[tuple[tuple[str, str], ...]] = set()
            for target_rank in (0, None):
                for idx, (rank, ind) in enumerate(zip(state.ranks, state.population)):
                    if target_rank is not None and rank != target_rank:
                        continue
                    key = _cand_key(ind)
                    if key not in exact_cache and key not in seen_cand_keys:
                        seen_cand_keys.add(key)
                        unseen.append((state.objectives[idx][0], ind))
                if unseen:
                    break

            unseen.sort(key=lambda item: item[0])
            if unseen:
                n_pick = min(cfg.exact_eval_per_gen, len(unseen))
                if n_pick == len(unseen):
                    picked = [item[1] for item in unseen]
                else:
                    step_idx = [
                        int(round(k * (len(unseen) - 1) / max(1, n_pick - 1)))
                        for k in range(n_pick)
                    ]
                    picked = [unseen[i][1] for i in dict.fromkeys(step_idx)]
                _exact_eval_batch(picked)
                predictor.fit(exact_samples, exact_targets)
                # Merge exact-archive elites into survival pool so they stay active for crossover.
                merged_pop = list(state.population)
                seen_pop = {_cand_key(ind) for ind in merged_pop}
                for elite in _exact_archive_non_dominated():
                    ek = _cand_key(elite)
                    if ek not in seen_pop:
                        seen_pop.add(ek)
                        merged_pop.append(elite)
                refreshed_objs, refreshed_cvs = _eval_batch(merged_pop)
                state = nsga2.select_next_generation(
                    merged_pop, refreshed_objs, refreshed_cvs, cfg.population_size
                )

            if progress_cb is not None:
                frontier = _build_frontier(state)
                progress_cb(
                    SearchProgressEvent(
                        generation=gen,
                        total_generations=cfg.generations,
                        phase="search",
                        message=(
                            f"Generation {gen}/{cfg.generations}: "
                            f"{len(frontier)} Pareto points ({len(exact_cache)} exact evals)"
                        ),
                        pareto_frontier=frontier,
                    )
                )

        # Ensure representative frontier points have exact JSD evaluated
        if cancel_check is not None and cancel_check():
            raise SearchCancelledError("Search cancelled by request.")
        prelim_frontier = _build_frontier(state)
        if prelim_frontier:
            verify_indices = {0, len(prelim_frontier) // 2, len(prelim_frontier) - 1}
            for i in range(min(cfg.exact_eval_per_gen, len(prelim_frontier))):
                verify_indices.add(i)
            _exact_eval_batch([prelim_frontier[idx].assignments for idx in sorted(verify_indices)])
            predictor.fit(exact_samples, exact_targets)

        frontier = _build_frontier(state, include_exact_archive=True)
        plan = QuantPlan(
            recipe_id=recipe_id,
            model=model_meta,
            quant_catalog=dict(catalog),
            constraints=effective_constraints,
            sensitivity=sensitivity,
            pareto_frontier=frontier,
            active_solution_id=None,
            surrogate_predictor=predictor.to_ir(),
            provenance=Provenance(calibration_dataset=cfg.calibration_dataset),
        )

        finalize_msg = f"Finalized QuantPlan with {len(frontier)} Pareto solutions"
        if frontier:
            if serving.vram_budget_gb is not None:
                effective_budget = serving.vram_budget_gb * serving.gpu_memory_utilization
                best_pt = select_solution_by_vram(plan, max_vram_gb=effective_budget)
                if best_pt is not None:
                    plan.active_solution_id = best_pt.id
                else:
                    min_vram = min(
                        pt.total_vram_gb if pt.total_vram_gb is not None else pt.weight_gb
                        for pt in frontier
                    )
                    note = (
                        f"No Pareto solution fits effective VRAM budget {effective_budget:.3f} GiB "
                        f"(minimum total VRAM: {min_vram:.3f} GiB, "
                        f"excess: +{min_vram - effective_budget:.3f} GiB)."
                    )
                    plan.provenance.notes = note
                    finalize_msg = f"{finalize_msg}. {note}"
            else:
                plan.active_solution_id = frontier[len(frontier) // 2].id

        if progress_cb is not None:
            progress_cb(
                SearchProgressEvent(
                    generation=cfg.generations,
                    total_generations=cfg.generations,
                    phase="finalize",
                    message=finalize_msg,
                    pareto_frontier=frontier,
                )
            )

        return plan
