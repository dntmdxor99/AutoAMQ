"""AMQ Search Engine orchestrating Introspection, Sensitivity, Surrogate, and NSGA-II."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from autoamq_core.constraints import ConstraintEngine
from autoamq_core.hub import select_solution_by_vram
from autoamq_core.ir.plan import (
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    expand_target_assignments,
)
from autoamq_core.ir.specs import QuantSpec, pick_unquantized_spec_id
from autoamq_core.ir.vram import ServingConfig, VRAMBreakdown
from autoamq_core.proxy.evaluator import OnTheFlyProxyEvaluator
from autoamq_core.proxy.logits import TopKReferenceCache
from autoamq_core.search.nsga2 import ConstraintAwareNSGA2, NSGA2State
from autoamq_core.search.predictor import RBFSurrogatePredictor
from autoamq_core.search.sensitivity import SensitivityAnalyzer
from autoamq_core.vram import VRAMEstimator


class SearchConfig(BaseModel):
    """Hyperparameters governing sensitivity analysis, surrogate fitting, and NSGA-II search."""

    population_size: int = Field(default=40, ge=2)
    generations: int = Field(default=20, ge=1)
    exact_eval_per_gen: int = Field(default=4, ge=1)
    top_k_logits: int = Field(default=256, ge=1)
    prior_prune_top_k_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    protect_edge_blocks: bool = True
    seed: int = 42
    calibration_dataset: str | None = None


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
    """Main AutoML mixed-precision search engine for Dense, MoE, and Mamba/Hybrid LLMs."""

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
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]]]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> QuantPlan:
        """Run full AutoAMQ pipeline: Constraints -> Sensitivity -> Surrogate + NSGA-II."""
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
            prior_prune_top_k_ratio=cfg.prior_prune_top_k_ratio,
            protect_edge_blocks=cfg.protect_edge_blocks,
            seed_solutions=None,
            introspect_message="Extracting reference logits and resolving initial constraints",
            progress_cb=progress_cb,
            streaming_blocks=streaming_blocks,
            initial_hidden_states=initial_hidden_states,
            lm_head_fn=lm_head_fn,
        )

    def reoptimize_unlocked(
        self,
        plan: QuantPlan,
        model: nn.Module,
        calib_inputs: list[Any],
        serving: ServingConfig,
        search_config: SearchConfig | None = None,
        progress_cb: Callable[[SearchProgressEvent], None] | None = None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]]]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> QuantPlan:
        """Preserve locked/range/skip rules in `plan.constraints` and re-search unlocked variables."""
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
            prior_prune_top_k_ratio=0.0,
            protect_edge_blocks=False,
            seed_solutions=seed_solutions,
            introspect_message="Extracting reference logits and preserving existing constraints",
            progress_cb=progress_cb,
            streaming_blocks=streaming_blocks,
            initial_hidden_states=initial_hidden_states,
            lm_head_fn=lm_head_fn,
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
        prior_prune_top_k_ratio: float,
        protect_edge_blocks: bool,
        seed_solutions: list[dict[str, str]] | None,
        introspect_message: str,
        progress_cb: Callable[[SearchProgressEvent], None] | None,
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]]]]
        | None,
        initial_hidden_states: list[torch.Tensor] | None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> QuantPlan:
        if streaming_blocks is not None and (initial_hidden_states is None or lm_head_fn is None):
            raise ValueError(
                "streaming_blocks requires both initial_hidden_states and lm_head_fn."
            )

        if progress_cb is not None:
            progress_cb(
                SearchProgressEvent(
                    generation=0,
                    total_generations=cfg.generations,
                    phase="introspect",
                    message=introspect_message,
                )
            )

        ref_cache = self.evaluator.extract_reference(model, calib_inputs, top_k=cfg.top_k_logits)

        sensitivity = initial_sensitivity
        if sensitivity is None:
            init_space = ConstraintEngine(
                catalog=catalog,
                prior_prune_top_k_ratio=0.0,
                protect_edge_blocks=cfg.protect_edge_blocks,
            ).resolve(model=model_meta, user_constraints=user_constraints)
            if progress_cb is not None:
                progress_cb(
                    SearchProgressEvent(
                        generation=0,
                        total_generations=cfg.generations,
                        phase="sensitivity",
                        message="Analyzing per-group JSD sensitivity",
                    )
                )
            sensitivity = self.sensitivity_analyzer.analyze(
                model=model,
                model_meta=model_meta,
                calib_inputs=calib_inputs,
                catalog=init_space.effective_catalog,
                search_space=init_space,
                top_k=cfg.top_k_logits,
                ref_cache=ref_cache,
                skipped_targets=set(init_space.skipped_targets),
            )

        final_space = ConstraintEngine(
            catalog=catalog,
            prior_prune_top_k_ratio=prior_prune_top_k_ratio,
            protect_edge_blocks=protect_edge_blocks,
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
        streaming_blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]]]]
        | None = None,
        initial_hidden_states: list[torch.Tensor] | None = None,
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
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

        vram_estimator = VRAMEstimator()
        nsga2 = ConstraintAwareNSGA2(
            group_order=group_order,
            allowed_specs=allowed_specs,
            locked_specs=locked_specs,
            seed=cfg.seed,
        )
        predictor = RBFSurrogatePredictor(spec_order=spec_order, group_order=group_order)

        exact_cache: dict[tuple[tuple[str, str], ...], float] = {}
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
                    exact_samples.append(ind)
                    exact_targets.append(jsd)

            return [exact_cache[_cand_key(ind)] for ind in inds]

        pop = nsga2.sample_initial_population(
            cfg.population_size,
            catalog=catalog,
            seed_individuals=seed_solutions,
        )

        # Warm-up exact evaluations for initial surrogate fit
        warmup_count = min(len(pop), max(2, cfg.exact_eval_per_gen * 2))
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

        def _build_frontier(state: NSGA2State) -> list[ParetoPoint]:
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
            seen_keys: set[tuple[tuple[str, str], ...]] = set()
            unique_indices: list[int] = []
            for i in sorted(indices, key=lambda idx: state.objectives[idx][0]):
                key = _cand_key(state.population[i])
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_indices.append(i)

            points: list[ParetoPoint] = []
            for p_idx, idx in enumerate(unique_indices):
                ind = state.population[idx]
                key = _cand_key(ind)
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
                refreshed_objs, refreshed_cvs = _eval_batch(state.population)
                state = nsga2.select_next_generation(
                    state.population, refreshed_objs, refreshed_cvs, cfg.population_size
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

        # Ensure representative Pareto frontier points have exact JSD evaluated
        prelim_frontier = _build_frontier(state)
        if prelim_frontier:
            verify_indices = {0, len(prelim_frontier) // 2, len(prelim_frontier) - 1}
            for i in range(min(cfg.exact_eval_per_gen, len(prelim_frontier))):
                verify_indices.add(i)
            _exact_eval_batch([prelim_frontier[idx].assignments for idx in sorted(verify_indices)])
            predictor.fit(exact_samples, exact_targets)
            refreshed_objs, refreshed_cvs = _eval_batch(state.population)
            state = nsga2.select_next_generation(
                state.population, refreshed_objs, refreshed_cvs, cfg.population_size
            )

        frontier = _build_frontier(state)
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
