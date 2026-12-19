"""Fixed-probe per-decision-variable JSD sensitivity analyzer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn

from autoamq.ir.plan import ModelMetadata
from autoamq.ir.specs import QuantSpec, pick_unquantized_spec_id
from autoamq.proxy.evaluator import CapturedStreamingContext, OnTheFlyProxyEvaluator
from autoamq.proxy.logits import TopKReferenceCache


def _pick_baseline_spec(catalog: dict[str, QuantSpec], baseline_spec_id: str | None) -> str:
    """Pick an unquantized (or highest-precision) baseline spec from catalog."""
    if baseline_spec_id is not None:
        if baseline_spec_id not in catalog:
            raise KeyError(f"Baseline spec '{baseline_spec_id}' not found in catalog.")
        return baseline_spec_id
    highest = max(
        catalog.keys(),
        key=lambda sid: (catalog[sid].weight_bits, catalog[sid].act_bits, sid),
    )
    return pick_unquantized_spec_id(catalog, default=highest)


def _pick_fixed_probe_spec(
    catalog: dict[str, QuantSpec],
    baseline_id: str,
    probe_spec_id: str | None,
) -> str:
    """Pick one uniform reference probe spec across all groups for fair sensitivity ranking."""
    if probe_spec_id is not None:
        if probe_spec_id not in catalog:
            raise KeyError(f"Probe spec '{probe_spec_id}' not found in catalog.")
        return probe_spec_id
    candidates = [sid for sid in catalog if sid != baseline_id and not catalog[sid].is_unquantized]
    if not candidates:
        return baseline_id
    # Prefer lowest-bit quantized spec (typically 4-bit) uniformly across all non-skipped groups.
    return min(
        candidates,
        key=lambda sid: (
            catalog[sid].weight_bits,
            catalog[sid].act_bits,
            catalog[sid].weight_group_size or 10**9,
            sid,
        ),
    )


class SensitivityAnalyzer:
    """Measures per-decision-variable JSD delta using a single fixed probe spec."""

    def __init__(self, evaluator: OnTheFlyProxyEvaluator | None = None) -> None:
        self.evaluator = evaluator or OnTheFlyProxyEvaluator()

    def analyze(
        self,
        model: nn.Module,
        model_meta: ModelMetadata,
        calib_inputs: list[Any],
        catalog: dict[str, QuantSpec],
        search_space: Any = None,
        baseline_spec_id: str | None = None,
        probe_spec_id: str | None = None,
        top_k: int = 256,
        ref_cache: TopKReferenceCache | None = None,
        streaming_ctx: CapturedStreamingContext | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        skipped_targets: set[str] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, float]:
        """Compute fixed-probe JSD sensitivity delta for each non-skipped decision variable."""
        if not catalog:
            raise ValueError("QuantSpec catalog must not be empty.")
        if cancel_check is not None and cancel_check():
            from autoamq.optimizer.engine import SearchCancelledError

            raise SearchCancelledError("Sensitivity analysis cancelled by request.")

        effective_catalog = dict(catalog)
        space_eff = getattr(search_space, "effective_catalog", None) if search_space is not None else None
        if isinstance(space_eff, dict):
            for k, v in space_eff.items():
                effective_catalog.setdefault(k, v)

        if skipped_targets is not None:
            skip_set = set(skipped_targets)
        elif search_space is not None:
            skip_set = set(getattr(search_space, "skipped_targets", None) or ())
        else:
            skip_set = set()

        if ref_cache is None:
            if streaming_ctx is not None:
                ref_cache = streaming_ctx.ref_cache
            else:
                ref_cache = self.evaluator.extract_reference(model, calib_inputs, top_k=top_k)

        baseline_id = _pick_baseline_spec(effective_catalog, baseline_spec_id)
        fixed_probe_id = _pick_fixed_probe_spec(effective_catalog, baseline_id, probe_spec_id)

        var_to_targets: dict[str, list[str]] = {}
        for target in model_meta.targets:
            var_id = target.co_assign_group_id or target.name
            var_to_targets.setdefault(var_id, []).append(target.name)

        base_assignments = {t.name: baseline_id for t in model_meta.targets}
        sensitivities: dict[str, float] = {}
        eval_vars: list[str] = []
        eval_candidates: list[dict[str, str]] = []

        for var_id, target_names in var_to_targets.items():
            # Skip variables where all targets are explicitly skipped (e.g., embed, lm_head, Conv1d).
            if all(t_name in skip_set for t_name in target_names) or fixed_probe_id == baseline_id:
                sensitivities[var_id] = 0.0
                continue
            perturbed = dict(base_assignments)
            for t_name in target_names:
                perturbed[t_name] = fixed_probe_id
            eval_vars.append(var_id)
            eval_candidates.append(perturbed)

        total_vars = len(var_to_targets)
        if eval_candidates:
            if streaming_ctx is not None:
                blocks = [
                    (prefix, blk_mod, None)
                    for prefix, blk_mod in zip(
                        streaming_ctx.block_prefixes, streaming_ctx.block_modules
                    )
                ]
                scores = self.evaluator.evaluate_candidates_streaming(
                    blocks=blocks,
                    initial_hidden_states=streaming_ctx.initial_hidden_states,
                    lm_head_fn=streaming_ctx.lm_head_fn,
                    ref_cache=ref_cache,
                    candidates=eval_candidates,
                    catalog=effective_catalog,
                    skipped_targets=skip_set,
                    layer_templates=streaming_ctx.layer_templates,
                )
                for idx, (var_id, jsd) in enumerate(zip(eval_vars, scores), start=1):
                    sensitivities[var_id] = max(0.0, float(jsd))
                    if progress_cb is not None:
                        progress_cb(idx, total_vars, var_id)
            else:
                for idx, (var_id, perturbed) in enumerate(
                    zip(eval_vars, eval_candidates), start=1
                ):
                    if cancel_check is not None and cancel_check():
                        from autoamq.optimizer.engine import SearchCancelledError

                        raise SearchCancelledError("Sensitivity analysis cancelled by request.")
                    jsd = self.evaluator.evaluate_single(
                        model=model,
                        calib_inputs=calib_inputs,
                        ref_cache=ref_cache,
                        target_assignments=perturbed,
                        catalog=effective_catalog,
                        skipped_targets=skip_set,
                    )
                    sensitivities[var_id] = max(0.0, float(jsd))
                    if progress_cb is not None:
                        progress_cb(idx, total_vars, var_id)

        # Ensure deterministic key order matching var_to_targets
        return {var_id: sensitivities.get(var_id, 0.0) for var_id in var_to_targets}
