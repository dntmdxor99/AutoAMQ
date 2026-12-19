"""Per-decision-variable JSD sensitivity analyzer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn

from autoamq_core.ir.plan import ModelMetadata
from autoamq_core.ir.specs import QuantSpec, pick_unquantized_spec_id
from autoamq_core.proxy.evaluator import OnTheFlyProxyEvaluator
from autoamq_core.proxy.logits import TopKReferenceCache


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


def _pick_probe_spec(
    allowed: list[str],
    catalog: dict[str, QuantSpec],
    baseline_id: str,
    probe_spec_id: str | None,
) -> str:
    """Pick lowest-bit perturbation spec from allowed candidates."""
    if probe_spec_id is not None:
        if probe_spec_id not in catalog:
            raise KeyError(f"Probe spec '{probe_spec_id}' not found in catalog.")
        return probe_spec_id
    candidates = [sid for sid in allowed if sid in catalog and sid != baseline_id]
    if not candidates:
        return baseline_id
    return min(
        candidates,
        key=lambda sid: (
            catalog[sid].is_unquantized,
            catalog[sid].weight_bits,
            catalog[sid].act_bits,
            catalog[sid].weight_group_size or 10**9,
            sid,
        ),
    )


class SensitivityAnalyzer:
    """Measures per-decision-variable JSD delta by perturbing one group at a time."""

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
        progress_cb: Callable[[int, int, str], None] | None = None,
        skipped_targets: set[str] | None = None,
    ) -> dict[str, float]:
        """Compute JSD sensitivity delta for each decision variable in `model_meta`."""
        if not catalog:
            raise ValueError("QuantSpec catalog must not be empty.")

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
            ref_cache = self.evaluator.extract_reference(model, calib_inputs, top_k=top_k)

        baseline_id = _pick_baseline_spec(effective_catalog, baseline_spec_id)
        var_to_targets: dict[str, list[str]] = {}
        for target in model_meta.targets:
            var_id = target.co_assign_group_id or target.name
            var_to_targets.setdefault(var_id, []).append(target.name)

        allowed_map: dict[str, list[str]] = (
            getattr(search_space, "allowed_specs", None) or {}
            if search_space is not None
            else {}
        )
        locked_map: dict[str, str] = (
            getattr(search_space, "locked_specs", None) or {}
            if search_space is not None
            else {}
        )

        base_assignments = {t.name: baseline_id for t in model_meta.targets}
        sensitivities: dict[str, float] = {}
        total_vars = len(var_to_targets)

        for idx, (var_id, target_names) in enumerate(var_to_targets.items(), start=1):
            allowed = allowed_map.get(var_id, list(catalog.keys()))
            if search_space is not None and (var_id in locked_map or len(allowed) <= 1):
                sensitivities[var_id] = 0.0
                if progress_cb is not None:
                    progress_cb(idx, total_vars, var_id)
                continue

            probe_id = _pick_probe_spec(allowed, effective_catalog, baseline_id, probe_spec_id)
            if probe_id == baseline_id:
                sensitivities[var_id] = 0.0
            else:
                perturbed = dict(base_assignments)
                for t_name in target_names:
                    perturbed[t_name] = probe_id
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

        return sensitivities
