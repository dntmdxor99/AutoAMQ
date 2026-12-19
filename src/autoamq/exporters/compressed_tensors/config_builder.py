"""Builder for vLLM `compressed-tensors` `quantization_config` dictionaries."""

from __future__ import annotations

import re
from typing import Any

from autoamq.ir import PRESET_CATALOG, ConstraintRule, QuantPlan, QuantSpec, QuantTarget

_ACT_STRATEGY_MAP: dict[str, str] = {
    "per_tensor": "tensor",
    "per_token": "token",
    "per_group": "group",
}

_SCALE_DTYPE_TORCH_MAP: dict[str, str] = {
    "fp16": "torch.float16",
    "bf16": "torch.bfloat16",
    "fp32": "torch.float32",
    "fp8_e4m3": "torch.float8_e4m3fn",
    "e8m0": "torch.uint8",
}


def find_matching_constraint(plan: QuantPlan, target: QuantTarget) -> ConstraintRule | None:
    """Return the highest-priority ConstraintRule matching `target`, if any.

    Priority order: exact target FQN > co-assignment group ID > `re:` regex patterns.
    """
    if target.name in plan.constraints:
        return plan.constraints[target.name]
    if target.co_assign_group_id and target.co_assign_group_id in plan.constraints:
        return plan.constraints[target.co_assign_group_id]
    for key, rule in plan.constraints.items():
        if key.startswith("re:") and re.search(key[3:], target.name):
            return rule
    return None


def is_target_skipped(plan: QuantPlan, target: QuantTarget) -> bool:
    """Return True when `target` is covered by a `skip` constraint rule."""
    rule = find_matching_constraint(plan, target)
    return rule is not None and rule.mode == "skip"


def resolve_spec(plan: QuantPlan, spec_id: str) -> QuantSpec | None:
    """Look up a QuantSpec in `plan.quant_catalog` or fall back to `PRESET_CATALOG`."""
    if spec_id in plan.quant_catalog:
        return plan.quant_catalog[spec_id]
    return PRESET_CATALOG.get(spec_id)


def resolve_plan_assignments(
    plan: QuantPlan,
    solution_id: str | None = None,
) -> dict[str, str]:
    """Resolve target assignments after strictly validating `solution_id` and active solution."""
    sol = plan.get_solution(solution_id)
    if plan.pareto_frontier and sol is None:
        raise ValueError(
            "QuantPlan has no active budget-feasible solution; pass an explicit solution_id to export."
        )
    return plan.resolve_target_assignments(solution_id)


def _build_weights_config(spec: QuantSpec) -> dict[str, Any]:
    if spec.weight_block_structure is not None:
        strategy = "block"
    elif spec.is_nvfp4:
        strategy = "tensor_group"
    elif spec.weight_group_size is not None:
        strategy = "group"
    else:
        strategy = "channel"

    weights_cfg: dict[str, Any] = {
        "num_bits": spec.weight_bits,
        "type": "float" if spec.weight_dtype == "fp" else "int",
        "symmetric": spec.weight_symmetric,
        "strategy": strategy,
        "dynamic": False,
    }
    if spec.weight_block_structure is not None:
        weights_cfg["block_structure"] = list(spec.weight_block_structure)
    elif spec.weight_group_size is not None:
        weights_cfg["group_size"] = spec.weight_group_size

    if spec.is_nvfp4:
        weights_cfg["scale_dtype"] = "torch.float8_e4m3fn"
    elif spec.is_mxfp4:
        weights_cfg["scale_dtype"] = "torch.uint8"
    elif spec.scale_dtype == "fp32" and spec.weight_dtype == "int" and spec.act_dtype == "int":
        weights_cfg["scale_dtype"] = "torch.float32"

    return weights_cfg


def _build_input_activations_config(spec: QuantSpec) -> dict[str, Any] | None:
    if spec.act_dtype == "none":
        return None

    if spec.is_nvfp4:
        strategy = "tensor_group"
        dynamic: Any = spec.act_dynamic if spec.act_dynamic is not None else "local"
    else:
        strategy = _ACT_STRATEGY_MAP[spec.act_granularity]
        dynamic = spec.act_dynamic

    act_cfg: dict[str, Any] = {
        "num_bits": spec.act_bits,
        "type": "float" if spec.act_dtype == "fp" else "int",
        "symmetric": True,
        "strategy": strategy,
        "dynamic": dynamic,
    }
    if spec.act_granularity == "per_group" and spec.act_group_size is not None:
        act_cfg["group_size"] = spec.act_group_size
    if spec.is_nvfp4:
        act_cfg["scale_dtype"] = "torch.float8_e4m3fn"
    elif spec.is_mxfp4:
        act_cfg["scale_dtype"] = "torch.uint8"
    return act_cfg


def build_compressed_tensors_config(
    plan: QuantPlan,
    solution_id: str | None = None,
) -> dict[str, Any]:
    """Convert a `QuantPlan` solution into a vLLM `compressed-tensors` config dict."""
    assignments = resolve_plan_assignments(plan, solution_id)

    ignore_targets: set[str] = set()
    grouped_targets: dict[str, list[str]] = {}
    grouped_specs: dict[str, QuantSpec] = {}

    for target in plan.model.targets:
        rule = find_matching_constraint(plan, target)
        if rule is not None and rule.mode == "skip":
            ignore_targets.add(target.name)
            continue

        # Respect explicit lock constraint consistently during config export
        if rule is not None and rule.mode == "lock" and rule.spec_id:
            spec_id: str | None = rule.spec_id
        else:
            spec_id = assignments.get(target.name)

        if spec_id is None:
            ignore_targets.add(target.name)
            continue

        spec = resolve_spec(plan, spec_id)
        if spec is None:
            raise KeyError(
                f"Unknown QuantSpec '{spec_id}' assigned to target '{target.name}'."
            )

        if spec.is_unquantized:
            ignore_targets.add(target.name)
            continue

        grouped_specs[spec.id] = spec
        grouped_targets.setdefault(spec.id, []).append(target.name)

    config_groups: dict[str, dict[str, Any]] = {}
    group_formats: list[str] = []
    for spec_id, targets in grouped_targets.items():
        spec = grouped_specs[spec_id]
        fmt = spec.compressed_tensors_format()
        group_formats.append(fmt)
        config_groups[f"group_{spec_id}"] = {
            "format": fmt,
            "targets": sorted(targets),
            "weights": _build_weights_config(spec),
            "input_activations": _build_input_activations_config(spec),
        }

    if len(config_groups) > 1:
        top_format = "mixed-precision"
    elif len(config_groups) == 1:
        top_format = group_formats[0]
    else:
        top_format = "dense"

    return {
        "quant_method": "compressed-tensors",
        "format": top_format,
        "quantization_status": "compressed",
        "ignore": sorted(ignore_targets),
        "config_groups": config_groups,
    }
