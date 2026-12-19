"""Universal Recipe IR (`QuantPlan` v1.0) and structural target schemas."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from autoamq.ir.specs import QuantSpec, pick_unquantized_spec_id

ArchFamily = Literal["dense", "moe", "mamba", "hybrid"]
TargetRole = Literal[
    "attention",
    "mlp",
    "moe_router",
    "moe_expert",
    "ssm",
    "embed",
    "lm_head",
    "other",
]
ModuleType = Literal["Linear", "FusedExpert", "Conv1d", "Param", "Embedding"]
ConstraintMode = Literal["free", "lock", "range", "skip"]


class QuantTarget(BaseModel):
    """Single parameter or module targeted for quantization analysis."""

    name: str
    layer_idx: int | None = None
    block_id: str | None = None
    role: TargetRole = "other"
    module_type: ModuleType = "Linear"
    param_name: str = "weight"
    shape: list[int]
    param_count: int = 0
    co_assign_group_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_and_compute(self) -> QuantTarget:
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(
                f"QuantTarget '{self.name}' shape dimensions must be positive, got {self.shape}."
            )
        if self.param_count == 0 and self.shape:
            self.param_count = int(math.prod(self.shape))
        return self


class ConstraintRule(BaseModel):
    """Constraint rule restricting allowed QuantSpecs for a target, group, or regex pattern."""

    mode: ConstraintMode = "free"
    spec_id: str | None = None
    allowed_specs: list[str] | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _validate_rule_fields(self) -> ConstraintRule:
        if self.mode == "lock" and not self.spec_id:
            raise ValueError("ConstraintRule with mode='lock' requires a non-empty 'spec_id'.")
        if self.mode == "range" and not self.allowed_specs:
            raise ValueError(
                "ConstraintRule with mode='range' requires non-empty 'allowed_specs'."
            )
        return self


class ModelMetadata(BaseModel):
    """Introspected structural metadata of a text LLM.

    `co_assign_groups` is derived at runtime from `targets[*].co_assign_group_id`
    instead of being duplicated in JSON serialization.
    """

    repo_id: str
    revision: str = "main"
    arch_family: ArchFamily = "dense"
    model_type: str = "unknown"
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    total_params: int = 0
    non_target_params: int = 0
    fingerprint: str | None = None
    targets: list[QuantTarget] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _strip_legacy_co_assign_groups(cls, data: Any) -> Any:
        if isinstance(data, dict) and "co_assign_groups" in data:
            cleaned = dict(data)
            cleaned.pop("co_assign_groups", None)
            return cleaned
        return data

    @model_validator(mode="after")
    def _compute_total_params(self) -> ModelMetadata:
        if self.total_params == 0 and self.targets:
            unique_sum = sum(
                t.param_count for t in self.targets if not t.extra.get("tied_to")
            )
            self.total_params = unique_sum + self.non_target_params
        return self

    @property
    def co_assign_groups(self) -> dict[str, list[str]]:
        """Derive `{group_id: [target_names...]}` directly from `targets`."""
        groups: dict[str, list[str]] = {}
        for target in self.targets:
            if target.co_assign_group_id:
                groups.setdefault(target.co_assign_group_id, []).append(target.name)
        return groups


class ParetoPoint(BaseModel):
    """Single Pareto-frontier candidate solution mapping decision variables to spec IDs."""

    id: str
    avg_bpw: float
    weight_gb: float
    total_vram_gb: float | None = None
    pred_jsd: float
    exact_jsd: float | None = None
    exact_ppl: float | None = None
    assignments: dict[str, str] = Field(default_factory=dict)


class SurrogatePredictorData(BaseModel):
    """Serialized One-Hot Ridge surrogate model (`ridge_v1`) excluding locked/skipped variables."""

    type: Literal["ridge_v1"] = "ridge_v1"
    active_groups: list[str] = Field(default_factory=list)
    spec_order: list[str] = Field(default_factory=list)
    weights: list[list[float]] = Field(default_factory=list)
    bias: float = 0.0
    ridge_alpha: float = 1.0


class Provenance(BaseModel):
    """Metadata describing how a QuantPlan recipe was produced."""

    autoamq_version: str = "2.0.0"
    calibration_dataset: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    notes: str | None = None


class QuantPlan(BaseModel):
    """Self-contained Universal Recipe IR v1.0 shared by Core, Exporters, and Studio."""

    schema_version: Literal["1.0"] = "1.0"
    recipe_id: str
    model: ModelMetadata
    quant_catalog: dict[str, QuantSpec] = Field(default_factory=dict)
    constraints: dict[str, ConstraintRule] = Field(default_factory=dict)
    sensitivity: dict[str, float] = Field(default_factory=dict)
    pareto_frontier: list[ParetoPoint] = Field(default_factory=list)
    active_solution_id: str | None = None
    surrogate_predictor: SurrogatePredictorData | None = None
    provenance: Provenance = Field(default_factory=Provenance)

    @model_validator(mode="before")
    @classmethod
    def _inject_catalog_spec_ids(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("quant_catalog"), dict):
            catalog = {}
            for spec_key, spec_val in data["quant_catalog"].items():
                if isinstance(spec_val, dict) and "id" not in spec_val:
                    catalog[spec_key] = {"id": spec_key, **spec_val}
                else:
                    catalog[spec_key] = spec_val
            data = {**data, "quant_catalog": catalog}
        return data

    @model_validator(mode="after")
    def _validate_plan_consistency(self) -> QuantPlan:
        for spec_key, spec in self.quant_catalog.items():
            if spec.id != spec_key:
                raise ValueError(
                    f"quant_catalog key '{spec_key}' does not match QuantSpec.id='{spec.id}'."
                )

        if self.active_solution_id is not None:
            if not self.pareto_frontier:
                raise ValueError(
                    f"active_solution_id='{self.active_solution_id}' cannot be set when pareto_frontier is empty."
                )
            if not any(pt.id == self.active_solution_id for pt in self.pareto_frontier):
                raise ValueError(
                    f"active_solution_id='{self.active_solution_id}' not found in pareto_frontier."
                )

        if self.quant_catalog:
            for key, rule in self.constraints.items():
                if rule.mode == "lock" and rule.spec_id and rule.spec_id not in self.quant_catalog:
                    raise ValueError(
                        f"Constraint '{key}' locks unknown spec_id '{rule.spec_id}'."
                    )
                if rule.mode == "range" and rule.allowed_specs:
                    unknown = [s for s in rule.allowed_specs if s not in self.quant_catalog]
                    if unknown:
                        raise ValueError(
                            f"Constraint '{key}' range references unknown specs: {unknown}."
                        )

            for pt in self.pareto_frontier:
                for var_id, spec_id in pt.assignments.items():
                    if spec_id not in self.quant_catalog:
                        raise ValueError(
                            f"ParetoPoint '{pt.id}' assigns unknown spec_id '{spec_id}' to '{var_id}'."
                        )

        if self.surrogate_predictor is not None:
            pred = self.surrogate_predictor
            if pred.weights and len(pred.weights) != len(pred.active_groups):
                raise ValueError(
                    f"surrogate_predictor len(weights)={len(pred.weights)} != len(active_groups)={len(pred.active_groups)}."
                )
            n_specs = len(pred.spec_order)
            for idx, row in enumerate(pred.weights):
                if len(row) != n_specs:
                    raise ValueError(
                        f"surrogate_predictor weights[{idx}] length {len(row)} != len(spec_order)={n_specs}."
                    )
        return self

    def decision_variable_ids(self) -> list[str]:
        """Return ordered unique decision-variable IDs (co-assign group ID or target name)."""
        seen: set[str] = set()
        ordered: list[str] = []
        for target in self.model.targets:
            var_id = target.co_assign_group_id or target.name
            if var_id not in seen:
                seen.add(var_id)
                ordered.append(var_id)
        return ordered

    def get_solution(self, solution_id: str | None = None) -> ParetoPoint | None:
        """Look up a ParetoPoint by ID, or return the active solution when `solution_id is None`."""
        if solution_id is not None:
            for point in self.pareto_frontier:
                if point.id == solution_id:
                    return point
            raise KeyError(f"Solution ID '{solution_id}' not found in QuantPlan.")

        if self.active_solution_id is not None:
            for point in self.pareto_frontier:
                if point.id == self.active_solution_id:
                    return point
            raise KeyError(
                f"Active solution ID '{self.active_solution_id}' not found in QuantPlan."
            )
        return None

    def resolve_target_assignments(
        self,
        solution_id: str | None = None,
        assignments_override: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Expand group-level assignments to per-target FQN -> spec_id mapping."""
        sol = self.get_solution(solution_id)
        raw_assignments: dict[str, str] = dict(sol.assignments) if sol is not None else {}
        if assignments_override is not None:
            raw_assignments.update(assignments_override)

        default_spec = pick_unquantized_spec_id(
            self.quant_catalog,
            default=next(iter(self.quant_catalog)) if self.quant_catalog else "bf16",
        )
        return expand_target_assignments(self.model.targets, raw_assignments, default_spec)


def expand_target_assignments(
    targets: list[QuantTarget],
    assignments: dict[str, str],
    default_spec: str = "bf16",
) -> dict[str, str]:
    """Expand group/target assignments into a per-target FQN -> spec_id dictionary."""
    resolved: dict[str, str] = {}
    for target in targets:
        if target.name in assignments:
            resolved[target.name] = assignments[target.name]
        elif target.co_assign_group_id and target.co_assign_group_id in assignments:
            resolved[target.name] = assignments[target.co_assign_group_id]
        else:
            resolved[target.name] = default_spec
    return resolved
