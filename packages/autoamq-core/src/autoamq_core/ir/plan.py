"""Universal Recipe IR (`QuantPlan` v1.0) and structural target schemas."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from autoamq_core.ir.specs import QuantSpec, pick_unquantized_spec_id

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
    shape: list[int]
    param_count: int = 0
    co_assign_group_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _compute_param_count(self) -> QuantTarget:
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
    """Introspected structural metadata of a text LLM."""

    repo_id: str
    revision: str = "main"
    arch_family: ArchFamily = "dense"
    model_type: str = "unknown"
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    total_params: int = 0
    non_target_params: int = 0
    fingerprint: str | None = None
    targets: list[QuantTarget] = Field(default_factory=list)
    co_assign_groups: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _compute_total_params(self) -> ModelMetadata:
        if self.total_params == 0 and self.targets:
            self.total_params = sum(t.param_count for t in self.targets) + self.non_target_params
        return self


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
    """Serialized Thin-Plate Spline RBF surrogate model for zero-GPU What-If inference.

    Canonical prediction formula shared identically across Python and TypeScript:
        phi(r) = (r ** 2) * ln(r) if r > 1e-12 else 0.0, where r = ||x - centers[i]||_2
        pred(x) = sum_i(weights[i] * phi(||x - centers[i]||_2)) + bias + dot(linear_weights, x)
    """

    type: Literal["rbf_v1"] = "rbf_v1"
    spec_order: list[str] = Field(default_factory=list)
    group_order: list[str] = Field(default_factory=list)
    centers: list[list[float]] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)
    bias: float = 0.0
    linear_weights: list[float] = Field(default_factory=list)
    kernel: Literal["thin_plate_spline"] = "thin_plate_spline"


class Provenance(BaseModel):
    """Metadata describing how a QuantPlan recipe was produced."""

    autoamq_version: str = "1.0.0"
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
        if self.active_solution_id is not None and self.pareto_frontier:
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

        if self.surrogate_predictor is not None:
            pred = self.surrogate_predictor
            if len(pred.centers) != len(pred.weights):
                raise ValueError(
                    f"surrogate_predictor len(centers)={len(pred.centers)} != len(weights)={len(pred.weights)}."
                )
            n_groups = len(pred.group_order)
            for idx, center in enumerate(pred.centers):
                if len(center) != n_groups:
                    raise ValueError(
                        f"surrogate_predictor centers[{idx}] length {len(center)} != len(group_order)={n_groups}."
                    )
            if pred.linear_weights and len(pred.linear_weights) != n_groups:
                raise ValueError(
                    f"surrogate_predictor len(linear_weights)={len(pred.linear_weights)} != len(group_order)={n_groups}."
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
        """Look up a ParetoPoint by ID, or return the active solution when `solution_id is None`.

        Raises `KeyError` if an explicit `solution_id` is not present in `pareto_frontier`.
        Returns `None` if `pareto_frontier` is empty or `active_solution_id` is unset (`None`).
        """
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
        """Expand group-level assignments to per-target FQN -> spec_id mapping.

        When `assignments_override` is provided, it is merged on top of the selected
        base solution's assignments so partial overrides behave consistently across
        VRAM estimation and checkpoint export.
        """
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
