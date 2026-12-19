"""Constraint resolution engine with strict conflict/typo checking and vLLM co-assignment."""

from __future__ import annotations

import math
import re

from pydantic import BaseModel, Field

from autoamq.ir.plan import ConstraintRule, ModelMetadata, QuantTarget
from autoamq.ir.specs import PRESET_CATALOG, QuantSpec, pick_unquantized_spec_id


class ResolvedSearchSpace(BaseModel):
    """Fully resolved search space mapping decision variables to allowed `QuantSpec` IDs."""

    decision_vars: list[str]
    var_to_targets: dict[str, list[str]]
    allowed_specs: dict[str, list[str]]
    locked_specs: dict[str, str] = Field(default_factory=dict)
    skipped_targets: list[str] = Field(default_factory=list)
    applied_reasons: dict[str, str] = Field(default_factory=dict)
    effective_catalog: dict[str, QuantSpec] = Field(default_factory=dict)

    def validate_assignment(self, assignments: dict[str, str]) -> list[str]:
        """Validate candidate `var_id -> spec_id` assignments and return any violations."""
        errors: list[str] = []
        for var_id, spec_id in assignments.items():
            if var_id not in self.allowed_specs:
                errors.append(f"Unknown decision variable '{var_id}'.")
                continue
            allowed = self.allowed_specs[var_id]
            if spec_id not in allowed:
                errors.append(
                    f"Spec '{spec_id}' is not allowed for '{var_id}'. Allowed: {allowed}"
                )
        return errors

    def clamp_assignment(self, assignments: dict[str, str]) -> dict[str, str]:
        """Project arbitrary assignments onto valid, constraint-compliant spec IDs."""
        clamped: dict[str, str] = {}
        for var_id in self.decision_vars:
            if var_id in self.locked_specs:
                clamped[var_id] = self.locked_specs[var_id]
            elif var_id in assignments and assignments[var_id] in self.allowed_specs[var_id]:
                clamped[var_id] = assignments[var_id]
            else:
                clamped[var_id] = self.allowed_specs[var_id][0]
        return clamped

    def to_constraint_rules(
        self,
        user_constraints: dict[str, ConstraintRule] | None = None,
    ) -> dict[str, ConstraintRule]:
        """Materialize skipped targets and default-guard locks alongside user constraints."""
        rules = dict(user_constraints or {})
        for target_name in self.skipped_targets:
            if target_name not in rules:
                rules[target_name] = ConstraintRule(
                    mode="skip",
                    reason=self.applied_reasons.get(target_name, "default_guard"),
                )
        for var_id, spec_id in self.locked_specs.items():
            if var_id not in rules and not any(
                t in rules for t in self.var_to_targets.get(var_id, [])
            ):
                reason = self.applied_reasons.get(var_id, "")
                if reason.startswith("default_guard"):
                    rules[var_id] = ConstraintRule(
                        mode="lock",
                        spec_id=spec_id,
                        reason=reason,
                    )
        return rules


def _rule_signature(rule: ConstraintRule) -> tuple[str, str | None, tuple[str, ...]]:
    return (
        rule.mode,
        rule.spec_id,
        tuple(sorted(rule.allowed_specs or ())),
    )


class ConstraintEngine:
    """Merges architecture guards, co-assignment groups, opt-in pruning, and strict user overrides."""

    def __init__(
        self,
        catalog: dict[str, QuantSpec],
        apply_default_guards: bool = True,
        min_protected_bits: int | None = None,
        prior_prune_top_k_ratio: float = 0.0,
        protect_edge_blocks: bool = False,
        strict: bool = True,
    ) -> None:
        if not catalog:
            raise ValueError("ConstraintEngine requires a non-empty QuantSpec catalog.")
        if not 0.0 <= prior_prune_top_k_ratio <= 1.0:
            raise ValueError(
                f"prior_prune_top_k_ratio must be in [0.0, 1.0], got {prior_prune_top_k_ratio}."
            )
        if min_protected_bits is not None and min_protected_bits <= 0:
            raise ValueError(f"min_protected_bits must be positive, got {min_protected_bits}.")

        self.catalog = dict(catalog)
        self.candidate_spec_ids = list(catalog.keys())
        self.apply_default_guards = apply_default_guards
        self.min_protected_bits = min_protected_bits
        self.prior_prune_top_k_ratio = prior_prune_top_k_ratio
        self.protect_edge_blocks = protect_edge_blocks
        self.strict = strict

        self._unquantized_id = pick_unquantized_spec_id(self.catalog)
        self.effective_catalog = dict(catalog)
        if self._unquantized_id not in self.effective_catalog:
            self.effective_catalog[self._unquantized_id] = PRESET_CATALOG[self._unquantized_id]

    def resolve(
        self,
        model: ModelMetadata,
        user_constraints: dict[str, ConstraintRule] | None = None,
        sensitivity: dict[str, float] | None = None,
    ) -> ResolvedSearchSpace:
        """Resolve per-decision-variable allowed specs via strict priority pipeline."""
        decision_vars: list[str] = []
        var_to_targets: dict[str, list[str]] = {}
        var_target_objs: dict[str, list[QuantTarget]] = {}
        target_to_var: dict[str, str] = {}

        for target in model.targets:
            var_id = target.co_assign_group_id or target.name
            target_to_var[target.name] = var_id
            if var_id not in var_to_targets:
                decision_vars.append(var_id)
                var_to_targets[var_id] = []
                var_target_objs[var_id] = []
            var_to_targets[var_id].append(target.name)
            var_target_objs[var_id].append(target)

        all_spec_ids = list(self.candidate_spec_ids)
        run_effective_catalog = dict(self.effective_catalog)
        allowed: dict[str, list[str]] = {var_id: list(all_spec_ids) for var_id in decision_vars}
        skipped_vars: set[str] = set()
        reasons: dict[str, str] = {}

        # Tier 1: Default Architecture Guards.
        if self.apply_default_guards:
            for var_id in decision_vars:
                t_objs = var_target_objs[var_id]
                if any(t.role in ("embed", "lm_head") for t in t_objs):
                    role = next(t.role for t in t_objs if t.role in ("embed", "lm_head"))
                    allowed[var_id] = [self._unquantized_id]
                    skipped_vars.add(var_id)
                    reasons[var_id] = f"default_guard:{role}_skip"
                elif any(t.role == "moe_router" for t in t_objs):
                    allowed[var_id] = [self._unquantized_id]
                    reasons[var_id] = "default_guard:moe_router_lock"
                elif any(t.module_type in ("Conv1d", "Param") for t in t_objs):
                    mtype = next(t.module_type for t in t_objs if t.module_type in ("Conv1d", "Param"))
                    allowed[var_id] = [self._unquantized_id]
                    skipped_vars.add(var_id)
                    reasons[var_id] = f"default_guard:{mtype.lower()}_skip"

        # Tier 2: Opt-in Prior Knowledge Pruning (active only when min_protected_bits is explicitly set).
        if self.min_protected_bits is not None:
            self._apply_prior_pruning(
                decision_vars=decision_vars,
                var_target_objs=var_target_objs,
                var_to_targets=var_to_targets,
                allowed=allowed,
                skipped_vars=skipped_vars,
                reasons=reasons,
                sensitivity=sensitivity,
            )

        # Tier 3: User Overrides (highest priority, strict conflict & typo validation).
        if user_constraints:
            self._apply_user_constraints(
                user_constraints=user_constraints,
                decision_vars=decision_vars,
                var_to_targets=var_to_targets,
                target_to_var=target_to_var,
                allowed=allowed,
                skipped_vars=skipped_vars,
                reasons=reasons,
                effective_catalog=run_effective_catalog,
            )

        locked_specs: dict[str, str] = {}
        skipped_targets: list[str] = []
        for var_id in decision_vars:
            if len(allowed[var_id]) == 1 or var_id in skipped_vars:
                locked_specs[var_id] = allowed[var_id][0]
            if var_id in skipped_vars:
                skipped_targets.extend(var_to_targets[var_id])

        return ResolvedSearchSpace(
            decision_vars=decision_vars,
            var_to_targets=var_to_targets,
            allowed_specs=allowed,
            locked_specs=locked_specs,
            skipped_targets=skipped_targets,
            applied_reasons=reasons,
            effective_catalog=run_effective_catalog,
        )

    def _apply_prior_pruning(
        self,
        decision_vars: list[str],
        var_target_objs: dict[str, list[QuantTarget]],
        var_to_targets: dict[str, list[str]],
        allowed: dict[str, list[str]],
        skipped_vars: set[str],
        reasons: dict[str, str],
        sensitivity: dict[str, float] | None,
    ) -> None:
        assert self.min_protected_bits is not None
        min_bits = self.min_protected_bits
        prune_reasons: dict[str, list[str]] = {}

        if self.protect_edge_blocks:
            layer_indices = [
                t.layer_idx
                for objs in var_target_objs.values()
                for t in objs
                if t.layer_idx is not None
            ]
            if layer_indices:
                edge_indices = {min(layer_indices), max(layer_indices)}
                for var_id in decision_vars:
                    if var_id in skipped_vars or len(allowed[var_id]) <= 1:
                        continue
                    if any(t.layer_idx in edge_indices for t in var_target_objs[var_id]):
                        prune_reasons.setdefault(var_id, []).append("edge_block")

        if sensitivity and self.prior_prune_top_k_ratio > 0.0:
            scored: list[tuple[float, str]] = []
            for var_id in decision_vars:
                if var_id in skipped_vars or len(allowed[var_id]) <= 1:
                    continue
                if var_id in sensitivity:
                    score = sensitivity[var_id]
                else:
                    target_scores = [
                        sensitivity[t_name]
                        for t_name in var_to_targets[var_id]
                        if t_name in sensitivity
                    ]
                    if not target_scores:
                        continue
                    score = max(target_scores)
                scored.append((float(score), var_id))

            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                top_k = max(1, math.ceil(len(scored) * self.prior_prune_top_k_ratio))
                for _, var_id in scored[:top_k]:
                    prune_reasons.setdefault(var_id, []).append("high_sensitivity")

        for var_id, tags in prune_reasons.items():
            filtered = [
                spec_id
                for spec_id in allowed[var_id]
                if self.effective_catalog[spec_id].weight_bits >= min_bits
            ]
            if filtered and len(filtered) < len(allowed[var_id]):
                allowed[var_id] = filtered
                reasons[var_id] = f"prior_prune:{'+'.join(tags)}"

    def _apply_user_constraints(
        self,
        user_constraints: dict[str, ConstraintRule],
        decision_vars: list[str],
        var_to_targets: dict[str, list[str]],
        target_to_var: dict[str, str],
        allowed: dict[str, list[str]],
        skipped_vars: set[str],
        reasons: dict[str, str],
        effective_catalog: dict[str, QuantSpec],
    ) -> None:
        regex_rules: list[tuple[str, str, ConstraintRule]] = []
        var_rules: list[tuple[str, ConstraintRule]] = []
        fqn_rules_by_var: dict[str, list[tuple[str, ConstraintRule]]] = {}
        unmatched_keys: list[str] = []

        for key, rule in user_constraints.items():
            if key.startswith("re:"):
                regex_rules.append((key, key[3:], rule))
            elif key in allowed:
                var_rules.append((key, rule))
            elif key in target_to_var:
                var_id = target_to_var[key]
                fqn_rules_by_var.setdefault(var_id, []).append((key, rule))
            else:
                unmatched_keys.append(key)

        if self.strict and unmatched_keys:
            raise ValueError(
                f"Constraint rule key(s) did not match any target or co-assignment group: "
                f"{', '.join(sorted(unmatched_keys))}."
            )

        # Detect conflicting FQN rules targeting members of the same CoAssignmentGroup.
        if self.strict:
            for var_id, items in fqn_rules_by_var.items():
                if len(items) > 1:
                    sigs = {_rule_signature(rule) for _, rule in items}
                    if len(sigs) > 1:
                        detail = ", ".join(
                            f"{fqn}->{rule.mode}({rule.spec_id or rule.allowed_specs})"
                            for fqn, rule in items
                        )
                        raise ValueError(
                            f"Conflicting user constraints within co-assignment group '{var_id}': "
                            f"{detail}. All members of a fused group must share identical constraints."
                        )

        # Priority order: regex (broadest) -> co-assignment group ID -> exact target FQN (most specific).
        for raw_key, pattern_str, rule in regex_rules:
            pattern = re.compile(pattern_str)
            matched_any = False
            for var_id in decision_vars:
                if pattern.search(var_id) or any(
                    pattern.search(t_name) for t_name in var_to_targets[var_id]
                ):
                    matched_any = True
                    self._apply_single_rule(
                        var_id, rule, allowed, skipped_vars, reasons, effective_catalog
                    )
            if self.strict and not matched_any:
                raise ValueError(
                    f"Regex constraint '{raw_key}' did not match any target or co-assignment group."
                )

        for var_id, rule in var_rules:
            self._apply_single_rule(
                var_id, rule, allowed, skipped_vars, reasons, effective_catalog
            )

        for var_id, items in fqn_rules_by_var.items():
            # All items share the same signature when strict=True (validated above).
            _, rule = items[-1]
            self._apply_single_rule(
                var_id, rule, allowed, skipped_vars, reasons, effective_catalog
            )

    def _apply_single_rule(
        self,
        var_id: str,
        rule: ConstraintRule,
        allowed: dict[str, list[str]],
        skipped_vars: set[str],
        reasons: dict[str, str],
        effective_catalog: dict[str, QuantSpec],
    ) -> None:
        if rule.mode == "free":
            allowed[var_id] = list(self.candidate_spec_ids)
            skipped_vars.discard(var_id)
            reasons[var_id] = rule.reason or "user_override:free"
        elif rule.mode == "skip":
            allowed[var_id] = [self._unquantized_id]
            skipped_vars.add(var_id)
            reasons[var_id] = rule.reason or "user_override:skip"
        elif rule.mode == "lock":
            if not rule.spec_id or (
                rule.spec_id not in effective_catalog and rule.spec_id not in ("bf16", "fp16")
            ):
                raise ValueError(
                    f"Lock constraint for '{var_id}' references unknown spec_id='{rule.spec_id}'."
                )
            if rule.spec_id not in effective_catalog:
                effective_catalog[rule.spec_id] = PRESET_CATALOG[rule.spec_id]
            allowed[var_id] = [rule.spec_id]
            skipped_vars.discard(var_id)
            reasons[var_id] = rule.reason or f"user_override:lock({rule.spec_id})"
        elif rule.mode == "range":
            if not rule.allowed_specs:
                raise ValueError(
                    f"Range constraint for '{var_id}' must specify non-empty allowed_specs."
                )
            unknown = [
                s
                for s in rule.allowed_specs
                if s not in effective_catalog and s not in ("bf16", "fp16")
            ]
            if unknown:
                raise ValueError(
                    f"Range constraint for '{var_id}' references unknown spec_id(s): {unknown}."
                )
            for s in rule.allowed_specs:
                if s not in effective_catalog and s in PRESET_CATALOG:
                    effective_catalog[s] = PRESET_CATALOG[s]
            allowed[var_id] = list(dict.fromkeys(rule.allowed_specs))
            skipped_vars.discard(var_id)
            reasons[var_id] = rule.reason or "user_override:range"
