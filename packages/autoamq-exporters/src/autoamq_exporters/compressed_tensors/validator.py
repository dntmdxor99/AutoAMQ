"""vLLM `compressed-tensors` compatibility validator for `QuantPlan` recipes."""

from __future__ import annotations

from collections import Counter

from autoamq_core.ir import QuantPlan, QuantTarget
from autoamq_exporters.base import ValidationIssue
from autoamq_exporters.compressed_tensors.config_builder import (
    is_target_skipped,
    resolve_plan_assignments,
    resolve_spec,
)

_NON_LINEAR_MODULE_TYPES = {"Conv1d", "Param", "Embedding"}
_PROTECTED_ROLES = {"lm_head", "moe_router"}


def _effective_assignment_token(
    plan: QuantPlan,
    target: QuantTarget,
    raw_spec_id: str | None,
) -> str:
    if is_target_skipped(plan, target):
        return "__skip__"
    return raw_spec_id or "__unassigned__"


def validate_vllm_compatibility(
    plan: QuantPlan,
    solution_id: str | None = None,
) -> list[ValidationIssue]:
    """Validate a `QuantPlan` solution against vLLM `compressed-tensors` rules.

    Checks:
    1. Every `CoAssignmentGroup` resolves to a uniform `spec_id` (`error`).
    2. Non-Linear / SSM state targets (`Conv1d`, `Param`, `Embedding`) and protected
       roles (`embed`, `lm_head`, `moe_router`) remain skipped/unquantized.
    3. Sub-4-bit (`2-bit` / `3-bit`) quantization emits a non-blocking `warning`.
    4. Group-size alignment against `shape[-1]` (`in_features`) emits a `warning`.
    """
    issues: list[ValidationIssue] = []
    assignments = resolve_plan_assignments(plan, solution_id)
    targets_by_name = {t.name: t for t in plan.model.targets}

    # 1. Fused co-assignment group uniformity check
    for group_id, member_names in plan.model.co_assign_groups.items():
        if not member_names:
            continue
        member_tokens: dict[str, str] = {}
        for name in member_names:
            target = targets_by_name.get(name)
            if target is not None:
                token = _effective_assignment_token(plan, target, assignments.get(name))
            else:
                token = assignments.get(name, "__unassigned__")
            member_tokens[name] = token

        unique_tokens = set(member_tokens.values())
        if len(unique_tokens) > 1:
            dominant_spec, _ = Counter(member_tokens.values()).most_common(1)[0]
            detail = ", ".join(f"{name}={tok}" for name, tok in member_tokens.items())
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="FUSED_GROUP_MISMATCH",
                    message=(
                        f"Co-assignment group '{group_id}' has mismatched specs across fused "
                        f"targets ({detail}). vLLM fused layers require uniform precision."
                    ),
                    targets=list(member_names),
                    suggestion=(
                        f"Assign all targets in '{group_id}' to a single QuantSpec "
                        f"(e.g. '{dominant_spec}')."
                    ),
                )
            )

    non_linear_quantized: list[str] = []
    protected_quantized: list[str] = []
    sub4_targets: list[str] = []
    misaligned_targets: list[str] = []
    unknown_spec_targets: list[tuple[str, str]] = []

    for target in plan.model.targets:
        skipped = is_target_skipped(plan, target)
        spec_id = assignments.get(target.name)
        spec = resolve_spec(plan, spec_id) if spec_id is not None else None

        if not skipped and spec_id is not None and spec is None:
            unknown_spec_targets.append((target.name, spec_id))
            continue

        is_unquantized = skipped or (spec is not None and spec.is_unquantized)

        # 2. Non-Linear / SSM state & protected role checks
        is_non_linear = (
            target.module_type in _NON_LINEAR_MODULE_TYPES or target.role == "embed"
        )
        if is_non_linear and not is_unquantized:
            non_linear_quantized.append(target.name)
            continue

        is_protected = (
            target.role in _PROTECTED_ROLES
            or target.name == "lm_head"
            or target.name.endswith(".lm_head")
        )
        if is_protected and not is_unquantized:
            protected_quantized.append(target.name)

        if is_unquantized or spec is None:
            continue

        # 3. Sub-4-bit kernel support warning (never blocks export)
        if spec.weight_bits in (2, 3):
            sub4_targets.append(target.name)

        # 4. Weight group size divisibility warning
        if (
            spec.weight_group_size is not None
            and target.shape
            and target.shape[-1] % spec.weight_group_size != 0
        ):
            misaligned_targets.append(target.name)

    if unknown_spec_targets:
        issues.append(
            ValidationIssue(
                severity="error",
                code="UNKNOWN_QUANT_SPEC",
                message=(
                    "Targets reference unknown QuantSpec IDs: "
                    + ", ".join(f"{n}->{s}" for n, s in unknown_spec_targets)
                ),
                targets=[n for n, _ in unknown_spec_targets],
                suggestion="Add the missing QuantSpec definitions to `plan.quant_catalog`.",
            )
        )

    if non_linear_quantized:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NON_LINEAR_TARGET_QUANTIZED",
                message=(
                    "Non-Linear, SSM state, or embedding targets are quantized, which is not "
                    "supported by vLLM compressed-tensors linear kernels."
                ),
                targets=non_linear_quantized,
                suggestion="Set these targets to `skip` constraint or `bf16`/`fp16`.",
            )
        )

    if protected_quantized:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="PROTECTED_ROLE_QUANTIZED",
                message=(
                    "Protected targets (`lm_head` / `moe_router`) are quantized; this can "
                    "degrade output logits or routing accuracy."
                ),
                targets=protected_quantized,
                suggestion="Consider locking `lm_head` and `moe_router` to `bf16` or `skip`.",
            )
        )

    if sub4_targets:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="SUB4_KERNEL_SUPPORT",
                message=(
                    "One or more targets use 2-bit or 3-bit weights. vLLM Marlin primarily "
                    "accelerates 4-bit and 8-bit formats; verify kernel support on your target GPU."
                ),
                targets=sub4_targets,
                suggestion="Use `w4a16_int_g128` or `w8a8_fp8` if target vLLM kernels lack 2/3-bit support.",
            )
        )

    if misaligned_targets:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="GROUP_SIZE_ALIGNMENT",
                message=(
                    "Weight input feature dimension (`shape[-1]`) is not divisible by "
                    "`weight_group_size` for one or more targets."
                ),
                targets=misaligned_targets,
                suggestion="Choose a smaller `weight_group_size` (e.g. 64 or 32) or per-channel.",
            )
        )

    return issues
