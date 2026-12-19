"""vLLM `compressed-tensors` compatibility validator with direct upstream Pydantic schema checks."""

from __future__ import annotations

from collections import Counter

from autoamq.exporters.compressed_tensors.config_builder import (
    build_compressed_tensors_config,
    find_matching_constraint,
    is_target_skipped,
    resolve_plan_assignments,
    resolve_spec,
)
from autoamq.exporters.compressed_tensors.models import ValidationIssue
from autoamq.ir import QuantPlan, QuantTarget

_NON_LINEAR_MODULE_TYPES = {"Conv1d", "Param", "Embedding"}
_PROTECTED_ROLES = {"lm_head", "moe_router"}


def _effective_assignment_token(
    plan: QuantPlan,
    target: QuantTarget,
    raw_spec_id: str | None,
) -> str:
    """Normalize skip and bf16/fp16 to a single `__unquantized__` token to avoid false mismatches."""
    if is_target_skipped(plan, target):
        return "__unquantized__"
    if raw_spec_id is None:
        return "__unquantized__"
    spec = resolve_spec(plan, raw_spec_id)
    if spec is not None and spec.is_unquantized:
        return "__unquantized__"
    return raw_spec_id


def validate_vllm_compatibility(
    plan: QuantPlan,
    solution_id: str | None = None,
) -> list[ValidationIssue]:
    """Validate a `QuantPlan` solution against vLLM `compressed-tensors` rules.

    Checks:
    1. Every `CoAssignmentGroup` resolves to a uniform effective spec (`bf16`/`skip` treated equivalently).
    2. `tie_word_embeddings=True` forbids quantizing `lm_head` (`error`).
    3. Non-Linear / SSM state targets remain unquantized (`error`), protected roles emit `warning`.
    4. User `lock`/`range` constraints in `plan.constraints` are honored (`error` if violated).
    5. Unsupported INT bitwidths (not in `{4, 8}`) are blocked (`error`).
    6. Input/output feature alignment (`group_size`, `pack_factor`, `block_structure`) & 3D MoE dims.
    7. Direct `compressed_tensors.QuantizationConfig.model_validate()` schema check when installed.
    """
    issues: list[ValidationIssue] = []
    assignments = resolve_plan_assignments(plan, solution_id)
    targets_by_name = {t.name: t for t in plan.model.targets}
    tie_embeddings = bool(plan.model.config_snapshot.get("tie_word_embeddings", False))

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
                token = assignments.get(name, "__unquantized__")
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
    tied_lm_head_quantized: list[str] = []
    protected_quantized: list[str] = []
    unsupported_bits_targets: list[str] = []
    constraint_violations: list[str] = []
    in_misaligned_targets: list[str] = []
    out_misaligned_targets: list[str] = []
    unknown_spec_targets: list[tuple[str, str]] = []

    for target in plan.model.targets:
        rule = find_matching_constraint(plan, target)
        skipped = rule is not None and rule.mode == "skip"
        spec_id = assignments.get(target.name)
        spec = resolve_spec(plan, spec_id) if spec_id is not None else None

        if not skipped and spec_id is not None and spec is None:
            unknown_spec_targets.append((target.name, spec_id))
            continue

        # Enforce lock / range constraints
        if rule is not None and rule.mode == "lock" and rule.spec_id:
            if spec_id != rule.spec_id:
                constraint_violations.append(
                    f"{target.name}(assigned={spec_id}, locked={rule.spec_id})"
                )
        elif rule is not None and rule.mode == "range" and rule.allowed_specs:
            if spec_id not in rule.allowed_specs:
                constraint_violations.append(
                    f"{target.name}(assigned={spec_id}, allowed={rule.allowed_specs})"
                )

        is_unquantized = skipped or (spec is not None and spec.is_unquantized)

        # Non-Linear / SSM state & embedding checks
        is_non_linear = (
            target.module_type in _NON_LINEAR_MODULE_TYPES or target.role == "embed"
        )
        if is_non_linear and not is_unquantized:
            non_linear_quantized.append(target.name)
            continue

        # Tied lm_head must NEVER be quantized (hard error)
        is_lm_head = (
            target.role == "lm_head"
            or target.name == "lm_head"
            or target.name.endswith(".lm_head")
        )
        if is_lm_head and not is_unquantized and (tie_embeddings or target.extra.get("tied_to")):
            tied_lm_head_quantized.append(target.name)
            continue

        is_protected = target.role in _PROTECTED_ROLES or is_lm_head
        if is_protected and not is_unquantized:
            protected_quantized.append(target.name)

        if is_unquantized or spec is None:
            continue

        # vLLM WNA16 supports 4-bit and 8-bit integer weights only
        if spec.weight_dtype == "int" and spec.weight_bits not in (4, 8):
            unsupported_bits_targets.append(target.name)

        # Alignment checks for both in_features (shape[-1]) and out_features (shape[-2])
        if target.shape:
            in_features = target.shape[-1]
            out_features = target.shape[-2] if len(target.shape) >= 2 else target.shape[0]
            if spec.weight_group_size is not None and in_features % spec.weight_group_size != 0:
                in_misaligned_targets.append(target.name)
            if spec.weight_block_structure is not None:
                br, bc = spec.weight_block_structure
                if in_features % bc != 0:
                    in_misaligned_targets.append(target.name)
                if out_features % br != 0:
                    out_misaligned_targets.append(target.name)
            if spec.compressed_tensors_format() == "pack-quantized":
                pack_factor = 32 // spec.weight_bits
                if in_features % pack_factor != 0:
                    in_misaligned_targets.append(target.name)
                if out_features % pack_factor != 0:
                    out_misaligned_targets.append(target.name)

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

    if constraint_violations:
        issues.append(
            ValidationIssue(
                severity="error",
                code="CONSTRAINT_VIOLATION",
                message="Assignments violate plan constraints: " + ", ".join(constraint_violations),
                targets=[item.split("(")[0] for item in constraint_violations],
                suggestion="Update assignments or relax the conflicting lock/range rules in `plan.constraints`.",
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

    if tied_lm_head_quantized:
        issues.append(
            ValidationIssue(
                severity="error",
                code="TIED_LM_HEAD_QUANTIZED",
                message=(
                    "Model has `tie_word_embeddings=True`; quantizing `lm_head` is incompatible "
                    "with vLLM compressed-tensors checkpoints (tied `lm_head.weight` is omitted)."
                ),
                targets=tied_lm_head_quantized,
                suggestion="Keep `lm_head` skipped or set to `bf16`/`fp16`.",
            )
        )

    if unsupported_bits_targets:
        issues.append(
            ValidationIssue(
                severity="error",
                code="UNSUPPORTED_VLLM_BITWIDTH",
                message=(
                    "vLLM WNA16 kernels only support 4-bit and 8-bit integer weights "
                    "(WNA16_SUPPORTED_BITS = [4, 8])."
                ),
                targets=unsupported_bits_targets,
                suggestion="Use `w4a16_int_g128`, `w8a16_int_ch`, `w8a8_fp8`, or `mxfp4`.",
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

    if in_misaligned_targets:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="IN_FEATURES_ALIGNMENT",
                message=(
                    "Weight input feature dimension (`shape[-1]`) is not divisible by "
                    "`weight_group_size`, block width, or pack factor."
                ),
                targets=sorted(set(in_misaligned_targets)),
                suggestion="Choose a smaller `weight_group_size` (e.g. 64 or 32) or per-channel.",
            )
        )

    if out_misaligned_targets:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="OUT_FEATURES_ALIGNMENT",
                message=(
                    "Weight output feature dimension (`shape[-2]`) is not divisible by "
                    "pack factor or block height."
                ),
                targets=sorted(set(out_misaligned_targets)),
                suggestion="Keep misaligned projections in `bf16` or per-channel FP8.",
            )
        )

    # 7. Direct upstream `compressed_tensors.QuantizationConfig` schema validation when installed
    if not any(i.severity == "error" for i in issues):
        try:
            from compressed_tensors.quantization import QuantizationConfig

            ct_cfg = build_compressed_tensors_config(plan, solution_id=solution_id)
            QuantizationConfig.model_validate(ct_cfg)
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="COMPRESSED_TENSORS_SCHEMA_ERROR",
                    message=f"Generated quantization_config failed compressed-tensors validation: {exc}",
                    suggestion="Check QuantSpec configuration compatibility with compressed-tensors.",
                )
            )

    return issues
