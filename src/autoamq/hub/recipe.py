"""Recipe persistence, model fingerprinting, and solution selection helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from autoamq.ir.plan import ConstraintRule, ModelMetadata, ParetoPoint, QuantPlan


def compute_model_fingerprint(model: ModelMetadata) -> str:
    """Compute a deterministic SHA-256 fingerprint from model structure.

    Excludes `tied_to` duplicate targets (e.g. tied `lm_head` present in `nn.Module`
    but omitted from `.safetensors` files) so `module` and `safetensors` introspection
    paths always produce identical fingerprints.
    """
    sorted_targets = sorted(
        (
            (target.name, list(target.shape))
            for target in model.targets
            if not target.extra.get("tied_to")
        ),
        key=lambda item: (item[0], tuple(item[1])),
    )
    payload = json.dumps(
        {
            "arch_family": model.arch_family,
            "model_type": model.model_type,
            "targets": sorted_targets,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_fingerprint(plan: QuantPlan, model: ModelMetadata) -> bool:
    """Return True if `plan` structurally matches `model`."""
    expected_fp = compute_model_fingerprint(model)
    plan_struct_fp = compute_model_fingerprint(plan.model)
    stored_fp = plan.model.fingerprint or plan_struct_fp
    return stored_fp == expected_fp and plan_struct_fp == expected_fp


def save_quant_plan(plan: QuantPlan, path: str | Path) -> Path:
    """Serialize a `QuantPlan` to formatted JSON on disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path


def load_quant_plan(path: str | Path) -> QuantPlan:
    """Load and validate a `QuantPlan` from a JSON file."""
    in_path = Path(path)
    return QuantPlan.model_validate_json(in_path.read_text(encoding="utf-8"))


def merge_user_constraints(
    plan: QuantPlan,
    updates: dict[str, ConstraintRule],
) -> QuantPlan:
    """Return a re-validated copy of `plan` with `updates` merged over existing constraints."""
    merged = {k: v.model_dump() for k, v in plan.constraints.items()}
    for k, v in updates.items():
        merged[k] = v.model_dump()
    payload = plan.model_dump()
    payload["constraints"] = merged
    return QuantPlan.model_validate(payload)


def select_solution_by_vram(
    plan: QuantPlan,
    max_vram_gb: float,
) -> ParetoPoint | None:
    """Select the highest-quality Pareto solution whose VRAM fits `max_vram_gb`."""
    candidates: list[tuple[float, float, float, ParetoPoint]] = []
    for point in plan.pareto_frontier:
        vram = point.total_vram_gb if point.total_vram_gb is not None else point.weight_gb
        if vram <= max_vram_gb:
            quality = point.exact_jsd if point.exact_jsd is not None else point.pred_jsd
            candidates.append((quality, point.pred_jsd, -vram, point))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3]
