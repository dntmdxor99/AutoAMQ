import type { ConstraintRule, QuantPlan, QuantTarget } from "../types/quantPlan";

export function phi(r: number): number {
  return r > 1e-12 ? r * r * Math.log(r) : 0.0;
}

export function resolveTargetAssignments(
  plan: QuantPlan,
  assignments: Record<string, string>
): Record<string, string> {
  const defaultSpec =
    "bf16" in plan.quant_catalog
      ? "bf16"
      : Object.keys(plan.quant_catalog)[0] ?? "bf16";

  const resolved: Record<string, string> = {};
  for (const target of plan.model.targets) {
    if (target.name in assignments) {
      resolved[target.name] = assignments[target.name];
    } else if (target.co_assign_group_id && target.co_assign_group_id in assignments) {
      resolved[target.name] = assignments[target.co_assign_group_id];
    } else {
      resolved[target.name] = defaultSpec;
    }
  }
  return resolved;
}

export function computeAvgBpw(
  plan: QuantPlan,
  assignments: Record<string, string>
): number {
  const resolved = resolveTargetAssignments(plan, assignments);
  let totalBits = 0;
  let totalParams = 0;
  for (const target of plan.model.targets) {
    const specId = resolved[target.name] ?? "bf16";
    const spec = plan.quant_catalog[specId];
    const bits = spec ? spec.weight_bits : 16;
    totalBits += target.param_count * bits;
    totalParams += target.param_count;
  }
  return totalParams > 0 ? totalBits / totalParams : 0;
}

export function predictJSD(
  plan: QuantPlan,
  assignments: Record<string, string>
): number | null {
  const rbf = plan.surrogate_predictor;
  if (!rbf || rbf.group_order.length === 0 || rbf.spec_order.length === 0) {
    return null;
  }

  const specIndex = new Map<string, number>();
  rbf.spec_order.forEach((id, idx) => specIndex.set(id, idx));

  const x = rbf.group_order.map((groupId) => {
    const specId = assignments[groupId];
    if (specId !== undefined && specIndex.has(specId)) {
      return specIndex.get(specId)!;
    }
    return 0;
  });

  let pred = rbf.bias;
  for (let j = 0; j < rbf.linear_weights.length && j < x.length; j += 1) {
    pred += rbf.linear_weights[j] * x[j];
  }

  for (let i = 0; i < rbf.centers.length && i < rbf.weights.length; i += 1) {
    const center = rbf.centers[i];
    let distSq = 0;
    for (let j = 0; j < x.length && j < center.length; j += 1) {
      const diff = x[j] - center[j];
      distSq += diff * diff;
    }
    const r = Math.sqrt(distSq);
    pred += rbf.weights[i] * phi(r);
  }

  return Number.isFinite(pred) ? Math.max(0, pred) : null;
}

export function matchConstraintForTarget(
  target: QuantTarget,
  constraints: Record<string, ConstraintRule>
): ConstraintRule | null {
  if (target.name in constraints) {
    return constraints[target.name];
  }
  const gid = target.co_assign_group_id;
  if (gid && gid in constraints) {
    return constraints[gid];
  }
  for (const [pattern, rule] of Object.entries(constraints)) {
    if (pattern.startsWith("re:")) {
      try {
        const regex = new RegExp(pattern.slice(3));
        if (regex.test(target.name)) {
          return rule;
        }
      } catch {
        // Ignore malformed user regex
      }
    }
  }
  return null;
}
