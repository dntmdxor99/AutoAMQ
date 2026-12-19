import type {
  QuantPlan,
  QuantSpec,
  ValidationIssue
} from "../types/quantPlan";
import {
  matchConstraintForTarget,
  resolveTargetAssignments
} from "./rbfPredictor";
import { compressedTensorsFormat } from "./vramEstimator";

export function validateVllmCompatibility(
  plan: QuantPlan,
  assignments: Record<string, string>
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  const resolved = resolveTargetAssignments(plan, assignments);

  // 1. Check co_assign_groups consistency (vLLM fused layers must share exact QuantSpec)
  for (const [groupId, memberNames] of Object.entries(plan.model.co_assign_groups)) {
    const specs = new Set(memberNames.map((name) => resolved[name]).filter(Boolean));
    if (specs.size > 1) {
      issues.push({
        severity: "error",
        code: "fused_group_mismatch",
        target: groupId,
        message: `Fused group '${groupId}' has mismatched QuantSpecs (${Array.from(specs).join(", ")}). vLLM requires identical schemes within fused layers.`
      });
    }
  }

  // 2. Check non-linear / protected modules and low-bit warnings
  const lowBitSpecs = new Set<string>();
  for (const target of plan.model.targets) {
    const specId = resolved[target.name] ?? "bf16";
    const spec = plan.quant_catalog[specId];
    const rule = matchConstraintForTarget(target, plan.constraints);

    if (
      (rule?.mode === "skip" || target.module_type === "Conv1d") &&
      spec &&
      !(
        (spec.weight_dtype === "bf16" || spec.weight_dtype === "fp16") &&
        spec.act_dtype === "none"
      )
    ) {
      issues.push({
        severity: "error",
        code: "protected_target_quantized",
        target: target.name,
        message: `Target '${target.name}' is marked skip/protected (${target.module_type}) and must remain in ignore/BF16.`
      });
    }

    if (spec && spec.weight_bits <= 3) {
      lowBitSpecs.add(spec.id);
    }
  }

  if (lowBitSpecs.size > 0) {
    issues.push({
      severity: "warning",
      code: "sub4bit_kernel_support",
      message: `Sub-4-bit specs (${Array.from(lowBitSpecs).join(", ")}) may require Marlin/custom vLLM kernel support on your target GPU.`
    });
  }

  return issues;
}

function buildWeightScheme(spec: QuantSpec): Record<string, unknown> {
  const type = spec.weight_dtype === "fp" ? "float" : "int";
  const strategy =
    spec.weight_group_size !== null ? "group" : "channel";
  const scheme: Record<string, unknown> = {
    num_bits: spec.weight_bits,
    type,
    symmetric: spec.weight_symmetric,
    strategy,
    dynamic: false
  };
  if (spec.weight_group_size !== null) {
    scheme.group_size = spec.weight_group_size;
  }
  return scheme;
}

function buildActScheme(spec: QuantSpec): Record<string, unknown> | null {
  if (spec.act_dtype === "none") return null;
  const strategy =
    spec.act_granularity === "per_group"
      ? "group"
      : spec.act_granularity === "per_tensor"
        ? "tensor"
        : "token";
  const scheme: Record<string, unknown> = {
    num_bits: spec.act_bits,
    type: spec.act_dtype === "fp" ? "float" : "int",
    symmetric: true,
    strategy,
    dynamic: true
  };
  if (strategy === "group" && spec.act_group_size !== null) {
    scheme.group_size = spec.act_group_size;
  }
  return scheme;
}

export function buildCompressedTensorsConfig(
  plan: QuantPlan,
  assignments: Record<string, string>
): Record<string, unknown> {
  const resolved = resolveTargetAssignments(plan, assignments);
  const ignore = new Set<string>();
  const groupedTargets = new Map<string, string[]>();

  for (const target of plan.model.targets) {
    const rule = matchConstraintForTarget(target, plan.constraints);
    const specId = resolved[target.name] ?? "bf16";
    const spec = plan.quant_catalog[specId];
    const isUnquantized =
      !spec ||
      ((spec.weight_dtype === "bf16" || spec.weight_dtype === "fp16") &&
        spec.act_dtype === "none");

    if (rule?.mode === "skip" || target.module_type === "Conv1d" || isUnquantized) {
      ignore.add(target.name);
      continue;
    }

    const list = groupedTargets.get(specId) ?? [];
    list.push(target.name);
    groupedTargets.set(specId, list);
  }

  const configGroups: Record<string, Record<string, unknown>> = {};
  const usedFormats = new Set<string>();

  for (const [specId, targets] of groupedTargets.entries()) {
    const spec = plan.quant_catalog[specId];
    if (!spec) continue;
    const fmt = compressedTensorsFormat(spec);
    usedFormats.add(fmt);
    configGroups[`group_${specId}`] = {
      format: fmt,
      targets,
      weights: buildWeightScheme(spec),
      input_activations: buildActScheme(spec)
    };
  }

  const groupCount = Object.keys(configGroups).length;
  const topFormat =
    groupCount > 1
      ? "mixed-precision"
      : groupCount === 1
        ? (Array.from(usedFormats)[0] ?? "unquantized")
        : "unquantized";

  return {
    quantization_config: {
      quant_method: "compressed-tensors",
      format: topFormat,
      quantization_status: "compressed",
      ignore: Array.from(ignore),
      config_groups: configGroups
    }
  };
}

export function exportLlmCompressorYaml(
  plan: QuantPlan,
  assignments: Record<string, string>
): string {
  const ct = buildCompressedTensorsConfig(plan, assignments).quantization_config as {
    ignore: string[];
    config_groups: Record<
      string,
      {
        format: string;
        targets: string[];
        weights: Record<string, unknown>;
        input_activations: Record<string, unknown> | null;
      }
    >;
  };

  const lines: string[] = [
    "# AutoAMQ v1.0 generated llm-compressor recipe",
    `# Model: ${plan.model.repo_id} (${plan.model.arch_family})`,
    "quant_stage:",
    "  quant_modifiers:",
    "    QuantizationModifier:",
    "      ignore:"
  ];

  if (ct.ignore.length === 0) {
    lines.push("        []");
  } else {
    for (const item of ct.ignore) {
      lines.push(`        - "${item}"`);
    }
  }

  lines.push("      config_groups:");
  for (const [groupName, group] of Object.entries(ct.config_groups)) {
    lines.push(`        ${groupName}:`);
    lines.push("          weights:");
    for (const [k, v] of Object.entries(group.weights)) {
      lines.push(`            ${k}: ${JSON.stringify(v)}`);
    }
    if (group.input_activations) {
      lines.push("          input_activations:");
      for (const [k, v] of Object.entries(group.input_activations)) {
        lines.push(`            ${k}: ${JSON.stringify(v)}`);
      }
    }
    lines.push("          targets:");
    for (const t of group.targets) {
      lines.push(`            - "${t}"`);
    }
  }

  return lines.join("\n") + "\n";
}
