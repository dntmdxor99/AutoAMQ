import type {
  ConstraintRule,
  ParetoPoint,
  QuantPlan,
  QuantSpec,
  QuantTarget,
  RecipeSummary
} from "../types/quantPlan";

const PRESET_CATALOG: Record<string, QuantSpec> = {
  w4a16_int_g128: { id: "w4a16_int_g128", weight_dtype: "int", weight_bits: 4, weight_group_size: 128, weight_symmetric: true, scale_dtype: "fp16", act_dtype: "none", act_bits: 16, act_granularity: "per_token", act_group_size: null, clip_method: "minmax" },
  w8a8_fp8: { id: "w8a8_fp8", weight_dtype: "fp", weight_bits: 8, weight_group_size: null, weight_symmetric: true, scale_dtype: "fp32", act_dtype: "fp", act_bits: 8, act_granularity: "per_token", act_group_size: null, clip_method: "minmax" },
  nvfp4: { id: "nvfp4", weight_dtype: "fp", weight_bits: 4, weight_group_size: 16, weight_symmetric: true, scale_dtype: "fp8_e4m3", act_dtype: "fp", act_bits: 4, act_granularity: "per_group", act_group_size: 16, clip_method: "minmax" },
  bf16: { id: "bf16", weight_dtype: "bf16", weight_bits: 16, weight_group_size: null, weight_symmetric: true, scale_dtype: null, act_dtype: "none", act_bits: 16, act_granularity: "per_token", act_group_size: null, clip_method: "minmax" }
};

function makeTarget(name: string, layerIdx: number | null, role: QuantTarget["role"], moduleType: QuantTarget["module_type"], shape: number[], coAssignGroupId: string | null): QuantTarget {
  return { name, layer_idx: layerIdx, block_id: layerIdx !== null ? `L${String(layerIdx).padStart(2, "0")}` : role, role, module_type: moduleType, shape, param_count: shape.reduce((a, b) => a * b, 1), co_assign_group_id: coAssignGroupId };
}

function buildDemoPlan(opts: { id: string; repoId: string; archFamily: "dense" | "moe"; modelType: string; hidden: number; inter: number; isMoe: boolean }): QuantPlan {
  const { id, repoId, archFamily, modelType, hidden, inter, isMoe } = opts;
  const kvDim = Math.floor(hidden / 4);
  const targets: QuantTarget[] = [makeTarget("model.embed_tokens", null, "embed", "Embedding", [32000, hidden], null)];
  const coAssignGroups: Record<string, string[]> = {};
  const sensitivity: Record<string, number> = {};
  const groupOrder: string[] = [];

  for (let i = 0; i < 4; i += 1) {
    const pfx = `model.layers.${i}`;
    const lid = `L${String(i).padStart(2, "0")}`;
    const qkvNames = [`${pfx}.self_attn.q_proj`, `${pfx}.self_attn.k_proj`, `${pfx}.self_attn.v_proj`];
    coAssignGroups[`${lid}_qkv`] = qkvNames;
    targets.push(
      makeTarget(qkvNames[0], i, "attention", "Linear", [hidden, hidden], `${lid}_qkv`),
      makeTarget(qkvNames[1], i, "attention", "Linear", [kvDim, hidden], `${lid}_qkv`),
      makeTarget(qkvNames[2], i, "attention", "Linear", [kvDim, hidden], `${lid}_qkv`),
      makeTarget(`${pfx}.self_attn.o_proj`, i, "attention", "Linear", [hidden, hidden], `${lid}_o`)
    );
    groupOrder.push(`${lid}_qkv`, `${lid}_o`);
    const edgeBoost = i === 0 || i === 3 ? 0.012 : 0.0;
    sensitivity[`${lid}_qkv`] = Number((0.028 + edgeBoost).toFixed(4));
    sensitivity[`${lid}_o`] = Number((0.024 + edgeBoost).toFixed(4));

    if (isMoe) {
      targets.push(
        makeTarget(`${pfx}.mlp.gate`, i, "moe_router", "Linear", [16, hidden], `${lid}_moe_router`),
        makeTarget(`${pfx}.mlp.experts.gate_up_proj`, i, "moe_expert", "FusedExpert", [16, inter * 2, hidden], `${lid}_moe_w13`),
        makeTarget(`${pfx}.mlp.experts.down_proj`, i, "moe_expert", "FusedExpert", [16, hidden, inter], `${lid}_moe_w2`)
      );
      groupOrder.push(`${lid}_moe_router`, `${lid}_moe_w13`, `${lid}_moe_w2`);
      sensitivity[`${lid}_moe_router`] = 0.045;
      sensitivity[`${lid}_moe_w13`] = Number((0.016 + edgeBoost * 0.5).toFixed(4));
      sensitivity[`${lid}_moe_w2`] = Number((0.019 + edgeBoost * 0.5).toFixed(4));
    } else {
      const guNames = [`${pfx}.mlp.gate_proj`, `${pfx}.mlp.up_proj`];
      coAssignGroups[`${lid}_gate_up`] = guNames;
      targets.push(
        makeTarget(guNames[0], i, "mlp", "Linear", [inter, hidden], `${lid}_gate_up`),
        makeTarget(guNames[1], i, "mlp", "Linear", [inter, hidden], `${lid}_gate_up`),
        makeTarget(`${pfx}.mlp.down_proj`, i, "mlp", "Linear", [hidden, inter], `${lid}_down`)
      );
      groupOrder.push(`${lid}_gate_up`, `${lid}_down`);
      sensitivity[`${lid}_gate_up`] = Number((0.017 + edgeBoost * 0.5).toFixed(4));
      sensitivity[`${lid}_down`] = Number((0.021 + edgeBoost * 0.5).toFixed(4));
    }
  }
  targets.push(makeTarget("lm_head", null, "lm_head", "Linear", [32000, hidden], null));

  const totalParams = targets.reduce((acc, t) => acc + t.param_count, 0);
  const constraints: Record<string, ConstraintRule> = {
    "model.embed_tokens": { mode: "skip", reason: "default_guard:embed_skip" },
    lm_head: { mode: "skip", reason: "default_guard:lm_head_skip" },
    ...(isMoe ? { "re:.*\\.mlp\\.gate$": { mode: "lock", spec_id: "bf16", reason: "default_guard:moe_router_lock" } } : {})
  };

  const specOrder = ["nvfp4", "w4a16_int_g128", "w8a8_fp8", "bf16"];
  const schemes: Array<[string, number, number, (g: string) => string]> = [
    ["p_01", 4.65, 0.0192, (g) => (g.includes("router") ? "bf16" : "nvfp4")],
    ["p_02", 4.92, 0.0145, (g) => (g.includes("router") ? "bf16" : g.includes("qkv") ? "w8a8_fp8" : "w4a16_int_g128")],
    ["p_03", 5.84, 0.0082, (g) => (g.includes("router") ? "bf16" : g.includes("qkv") || g.endsWith("_o") || g.startsWith("L00_") ? "w8a8_fp8" : "w4a16_int_g128")],
    ["p_04", 7.45, 0.0038, (g) => (g.includes("router") || g.startsWith("L00_") || g.startsWith("L03_") ? "bf16" : "w8a8_fp8")],
    ["p_05", 16.0, 0.0001, () => "bf16"]
  ];

  const paretoFrontier: ParetoPoint[] = schemes.map(([solId, bpw, jsd, fn]) => {
    const assignments: Record<string, string> = { "model.embed_tokens": "bf16", lm_head: "bf16" };
    groupOrder.forEach((g) => { assignments[g] = fn(g); });
    return { id: solId, avg_bpw: bpw, weight_gb: Number(((totalParams * bpw) / 8 / 1024 ** 3).toFixed(4)), pred_jsd: jsd, exact_jsd: jsd, assignments };
  });

  return {
    schema_version: "1.0",
    recipe_id: `autoamq/${id}`,
    model: {
      repo_id: repoId,
      revision: "main",
      arch_family: archFamily,
      model_type: modelType,
      config_snapshot: { hidden_size: hidden, num_hidden_layers: 4, num_attention_heads: Math.floor(hidden / 128), num_key_value_heads: Math.floor(kvDim / 128), vocab_size: 32000, ...(isMoe ? { num_experts: 16, num_experts_per_tok: 4 } : {}) },
      total_params: totalParams,
      non_target_params: 0,
      targets,
      co_assign_groups: coAssignGroups
    },
    quant_catalog: PRESET_CATALOG,
    constraints,
    sensitivity,
    pareto_frontier: paretoFrontier,
    active_solution_id: "p_03",
    surrogate_predictor: {
      type: "rbf_v1",
      spec_order: specOrder,
      group_order: groupOrder,
      centers: paretoFrontier.map((pt) => groupOrder.map((g) => Math.max(0, specOrder.indexOf(pt.assignments[g])))),
      weights: paretoFrontier.map(() => 0),
      bias: 0.025,
      linear_weights: groupOrder.map(() => -0.0005),
      kernel: "thin_plate_spline"
    },
    provenance: { autoamq_version: "1.0.0", calibration_dataset: "wikitext2", created_at: "2026-12-17T00:00:00Z", notes: "Programmatic 4-layer Studio demo recipe" }
  };
}

export const BUNDLED_RECIPES: Record<string, QuantPlan> = {
  "demo-llama-4l-mixed": buildDemoPlan({ id: "demo-llama-4l-mixed", repoId: "demo/llama-4l-mixed", archFamily: "dense", modelType: "llama", hidden: 4096, inter: 11008, isMoe: false }),
  "demo-moe-4l-mixed": buildDemoPlan({ id: "demo-moe-4l-mixed", repoId: "demo/qwen3-moe-4l-mixed", archFamily: "moe", modelType: "qwen3_moe", hidden: 2048, inter: 1408, isMoe: true })
};

export const BUNDLED_RECIPE_SUMMARIES: RecipeSummary[] = Object.entries(BUNDLED_RECIPES).map(([id, plan]) => ({
  id, recipe_id: plan.recipe_id, filename: `${id}.amq.json`, repo_id: plan.model.repo_id, arch_family: plan.model.arch_family, model_type: plan.model.model_type, total_params: plan.model.total_params, num_targets: plan.model.targets.length, num_pareto_points: plan.pareto_frontier.length, active_solution_id: plan.active_solution_id
}));
