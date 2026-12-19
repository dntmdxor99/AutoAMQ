import type {
  CacheMode,
  KVDType,
  QuantPlan,
  QuantSpec,
  QuantTarget,
  ServingConfig,
  SSMDType,
  VRAMBreakdown
} from "../types/quantPlan";
import { resolveTargetAssignments } from "./rbfPredictor";

const SCALE_DTYPE_BYTES: Record<string, number> = {
  fp16: 2.0,
  bf16: 2.0,
  fp8_e4m3: 1.0,
  e8m0: 1.0,
  fp32: 4.0
};

const KV_DTYPE_BYTES: Record<KVDType, number> = {
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  int8: 1.0
};

const SSM_DTYPE_BYTES: Record<SSMDType, number> = {
  fp32: 4.0,
  bf16: 2.0,
  fp16: 2.0
};

const IN_HIDDEN_LEAVES = new Set([
  "q_proj",
  "k_proj",
  "v_proj",
  "qkv_proj",
  "wq",
  "wk",
  "wv",
  "wqkv",
  "c_attn",
  "q_a_proj",
  "kv_a_proj_with_mqa",
  "gate_proj",
  "up_proj",
  "gate_up_proj",
  "w1",
  "w3",
  "fc1",
  "c_fc",
  "dense_h_to_4h",
  "in_proj"
]);

const OUT_HIDDEN_LEAVES = new Set([
  "o_proj",
  "wo",
  "down_proj",
  "w2",
  "fc2",
  "c_proj",
  "dense_4h_to_h",
  "out_proj"
]);

const MLP_UP_LEAVES = new Set([
  "gate_proj",
  "up_proj",
  "w1",
  "w3",
  "fc1",
  "c_fc",
  "dense_h_to_4h"
]);

const MLP_DOWN_LEAVES = new Set(["down_proj", "w2", "fc2", "dense_4h_to_h"]);

function leafName(name: string): string {
  const parts = name.toLowerCase().replace(/-/g, "_").split(".").filter(Boolean);
  return parts[parts.length - 1] ?? "";
}

function inferHiddenSize(targets: QuantTarget[], cfg: Record<string, unknown>): number {
  const votes = new Map<number, number>();
  const addVote = (dim: number | undefined, weight: number) => {
    if (typeof dim === "number" && Number.isFinite(dim) && dim > 0) {
      votes.set(dim, (votes.get(dim) ?? 0) + weight);
    }
  };

  for (const t of targets) {
    if (t.shape.length < 2) continue;
    const leaf = leafName(t.name);
    if (t.role === "embed" || t.role === "lm_head") {
      addVote(t.shape[1], 3);
    } else if (t.role === "moe_router") {
      addVote(t.shape[t.shape.length - 1], 2);
    } else if (OUT_HIDDEN_LEAVES.has(leaf)) {
      addVote(t.shape[t.shape.length - 2], 1);
    } else if (IN_HIDDEN_LEAVES.has(leaf)) {
      addVote(t.shape[t.shape.length - 1], 1);
    }
  }

  let bestDim = 0;
  let bestVotes = -1;
  for (const [dim, count] of votes.entries()) {
    if (count > bestVotes) {
      bestVotes = count;
      bestDim = dim;
    }
  }
  if (bestDim > 0) return bestDim;
  if (typeof cfg.hidden_size === "number") return cfg.hidden_size;
  if (typeof cfg.d_model === "number") return cfg.d_model;
  return 0;
}

export function compressedTensorsFormat(spec: QuantSpec): string {
  const isUnquantized =
    (spec.weight_dtype === "bf16" || spec.weight_dtype === "fp16") &&
    spec.act_dtype === "none";
  if (isUnquantized) return "unquantized";
  if (spec.weight_dtype === "fp") {
    if (spec.weight_bits === 8) return "float-quantized";
    if (spec.weight_bits === 4) {
      if (spec.scale_dtype === "e8m0" || spec.weight_group_size === 32) {
        return "mxfp4-pack-quantized";
      }
      return "nvfp4-pack-quantized";
    }
    return "float-quantized";
  }
  if (spec.weight_bits <= 4) return "pack-quantized";
  if (spec.weight_bits === 8 && spec.act_dtype === "none") return "pack-quantized";
  return "int-quantized";
}

export function estimateParamBytes(
  spec: QuantSpec,
  numParams: number,
  numRows = 1,
  cols?: number
): [number, number] {
  if (numParams <= 0) return [0, 0];
  const isUnquantized =
    (spec.weight_dtype === "bf16" || spec.weight_dtype === "fp16") &&
    spec.act_dtype === "none";
  if (isUnquantized) {
    return [numParams * (spec.weight_bits / 8.0), 0];
  }

  const weightBytes = numParams * (spec.weight_bits / 8.0);
  let numGroups: number;
  if (spec.weight_group_size !== null && spec.weight_group_size > 0) {
    if (cols !== undefined && cols > 0) {
      numGroups = Math.max(1, numRows) * Math.ceil(cols / spec.weight_group_size);
    } else {
      numGroups = Math.ceil(numParams / spec.weight_group_size);
    }
  } else {
    numGroups = Math.max(1, numRows);
  }

  const scaleBytes = spec.scale_dtype ? SCALE_DTYPE_BYTES[spec.scale_dtype] ?? 2.0 : 0.0;
  const asymZpBytes = !spec.weight_symmetric ? spec.weight_bits / 8.0 : 0.0;
  let metadataBytes = numGroups * (scaleBytes + asymZpBytes);

  if (compressedTensorsFormat(spec) === "nvfp4-pack-quantized") {
    metadataBytes += 4.0;
  }

  return [weightBytes, metadataBytes];
}

export function estimateVRAM(
  plan: QuantPlan,
  serving: ServingConfig,
  assignments: Record<string, string>
): VRAMBreakdown {
  const GIB = 1024 ** 3;
  const resolved = resolveTargetAssignments(plan, assignments);

  const nonTargetParams = plan.model.non_target_params ?? 0;
  let weightBytes = nonTargetParams * 2.0;
  let metadataBytes = 0;
  let targetParamSum = 0;

  const byLayerAttn = new Map<number, Map<string, QuantTarget>>();
  const byLayerSsm = new Map<number, Map<string, QuantTarget>>();
  let maxInter = 0;

  for (const target of plan.model.targets) {
    const paramCount =
      target.param_count > 0
        ? target.param_count
        : target.shape.reduce((acc, d) => acc * d, target.shape.length > 0 ? 1 : 0);

    const isTied = Boolean(target.extra && target.extra.tied_to);
    if (!isTied) {
      targetParamSum += paramCount;

      const specId = resolved[target.name] ?? "bf16";
      const spec = plan.quant_catalog[specId];
      const numRows =
        target.shape.length >= 2
          ? target.shape.slice(0, -1).reduce((a, b) => a * b, 1)
          : (target.shape[0] ?? 1);
      const cols =
        target.shape.length >= 2 ? target.shape[target.shape.length - 1] : undefined;

      if (spec) {
        const [wb, mb] = estimateParamBytes(spec, paramCount, Math.max(1, numRows), cols);
        weightBytes += wb;
        metadataBytes += mb;
      } else {
        weightBytes += paramCount * 2;
      }
    }

    const leaf = leafName(target.name);
    if ((target.role === "mlp" || target.role === "moe_expert") && target.shape.length >= 2) {
      if (MLP_DOWN_LEAVES.has(leaf)) {
        maxInter = Math.max(maxInter, target.shape[target.shape.length - 1]);
      } else if (MLP_UP_LEAVES.has(leaf)) {
        maxInter = Math.max(maxInter, target.shape[target.shape.length - 2]);
      } else if (leaf === "gate_up_proj") {
        maxInter = Math.max(maxInter, Math.floor(target.shape[target.shape.length - 2] / 2));
      }
    }

    if (target.layer_idx !== null && target.layer_idx !== undefined) {
      if (target.role === "attention") {
        let map = byLayerAttn.get(target.layer_idx);
        if (!map) {
          map = new Map<string, QuantTarget>();
          byLayerAttn.set(target.layer_idx, map);
        }
        if (!map.has(leaf)) map.set(leaf, target);
      } else if (target.role === "ssm") {
        let map = byLayerSsm.get(target.layer_idx);
        if (!map) {
          map = new Map<string, QuantTarget>();
          byLayerSsm.set(target.layer_idx, map);
        }
        if (!map.has(leaf)) map.set(leaf, target);
      }
    }
  }

  const cfg = plan.model.config_snapshot;
  const hiddenSize = inferHiddenSize(plan.model.targets, cfg);
  const kvBytesPerElem = KV_DTYPE_BYTES[serving.kv_dtype] ?? 2.0;

  let kvCacheBytes = 0;
  let isMla = false;
  let lAttn = 0;
  for (const map of byLayerAttn.values()) {
    const mlaKvA = map.get("kv_a_proj_with_mqa");
    if (mlaKvA && mlaKvA.shape.length >= 2) {
      isMla = true;
      lAttn += 1;
      kvCacheBytes +=
        mlaKvA.shape[0] * serving.context_length * serving.batch_size * kvBytesPerElem;
      continue;
    }
    const kProj = map.get("k_proj") ?? map.get("wk");
    const vProj = map.get("v_proj") ?? map.get("wv");
    if (kProj && vProj) {
      lAttn += 1;
      kvCacheBytes +=
        (kProj.shape[0] + vProj.shape[0]) *
        serving.context_length *
        serving.batch_size *
        kvBytesPerElem;
      continue;
    }
    const qkv = map.get("qkv_proj") ?? map.get("wqkv") ?? map.get("c_attn");
    if (qkv && qkv.shape.length >= 2) {
      lAttn += 1;
      const oProj = map.get("o_proj") ?? map.get("wo") ?? map.get("c_proj");
      const kvDim =
        oProj && oProj.shape.length >= 2
          ? Math.max(0, qkv.shape[0] - oProj.shape[1])
          : 2 * Math.floor(qkv.shape[0] / 3);
      kvCacheBytes += kvDim * serving.context_length * serving.batch_size * kvBytesPerElem;
    }
  }

  const stateBytesPerElem = SSM_DTYPE_BYTES[serving.ssm_state_dtype] ?? 4.0;
  const convBytesPerElem = SSM_DTYPE_BYTES[serving.ssm_conv_dtype] ?? 2.0;
  let ssmStateBytes = 0;
  let lSsm = 0;
  for (const map of byLayerSsm.values()) {
    const outProj = map.get("out_proj");
    const conv1d = map.get("conv1d");
    const aLog = map.get("a_log");
    const xProj = map.get("x_proj");
    const dtProj = map.get("dt_proj");
    const inProj = map.get("in_proj");

    let dInner = 0;
    if (outProj && outProj.shape.length >= 2) dInner = outProj.shape[1];
    else if (dtProj && dtProj.shape.length >= 2) dInner = dtProj.shape[0];
    else if (aLog && aLog.shape.length === 2) dInner = aLog.shape[0];
    else if (conv1d && conv1d.shape.length >= 1) dInner = conv1d.shape[0];
    else if (inProj && inProj.shape.length >= 2) dInner = Math.floor(inProj.shape[0] / 2);

    const dConv = conv1d && conv1d.shape.length >= 1 ? conv1d.shape[conv1d.shape.length - 1] : 0;

    let dState = 0;
    if (aLog && aLog.shape.length === 2) {
      dState = aLog.shape[1];
    } else if (xProj && dtProj && xProj.shape.length >= 2 && dtProj.shape.length >= 2) {
      dState = Math.max(0, Math.floor((xProj.shape[0] - dtProj.shape[1]) / 2));
    } else if (conv1d && dInner > 0 && conv1d.shape.length >= 1) {
      const extraCh = Math.max(0, conv1d.shape[0] - dInner);
      if (extraCh > 0) {
        const nGroups =
          typeof cfg.n_groups === "number"
            ? cfg.n_groups
            : typeof cfg.mamba_n_groups === "number"
              ? cfg.mamba_n_groups
              : 1;
        dState = Math.floor(extraCh / Math.max(1, 2 * nGroups));
      }
    }
    if (dState === 0) {
      if (typeof cfg.d_state === "number") dState = cfg.d_state;
      else if (typeof cfg.state_size === "number") dState = cfg.state_size;
      else if (typeof cfg.mamba_d_state === "number") dState = cfg.mamba_d_state;
    }

    if (dInner > 0 || dState > 0 || dConv > 0) {
      lSsm += 1;
      ssmStateBytes +=
        serving.batch_size *
        (dInner * dState * stateBytesPerElem +
          dInner * Math.max(0, dConv - 1) * convBytesPerElem);
    }
  }

  let cacheMode: CacheMode = "mha_gqa";
  if (lAttn > 0 && lSsm > 0) cacheMode = "hybrid";
  else if (lSsm > 0) cacheMode = "ssm";
  else if (isMla) cacheMode = "mla";

  const effectiveActDim = Math.max(hiddenSize, Math.floor(maxInter / 4));
  const activationBytes =
    serving.batch_size * serving.context_length * effectiveActDim * 8.0;
  const weightsGb = weightBytes / GIB;
  const metadataGb = metadataBytes / GIB;
  const kvCacheGb = kvCacheBytes / GIB;
  const ssmStateGb = ssmStateBytes / GIB;
  const activationGb = activationBytes / GIB;
  const subtotalGb = weightsGb + metadataGb + kvCacheGb + ssmStateGb + activationGb;
  const runtimeOverheadGb = serving.cuda_context_gb + 0.03 * subtotalGb;
  const totalGb = subtotalGb + runtimeOverheadGb;

  const effectiveBudgetGb =
    serving.vram_budget_gb !== null
      ? serving.vram_budget_gb * serving.gpu_memory_utilization
      : null;
  const fitsBudget = effectiveBudgetGb !== null ? totalGb <= effectiveBudgetGb : null;

  const effectiveTotalParams =
    plan.model.total_params > 0 ? plan.model.total_params : targetParamSum + nonTargetParams;
  const avgBpw =
    effectiveTotalParams > 0
      ? Number((((weightBytes + metadataBytes) * 8.0) / effectiveTotalParams).toFixed(4))
      : 16.0;

  return {
    weights_gb: Number(weightsGb.toFixed(4)),
    metadata_gb: Number(metadataGb.toFixed(4)),
    kv_cache_gb: Number(kvCacheGb.toFixed(4)),
    ssm_state_gb: Number(ssmStateGb.toFixed(4)),
    activation_gb: Number(activationGb.toFixed(4)),
    runtime_overhead_gb: Number(runtimeOverheadGb.toFixed(4)),
    total_gb: Number(totalGb.toFixed(4)),
    effective_budget_gb:
      effectiveBudgetGb !== null ? Number(effectiveBudgetGb.toFixed(4)) : null,
    fits_budget: fitsBudget,
    avg_bpw: avgBpw,
    cache_mode: cacheMode
  };
}
