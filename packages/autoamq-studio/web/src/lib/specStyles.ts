import type { QuantPlan, QuantTarget } from "../types/quantPlan";

export interface SpecVisualStyle {
  short: string;
  bg: string;
  border: string;
  text: string;
  dot: string;
}

const SPEC_STYLE_MAP: Record<string, SpecVisualStyle> = {
  w2a16_int_g64: {
    short: "W2",
    bg: "bg-rose-950/70",
    border: "border-rose-500/50",
    text: "text-rose-200",
    dot: "#f43f5e"
  },
  w3a16_int_g128: {
    short: "W3",
    bg: "bg-orange-950/70",
    border: "border-orange-500/50",
    text: "text-orange-200",
    dot: "#fb923c"
  },
  w4a16_int_g128: {
    short: "W4",
    bg: "bg-amber-950/60",
    border: "border-amber-500/50",
    text: "text-amber-200",
    dot: "#f59e0b"
  },
  w4a16_int_g64: {
    short: "W4g64",
    bg: "bg-amber-900/60",
    border: "border-amber-400/50",
    text: "text-amber-100",
    dot: "#fbbf24"
  },
  nvfp4: {
    short: "NVFP4",
    bg: "bg-violet-950/70",
    border: "border-violet-400/60",
    text: "text-violet-200",
    dot: "#a78bfa"
  },
  mxfp4: {
    short: "MXFP4",
    bg: "bg-fuchsia-950/70",
    border: "border-fuchsia-400/60",
    text: "text-fuchsia-200",
    dot: "#e879f9"
  },
  w8a16_int_ch: {
    short: "W8A16",
    bg: "bg-teal-950/70",
    border: "border-teal-500/50",
    text: "text-teal-200",
    dot: "#2dd4bf"
  },
  w8a8_int8: {
    short: "INT8",
    bg: "bg-cyan-950/70",
    border: "border-cyan-500/50",
    text: "text-cyan-200",
    dot: "#22d3ee"
  },
  w8a8_fp8: {
    short: "FP8",
    bg: "bg-sky-950/70",
    border: "border-sky-400/60",
    text: "text-sky-200",
    dot: "#38bdf8"
  },
  bf16: {
    short: "BF16",
    bg: "bg-emerald-950/70",
    border: "border-emerald-400/60",
    text: "text-emerald-200",
    dot: "#10b981"
  },
  fp16: {
    short: "FP16",
    bg: "bg-emerald-950/70",
    border: "border-emerald-400/60",
    text: "text-emerald-200",
    dot: "#34d399"
  }
};

export function getSpecStyle(specId: string): SpecVisualStyle {
  if (specId in SPEC_STYLE_MAP) {
    return SPEC_STYLE_MAP[specId];
  }
  return {
    short: specId.slice(0, 6).toUpperCase(),
    bg: "bg-slate-800/80",
    border: "border-slate-500/50",
    text: "text-slate-200",
    dot: "#94a3b8"
  };
}

export function sensitivityColor(value: number, maxVal: number): string {
  const ratio = maxVal > 0 ? Math.min(1, Math.max(0, value / maxVal)) : 0;
  // Smooth dark-slate -> amber -> crimson ramp
  if (ratio < 0.35) {
    return `rgba(56, 189, 248, ${0.15 + ratio * 0.6})`;
  }
  if (ratio < 0.7) {
    return `rgba(245, 158, 11, ${0.25 + ratio * 0.55})`;
  }
  return `rgba(244, 63, 94, ${0.35 + ratio * 0.55})`;
}

export function extractRoleColumn(target: QuantTarget): string {
  const gid = target.co_assign_group_id;
  if (gid) {
    const match = /^L\d+_(.+)$/.exec(gid);
    if (match) return match[1];
  }
  const parts = target.name.split(".");
  return parts[parts.length - 1] || target.role;
}

export interface GroupSummary {
  groupId: string;
  layerIdx: number | null;
  column: string;
  targets: QuantTarget[];
  totalParams: number;
  isFused: boolean;
  sensitivity: number;
  role: QuantTarget["role"];
}

export function buildGroupSummaries(plan: QuantPlan): Map<string, GroupSummary> {
  const map = new Map<string, GroupSummary>();
  for (const target of plan.model.targets) {
    const groupId = target.co_assign_group_id ?? target.name;
    const existing = map.get(groupId);
    if (existing) {
      existing.targets.push(target);
      existing.totalParams += target.param_count;
    } else {
      map.set(groupId, {
        groupId,
        layerIdx: target.layer_idx,
        column: extractRoleColumn(target),
        targets: [target],
        totalParams: target.param_count,
        isFused: (plan.model.co_assign_groups[groupId]?.length ?? 0) > 1,
        sensitivity: plan.sensitivity[groupId] ?? plan.sensitivity[target.name] ?? 0,
        role: target.role
      });
    }
  }
  return map;
}
