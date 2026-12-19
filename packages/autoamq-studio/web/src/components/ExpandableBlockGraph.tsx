import React, { useMemo, useState } from "react";
import { ArrowRight, Ban, Layers, Link2, Lock } from "lucide-react";
import type { QuantPlan } from "../types/quantPlan";
import { matchConstraintForTarget } from "../lib/rbfPredictor";
import { buildGroupSummaries, getSpecStyle, type GroupSummary } from "../lib/specStyles";

interface ExpandableBlockGraphProps {
  plan: QuantPlan;
  assignments: Record<string, string>;
  selectedGroupIds: string[];
  onSelectGroupIds: (ids: string[]) => void;
}

export const ExpandableBlockGraph: React.FC<ExpandableBlockGraphProps> = ({
  plan,
  assignments,
  selectedGroupIds,
  onSelectGroupIds
}) => {
  const summaries = useMemo(() => buildGroupSummaries(plan), [plan]);

  const { layerIndices, embedGroup, headGroup, byLayer } = useMemo(() => {
    const map = new Map<number, GroupSummary[]>();
    let embed: GroupSummary | null = null;
    let head: GroupSummary | null = null;
    for (const g of summaries.values()) {
      if (g.layerIdx === null) {
        if (g.role === "lm_head") head = g;
        else if (g.role === "embed") embed = g;
        continue;
      }
      const list = map.get(g.layerIdx) ?? [];
      list.push(g);
      map.set(g.layerIdx, list);
    }
    const indices = Array.from(map.keys()).sort((a, b) => a - b);
    return { layerIndices: indices, embedGroup: embed, headGroup: head, byLayer: map };
  }, [summaries]);

  const [activeLayer, setActiveLayer] = useState<number>(0);
  const currentLayer = layerIndices.includes(activeLayer)
    ? activeLayer
    : (layerIndices[0] ?? 0);

  const blockGroups = byLayer.get(currentLayer) ?? [];
  const blockTotalParams = blockGroups.reduce((acc, g) => acc + g.totalParams, 0);

  const attnNodes = blockGroups.filter((g) => g.role === "attention");
  const ssmNodes = blockGroups.filter((g) => g.role === "ssm");
  const mlpNodes = blockGroups.filter((g) => g.role === "mlp");
  const moeNodes = blockGroups.filter(
    (g) => g.role === "moe_router" || g.role === "moe_expert"
  );

  const renderNode = (group: GroupSummary, subtitle?: string) => {
    const firstTarget = group.targets[0];
    const specId = assignments[group.groupId] ?? assignments[firstTarget.name] ?? "bf16";
    const style = getSpecStyle(specId);
    const rule = matchConstraintForTarget(firstTarget, plan.constraints);
    const pct =
      blockTotalParams > 0 ? ((group.totalParams / blockTotalParams) * 100).toFixed(1) : "0.0";
    const isSelected = selectedGroupIds.includes(group.groupId);

    return (
      <button
        key={group.groupId}
        type="button"
        onClick={() => onSelectGroupIds([group.groupId])}
        className={`flex min-w-[148px] flex-col gap-1 rounded-lg border p-2.5 text-left transition ${style.bg} ${style.border} ${
          isSelected
            ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-[#0b0f17]"
            : "hover:brightness-110"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-xs font-semibold text-slate-100">
            {group.column}
          </span>
          <span className="flex items-center gap-1 font-mono text-[10px]">
            {group.isFused && <Link2 className="h-3 w-3 text-sky-300" />}
            {rule?.mode === "lock" && <Lock className="h-3 w-3 text-amber-300" />}
            {rule?.mode === "skip" && <Ban className="h-3 w-3 text-slate-300" />}
          </span>
        </div>
        {subtitle && <span className="text-[10px] text-slate-400">{subtitle}</span>}
        <div className="mt-1 flex items-center justify-between font-mono text-[11px]">
          <span className={`font-semibold ${style.text}`}>{style.short}</span>
          <span className="text-slate-300">
            {(group.totalParams / 1e6).toFixed(1)}M ({pct}%)
          </span>
        </div>
      </button>
    );
  };

  return (
    <div className="flex h-full flex-col overflow-auto p-4 space-y-5">
      {/* Macro Pipeline */}
      <div className="rounded-lg border border-[#233047] bg-[#0b0f17] p-3">
        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Macro Execution Flow
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {embedGroup && (
            <button
              type="button"
              onClick={() => onSelectGroupIds([embedGroup.groupId])}
              className="rounded-md border border-emerald-500/40 bg-emerald-950/50 px-3 py-1.5 font-mono text-emerald-200 hover:brightness-125"
            >
              Embed ({(embedGroup.totalParams / 1e6).toFixed(0)}M · BF16)
            </button>
          )}
          <ArrowRight className="h-4 w-4 text-slate-500" />
          <div className="flex items-center gap-2 rounded-md border border-sky-500/40 bg-sky-950/40 px-3 py-1.5 font-mono text-sky-200">
            <Layers className="h-3.5 w-3.5" />
            <span>
              Decoder / Hybrid Blocks × {layerIndices.length} (Viewing L
              {String(currentLayer).padStart(2, "0")})
            </span>
          </div>
          <ArrowRight className="h-4 w-4 text-slate-500" />
          <span className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-slate-300">
            RMSNorm
          </span>
          <ArrowRight className="h-4 w-4 text-slate-500" />
          {headGroup && (
            <button
              type="button"
              onClick={() => onSelectGroupIds([headGroup.groupId])}
              className="rounded-md border border-emerald-500/40 bg-emerald-950/50 px-3 py-1.5 font-mono text-emerald-200 hover:brightness-125"
            >
              LM Head ({(headGroup.totalParams / 1e6).toFixed(0)}M · BF16)
            </button>
          )}
        </div>
      </div>

      {/* Block Switcher */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs text-slate-400">Inspect Block:</span>
        {layerIndices.map((idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => setActiveLayer(idx)}
            className={`rounded px-2 py-1 font-mono text-[11px] transition ${
              idx === currentLayer
                ? "bg-sky-600 text-white"
                : "border border-[#233047] bg-[#0b0f17] text-slate-400 hover:text-slate-200"
            }`}
          >
            L{String(idx).padStart(2, "0")}
          </button>
        ))}
      </div>

      {/* Expanded Block Internals */}
      <div className="space-y-4 rounded-xl border border-[#233047] bg-[#0b0f17] p-4">
        <div className="flex items-center justify-between border-b border-[#233047] pb-2">
          <div className="font-mono text-xs font-semibold text-slate-200">
            Block L{String(currentLayer).padStart(2, "0")} Internal Graph
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            Block Params: {(blockTotalParams / 1e6).toFixed(2)}M
          </div>
        </div>

        {attnNodes.length > 0 && (
          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wide text-sky-300">
              Self-Attention Path
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {attnNodes.map((node, i) => (
                <React.Fragment key={node.groupId}>
                  {i > 0 && <ArrowRight className="h-4 w-4 text-slate-500" />}
                  {renderNode(
                    node,
                    node.isFused ? `${node.targets.length} fused linear projections` : "Output projection"
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}

        {ssmNodes.length > 0 && (
          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wide text-violet-300">
              Mamba SSM Path
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {ssmNodes.map((node, i) => (
                <React.Fragment key={node.groupId}>
                  {i > 0 && <ArrowRight className="h-4 w-4 text-slate-500" />}
                  {renderNode(
                    node,
                    node.targets[0]?.module_type === "Conv1d"
                      ? "Depthwise Conv1d (skip)"
                      : "SSM Projection"
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}

        {mlpNodes.length > 0 && (
          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wide text-amber-300">
              SwiGLU MLP Path
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {mlpNodes.map((node, i) => (
                <React.Fragment key={node.groupId}>
                  {i > 0 && <ArrowRight className="h-4 w-4 text-slate-500" />}
                  {renderNode(
                    node,
                    node.isFused ? "Fused gate_proj + up_proj" : "down_proj"
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}

        {moeNodes.length > 0 && (
          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wide text-emerald-300">
              Mixture-of-Experts (FusedMoE) Path
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {moeNodes.map((node, i) => (
                <React.Fragment key={node.groupId}>
                  {i > 0 && <ArrowRight className="h-4 w-4 text-slate-500" />}
                  {renderNode(
                    node,
                    node.role === "moe_router"
                      ? "Top-K Gate Router"
                      : `Routed Experts (${node.targets[0]?.shape[0] ?? 0} experts)`
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
