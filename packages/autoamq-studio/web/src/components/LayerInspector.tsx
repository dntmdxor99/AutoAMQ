import React, { useMemo, useState } from "react";
import { Ban, Link2, Lock, Sliders, Unlock } from "lucide-react";
import type {
  ConstraintMode,
  ConstraintRule,
  QuantPlan,
  ServingConfig,
  VerifyExactResponse
} from "../types/quantPlan";
import { computeAvgBpw, matchConstraintForTarget, predictJSD } from "../lib/rbfPredictor";
import { estimateVRAM } from "../lib/vramEstimator";
import { buildGroupSummaries, getSpecStyle } from "../lib/specStyles";

interface LayerInspectorProps {
  plan: QuantPlan;
  serving: ServingConfig;
  assignments: Record<string, string>;
  baselineAssignments: Record<string, string>;
  selectedGroupIds: string[];
  onAssignSpec: (groupIds: string[], specId: string) => void;
  onSetConstraint: (updates: Record<string, ConstraintRule | null>) => void;
  lastVerifyResult: VerifyExactResponse | null;
}

export const LayerInspector: React.FC<LayerInspectorProps> = ({
  plan,
  serving,
  assignments,
  baselineAssignments,
  selectedGroupIds,
  onAssignSpec,
  onSetConstraint,
  lastVerifyResult
}) => {
  const [hoverSpecId, setHoverSpecId] = useState<string | null>(null);
  const [rangeEditOpen, setRangeEditOpen] = useState(false);

  const summaries = useMemo(() => buildGroupSummaries(plan), [plan]);

  const selectedGroups = useMemo(
    () =>
      selectedGroupIds
        .map((id) => summaries.get(id))
        .filter((g): g is NonNullable<typeof g> => g !== undefined),
    [selectedGroupIds, summaries]
  );

  const baseMetrics = useMemo(() => {
    const vram = estimateVRAM(plan, serving, baselineAssignments);
    const jsd = predictJSD(plan, baselineAssignments);
    const bpw = computeAvgBpw(plan, baselineAssignments);
    return { vram, jsd, bpw };
  }, [plan, serving, baselineAssignments]);

  const previewAssignments = useMemo(() => {
    if (!hoverSpecId || selectedGroups.length === 0) return assignments;
    const next = { ...assignments };
    for (const g of selectedGroups) {
      next[g.groupId] = hoverSpecId;
    }
    return next;
  }, [assignments, hoverSpecId, selectedGroups]);

  const previewMetrics = useMemo(() => {
    const vram = estimateVRAM(plan, serving, previewAssignments);
    const jsd = predictJSD(plan, previewAssignments);
    const bpw = computeAvgBpw(plan, previewAssignments);
    return { vram, jsd, bpw };
  }, [plan, serving, previewAssignments]);

  const deltaGb = previewMetrics.vram.total_gb - baseMetrics.vram.total_gb;
  const deltaBpw = previewMetrics.bpw - baseMetrics.bpw;
  const deltaJsd =
    previewMetrics.jsd !== null && baseMetrics.jsd !== null
      ? previewMetrics.jsd - baseMetrics.jsd
      : null;

  if (selectedGroups.length === 0) {
    return (
      <div className="flex flex-1 flex-col justify-center p-4 text-center text-xs text-slate-500">
        Select any cell, row, or column in the Matrix Heatmap or Block Graph to inspect and edit
        its QuantSpec, constraints, and live RBF What-If delta.
      </div>
    );
  }

  const primary = selectedGroups[0];
  const primarySpecId =
    assignments[primary.groupId] ?? assignments[primary.targets[0].name] ?? "bf16";
  const primaryRule = matchConstraintForTarget(primary.targets[0], plan.constraints);
  const totalSelectedParams = selectedGroups.reduce((acc, g) => acc + g.totalParams, 0);
  const avgSens =
    selectedGroups.reduce((acc, g) => acc + g.sensitivity, 0) / selectedGroups.length;

  const setMode = (mode: ConstraintMode) => {
    if (mode === "free") {
      const updates: Record<string, ConstraintRule | null> = {};
      for (const g of selectedGroups) {
        updates[g.groupId] = null;
      }
      onSetConstraint(updates);
      setRangeEditOpen(false);
      return;
    }
    if (mode === "lock") {
      const updates: Record<string, ConstraintRule | null> = {};
      for (const g of selectedGroups) {
        updates[g.groupId] = {
          mode: "lock",
          spec_id: assignments[g.groupId] ?? assignments[g.targets[0]?.name] ?? primarySpecId,
          reason: "user_ui_lock"
        };
      }
      onSetConstraint(updates);
      return;
    }
    if (mode === "skip") {
      const updates: Record<string, ConstraintRule | null> = {};
      for (const g of selectedGroups) {
        updates[g.groupId] = { mode: "skip", reason: "user_ui_skip" };
      }
      onSetConstraint(updates);
      if ("bf16" in plan.quant_catalog) {
        onAssignSpec(
          selectedGroups.map((g) => g.groupId),
          "bf16"
        );
      }
      return;
    }
    if (mode === "range") {
      setRangeEditOpen((v) => !v);
    }
  };

  const toggleRangeSpec = (specId: string) => {
    const currentAllowed = new Set(
      primaryRule?.mode === "range" && primaryRule.allowed_specs
        ? primaryRule.allowed_specs
        : Object.keys(plan.quant_catalog)
    );
    if (currentAllowed.has(specId) && currentAllowed.size > 1) {
      currentAllowed.delete(specId);
    } else {
      currentAllowed.add(specId);
    }
    const updates: Record<string, ConstraintRule | null> = {};
    for (const g of selectedGroups) {
      updates[g.groupId] = {
        mode: "range",
        allowed_specs: Array.from(currentAllowed),
        reason: "user_ui_range"
      };
    }
    onSetConstraint(updates);
  };

  return (
    <div className="flex flex-1 flex-col justify-between overflow-auto bg-[#111827] p-3 text-xs">
      <div className="space-y-3">
        {/* Header */}
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-1.5 font-mono text-xs font-semibold text-slate-100">
              <span>
                {selectedGroups.length === 1
                  ? primary.groupId
                  : `${selectedGroups.length} Groups Selected`}
              </span>
              {selectedGroups.length === 1 && primary.isFused && (
                <span className="inline-flex items-center gap-0.5 rounded bg-sky-950/80 px-1.5 py-0.5 text-[10px] text-sky-300 border border-sky-500/40">
                  <Link2 className="h-2.5 w-2.5" />
                  Fused ({primary.targets.length})
                </span>
              )}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">
              Params: {(totalSelectedParams / 1e6).toFixed(2)}M · Sens:{" "}
              {avgSens.toFixed(4)}
            </div>
          </div>

          {primaryRule && (
            <span className="rounded border border-amber-500/40 bg-amber-950/50 px-1.5 py-0.5 font-mono text-[10px] uppercase text-amber-300">
              {primaryRule.mode}
            </span>
          )}
        </div>

        {/* Target FQN List */}
        {selectedGroups.length === 1 && (
          <div className="rounded border border-[#233047] bg-[#0b0f17] p-2 font-mono text-[10px] text-slate-400">
            {primary.targets.map((t) => (
              <div key={t.name} className="flex justify-between gap-2 truncate">
                <span className="truncate text-slate-300">{t.name}</span>
                <span className="shrink-0 text-slate-500">[{t.shape.join("×")}]</span>
              </div>
            ))}
          </div>
        )}

        {/* Spec Selector Chips */}
        <div>
          <div className="mb-1.5 text-[11px] font-medium text-slate-300">
            Assign QuantSpec
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.keys(plan.quant_catalog).map((specId) => {
              const st = getSpecStyle(specId);
              const isCurrent = selectedGroups.every(
                (g) => (assignments[g.groupId] ?? primarySpecId) === specId
              );
              return (
                <button
                  key={specId}
                  type="button"
                  onMouseEnter={() => setHoverSpecId(specId)}
                  onMouseLeave={() => setHoverSpecId(null)}
                  onClick={() =>
                    onAssignSpec(
                      selectedGroups.map((g) => g.groupId),
                      specId
                    )
                  }
                  className={`flex items-center gap-1.5 rounded-md border px-2 py-1 font-mono text-[11px] transition ${
                    isCurrent
                      ? `${st.bg} ${st.border} ${st.text} ring-1 ring-sky-400`
                      : "border-[#233047] bg-[#0b0f17] text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: st.dot }}
                  />
                  {st.short}
                </button>
              );
            })}
          </div>
        </div>

        {/* Constraint Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setMode("lock")}
            className={`flex items-center gap-1 rounded border px-2 py-1 text-[11px] ${
              primaryRule?.mode === "lock"
                ? "border-amber-500/60 bg-amber-950/60 text-amber-200"
                : "border-[#233047] bg-[#0b0f17] text-slate-300 hover:border-amber-500/40"
            }`}
          >
            <Lock className="h-3 w-3" />
            Lock
          </button>
          <button
            type="button"
            onClick={() => setMode("range")}
            className={`flex items-center gap-1 rounded border px-2 py-1 text-[11px] ${
              primaryRule?.mode === "range"
                ? "border-sky-500/60 bg-sky-950/60 text-sky-200"
                : "border-[#233047] bg-[#0b0f17] text-slate-300 hover:border-sky-500/40"
            }`}
          >
            <Sliders className="h-3 w-3" />
            Range
          </button>
          <button
            type="button"
            onClick={() => setMode("skip")}
            className={`flex items-center gap-1 rounded border px-2 py-1 text-[11px] ${
              primaryRule?.mode === "skip"
                ? "border-rose-500/60 bg-rose-950/60 text-rose-200"
                : "border-[#233047] bg-[#0b0f17] text-slate-300 hover:border-rose-500/40"
            }`}
          >
            <Ban className="h-3 w-3" />
            Skip
          </button>
          {primaryRule && (
            <button
              type="button"
              onClick={() => setMode("free")}
              className="flex items-center gap-1 rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 text-[11px] text-slate-400 hover:text-slate-200"
            >
              <Unlock className="h-3 w-3" />
              Clear
            </button>
          )}
        </div>

        {rangeEditOpen && (
          <div className="rounded border border-sky-500/30 bg-[#0b0f17] p-2">
            <div className="mb-1 text-[10px] text-slate-400">
              Allowed candidate specs during Re-optimize:
            </div>
            <div className="flex flex-wrap gap-1">
              {Object.keys(plan.quant_catalog).map((specId) => {
                const allowed =
                  primaryRule?.mode === "range" && primaryRule.allowed_specs
                    ? primaryRule.allowed_specs.includes(specId)
                    : true;
                return (
                  <button
                    key={specId}
                    type="button"
                    onClick={() => toggleRangeSpec(specId)}
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] border ${
                      allowed
                        ? "border-sky-500/50 bg-sky-950/60 text-sky-200"
                        : "border-slate-700 bg-slate-900 text-slate-500"
                    }`}
                  >
                    {getSpecStyle(specId).short}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Live What-If Predictor Box */}
      <div className="mt-3 space-y-1.5 rounded-lg border border-[#233047] bg-[#0b0f17] p-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-300">
            RBF What-If Predictor {hoverSpecId ? `(Hover: ${getSpecStyle(hoverSpecId).short})` : ""}
          </span>
          <span className="font-mono text-[10px] text-slate-500">&lt;1ms client</span>
        </div>

        <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
          <div>
            <div className="text-[10px] text-slate-500">ΔVRAM</div>
            <div
              className={
                deltaGb > 0.001
                  ? "text-amber-300"
                  : deltaGb < -0.001
                    ? "text-emerald-300"
                    : "text-slate-300"
              }
            >
              {deltaGb >= 0 ? "+" : ""}
              {deltaGb.toFixed(3)} GB
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">ΔJSD</div>
            <div
              className={
                deltaJsd !== null && deltaJsd > 0.0001
                  ? "text-rose-300"
                  : deltaJsd !== null && deltaJsd < -0.0001
                    ? "text-emerald-300"
                    : "text-slate-300"
              }
            >
              {deltaJsd === null
                ? "N/A"
                : `${deltaJsd >= 0 ? "+" : ""}${deltaJsd.toFixed(5)}`}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">ΔBPW</div>
            <div className="text-slate-200">
              {deltaBpw >= 0 ? "+" : ""}
              {deltaBpw.toFixed(3)}
            </div>
          </div>
        </div>

        {lastVerifyResult && (
          <div className="mt-1 border-t border-slate-800 pt-1.5 font-mono text-[10px] text-slate-400">
            Verify ({lastVerifyResult.status}):{" "}
            {lastVerifyResult.exact_jsd !== null &&
            lastVerifyResult.exact_jsd !== undefined
              ? `Exact JSD ${lastVerifyResult.exact_jsd.toFixed(5)}`
              : lastVerifyResult.message}
          </div>
        )}
      </div>
    </div>
  );
};
