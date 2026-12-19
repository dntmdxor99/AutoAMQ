import React, { useMemo, useState } from "react";
import { Ban, Link2, Lock } from "lucide-react";
import type { QuantPlan } from "../types/quantPlan";
import { matchConstraintForTarget } from "../lib/rbfPredictor";
import {
  buildGroupSummaries,
  getSpecStyle,
  sensitivityColor,
  type GroupSummary
} from "../lib/specStyles";

interface MatrixHeatmapProps {
  plan: QuantPlan;
  assignments: Record<string, string>;
  selectedGroupIds: string[];
  onSelectGroupIds: (ids: string[]) => void;
}

const COLUMN_ORDER = [
  "qkv",
  "o",
  "ssm_in",
  "conv1d",
  "ssm_out",
  "gate_up",
  "down",
  "moe_router",
  "moe_w13",
  "moe_w2"
];

export const MatrixHeatmap: React.FC<MatrixHeatmapProps> = ({
  plan,
  assignments,
  selectedGroupIds,
  onSelectGroupIds
}) => {
  const [overlay, setOverlay] = useState<"spec" | "sensitivity">("spec");
  const [isDragging, setIsDragging] = useState(false);
  const [dragAnchor, setDragAnchor] = useState<string | null>(null);

  const selectedSet = useMemo(() => new Set(selectedGroupIds), [selectedGroupIds]);

  const { embedGroups, headGroups, layerRows, columns, maxSens, orderedGroupIds } =
    useMemo(() => {
      const summaries = buildGroupSummaries(plan);
      const embeds: GroupSummary[] = [];
      const heads: GroupSummary[] = [];
      const byLayer = new Map<number, Map<string, GroupSummary>>();
      const colSet = new Set<string>();
      const fusedCols = new Set<string>();
      let maxS = 0.0001;

      for (const summary of summaries.values()) {
        maxS = Math.max(maxS, summary.sensitivity);
        if (summary.layerIdx === null) {
          if (summary.role === "lm_head") {
            heads.push(summary);
          } else {
            embeds.push(summary);
          }
          continue;
        }
        colSet.add(summary.column);
        if (summary.isFused) fusedCols.add(summary.column);
        let rowMap = byLayer.get(summary.layerIdx);
        if (!rowMap) {
          rowMap = new Map<string, GroupSummary>();
          byLayer.set(summary.layerIdx, rowMap);
        }
        rowMap.set(summary.column, summary);
      }

      const sortedCols = Array.from(colSet).sort((a, b) => {
        const ia = COLUMN_ORDER.indexOf(a);
        const ib = COLUMN_ORDER.indexOf(b);
        if (ia !== -1 && ib !== -1) return ia - ib;
        if (ia !== -1) return -1;
        if (ib !== -1) return 1;
        return a.localeCompare(b);
      });

      const sortedLayers = Array.from(byLayer.entries())
        .sort(([a], [b]) => a - b)
        .map(([layerIdx, cols]) => ({ layerIdx, cols }));

      const ordered: string[] = [];
      embeds.forEach((g) => ordered.push(g.groupId));
      sortedLayers.forEach(({ cols }) => {
        sortedCols.forEach((c) => {
          const g = cols.get(c);
          if (g) ordered.push(g.groupId);
        });
      });
      heads.forEach((g) => ordered.push(g.groupId));

      return {
        embedGroups: embeds,
        headGroups: heads,
        layerRows: sortedLayers,
        columns: sortedCols.map((c) => ({ name: c, isFused: fusedCols.has(c) })),
        maxSens: maxS,
        orderedGroupIds: ordered
      };
    }, [plan]);

  const handleCellMouseDown = (groupId: string, e: React.MouseEvent) => {
    e.preventDefault();
    if (e.shiftKey && dragAnchor) {
      const idxA = orderedGroupIds.indexOf(dragAnchor);
      const idxB = orderedGroupIds.indexOf(groupId);
      if (idxA !== -1 && idxB !== -1) {
        const [lo, hi] = idxA <= idxB ? [idxA, idxB] : [idxB, idxA];
        onSelectGroupIds(orderedGroupIds.slice(lo, hi + 1));
        return;
      }
    }
    if (e.metaKey || e.ctrlKey) {
      const next = new Set(selectedSet);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      onSelectGroupIds(Array.from(next));
      setDragAnchor(groupId);
      return;
    }
    setIsDragging(true);
    setDragAnchor(groupId);
    onSelectGroupIds([groupId]);
  };

  const handleCellMouseEnter = (groupId: string) => {
    if (!isDragging || !dragAnchor) return;
    const idxA = orderedGroupIds.indexOf(dragAnchor);
    const idxB = orderedGroupIds.indexOf(groupId);
    if (idxA !== -1 && idxB !== -1) {
      const [lo, hi] = idxA <= idxB ? [idxA, idxB] : [idxB, idxA];
      onSelectGroupIds(orderedGroupIds.slice(lo, hi + 1));
    }
  };

  const selectRow = (cols: Map<string, GroupSummary>) => {
    const ids = Array.from(cols.values()).map((g) => g.groupId);
    onSelectGroupIds(ids);
  };

  const selectColumn = (colName: string) => {
    const ids: string[] = [];
    for (const row of layerRows) {
      const g = row.cols.get(colName);
      if (g) ids.push(g.groupId);
    }
    onSelectGroupIds(ids);
  };

  const renderGroupCell = (group: GroupSummary, spanFull = false) => {
    const firstTarget = group.targets[0];
    const specId = assignments[group.groupId] ?? assignments[firstTarget.name] ?? "bf16";
    const style = getSpecStyle(specId);
    const rule = matchConstraintForTarget(firstTarget, plan.constraints);
    const isLocked = rule?.mode === "lock";
    const isSkipped = rule?.mode === "skip";
    const isSelected = selectedSet.has(group.groupId);

    const sensBg =
      overlay === "sensitivity"
        ? { backgroundColor: sensitivityColor(group.sensitivity, maxSens) }
        : undefined;

    return (
      <button
        key={group.groupId}
        type="button"
        onMouseDown={(e) => handleCellMouseDown(group.groupId, e)}
        onMouseEnter={() => handleCellMouseEnter(group.groupId)}
        style={sensBg}
        title={`${group.groupId} (${group.targets.length} target${group.targets.length > 1 ? "s" : ""}) · ${specId} · JSD Sens: ${group.sensitivity.toFixed(4)}`}
        className={`relative flex h-7 items-center justify-between rounded border px-1.5 font-mono text-[11px] transition select-none ${
          spanFull ? "w-full" : "w-full"
        } ${
          overlay === "spec"
            ? `${style.bg} ${style.border} ${style.text}`
            : "border-slate-700/80 text-slate-100"
        } ${isSelected ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-[#0b0f17]" : "hover:brightness-125"}`}
      >
        <span className="truncate font-semibold">
          {overlay === "spec" ? style.short : group.sensitivity.toFixed(3)}
        </span>
        <span className="ml-1 flex items-center gap-0.5 text-[10px] opacity-85">
          {group.isFused && <Link2 className="h-2.5 w-2.5 text-sky-300" />}
          {isLocked && <Lock className="h-2.5 w-2.5 text-amber-300" />}
          {isSkipped && <Ban className="h-2.5 w-2.5 text-slate-300" />}
        </span>
      </button>
    );
  };

  return (
    <div
      className="flex h-full flex-col"
      onMouseUp={() => setIsDragging(false)}
      onMouseLeave={() => setIsDragging(false)}
    >
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#233047] px-3 py-2 text-xs">
        <div className="flex items-center gap-2">
          <span className="text-slate-400">Overlay:</span>
          <div className="inline-flex rounded-md border border-[#233047] bg-[#0b0f17] p-0.5">
            <button
              type="button"
              onClick={() => setOverlay("spec")}
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                overlay === "spec"
                  ? "bg-sky-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              QuantSpec
            </button>
            <button
              type="button"
              onClick={() => setOverlay("sensitivity")}
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                overlay === "sensitivity"
                  ? "bg-amber-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Sensitivity
            </button>
          </div>
          <span className="hidden text-[11px] text-slate-500 sm:inline">
            Click, drag, or Shift+click cells · Click row/col header to batch-select
          </span>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
          {Object.keys(plan.quant_catalog).map((specId) => {
            const st = getSpecStyle(specId);
            return (
              <span key={specId} className="flex items-center gap-1 text-slate-300">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: st.dot }}
                />
                {st.short}
              </span>
            );
          })}
        </div>
      </div>

      {/* Grid */}
      <div className="flex-1 overflow-auto p-3">
        <div className="min-w-[520px] space-y-1">
          {/* Column Headers */}
          <div
            className="sticky top-0 z-10 grid items-center gap-1.5 bg-[#111827] pb-1.5 pt-0.5"
            style={{
              gridTemplateColumns: `56px repeat(${columns.length}, minmax(76px, 1fr))`
            }}
          >
            <div className="font-mono text-[10px] uppercase text-slate-500">Layer</div>
            {columns.map((col) => (
              <button
                key={col.name}
                type="button"
                onClick={() => selectColumn(col.name)}
                title={`Select all '${col.name}' groups`}
                className="flex items-center justify-center gap-1 rounded border border-[#233047] bg-[#161f30] px-1.5 py-1 font-mono text-[11px] text-slate-300 hover:border-sky-500/50 hover:text-sky-200"
              >
                <span className="truncate">{col.name}</span>
                {col.isFused && <Link2 className="h-3 w-3 shrink-0 text-sky-400" />}
              </button>
            ))}
          </div>

          {/* Embed Row */}
          {embedGroups.map((eg) => (
            <div
              key={eg.groupId}
              className="grid items-center gap-1.5"
              style={{ gridTemplateColumns: "56px 1fr" }}
            >
              <div className="font-mono text-[11px] text-slate-400">Emb</div>
              {renderGroupCell(eg, true)}
            </div>
          ))}

          {/* Transformer / Hybrid / MoE Layer Rows */}
          {layerRows.map(({ layerIdx, cols }) => (
            <div
              key={layerIdx}
              className="grid items-center gap-1.5"
              style={{
                gridTemplateColumns: `56px repeat(${columns.length}, minmax(76px, 1fr))`
              }}
            >
              <button
                type="button"
                onClick={() => selectRow(cols)}
                title={`Select all groups in Layer ${layerIdx}`}
                className="rounded border border-transparent py-1 text-left font-mono text-[11px] text-slate-400 hover:border-[#233047] hover:bg-[#161f30] hover:px-1 hover:text-sky-300"
              >
                L{String(layerIdx).padStart(2, "0")}
              </button>
              {columns.map((col) => {
                const grp = cols.get(col.name);
                if (!grp) {
                  return (
                    <div
                      key={`${layerIdx}-${col.name}`}
                      className="h-7 rounded border border-dashed border-slate-800/80 bg-[#0b0f17]/40"
                    />
                  );
                }
                return renderGroupCell(grp);
              })}
            </div>
          ))}

          {/* Head Row */}
          {headGroups.map((hg) => (
            <div
              key={hg.groupId}
              className="grid items-center gap-1.5"
              style={{ gridTemplateColumns: "56px 1fr" }}
            >
              <div className="font-mono text-[11px] text-slate-400">Head</div>
              {renderGroupCell(hg, true)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
