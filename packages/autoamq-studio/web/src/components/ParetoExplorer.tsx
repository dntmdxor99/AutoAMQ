import React, { useMemo, useState } from "react";
import type { ParetoPoint, QuantPlan, ServingConfig } from "../types/quantPlan";
import { estimateVRAM } from "../lib/vramEstimator";

interface ParetoExplorerProps {
  plan: QuantPlan;
  serving: ServingConfig;
  activeSolutionId: string | null;
  editedWeightGb?: number;
  editedTotalGb?: number;
  editedJsd?: number | null;
  hasCustomEdits: boolean;
  onSelectSolution: (point: ParetoPoint) => void;
}

export const ParetoExplorer: React.FC<ParetoExplorerProps> = ({
  plan,
  serving,
  activeSolutionId,
  editedTotalGb,
  editedJsd,
  hasCustomEdits,
  onSelectSolution
}) => {
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const enrichedPoints = useMemo(() => {
    return [...plan.pareto_frontier]
      .map((pt) => {
        const vram = estimateVRAM(plan, serving, pt.assignments);
        return {
          point: pt,
          totalGb: vram.total_gb,
          weightGb: pt.weight_gb,
          jsd: pt.exact_jsd ?? pt.pred_jsd
        };
      })
      .sort((a, b) => a.totalGb - b.totalGb);
  }, [plan, serving]);

  const effectiveBudget =
    serving.vram_budget_gb !== null
      ? serving.vram_budget_gb * serving.gpu_memory_utilization
      : null;

  const activeIdx = Math.max(
    0,
    enrichedPoints.findIndex((p) => p.point.id === activeSolutionId)
  );

  // SVG plot coordinates
  const W = 380;
  const H = 185;
  const PAD = { top: 18, right: 18, bottom: 28, left: 46 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  const xValues = enrichedPoints.map((p) => p.totalGb);
  if (effectiveBudget !== null) xValues.push(effectiveBudget);
  if (hasCustomEdits && editedTotalGb !== undefined) xValues.push(editedTotalGb);

  const yValues = enrichedPoints.map((p) => p.jsd);
  if (hasCustomEdits && editedJsd !== null && editedJsd !== undefined) {
    yValues.push(editedJsd);
  }

  const minX = xValues.length > 0 ? Math.min(...xValues) * 0.92 : 0;
  const maxX = xValues.length > 0 ? Math.max(...xValues) * 1.06 : 24;
  const minY = 0;
  const maxY = yValues.length > 0 ? Math.max(0.01, Math.max(...yValues) * 1.15) : 0.1;

  const scaleX = (x: number) =>
    PAD.left + ((x - minX) / Math.max(0.01, maxX - minX)) * plotW;
  const scaleY = (y: number) =>
    PAD.top + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const polylinePoints = enrichedPoints
    .map((p) => `${scaleX(p.totalGb).toFixed(1)},${scaleY(p.jsd).toFixed(1)}`)
    .join(" ");

  const hovered =
    enrichedPoints.find((p) => p.point.id === hoveredId) ??
    enrichedPoints[activeIdx] ??
    null;

  return (
    <div className="flex flex-col border-b border-[#233047] bg-[#111827] p-3">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Pareto Frontier
        </span>
        {hovered && (
          <span className="font-mono text-[11px] text-sky-300">
            {hovered.point.id} · {hovered.point.avg_bpw.toFixed(2)} bpw ·{" "}
            {hovered.totalGb.toFixed(2)} GB · JSD {hovered.jsd.toFixed(4)}
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-[#233047] bg-[#0b0f17]"
      >
        {/* Horizontal grid lines */}
        {[0.25, 0.5, 0.75, 1.0].map((frac) => {
          const yVal = minY + (maxY - minY) * frac;
          const cy = scaleY(yVal);
          return (
            <g key={frac}>
              <line
                x1={PAD.left}
                y1={cy}
                x2={W - PAD.right}
                y2={cy}
                stroke="#1e293b"
                strokeDasharray="2 3"
              />
              <text
                x={PAD.left - 6}
                y={cy + 3}
                textAnchor="end"
                className="fill-slate-500 font-mono text-[9px]"
              >
                {yVal.toFixed(3)}
              </text>
            </g>
          );
        })}

        {/* Axes */}
        <line
          x1={PAD.left}
          y1={PAD.top}
          x2={PAD.left}
          y2={H - PAD.bottom}
          stroke="#334155"
        />
        <line
          x1={PAD.left}
          y1={H - PAD.bottom}
          x2={W - PAD.right}
          y2={H - PAD.bottom}
          stroke="#334155"
        />

        {/* X ticks */}
        {[0, 0.5, 1].map((frac) => {
          const xVal = minX + (maxX - minX) * frac;
          const cx = scaleX(xVal);
          return (
            <text
              key={frac}
              x={cx}
              y={H - 10}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9px]"
            >
              {xVal.toFixed(1)}G
            </text>
          );
        })}

        {/* Budget Threshold Line */}
        {effectiveBudget !== null && (
          <g>
            <line
              x1={scaleX(effectiveBudget)}
              y1={PAD.top}
              x2={scaleX(effectiveBudget)}
              y2={H - PAD.bottom}
              stroke="#f59e0b"
              strokeWidth={1.5}
              strokeDasharray="4 3"
            />
            <text
              x={Math.min(W - PAD.right - 2, scaleX(effectiveBudget) - 4)}
              y={PAD.top + 10}
              textAnchor="end"
              className="fill-amber-400 font-mono text-[9px]"
            >
              Budget {effectiveBudget.toFixed(1)}G
            </text>
          </g>
        )}

        {/* Frontier Curve */}
        {enrichedPoints.length > 1 && (
          <polyline
            fill="none"
            stroke="#38bdf8"
            strokeOpacity={0.5}
            strokeWidth={1.75}
            points={polylinePoints}
          />
        )}

        {/* Pareto Points */}
        {enrichedPoints.map(({ point, totalGb, jsd }) => {
          const cx = scaleX(totalGb);
          const cy = scaleY(jsd);
          const isActive = point.id === activeSolutionId;
          const fits = effectiveBudget === null || totalGb <= effectiveBudget;
          return (
            <g
              key={point.id}
              className="cursor-pointer"
              onMouseEnter={() => setHoveredId(point.id)}
              onMouseLeave={() => setHoveredId(null)}
              onClick={() => onSelectSolution(point)}
            >
              {isActive && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={8}
                  fill="#38bdf8"
                  fillOpacity={0.2}
                  stroke="#38bdf8"
                  strokeWidth={1}
                />
              )}
              <circle
                cx={cx}
                cy={cy}
                r={isActive ? 5 : 4}
                fill={isActive ? "#38bdf8" : fits ? "#10b981" : "#f43f5e"}
                stroke="#0b0f17"
                strokeWidth={1.2}
              />
            </g>
          );
        })}

        {/* Custom What-If Point */}
        {hasCustomEdits &&
          editedTotalGb !== undefined &&
          editedJsd !== null &&
          editedJsd !== undefined && (
            <circle
              cx={scaleX(editedTotalGb)}
              cy={scaleY(editedJsd)}
              r={5.5}
              fill="none"
              stroke="#a78bfa"
              strokeWidth={2}
            />
          )}

        <text
          x={PAD.left + 4}
          y={PAD.top + 8}
          className="fill-slate-400 font-mono text-[9px]"
        >
          JSD Loss
        </text>
      </svg>

      {/* Synchronized Pareto Slider */}
      {enrichedPoints.length > 0 && (
        <div className="mt-2.5 flex items-center gap-2.5">
          <span className="font-mono text-[10px] text-slate-400">Compress</span>
          <input
            type="range"
            min={0}
            max={Math.max(0, enrichedPoints.length - 1)}
            step={1}
            value={activeIdx}
            onChange={(e) => {
              const target = enrichedPoints[Number(e.target.value)];
              if (target) onSelectSolution(target.point);
            }}
            className="h-1.5 flex-1 cursor-pointer accent-sky-400"
          />
          <span className="font-mono text-[10px] text-slate-400">Quality</span>
        </div>
      )}
    </div>
  );
};
