import React from "react";
import type { VRAMBreakdown } from "../types/quantPlan";

interface VRAMBreakdownBarProps {
  vram: VRAMBreakdown;
}

export const VRAMBreakdownBar: React.FC<VRAMBreakdownBarProps> = ({ vram }) => {
  const denom = Math.max(vram.total_gb, vram.effective_budget_gb ?? 0, 0.1);
  const segments = [
    { label: "Weights", value: vram.weights_gb, color: "bg-sky-500" },
    { label: "Meta", value: vram.metadata_gb, color: "bg-violet-500" },
    { label: "KV Cache", value: vram.kv_cache_gb, color: "bg-amber-500" },
    { label: "SSM State", value: vram.ssm_state_gb, color: "bg-teal-400" },
    {
      label: "Runtime/Act",
      value: vram.activation_gb + vram.runtime_overhead_gb,
      color: "bg-slate-500"
    }
  ].filter((seg) => seg.value > 0.001);

  const fits = vram.fits_budget;

  return (
    <div className="border-b border-[#233047] bg-[#111827] p-3">
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Serving VRAM
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-sky-300">
            {vram.cache_mode}
          </span>
        </div>
        <div className="flex items-center gap-2 font-mono text-xs">
          <span className="text-slate-200">
            {vram.total_gb.toFixed(2)}
            {vram.effective_budget_gb !== null
              ? ` / ${vram.effective_budget_gb.toFixed(1)} GB`
              : " GB"}
          </span>
          {fits !== null && (
            <span
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                fits
                  ? "bg-emerald-950/70 text-emerald-300 border border-emerald-500/40"
                  : "bg-rose-950/70 text-rose-300 border border-rose-500/40"
              }`}
            >
              {fits ? "OK" : "OVER BUDGET"}
            </span>
          )}
        </div>
      </div>

      {/* Stacked Bar */}
      <div className="relative flex h-4 w-full overflow-hidden rounded-md border border-[#233047] bg-[#0b0f17]">
        {segments.map((seg) => (
          <div
            key={seg.label}
            title={`${seg.label}: ${seg.value.toFixed(2)} GB`}
            className={`${seg.color} h-full transition-all duration-200`}
            style={{ width: `${Math.min(100, (seg.value / denom) * 100)}%` }}
          />
        ))}
      </div>

      {/* Legend + Avg BPW */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-2.5 text-slate-400">
          {segments.map((seg) => (
            <span key={seg.label} className="flex items-center gap-1 font-mono text-[10px]">
              <span className={`inline-block h-2 w-2 rounded-sm ${seg.color}`} />
              {seg.label} {seg.value.toFixed(2)}G
            </span>
          ))}
        </div>
        <span className="font-mono text-[11px] font-semibold text-slate-200">
          {vram.avg_bpw.toFixed(2)} bpw
        </span>
      </div>
    </div>
  );
};
