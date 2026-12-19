import React, { useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  Play,
  RefreshCw,
  SearchCode,
  Sparkles,
  X
} from "lucide-react";
import type {
  KVDType,
  QuantPlan,
  RecipeSummary,
  SearchJobStatus,
  ServingConfig
} from "../types/quantPlan";

interface TopBarProps {
  recipes: RecipeSummary[];
  activePlan: QuantPlan;
  selectedRecipeId: string;
  onSelectRecipe: (id: string) => void;
  serving: ServingConfig;
  onChangeServing: (next: ServingConfig) => void;
  isLiveMode: boolean;
  serverAvailable: boolean;
  gpuName?: string | null;
  onToggleMode: () => void;
  onIntrospect: (payload: {
    repo_id?: string;
    tensor_shapes?: Record<string, number[]>;
  }) => Promise<void>;
  onRunSearch: (modelPath?: string, useSynthetic?: boolean) => void;
  onReoptimize: (modelPath?: string, useSynthetic?: boolean) => void;
  onVerifyExact: (modelPath?: string) => void;
  onToggleExport: () => void;
  searchJob: SearchJobStatus | null;
  verifying: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  recipes,
  activePlan,
  selectedRecipeId,
  onSelectRecipe,
  serving,
  onChangeServing,
  isLiveMode,
  serverAvailable,
  gpuName,
  onToggleMode,
  onIntrospect,
  onRunSearch,
  onReoptimize,
  onVerifyExact,
  onToggleExport,
  searchJob,
  verifying
}) => {
  const [showIntrospect, setShowIntrospect] = useState(false);
  const [repoIdInput, setRepoIdInput] = useState("meta-llama/Llama-3.1-8B-Instruct");
  const [shapesJsonInput, setShapesJsonInput] = useState("");
  const [modelPathInput, setModelPathInput] = useState("");
  const [introspecting, setIntrospecting] = useState(false);
  const [introspectError, setIntrospectError] = useState<string | null>(null);

  const isSearching = searchJob?.status === "running" || searchJob?.status === "pending";

  const handleIntrospectSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIntrospectError(null);
    setIntrospecting(true);
    try {
      let parsedShapes: Record<string, number[]> | undefined;
      if (shapesJsonInput.trim()) {
        parsedShapes = JSON.parse(shapesJsonInput) as Record<string, number[]>;
      }
      await onIntrospect({
        repo_id: repoIdInput.trim() || undefined,
        tensor_shapes: parsedShapes
      });
      setShowIntrospect(false);
    } catch (err) {
      setIntrospectError(err instanceof Error ? err.message : String(err));
    } finally {
      setIntrospecting(false);
    }
  };

  return (
    <>
      <header className="border-b border-[#233047] bg-[#111827] px-4 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Left: Brand + Recipe Selector + Mode */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 border border-sky-400/30 text-sky-400">
                <Sparkles className="h-4 w-4" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-semibold tracking-tight text-slate-100">
                    AutoAMQ Studio
                  </span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    v1.0
                  </span>
                </div>
                <div className="text-[11px] text-slate-400">
                  {activePlan.model.repo_id} ·{" "}
                  <span className="font-mono uppercase text-sky-300">
                    {activePlan.model.arch_family}
                  </span>{" "}
                  · {(activePlan.model.total_params / 1e9).toFixed(2)}B
                </div>
              </div>
            </div>

            <select
              aria-label="Select Recipe"
              value={selectedRecipeId}
              onChange={(e) => onSelectRecipe(e.target.value)}
              className="rounded-md border border-[#233047] bg-[#0b0f17] px-2.5 py-1.5 text-xs font-medium text-slate-200 focus:border-sky-500 focus:outline-none"
            >
              {recipes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id} ({r.arch_family.toUpperCase()} · {(r.total_params / 1e9).toFixed(1)}B)
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={onToggleMode}
              title={
                serverAvailable
                  ? "Click to toggle between Live Server Mode and Static Zero-GPU Mode"
                  : "Backend server not reachable — running in Static Zero-GPU Mode"
              }
              className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] transition ${
                isLiveMode
                  ? "border-emerald-500/50 bg-emerald-950/60 text-emerald-300"
                  : "border-amber-500/40 bg-amber-950/40 text-amber-200"
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              {isLiveMode
                ? `Live GPU${gpuName ? ` (${gpuName})` : ""}`
                : "Static Zero-GPU"}
            </button>

            {isLiveMode && (
              <button
                type="button"
                onClick={() => setShowIntrospect(true)}
                className="flex items-center gap-1.5 rounded-md border border-[#233047] bg-[#161f30] px-2.5 py-1.5 text-xs text-slate-200 hover:border-sky-500/50 hover:text-sky-200"
              >
                <SearchCode className="h-3.5 w-3.5" />
                Introspect
              </button>
            )}
          </div>

          {/* Center: Serving Controls */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5 rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 text-slate-400">
              <span>VRAM</span>
              <input
                type="number"
                min={1}
                step={1}
                value={serving.vram_budget_gb ?? 24}
                onChange={(e) =>
                  onChangeServing({
                    ...serving,
                    vram_budget_gb: Math.max(1, Number(e.target.value) || 24)
                  })
                }
                className="w-12 bg-transparent font-mono text-slate-100 focus:outline-none"
              />
              <span>GB</span>
            </label>

            <label className="flex items-center gap-1.5 rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 text-slate-400">
              <span>Ctx</span>
              <select
                value={serving.context_length}
                onChange={(e) =>
                  onChangeServing({ ...serving, context_length: Number(e.target.value) })
                }
                className="bg-transparent font-mono text-slate-100 focus:outline-none"
              >
                {[2048, 4096, 8192, 16384, 32768, 65536, 131072].map((ctx) => (
                  <option key={ctx} value={ctx} className="bg-[#111827]">
                    {ctx >= 1024 ? `${ctx / 1024}K` : ctx}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5 rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 text-slate-400">
              <span>Batch</span>
              <input
                type="number"
                min={1}
                max={256}
                value={serving.batch_size}
                onChange={(e) =>
                  onChangeServing({
                    ...serving,
                    batch_size: Math.max(1, Number(e.target.value) || 1)
                  })
                }
                className="w-10 bg-transparent font-mono text-slate-100 focus:outline-none"
              />
            </label>

            <label className="flex items-center gap-1.5 rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 text-slate-400">
              <span>KV</span>
              <select
                value={serving.kv_dtype}
                onChange={(e) =>
                  onChangeServing({ ...serving, kv_dtype: e.target.value as KVDType })
                }
                className="bg-transparent font-mono uppercase text-slate-100 focus:outline-none"
              >
                <option value="bf16" className="bg-[#111827]">
                  BF16
                </option>
                <option value="fp16" className="bg-[#111827]">
                  FP16
                </option>
                <option value="fp8" className="bg-[#111827]">
                  FP8
                </option>
                <option value="int8" className="bg-[#111827]">
                  INT8
                </option>
              </select>
            </label>
          </div>

          {/* Right: Live Search & Export Actions */}
          <div className="flex flex-wrap items-center gap-2">
            {isLiveMode && (
              <input
                type="text"
                placeholder="Model path (optional)"
                value={modelPathInput}
                onChange={(e) => setModelPathInput(e.target.value)}
                className="w-40 rounded-md border border-[#233047] bg-[#0b0f17] px-2 py-1.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
            )}

            <button
              type="button"
              disabled={!isLiveMode || isSearching}
              onClick={() => onRunSearch(modelPathInput || undefined, !modelPathInput)}
              title={
                isLiveMode
                  ? "Run background AMQ evolutionary search"
                  : "Requires Live GPU Server Mode"
              }
              className="flex items-center gap-1.5 rounded-md bg-sky-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500"
            >
              {isSearching ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run AMQ Search
            </button>

            <button
              type="button"
              disabled={!isLiveMode || isSearching}
              onClick={() => onReoptimize(modelPathInput || undefined, !modelPathInput)}
              title={
                isLiveMode
                  ? "Re-optimize unlocked groups while preserving locked layers"
                  : "Requires Live GPU Server Mode"
              }
              className="flex items-center gap-1.5 rounded-md border border-[#233047] bg-[#161f30] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-500/50 disabled:cursor-not-allowed disabled:text-slate-500"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Re-optimize
            </button>

            <button
              type="button"
              disabled={!isLiveMode || verifying}
              onClick={() => onVerifyExact(modelPathInput || undefined)}
              title={
                isLiveMode
                  ? "Verify current assignment with On-the-Fly RTN Proxy"
                  : "Requires Live GPU Server Mode"
              }
              className="flex items-center gap-1.5 rounded-md border border-[#233047] bg-[#161f30] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-emerald-500/50 disabled:cursor-not-allowed disabled:text-slate-500"
            >
              {verifying ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              )}
              Verify Exact
            </button>

            <button
              type="button"
              onClick={onToggleExport}
              className="flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-950/50 px-3 py-1.5 text-xs font-medium text-emerald-200 transition hover:bg-emerald-900/60"
            >
              <Download className="h-3.5 w-3.5" />
              Export
            </button>
          </div>
        </div>

        {isSearching && searchJob && (
          <div className="mt-2 flex items-center gap-3 rounded border border-sky-500/30 bg-sky-950/30 px-3 py-1.5 text-xs text-sky-200">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
            <span className="font-mono">
              {searchJob.mode.toUpperCase()} · Gen {searchJob.generation}/
              {searchJob.total_generations}
            </span>
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-sky-400 transition-all"
                style={{ width: `${Math.round(searchJob.progress * 100)}%` }}
              />
            </div>
            <span className="text-slate-400">{searchJob.message}</span>
          </div>
        )}
      </header>

      {showIntrospect && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <form
            onSubmit={handleIntrospectSubmit}
            className="w-full max-w-lg rounded-xl border border-[#233047] bg-[#111827] p-5 shadow-2xl"
          >
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                Introspect Model Graph (HF Meta-Tensor / Safetensors / Tensor Shapes)
              </h3>
              <button
                type="button"
                onClick={() => setShowIntrospect(false)}
                className="text-slate-400 hover:text-slate-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-300">HF Repo ID / Local Path</label>
                <input
                  type="text"
                  value={repoIdInput}
                  onChange={(e) => setRepoIdInput(e.target.value)}
                  placeholder="Qwen/Qwen3-30B-A3B"
                  className="w-full rounded-md border border-[#233047] bg-[#0b0f17] px-3 py-2 font-mono text-slate-100 focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1 block text-slate-300">
                  Optional Tensor Shapes JSON (discovers dimensions directly from tensor shapes)
                </label>
                <textarea
                  rows={5}
                  value={shapesJsonInput}
                  onChange={(e) => setShapesJsonInput(e.target.value)}
                  placeholder='{"model.embed_tokens.weight": [128256, 4096], "model.layers.0.mlp.gate_proj.weight": [14336, 4096], ...}'
                  className="w-full rounded-md border border-[#233047] bg-[#0b0f17] p-2.5 font-mono text-[11px] text-slate-100 focus:border-sky-500 focus:outline-none"
                />
              </div>

              {introspectError && (
                <div className="rounded border border-rose-500/40 bg-rose-950/40 p-2 text-rose-200">
                  {introspectError}
                </div>
              )}
            </div>

            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowIntrospect(false)}
                className="rounded-md border border-[#233047] px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={introspecting}
                className="flex items-center gap-1.5 rounded-md bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-60"
              >
                {introspecting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Introspect Graph
              </button>
            </div>
          </form>
        </div>
      )}
    </>
  );
};
