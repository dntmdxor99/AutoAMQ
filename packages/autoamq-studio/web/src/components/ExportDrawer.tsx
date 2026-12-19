import React, { useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Loader2,
  Package,
  Upload,
  XCircle
} from "lucide-react";
import type { QuantPlan } from "../types/quantPlan";
import {
  buildCompressedTensorsConfig,
  exportLlmCompressorYaml,
  validateVllmCompatibility
} from "../lib/compressedTensorsExport";
import { apiClient } from "../lib/apiClient";

interface ExportDrawerProps {
  plan: QuantPlan;
  assignments: Record<string, string>;
  activeSolutionId: string | null;
  isOpen: boolean;
  onToggleOpen: () => void;
  onImportPlan: (plan: QuantPlan) => void;
  isLiveMode: boolean;
}

export const ExportDrawer: React.FC<ExportDrawerProps> = ({
  plan,
  assignments,
  activeSolutionId,
  isOpen,
  onToggleOpen,
  onImportPlan,
  isLiveMode
}) => {
  const [tab, setTab] = useState<"config" | "yaml">("config");
  const [copied, setCopied] = useState(false);
  const [packModelPath, setPackModelPath] = useState("");
  const [packOutputDir, setPackOutputDir] = useState("");
  const [packing, setPacking] = useState(false);
  const [overwriteOutput, setOverwriteOutput] = useState(false);
  const [packMessage, setPackMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const issues = useMemo(
    () => validateVllmCompatibility(plan, assignments),
    [plan, assignments]
  );
  const hasErrors = issues.some((i) => i.severity === "error");

  const configJsonText = useMemo(
    () => JSON.stringify(buildCompressedTensorsConfig(plan, assignments), null, 2),
    [plan, assignments]
  );
  const yamlText = useMemo(
    () => exportLlmCompressorYaml(plan, assignments),
    [plan, assignments]
  );

  const handleDownloadRecipe = () => {
    const outPlan: QuantPlan = {
      ...plan,
      active_solution_id: activeSolutionId ?? plan.active_solution_id
    };
    const blob = new Blob([JSON.stringify(outPlan, null, 2) + "\n"], {
      type: "application/json"
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${plan.recipe_id.split("/").pop() ?? "recipe"}.amq.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleUploadRecipe = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as QuantPlan;
      if (parsed.schema_version === "1.0" && parsed.model?.targets) {
        onImportPlan(parsed);
      }
    } catch {
      // ignore invalid JSON upload
    } finally {
      e.target.value = "";
    }
  };

  const handleCopy = async () => {
    const content = tab === "config" ? configJsonText : yamlText;
    await navigator.clipboard.writeText(content);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  const handlePackCheckpoint = async () => {
    if (!packModelPath.trim() || !packOutputDir.trim()) return;
    setPacking(true);
    setPackMessage(null);
    try {
      const resp = await apiClient.exportCompressedTensors({
        plan,
        solution_id: activeSolutionId,
        assignments_override: assignments,
        model_path: packModelPath.trim(),
        output_dir: packOutputDir.trim(),
        include_yaml: true,
        overwrite: overwriteOutput
      });
      setPackMessage(
        resp.packed_output_dir
          ? `Packed vLLM checkpoint to ${resp.packed_output_dir}`
          : "Export validated."
      );
    } catch (err) {
      setPackMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setPacking(false);
    }
  };

  return (
    <section className="border-t border-[#233047] bg-[#111827]">
      {/* Compact Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onToggleOpen}
            className="flex items-center gap-1.5 font-medium text-slate-200 hover:text-sky-300"
          >
            {isOpen ? (
              <ChevronDown className="h-4 w-4" />
            ) : (
              <ChevronUp className="h-4 w-4" />
            )}
            <span>Export &amp; vLLM Validation</span>
          </button>

          {hasErrors ? (
            <span className="flex items-center gap-1 rounded bg-rose-950/60 px-2 py-0.5 font-mono text-[11px] text-rose-300 border border-rose-500/40">
              <XCircle className="h-3.5 w-3.5" />
              {issues.filter((i) => i.severity === "error").length} vLLM Error(s)
            </span>
          ) : issues.length > 0 ? (
            <span className="flex items-center gap-1 rounded bg-amber-950/60 px-2 py-0.5 font-mono text-[11px] text-amber-200 border border-amber-500/40">
              <AlertTriangle className="h-3.5 w-3.5" />
              Fused Groups OK · {issues.length} Warning(s)
            </span>
          ) : (
            <span className="flex items-center gap-1 rounded bg-emerald-950/60 px-2 py-0.5 font-mono text-[11px] text-emerald-300 border border-emerald-500/40">
              <CheckCircle2 className="h-3.5 w-3.5" />
              vLLM Fused Group OK
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,.amq.json"
            onChange={handleUploadRecipe}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1 rounded border border-[#233047] bg-[#0b0f17] px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-500/50"
          >
            <Upload className="h-3.5 w-3.5" />
            Import .amq.json
          </button>
          <button
            type="button"
            onClick={handleDownloadRecipe}
            className="flex items-center gap-1 rounded border border-[#233047] bg-[#0b0f17] px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-500/50"
          >
            <Download className="h-3.5 w-3.5" />
            Download .amq.json
          </button>
        </div>
      </div>

      {/* Expanded Drawer */}
      {isOpen && (
        <div className="grid grid-cols-1 gap-4 border-t border-[#233047] bg-[#0b0f17] p-4 lg:grid-cols-3">
          {/* Left: Validation Issues + Live Pack */}
          <div className="space-y-3 text-xs">
            <div className="font-semibold text-slate-200">
              vLLM compressed-tensors Compatibility
            </div>
            {issues.length === 0 ? (
              <div className="rounded border border-emerald-500/30 bg-emerald-950/30 p-2.5 text-emerald-200">
                All CoAssignmentGroups (QKV, Gate/Up, MoE) and skip constraints are aligned and
                ready for vLLM serving.
              </div>
            ) : (
              <div className="max-h-40 space-y-1.5 overflow-auto">
                {issues.map((issue, idx) => (
                  <div
                    key={`${issue.code}-${idx}`}
                    className={`rounded border p-2 text-[11px] ${
                      issue.severity === "error"
                        ? "border-rose-500/40 bg-rose-950/40 text-rose-200"
                        : "border-amber-500/40 bg-amber-950/40 text-amber-200"
                    }`}
                  >
                    <div className="font-mono font-semibold">{issue.code}</div>
                    <div>{issue.message}</div>
                  </div>
                ))}
              </div>
            )}

            {isLiveMode && (
              <div className="space-y-2 rounded-lg border border-[#233047] bg-[#111827] p-3">
                <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                  <Package className="h-3.5 w-3.5 text-sky-400" />
                  Live Mode: Pack vLLM Checkpoint
                </div>
                <input
                  type="text"
                  placeholder="Source model path or HF repo"
                  value={packModelPath}
                  onChange={(e) => setPackModelPath(e.target.value)}
                  className="w-full rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
                />
                <input
                  type="text"
                  placeholder="Output checkpoint directory"
                  value={packOutputDir}
                  onChange={(e) => setPackOutputDir(e.target.value)}
                  className="w-full rounded border border-[#233047] bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
                />
                <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                  <input
                    type="checkbox"
                    checked={overwriteOutput}
                    onChange={(e) => setOverwriteOutput(e.target.checked)}
                    className="rounded border-[#233047] bg-[#0b0f17]"
                  />
                  Overwrite existing output directory
                </label>
                <button
                  type="button"
                  disabled={packing || hasErrors || !packModelPath || !packOutputDir}
                  onClick={handlePackCheckpoint}
                  className="flex w-full items-center justify-center gap-1.5 rounded bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:bg-slate-800 disabled:text-slate-500"
                >
                  {packing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Pack Compressed-Tensors Checkpoint
                </button>
                {packMessage && (
                  <div className="font-mono text-[10px] text-sky-300">{packMessage}</div>
                )}
              </div>
            )}
          </div>

          {/* Right: Config / YAML Preview */}
          <div className="flex flex-col lg:col-span-2">
            <div className="mb-2 flex items-center justify-between">
              <div className="inline-flex rounded border border-[#233047] bg-[#111827] p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setTab("config")}
                  className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                    tab === "config"
                      ? "bg-sky-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  config.json (compressed-tensors)
                </button>
                <button
                  type="button"
                  onClick={() => setTab("yaml")}
                  className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                    tab === "yaml"
                      ? "bg-sky-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  llm-compressor recipe.yaml
                </button>
              </div>

              <button
                type="button"
                onClick={handleCopy}
                className="flex items-center gap-1 rounded border border-[#233047] bg-[#111827] px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-500/50"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copied ? "Copied" : "Copy"}
              </button>
            </div>

            <pre className="max-h-60 flex-1 overflow-auto rounded-lg border border-[#233047] bg-[#111827] p-3 font-mono text-[11px] text-slate-200">
              {tab === "config" ? configJsonText : yamlText}
            </pre>
          </div>
        </div>
      )}
    </section>
  );
};
