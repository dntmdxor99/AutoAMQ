import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { GitBranch, Grid3X3 } from "lucide-react";
import type {
  ConstraintRule,
  ParetoPoint,
  QuantPlan,
  RecipeSummary,
  SearchJobStatus,
  ServingConfig,
  VerifyExactResponse,
  VRAMBreakdown
} from "./types/quantPlan";
import { BUNDLED_RECIPES, BUNDLED_RECIPE_SUMMARIES } from "./data/bundledRecipes";
import { apiClient } from "./lib/apiClient";
import { predictJSD } from "./lib/rbfPredictor";
import { estimateVRAM } from "./lib/vramEstimator";
import { TopBar } from "./components/TopBar";
import { MatrixHeatmap } from "./components/MatrixHeatmap";
import { ExpandableBlockGraph } from "./components/ExpandableBlockGraph";
import { ParetoExplorer } from "./components/ParetoExplorer";
import { VRAMBreakdownBar } from "./components/VRAMBreakdownBar";
import { LayerInspector } from "./components/LayerInspector";
import { ExportDrawer } from "./components/ExportDrawer";

const DEFAULT_RECIPE_ID = "demo-moe-4l-mixed";

const DEFAULT_SERVING: ServingConfig = {
  context_length: 16384,
  batch_size: 1,
  kv_dtype: "bf16",
  ssm_state_dtype: "fp32",
  ssm_conv_dtype: "bf16",
  gpu_memory_utilization: 0.9,
  cuda_context_gb: 0.8,
  vram_budget_gb: 24.0
};

function defaultBudgetForPlan(plan: QuantPlan): number {
  if (plan.model.arch_family === "moe") return 24.0;
  return 16.0;
}

function getBaselineAssignments(plan: QuantPlan, solutionId: string | null): Record<string, string> {
  const sol =
    plan.pareto_frontier.find((p) => p.id === (solutionId ?? plan.active_solution_id)) ??
    plan.pareto_frontier[0];
  return sol ? { ...sol.assignments } : {};
}

export const App: React.FC = () => {
  const [serverAvailable, setServerAvailable] = useState(false);
  const [liveModeOverride, setLiveModeOverride] = useState<boolean | null>(null);
  const [gpuName, setGpuName] = useState<string | null>(null);

  const [recipes, setRecipes] = useState<RecipeSummary[]>(BUNDLED_RECIPE_SUMMARIES);
  const [customPlans, setCustomPlans] = useState<Record<string, QuantPlan>>({});
  const [selectedRecipeId, setSelectedRecipeId] = useState<string>(DEFAULT_RECIPE_ID);

  const [activePlan, setActivePlan] = useState<QuantPlan>(BUNDLED_RECIPES[DEFAULT_RECIPE_ID]);
  const [activeSolutionId, setActiveSolutionId] = useState<string | null>(
    BUNDLED_RECIPES[DEFAULT_RECIPE_ID].active_solution_id
  );
  const [assignments, setAssignments] = useState<Record<string, string>>(() =>
    getBaselineAssignments(
      BUNDLED_RECIPES[DEFAULT_RECIPE_ID],
      BUNDLED_RECIPES[DEFAULT_RECIPE_ID].active_solution_id
    )
  );
  const [hasCustomEdits, setHasCustomEdits] = useState(false);

  const [serving, setServing] = useState<ServingConfig>({
    ...DEFAULT_SERVING,
    vram_budget_gb: defaultBudgetForPlan(BUNDLED_RECIPES[DEFAULT_RECIPE_ID])
  });

  const [viewTab, setViewTab] = useState<"heatmap" | "graph">("heatmap");
  const [selectedGroupIds, setSelectedGroupIds] = useState<string[]>(["L00_qkv"]);
  const [exportOpen, setExportOpen] = useState(false);

  const [serverVram, setServerVram] = useState<VRAMBreakdown | null>(null);
  const [searchJob, setSearchJob] = useState<SearchJobStatus | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<VerifyExactResponse | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  const isLiveMode = liveModeOverride ?? serverAvailable;

  // Probe backend health on mount
  useEffect(() => {
    let cancelled = false;
    apiClient.checkHealth().then(async (health) => {
      if (cancelled || !health) return;
      setServerAvailable(true);
      setGpuName(health.cuda_device_name ?? null);
      try {
        const list = await apiClient.listRecipes();
        if (!cancelled && list.length > 0) {
          setRecipes(list);
        }
      } catch {
        // fallback to bundled recipes
      }
    });
    return () => {
      cancelled = true;
      wsRef.current?.close();
    };
  }, []);

  const loadPlanIntoStudio = useCallback((plan: QuantPlan, recipeKey: string) => {
    setActivePlan(plan);
    setSelectedRecipeId(recipeKey);
    const solId = plan.active_solution_id ?? plan.pareto_frontier[0]?.id ?? null;
    setActiveSolutionId(solId);
    setAssignments(getBaselineAssignments(plan, solId));
    setHasCustomEdits(false);
    setVerifyResult(null);
    setBannerError(null);
    setServing((prev) => ({
      ...prev,
      vram_budget_gb: defaultBudgetForPlan(plan)
    }));
    const firstVar =
      plan.model.targets.find((t) => t.layer_idx === 0)?.co_assign_group_id ??
      plan.model.targets[0]?.co_assign_group_id ??
      plan.model.targets[0]?.name;
    setSelectedGroupIds(firstVar ? [firstVar] : []);
  }, []);

  const handleSelectRecipe = async (id: string) => {
    if (id in customPlans) {
      loadPlanIntoStudio(customPlans[id], id);
      return;
    }
    if (isLiveMode) {
      try {
        const remote = await apiClient.getRecipe(id);
        loadPlanIntoStudio(remote, id);
        return;
      } catch {
        // fall through to bundled
      }
    }
    if (id in BUNDLED_RECIPES) {
      loadPlanIntoStudio(BUNDLED_RECIPES[id], id);
    }
  };

  // Client-side VRAM calculation (always instant); optionally synced with backend in Live mode
  const clientVram = useMemo(
    () => estimateVRAM(activePlan, serving, assignments),
    [activePlan, serving, assignments]
  );

  useEffect(() => {
    if (!isLiveMode) {
      setServerVram(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      apiClient
        .estimateVram({
          plan: activePlan,
          serving,
          solution_id: activeSolutionId,
          assignments_override: assignments
        })
        .then((res) => {
          if (!cancelled) setServerVram(res);
        })
        .catch(() => {
          if (!cancelled) setServerVram(null);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [isLiveMode, activePlan, serving, activeSolutionId, assignments]);

  const effectiveVram = isLiveMode && serverVram ? serverVram : clientVram;

  const baselineAssignments = useMemo(
    () => getBaselineAssignments(activePlan, activeSolutionId),
    [activePlan, activeSolutionId]
  );

  const editedJsd = useMemo(
    () => predictJSD(activePlan, assignments),
    [activePlan, assignments]
  );

  const handleSelectSolution = (pt: ParetoPoint) => {
    setActiveSolutionId(pt.id);
    setAssignments({ ...pt.assignments });
    setHasCustomEdits(false);
    setVerifyResult(null);
  };

  const handleAssignSpec = (groupIds: string[], specId: string) => {
    setAssignments((prev) => {
      const next = { ...prev };
      for (const gid of groupIds) {
        next[gid] = specId;
      }
      return next;
    });
    setHasCustomEdits(true);
    setVerifyResult(null);
  };

  const handleSetConstraint = (updates: Record<string, ConstraintRule | null>) => {
    setActivePlan((prev) => {
      const nextConstraints = { ...prev.constraints };
      for (const [gid, rule] of Object.entries(updates)) {
        if (rule === null) {
          delete nextConstraints[gid];
        } else {
          nextConstraints[gid] = rule;
        }
      }
      return { ...prev, constraints: nextConstraints };
    });
  };

  const handleIntrospect = async (payload: {
    repo_id?: string;
    tensor_shapes?: Record<string, number[]>;
  }) => {
    const res = await apiClient.introspectModel({ ...payload, serving });
    const key = res.plan.recipe_id.split("/").pop() || `introspect-${Date.now()}`;
    setCustomPlans((prev) => ({ ...prev, [key]: res.plan }));
    setRecipes((prev) => {
      if (prev.some((r) => r.id === key)) return prev;
      return [
        {
          id: key,
          recipe_id: res.plan.recipe_id,
          filename: `${key}.amq.json`,
          repo_id: res.plan.model.repo_id,
          arch_family: res.plan.model.arch_family,
          model_type: res.plan.model.model_type,
          total_params: res.plan.model.total_params,
          num_targets: res.plan.model.targets.length,
          num_pareto_points: res.plan.pareto_frontier.length,
          active_solution_id: res.plan.active_solution_id
        },
        ...prev
      ];
    });
    loadPlanIntoStudio(res.plan, key);
  };

  const subscribeToJob = (initial: SearchJobStatus) => {
    setSearchJob(initial);
    wsRef.current?.close();
    const ws = apiClient.connectSearchWs(
      initial.job_id,
      (evt) => {
        const status = evt.status as SearchJobStatus["status"] | undefined;
        const gen = typeof evt.generation === "number" ? evt.generation : undefined;
        const totalGen =
          typeof evt.total_generations === "number"
            ? evt.total_generations
            : initial.total_generations;
        const msg = typeof evt.message === "string" ? evt.message : undefined;
        const plan = evt.plan as QuantPlan | undefined;
        setSearchJob((prev) => {
          if (!prev) return prev;
          const nextGen = gen ?? prev.generation;
          return {
            ...prev,
            status: status ?? prev.status,
            generation: nextGen,
            total_generations: totalGen,
            progress: totalGen > 0 ? Math.min(1, nextGen / totalGen) : prev.progress,
            message: msg ?? prev.message,
            error: typeof evt.error === "string" ? evt.error : prev.error,
            plan: plan ?? prev.plan
          };
        });
        if (plan) {
          loadPlanIntoStudio(plan, selectedRecipeId);
        }
      },
      () => {
        // Check final status once WS closes
        apiClient
          .getSearchStatus(initial.job_id)
          .then((finalStatus) => {
            setSearchJob(finalStatus);
            if (finalStatus.status === "completed" && finalStatus.plan) {
              loadPlanIntoStudio(finalStatus.plan, selectedRecipeId);
            } else if (finalStatus.status === "failed" && finalStatus.error) {
              setBannerError(finalStatus.error);
            }
          })
          .catch(() => {});
      }
    );
    wsRef.current = ws;
  };

  const handleRunSearch = async (modelPath?: string, useSynthetic?: boolean) => {
    setBannerError(null);
    try {
      const job = await apiClient.startSearch({
        plan: activePlan,
        serving,
        model_path: modelPath,
        use_synthetic: useSynthetic,
        vram_budget_gb: serving.vram_budget_gb
      });
      subscribeToJob(job);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleReoptimize = async (modelPath?: string, useSynthetic?: boolean) => {
    setBannerError(null);
    try {
      const job = await apiClient.reoptimize({
        plan: activePlan,
        serving,
        solution_id: activeSolutionId,
        model_path: modelPath,
        use_synthetic: useSynthetic,
        vram_budget_gb: serving.vram_budget_gb
      });
      subscribeToJob(job);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const exportSolutionId = hasCustomEdits ? "p_custom" : activeSolutionId;

  const exportablePlan = useMemo<QuantPlan>(() => {
    if (!hasCustomEdits) {
      return activeSolutionId
        ? { ...activePlan, active_solution_id: activeSolutionId }
        : activePlan;
    }
    const customPoint: ParetoPoint = {
      id: "p_custom",
      avg_bpw: effectiveVram.avg_bpw,
      weight_gb: Number((effectiveVram.weights_gb + effectiveVram.metadata_gb).toFixed(4)),
      total_vram_gb: effectiveVram.total_gb,
      pred_jsd: Number((editedJsd ?? 0).toFixed(8)),
      exact_jsd: verifyResult?.exact_jsd ?? null,
      exact_ppl: verifyResult?.exact_ppl ?? null,
      assignments: { ...assignments }
    };
    const filteredFrontier = activePlan.pareto_frontier.filter((pt) => pt.id !== "p_custom");
    return {
      ...activePlan,
      pareto_frontier: [...filteredFrontier, customPoint],
      active_solution_id: "p_custom"
    };
  }, [
    activePlan,
    activeSolutionId,
    assignments,
    editedJsd,
    effectiveVram,
    hasCustomEdits,
    verifyResult
  ]);

  const handleVerifyExact = async (modelPath?: string) => {
    setVerifying(true);
    setBannerError(null);
    try {
      const res = await apiClient.verifyExact({
        plan: activePlan,
        solution_id: activeSolutionId,
        assignments_override: assignments,
        model_path: modelPath,
        use_synthetic: !modelPath
      });
      setVerifyResult(res);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    } finally {
      setVerifying(false);
    }
  };

  const handleImportPlan = (imported: QuantPlan) => {
    const key = imported.recipe_id.split("/").pop() || `imported-${Date.now()}`;
    setCustomPlans((prev) => ({ ...prev, [key]: imported }));
    setRecipes((prev) => [
      {
        id: key,
        recipe_id: imported.recipe_id,
        filename: `${key}.amq.json`,
        repo_id: imported.model.repo_id,
        arch_family: imported.model.arch_family,
        model_type: imported.model.model_type,
        total_params: imported.model.total_params,
        num_targets: imported.model.targets.length,
        num_pareto_points: imported.pareto_frontier.length,
        active_solution_id: imported.active_solution_id
      },
      ...prev.filter((r) => r.id !== key)
    ]);
    loadPlanIntoStudio(imported, key);
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#0b0f17] text-slate-100">
      <TopBar
        recipes={recipes}
        activePlan={activePlan}
        selectedRecipeId={selectedRecipeId}
        onSelectRecipe={handleSelectRecipe}
        serving={serving}
        onChangeServing={setServing}
        isLiveMode={isLiveMode}
        serverAvailable={serverAvailable}
        gpuName={gpuName}
        onToggleMode={() =>
          setLiveModeOverride((prev) => {
            if (!serverAvailable) return false;
            return !(prev ?? serverAvailable);
          })
        }
        onIntrospect={handleIntrospect}
        onRunSearch={handleRunSearch}
        onReoptimize={handleReoptimize}
        onVerifyExact={handleVerifyExact}
        onToggleExport={() => setExportOpen((v) => !v)}
        searchJob={searchJob}
        verifying={verifying}
      />

      {bannerError && (
        <div className="flex items-center justify-between border-b border-rose-500/40 bg-rose-950/60 px-4 py-1.5 text-xs text-rose-200">
          <span>{bannerError}</span>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="font-mono text-[11px] underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main 3-Pane Workspace */}
      <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
        {/* Left/Center: Model Visualizer & Editor */}
        <section className="flex min-h-0 flex-1 flex-col border-b border-[#233047] bg-[#111827] lg:border-b-0 lg:border-r">
          <div className="flex items-center justify-between border-b border-[#233047] px-3 py-2">
            <div className="inline-flex rounded-md border border-[#233047] bg-[#0b0f17] p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setViewTab("heatmap")}
                className={`flex items-center gap-1.5 rounded px-3 py-1 font-medium transition ${
                  viewTab === "heatmap"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Grid3X3 className="h-3.5 w-3.5" />
                Matrix Heatmap
              </button>
              <button
                type="button"
                onClick={() => setViewTab("graph")}
                className={`flex items-center gap-1.5 rounded px-3 py-1 font-medium transition ${
                  viewTab === "graph"
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <GitBranch className="h-3.5 w-3.5" />
                Expandable Block Graph
              </button>
            </div>

            <div className="font-mono text-[11px] text-slate-400">
              {activePlan.model.targets.length} targets ·{" "}
              {Object.keys(activePlan.model.co_assign_groups).length} fused groups
            </div>
          </div>

          <div className="min-h-0 flex-1">
            {viewTab === "heatmap" ? (
              <MatrixHeatmap
                plan={activePlan}
                assignments={assignments}
                selectedGroupIds={selectedGroupIds}
                onSelectGroupIds={setSelectedGroupIds}
              />
            ) : (
              <ExpandableBlockGraph
                plan={activePlan}
                assignments={assignments}
                selectedGroupIds={selectedGroupIds}
                onSelectGroupIds={setSelectedGroupIds}
              />
            )}
          </div>
        </section>

        {/* Right Sidebar: Pareto + VRAM + Inspector */}
        <aside className="flex w-full shrink-0 flex-col overflow-auto lg:w-[410px]">
          <ParetoExplorer
            plan={activePlan}
            serving={serving}
            activeSolutionId={activeSolutionId}
            editedWeightGb={effectiveVram.weights_gb + effectiveVram.metadata_gb}
            editedTotalGb={effectiveVram.total_gb}
            editedJsd={editedJsd}
            hasCustomEdits={hasCustomEdits}
            onSelectSolution={handleSelectSolution}
          />
          <VRAMBreakdownBar vram={effectiveVram} />
          <LayerInspector
            plan={activePlan}
            serving={serving}
            assignments={assignments}
            baselineAssignments={baselineAssignments}
            selectedGroupIds={selectedGroupIds}
            onAssignSpec={handleAssignSpec}
            onSetConstraint={handleSetConstraint}
            lastVerifyResult={verifyResult}
          />
        </aside>
      </main>

      <ExportDrawer
        plan={exportablePlan}
        assignments={assignments}
        activeSolutionId={exportSolutionId}
        isOpen={exportOpen}
        onToggleOpen={() => setExportOpen((v) => !v)}
        onImportPlan={handleImportPlan}
        isLiveMode={isLiveMode}
      />
    </div>
  );
};

export default App;
