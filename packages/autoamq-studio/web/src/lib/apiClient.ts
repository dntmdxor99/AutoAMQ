import type {
  ExportResponse,
  HealthResponse,
  QuantPlan,
  RecipeSummary,
  SearchJobStatus,
  ServingConfig,
  VerifyExactResponse,
  VRAMBreakdown
} from "../types/quantPlan";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const apiClient = {
  async checkHealth(): Promise<HealthResponse | null> {
    try {
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 1800);
      const resp = await fetch("/api/health", { signal: controller.signal });
      window.clearTimeout(timeout);
      if (!resp.ok) return null;
      return (await resp.json()) as HealthResponse;
    } catch {
      return null;
    }
  },

  listRecipes(): Promise<RecipeSummary[]> {
    return requestJson<RecipeSummary[]>("/api/recipes");
  },

  getRecipe(recipeId: string): Promise<QuantPlan> {
    return requestJson<QuantPlan>(`/api/recipes/${encodeURIComponent(recipeId)}`);
  },

  introspectModel(payload: {
    repo_id?: string;
    tensor_shapes?: Record<string, number[]>;
    config?: Record<string, unknown>;
    serving: ServingConfig;
  }): Promise<{ plan: QuantPlan; vram: VRAMBreakdown }> {
    return requestJson<{ plan: QuantPlan; vram: VRAMBreakdown }>("/api/introspect", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },

  estimateVram(payload: {
    plan: QuantPlan;
    serving: ServingConfig;
    solution_id?: string | null;
    assignments_override?: Record<string, string>;
  }): Promise<VRAMBreakdown> {
    return requestJson<VRAMBreakdown>("/api/vram/estimate", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },

  startSearch(payload: {
    plan: QuantPlan;
    serving: ServingConfig;
    model_path?: string;
    generations?: number;
    population_size?: number;
    vram_budget_gb?: number | null;
    use_synthetic?: boolean;
  }): Promise<SearchJobStatus> {
    return requestJson<SearchJobStatus>("/api/search/start", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },

  reoptimize(payload: {
    plan: QuantPlan;
    serving: ServingConfig;
    solution_id?: string | null;
    model_path?: string;
    generations?: number;
    population_size?: number;
    vram_budget_gb?: number | null;
    use_synthetic?: boolean;
  }): Promise<SearchJobStatus> {
    return requestJson<SearchJobStatus>("/api/search/reoptimize", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },

  getSearchStatus(jobId: string): Promise<SearchJobStatus> {
    return requestJson<SearchJobStatus>(`/api/search/status/${encodeURIComponent(jobId)}`);
  },

  connectSearchWs(
    jobId: string,
    onEvent: (event: Record<string, unknown>) => void,
    onClose?: () => void
  ): WebSocket {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/api/search/ws/${jobId}`);
    ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(String(msg.data)) as Record<string, unknown>;
        onEvent(parsed);
      } catch {
        // ignore malformed frames
      }
    };
    ws.onclose = () => onClose?.();
    return ws;
  },

  verifyExact(payload: {
    plan: QuantPlan;
    solution_id?: string | null;
    assignments_override?: Record<string, string>;
    model_path?: string;
    use_synthetic?: boolean;
  }): Promise<VerifyExactResponse> {
    return requestJson<VerifyExactResponse>("/api/verify/exact", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },

  exportCompressedTensors(payload: {
    plan: QuantPlan;
    solution_id?: string | null;
    assignments_override?: Record<string, string>;
    model_path?: string;
    output_dir?: string;
    include_yaml?: boolean;
    overwrite?: boolean;
  }): Promise<ExportResponse> {
    return requestJson<ExportResponse>("/api/export/compressed-tensors", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  }
};
