export type WeightDType = "int" | "fp" | "bf16" | "fp16";
export type ScaleDType = "fp16" | "bf16" | "fp8_e4m3" | "e8m0" | "fp32";
export type ActDType = "none" | "int" | "fp";
export type ActGranularity = "per_tensor" | "per_token" | "per_group";
export type ClipMethod = "minmax" | "mse_grid";

export type ArchFamily = "dense" | "moe" | "mamba" | "hybrid";
export type TargetRole =
  | "attention"
  | "mlp"
  | "moe_router"
  | "moe_expert"
  | "ssm"
  | "embed"
  | "lm_head"
  | "other";
export type ModuleType = "Linear" | "FusedExpert" | "Conv1d" | "Param" | "Embedding";
export type ConstraintMode = "free" | "lock" | "range" | "skip";

export type KVDType = "fp16" | "bf16" | "fp8" | "int8";
export type SSMDType = "fp32" | "bf16" | "fp16";
export type CacheMode = "mha_gqa" | "mla" | "ssm" | "hybrid";

export interface QuantSpec {
  id: string;
  weight_dtype: WeightDType;
  weight_bits: number;
  weight_group_size: number | null;
  weight_symmetric: boolean;
  scale_dtype: ScaleDType | null;
  act_dtype: ActDType;
  act_bits: number;
  act_granularity: ActGranularity;
  act_group_size: number | null;
  clip_method: ClipMethod;
}

export interface QuantTarget {
  name: string;
  layer_idx: number | null;
  block_id: string | null;
  role: TargetRole;
  module_type: ModuleType;
  shape: number[];
  param_count: number;
  co_assign_group_id: string | null;
  extra?: Record<string, unknown>;
}

export interface ConstraintRule {
  mode: ConstraintMode;
  spec_id?: string | null;
  allowed_specs?: string[] | null;
  reason?: string | null;
}

export interface ModelMetadata {
  repo_id: string;
  revision: string;
  arch_family: ArchFamily;
  model_type: string;
  config_snapshot: Record<string, unknown>;
  total_params: number;
  non_target_params?: number;
  fingerprint?: string | null;
  targets: QuantTarget[];
  co_assign_groups: Record<string, string[]>;
}

export interface ParetoPoint {
  id: string;
  avg_bpw: number;
  weight_gb: number;
  total_vram_gb?: number | null;
  pred_jsd: number;
  exact_jsd?: number | null;
  exact_ppl?: number | null;
  assignments: Record<string, string>;
}

export interface SurrogatePredictorData {
  type: "rbf_v1";
  spec_order: string[];
  group_order: string[];
  centers: number[][];
  weights: number[];
  bias: number;
  linear_weights: number[];
  kernel: "thin_plate_spline";
}

export interface Provenance {
  autoamq_version: string;
  calibration_dataset?: string | null;
  created_at: string;
  notes?: string | null;
}

export interface QuantPlan {
  schema_version: "1.0";
  recipe_id: string;
  model: ModelMetadata;
  quant_catalog: Record<string, QuantSpec>;
  constraints: Record<string, ConstraintRule>;
  sensitivity: Record<string, number>;
  pareto_frontier: ParetoPoint[];
  active_solution_id: string | null;
  surrogate_predictor: SurrogatePredictorData | null;
  provenance: Provenance;
}

export interface ServingConfig {
  context_length: number;
  batch_size: number;
  kv_dtype: KVDType;
  ssm_state_dtype: SSMDType;
  ssm_conv_dtype: SSMDType;
  gpu_memory_utilization: number;
  cuda_context_gb: number;
  vram_budget_gb: number | null;
}

export interface VRAMBreakdown {
  weights_gb: number;
  metadata_gb: number;
  kv_cache_gb: number;
  ssm_state_gb: number;
  activation_gb: number;
  runtime_overhead_gb: number;
  total_gb: number;
  effective_budget_gb: number | null;
  fits_budget: boolean | null;
  avg_bpw: number;
  cache_mode: CacheMode;
}

export interface ValidationIssue {
  severity: string;
  code: string;
  message: string;
  target?: string | null;
}

export interface ExportResponse {
  valid: boolean;
  issues: ValidationIssue[];
  quantization_config: Record<string, unknown>;
  llm_compressor_yaml?: string | null;
  packed_output_dir?: string | null;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  torch_available: boolean;
  live_gpu: boolean;
  cuda_device_name?: string | null;
}

export interface RecipeSummary {
  id: string;
  recipe_id: string;
  filename: string;
  repo_id: string;
  arch_family: ArchFamily;
  model_type: string;
  total_params: number;
  num_targets: number;
  num_pareto_points: number;
  active_solution_id: string | null;
}

export interface SearchJobStatus {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed";
  mode: "search" | "reoptimize";
  generation: number;
  total_generations: number;
  progress: number;
  message?: string | null;
  error?: string | null;
  events: Array<Record<string, unknown>>;
  plan?: QuantPlan | null;
}

export interface VerifyExactResponse {
  status: "verified" | "unavailable" | "failed";
  exact_jsd?: number | null;
  exact_ppl?: number | null;
  pred_jsd?: number | null;
  message: string;
}
