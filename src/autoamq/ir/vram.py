"""Serving configuration and precision VRAM breakdown schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

KVDType = Literal["fp16", "bf16", "fp8", "int8"]
SSMDType = Literal["fp32", "bf16", "fp16"]
CacheMode = Literal["mha_gqa", "mla", "ssm", "hybrid"]


class ServingConfig(BaseModel):
    """Target inference serving parameters used for precision VRAM estimation."""

    context_length: int = Field(default=4096, ge=1)
    batch_size: int = Field(default=1, ge=1)
    kv_dtype: KVDType = "bf16"
    ssm_state_dtype: SSMDType = "fp32"
    ssm_conv_dtype: SSMDType = "bf16"
    max_num_batched_tokens: int = Field(default=2048, ge=1)
    tensor_parallel_size: int = Field(default=1, ge=1)
    gpu_memory_utilization: float = Field(default=0.90, gt=0.0, le=1.0)
    cuda_context_gb: float = Field(default=0.8, ge=0.0)
    vram_budget_gb: float | None = Field(default=None, gt=0.0)


class VRAMBreakdown(BaseModel):
    """Detailed per-GPU memory footprint breakdown in gigabytes (GiB, 1024^3 bytes)."""

    weights_gb: float
    metadata_gb: float
    kv_cache_gb: float
    ssm_state_gb: float
    activation_gb: float
    runtime_overhead_gb: float
    total_gb: float
    effective_budget_gb: float | None = None
    fits_budget: bool | None = None
    avg_bpw: float
    cache_mode: CacheMode
    tensor_parallel_size: int = 1
