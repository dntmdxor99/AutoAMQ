"""Precision VRAM estimator for Dense, MoE, Mamba, and Hybrid text LLMs."""

from __future__ import annotations

import math

from autoamq_core.introspect.structure import infer_model_structure
from autoamq_core.ir.plan import ModelMetadata
from autoamq_core.ir.specs import QuantSpec
from autoamq_core.ir.vram import CacheMode, ServingConfig, VRAMBreakdown

_GIB: float = float(1024**3)
_KV_DTYPE_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
}
_SSM_DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
}


class VRAMEstimator:
    """Computes serving VRAM breakdowns using tensor-shape-discovered model dimensions."""

    def estimate(
        self,
        model: ModelMetadata,
        catalog: dict[str, QuantSpec],
        assignments: dict[str, str] | None = None,
        serving: ServingConfig | None = None,
    ) -> VRAMBreakdown:
        """Estimate GPU VRAM footprint in GiB for `model` under `assignments` and `serving`."""
        cfg = model.config_snapshot
        serving_cfg = serving or ServingConfig()
        assign_map = assignments or {}

        # 1. Weights + quantization metadata (plus non-quantized norm/bias tensors in BF16).
        total_weight_bytes = float(model.non_target_params) * 2.0
        total_meta_bytes = 0.0
        unique_target_param_sum = 0
        for target in model.targets:
            if target.extra.get("tied_to"):
                continue
            unique_target_param_sum += target.param_count
            spec_id = assign_map.get(target.name)
            if spec_id is None and target.co_assign_group_id is not None:
                spec_id = assign_map.get(target.co_assign_group_id)

            if (
                spec_id is None
                or spec_id == "skip"
                or (spec_id not in catalog and spec_id in ("bf16", "fp16"))
            ):
                w_bytes = target.param_count * 2.0
                m_bytes = 0.0
            elif spec_id in catalog:
                spec = catalog[spec_id]
                num_rows = (
                    math.prod(target.shape[:-1])
                    if len(target.shape) >= 2
                    else (target.shape[0] if target.shape else 1)
                )
                cols = int(target.shape[-1]) if target.shape else None
                w_bytes, m_bytes = spec.estimate_param_bytes(
                    target.param_count,
                    num_rows=max(1, num_rows),
                    cols=cols,
                )
            else:
                raise KeyError(
                    f"Assignment for target '{target.name}' references unknown QuantSpec '{spec_id}'."
                )

            total_weight_bytes += w_bytes
            total_meta_bytes += m_bytes

        weights_gb = total_weight_bytes / _GIB
        metadata_gb = total_meta_bytes / _GIB

        counted_params = unique_target_param_sum + model.non_target_params
        effective_total_params = counted_params if counted_params > 0 else model.total_params
        avg_bpw = (
            ((total_weight_bytes + total_meta_bytes) * 8.0 / effective_total_params)
            if effective_total_params > 0
            else 16.0
        )

        # 2. KV Cache & SSM State Cache directly from shape-discovered per-layer dimensions.
        struct = infer_model_structure(model.targets, cfg)
        kv_bytes_per_elem = _KV_DTYPE_BYTES[serving_cfg.kv_dtype]

        kv_cache_bytes = 0.0
        is_mla = False
        for kv_elems_per_tok, layer_is_mla in struct.attention_layer_kv_dims.values():
            is_mla = is_mla or layer_is_mla
            kv_cache_bytes += (
                kv_elems_per_tok
                * serving_cfg.context_length
                * serving_cfg.batch_size
                * kv_bytes_per_elem
            )

        state_b = _SSM_DTYPE_BYTES[serving_cfg.ssm_state_dtype]
        conv_b = _SSM_DTYPE_BYTES[serving_cfg.ssm_conv_dtype]
        ssm_state_bytes_total = 0.0
        for d_inner, d_state, d_conv in struct.ssm_layer_dims.values():
            ssm_state_bytes_total += serving_cfg.batch_size * (
                d_inner * d_state * state_b + d_inner * max(0, d_conv - 1) * conv_b
            )

        kv_cache_gb = kv_cache_bytes / _GIB
        ssm_state_gb = ssm_state_bytes_total / _GIB

        has_attn = struct.num_attention_layers > 0
        has_ssm = struct.num_ssm_layers > 0
        if has_attn and has_ssm:
            cache_mode: CacheMode = "hybrid"
        elif has_ssm:
            cache_mode = "ssm"
        elif is_mla:
            cache_mode = "mla"
        else:
            cache_mode = "mha_gqa"

        # 3. Activation buffer + runtime overhead using discovered hidden/intermediate dims.
        max_inter = max(
            list(struct.intermediate_sizes.values())
            + list(struct.moe_intermediate_sizes.values())
            + [0]
        )
        effective_act_dim = max(struct.hidden_size, max_inter // 4)
        activation_bytes = (
            serving_cfg.batch_size * serving_cfg.context_length * effective_act_dim * 8.0
        )
        activation_gb = activation_bytes / _GIB

        subtotal_gb = weights_gb + metadata_gb + kv_cache_gb + ssm_state_gb + activation_gb
        fragmentation_margin_gb = 0.03 * subtotal_gb
        runtime_overhead_gb = serving_cfg.cuda_context_gb + fragmentation_margin_gb
        total_gb = subtotal_gb + runtime_overhead_gb

        effective_budget_gb = (
            serving_cfg.vram_budget_gb * serving_cfg.gpu_memory_utilization
            if serving_cfg.vram_budget_gb is not None
            else None
        )
        fits_budget = (
            (total_gb <= effective_budget_gb) if effective_budget_gb is not None else None
        )

        return VRAMBreakdown(
            weights_gb=weights_gb,
            metadata_gb=metadata_gb,
            kv_cache_gb=kv_cache_gb,
            ssm_state_gb=ssm_state_gb,
            activation_gb=activation_gb,
            runtime_overhead_gb=runtime_overhead_gb,
            total_gb=total_gb,
            effective_budget_gb=effective_budget_gb,
            fits_budget=fits_budget,
            avg_bpw=avg_bpw,
            cache_mode=cache_mode,
        )
