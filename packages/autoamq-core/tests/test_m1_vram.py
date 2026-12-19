"""Unit tests for Milestone 1 Precision VRAM Estimator (model-shape derived)."""

from __future__ import annotations

from typing import Any

import pytest

from autoamq_core.introspect import ModelGraphIntrospector
from autoamq_core.ir import ServingConfig, get_preset_specs
from autoamq_core.vram import VRAMEstimator


def test_vram_dense_weights_bpw_and_budget(tiny_dense_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_dense_model, repo_id="test/dense")
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    estimator = VRAMEstimator()

    bf16_bd = estimator.estimate(meta, catalog, assignments=None)
    assert bf16_bd.cache_mode == "mha_gqa"
    assert bf16_bd.ssm_state_gb == 0.0
    assert bf16_bd.kv_cache_gb > 0.0
    assert pytest.approx(bf16_bd.avg_bpw, rel=1e-6) == 16.0

    assignments = {var_id: "w4a16_int_g128" for var_id in meta.co_assign_groups}
    quant_bd = estimator.estimate(
        meta,
        catalog,
        assignments=assignments,
        serving=ServingConfig(context_length=4096, batch_size=1, vram_budget_gb=2.0),
    )
    assert quant_bd.weights_gb < bf16_bd.weights_gb
    assert quant_bd.metadata_gb > 0.0
    assert quant_bd.avg_bpw < 16.0
    assert quant_bd.effective_budget_gb == pytest.approx(1.8)
    assert quant_bd.fits_budget == (quant_bd.total_gb <= 1.8)


def test_vram_moe_counts_all_experts(tiny_moe_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_moe_model, repo_id="test/moe")
    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    estimator = VRAMEstimator()

    bd = estimator.estimate(meta, catalog)
    expected_bf16_gb = (meta.total_params * 2.0) / (1024**3)
    assert bd.weights_gb == pytest.approx(expected_bf16_gb, rel=1e-6)


def test_vram_mla_discovered_from_shapes(
    tiny_mla_model: Any,
    deepseek_mla_config: dict[str, Any],
) -> None:
    # Zero config passed to introspect_from_module; MLA dimensions discovered from kv_a_proj_with_mqa!
    meta = ModelGraphIntrospector().introspect_from_module(tiny_mla_model, repo_id="test/ds-mla")
    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    estimator = VRAMEstimator()

    serving = ServingConfig(context_length=1024, batch_size=2, kv_dtype="bf16")
    bd = estimator.estimate(meta, catalog, serving=serving)
    assert bd.cache_mode == "mla"

    expected_kv_bytes = (
        deepseek_mla_config["num_hidden_layers"]
        * (deepseek_mla_config["kv_lora_rank"] + deepseek_mla_config["qk_rope_head_dim"])
        * 1024
        * 2
        * 2.0
    )
    assert bd.kv_cache_gb == pytest.approx(expected_kv_bytes / (1024**3), rel=1e-6)


def test_vram_mamba_ssm_cache_context_invariance(tiny_mamba_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_mamba_model, repo_id="test/mamba")
    catalog = get_preset_specs(["w8a8_fp8", "bf16"])
    estimator = VRAMEstimator()

    bd_short = estimator.estimate(
        meta, catalog, serving=ServingConfig(context_length=512, batch_size=1)
    )
    bd_long = estimator.estimate(
        meta, catalog, serving=ServingConfig(context_length=8192, batch_size=1)
    )
    bd_batch4 = estimator.estimate(
        meta, catalog, serving=ServingConfig(context_length=512, batch_size=4)
    )

    assert bd_short.cache_mode == "ssm"
    assert bd_short.kv_cache_gb == 0.0
    assert bd_short.ssm_state_gb > 0.0
    assert bd_long.ssm_state_gb == pytest.approx(bd_short.ssm_state_gb, rel=1e-9)
    assert bd_batch4.ssm_state_gb == pytest.approx(4.0 * bd_short.ssm_state_gb, rel=1e-9)
    assert bd_long.activation_gb > bd_short.activation_gb


def test_vram_hybrid_cache_mode(tiny_hybrid_model: Any) -> None:
    meta = ModelGraphIntrospector().introspect_from_module(tiny_hybrid_model, repo_id="test/hybrid")
    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    estimator = VRAMEstimator()

    bd = estimator.estimate(
        meta, catalog, serving=ServingConfig(context_length=2048, batch_size=2)
    )
    assert bd.cache_mode == "hybrid"
    assert bd.kv_cache_gb > 0.0
    assert bd.ssm_state_gb > 0.0


def test_vram_tied_weights_bpw_and_per_row_group_counting(tiny_dense_config: dict[str, Any]) -> None:
    import torch.nn as nn

    from autoamq_core.ir import ModelMetadata, QuantTarget

    class _TiedDense(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(256, 64)
            self.model.layers = nn.ModuleList([nn.Linear(64, 64, bias=False)])
            self.lm_head = nn.Linear(64, 256, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    mod = _TiedDense()
    meta = ModelGraphIntrospector().introspect_from_module(
        mod, repo_id="test/tied-dense", config=tiny_dense_config
    )
    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    estimator = VRAMEstimator()

    bd = estimator.estimate(meta, catalog, assignments=None)
    assert bd.avg_bpw == pytest.approx(16.0, rel=1e-6)
    assert bd.weights_gb == pytest.approx((meta.total_params * 2.0) / (1024**3), rel=1e-6)

    # [2, 129] with group_size=128 must count 2 rows * 2 groups/row = 4 groups (8.0 bytes fp16 scales)
    odd_meta = ModelMetadata(
        repo_id="test/odd-cols",
        targets=[QuantTarget(name="proj", shape=[2, 129], role="attention", module_type="Linear")],
    )
    odd_bd = estimator.estimate(odd_meta, catalog, assignments={"proj": "w4a16_int_g128"})
    assert odd_bd.weights_gb == pytest.approx(129.0 / (1024**3), rel=1e-9)
    assert odd_bd.metadata_gb == pytest.approx(8.0 / (1024**3), rel=1e-9)
