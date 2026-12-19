"""Unit tests for Milestone 1 Model Graph Introspector, Structure Inference, and Detectors."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest
import torch.nn as nn

from autoamq_core.hub import compute_model_fingerprint
from autoamq_core.introspect import (
    ModelGraphIntrospector,
    classify_target_role,
    detect_arch_family,
    discover_safetensors_shards,
    extract_layer_idx,
    infer_model_structure,
    read_safetensors_shapes,
)


def _module_to_tensor_shapes(module: nn.Module) -> dict[str, list[int]]:
    """Extract raw `{tensor_name: shape}` dict from an `nn.Module`."""
    return {name: list(param.shape) for name, param in module.named_parameters()}


def _write_mock_safetensors_header(path: Path, shapes: dict[str, list[int]]) -> None:
    """Write a minimal valid `.safetensors` binary file containing zeroed tensor metadata."""
    offset = 0
    header: dict[str, Any] = {}
    for name, shape in shapes.items():
        nbytes = int(math.prod(shape)) * 2
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * offset)


def test_detect_arch_family(
    tiny_dense_config: dict[str, Any],
    tiny_moe_config: dict[str, Any],
    tiny_mamba_config: dict[str, Any],
    tiny_hybrid_config: dict[str, Any],
    deepseek_mla_config: dict[str, Any],
) -> None:
    assert detect_arch_family(tiny_dense_config) == "dense"
    assert detect_arch_family(tiny_moe_config) == "moe"
    assert detect_arch_family(deepseek_mla_config) == "moe"
    assert detect_arch_family(tiny_mamba_config) == "mamba"
    assert detect_arch_family(tiny_hybrid_config) == "hybrid"

    # Module-name driven detection with empty config.
    assert detect_arch_family({}, ["model.layers.0.mlp.experts.0.gate_proj"]) == "moe"
    assert detect_arch_family({}, ["backbone.layers.0.mixer.conv1d"]) == "mamba"
    assert (
        detect_arch_family(
            {},
            ["model.layers.0.self_attn.q_proj", "model.layers.1.mamba.conv1d"],
        )
        == "hybrid"
    )


def test_classify_target_role_and_extract_layer_idx() -> None:
    assert classify_target_role("lm_head", [256, 64], {}) == "lm_head"
    assert classify_target_role("model.embed_tokens", [256, 64], {}) == "embed"
    assert classify_target_role("backbone.embeddings", [256, 64], {}) == "embed"
    assert classify_target_role("model.layers.0.self_attn.q_proj", [64, 64], {}) == "attention"
    assert classify_target_role("model.layers.0.mlp.gate_proj", [128, 64], {}) == "mlp"
    assert classify_target_role("model.layers.0.mlp.gate", [4, 64], {}) == "moe_router"
    assert (
        classify_target_role("model.layers.0.mlp.experts.2.down_proj", [64, 64], {})
        == "moe_expert"
    )
    assert (
        classify_target_role("model.layers.0.mlp.shared_expert.up_proj", [64, 64], {})
        == "mlp"
    )
    assert classify_target_role("backbone.layers.1.mixer.conv1d", [128, 1, 4], {}) == "ssm"
    assert classify_target_role("backbone.layers.1.mixer.A_log", [128, 16], {}) == "ssm"
    assert classify_target_role("model.norm", [64], {}) == "other"

    assert extract_layer_idx("model.layers.0.self_attn.q_proj") == 0
    assert extract_layer_idx("model.layers.12.mlp.experts.3.gate_proj") == 12
    assert extract_layer_idx("backbone.layers.7.mixer.in_proj") == 7
    assert extract_layer_idx("transformer.h.5.attn.c_attn") == 5
    assert extract_layer_idx("lm_head") is None


def test_introspect_dense_zero_config_and_heterogeneous_mlp(
    tiny_dense_model: Any,
    tiny_hetero_dense_model: Any,
) -> None:
    shards = discover_safetensors_shards(model_dir)
    assert shards == [model_dir / "model.safetensors"]
    assert read_safetensors_shapes(model_dir) == shapes

    introspector = ModelGraphIntrospector(vllm_fused_grouping=True)
    # Zero config provided: everything discovered strictly from nn.Module!
    meta_mod = introspector.introspect_from_module(tiny_dense_model, repo_id="test/tiny-dense")
    shapes = _module_to_tensor_shapes(tiny_dense_model)
    meta_shapes = introspector.introspect_from_state_shapes(shapes, repo_id="test/tiny-dense")

    assert meta_mod.arch_family == "dense"
    assert meta_shapes.arch_family == "dense"
    assert meta_mod.fingerprint == compute_model_fingerprint(meta_mod)
    assert meta_mod.fingerprint == meta_shapes.fingerprint
    assert meta_mod.total_params == meta_shapes.total_params
    assert meta_mod.non_target_params > 0  # LayerNorm params captured automatically
    assert "L00_qkv" in meta_mod.co_assign_groups
    assert len(meta_mod.co_assign_groups["L00_qkv"]) == 3
    assert "L00_gate_up" in meta_mod.co_assign_groups

    # Grouping disabled leaves co_assign_groups empty.
    ungrouped = ModelGraphIntrospector(vllm_fused_grouping=False).introspect_from_module(
        tiny_dense_model, repo_id="test/tiny-dense"
    )
    assert ungrouped.co_assign_groups == {}
    assert all(t.co_assign_group_id is None for t in ungrouped.targets)

    # Heterogeneous per-layer MLP sizes discovered automatically without config!
    hetero_meta = introspector.introspect_from_module(
        tiny_hetero_dense_model, repo_id="test/hetero-dense"
    )
    struct = infer_model_structure(hetero_meta.targets)
    assert struct.num_layers == 4
    assert struct.hidden_size == 64
    assert struct.vocab_size == 256
    assert struct.intermediate_sizes == {0: 96, 1: 128, 2: 160, 3: 192}
    assert struct.attention_layer_kv_dims == {
        0: (64, False),
        1: (64, False),
        2: (64, False),
        3: (64, False),
    }


def test_introspect_moe_granularities_and_fused_3d(
    tiny_moe_model: Any,
    tiny_fused_moe_model: Any,
) -> None:
    per_layer = ModelGraphIntrospector(
        vllm_fused_grouping=True, moe_granularity="per_layer_moe"
    )
    meta_mod = per_layer.introspect_from_module(tiny_moe_model, repo_id="test/tiny-moe")
    meta_shapes = per_layer.introspect_from_state_shapes(
        _module_to_tensor_shapes(tiny_moe_model), repo_id="test/tiny-moe"
    )

    assert meta_mod.arch_family == "moe"
    assert meta_mod.fingerprint == meta_shapes.fingerprint
    assert "L00_shared_gate_up" in meta_mod.co_assign_groups
    assert len(meta_mod.co_assign_groups["L00_moe_w13"]) == 8  # 4 experts * (gate + up)
    assert len(meta_mod.co_assign_groups["L00_moe_w2"]) == 4   # 4 experts * down

    struct = infer_model_structure(meta_mod.targets)
    assert struct.num_experts == 4
    assert struct.moe_intermediate_sizes == {0: 64, 1: 64, 2: 64, 3: 64}

    per_expert = ModelGraphIntrospector(
        vllm_fused_grouping=True, moe_granularity="per_expert"
    ).introspect_from_module(tiny_moe_model, repo_id="test/tiny-moe")
    assert "L00_E0_w13" in per_expert.co_assign_groups
    assert len(per_expert.co_assign_groups["L00_E0_w13"]) == 2
    assert "L00_moe_w13" not in per_expert.co_assign_groups

    # 3D fused expert parameters (gate_up_proj, down_proj).
    meta_fused = per_layer.introspect_from_module(tiny_fused_moe_model, repo_id="test/fused-moe")
    fused_targets = [t for t in meta_fused.targets if t.module_type == "FusedExpert"]
    assert len(fused_targets) == 8
    fused_struct = infer_model_structure(meta_fused.targets)
    assert fused_struct.num_experts == 4
    assert fused_struct.moe_intermediate_sizes == {0: 64, 1: 64, 2: 64, 3: 64}


def test_introspect_mla_mamba_hybrid_zero_config(
    tiny_mla_model: Any,
    tiny_mamba_model: Any,
    tiny_hybrid_model: Any,
) -> None:
    shards = discover_safetensors_shards(model_dir)
    assert shards == [model_dir / "model.safetensors"]
    assert read_safetensors_shapes(model_dir) == shapes

    introspector = ModelGraphIntrospector(vllm_fused_grouping=True)

    # MLA discovered strictly from kv_a_proj_with_mqa shape without config
    mla_meta = introspector.introspect_from_module(tiny_mla_model, repo_id="test/mla")
    mla_struct = infer_model_structure(mla_meta.targets)
    assert mla_meta.arch_family == "moe"
    assert mla_struct.hidden_size == 128
    assert mla_struct.attention_layer_kv_dims[0] == (40, True)  # kv_lora_rank(32) + rope(8)

    # Mamba discovered strictly from in_proj/conv1d/out_proj/A_log shapes
    mamba_mod = introspector.introspect_from_module(tiny_mamba_model, repo_id="test/mamba")
    assert mamba_mod.arch_family == "mamba"
    assert any(t.module_type == "Conv1d" and t.role == "ssm" for t in mamba_mod.targets)
    assert any(t.module_type == "Param" and t.role == "ssm" for t in mamba_mod.targets)
    mamba_struct = infer_model_structure(mamba_mod.targets)
    assert mamba_struct.ssm_layer_dims[0] == (128, 16, 4)

    # Hybrid discovered strictly from modules
    hybrid_mod = introspector.introspect_from_module(tiny_hybrid_model, repo_id="test/hybrid")
    assert hybrid_mod.arch_family == "hybrid"
    hybrid_struct = infer_model_structure(hybrid_mod.targets)
    assert hybrid_struct.num_attention_layers == 2
    assert hybrid_struct.num_ssm_layers == 2
    assert hybrid_struct.num_moe_layers == 2
    assert hybrid_struct.num_mlp_layers == 2


def test_introspect_from_safetensors_headers_and_pretrained(
    tmp_path: Path,
    tiny_dense_model: Any,
) -> None:
    shapes = _module_to_tensor_shapes(tiny_dense_model)
    model_dir = tmp_path / "ckpt"
    _write_mock_safetensors_header(model_dir / "model.safetensors", shapes)

    shards = discover_safetensors_shards(model_dir)
    assert shards == [model_dir / "model.safetensors"]
    assert read_safetensors_shapes(model_dir) == shapes

    introspector = ModelGraphIntrospector(vllm_fused_grouping=True)
    meta_sf = introspector.introspect_from_safetensors(model_dir)
    meta_pt = introspector.introspect_pretrained(str(model_dir))
    meta_mod = introspector.introspect_from_module(tiny_dense_model, repo_id=str(model_dir))

    assert meta_sf.fingerprint == meta_mod.fingerprint
    assert meta_pt.fingerprint == meta_mod.fingerprint
    assert meta_sf.total_params == meta_mod.total_params
    assert meta_sf.non_target_params == meta_mod.non_target_params

    # Missing local path raises RuntimeError immediately
    with pytest.raises(RuntimeError):
        introspector.introspect_pretrained(str(tmp_path / "nonexistent"))


def test_introspect_tied_weights_and_non_target_params() -> None:
    class _TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(128, 32)
            self.model.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 128, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    mod = _TiedModel()
    meta = ModelGraphIntrospector().introspect_from_module(mod, repo_id="test/tied")
    by_name = {t.name: t for t in meta.targets}
    assert by_name["lm_head"].extra.get("tied_to") == "model.embed_tokens"
    assert "tied_to" not in by_name["model.embed_tokens"].extra
    assert meta.non_target_params == 64
    assert meta.total_params == 128 * 32 + 64
