"""Shared synthetic configs, PyTorch models, and state-shape fixtures for AutoAMQ tests."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from autoamq_core.ir import QuantSpec, get_preset_specs


class TinyAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)


class TinyMLAAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        q_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
    ) -> None:
        super().__init__()
        self.q_a_proj = nn.Linear(hidden_size, q_lora_rank, bias=False)
        self.q_b_proj = nn.Linear(q_lora_rank, num_heads * (qk_nope_head_dim + qk_rope_head_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False)
        self.o_proj = nn.Linear(num_heads * v_head_dim, hidden_size, bias=False)


class TinyMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class TinyMoEBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        moe_intermediate_size: int,
        fused: bool = False,
        has_shared: bool = True,
    ) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        if fused:
            self.gate_up_proj = nn.Parameter(
                torch.empty(num_experts, 2 * moe_intermediate_size, hidden_size)
            )
            self.down_proj = nn.Parameter(
                torch.empty(num_experts, hidden_size, moe_intermediate_size)
            )
        else:
            self.experts = nn.ModuleList(
                [TinyMLP(hidden_size, moe_intermediate_size) for _ in range(num_experts)]
            )
        if has_shared:
            self.shared_expert = TinyMLP(hidden_size, moe_intermediate_size)


class TinyDenseLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any], intermediate_override: int | None = None) -> None:
        super().__init__()
        h = cfg["hidden_size"]
        inter = intermediate_override if intermediate_override is not None else cfg["intermediate_size"]
        self.self_attn = TinyAttention(h, cfg["num_attention_heads"], cfg["num_key_value_heads"])
        self.mlp = TinyMLP(h, inter)
        self.input_layernorm = nn.LayerNorm(h)


class TinyMoELayer(nn.Module):
    def __init__(self, cfg: dict[str, Any], fused: bool = False, is_mla: bool = False) -> None:
        super().__init__()
        h = cfg["hidden_size"]
        if is_mla:
            self.self_attn = TinyMLAAttention(
                h,
                cfg["num_attention_heads"],
                cfg["kv_lora_rank"],
                cfg["q_lora_rank"],
                cfg["qk_nope_head_dim"],
                cfg["qk_rope_head_dim"],
                cfg["v_head_dim"],
            )
        else:
            self.self_attn = TinyAttention(h, cfg["num_attention_heads"], cfg["num_key_value_heads"])
        self.mlp = TinyMoEBlock(
            h,
            cfg["num_experts"],
            cfg["moe_intermediate_size"],
            fused=fused,
            has_shared=bool(cfg.get("n_shared_experts", 0)),
        )


class TinyMambaMixer(nn.Module):
    def __init__(self, d_model: int, d_inner: int, d_state: int, d_conv: int, dt_rank: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner, bias=True)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.A_log = nn.Parameter(torch.empty(d_inner, d_state))
        self.D = nn.Parameter(torch.empty(d_inner))


class TinyMambaLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.mixer = TinyMambaMixer(
            cfg["hidden_size"],
            cfg["d_inner"],
            cfg["d_state"],
            cfg["d_conv"],
            cfg["dt_rank"],
        )


class TinyHybridLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any], block_type: str, is_moe: bool) -> None:
        super().__init__()
        h = cfg["hidden_size"]
        if block_type == "attention":
            self.self_attn = TinyAttention(
                h, cfg["num_attention_heads"], cfg["num_key_value_heads"]
            )
        else:
            d_inner = h * cfg["mamba_expand"]
            self.mamba = TinyMambaMixer(
                h, d_inner, cfg["mamba_d_state"], cfg["mamba_d_conv"], max(1, h // 16)
            )
        if is_moe:
            self.mlp = TinyMoEBlock(
                h, cfg["num_experts"], cfg["moe_intermediate_size"], fused=False, has_shared=False
            )
        else:
            self.mlp = TinyMLP(h, cfg["intermediate_size"])


class TinyDenseModel(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
        per_layer_intermediate: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList(
            [
                TinyDenseLayer(
                    cfg,
                    intermediate_override=(
                        per_layer_intermediate[i] if per_layer_intermediate else None
                    ),
                )
                for i in range(cfg["num_hidden_layers"])
            ]
        )
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)


class TinyMoEModel(nn.Module):
    def __init__(self, cfg: dict[str, Any], fused: bool = False, is_mla: bool = False) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList(
            [TinyMoELayer(cfg, fused=fused, is_mla=is_mla) for _ in range(cfg["num_hidden_layers"])]
        )
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)


class TinyMambaModel(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.embeddings = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.backbone.layers = nn.ModuleList(
            [TinyMambaLayer(cfg) for _ in range(cfg["num_hidden_layers"])]
        )
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)


class TinyHybridModel(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        period = cfg.get("expert_layer_period", 2)
        offset = cfg.get("expert_layer_offset", 1)
        self.model.layers = nn.ModuleList(
            [
                TinyHybridLayer(
                    cfg,
                    block_type=cfg["layers_block_type"][i],
                    is_moe=((i - offset) % period == 0),
                )
                for i in range(cfg["num_hidden_layers"])
            ]
        )
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)


def module_to_tensor_shapes(module: nn.Module) -> dict[str, list[int]]:
    """Extract raw `{tensor_name: shape}` dict from an `nn.Module`."""
    return {name: list(param.shape) for name, param in module.named_parameters()}


def write_mock_safetensors_header(path: Path, shapes: dict[str, list[int]]) -> None:
    """Write a minimal valid `.safetensors` binary file containing zeroed tensor metadata."""
    offset = 0
    header: dict[str, Any] = {}
    for name, shape in shapes.items():
        nbytes = int(math.prod(shape)) * 2  # BF16 placeholder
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


@pytest.fixture
def preset_catalog() -> dict[str, QuantSpec]:
    return get_preset_specs()


@pytest.fixture
def tiny_dense_config() -> dict[str, Any]:
    return {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }


@pytest.fixture
def tiny_moe_config() -> dict[str, Any]:
    return {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
    }


@pytest.fixture
def tiny_mamba_config() -> dict[str, Any]:
    return {
        "model_type": "mamba",
        "architectures": ["MambaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "d_model": 64,
        "expand": 2,
        "d_inner": 128,
        "d_state": 16,
        "d_conv": 4,
        "dt_rank": 4,
        "num_hidden_layers": 4,
    }


@pytest.fixture
def tiny_hybrid_config() -> dict[str, Any]:
    return {
        "model_type": "jamba",
        "architectures": ["JambaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 4,
        "expert_layer_period": 2,
        "expert_layer_offset": 1,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "layers_block_type": ["mamba", "attention", "mamba", "attention"],
    }


@pytest.fixture
def deepseek_mla_config() -> dict[str, Any]:
    return {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "kv_lora_rank": 32,
        "q_lora_rank": 48,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "num_experts": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
    }


@pytest.fixture
def tiny_dense_model(tiny_dense_config: dict[str, Any]) -> TinyDenseModel:
    return TinyDenseModel(tiny_dense_config)


@pytest.fixture
def tiny_hetero_dense_model(tiny_dense_config: dict[str, Any]) -> TinyDenseModel:
    return TinyDenseModel(tiny_dense_config, per_layer_intermediate=[96, 128, 160, 192])


@pytest.fixture
def tiny_moe_model(tiny_moe_config: dict[str, Any]) -> TinyMoEModel:
    return TinyMoEModel(tiny_moe_config, fused=False)


@pytest.fixture
def tiny_fused_moe_model(tiny_moe_config: dict[str, Any]) -> TinyMoEModel:
    return TinyMoEModel(tiny_moe_config, fused=True)


@pytest.fixture
def tiny_mla_model(deepseek_mla_config: dict[str, Any]) -> TinyMoEModel:
    return TinyMoEModel(deepseek_mla_config, fused=False, is_mla=True)


@pytest.fixture
def tiny_mamba_model(tiny_mamba_config: dict[str, Any]) -> TinyMambaModel:
    return TinyMambaModel(tiny_mamba_config)


@pytest.fixture
def tiny_hybrid_model(tiny_hybrid_config: dict[str, Any]) -> TinyHybridModel:
    return TinyHybridModel(tiny_hybrid_config)
