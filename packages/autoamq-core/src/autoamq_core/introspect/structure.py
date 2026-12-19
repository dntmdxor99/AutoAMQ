"""Pure tensor-shape-first model structure inference from `QuantTarget` tensors."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from autoamq_core.introspect.detector import _get_num_experts

if TYPE_CHECKING:
    from autoamq_core.ir.plan import QuantTarget

_EXPERT_IDX_RE = re.compile(r"\.(?:experts|block_sparse_moe)\.(\d+)\.")

_IN_HIDDEN_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "wq",
        "wk",
        "wv",
        "wqkv",
        "c_attn",
        "q_a_proj",
        "kv_a_proj_with_mqa",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "w1",
        "w3",
        "fc1",
        "c_fc",
        "dense_h_to_4h",
        "in_proj",
    }
)
_OUT_HIDDEN_LEAVES: frozenset[str] = frozenset(
    {
        "o_proj",
        "wo",
        "down_proj",
        "w2",
        "fc2",
        "c_proj",
        "dense_4h_to_h",
        "out_proj",
    }
)
_MLP_UP_LEAVES: frozenset[str] = frozenset(
    {"gate_proj", "up_proj", "w1", "w3", "fc1", "c_fc", "dense_h_to_4h"}
)
_MLP_DOWN_LEAVES: frozenset[str] = frozenset(
    {"down_proj", "w2", "fc2", "dense_4h_to_h"}
)


@dataclass
class ModelStructureInfo:
    """Architectural dimensions automatically discovered from model tensor shapes."""

    num_layers: int = 0
    num_attention_layers: int = 0
    num_ssm_layers: int = 0
    num_mlp_layers: int = 0
    num_moe_layers: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    intermediate_sizes: dict[int, int] = field(default_factory=dict)
    moe_intermediate_sizes: dict[int, int] = field(default_factory=dict)
    num_experts: int = 0
    attention_layer_kv_dims: dict[int, tuple[int, bool]] = field(default_factory=dict)
    ssm_layer_dims: dict[int, tuple[int, int, int]] = field(default_factory=dict)


def _leaf_name(target: QuantTarget) -> str:
    parts = [p for p in target.name.lower().replace("-", "_").split(".") if p]
    return parts[-1] if parts else ""


def _infer_vocab_size(targets: list[QuantTarget], cfg: dict[str, Any]) -> int:
    for role in ("embed", "lm_head"):
        for target in targets:
            if target.role == role and len(target.shape) >= 2 and target.shape[0] > 0:
                return int(target.shape[0])
    val = cfg.get("vocab_size")
    return int(val) if val is not None else 0


def _infer_hidden_size(targets: list[QuantTarget], cfg: dict[str, Any]) -> int:
    votes: Counter[int] = Counter()
    for target in targets:
        if len(target.shape) < 2:
            continue
        leaf = _leaf_name(target)
        if target.role in ("embed", "lm_head"):
            dim = int(target.shape[1])
            if dim > 0:
                votes[dim] += 3
        elif target.role == "moe_router":
            dim = int(target.shape[-1])
            if dim > 0:
                votes[dim] += 2
        elif leaf in _OUT_HIDDEN_LEAVES:
            dim = int(target.shape[-2])
            if dim > 0:
                votes[dim] += 1
        elif leaf in _IN_HIDDEN_LEAVES:
            dim = int(target.shape[-1])
            if dim > 0:
                votes[dim] += 1

    if votes:
        return votes.most_common(1)[0][0]

    for key in ("hidden_size", "d_model"):
        val = cfg.get(key)
        if val is not None:
            return int(val)
    return 0


def _infer_num_experts(targets: list[QuantTarget], cfg: dict[str, Any]) -> int:
    for target in targets:
        if target.role == "moe_router" and len(target.shape) >= 2 and target.shape[0] > 0:
            return int(target.shape[0])
    for target in targets:
        if target.role == "moe_expert" and target.module_type == "FusedExpert" and len(target.shape) == 3:
            return int(target.shape[0])
    expert_indices: set[int] = set()
    for target in targets:
        if target.role == "moe_expert":
            match = _EXPERT_IDX_RE.search(target.name.lower())
            if match is not None:
                expert_indices.add(int(match.group(1)))
    if expert_indices:
        return len(expert_indices)
    return _get_num_experts(cfg)


def _infer_mlp_intermediate(layer_targets: list[QuantTarget]) -> int:
    for target in layer_targets:
        if len(target.shape) < 2:
            continue
        leaf = _leaf_name(target)
        if leaf in _MLP_DOWN_LEAVES:
            return int(target.shape[-1])
    for target in layer_targets:
        if len(target.shape) < 2:
            continue
        leaf = _leaf_name(target)
        if leaf in _MLP_UP_LEAVES:
            return int(target.shape[-2])
        if leaf == "gate_up_proj":
            return int(target.shape[-2]) // 2
    return 0


def _infer_attention_kv_dim(layer_targets: list[QuantTarget]) -> tuple[int, bool] | None:
    by_leaf: dict[str, QuantTarget] = {}
    for target in layer_targets:
        by_leaf.setdefault(_leaf_name(target), target)

    mla_kv_a = by_leaf.get("kv_a_proj_with_mqa")
    if mla_kv_a is not None and len(mla_kv_a.shape) >= 2:
        return int(mla_kv_a.shape[0]), True

    k_proj = by_leaf.get("k_proj") or by_leaf.get("wk")
    v_proj = by_leaf.get("v_proj") or by_leaf.get("wv")
    if k_proj is not None and v_proj is not None:
        return int(k_proj.shape[0]) + int(v_proj.shape[0]), False
    if k_proj is not None:
        return 2 * int(k_proj.shape[0]), False

    qkv = by_leaf.get("qkv_proj") or by_leaf.get("wqkv") or by_leaf.get("c_attn")
    if qkv is not None and len(qkv.shape) >= 2:
        o_proj = by_leaf.get("o_proj") or by_leaf.get("wo") or by_leaf.get("c_proj")
        if o_proj is not None and len(o_proj.shape) >= 2:
            q_dim = int(o_proj.shape[1])
            kv_dim = max(0, int(qkv.shape[0]) - q_dim)
            if kv_dim > 0:
                return kv_dim, False
        return 2 * (int(qkv.shape[0]) // 3), False

    return None


def _infer_ssm_dims(
    layer_targets: list[QuantTarget],
    cfg: dict[str, Any],
) -> tuple[int, int, int] | None:
    by_leaf: dict[str, QuantTarget] = {}
    for target in layer_targets:
        by_leaf.setdefault(_leaf_name(target), target)

    out_proj = by_leaf.get("out_proj")
    conv1d = by_leaf.get("conv1d")
    a_log = by_leaf.get("a_log")
    x_proj = by_leaf.get("x_proj")
    dt_proj = by_leaf.get("dt_proj")
    in_proj = by_leaf.get("in_proj")

    d_inner = 0
    if out_proj is not None and len(out_proj.shape) >= 2:
        d_inner = int(out_proj.shape[1])
    elif dt_proj is not None and len(dt_proj.shape) >= 2:
        d_inner = int(dt_proj.shape[0])
    elif a_log is not None and len(a_log.shape) == 2:
        d_inner = int(a_log.shape[0])
    elif conv1d is not None and len(conv1d.shape) >= 1:
        d_inner = int(conv1d.shape[0])
    elif in_proj is not None and len(in_proj.shape) >= 2:
        d_inner = int(in_proj.shape[0]) // 2

    d_conv = int(conv1d.shape[-1]) if conv1d is not None and conv1d.shape else 0

    d_state = 0
    if a_log is not None and len(a_log.shape) == 2:
        d_state = int(a_log.shape[1])
    elif x_proj is not None and dt_proj is not None and len(x_proj.shape) >= 2 and len(dt_proj.shape) >= 2:
        d_state = max(0, (int(x_proj.shape[0]) - int(dt_proj.shape[1])) // 2)
    elif conv1d is not None and d_inner > 0 and len(conv1d.shape) >= 1:
        extra_ch = max(0, int(conv1d.shape[0]) - d_inner)
        if extra_ch > 0:
            n_groups = int(cfg.get("n_groups") or cfg.get("mamba_n_groups") or 1)
            d_state = extra_ch // max(1, 2 * n_groups)

    if d_state == 0:
        for key in ("d_state", "state_size", "mamba_d_state"):
            val = cfg.get(key)
            if val is not None:
                d_state = int(val)
                break

    if d_inner == 0 and d_state == 0 and d_conv == 0:
        return None
    return d_inner, d_state, d_conv


def infer_model_structure(
    targets: list[QuantTarget],
    config: dict[str, Any] | None = None,
) -> ModelStructureInfo:
    """Discover layer counts, hidden/intermediate sizes, KV dims, and SSM dims from tensor shapes."""
    cfg = config or {}
    layer_indices: set[int] = set()
    by_layer_role: dict[int, dict[str, list[QuantTarget]]] = defaultdict(lambda: defaultdict(list))

    for target in targets:
        if target.layer_idx is not None:
            layer_indices.add(target.layer_idx)
            by_layer_role[target.layer_idx][target.role].append(target)

    num_layers = len(layer_indices)
    if num_layers == 0:
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            val = cfg.get(key)
            if val is not None:
                num_layers = int(val)
                break

    hidden_size = _infer_hidden_size(targets, cfg)
    vocab_size = _infer_vocab_size(targets, cfg)
    num_experts = _infer_num_experts(targets, cfg)

    intermediate_sizes: dict[int, int] = {}
    moe_intermediate_sizes: dict[int, int] = {}
    attention_layer_kv_dims: dict[int, tuple[int, bool]] = {}
    ssm_layer_dims: dict[int, tuple[int, int, int]] = {}
    mlp_layers: set[int] = set()
    moe_layers: set[int] = set()

    for layer_idx in sorted(layer_indices):
        role_map = by_layer_role[layer_idx]
        if "attention" in role_map:
            kv_dim = _infer_attention_kv_dim(role_map["attention"])
            if kv_dim is not None:
                attention_layer_kv_dims[layer_idx] = kv_dim
        if "ssm" in role_map:
            ssm_dim = _infer_ssm_dims(role_map["ssm"], cfg)
            if ssm_dim is not None:
                ssm_layer_dims[layer_idx] = ssm_dim
        if "mlp" in role_map:
            mlp_layers.add(layer_idx)
            inter = _infer_mlp_intermediate(role_map["mlp"])
            if inter > 0:
                intermediate_sizes[layer_idx] = inter
        if "moe_expert" in role_map or "moe_router" in role_map:
            moe_layers.add(layer_idx)
            moe_inter = _infer_mlp_intermediate(role_map.get("moe_expert", []))
            if moe_inter > 0:
                moe_intermediate_sizes[layer_idx] = moe_inter

    return ModelStructureInfo(
        num_layers=num_layers,
        num_attention_layers=len(attention_layer_kv_dims),
        num_ssm_layers=len(ssm_layer_dims),
        num_mlp_layers=len(mlp_layers),
        num_moe_layers=len(moe_layers),
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        intermediate_sizes=intermediate_sizes,
        moe_intermediate_sizes=moe_intermediate_sizes,
        num_experts=num_experts,
        attention_layer_kv_dims=attention_layer_kv_dims,
        ssm_layer_dims=ssm_layer_dims,
    )
