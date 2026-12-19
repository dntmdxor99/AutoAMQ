"""Architecture family detection, target role classification, and layer index parsing."""

from __future__ import annotations

import re
from typing import Any

from autoamq.ir.plan import ArchFamily, TargetRole

_LAYER_INDEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\.)(?:decoder\.)?(?:layers|h|blocks)\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)layer_?(\d+)(?:\.|$)"),
)

_HYBRID_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "jamba",
        "nemotron_h",
        "bamba",
        "zamba",
        "zamba2",
        "hymba",
        "samba",
        "granitemamba",
        "granitemoehybrid",
    }
)
_PURE_MAMBA_TYPES: frozenset[str] = frozenset({"mamba", "mamba2", "falcon_mamba"})
_MOE_MODEL_HINTS: tuple[str, ...] = (
    "moe",
    "mixtral",
    "deepseek_v2",
    "deepseek_v3",
    "dbrx",
    "arctic",
)

_EMBED_NAMES: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "wte",
        "wpe",
        "word_embeddings",
        "embed_in",
        "tok_embeddings",
        "embedding",
        "embeddings",
    }
)
_ATTN_PARENTS: frozenset[str] = frozenset(
    {"self_attn", "attention", "attn", "mla", "cross_attn"}
)
_ATTN_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "wq",
        "wk",
        "wv",
        "wo",
        "wqkv",
        "c_attn",
    }
)
_MLP_PARENTS: frozenset[str] = frozenset(
    {"mlp", "feed_forward", "ffn", "shared_expert", "shared_experts"}
)
_MLP_LEAVES: frozenset[str] = frozenset(
    {
        "gate_proj",
        "up_proj",
        "down_proj",
        "gate_up_proj",
        "w1",
        "w2",
        "w3",
        "fc1",
        "fc2",
        "c_fc",
        "dense_h_to_4h",
        "dense_4h_to_h",
    }
)
_SSM_PARENTS: frozenset[str] = frozenset({"ssm", "mamba"})
_SSM_UNAMBIGUOUS_LEAVES: frozenset[str] = frozenset(
    {"conv1d", "x_proj", "dt_proj", "a_log", "dt_bias"}
)


def _tokenize_modules(module_names: list[str] | None) -> set[str]:
    tokens: set[str] = set()
    if not module_names:
        return tokens
    for name in module_names:
        for part in name.lower().split("."):
            if part:
                tokens.add(part)
    return tokens


def extract_layer_idx(name: str) -> int | None:
    """Extract the decoder/block layer index from a module or parameter FQN."""
    for pattern in _LAYER_INDEX_PATTERNS:
        match = pattern.search(name)
        if match is not None:
            return int(match.group(1))
    return None


def _get_num_experts(config: dict[str, Any]) -> int:
    for key in (
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "num_routed_experts",
    ):
        val = config.get(key)
        if val is not None:
            return int(val)
    return 0


def _positive_cfg_int(config: dict[str, Any], *keys: str) -> int:
    for key in keys:
        val = config.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return int(val)
    return 0


def detect_arch_family(
    config: dict[str, Any],
    module_names: list[str] | None = None,
) -> ArchFamily:
    """Classify a text LLM into `'dense'`, `'moe'`, `'mamba'`, or `'hybrid'`."""
    model_type = str(config.get("model_type") or "").lower()
    architectures = [str(a).lower() for a in (config.get("architectures") or [])]
    arch_blob = " ".join([model_type, *architectures])
    tokens = _tokenize_modules(module_names)

    # Check explicit hybrid schedules (`layers_block_type` or `layer_types` or `hybrid_override_pattern`).
    block_types_raw = config.get("layers_block_type") or config.get("layer_types")
    block_types = (
        [str(b).lower() for b in block_types_raw] if isinstance(block_types_raw, list) else []
    )
    block_has_attn = any("attn" in b or "attention" in b for b in block_types)
    block_has_ssm = any("mamba" in b or "ssm" in b for b in block_types)

    pattern_raw = config.get("hybrid_override_pattern")
    pattern_str = (
        "".join(str(x) for x in pattern_raw)
        if isinstance(pattern_raw, list)
        else str(pattern_raw or "")
    )
    pattern_has_attn = "*" in pattern_str or "A" in pattern_str
    pattern_has_ssm = "M" in pattern_str

    explicit_hybrid = (
        model_type in _HYBRID_MODEL_TYPES
        or "hybrid" in arch_blob
        or any(h in arch_blob for h in _HYBRID_MODEL_TYPES)
        or (block_has_attn and block_has_ssm)
        or (pattern_has_attn and pattern_has_ssm)
    )

    # Detect SSM / Mamba presence safely (ignore state_size=0 or non-SSM Phi 'mixer' blocks).
    has_ssm_cfg = (
        bool(config.get("ssm_cfg"))
        or _positive_cfg_int(
            config,
            "d_state",
            "mamba_d_state",
            "mamba_d_conv",
            "mamba_expand",
            "state_size",
            "conv_kernel",
            "time_step_rank",
        )
        > 0
    )
    # Note: 'mixer' alone is ambiguous (e.g., Phi-1/2 uses mixer for attention/MLP),
    # so only count unambiguous SSM module tokens.
    has_ssm_modules = bool(tokens & {"ssm", "mamba", "conv1d", "x_proj", "dt_proj", "a_log"})
    has_ssm = (
        has_ssm_cfg
        or has_ssm_modules
        or block_has_ssm
        or pattern_has_ssm
        or "mamba" in arch_blob
    )

    # Detect Attention presence (distinguishes pure Mamba from Hybrid).
    has_attn_modules = bool(
        tokens
        & {"self_attn", "q_proj", "k_proj", "v_proj", "qkv_proj", "kv_a_proj_with_mqa", "attn"}
    )
    has_attn_cfg = (
        _positive_cfg_int(config, "num_attention_heads", "n_head") > 0
        and model_type not in _PURE_MAMBA_TYPES
    )
    has_attn = block_has_attn or pattern_has_attn or has_attn_modules or has_attn_cfg

    if explicit_hybrid or (has_ssm and has_attn):
        return "hybrid"
    if has_ssm:
        return "mamba"

    # Detect MoE presence.
    num_experts = _get_num_experts(config)
    has_moe_cfg = num_experts > 1 or _positive_cfg_int(config, "moe_intermediate_size") > 0
    has_moe_modules = bool(tokens & {"experts", "block_sparse_moe", "moe"})
    has_moe_name = any(hint in arch_blob for hint in _MOE_MODEL_HINTS)
    if has_moe_cfg or has_moe_modules or has_moe_name:
        return "moe"

    return "dense"


def classify_target_role(
    name: str,
    shape: list[int],
    config: dict[str, Any] | None = None,
    arch_family: ArchFamily | None = None,
) -> TargetRole:
    """Assign a semantic `TargetRole` based on module FQN, weight shape, and detected arch."""
    cfg = config or {}
    parts = [p for p in name.lower().replace("-", "_").split(".") if p]
    if not parts:
        return "other"
    leaf = parts[-1]
    part_set = set(parts)

    if leaf == "lm_head" or "lm_head" in part_set:
        return "lm_head"

    if any(p in _EMBED_NAMES or p.startswith("embed_") for p in parts):
        return "embed"

    # MoE router / gate (including shared_expert_gate and TF 5.x TopKRouter).
    if leaf in ("router", "moe_gate", "shared_expert_gate") or "router" in part_set:
        return "moe_router"

    is_shared_expert = "shared_expert" in part_set or "shared_experts" in part_set
    if leaf == "gate" and not is_shared_expert:
        num_experts = _get_num_experts(cfg)
        in_moe_parent = bool(part_set & {"mlp", "moe", "block_sparse_moe", "feed_forward", "ffn"})
        matches_expert_dim = bool(shape) and num_experts > 1 and shape[0] == num_experts
        if in_moe_parent or matches_expert_dim:
            return "moe_router"

    # Routed MoE experts (excluding shared_expert which behaves like a dense MLP).
    if not is_shared_expert and (
        "experts" in part_set
        or "block_sparse_moe" in part_set
        or "moe" in part_set
        or (leaf in ("gate_up_proj", "down_proj", "w1", "w2", "w3") and len(shape) == 3)
    ):
        return "moe_expert"

    # Attention modules (checked before SSM in case attention uses out_proj).
    if bool(part_set & _ATTN_PARENTS) or leaf in _ATTN_LEAVES:
        return "attention"

    # Mamba / SSM modules & state parameters.
    resolved_arch = arch_family or detect_arch_family(cfg)
    in_ssm_parent = bool(part_set & _SSM_PARENTS) or (
        "mixer" in part_set and resolved_arch in ("mamba", "hybrid")
    )
    if (
        leaf in _SSM_UNAMBIGUOUS_LEAVES
        or in_ssm_parent
        or (leaf in ("in_proj", "out_proj", "d") and resolved_arch in ("mamba", "hybrid"))
    ):
        return "ssm"

    # Dense MLP / shared expert projections.
    if bool(part_set & _MLP_PARENTS) or leaf in _MLP_LEAVES:
        return "mlp"

    return "other"
