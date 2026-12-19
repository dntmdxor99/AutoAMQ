"""Model graph introspection from PyTorch modules, safetensors headers, or state shapes."""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from autoamq_core.hub.recipe import compute_model_fingerprint
from autoamq_core.introspect.detector import (
    classify_target_role,
    detect_arch_family,
    extract_layer_idx,
)
from autoamq_core.ir.plan import ArchFamily, ModelMetadata, ModuleType, QuantTarget, TargetRole

if TYPE_CHECKING:
    import torch.nn as nn

MoEGranularity = Literal["per_layer_moe", "per_expert"]

_EXPERT_IDX_RE = re.compile(r"\.(?:experts|block_sparse_moe)\.(\d+)\.")
_FUSED_EXPERT_PARAM_NAMES: frozenset[str] = frozenset(
    {"gate_up_proj", "down_proj", "w1", "w2", "w3"}
)
_SSM_RAW_PARAM_NAMES: frozenset[str] = frozenset({"A_log", "D", "dt_bias"})
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "layernorm", "rmsnorm")


def _make_target(
    name: str,
    shape: list[int],
    role: TargetRole,
    module_type: ModuleType,
    layer_idx: int | None = None,
    block_id: str | None = None,
) -> QuantTarget:
    resolved_layer = layer_idx if layer_idx is not None else extract_layer_idx(name)
    if block_id is not None:
        resolved_block = block_id
    elif resolved_layer is not None:
        resolved_block = f"L{resolved_layer:02d}"
    elif role in ("embed", "lm_head"):
        resolved_block = role
    else:
        resolved_block = "global"

    return QuantTarget(
        name=name,
        layer_idx=resolved_layer,
        block_id=resolved_block,
        role=role,
        module_type=module_type,
        shape=list(shape),
    )


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON tensor metadata header from a `.safetensors` file (zero weight IO)."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_raw = f.read(header_len)
        if len(header_raw) < header_len:
            raise ValueError(f"Truncated safetensors header in: {path}")
        return dict(json.loads(header_raw.decode("utf-8")))


def discover_safetensors_shards(model_dir: Path) -> list[Path]:
    """Discover single or sharded `.safetensors` files in `model_dir`."""
    index_path = model_dir / "model.safetensors.index.json"
    shard_files: list[Path] = []
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map") or {}
        seen: set[str] = set()
        for shard_rel in weight_map.values():
            if shard_rel not in seen:
                seen.add(shard_rel)
                shard_files.append(model_dir / shard_rel)
    elif (model_dir / "model.safetensors").is_file():
        shard_files = [model_dir / "model.safetensors"]
    else:
        shard_files = sorted(model_dir.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in '{model_dir}'.")
    return shard_files


def read_safetensors_shapes(model_dir: Path) -> dict[str, list[int]]:
    """Collect `{tensor_name: shape}` across single or sharded `.safetensors` files."""
    shard_files = discover_safetensors_shards(model_dir)
    shapes: dict[str, list[int]] = {}
    try:
        from safetensors import safe_open

        for shard_path in shard_files:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    shapes[key] = [int(dim) for dim in f.get_slice(key).get_shape()]
    except ImportError:
        for shard_path in shard_files:
            header = _read_safetensors_header(shard_path)
            for key, meta in header.items():
                if key == "__metadata__" or not isinstance(meta, dict):
                    continue
                shape = meta.get("shape")
                if isinstance(shape, list):
                    shapes[key] = [int(dim) for dim in shape]
    return shapes


class ModelGraphIntrospector:
    """Inspects LLM structure directly from an `nn.Module`, `.safetensors` headers, or tensor shapes."""

    def __init__(
        self,
        vllm_fused_grouping: bool = True,
        moe_granularity: MoEGranularity = "per_layer_moe",
    ) -> None:
        if moe_granularity not in ("per_layer_moe", "per_expert"):
            raise ValueError(
                f"Unsupported moe_granularity='{moe_granularity}'. "
                "Expected 'per_layer_moe' or 'per_expert'."
            )
        self.vllm_fused_grouping = vllm_fused_grouping
        self.moe_granularity: MoEGranularity = moe_granularity

    def introspect_from_module(
        self,
        module: nn.Module,
        repo_id: str,
        config: dict[str, Any] | None = None,
        revision: str = "main",
    ) -> ModelMetadata:
        """Scan a PyTorch `nn.Module` (including meta-tensor models) into `ModelMetadata`."""
        import torch.nn as nn

        cfg: dict[str, Any] = dict(config) if config is not None else {}
        if not cfg:
            mod_cfg = getattr(module, "config", None)
            if mod_cfg is not None and hasattr(mod_cfg, "to_dict"):
                cfg = dict(mod_cfg.to_dict())

        module_names = [name for name, _ in module.named_modules() if name]
        param_names = [name for name, _ in module.named_parameters() if name]
        arch_family = detect_arch_family(cfg, module_names + param_names)

        targets: list[QuantTarget] = []
        seen_names: set[str] = set()
        seen_weight_ids: dict[int, str] = {}
        target_param_ids: set[int] = set()

        def _register_target(target: QuantTarget, weight_tensor: Any) -> None:
            wid = id(weight_tensor)
            target_param_ids.add(wid)
            if wid in seen_weight_ids:
                target.extra["tied_to"] = seen_weight_ids[wid]
            else:
                seen_weight_ids[wid] = target.name
            targets.append(target)
            seen_names.add(target.name)

        module_type_map: tuple[tuple[type[Any], ModuleType], ...] = (
            (nn.Linear, "Linear"),
            (nn.Conv1d, "Conv1d"),
            (nn.Embedding, "Embedding"),
        )

        for mod_name, submod in module.named_modules():
            if not mod_name:
                continue

            matched_type: ModuleType | None = None
            shape: list[int] | None = None
            for cls, mtype in module_type_map:
                if isinstance(submod, cls):
                    matched_type = mtype
                    shape = list(submod.weight.shape)
                    break
            if (
                matched_type is None
                and type(submod).__name__ == "Conv1D"
                and hasattr(submod, "weight")
                and submod.weight.ndim == 2
            ):
                # HuggingFace GPT-2 style Conv1D stores weights transposed [in_features, out_features].
                matched_type = "Linear"
                shape = [int(submod.weight.shape[1]), int(submod.weight.shape[0])]

            if matched_type is not None and shape is not None:
                role = classify_target_role(mod_name, shape, cfg, arch_family=arch_family)
                _register_target(_make_target(mod_name, shape, role, matched_type), submod.weight)

            # Inspect direct parameters for 3D fused MoE weights and Mamba SSM state tensors.
            for param_name, param in submod.named_parameters(recurse=False):
                fqn = f"{mod_name}.{param_name}" if mod_name else param_name
                if fqn in seen_names:
                    continue
                if param.ndim == 3 and param_name in _FUSED_EXPERT_PARAM_NAMES:
                    _register_target(
                        _make_target(fqn, list(param.shape), "moe_expert", "FusedExpert"), param
                    )
                elif param_name in _SSM_RAW_PARAM_NAMES:
                    _register_target(
                        _make_target(fqn, list(param.shape), "ssm", "Param"), param
                    )

        # Compute actual total and non-target parameter counts from unique tensors (respecting tied weights).
        seen_param_ids: set[int] = set()
        actual_total_params = 0
        non_target_params = 0
        for _, param in module.named_parameters():
            pid = id(param)
            if pid not in seen_param_ids:
                seen_param_ids.add(pid)
                numel = int(param.numel())
                actual_total_params += numel
                if pid not in target_param_ids:
                    non_target_params += numel

        return self._finalize_metadata(
            repo_id=repo_id,
            revision=revision,
            arch_family=arch_family,
            config=cfg,
            targets=targets,
            total_params=actual_total_params if actual_total_params > 0 else None,
            non_target_params=non_target_params,
        )

    def introspect_from_state_shapes(
        self,
        tensor_shapes: dict[str, list[int]],
        repo_id: str,
        config: dict[str, Any] | None = None,
        revision: str = "main",
    ) -> ModelMetadata:
        """Discover model targets and counts directly from `{tensor_name: shape}` metadata."""
        cfg = dict(config) if config is not None else {}
        arch_family = detect_arch_family(cfg, list(tensor_shapes.keys()))

        targets: list[QuantTarget] = []
        non_target_params = 0
        total_params = 0

        for name, shape_raw in tensor_shapes.items():
            shape = [int(d) for d in shape_raw]
            numel = int(math.prod(shape)) if shape else 0
            total_params += numel

            parts = name.split(".")
            leaf = parts[-1]

            if leaf == "weight" and len(parts) >= 2:
                mod_name = ".".join(parts[:-1])
                mod_leaf = parts[-2].lower()

                if any(hint in mod_leaf for hint in _NORM_NAME_HINTS):
                    non_target_params += numel
                    continue

                role = classify_target_role(mod_name, shape, cfg, arch_family=arch_family)
                if len(shape) == 2 and role == "embed":
                    targets.append(_make_target(mod_name, shape, "embed", "Embedding"))
                elif len(shape) == 3 and "conv1d" in mod_leaf:
                    targets.append(_make_target(mod_name, shape, role, "Conv1d"))
                elif len(shape) == 2:
                    targets.append(_make_target(mod_name, shape, role, "Linear"))
                else:
                    non_target_params += numel
            elif len(shape) == 3 and leaf in _FUSED_EXPERT_PARAM_NAMES:
                targets.append(_make_target(name, shape, "moe_expert", "FusedExpert"))
            elif leaf in _SSM_RAW_PARAM_NAMES:
                targets.append(_make_target(name, shape, "ssm", "Param"))
            else:
                non_target_params += numel

        return self._finalize_metadata(
            repo_id=repo_id,
            revision=revision,
            arch_family=arch_family,
            config=cfg,
            targets=targets,
            total_params=total_params,
            non_target_params=non_target_params,
        )

    def introspect_from_safetensors(
        self,
        model_dir: str | Path,
        repo_id: str | None = None,
        config: dict[str, Any] | None = None,
        revision: str = "main",
    ) -> ModelMetadata:
        """Introspect a local checkpoint directory from `.safetensors` headers (zero weight IO)."""
        root = Path(model_dir)
        cfg = dict(config) if config is not None else {}
        if not cfg:
            cfg_path = root / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        shapes = read_safetensors_shapes(root)
        return self.introspect_from_state_shapes(
            tensor_shapes=shapes,
            repo_id=repo_id or str(root),
            config=cfg,
            revision=revision,
        )

    def introspect_pretrained(
        self,
        model_id_or_path: str,
        revision: str = "main",
        trust_remote_code: bool = False,
    ) -> ModelMetadata:
        """Introspect a Hugging Face repo or local directory from real model weights/meta-graph."""
        local_path = Path(model_id_or_path)
        looks_like_local = model_id_or_path.startswith(("/", "./", "../")) or bool(
            local_path.anchor
        )
        if looks_like_local and not local_path.exists():
            raise RuntimeError(f"Local model path does not exist: '{model_id_or_path}'")
        if local_path.is_dir():
            try:
                discover_safetensors_shards(local_path)
            except FileNotFoundError:
                pass
            else:
                return self.introspect_from_safetensors(
                    local_path,
                    repo_id=model_id_or_path,
                    revision=revision,
                )

        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot introspect '{model_id_or_path}': requires 'torch' + 'transformers' "
                "to instantiate a meta-tensor model, or a local directory with '.safetensors' headers."
            ) from exc

        cfg_obj = AutoConfig.from_pretrained(
            model_id_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        cfg_dict = dict(cfg_obj.to_dict())

        try:
            from accelerate import init_empty_weights

            with init_empty_weights():
                empty_model = AutoModelForCausalLM.from_config(
                    cfg_obj,
                    trust_remote_code=trust_remote_code,
                )
        except ImportError:
            with torch.device("meta"):
                empty_model = AutoModelForCausalLM.from_config(
                    cfg_obj,
                    trust_remote_code=trust_remote_code,
                )

        return self.introspect_from_module(
            empty_model,
            repo_id=model_id_or_path,
            config=cfg_dict,
            revision=revision,
        )

    def _finalize_metadata(
        self,
        repo_id: str,
        revision: str,
        arch_family: ArchFamily,
        config: dict[str, Any],
        targets: list[QuantTarget],
        total_params: int | None = None,
        non_target_params: int = 0,
    ) -> ModelMetadata:
        co_assign_groups = (
            self._apply_vllm_grouping(targets) if self.vllm_fused_grouping else {}
        )
        computed_total = (
            total_params
            if total_params is not None
            else (sum(t.param_count for t in targets) + non_target_params)
        )
        model_type = str(config.get("model_type") or arch_family)
        metadata = ModelMetadata(
            repo_id=repo_id,
            revision=revision,
            arch_family=arch_family,
            model_type=model_type,
            config_snapshot=config,
            total_params=computed_total,
            non_target_params=non_target_params,
            targets=targets,
            co_assign_groups=co_assign_groups,
        )
        metadata.fingerprint = compute_model_fingerprint(metadata)
        return metadata

    def _apply_vllm_grouping(self, targets: list[QuantTarget]) -> dict[str, list[str]]:
        """Assign vLLM co-assignment group IDs onto `targets` and return group mapping."""
        candidates: dict[str, list[QuantTarget]] = {}
        require_multi_member: set[str] = set()

        for target in targets:
            target.co_assign_group_id = None
            if target.layer_idx is None:
                continue
            group_id, needs_multi = self._classify_vllm_group(target)
            if group_id is None:
                continue
            candidates.setdefault(group_id, []).append(target)
            if needs_multi:
                require_multi_member.add(group_id)

        groups: dict[str, list[str]] = {}
        for group_id, members in candidates.items():
            if group_id in require_multi_member and len(members) < 2:
                continue
            groups[group_id] = [m.name for m in members]
            for member in members:
                member.co_assign_group_id = group_id
        return groups

    def _classify_vllm_group(self, target: QuantTarget) -> tuple[str | None, bool]:
        """Return `(group_id, require_multiple_members)` for a target."""
        layer_idx = target.layer_idx
        assert layer_idx is not None
        parts = [p for p in target.name.lower().split(".") if p]
        leaf = parts[-1]
        part_set = set(parts)

        if target.role == "attention" and leaf in ("q_proj", "k_proj", "v_proj"):
            return f"L{layer_idx:02d}_qkv", True

        is_shared = "shared_expert" in part_set or "shared_experts" in part_set
        if is_shared and leaf in ("gate_proj", "up_proj", "w1", "w3"):
            return f"L{layer_idx:02d}_shared_gate_up", True

        if target.role == "mlp" and not is_shared and leaf in ("gate_proj", "up_proj", "w1", "w3"):
            return f"L{layer_idx:02d}_gate_up", True

        if target.role == "moe_expert":
            is_w13 = leaf in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3")
            is_w2 = leaf in ("down_proj", "w2")
            if self.moe_granularity == "per_layer_moe":
                if is_w13:
                    return f"L{layer_idx:02d}_moe_w13", False
                if is_w2:
                    return f"L{layer_idx:02d}_moe_w2", False
            else:
                match = _EXPERT_IDX_RE.search(target.name.lower())
                if match is not None and is_w13:
                    expert_idx = int(match.group(1))
                    return f"L{layer_idx:02d}_E{expert_idx}_w13", False
                if match is None:
                    if is_w13:
                        return f"L{layer_idx:02d}_moe_w13", False
                    if is_w2:
                        return f"L{layer_idx:02d}_moe_w2", False

        return None, False
