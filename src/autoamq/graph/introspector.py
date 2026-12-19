"""Model graph introspection from PyTorch modules, safetensors headers, or state shapes."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autoamq.hub.recipe import compute_model_fingerprint
from autoamq.graph.detector import (
    classify_target_role,
    detect_arch_family,
    extract_layer_idx,
)
from autoamq.ir.plan import (
    ArchFamily,
    ConstraintRule,
    ModelMetadata,
    ModuleType,
    QuantTarget,
    TargetRole,
)

if TYPE_CHECKING:
    import torch.nn as nn

_FUSED_EXPERT_PARAM_NAMES: frozenset[str] = frozenset(
    {"gate_up_proj", "down_proj", "w1", "w2", "w3"}
)
_SSM_RAW_PARAM_NAMES: frozenset[str] = frozenset({"A_log", "D", "dt_bias"})
_NORM_NAME_HINTS: tuple[str, ...] = ("norm", "layernorm", "rmsnorm")
_GPT2_CONV1D_LEAVES: frozenset[str] = frozenset({"c_attn", "c_proj", "c_fc"})


def _make_target(
    name: str,
    shape: list[int],
    role: TargetRole,
    module_type: ModuleType,
    param_name: str = "weight",
    layer_idx: int | None = None,
    block_id: str | None = None,
) -> QuantTarget:
    resolved_layer = layer_idx if layer_idx is not None else extract_layer_idx(name)
    if block_id is not None:
        resolved_block = block_id
    elif resolved_layer is not None:
        resolved_block = f"L{resolved_layer:03d}"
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
        param_name=param_name,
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


def _is_non_linear_router(mod_name: str, submod: Any) -> bool:
    """Detect transformers 5.x non-`nn.Linear` MoE Router modules (e.g. `*TopKRouter`)."""
    cls_name = type(submod).__name__.lower()
    leaf = mod_name.lower().rsplit(".", 1)[-1]
    if "router" in cls_name or leaf in ("router", "shared_expert_gate"):
        weight = getattr(submod, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return True
    return False


class ModelGraphIntrospector:
    """Inspects LLM structure directly from an `nn.Module`, `.safetensors` headers, or tensor shapes."""

    def __init__(self, vllm_fused_grouping: bool = True) -> None:
        self.vllm_fused_grouping = vllm_fused_grouping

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
                    shape = [int(d) for d in submod.weight.shape]
                    break
            if (
                matched_type is None
                and type(submod).__name__ == "Conv1D"
                and hasattr(submod, "weight")
                and submod.weight.ndim == 2
            ):
                # HuggingFace GPT-2 Conv1D stores weights transposed [in_features, out_features].
                matched_type = "Linear"
                shape = [int(submod.weight.shape[1]), int(submod.weight.shape[0])]
            elif matched_type is None and _is_non_linear_router(mod_name, submod):
                matched_type = "Linear"
                shape = [int(d) for d in submod.weight.shape]

            if matched_type is not None and shape is not None:
                role = classify_target_role(mod_name, shape, cfg, arch_family=arch_family)
                if _is_non_linear_router(mod_name, submod):
                    role = "moe_router"
                _register_target(
                    _make_target(mod_name, shape, role, matched_type, param_name="weight"),
                    submod.weight,
                )

            # Direct parameters: 3D fused MoE weights & Mamba SSM raw parameters
            for param_name, param in submod.named_parameters(recurse=False):
                fqn = f"{mod_name}.{param_name}" if mod_name else param_name
                if fqn in seen_names or mod_name in seen_names:
                    continue
                if param.ndim == 3 and (
                    param_name in _FUSED_EXPERT_PARAM_NAMES
                    or (param_name == "weight" and mod_name.rsplit(".", 1)[-1] in _FUSED_EXPERT_PARAM_NAMES)
                ):
                    target_name = mod_name if param_name == "weight" else fqn
                    _register_target(
                        _make_target(
                            target_name,
                            [int(d) for d in param.shape],
                            "moe_expert",
                            "FusedExpert",
                            param_name=param_name,
                        ),
                        param,
                    )
                elif param_name in _SSM_RAW_PARAM_NAMES:
                    _register_target(
                        _make_target(
                            fqn,
                            [int(d) for d in param.shape],
                            "ssm",
                            "Param",
                            param_name=param_name,
                        ),
                        param,
                    )

        # Unique total & non-target parameter counts (respecting tied weights).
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
        is_gpt2_conv1d = str(cfg.get("model_type") or "").lower() == "gpt2"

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

                if len(shape) == 3 and "conv1d" in mod_leaf:
                    role = classify_target_role(mod_name, shape, cfg, arch_family=arch_family)
                    targets.append(_make_target(mod_name, shape, role, "Conv1d", param_name="weight"))
                elif len(shape) == 3 and (
                    mod_leaf in _FUSED_EXPERT_PARAM_NAMES
                    or "experts" in [p.lower() for p in parts]
                ):
                    targets.append(
                        _make_target(mod_name, shape, "moe_expert", "FusedExpert", param_name="weight")
                    )
                elif len(shape) == 2:
                    eff_shape = (
                        [shape[1], shape[0]]
                        if is_gpt2_conv1d and mod_leaf in _GPT2_CONV1D_LEAVES
                        else shape
                    )
                    role = classify_target_role(mod_name, eff_shape, cfg, arch_family=arch_family)
                    if role == "embed":
                        targets.append(
                            _make_target(mod_name, eff_shape, "embed", "Embedding", param_name="weight")
                        )
                    else:
                        targets.append(
                            _make_target(mod_name, eff_shape, role, "Linear", param_name="weight")
                        )
                else:
                    non_target_params += numel
            elif len(shape) == 3 and leaf in _FUSED_EXPERT_PARAM_NAMES:
                targets.append(
                    _make_target(name, shape, "moe_expert", "FusedExpert", param_name=leaf)
                )
            elif leaf in _SSM_RAW_PARAM_NAMES:
                targets.append(_make_target(name, shape, "ssm", "Param", param_name=leaf))
            else:
                non_target_params += numel

        # Normalize tied lm_head if config declares tie_word_embeddings=True and lm_head was omitted.
        if cfg.get("tie_word_embeddings") and not any(t.role == "lm_head" for t in targets):
            embed_target = next((t for t in targets if t.role == "embed"), None)
            if embed_target is not None:
                tied_head = _make_target(
                    "lm_head",
                    list(embed_target.shape),
                    "lm_head",
                    "Linear",
                    param_name="weight",
                )
                tied_head.extra["tied_to"] = embed_target.name
                targets.append(tied_head)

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
                "(install `autoamq[torch]`), or a local directory with '.safetensors' headers."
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
        if self.vllm_fused_grouping:
            self._apply_vllm_grouping(targets)
        else:
            for target in targets:
                target.co_assign_group_id = None

        unique_target_sum = sum(t.param_count for t in targets if not t.extra.get("tied_to"))
        computed_total = (
            total_params if total_params is not None else (unique_target_sum + non_target_params)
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
        )
        metadata.fingerprint = compute_model_fingerprint(metadata)
        return metadata

    def _apply_vllm_grouping(self, targets: list[QuantTarget]) -> None:
        """Assign vLLM co-assignment group IDs onto `targets` in-place."""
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

        for group_id, members in candidates.items():
            if group_id in require_multi_member and len(members) < 2:
                continue
            for member in members:
                member.co_assign_group_id = group_id

    def _classify_vllm_group(self, target: QuantTarget) -> tuple[str | None, bool]:
        """Return `(group_id, require_multiple_members)` for a target (`per_layer_moe`)."""
        layer_idx = target.layer_idx
        assert layer_idx is not None
        parts = [p for p in target.name.lower().split(".") if p]
        leaf = parts[-1]
        part_set = set(parts)

        if target.role == "attention" and leaf in ("q_proj", "k_proj", "v_proj", "wq", "wk", "wv"):
            return f"L{layer_idx:03d}_qkv", True

        is_shared = "shared_expert" in part_set or "shared_experts" in part_set
        if is_shared and leaf in ("gate_proj", "up_proj", "w1", "w3"):
            return f"L{layer_idx:03d}_shared_gate_up", True

        if target.role == "mlp" and not is_shared and leaf in ("gate_proj", "up_proj", "w1", "w3"):
            return f"L{layer_idx:03d}_gate_up", True

        if target.role == "moe_expert":
            is_w13 = leaf in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3")
            is_w2 = leaf in ("down_proj", "w2")
            if is_w13:
                return f"L{layer_idx:03d}_moe_w13", False
            if is_w2:
                return f"L{layer_idx:03d}_moe_w2", False

        return None, False


def _constraint_signature(rule: ConstraintRule) -> tuple[str, str | None, tuple[str, ...]]:
    return (
        rule.mode,
        rule.spec_id,
        tuple(sorted(rule.allowed_specs or ())),
    )


def remap_constraints_to_runtime_meta(
    constraints: dict[str, ConstraintRule],
    source_meta: ModelMetadata,
    runtime_meta: ModelMetadata,
) -> dict[str, ConstraintRule]:
    """Remap constraints authored against safetensors metadata onto a loaded `nn.Module` graph.

    Handles `transformers` 5.x layout shifts (e.g. unfused 2D disk keys
    `experts.0.gate_proj` / `block_sparse_moe.experts.0.w1` fused into runtime 3D
    `mlp.experts.gate_up_proj` / `down_proj`) by promoting unfused source target rules
    to their shared co-assignment group ID on the runtime graph. Unknown keys not
    present in either `source_meta` or `runtime_meta` are preserved so strict validation
    still flags user typos.
    """
    runtime_target_names = {t.name for t in runtime_meta.targets}
    runtime_groups = set(runtime_meta.co_assign_groups.keys())
    src_target_to_group = {
        t.name: t.co_assign_group_id for t in source_meta.targets if t.co_assign_group_id
    }
    src_target_names = {t.name for t in source_meta.targets}

    remapped: dict[str, ConstraintRule] = {}
    for key, rule in constraints.items():
        if key.startswith("re:") or key in runtime_target_names or key in runtime_groups:
            remapped[key] = rule
            continue
        group_id = src_target_to_group.get(key)
        if group_id and group_id in runtime_groups:
            existing = remapped.get(group_id)
            if existing is not None and _constraint_signature(existing) != _constraint_signature(rule):
                raise ValueError(
                    f"Conflicting constraints remapped to runtime co-assignment group '{group_id}' "
                    f"from '{key}': {existing.mode}({existing.spec_id or existing.allowed_specs}) "
                    f"vs {rule.mode}({rule.spec_id or rule.allowed_specs})."
                )
            remapped[group_id] = rule
            continue
        if key in src_target_names:
            # Unfused source-only target with no direct runtime equivalent; skip cleanly.
            continue
        # Preserve unknown/typo keys so ConstraintEngine(strict=True) rejects them.
        remapped[key] = rule
    return remapped
