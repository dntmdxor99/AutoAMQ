"""Safetensors block-level loader and On-the-Fly RTN proxy evaluator."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from autoamq_core.introspect import discover_safetensors_shards
from autoamq_core.ir.specs import QuantSpec
from autoamq_core.proxy.logits import TopKReferenceCache, compute_topk_jsd
from autoamq_core.proxy.rtn import rtn_fake_quant_activation, rtn_fake_quant_weight
from autoamq_core.proxy.scratch import SingleScratchBuffer


def _extract_tensor(output: Any, attr_name: str) -> torch.Tensor:
    """Extract primary tensor from a model/block output, attribute, or tuple."""
    if isinstance(output, torch.Tensor):
        return output
    attr = getattr(output, attr_name, None)
    if isinstance(attr, torch.Tensor):
        return attr
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Cannot extract '{attr_name}' tensor from output of type {type(output).__name__}."
    )


def _forward_model(model: nn.Module, batch: Any) -> Any:
    """Invoke a model with either a tensor input or keyword-arg dict/mapping."""
    if isinstance(batch, dict):
        return model(**batch)
    return model(batch)


class SafetensorsBlockLoader:
    """Loads a single decoder/SSM block's state dict on demand from HF safetensors files."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        self._weight_map: dict[str, Path] | None = None
        self._shards: list[Path] | None = None

        if index_path.is_file():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            raw_map = payload.get("weight_map", {})
            self._weight_map = {k: self.model_dir / v for k, v in raw_map.items()}
        else:
            self._shards = discover_safetensors_shards(self.model_dir)

    def list_keys(self, prefix: str | None = None) -> list[str]:
        """Return tensor keys in the checkpoint, optionally filtered by block prefix."""
        from safetensors import safe_open

        if self._weight_map is not None:
            keys = list(self._weight_map.keys())
        else:
            assert self._shards is not None
            keys = []
            for shard_path in self._shards:
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    keys.extend(f.keys())

        if not prefix:
            return keys
        dot_prefix = prefix if prefix.endswith(".") else f"{prefix}."
        return [k for k in keys if k == prefix or k.startswith(dot_prefix)]

    def load_block_state_dict(
        self,
        prefix: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        strip_prefix: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Load only tensors belonging to `prefix` from disk using `safetensors.safe_open`."""
        from safetensors import safe_open

        dot_prefix = prefix if prefix.endswith(".") else f"{prefix}."
        matching_keys = self.list_keys(prefix)
        if not matching_keys:
            return {}

        dev_str = str(device)
        by_shard: dict[Path, list[str]] = {}
        if self._weight_map is not None:
            for key in matching_keys:
                by_shard.setdefault(self._weight_map[key], []).append(key)
        else:
            assert self._shards is not None
            if len(self._shards) == 1:
                by_shard[self._shards[0]] = matching_keys
            else:
                matching_set = set(matching_keys)
                for shard_path in self._shards:
                    with safe_open(str(shard_path), framework="pt", device=dev_str) as f:
                        shard_keys = [k for k in f.keys() if k in matching_set]
                    if shard_keys:
                        by_shard[shard_path] = shard_keys

        result: dict[str, torch.Tensor] = {}
        for shard_path, shard_keys in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device=dev_str) as f:
                for key in shard_keys:
                    tensor = f.get_tensor(key)
                    if dtype is not None:
                        tensor = tensor.to(dtype=dtype)
                    out_key = (
                        key[len(dot_prefix) :]
                        if strip_prefix and key.startswith(dot_prefix)
                        else key
                    )
                    result[out_key] = tensor

        return result


class _HookManager:
    """Temporarily swaps module weights via SingleScratchBuffer without mutating base tensors."""

    def __init__(
        self,
        root_module: nn.Module,
        target_assignments: dict[str, str],
        catalog: dict[str, QuantSpec],
        scratch_buffer: SingleScratchBuffer,
        skipped_targets: set[str] | None = None,
    ) -> None:
        self.handles: list[Any] = []
        self._scratch_buffer = scratch_buffer
        self._active_originals: dict[tuple[int, str], tuple[nn.Module, str, Any]] = {}
        self._attach(
            root_module,
            target_assignments,
            catalog,
            skipped_targets=skipped_targets or set(),
        )

    def _make_hooks(
        self,
        bound_specs: list[tuple[str, QuantSpec]],
        bound_act_spec: QuantSpec | None,
        single_scratch: bool,
    ) -> tuple[Callable[..., Any], Callable[..., Any]]:
        def pre_hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            for p_name, spec in bound_specs:
                orig_param = module._parameters.get(p_name)
                if orig_param is None:
                    continue
                self._active_originals.setdefault(
                    (id(module), p_name), (module, p_name, orig_param)
                )
                scratch = (
                    self._scratch_buffer.get_buffer(
                        orig_param.shape, orig_param.dtype, orig_param.device
                    )
                    if single_scratch
                    else None
                )
                module._parameters[p_name] = rtn_fake_quant_weight(  # type: ignore[assignment]
                    orig_param.data, spec, out=scratch
                )

            if bound_act_spec is not None and args and isinstance(args[0], torch.Tensor):
                q_x = rtn_fake_quant_activation(args[0], bound_act_spec)
                return (q_x, *args[1:])
            return None

        def post_hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
            for p_name, _ in bound_specs:
                saved = self._active_originals.pop((id(module), p_name), None)
                if saved is not None:
                    saved[0]._parameters[saved[1]] = saved[2]
            return output

        return pre_hook, post_hook

    def _attach(
        self,
        root_module: nn.Module,
        target_assignments: dict[str, str],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str],
    ) -> None:
        name_to_mod = dict(root_module.named_modules())
        mod_param_specs: dict[str, tuple[nn.Module, list[tuple[str, QuantSpec]]]] = {}

        for target_name, spec_id in target_assignments.items():
            if target_name in skipped_targets:
                continue
            if spec_id not in catalog:
                raise KeyError(f"Unknown QuantSpec '{spec_id}' for target '{target_name}'.")
            spec = catalog[spec_id]
            if spec.is_unquantized:
                continue

            mod = name_to_mod.get(target_name)
            if mod is not None and "weight" in mod._parameters and mod._parameters["weight"] is not None:
                mod_param_specs.setdefault(target_name, (mod, []))[1].append(("weight", spec))
                continue

            parent_name, _, param_name = target_name.rpartition(".")
            parent_mod = name_to_mod.get(parent_name) if parent_name or "" in name_to_mod else None
            if (
                parent_mod is not None
                and param_name in parent_mod._parameters
                and parent_mod._parameters[param_name] is not None
            ):
                mod_param_specs.setdefault(parent_name, (parent_mod, []))[1].append(
                    (param_name, spec)
                )

        for _, (mod, param_specs) in mod_param_specs.items():
            if not any(mod._parameters.get(p_name) is not None for p_name, _ in param_specs):
                continue

            act_spec = next((s for _, s in param_specs if s.act_dtype != "none"), None)
            is_leaf = not any(True for _ in mod.children())
            use_single_scratch = is_leaf and len(param_specs) == 1

            pre_fn, post_fn = self._make_hooks(param_specs, act_spec, use_single_scratch)
            self.handles.append(mod.register_forward_pre_hook(pre_fn))
            self.handles.append(mod.register_forward_hook(post_fn))

    def cleanup(self) -> None:
        """Restore any remaining original parameters and remove all registered hooks."""
        for module, p_name, orig_param in list(self._active_originals.values()):
            module._parameters[p_name] = orig_param
        self._active_originals.clear()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class OnTheFlyProxyEvaluator:
    """Evaluates mixed-precision candidates using On-the-Fly RTN and Top-K JSD."""

    def __init__(
        self,
        scratch_buffer: SingleScratchBuffer | None = None,
        top_k: int = 256,
    ) -> None:
        self.scratch_buffer = scratch_buffer or SingleScratchBuffer()
        self.top_k = top_k

    @torch.no_grad()
    def extract_reference(
        self,
        model: nn.Module,
        calib_inputs: list[Any],
        top_k: int | None = None,
    ) -> TopKReferenceCache:
        """Extract Top-K reference probability caches once from the unquantized model."""
        if not calib_inputs:
            raise ValueError("calib_inputs must contain at least one calibration batch.")
        k = top_k if top_k is not None else self.top_k
        was_training = model.training
        model.eval()
        caches: list[TopKReferenceCache] = []
        try:
            for batch in calib_inputs:
                logits = _extract_tensor(_forward_model(model, batch), "logits")
                caches.append(TopKReferenceCache.from_logits(logits, top_k=k))
        finally:
            model.train(was_training)
        return TopKReferenceCache.from_batches(caches)

    @torch.no_grad()
    def evaluate_single(
        self,
        model: nn.Module,
        calib_inputs: list[Any],
        ref_cache: TopKReferenceCache,
        target_assignments: dict[str, str],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str] | None = None,
    ) -> float:
        """Evaluate one candidate assignment via temporary RTN hooks and return mean Top-K JSD."""
        if not calib_inputs:
            raise ValueError("calib_inputs must contain at least one calibration batch.")

        was_training = model.training
        model.eval()
        hooks = _HookManager(
            model,
            target_assignments,
            catalog,
            self.scratch_buffer,
            skipped_targets=skipped_targets,
        )
        jsds: list[float] = []
        try:
            for idx, batch in enumerate(calib_inputs):
                logits = _extract_tensor(_forward_model(model, batch), "logits")
                jsds.append(compute_topk_jsd(ref_cache.get_batch(idx), logits))
        finally:
            hooks.cleanup()
            model.train(was_training)
        return sum(jsds) / len(jsds)

    @torch.no_grad()
    def evaluate_candidates_streaming(
        self,
        blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]]]],
        initial_hidden_states: list[torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        ref_cache: TopKReferenceCache,
        candidates: list[dict[str, str]],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str] | None = None,
    ) -> list[float]:
        """Evaluate M candidates via Block-wise Multi-Candidate Streaming."""
        if not candidates:
            return []
        if not initial_hidden_states:
            raise ValueError("initial_hidden_states must contain at least one calibration tensor.")

        skip_set = skipped_targets or set()
        num_calib = len(initial_hidden_states)
        candidate_states: list[list[torch.Tensor]] = [list(initial_hidden_states) for _ in candidates]

        for block_prefix, block_module, weight_loader_fn in blocks:
            was_training = block_module.training
            block_module.eval()

            orig_snapshots: list[tuple[nn.Module, dict[str, Any], dict[str, Any]]] = [
                (m, dict(m._parameters), dict(m._buffers)) for m in block_module.modules()
            ]
            try:
                raw_state = weight_loader_fn()
                dot_prefix = f"{block_prefix}." if block_prefix else ""
                norm_state = {
                    (k[len(dot_prefix) :] if dot_prefix and k.startswith(dot_prefix) else k): v
                    for k, v in raw_state.items()
                }
                if norm_state:
                    block_module.load_state_dict(norm_state, strict=False, assign=True)

                valid_names = {n for n, _ in block_module.named_modules()} | {
                    n for n, _ in block_module.named_parameters()
                }

                grouped: dict[tuple[tuple[str, str], ...], list[tuple[int, dict[str, str]]]] = {}
                for c_idx, cand in enumerate(candidates):
                    local_assign: dict[str, str] = {}
                    for k, spec_id in cand.items():
                        if k in skip_set:
                            continue
                        if dot_prefix and k.startswith(dot_prefix):
                            rel = k[len(dot_prefix) :]
                            if rel in valid_names:
                                local_assign[rel] = spec_id
                        elif k == block_prefix and "" in valid_names:
                            local_assign[""] = spec_id
                        elif k in valid_names:
                            local_assign[k] = spec_id
                    grouped.setdefault(tuple(sorted(local_assign.items())), []).append(
                        (c_idx, local_assign)
                    )

                for group_items in grouped.values():
                    hooks = _HookManager(
                        block_module, group_items[0][1], catalog, self.scratch_buffer
                    )
                    try:
                        for t in range(num_calib):
                            if len(group_items) > 1:
                                shapes = {
                                    tuple(candidate_states[c_idx][t].shape)
                                    for c_idx, _ in group_items
                                }
                                if len(shapes) == 1:
                                    batched = torch.cat(
                                        [candidate_states[c_idx][t] for c_idx, _ in group_items],
                                        dim=0,
                                    )
                                    try:
                                        batched_out = _extract_tensor(
                                            block_module(batched), "last_hidden_state"
                                        )
                                        if batched_out.shape[0] == batched.shape[0]:
                                            chunks = batched_out.chunk(len(group_items), dim=0)
                                            for (c_idx, _), chunk in zip(group_items, chunks):
                                                candidate_states[c_idx][t] = chunk
                                            continue
                                    except RuntimeError:
                                        pass
                            for c_idx, _ in group_items:
                                h_in = candidate_states[c_idx][t]
                                candidate_states[c_idx][t] = _extract_tensor(
                                    block_module(h_in), "last_hidden_state"
                                )
                    finally:
                        hooks.cleanup()
            finally:
                for mod, params, buffers in orig_snapshots:
                    mod._parameters.clear()
                    mod._parameters.update(params)
                    mod._buffers.clear()
                    mod._buffers.update(buffers)
                block_module.train(was_training)

        scores: list[float] = []
        for c_idx in range(len(candidates)):
            batch_jsds: list[float] = []
            for t in range(num_calib):
                logits = _extract_tensor(lm_head_fn(candidate_states[c_idx][t]), "logits")
                batch_jsds.append(compute_topk_jsd(ref_cache.get_batch(t), logits))
            scores.append(sum(batch_jsds) / len(batch_jsds))
        return scores
