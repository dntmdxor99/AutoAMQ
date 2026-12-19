"""Block-wise Streaming On-the-Fly RTN Proxy Evaluator with Per-Layer Catcher and Fixed Wave."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from autoamq.graph import discover_safetensors_shards
from autoamq.ir.specs import QuantSpec
from autoamq.proxy.logits import TopKReferenceCache, compute_topk_jsd
from autoamq.proxy.rtn import rtn_fake_quant_activation, rtn_fake_quant_weight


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


def _tree_to_device(obj: Any, device: torch.device | str, clone: bool = False) -> Any:
    """Recursively move tensors in nested tuples/lists/dicts to `device`."""
    if isinstance(obj, torch.Tensor):
        out = obj.detach().to(device=device)
        return out.clone() if clone else out
    if isinstance(obj, tuple):
        return tuple(_tree_to_device(x, device, clone=clone) for x in obj)
    if isinstance(obj, list):
        return [_tree_to_device(x, device, clone=clone) for x in obj]
    if isinstance(obj, dict):
        return {k: _tree_to_device(v, device, clone=clone) for k, v in obj.items()}
    return obj


def _forward_model(model: nn.Module, batch: Any) -> Any:
    """Invoke a model with tensor or dict input, passing `use_cache=False` when supported."""
    sig_params = inspect.signature(model.forward).parameters
    accepts_use_cache = "use_cache" in sig_params
    if isinstance(batch, dict):
        kwargs = dict(batch)
        if accepts_use_cache and "use_cache" not in kwargs:
            kwargs["use_cache"] = False
        return model(**kwargs)
    if accepts_use_cache:
        return model(batch, use_cache=False)
    return model(batch)


@dataclass
class LayerCallTemplate:
    """Captured per-block call signature `(extra_args, kwargs)` for a single calibration batch."""

    hidden_kwarg_name: str | None = None
    extra_args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class CapturedStreamingContext:
    """Phase 0 capture output: Top-K reference cache, initial `h_0`, per-layer templates, and blocks."""

    ref_cache: TopKReferenceCache
    initial_hidden_states: list[torch.Tensor]
    block_prefixes: list[str]
    block_modules: list[nn.Module]
    layer_templates: list[list[LayerCallTemplate]]
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor]


def _resolve_model_blocks_and_head(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Module]], Callable[[torch.Tensor], torch.Tensor]] | None:
    """Auto-discover decoder/SSM `ModuleList` blocks and final `(norm -> lm_head)` tail."""
    # Common HF CausalLM layouts: model.layers (Llama/Qwen/Mistral/Mixtral), transformer.h (GPT-2),
    # backbone.layers (Mamba/FalconMamba), gpt_neox.layers, or direct .layers/.blocks.
    container_candidates = (
        ("model", "layers", ("norm",)),
        ("transformer", "h", ("ln_f", "norm_f")),
        ("backbone", "layers", ("norm_f", "norm")),
        ("gpt_neox", "layers", ("final_layer_norm",)),
        ("", "layers", ("norm", "norm_f")),
        ("", "blocks", ("norm", "norm_f")),
    )

    found_blocks: list[tuple[str, nn.Module]] | None = None
    norm_mod: nn.Module | None = None

    for parent_attr, list_attr, norm_attrs in container_candidates:
        parent = getattr(model, parent_attr, None) if parent_attr else model
        if parent is None:
            continue
        block_list = getattr(parent, list_attr, None)
        if isinstance(block_list, nn.ModuleList) and len(block_list) > 0:
            prefix_base = f"{parent_attr}.{list_attr}" if parent_attr else list_attr
            found_blocks = [(f"{prefix_base}.{i}", blk) for i, blk in enumerate(block_list)]
            for n_attr in norm_attrs:
                cand_norm = getattr(parent, n_attr, None)
                if isinstance(cand_norm, nn.Module):
                    norm_mod = cand_norm
                    break
            break

    if not found_blocks:
        return None

    lm_head_mod: nn.Module | None = None
    for head_attr in ("lm_head", "embed_out", "head"):
        cand = getattr(model, head_attr, None)
        if isinstance(cand, nn.Module):
            lm_head_mod = cand
            break

    if lm_head_mod is None:
        return None

    def _lm_head_fn(h: torch.Tensor) -> torch.Tensor:
        head_param = next(lm_head_mod.parameters(), None)
        head_device = head_param.device if head_param is not None else h.device
        out = h.to(device=head_device)
        if norm_mod is not None:
            norm_param = next(norm_mod.parameters(), None)
            if norm_param is not None:
                out = out.to(device=norm_param.device)
            out = norm_mod(out)
        if head_param is not None:
            out = out.to(device=head_param.device, dtype=head_param.dtype)
        return lm_head_mod(out)

    return found_blocks, _lm_head_fn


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
    """Non-destructive ephemeral On-the-Fly RTN QDQ hooks for `nn.Linear` and 3D MoE params.

    - Never mutates `orig_param.data`; binds an ephemeral QDQ tensor before forward and
      unconditionally restores the original `nn.Parameter` in post-hook and `cleanup()`.
    - Uses `with_kwargs=True` so keyword-argument activation inputs (`hidden_states=...`
      or `input=...`) are also fake-quantized.
    """

    def __init__(
        self,
        root_module: nn.Module,
        target_assignments: dict[str, str],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str] | None = None,
        strict_match: bool = False,
    ) -> None:
        self.handles: list[Any] = []
        self._active_originals: dict[tuple[int, str], tuple[nn.Module, str, Any]] = {}
        self.requested_quant_targets: int = 0
        self.matched_quant_targets: int = 0
        self.unmatched_quant_targets: list[str] = []
        self._attach(
            root_module,
            target_assignments,
            catalog,
            skipped_targets=skipped_targets or set(),
        )
        if strict_match and self.requested_quant_targets > 0 and self.matched_quant_targets == 0:
            self.cleanup()
            sample = ", ".join(self.unmatched_quant_targets[:5])
            raise RuntimeError(
                f"On-the-Fly RTN hook matched 0/{self.requested_quant_targets} quantized targets "
                f"on {type(root_module).__name__} (unmatched examples: {sample}). "
                "This typically indicates a target-name mismatch between safetensors metadata "
                "and the loaded PyTorch runtime module (e.g. transformers 5.x fused 3D MoE experts)."
            )

    def _make_hooks(
        self,
        bound_specs: list[tuple[str, QuantSpec]],
        bound_act_spec: QuantSpec | None,
    ) -> tuple[Callable[..., Any], Callable[..., Any]]:
        def pre_hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
            for p_name, spec in bound_specs:
                orig_param = module._parameters.get(p_name)
                if orig_param is None:
                    continue
                self._active_originals.setdefault(
                    (id(module), p_name), (module, p_name, orig_param)
                )
                module._parameters[p_name] = rtn_fake_quant_weight(  # type: ignore[assignment]
                    orig_param.data, spec
                )

            if bound_act_spec is not None:
                if args and isinstance(args[0], torch.Tensor):
                    q_x = rtn_fake_quant_activation(args[0], bound_act_spec)
                    return (q_x, *args[1:]), kwargs
                for kw_name in ("input", "hidden_states", "x"):
                    if kw_name in kwargs and isinstance(kwargs[kw_name], torch.Tensor):
                        new_kwargs = dict(kwargs)
                        new_kwargs[kw_name] = rtn_fake_quant_activation(
                            kwargs[kw_name], bound_act_spec
                        )
                        return args, new_kwargs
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

            self.requested_quant_targets += 1
            mod = name_to_mod.get(target_name)
            if mod is not None and "weight" in mod._parameters and mod._parameters["weight"] is not None:
                mod_param_specs.setdefault(target_name, (mod, []))[1].append(("weight", spec))
                self.matched_quant_targets += 1
                continue

            parent_name, _, param_name = target_name.rpartition(".")
            parent_mod = name_to_mod.get(parent_name) if (parent_name or "" in name_to_mod) else None
            if (
                parent_mod is not None
                and param_name in parent_mod._parameters
                and parent_mod._parameters[param_name] is not None
            ):
                mod_param_specs.setdefault(parent_name, (parent_mod, []))[1].append(
                    (param_name, spec)
                )
                self.matched_quant_targets += 1
            else:
                self.unmatched_quant_targets.append(target_name)

        for _, (mod, param_specs) in mod_param_specs.items():
            if not any(mod._parameters.get(p_name) is not None for p_name, _ in param_specs):
                continue

            act_spec = next((s for _, s in param_specs if s.act_dtype != "none"), None)
            pre_fn, post_fn = self._make_hooks(param_specs, act_spec)
            self.handles.append(mod.register_forward_pre_hook(pre_fn, with_kwargs=True))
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
    """Evaluates mixed-precision candidates via non-destructive On-the-Fly RTN and Block Streaming."""

    def __init__(
        self,
        top_k: int = 256,
        candidate_wave_size: int = 8,
    ) -> None:
        if candidate_wave_size <= 0:
            raise ValueError(f"candidate_wave_size must be positive, got {candidate_wave_size}.")
        self.top_k = top_k
        self.candidate_wave_size = candidate_wave_size

    @torch.inference_mode()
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

    @torch.inference_mode()
    def capture_reference_and_layers(
        self,
        model: nn.Module,
        calib_inputs: list[Any],
        top_k: int | None = None,
    ) -> CapturedStreamingContext | None:
        """Phase 0 Per-Layer Catcher: capture reference logits, initial `h_0`, and per-block kwargs.

        Returns `None` if `model` does not expose a recognizable decoder block list + LM head.
        """
        if not calib_inputs:
            raise ValueError("calib_inputs must contain at least one calibration batch.")
        resolved = _resolve_model_blocks_and_head(model)
        if resolved is None:
            return None

        blocks, lm_head_fn = resolved
        k = top_k if top_k is not None else self.top_k
        num_blocks = len(blocks)
        layer_templates: list[list[LayerCallTemplate]] = [[] for _ in range(num_blocks)]
        initial_hidden_states: list[torch.Tensor] = []
        caches: list[TopKReferenceCache] = []

        handles: list[Any] = []
        for blk_idx, (_, blk_mod) in enumerate(blocks):
            def _make_catcher(idx: int) -> Callable[..., Any]:
                def _catcher(
                    _mod: nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                ) -> None:
                    hidden_kwarg_name: str | None = None
                    if args and isinstance(args[0], torch.Tensor):
                        h_tensor = args[0]
                        extra_args = _tree_to_device(args[1:], "cpu", clone=True)
                        clean_kwargs = _tree_to_device(kwargs, "cpu", clone=True)
                    elif "hidden_states" in kwargs and isinstance(
                        kwargs["hidden_states"], torch.Tensor
                    ):
                        hidden_kwarg_name = "hidden_states"
                        h_tensor = kwargs["hidden_states"]
                        extra_args = _tree_to_device(args, "cpu", clone=True)
                        clean_kwargs = _tree_to_device(
                            {kk: vv for kk, vv in kwargs.items() if kk != "hidden_states"},
                            "cpu",
                            clone=True,
                        )
                    else:
                        raise TypeError(
                            f"Per-Layer Catcher could not locate hidden_states tensor for block {idx}."
                        )

                    if idx == 0:
                        initial_hidden_states.append(h_tensor.detach().to("cpu").clone())
                    layer_templates[idx].append(
                        LayerCallTemplate(
                            hidden_kwarg_name=hidden_kwarg_name,
                            extra_args=extra_args,
                            kwargs=clean_kwargs,
                        )
                    )

                return _catcher

            handles.append(blk_mod.register_forward_pre_hook(_make_catcher(blk_idx), with_kwargs=True))

        was_training = model.training
        model.eval()
        try:
            for batch in calib_inputs:
                logits = _extract_tensor(_forward_model(model, batch), "logits")
                caches.append(TopKReferenceCache.from_logits(logits, top_k=k))
        finally:
            for h in handles:
                h.remove()
            model.train(was_training)

        if len(initial_hidden_states) != len(calib_inputs):
            return None

        return CapturedStreamingContext(
            ref_cache=TopKReferenceCache.from_batches(caches),
            initial_hidden_states=initial_hidden_states,
            block_prefixes=[prefix for prefix, _ in blocks],
            block_modules=[mod for _, mod in blocks],
            layer_templates=layer_templates,
            lm_head_fn=lm_head_fn,
        )

    @torch.inference_mode()
    def evaluate_single(
        self,
        model: nn.Module,
        calib_inputs: list[Any],
        ref_cache: TopKReferenceCache,
        target_assignments: dict[str, str],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str] | None = None,
    ) -> float:
        """Evaluate one candidate via non-destructive RTN hooks and return mean Top-K JSD."""
        if not calib_inputs:
            raise ValueError("calib_inputs must contain at least one calibration batch.")

        was_training = model.training
        model.eval()
        hooks = _HookManager(
            model,
            target_assignments,
            catalog,
            skipped_targets=skipped_targets,
            strict_match=True,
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

    @torch.inference_mode()
    def evaluate_candidates_streaming(
        self,
        blocks: Sequence[tuple[str, nn.Module, Callable[[], dict[str, torch.Tensor]] | None]],
        initial_hidden_states: list[torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        ref_cache: TopKReferenceCache,
        candidates: list[dict[str, str]],
        catalog: dict[str, QuantSpec],
        skipped_targets: set[str] | None = None,
        layer_templates: Sequence[Sequence[LayerCallTemplate]] | None = None,
        candidate_wave_size: int | None = None,
    ) -> list[float]:
        """Evaluate M candidates via Fixed-Wave Block-wise Streaming (End-to-End Propagated).

        For each wave of `candidate_wave_size` candidates:
        1. Clones `h_0` independently per candidate (`h_wave[m] = h_0.clone()`).
        2. Iterates Block `i = 0 .. N-1`, loading original BF16 weights once per block.
        3. Evaluates each candidate sequentially with Per-Layer Catcher `(extra_args, kwargs)`
           and non-destructive ephemeral QDQ hooks.
        """
        if not candidates:
            return []
        if not initial_hidden_states:
            raise ValueError("initial_hidden_states must contain at least one calibration tensor.")

        skip_set = skipped_targets or set()
        wave_size = candidate_wave_size or self.candidate_wave_size
        num_calib = len(initial_hidden_states)
        all_scores: list[float] = []

        for wave_start in range(0, len(candidates), wave_size):
            wave_cands = candidates[wave_start : wave_start + wave_size]
            # Independent clone per candidate prevents in-place contamination across candidates.
            wave_states: list[list[torch.Tensor]] = [
                [h0.detach().clone() for h0 in initial_hidden_states]
                for _ in wave_cands
            ]
            requested_counts = [
                sum(
                    1
                    for k, spec_id in cand.items()
                    if k not in skip_set
                    and spec_id in catalog
                    and not catalog[spec_id].is_unquantized
                )
                for cand in wave_cands
            ]
            matched_counts = [0] * len(wave_cands)

            for block_idx, (block_prefix, block_module, weight_loader_fn) in enumerate(blocks):
                was_training = block_module.training
                block_module.eval()

                orig_snapshots: list[tuple[nn.Module, dict[str, Any], dict[str, Any]]] | None = None
                try:
                    if weight_loader_fn is not None:
                        orig_snapshots = [
                            (m, dict(m._parameters), dict(m._buffers))
                            for m in block_module.modules()
                        ]
                        raw_state = weight_loader_fn()
                        dot_prefix = f"{block_prefix}." if block_prefix else ""
                        norm_state = {
                            (
                                k[len(dot_prefix) :]
                                if dot_prefix and k.startswith(dot_prefix)
                                else k
                            ): v
                            for k, v in raw_state.items()
                        }
                        if norm_state:
                            block_module.load_state_dict(norm_state, strict=False, assign=True)

                    dot_prefix = f"{block_prefix}." if block_prefix else ""
                    valid_names = {n for n, _ in block_module.named_modules()} | {
                        n for n, _ in block_module.named_parameters()
                    }
                    first_param = next(block_module.parameters(), None)
                    block_device = (
                        first_param.device
                        if first_param is not None
                        else initial_hidden_states[0].device
                    )

                    block_templates = (
                        layer_templates[block_idx]
                        if layer_templates is not None and block_idx < len(layer_templates)
                        else None
                    )

                    for c_idx, cand in enumerate(wave_cands):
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

                        hooks = _HookManager(block_module, local_assign, catalog)
                        matched_counts[c_idx] += hooks.matched_quant_targets
                        try:
                            for t in range(num_calib):
                                h_in = wave_states[c_idx][t].to(device=block_device)
                                tpl = (
                                    block_templates[t]
                                    if block_templates is not None and t < len(block_templates)
                                    else None
                                )
                                if tpl is not None:
                                    extra_args = _tree_to_device(tpl.extra_args, block_device)
                                    call_kwargs = _tree_to_device(tpl.kwargs, block_device)
                                    if tpl.hidden_kwarg_name:
                                        call_kwargs[tpl.hidden_kwarg_name] = h_in
                                        raw_out = block_module(*extra_args, **call_kwargs)
                                    else:
                                        raw_out = block_module(h_in, *extra_args, **call_kwargs)
                                else:
                                    raw_out = block_module(h_in)

                                h_out = _extract_tensor(raw_out, "last_hidden_state")
                                wave_states[c_idx][t] = h_out.detach().to("cpu")
                        finally:
                            hooks.cleanup()
                finally:
                    if orig_snapshots is not None:
                        for mod, params, buffers in orig_snapshots:
                            mod._parameters.clear()
                            mod._parameters.update(params)
                            mod._buffers.clear()
                            mod._buffers.update(buffers)
                    block_module.train(was_training)

            for c_idx in range(len(wave_cands)):
                if requested_counts[c_idx] > 0 and matched_counts[c_idx] == 0:
                    unmatched_sample = ", ".join(
                        k
                        for k, spec_id in wave_cands[c_idx].items()
                        if k not in skip_set
                        and spec_id in catalog
                        and not catalog[spec_id].is_unquantized
                    )[:240]
                    raise RuntimeError(
                        f"Block-wise streaming matched 0/{requested_counts[c_idx]} quantized targets "
                        f"across {len(blocks)} blocks (examples: {unmatched_sample}). "
                        "Ensure `model_meta` matches the loaded PyTorch runtime module graph."
                    )
                batch_jsds: list[float] = []
                for t in range(num_calib):
                    logits = _extract_tensor(lm_head_fn(wave_states[c_idx][t]), "logits")
                    batch_jsds.append(compute_topk_jsd(ref_cache.get_batch(t), logits))
                all_scores.append(sum(batch_jsds) / len(batch_jsds))

        return all_scores
