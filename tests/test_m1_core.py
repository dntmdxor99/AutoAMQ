"""M1 tests: IR strict validation, Config-first Introspector, Strict Constraints, VRAM Estimator, Hub."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError
from transformers import LlamaConfig, LlamaForCausalLM

from autoamq.constraints import ConstraintEngine
from autoamq.hub import (
    compute_model_fingerprint,
    load_quant_plan,
    merge_user_constraints,
    save_quant_plan,
    verify_fingerprint,
)
from autoamq.graph import (
    ModelGraphIntrospector,
    classify_target_role,
    detect_arch_family,
    discover_safetensors_shards,
    infer_model_structure,
)
from autoamq.ir import (
    BLACKWELL_OPTIN_SPECS,
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    QuantPlan,
    QuantSpec,
    QuantTarget,
    ServingConfig,
    get_preset_specs,
)
from autoamq.vram import VRAMEstimator


def test_quant_spec_validation_and_blackwell_optin() -> None:
    # Default catalog excludes Blackwell opt-in NVFP4 and removes vLLM-unsupported W2/W3
    default_specs = get_preset_specs()
    assert "w2a16_int_g64" not in PRESET_CATALOG
    assert "w3a16_int_g128" not in PRESET_CATALOG
    assert not (BLACKWELL_OPTIN_SPECS & set(default_specs.keys()))

    # Explicit opt-in selects nvfp4 / nvfp4a16
    optin = get_preset_specs(["nvfp4", "nvfp4a16", "w4a16_int_g128"])
    assert optin["nvfp4"].weight_group_size == 16
    assert optin["nvfp4"].global_scale_dtype == "fp32"
    assert optin["nvfp4"].act_dynamic == "local"
    assert optin["nvfp4a16"].act_dtype == "none"

    # Rejects invalid combos
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_int2", weight_dtype="int", weight_bits=2, weight_group_size=64)
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_bf16", weight_dtype="bf16", weight_bits=16, act_dtype="int", act_bits=8)
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_noscale", weight_dtype="int", weight_bits=4, scale_dtype=None)
    with pytest.raises(ValidationError):
        QuantSpec(id="bad_asym_fp", weight_dtype="fp", weight_bits=8, weight_symmetric=False, scale_dtype="fp32")


def test_quant_plan_invariants_and_no_co_assign_json_duplication(tmp_path: Path) -> None:
    t1 = QuantTarget(name="model.layers.0.self_attn.q_proj", layer_idx=0, role="attention", shape=[64, 64], co_assign_group_id="L000_qkv")
    t2 = QuantTarget(name="model.layers.0.self_attn.k_proj", layer_idx=0, role="attention", shape=[32, 64], co_assign_group_id="L000_qkv")
    meta = ModelMetadata(repo_id="test/tiny", targets=[t1, t2])
    assert meta.co_assign_groups == {"L000_qkv": [t1.name, t2.name]}

    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    plan = QuantPlan(recipe_id="test/plan", model=meta, quant_catalog=catalog)

    # co_assign_groups must NOT be serialized into JSON
    dumped = json.loads(plan.model_dump_json())
    assert "co_assign_groups" not in dumped["model"]

    # active_solution_id forbidden when pareto_frontier is empty
    with pytest.raises(ValidationError):
        QuantPlan(recipe_id="bad", model=meta, quant_catalog=catalog, active_solution_id="p_00")

    # Unknown spec in ParetoPoint rejected
    with pytest.raises(ValidationError):
        QuantPlan(
            recipe_id="bad",
            model=meta,
            quant_catalog=catalog,
            pareto_frontier=[
                ParetoPoint(id="p_00", avg_bpw=4.0, weight_gb=1.0, pred_jsd=0.01, assignments={"L000_qkv": "unknown_spec"})
            ],
            active_solution_id="p_00",
        )

    # merge_user_constraints re-validates via Pydantic (rejects unknown locked spec)
    with pytest.raises(ValidationError):
        merge_user_constraints(plan, {"L000_qkv": ConstraintRule(mode="lock", spec_id="does_not_exist")})

    # Round-trip save/load preserves derived co_assign_groups
    out = save_quant_plan(plan, tmp_path / "plan.amq.json")
    loaded = load_quant_plan(out)
    assert loaded.model.co_assign_groups == {"L000_qkv": [t1.name, t2.name]}


def test_detector_guards_phi_mixer_and_zero_state_size() -> None:
    # Phi-2 uses 'mixer' for attention/MLP and is Dense, NOT Hybrid
    assert detect_arch_family(
        {"model_type": "phi", "num_attention_heads": 32, "hidden_size": 2560},
        module_names=["model.layers.0.mixer.Wqkv", "model.layers.0.mixer.out_proj"],
    ) == "dense"
    # state_size=0 in config should NOT trigger SSM/Hybrid
    assert detect_arch_family(
        {"model_type": "llama", "num_attention_heads": 32, "state_size": 0},
        module_names=["model.layers.0.self_attn.q_proj"],
    ) == "dense"
    # Explicit hybrid layer_types works
    assert detect_arch_family(
        {"model_type": "jamba", "layer_types": ["mamba", "attention"], "num_attention_heads": 8}
    ) == "hybrid"
    # shared_expert_gate is classified as moe_router
    assert classify_target_role("model.layers.0.mlp.shared_expert_gate", [1, 2048]) == "moe_router"


def test_introspect_tf5_non_linear_moe_router_and_3d_weight() -> None:
    class FakeTopKRouter(nn.Module):
        """Simulates transformers 5.x non-nn.Linear MoE Router."""

        def __init__(self, num_experts: int, hidden: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(num_experts, hidden))

    class FakeMoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = FakeTopKRouter(4, 32)
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.randn(4, 64, 32))
            self.experts.down_proj = nn.Parameter(torch.randn(4, 32, 32))

    class FakeMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 32)
            self.layers = nn.ModuleList([FakeMoEBlock()])
            self.lm_head = nn.Linear(32, 64, bias=False)

    meta = ModelGraphIntrospector().introspect_from_module(
        FakeMoEModel(),
        repo_id="test/tf5-moe",
        config={"model_type": "mixtral", "num_local_experts": 4, "hidden_size": 32},
    )
    by_name = {t.name: t for t in meta.targets}
    assert "layers.0.router" in by_name
    assert by_name["layers.0.router"].role == "moe_router"
    assert "layers.0.experts.gate_up_proj" in by_name
    assert by_name["layers.0.experts.gate_up_proj"].module_type == "FusedExpert"
    assert by_name["layers.0.experts.gate_up_proj"].co_assign_group_id == "L000_moe_w13"

    # Also test state_shapes with `.weight` suffixed 3D fused expert tensors
    meta_shapes = ModelGraphIntrospector().introspect_from_state_shapes(
        {
            "model.embed_tokens.weight": [64, 32],
            "model.layers.0.mlp.gate.weight": [4, 32],
            "model.layers.0.mlp.experts.w1.weight": [4, 64, 32],
            "model.layers.0.mlp.experts.w2.weight": [4, 32, 64],
            "lm_head.weight": [64, 32],
        },
        repo_id="test/tf5-shapes",
        config={"model_type": "qwen3_moe", "num_experts": 4, "hidden_size": 32},
    )
    shapes_by_name = {t.name: t for t in meta_shapes.targets}
    assert shapes_by_name["model.layers.0.mlp.experts.w1"].module_type == "FusedExpert"
    assert shapes_by_name["model.layers.0.mlp.experts.w1"].co_assign_group_id == "L000_moe_w13"


def test_tied_weight_fingerprint_parity_on_real_llama(tmp_path: Path) -> None:
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(tmp_path, safe_serialization=True)
    assert len(discover_safetensors_shards(tmp_path)) >= 1

    introspector = ModelGraphIntrospector()
    meta_mod = introspector.introspect_from_module(model, repo_id="tiny-llama")
    meta_st = introspector.introspect_from_safetensors(tmp_path, repo_id="tiny-llama")

    assert meta_mod.fingerprint == meta_st.fingerprint
    assert compute_model_fingerprint(meta_mod) == compute_model_fingerprint(meta_st)
    plan = QuantPlan(recipe_id="test/tied", model=meta_st, quant_catalog=get_preset_specs(["bf16"]))
    assert verify_fingerprint(plan, meta_mod) is True


def test_strict_constraint_engine_conflicts_typos_and_priority() -> None:
    targets = [
        QuantTarget(name="model.embed_tokens", role="embed", module_type="Embedding", shape=[128, 64]),
        QuantTarget(name="model.layers.0.self_attn.q_proj", layer_idx=0, role="attention", shape=[64, 64], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.self_attn.k_proj", layer_idx=0, role="attention", shape=[32, 64], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.self_attn.v_proj", layer_idx=0, role="attention", shape=[32, 64], co_assign_group_id="L000_qkv"),
        QuantTarget(name="model.layers.0.mlp.down_proj", layer_idx=0, role="mlp", shape=[64, 128]),
        QuantTarget(name="lm_head", role="lm_head", shape=[128, 64]),
    ]
    meta = ModelMetadata(repo_id="test/strict", targets=targets)
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    engine = ConstraintEngine(catalog=catalog)

    # Conflicting constraints within the same CoAssignmentGroup -> ValueError
    with pytest.raises(ValueError, match="Conflicting user constraints"):
        engine.resolve(
            meta,
            user_constraints={
                "model.layers.0.self_attn.q_proj": ConstraintRule(mode="lock", spec_id="w4a16_int_g128"),
                "model.layers.0.self_attn.k_proj": ConstraintRule(mode="lock", spec_id="w8a8_fp8"),
            },
        )

    # Typo key -> ValueError
    with pytest.raises(ValueError, match="did not match"):
        engine.resolve(
            meta,
            user_constraints={"model.layers.99.typo": ConstraintRule(mode="lock", spec_id="bf16")},
        )

    # Unmatched regex -> ValueError
    with pytest.raises(ValueError, match="Regex constraint"):
        engine.resolve(
            meta,
            user_constraints={"re:^nonexistent_prefix.*": ConstraintRule(mode="skip")},
        )

    # Priority: exact FQN overrides group, group overrides regex
    space = engine.resolve(
        meta,
        user_constraints={
            "re:.*layers\\.0.*": ConstraintRule(mode="lock", spec_id="w4a16_int_g128"),
            "L000_qkv": ConstraintRule(mode="lock", spec_id="w8a8_fp8"),
            "model.layers.0.self_attn.q_proj": ConstraintRule(mode="lock", spec_id="bf16"),
        },
    )
    assert space.locked_specs["L000_qkv"] == "bf16"
    assert space.locked_specs["model.layers.0.mlp.down_proj"] == "w4a16_int_g128"


def test_vram_gpt2_mamba2_chunked_prefill_and_tp() -> None:
    # 1. GPT-2 Conv1D config-first KV cache accuracy (no 3x error!)
    gpt2_cfg = {
        "model_type": "gpt2",
        "n_embd": 768,
        "n_layer": 12,
        "n_head": 12,
        "vocab_size": 50257,
    }
    gpt2_shapes = {
        "transformer.wte.weight": [50257, 768],
        "transformer.h.0.attn.c_attn.weight": [768, 2304],  # transposed Conv1D
        "transformer.h.0.attn.c_proj.weight": [768, 768],
        "transformer.h.0.mlp.c_fc.weight": [768, 3072],
        "transformer.h.0.mlp.c_proj.weight": [3072, 768],
    }
    gpt2_meta = ModelGraphIntrospector().introspect_from_state_shapes(
        gpt2_shapes, repo_id="gpt2", config=gpt2_cfg
    )
    struct = infer_model_structure(gpt2_meta.targets, gpt2_cfg)
    # Per layer: 2 * n_head * head_dim = 2 * 12 * 64 = 1536 (NOT 3 * 1536!)
    assert struct.attention_layer_kv_dims[0] == (1536, False)

    # 2. Mamba-2 conv_state includes 2 * n_groups * d_state
    mamba2_cfg = {
        "model_type": "mamba2",
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "d_state": 64,
        "d_conv": 4,
        "expand": 2,
        "n_groups": 8,
    }
    mamba2_shapes = {
        "backbone.embeddings.weight": [32000, 1024],
        "backbone.layers.0.mixer.in_proj.weight": [5120, 1024],
        "backbone.layers.0.mixer.conv1d.weight": [3072, 1, 4],  # 2048 + 2 * 8 * 64 = 3072
        "backbone.layers.0.mixer.out_proj.weight": [1024, 2048],
        "backbone.layers.0.mixer.A_log": [32],
    }
    m2_meta = ModelGraphIntrospector().introspect_from_state_shapes(
        mamba2_shapes, repo_id="mamba2", config=mamba2_cfg
    )
    m2_struct = infer_model_structure(m2_meta.targets, mamba2_cfg)
    assert m2_struct.ssm_layer_dims[0].d_inner == 2048
    assert m2_struct.ssm_layer_dims[0].d_conv_ch == 3072

    # 3. Chunked prefill bounds activation at 128K context & TP shards weights/cache
    est = VRAMEstimator()
    cat = get_preset_specs(["w4a16_int_g128", "bf16"])
    v_tp1 = est.estimate(
        gpt2_meta,
        cat,
        serving=ServingConfig(context_length=131072, max_num_batched_tokens=2048, tensor_parallel_size=1),
    )
    v_tp2 = est.estimate(
        gpt2_meta,
        cat,
        serving=ServingConfig(context_length=131072, max_num_batched_tokens=2048, tensor_parallel_size=2),
    )
    # Activation must stay small (< 0.1 GiB) even at 128K context thanks to chunked prefill cap
    assert v_tp1.activation_gb < 0.1
    assert abs(v_tp2.weights_gb - v_tp1.weights_gb / 2.0) < 1e-6
    assert abs(v_tp2.kv_cache_gb - v_tp1.kv_cache_gb / 2.0) < 1e-6
    # Unified runtime overhead (no double-counted 3% fragmentation)
    assert v_tp1.runtime_overhead_gb == pytest.approx(0.8)
