"""M2 tests: compressed-tensors oracle parity, real HF Llama Block Streaming parity, Ridge surrogate, ExactArchive."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.lifecycle.forward import fake_quantize as ct_fake_quantize
from compressed_tensors.quantization.utils.helpers import (
    calculate_qparams as ct_calculate_qparams,
    generate_gparam as ct_generate_gparam,
)
from transformers import LlamaConfig, LlamaForCausalLM

from autoamq.graph import ModelGraphIntrospector
from autoamq.ir import ConstraintRule, ServingConfig, get_preset_specs
from autoamq.proxy import OnTheFlyProxyEvaluator, rtn_fake_quant_activation, rtn_fake_quant_weight
from autoamq.optimizer import AMQSearchEngine, RidgeSurrogatePredictor, SearchConfig, SensitivityAnalyzer


def _ct_oracle_qdq(w: torch.Tensor, args: QuantizationArgs, use_global_scale: bool = False) -> torch.Tensor:
    """Reference QDQ using upstream `compressed_tensors` (`calculate_qparams` + `fake_quantize`)."""
    fp32 = w.detach().to(torch.float32)
    global_scale = None
    if use_global_scale:
        global_scale = ct_generate_gparam(fp32.amin(), fp32.amax())

    if args.strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        assert args.group_size is not None
        reshaped = fp32.reshape(fp32.shape[0], -1, args.group_size)
        min_v = reshaped.amin(dim=-1)
        max_v = reshaped.amax(dim=-1)
        scale, zp = ct_calculate_qparams(min_v, max_v, args, global_scale=global_scale)
    elif args.strategy == QuantizationStrategy.CHANNEL:
        min_v = fp32.amin(dim=-1, keepdim=True)
        max_v = fp32.amax(dim=-1, keepdim=True)
        scale, zp = ct_calculate_qparams(min_v, max_v, args, global_scale=global_scale)
    else:
        raise ValueError(f"Unsupported oracle strategy {args.strategy}")

    return ct_fake_quantize(fp32, scale, zp, args, global_scale=global_scale)


@pytest.mark.parametrize(
    ("spec_id", "ct_args", "use_global"),
    [
        (
            "w4a16_int_g128",
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                symmetric=True,
                strategy=QuantizationStrategy.GROUP,
                group_size=128,
                scale_dtype=torch.float16,
            ),
            False,
        ),
        (
            "w4a16_asym_g128",
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                symmetric=False,
                strategy=QuantizationStrategy.GROUP,
                group_size=128,
                scale_dtype=torch.float16,
            ),
            False,
        ),
        (
            "w8a16_int_ch",
            QuantizationArgs(
                num_bits=8,
                type=QuantizationType.INT,
                symmetric=True,
                strategy=QuantizationStrategy.CHANNEL,
                scale_dtype=torch.float16,
            ),
            False,
        ),
        (
            "w8a8_fp8",
            QuantizationArgs(
                num_bits=8,
                type=QuantizationType.FLOAT,
                symmetric=True,
                strategy=QuantizationStrategy.CHANNEL,
            ),
            False,
        ),
        (
            "mxfp4",
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.FLOAT,
                symmetric=True,
                strategy=QuantizationStrategy.GROUP,
                group_size=32,
                scale_dtype=torch.uint8,
            ),
            False,
        ),
        (
            "nvfp4",
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.FLOAT,
                symmetric=True,
                strategy=QuantizationStrategy.TENSOR_GROUP,
                group_size=16,
                scale_dtype=torch.float8_e4m3fn,
            ),
            True,
        ),
    ],
)
def test_rtn_parity_against_compressed_tensors_oracle(
    spec_id: str,
    ct_args: QuantizationArgs,
    use_global: bool,
) -> None:
    torch.manual_seed(123)
    w = torch.randn(32, 256, dtype=torch.float32) * 0.35
    spec = get_preset_specs([spec_id])[spec_id]

    ours = rtn_fake_quant_weight(w, spec)
    oracle = _ct_oracle_qdq(w, ct_args, use_global_scale=use_global)

    max_diff = float((ours - oracle).abs().max().item())
    assert max_diff < 1e-5, f"{spec_id} parity failed: max_diff={max_diff}"


def test_rtn_asym_zero_anchor_and_fp8_block_and_activation_qdq() -> None:
    # All-positive constant block must NOT collapse to NaN or wrong value
    w_pos = torch.full((4, 128), 0.25, dtype=torch.float32)
    spec_asym = get_preset_specs(["w4a16_asym_g128"])["w4a16_asym_g128"]
    out = rtn_fake_quant_weight(w_pos, spec_asym)
    assert torch.isfinite(out).all()
    assert (out - 0.25).abs().max().item() < 0.05

    # Small weight values (1e-4) must not be crushed by an overly large scale floor
    w_small = torch.randn(8, 128, dtype=torch.float32) * 1e-4
    out_small = rtn_fake_quant_weight(w_small, get_preset_specs(["w4a16_int_g128"])["w4a16_int_g128"])
    assert (out_small - w_small).abs().max().item() < 5e-5

    # FP8 2D block [128, 128]
    w_blk = torch.randn(130, 140, dtype=torch.float32)
    out_blk = rtn_fake_quant_weight(w_blk, get_preset_specs(["fp8_block"])["fp8_block"])
    assert out_blk.shape == w_blk.shape
    assert torch.isfinite(out_blk).all()

    # Activation QDQ for FP8 per-token, MXFP4 per-group, NVFP4 per-group
    x = torch.randn(2, 16, 64, dtype=torch.float32)
    for sid in ("w8a8_fp8", "w8a8_int8", "mxfp4", "nvfp4"):
        spec = get_preset_specs([sid])[sid]
        q_x = rtn_fake_quant_activation(x, spec)
        assert q_x.shape == x.shape
        assert torch.isfinite(q_x).all()


def test_real_llama_block_streaming_matches_full_model_qdq() -> None:
    """Parity Gate: Block-wise Streaming (Per-Layer Catcher + Fixed Wave) == Full-Model QDQ on real HF Llama."""
    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    calib = [
        torch.randint(0, 128, (1, 16), dtype=torch.long),
        torch.randint(0, 128, (1, 16), dtype=torch.long),
    ]
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "mxfp4", "bf16"])
    meta = ModelGraphIntrospector().introspect_from_module(model, repo_id="tiny-llama")

    evaluator = OnTheFlyProxyEvaluator(top_k=64, candidate_wave_size=2)
    ctx = evaluator.capture_reference_and_layers(model, calib, top_k=64)
    assert ctx is not None
    assert len(ctx.block_modules) == 2
    assert len(ctx.initial_hidden_states) == 2

    # Build 3 diverse mixed-precision candidates (> wave_size=2 to test wave chunking)
    cands: list[dict[str, str]] = []
    for spec_l0, spec_l1 in [
        ("w4a16_int_g128", "w8a8_fp8"),
        ("mxfp4", "w4a16_int_g128"),
        ("bf16", "bf16"),
    ]:
        assign: dict[str, str] = {}
        for t in meta.targets:
            if t.role in ("embed", "lm_head"):
                assign[t.name] = "bf16"
            elif t.layer_idx == 0:
                assign[t.name] = spec_l0
            else:
                assign[t.name] = spec_l1
        cands.append(assign)

    # Snapshot original weights to confirm non-destructive execution
    orig_q0 = model.model.layers[0].self_attn.q_proj.weight.detach().clone()

    blocks = [(p, m, None) for p, m in zip(ctx.block_prefixes, ctx.block_modules)]
    streaming_jsds = evaluator.evaluate_candidates_streaming(
        blocks=blocks,
        initial_hidden_states=ctx.initial_hidden_states,
        lm_head_fn=ctx.lm_head_fn,
        ref_cache=ctx.ref_cache,
        candidates=cands,
        catalog=catalog,
        layer_templates=ctx.layer_templates,
        candidate_wave_size=2,
    )
    full_jsds = [
        evaluator.evaluate_single(
            model=model,
            calib_inputs=calib,
            ref_cache=ctx.ref_cache,
            target_assignments=cand,
            catalog=catalog,
        )
        for cand in cands
    ]

    for s_jsd, f_jsd in zip(streaming_jsds, full_jsds):
        assert abs(s_jsd - f_jsd) < 1e-6, f"Streaming ({s_jsd}) != Full ({f_jsd})"

    # All-bf16 candidate must have ~0 JSD
    assert streaming_jsds[-1] < 1e-7
    # Original weights must be bit-for-bit untouched
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight.detach(), orig_q0)


def test_non_destructive_3d_moe_param_hook_and_exception_cleanup() -> None:
    class FailingMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13 = nn.Parameter(torch.randn(2, 32, 32))
            self.fail = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.fail:
                raise RuntimeError("boom")
            return torch.matmul(x, self.w13.mean(dim=0).t())

    mod = FailingMoE().eval()
    orig = mod.w13.detach().clone()
    spec = get_preset_specs(["w4a16_int_g128"])["w4a16_int_g128"]
    evaluator = OnTheFlyProxyEvaluator(top_k=16)
    x = [torch.randn(1, 4, 32)]
    ref = evaluator.extract_reference(mod, x, top_k=16)

    jsd = evaluator.evaluate_single(mod, x, ref, {"w13": "w4a16_int_g128"}, {"w4a16_int_g128": spec})
    assert jsd >= 0.0
    assert torch.equal(mod.w13.detach(), orig)

    mod.fail = True
    with pytest.raises(RuntimeError, match="boom"):
        evaluator.evaluate_single(mod, x, ref, {"w13": "w4a16_int_g128"}, {"w4a16_int_g128": spec})
    # Parameter MUST still be intact after exception
    assert isinstance(mod._parameters["w13"], nn.Parameter)
    assert torch.equal(mod.w13.detach(), orig)


def test_ridge_surrogate_high_dim_stability_and_roundtrip() -> None:
    spec_order = ["w4a16_int_g128", "w8a8_fp8", "bf16"]
    active_groups = [f"L{i:03d}_qkv" for i in range(60)]  # d = 180 features >> n = 10 samples!
    predictor = RidgeSurrogatePredictor(spec_order=spec_order, active_groups=active_groups, ridge_alpha=1.0)

    # Synthetic ground truth: lower bits -> higher JSD across varied compositions
    import random

    rng = random.Random(42)
    spec_cost = {"w4a16_int_g128": 0.01, "w8a8_fp8": 0.002, "bf16": 0.0}
    samples = []
    targets = []
    # Include varied mixtures + uniform anchors (typical AMQ warm-up set)
    for uniform_sid in spec_order:
        s = {g: uniform_sid for g in active_groups}
        samples.append(s)
        targets.append(sum(spec_cost[v] for v in s.values()))
    for _ in range(12):
        s = {g: rng.choice(spec_order) for g in active_groups}
        samples.append(s)
        targets.append(sum(spec_cost[v] for v in s.values()))

    predictor.fit(samples, targets)
    all_w4 = {g: "w4a16_int_g128" for g in active_groups}
    all_fp8 = {g: "w8a8_fp8" for g in active_groups}
    all_bf16 = {g: "bf16" for g in active_groups}
    p_w4, p_fp8, p_bf16 = predictor.predict_batch([all_w4, all_fp8, all_bf16])

    assert all(math.isfinite(v) and v >= 0.0 for v in (p_w4, p_fp8, p_bf16))
    assert p_w4 > p_fp8 > p_bf16

    ir = predictor.to_ir()
    restored = RidgeSurrogatePredictor.from_ir(ir)
    assert restored.predict(all_fp8) == pytest.approx(p_fp8, abs=1e-12)


def test_amq_search_exact_archive_and_reoptimize_on_real_llama() -> None:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    meta = ModelGraphIntrospector().introspect_from_module(model, repo_id="tiny-llama")
    calib = [torch.randint(0, 128, (1, 16), dtype=torch.long) for _ in range(2)]
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])

    engine = AMQSearchEngine()
    plan = engine.search(
        model=model,
        model_meta=meta,
        calib_inputs=calib,
        catalog=catalog,
        serving=ServingConfig(context_length=256, vram_budget_gb=16.0),
        search_config=SearchConfig(
            population_size=8,
            generations=2,
            exact_eval_per_gen=2,
            candidate_wave_size=4,
            top_k_logits=64,
            seed=42,
        ),
    )

    assert plan.pareto_frontier
    assert plan.active_solution_id is not None
    assert plan.surrogate_predictor is not None
    assert plan.surrogate_predictor.type == "ridge_v1"
    # Locked/skipped embed & lm_head must NOT be in ridge active_groups
    assert "model.embed_tokens" not in plan.surrogate_predictor.active_groups
    assert "lm_head" not in plan.surrogate_predictor.active_groups
    # At least one solution has exact_jsd populated (ExactArchive preserved)
    exact_pts = [pt for pt in plan.pareto_frontier if pt.exact_jsd is not None]
    assert len(exact_pts) >= 1

    # Re-optimize with explicit user lock preserved
    plan.constraints["L000_qkv"] = ConstraintRule(mode="lock", spec_id="w8a8_fp8")
    reopt = engine.reoptimize_unlocked(
        plan=plan,
        model=model,
        calib_inputs=calib,
        serving=ServingConfig(context_length=256, vram_budget_gb=16.0),
        search_config=SearchConfig(population_size=6, generations=1, exact_eval_per_gen=2, top_k_logits=64),
    )
    assert all(pt.assignments["L000_qkv"] == "w8a8_fp8" for pt in reopt.pareto_frontier)


def test_hook_manager_zero_match_raises_runtime_error() -> None:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    calib = [torch.randint(0, 64, (1, 8), dtype=torch.long)]
    catalog = get_preset_specs(["w4a16_int_g128", "bf16"])
    evaluator = OnTheFlyProxyEvaluator(top_k=32)
    ref = evaluator.extract_reference(model, calib, top_k=32)

    mismatched_assign = {"model.layers.0.mlp.experts.0.gate_proj": "w4a16_int_g128"}
    with pytest.raises(RuntimeError, match="matched 0/1 quantized targets"):
        evaluator.evaluate_single(model, calib, ref, mismatched_assign, catalog)

    ctx = evaluator.capture_reference_and_layers(model, calib, top_k=32)
    assert ctx is not None
    blocks = [(p, m, None) for p, m in zip(ctx.block_prefixes, ctx.block_modules)]
    with pytest.raises(RuntimeError, match="matched 0/1 quantized targets"):
        evaluator.evaluate_candidates_streaming(
            blocks=blocks,
            initial_hidden_states=ctx.initial_hidden_states,
            lm_head_fn=ctx.lm_head_fn,
            ref_cache=ctx.ref_cache,
            candidates=[mismatched_assign],
            catalog=catalog,
            layer_templates=ctx.layer_templates,
        )


def test_local_saved_qwen2_moe_and_mixtral_search_quantizes_experts(tmp_path) -> None:
    """Regression P0: local save_pretrained MoE checkpoints must align to TF 5.x fused 3D runtime experts."""
    from transformers import MixtralConfig, MixtralForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

    import autoamq

    torch.manual_seed(0)
    cases = [
        (
            "qwen2_moe",
            Qwen2MoeForCausalLM(
                Qwen2MoeConfig(
                    vocab_size=128,
                    hidden_size=64,
                    intermediate_size=128,
                    moe_intermediate_size=64,
                    shared_expert_intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_experts=4,
                    num_experts_per_tok=2,
                )
            ),
        ),
        (
            "mixtral",
            MixtralForCausalLM(
                MixtralConfig(
                    vocab_size=128,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_local_experts=4,
                    num_experts_per_tok=2,
                )
            ),
        ),
    ]

    for name, mod in cases:
        model_dir = tmp_path / name
        mod.eval().save_pretrained(model_dir, safe_serialization=True)

        # Path 1: autoamq.search(local_dir) without plan
        res_direct = autoamq.search(
            model_dir,
            specs=["w4a16_int_g128", "bf16"],
            num_calib_samples=2,
            calib_seq_len=8,
            synthetic_calib=True,
            generations=1,
            population_size=4,
            candidate_wave_size=2,
        )
        assert res_direct.sensitivity["L000_moe_w13"] > 0.0, f"{name} L000_moe_w13 was silently skipped"
        assert res_direct.sensitivity["L000_moe_w2"] > 0.0, f"{name} L000_moe_w2 was silently skipped"

        # Path 2: autoamq.search(local_dir, plan=autoamq.introspect(local_dir)) with safetensors plan
        intro_plan = autoamq.introspect(model_dir)
        res_with_plan = autoamq.search(
            model_dir,
            plan=intro_plan,
            specs=["w4a16_int_g128", "bf16"],
            num_calib_samples=2,
            calib_seq_len=8,
            synthetic_calib=True,
            generations=1,
            population_size=4,
            candidate_wave_size=2,
        )
        assert res_with_plan.sensitivity["L000_moe_w13"] > 0.0
        assert res_with_plan.sensitivity["L000_moe_w2"] > 0.0
        # Runtime model metadata should hold fused 3D FusedExpert targets
        assert any(t.module_type == "FusedExpert" for t in res_with_plan.model.targets)


def test_mamba2_bf16_block_streaming_parity() -> None:
    """Regression P0: Mamba2ForCausalLM BF16 norm_f float32 output must cast before lm_head."""
    from transformers import Mamba2Config, Mamba2ForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    cfg = Mamba2Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        state_size=16,
        num_heads=4,
        head_dim=32,
        n_groups=1,
        expand=2,
        conv_kernel=4,
    )
    model = Mamba2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    meta = ModelGraphIntrospector().introspect_from_module(model, repo_id="tiny-mamba2")
    calib = [torch.randint(0, 128, (1, 16), device=device, dtype=torch.long)]
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])

    evaluator = OnTheFlyProxyEvaluator(top_k=64, candidate_wave_size=2)
    ctx = evaluator.capture_reference_and_layers(model, calib, top_k=64)
    assert ctx is not None and len(ctx.block_modules) == 2

    cand = {
        t.name: ("bf16" if t.role in ("embed", "lm_head") or t.module_type in ("Conv1d", "Param") else "w4a16_int_g128")
        for t in meta.targets
    }
    blocks = [(p, m, None) for p, m in zip(ctx.block_prefixes, ctx.block_modules)]
    stream_jsd = evaluator.evaluate_candidates_streaming(
        blocks=blocks,
        initial_hidden_states=ctx.initial_hidden_states,
        lm_head_fn=ctx.lm_head_fn,
        ref_cache=ctx.ref_cache,
        candidates=[cand],
        catalog=catalog,
        layer_templates=ctx.layer_templates,
    )[0]
    full_jsd = evaluator.evaluate_single(model, calib, ctx.ref_cache, cand, catalog)
    assert abs(stream_jsd - full_jsd) < 1e-5
