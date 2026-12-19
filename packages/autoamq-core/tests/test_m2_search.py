"""End-to-end tests for AMQSearchEngine on synthetic Dense, MoE, and Mamba models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoamq_core.ir import (
    ConstraintRule,
    ModelMetadata,
    QuantPlan,
    QuantTarget,
    ServingConfig,
    get_preset_specs,
)
from autoamq_core.search import (
    AMQSearchEngine,
    SearchConfig,
    SearchProgressEvent,
)


class _TinyDenseLLM(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 48) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList()
        for _ in range(2):
            blk = nn.Module()
            blk.self_attn = nn.Module()
            blk.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            blk.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            blk.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            blk.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            blk.mlp = nn.Module()
            blk.mlp.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
            blk.mlp.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
            blk.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False)
            self.layers.append(blk)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            attn_out = blk.self_attn.o_proj(
                blk.self_attn.q_proj(h) + blk.self_attn.k_proj(h) + blk.self_attn.v_proj(h)
            )
            h = h + attn_out
            mlp_out = blk.mlp.down_proj(
                F.silu(blk.mlp.gate_proj(h)) * blk.mlp.up_proj(h)
            )
            h = h + mlp_out
        return self.lm_head(h)


def _build_dense_metadata(model: _TinyDenseLLM) -> ModelMetadata:
    targets: list[QuantTarget] = [
        QuantTarget(
            name="embed_tokens",
            role="embed",
            module_type="Embedding",
            shape=list(model.embed_tokens.weight.shape),
        )
    ]
    groups: dict[str, list[str]] = {}
    for i, blk in enumerate(model.layers):
        qkv_id = f"L{i:02d}_qkv"
        qkv_names = []
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            fqn = f"layers.{i}.self_attn.{proj_name}"
            mod = getattr(blk.self_attn, proj_name)
            qkv_names.append(fqn)
            targets.append(
                QuantTarget(
                    name=fqn,
                    layer_idx=i,
                    block_id=f"layers.{i}",
                    role="attention",
                    module_type="Linear",
                    shape=list(mod.weight.shape),
                    co_assign_group_id=qkv_id,
                )
            )
        groups[qkv_id] = qkv_names

        o_fqn = f"layers.{i}.self_attn.o_proj"
        targets.append(
            QuantTarget(
                name=o_fqn,
                layer_idx=i,
                block_id=f"layers.{i}",
                role="attention",
                module_type="Linear",
                shape=list(blk.self_attn.o_proj.weight.shape),
            )
        )

        gu_id = f"L{i:02d}_gate_up"
        gu_names = []
        for proj_name in ("gate_proj", "up_proj"):
            fqn = f"layers.{i}.mlp.{proj_name}"
            mod = getattr(blk.mlp, proj_name)
            gu_names.append(fqn)
            targets.append(
                QuantTarget(
                    name=fqn,
                    layer_idx=i,
                    block_id=f"layers.{i}",
                    role="mlp",
                    module_type="Linear",
                    shape=list(mod.weight.shape),
                    co_assign_group_id=gu_id,
                )
            )
        groups[gu_id] = gu_names

        d_fqn = f"layers.{i}.mlp.down_proj"
        targets.append(
            QuantTarget(
                name=d_fqn,
                layer_idx=i,
                block_id=f"layers.{i}",
                role="mlp",
                module_type="Linear",
                shape=list(blk.mlp.down_proj.weight.shape),
            )
        )

    targets.append(
        QuantTarget(
            name="lm_head",
            role="lm_head",
            module_type="Linear",
            shape=list(model.lm_head.weight.shape),
        )
    )

    return ModelMetadata(
        repo_id="synthetic/tiny-dense",
        arch_family="dense",
        model_type="llama",
        targets=targets,
        co_assign_groups=groups,
    )


class _TinyMoELLM(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 48, num_experts: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.experts_w13 = nn.Parameter(torch.randn(num_experts, hidden * 2, hidden) * 0.05)
        self.experts_w2 = nn.Parameter(torch.randn(num_experts, hidden, hidden * 2) * 0.05)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        router_logits = torch.softmax(self.gate(h), dim=-1)  # [B, S, E]
        # Weighted combination across experts
        out = torch.zeros_like(h)
        for e in range(self.experts_w13.shape[0]):
            w13 = torch.nn.functional.linear(h, self.experts_w13[e])
            w2 = torch.nn.functional.linear(F.silu(w13), self.experts_w2[e])
            out = out + router_logits[..., e : e + 1] * w2
        return self.lm_head(h + out)


class _TinyMambaLLM(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 48) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.in_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.conv1d = nn.Conv1d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2)
        self.out_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.A_log = nn.Parameter(torch.zeros(hidden * 2, 16))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        x = self.in_proj(h).transpose(1, 2)
        x = F.silu(self.conv1d(x)).transpose(1, 2)
        h = h + self.out_proj(x * torch.exp(-self.A_log.mean(dim=-1).clamp(-2, 2)))
        return self.lm_head(h)


def test_amq_search_and_reoptimize_dense() -> None:
    torch.manual_seed(42)
    model = _TinyDenseLLM(hidden=32, vocab=48)
    meta = _build_dense_metadata(model)
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    calib = [torch.randint(0, 48, (2, 8)) for _ in range(2)]
    serving = ServingConfig(context_length=512, batch_size=1, vram_budget_gb=2.0)

    events: list[SearchProgressEvent] = []
    engine = AMQSearchEngine()
    cfg = SearchConfig(
        population_size=10,
        generations=3,
        exact_eval_per_gen=2,
        top_k_logits=16,
        protect_edge_blocks=False,
        prior_prune_top_k_ratio=0.0,
        seed=42,
    )

    plan = engine.search(
        model=model,
        model_meta=meta,
        calib_inputs=calib,
        catalog=catalog,
        serving=serving,
        search_config=cfg,
        progress_cb=events.append,
    )

    assert isinstance(plan, QuantPlan)
    assert len(plan.pareto_frontier) >= 1
    assert plan.active_solution_id is not None
    assert plan.surrogate_predictor is not None
    assert len(plan.sensitivity) > 0

    phases = [e.phase for e in events]
    assert phases[0] == "introspect"
    assert "sensitivity" in phases
    assert "search" in phases
    assert phases[-1] == "finalize"

    # Co-assigned targets resolve identically and default guards protect embed/lm_head
    resolved = plan.resolve_target_assignments()
    assert resolved["layers.0.self_attn.q_proj"] == resolved["layers.0.self_attn.k_proj"]
    assert resolved["layers.0.self_attn.k_proj"] == resolved["layers.0.self_attn.v_proj"]
    assert resolved["embed_tokens"] == "bf16"
    assert resolved["lm_head"] == "bf16"

    # JSON roundtrip of QuantPlan
    plan_reloaded = QuantPlan.model_validate_json(plan.model_dump_json())
    assert plan_reloaded.recipe_id == plan.recipe_id

    # Re-optimize unlocked with user lock + range constraints
    plan.constraints["L00_qkv"] = ConstraintRule(mode="lock", spec_id="w8a8_fp8", reason="user_lock")
    plan.constraints["L01_gate_up"] = ConstraintRule(
        mode="range", allowed_specs=["w4a16_int_g128", "w8a8_fp8"], reason="user_range"
    )

    reopt_plan = engine.reoptimize_unlocked(
        plan=plan,
        model=model,
        calib_inputs=calib,
        serving=serving,
        search_config=SearchConfig(population_size=8, generations=2, exact_eval_per_gen=2, top_k_logits=16),
    )
    assert len(reopt_plan.pareto_frontier) >= 1
    for pt in reopt_plan.pareto_frontier:
        assert pt.assignments["L00_qkv"] == "w8a8_fp8"
        assert pt.assignments["L01_gate_up"] in ("w4a16_int_g128", "w8a8_fp8")


def test_amq_search_moe_and_mamba() -> None:
    torch.manual_seed(99)
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    calib = [torch.randint(0, 48, (2, 6))]
    serving = ServingConfig(context_length=256, batch_size=1, vram_budget_gb=2.0)
    cfg = SearchConfig(
        population_size=8,
        generations=2,
        exact_eval_per_gen=2,
        top_k_logits=16,
        protect_edge_blocks=False,
        prior_prune_top_k_ratio=0.0,
    )
    engine = AMQSearchEngine()

    # MoE synthetic check (router locked to bf16, fused expert params quantized)
    moe = _TinyMoELLM()
    moe_meta = ModelMetadata(
        repo_id="synthetic/tiny-moe",
        arch_family="moe",
        model_type="qwen3_moe",
        targets=[
            QuantTarget(name="embed_tokens", role="embed", module_type="Embedding", shape=[48, 32]),
            QuantTarget(name="gate", layer_idx=0, role="moe_router", module_type="Linear", shape=[4, 32]),
            QuantTarget(name="experts_w13", layer_idx=0, role="moe_expert", module_type="FusedExpert", shape=[4, 64, 32]),
            QuantTarget(name="experts_w2", layer_idx=0, role="moe_expert", module_type="FusedExpert", shape=[4, 32, 64]),
            QuantTarget(name="lm_head", role="lm_head", module_type="Linear", shape=[48, 32]),
        ],
    )
    moe_plan = engine.search(moe, moe_meta, calib, catalog, serving, search_config=cfg)
    assert len(moe_plan.pareto_frontier) >= 1
    assert moe_plan.resolve_target_assignments()["gate"] == "bf16"

    # Mamba synthetic check (conv1d & A_log skipped, in_proj & out_proj quantized)
    mamba = _TinyMambaLLM()
    mamba_meta = ModelMetadata(
        repo_id="synthetic/tiny-mamba",
        arch_family="mamba",
        model_type="mamba",
        targets=[
            QuantTarget(name="embed_tokens", role="embed", module_type="Embedding", shape=[48, 32]),
            QuantTarget(name="in_proj", layer_idx=0, role="ssm", module_type="Linear", shape=[64, 32]),
            QuantTarget(name="conv1d", layer_idx=0, role="ssm", module_type="Conv1d", shape=[64, 1, 3]),
            QuantTarget(name="out_proj", layer_idx=0, role="ssm", module_type="Linear", shape=[32, 64]),
            QuantTarget(name="A_log", layer_idx=0, role="ssm", module_type="Param", shape=[64, 16]),
            QuantTarget(name="lm_head", role="lm_head", module_type="Linear", shape=[48, 32]),
        ],
    )
    mamba_plan = engine.search(mamba, mamba_meta, calib, catalog, serving, search_config=cfg)
    assert len(mamba_plan.pareto_frontier) >= 1
    mamba_resolved = mamba_plan.resolve_target_assignments()
    assert mamba_resolved["conv1d"] == "bf16"
    assert mamba_resolved["A_log"] == "bf16"


def test_search_budget_infeasible_leaves_active_solution_none() -> None:
    torch.manual_seed(7)
    model = _TinyDenseLLM(hidden=32, vocab=48)
    meta = _build_dense_metadata(model)
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    calib = [torch.randint(0, 48, (2, 6))]
    serving = ServingConfig(context_length=256, batch_size=1, vram_budget_gb=0.0001)
    cfg = SearchConfig(
        population_size=6,
        generations=2,
        exact_eval_per_gen=2,
        top_k_logits=16,
        protect_edge_blocks=False,
        prior_prune_top_k_ratio=0.0,
    )
    events: list[SearchProgressEvent] = []
    plan = AMQSearchEngine().search(
        model=model,
        model_meta=meta,
        calib_inputs=calib,
        catalog=catalog,
        serving=serving,
        search_config=cfg,
        progress_cb=events.append,
    )
    assert len(plan.pareto_frontier) >= 1
    assert plan.active_solution_id is None
    assert plan.get_solution() is None
    assert plan.provenance.notes is not None
    assert "excess:" in plan.provenance.notes
    assert "excess:" in events[-1].message


def test_search_single_spec_catalog_with_guarded_targets() -> None:
    torch.manual_seed(13)
    model = _TinyDenseLLM(hidden=32, vocab=48)
    meta = _build_dense_metadata(model)
    catalog = get_preset_specs(["w4a16_int_g128"])
    calib = [torch.randint(0, 48, (2, 6))]
    serving = ServingConfig(context_length=256, batch_size=1, vram_budget_gb=2.0)
    cfg = SearchConfig(
        population_size=6,
        generations=2,
        exact_eval_per_gen=2,
        top_k_logits=16,
        protect_edge_blocks=False,
        prior_prune_top_k_ratio=0.0,
    )
    plan = AMQSearchEngine().search(
        model=model,
        model_meta=meta,
        calib_inputs=calib,
        catalog=catalog,
        serving=serving,
        search_config=cfg,
    )
    assert plan.active_solution_id is not None
    assert "bf16" in plan.quant_catalog
    resolved = plan.resolve_target_assignments()
    assert resolved["embed_tokens"] == "bf16"
    assert resolved["lm_head"] == "bf16"
    assert resolved["layers.0.self_attn.q_proj"] == "w4a16_int_g128"


def test_search_streaming_blocks_hookup() -> None:
    class _StreamBlock(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + F.silu(self.proj(x))

    class _StreamModel(nn.Module):
        def __init__(self, hidden: int = 32, vocab: int = 48) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_StreamBlock(hidden), _StreamBlock(hidden)])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(h)

    torch.manual_seed(19)
    model = _StreamModel()
    meta = ModelMetadata(
        repo_id="synthetic/stream-dense",
        arch_family="dense",
        model_type="llama",
        targets=[
            QuantTarget(name="embed_tokens", role="embed", module_type="Embedding", shape=[48, 32]),
            QuantTarget(name="layers.0.proj", layer_idx=0, role="attention", module_type="Linear", shape=[32, 32]),
            QuantTarget(name="layers.1.proj", layer_idx=1, role="attention", module_type="Linear", shape=[32, 32]),
            QuantTarget(name="lm_head", role="lm_head", module_type="Linear", shape=[48, 32]),
        ],
    )
    calib = [torch.randint(0, 48, (2, 6))]
    with torch.no_grad():
        init_h = [model.embed_tokens(c) for c in calib]
    blocks = [
        (f"layers.{i}", model.layers[i], lambda blk=model.layers[i]: blk.state_dict())
        for i in range(len(model.layers))
    ]
    catalog = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    serving = ServingConfig(context_length=256, batch_size=1, vram_budget_gb=2.0)
    cfg = SearchConfig(
        population_size=6,
        generations=2,
        exact_eval_per_gen=2,
        top_k_logits=16,
        protect_edge_blocks=False,
        prior_prune_top_k_ratio=0.0,
    )
    plan = AMQSearchEngine().search(
        model=model,
        model_meta=meta,
        calib_inputs=calib,
        catalog=catalog,
        serving=serving,
        search_config=cfg,
        streaming_blocks=blocks,
        initial_hidden_states=init_h,
        lm_head_fn=model.lm_head,
    )
    assert len(plan.pareto_frontier) >= 1
    assert plan.active_solution_id is not None
