"""Tests for SingleScratchBuffer, Top-K JSD, SafetensorsBlockLoader, and Block Streaming."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from autoamq_core.ir import get_preset_specs
from autoamq_core.proxy import (
    OnTheFlyProxyEvaluator,
    SafetensorsBlockLoader,
    SingleScratchBuffer,
    TopKReferenceCache,
    compute_topk_jsd,
)


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.proj1 = nn.Linear(hidden, hidden * 2, bias=False)
        self.act = nn.SiLU()
        self.proj2 = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj2(self.act(self.proj1(x)))


class _TinyModel(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 64, num_blocks: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.blocks = nn.ModuleList([_TinyBlock(hidden) for _ in range(num_blocks)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(h)


def test_single_scratch_buffer_reuse() -> None:
    buf = SingleScratchBuffer()
    t_large = buf.get_buffer((64, 128), torch.float32, "cpu")
    ptr_initial = t_large.data_ptr()
    assert buf.allocations == 1
    assert buf.max_numel == 64 * 128

    # Smaller and different float dtype should reuse the exact same allocation
    t_small = buf.get_buffer((32, 32), torch.float16, "cpu")
    assert t_small.data_ptr() == ptr_initial
    assert buf.allocations == 1
    assert buf.reuses == 1

    # Larger allocation triggers resize
    t_bigger = buf.get_buffer((128, 128), torch.float32, "cpu")
    assert t_bigger.shape == (128, 128)
    assert buf.allocations == 2
    assert buf.max_numel == 128 * 128


def test_topk_jsd_properties() -> None:
    torch.manual_seed(10)
    ref_logits = torch.randn(2, 5, 512)
    cache = TopKReferenceCache.from_logits(ref_logits, top_k=128)

    assert cache.top_indices.shape == (2, 5, 128)
    assert cache.top_probs.shape == (2, 5, 128)
    assert cache.tail_prob.shape == (2, 5, 1)

    jsd_self = compute_topk_jsd(cache, ref_logits)
    assert jsd_self == pytest.approx(0.0, abs=1e-7)

    noisy_logits = ref_logits + torch.randn_like(ref_logits) * 0.5
    jsd_noisy = compute_topk_jsd(cache, noisy_logits)
    assert jsd_noisy > 0.0


def test_zero_weight_mutation_during_evaluate_single() -> None:
    torch.manual_seed(11)
    model = _TinyModel(hidden=32, vocab=64, num_blocks=2)
    presets = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])

    orig_snapshots = {
        name: (param.data_ptr(), param.detach().clone())
        for name, param in model.named_parameters()
    }

    calib = [torch.randint(0, 64, (2, 8)) for _ in range(2)]
    evaluator = OnTheFlyProxyEvaluator(top_k=32)
    ref = evaluator.extract_reference(model, calib)

    assignments = {
        "blocks.0.proj1": "w4a16_int_g128",
        "blocks.0.proj2": "w8a8_fp8",
        "blocks.1.proj1": "w8a8_fp8",
        "blocks.1.proj2": "w4a16_int_g128",
        "lm_head": "bf16",
    }
    jsd = evaluator.evaluate_single(model, calib, ref, assignments, presets)
    assert jsd >= 0.0

    for name, param in model.named_parameters():
        orig_ptr, orig_val = orig_snapshots[name]
        assert param.data_ptr() == orig_ptr
        assert torch.equal(param.detach(), orig_val)


def test_block_streaming_matches_full_forward() -> None:
    torch.manual_seed(12)
    model = _TinyModel(hidden=32, vocab=64, num_blocks=3)
    presets = get_preset_specs(["w2a16_int_g64", "w4a16_int_g128", "w8a8_fp8", "bf16"])
    calib = [torch.randint(0, 64, (2, 6)) for _ in range(2)]

    evaluator = OnTheFlyProxyEvaluator(top_k=32)
    ref = evaluator.extract_reference(model, calib)

    candidates = [
        {
            "blocks.0.proj1": "w4a16_int_g128",
            "blocks.0.proj2": "w4a16_int_g128",
            "blocks.1.proj1": "w8a8_fp8",
            "blocks.1.proj2": "w8a8_fp8",
            "blocks.2.proj1": "w4a16_int_g128",
            "blocks.2.proj2": "w8a8_fp8",
        },
        {
            # Shares exact block 0 config with candidate 0 -> tests block grouping & batching
            "blocks.0.proj1": "w4a16_int_g128",
            "blocks.0.proj2": "w4a16_int_g128",
            "blocks.1.proj1": "w2a16_int_g64",
            "blocks.1.proj2": "w2a16_int_g64",
            "blocks.2.proj1": "bf16",
            "blocks.2.proj2": "bf16",
        },
        {
            "blocks.0.proj1": "w8a8_fp8",
            "blocks.0.proj2": "w8a8_fp8",
            "blocks.1.proj1": "w8a8_fp8",
            "blocks.1.proj2": "w8a8_fp8",
            "blocks.2.proj1": "w8a8_fp8",
            "blocks.2.proj2": "w8a8_fp8",
        },
    ]

    expected_jsds = [
        evaluator.evaluate_single(model, calib, ref, cand, presets) for cand in candidates
    ]

    with torch.no_grad():
        initial_hiddens = [model.embed(x) for x in calib]

    block_specs = [
        (f"blocks.{i}", model.blocks[i], lambda blk=model.blocks[i]: blk.state_dict())
        for i in range(len(model.blocks))
    ]
    streamed_jsds = evaluator.evaluate_candidates_streaming(
        blocks=block_specs,
        initial_hidden_states=initial_hiddens,
        lm_head_fn=model.lm_head,
        ref_cache=ref,
        candidates=candidates,
        catalog=presets,
    )

    assert len(streamed_jsds) == len(expected_jsds)
    for got, exp in zip(streamed_jsds, expected_jsds):
        assert got == pytest.approx(exp, abs=1e-5)


def test_safetensors_block_loader_sharded(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    t0 = torch.randn(4, 4)
    t1 = torch.randn(4, 4)
    save_file({"model.layers.0.q_proj.weight": t0}, str(shard1))
    save_file({"model.layers.1.q_proj.weight": t1}, str(shard2))

    index = {
        "metadata": {"total_size": 128},
        "weight_map": {
            "model.layers.0.q_proj.weight": shard1.name,
            "model.layers.1.q_proj.weight": shard2.name,
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    loader = SafetensorsBlockLoader(tmp_path)
    assert loader.list_keys("model.layers.0") == ["model.layers.0.q_proj.weight"]

    sd = loader.load_block_state_dict("model.layers.0", strip_prefix=True)
    assert list(sd.keys()) == ["q_proj.weight"]
    assert torch.allclose(sd["q_proj.weight"], t0)


class _MambaMixerWithParentParams(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.in_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.conv1d = nn.Conv1d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2)
        self.out_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.A_log = nn.Parameter(torch.randn(hidden * 2, 16) * 0.1)
        self.D = nn.Parameter(torch.randn(hidden) * 0.1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        x = self.in_proj(h).transpose(1, 2)
        x = F.silu(self.conv1d(x)).transpose(1, 2)
        y = self.out_proj(x * torch.exp(-self.A_log.mean(dim=-1).clamp(-2, 2)))
        return h + y + self.D


class _TinyMambaParentModel(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 48) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.mixer = _MambaMixerWithParentParams(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        h = self.mixer(h)
        return self.lm_head(h)


def test_mamba_parent_param_scratch_parity_and_exception_cleanup() -> None:
    import copy

    from autoamq_core.proxy import rtn_fake_quant_weight

    torch.manual_seed(21)
    model = _TinyMambaParentModel(hidden=32, vocab=48)
    presets = get_preset_specs(["w4a16_int_g128", "w8a8_fp8", "bf16"])
    calib = [torch.randint(0, 48, (2, 6)) for _ in range(2)]

    evaluator = OnTheFlyProxyEvaluator(top_k=32)
    ref = evaluator.extract_reference(model, calib)

    # 1. Unquantized/skipped FP32 targets must NOT be cast to BF16 in hooks
    unquant_assign = {
        "embed": "bf16",
        "mixer.in_proj": "bf16",
        "mixer.conv1d": "bf16",
        "mixer.out_proj": "bf16",
        "mixer.A_log": "bf16",
        "mixer.D": "bf16",
        "lm_head": "bf16",
    }
    jsd_unquant = evaluator.evaluate_single(
        model,
        calib,
        ref,
        unquant_assign,
        presets,
        skipped_targets={"embed", "mixer.conv1d", "mixer.A_log", "mixer.D", "lm_head"},
    )
    assert jsd_unquant == pytest.approx(0.0, abs=1e-7)

    # 2. Quantizing parent mixer params (A_log, D) alongside child Linears must match independent out=None
    assign = {
        "mixer.in_proj": "w4a16_int_g128",
        "mixer.out_proj": "w8a8_fp8",
        "mixer.A_log": "w8a8_fp8",
        "mixer.D": "w8a8_fp8",
    }
    jsd_shared = evaluator.evaluate_single(model, calib, ref, assign, presets)

    indep_model = copy.deepcopy(model)
    with torch.no_grad():
        indep_model.mixer.in_proj.weight.copy_(
            rtn_fake_quant_weight(indep_model.mixer.in_proj.weight, presets["w4a16_int_g128"], out=None)
        )
        indep_model.mixer.out_proj.weight.copy_(
            rtn_fake_quant_weight(indep_model.mixer.out_proj.weight, presets["w8a8_fp8"], out=None)
        )
        indep_model.mixer.A_log.copy_(
            rtn_fake_quant_weight(indep_model.mixer.A_log, presets["w8a8_fp8"], out=None)
        )
        indep_model.mixer.D.copy_(
            rtn_fake_quant_weight(indep_model.mixer.D, presets["w8a8_fp8"], out=None)
        )
        indep_jsds = [
            compute_topk_jsd(ref.get_batch(i), indep_model(batch))
            for i, batch in enumerate(calib)
        ]
        jsd_indep = sum(indep_jsds) / len(indep_jsds)

    assert abs(jsd_shared - jsd_indep) < 1e-6

    # 3. Exception mid-forward must still restore exact original nn.Parameter objects and dtypes
    orig_params = {
        name: (p, p.dtype, p.detach().clone())
        for name, p in model.named_parameters()
    }

    def _boom_hook(mod: nn.Module, args: tuple[object, ...]) -> None:
        raise RuntimeError("simulated mid-forward error")

    boom_handle = model.mixer.out_proj.register_forward_pre_hook(_boom_hook)
    try:
        with pytest.raises(RuntimeError, match="simulated mid-forward error"):
            evaluator.evaluate_single(model, calib, ref, assign, presets)
    finally:
        boom_handle.remove()

    for name, param in model.named_parameters():
        orig_p, orig_dtype, orig_val = orig_params[name]
        assert isinstance(param, nn.Parameter)
        assert param is orig_p
        assert param.dtype == orig_dtype
        assert torch.equal(param.detach(), orig_val)
    for mod in model.modules():
        assert len(mod._forward_pre_hooks) == 0
        assert len(mod._forward_hooks) == 0
