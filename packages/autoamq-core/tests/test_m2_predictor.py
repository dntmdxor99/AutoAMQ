"""Tests for RBF Thin-Plate Spline surrogate predictor and IR roundtrip."""

from __future__ import annotations

import random

import pytest

from autoamq_core.ir import SurrogatePredictorData
from autoamq_core.search import RBFSurrogatePredictor


def _synthetic_jsd(assign: dict[str, str], spec_order: list[str]) -> float:
    idx_map = {s: i for i, s in enumerate(spec_order)}
    vals = [idx_map[assign[k]] for k in sorted(assign)]
    base = sum((len(spec_order) - 1 - v) ** 2 for v in vals) * 0.01
    interaction = 0.005 * (vals[0] != vals[1])
    return base + interaction


def test_rbf_fit_predict_and_ir_roundtrip() -> None:
    spec_order = ["w2a16", "w4a16", "w8a8", "bf16"]
    group_order = ["L0_qkv", "L0_mlp", "L1_qkv", "L1_mlp"]

    rng = random.Random(42)
    samples: list[dict[str, str]] = []
    targets: list[float] = []
    for _ in range(30):
        s = {g: rng.choice(spec_order) for g in group_order}
        samples.append(s)
        targets.append(_synthetic_jsd(s, spec_order))

    rbf = RBFSurrogatePredictor(spec_order=spec_order, group_order=group_order)
    rbf.fit(samples, targets, reg=1e-4)

    preds = rbf.predict_batch(samples)
    train_mae = sum(abs(p - t) for p, t in zip(preds, targets)) / len(targets)
    assert train_mae < 1e-3

    ir_data = rbf.to_ir()
    reloaded_ir = SurrogatePredictorData.model_validate_json(ir_data.model_dump_json())
    restored_rbf = RBFSurrogatePredictor.from_ir(reloaded_ir)

    test_query = {"L0_qkv": "w4a16", "L0_mlp": "w2a16", "L1_qkv": "w8a8", "L1_mlp": "bf16"}
    assert rbf.predict(test_query) == pytest.approx(restored_rbf.predict(test_query), abs=1e-12)


def test_rbf_underdetermined_regime_stability() -> None:
    """When N <= D + 1, TPS solver must remain well-conditioned without LinAlgError."""
    spec_order = ["w4a16", "w8a8", "bf16"]
    group_order = [f"L{i}_proj" for i in range(10)]
    samples = [
        {g: spec_order[i % len(spec_order)] for g in group_order}
        for i in range(4)
    ]
    targets = [0.05, 0.02, 0.001, 0.05]

    rbf = RBFSurrogatePredictor(spec_order=spec_order, group_order=group_order)
    rbf.fit(samples, targets)
    pred = rbf.predict(samples[1])
    assert abs(pred - targets[1]) < 0.05
