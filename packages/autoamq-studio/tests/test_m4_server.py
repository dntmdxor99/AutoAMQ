"""FastAPI TestClient tests for AutoAMQ Studio server endpoints (Milestone 4)."""

from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from autoamq_core.hub import (
    compute_model_fingerprint,
    load_quant_plan,
    save_quant_plan,
    verify_fingerprint,
)
from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    QuantTarget,
    SurrogatePredictorData,
)
from autoamq_studio.server.app import create_app

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _build_compact_plan(slug: str, arch_family: str) -> QuantPlan:
    """Build a compact 2-layer `QuantPlan` fixture with valid fingerprint and RBF surrogate."""
    targets: list[QuantTarget] = [
        QuantTarget(
            name="model.embed_tokens",
            role="embed",
            module_type="Embedding",
            shape=[4096, 512],
        )
    ]
    co_assign_groups: dict[str, list[str]] = {}
    group_order: list[str] = []
    sensitivity: dict[str, float] = {}

    for layer_idx in range(2):
        pfx = f"model.layers.{layer_idx}"
        lid = f"L{layer_idx:02d}"
        if arch_family == "hybrid" and layer_idx == 1:
            targets.extend(
                [
                    QuantTarget(
                        name=f"{pfx}.mixer.in_proj",
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="ssm",
                        module_type="Linear",
                        shape=[2048, 512],
                        co_assign_group_id=f"{lid}_ssm_in",
                    ),
                    QuantTarget(
                        name=f"{pfx}.mixer.conv1d",
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="ssm",
                        module_type="Conv1d",
                        shape=[1024, 1, 4],
                        co_assign_group_id=f"{lid}_conv1d",
                    ),
                    QuantTarget(
                        name=f"{pfx}.mixer.A_log",
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="ssm",
                        module_type="Param",
                        shape=[1024, 16],
                        co_assign_group_id=f"{lid}_A_log",
                    ),
                    QuantTarget(
                        name=f"{pfx}.mixer.out_proj",
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="ssm",
                        module_type="Linear",
                        shape=[512, 1024],
                        co_assign_group_id=f"{lid}_ssm_out",
                    ),
                ]
            )
            group_order.extend([f"{lid}_ssm_in", f"{lid}_ssm_out"])
            sensitivity[f"{lid}_ssm_in"] = 0.025
            sensitivity[f"{lid}_ssm_out"] = 0.022
        else:
            qkv = [
                f"{pfx}.self_attn.q_proj",
                f"{pfx}.self_attn.k_proj",
                f"{pfx}.self_attn.v_proj",
            ]
            co_assign_groups[f"{lid}_qkv"] = qkv
            targets.extend(
                [
                    QuantTarget(
                        name=qkv[0],
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="attention",
                        module_type="Linear",
                        shape=[512, 512],
                        co_assign_group_id=f"{lid}_qkv",
                    ),
                    QuantTarget(
                        name=qkv[1],
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="attention",
                        module_type="Linear",
                        shape=[256, 512],
                        co_assign_group_id=f"{lid}_qkv",
                    ),
                    QuantTarget(
                        name=qkv[2],
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="attention",
                        module_type="Linear",
                        shape=[256, 512],
                        co_assign_group_id=f"{lid}_qkv",
                    ),
                    QuantTarget(
                        name=f"{pfx}.self_attn.o_proj",
                        layer_idx=layer_idx,
                        block_id=lid,
                        role="attention",
                        module_type="Linear",
                        shape=[512, 512],
                        co_assign_group_id=f"{lid}_o",
                    ),
                ]
            )
            group_order.extend([f"{lid}_qkv", f"{lid}_o"])
            sensitivity[f"{lid}_qkv"] = 0.031
            sensitivity[f"{lid}_o"] = 0.027

        gu = [f"{pfx}.mlp.gate_proj", f"{pfx}.mlp.up_proj"]
        co_assign_groups[f"{lid}_gate_up"] = gu
        targets.extend(
            [
                QuantTarget(
                    name=gu[0],
                    layer_idx=layer_idx,
                    block_id=lid,
                    role="mlp",
                    module_type="Linear",
                    shape=[1024, 512],
                    co_assign_group_id=f"{lid}_gate_up",
                ),
                QuantTarget(
                    name=gu[1],
                    layer_idx=layer_idx,
                    block_id=lid,
                    role="mlp",
                    module_type="Linear",
                    shape=[1024, 512],
                    co_assign_group_id=f"{lid}_gate_up",
                ),
                QuantTarget(
                    name=f"{pfx}.mlp.down_proj",
                    layer_idx=layer_idx,
                    block_id=lid,
                    role="mlp",
                    module_type="Linear",
                    shape=[512, 1024],
                    co_assign_group_id=f"{lid}_down",
                ),
            ]
        )
        group_order.extend([f"{lid}_gate_up", f"{lid}_down"])
        sensitivity[f"{lid}_gate_up"] = 0.018
        sensitivity[f"{lid}_down"] = 0.020

    targets.append(
        QuantTarget(
            name="lm_head",
            role="lm_head",
            module_type="Linear",
            shape=[4096, 512],
        )
    )

    model_meta = ModelMetadata(
        repo_id=f"test/{slug}",
        arch_family=arch_family,  # type: ignore[arg-type]
        model_type="nemotron_h" if arch_family == "hybrid" else "llama",
        config_snapshot={
            "hidden_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 4096,
        },
        targets=targets,
        co_assign_groups=co_assign_groups,
    )
    model_meta = model_meta.model_copy(
        update={"fingerprint": compute_model_fingerprint(model_meta)}
    )

    catalog = {
        k: PRESET_CATALOG[k] for k in ("nvfp4", "w4a16_int_g128", "w8a8_fp8", "bf16")
    }
    constraints: dict[str, ConstraintRule] = {
        "model.embed_tokens": ConstraintRule(mode="skip", reason="default_guard:embed_skip"),
        "lm_head": ConstraintRule(mode="skip", reason="default_guard:lm_head_skip"),
    }
    if arch_family == "hybrid":
        constraints["model.layers.1.mixer.conv1d"] = ConstraintRule(
            mode="skip", reason="default_guard:conv1d_skip"
        )
        constraints["model.layers.1.mixer.A_log"] = ConstraintRule(
            mode="skip", reason="default_guard:param_skip"
        )

    spec_order = ["nvfp4", "w4a16_int_g128", "w8a8_fp8", "bf16"]
    tiers = [
        ("p_00", 4.5, 0.020, "nvfp4"),
        ("p_01", 5.0, 0.015, "w4a16_int_g128"),
        ("p_02", 6.2, 0.010, "w4a16_int_g128"),
        ("p_03", 8.0, 0.005, "w8a8_fp8"),
        ("p_04", 10.5, 0.002, "w8a8_fp8"),
    ]
    frontier: list[ParetoPoint] = []
    for sol_id, bpw, jsd, default_spec in tiers:
        asgn: dict[str, str] = {"model.embed_tokens": "bf16", "lm_head": "bf16"}
        if arch_family == "hybrid":
            asgn["L01_conv1d"] = "bf16"
            asgn["L01_A_log"] = "bf16"
        for idx, gid in enumerate(group_order):
            asgn[gid] = "w8a8_fp8" if (sol_id == "p_02" and idx % 2 == 0) else (
                "bf16" if (sol_id == "p_04" and idx == 0) else default_spec
            )
        frontier.append(
            ParetoPoint(
                id=sol_id,
                avg_bpw=bpw,
                weight_gb=round(model_meta.total_params * bpw / 8 / 1024**3, 6),
                pred_jsd=jsd,
                exact_jsd=jsd,
                assignments=asgn,
            )
        )

    surrogate = SurrogatePredictorData(
        type="rbf_v1",
        spec_order=spec_order,
        group_order=group_order,
        centers=[[float(spec_order.index(pt.assignments[g])) for g in group_order] for pt in frontier],
        weights=[0.0] * len(frontier),
        bias=0.025,
        linear_weights=[-0.001] * len(group_order),
        kernel="thin_plate_spline",
    )

    return QuantPlan(
        recipe_id=f"autoamq/{slug}",
        model=model_meta,
        quant_catalog=catalog,
        constraints=constraints,
        sensitivity=sensitivity,
        pareto_frontier=frontier,
        active_solution_id="p_04",
        surrogate_predictor=surrogate,
        provenance=Provenance(calibration_dataset="wikitext2", notes="Compact test fixture"),
    )


@pytest.fixture()
def recipes_dir(tmp_path: Path) -> Path:
    rdir = tmp_path / "recipes"
    save_quant_plan(_build_compact_plan("demo-dense-2l", "dense"), rdir / "demo-dense-2l.amq.json")
    save_quant_plan(_build_compact_plan("demo-hybrid-2l", "hybrid"), rdir / "demo-hybrid-2l.amq.json")
    return rdir


@pytest.fixture()
def client(recipes_dir: Path) -> TestClient:
    app = create_app(recipes_dir=recipes_dir, static_dir=Path("/nonexistent-static"))
    return TestClient(app)


def _tiny_introspected_plan(client: TestClient) -> dict[str, Any]:
    resp = client.post(
        "/api/introspect",
        json={
            "repo_id": "test/tiny-llama",
            "tensor_shapes": {
                "model.embed_tokens.weight": [4096, 512],
                "model.layers.0.self_attn.q_proj.weight": [512, 512],
                "model.layers.0.self_attn.k_proj.weight": [256, 512],
                "model.layers.0.self_attn.v_proj.weight": [256, 512],
                "model.layers.0.self_attn.o_proj.weight": [512, 512],
                "model.layers.0.mlp.gate_proj.weight": [1024, 512],
                "model.layers.0.mlp.up_proj.weight": [1024, 512],
                "model.layers.0.mlp.down_proj.weight": [512, 1024],
                "model.layers.1.self_attn.q_proj.weight": [512, 512],
                "model.layers.1.self_attn.k_proj.weight": [256, 512],
                "model.layers.1.self_attn.v_proj.weight": [256, 512],
                "model.layers.1.self_attn.o_proj.weight": [512, 512],
                "model.layers.1.mlp.gate_proj.weight": [1536, 512],
                "model.layers.1.mlp.up_proj.weight": [1536, 512],
                "model.layers.1.mlp.down_proj.weight": [512, 1536],
                "model.norm.weight": [512],
                "lm_head.weight": [4096, 512],
            },
            "serving": {
                "context_length": 2048,
                "batch_size": 1,
                "kv_dtype": "bf16",
                "vram_budget_gb": 8.0,
            },
        },
    )
    assert resp.status_code == 200
    return resp.json()["plan"]


def _poll_job_until_done(client: TestClient, job_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/search/status/{job_id}")
        assert resp.status_code == 200
        status = resp.json()
        if status["status"] in ("completed", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError(f"Job '{job_id}' did not finish within {timeout_s}s.")


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "1.0.0"
    assert isinstance(payload["torch_available"], bool)
    assert isinstance(payload["live_gpu"], bool)


def test_cors_default_origins(client: TestClient) -> None:
    allowed = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    disallowed = client.options(
        "/api/health",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None


def test_recipes_list_and_get(client: TestClient, recipes_dir: Path) -> None:
    resp = client.get("/api/recipes")
    assert resp.status_code == 200
    items = resp.json()
    ids = {item["id"] for item in items}
    assert {"demo-dense-2l", "demo-hybrid-2l"}.issubset(ids)

    detail_resp = client.get("/api/recipes/demo-dense-2l")
    assert detail_resp.status_code == 200
    plan = detail_resp.json()
    assert plan["schema_version"] == "1.0"
    assert plan["model"]["arch_family"] == "dense"
    assert len(plan["pareto_frontier"]) >= 5
    assert plan["surrogate_predictor"]["kernel"] == "thin_plate_spline"

    loaded = load_quant_plan(recipes_dir / "demo-dense-2l.amq.json")
    assert verify_fingerprint(loaded, loaded.model) is True


def test_vram_estimate_endpoint(client: TestClient) -> None:
    plan = client.get("/api/recipes/demo-hybrid-2l").json()
    resp = client.post(
        "/api/vram/estimate",
        json={
            "plan": plan,
            "serving": {
                "context_length": 8192,
                "batch_size": 4,
                "kv_dtype": "bf16",
                "ssm_state_dtype": "fp32",
                "ssm_conv_dtype": "bf16",
                "vram_budget_gb": 16.0,
            },
            "solution_id": "p_04",
        },
    )
    assert resp.status_code == 200
    vram = resp.json()
    assert vram["weights_gb"] > 0
    assert vram["kv_cache_gb"] > 0
    assert vram["ssm_state_gb"] > 0
    assert vram["cache_mode"] == "hybrid"
    assert vram["total_gb"] >= vram["weights_gb"]


def test_introspect_from_tensor_shapes(client: TestClient) -> None:
    plan = _tiny_introspected_plan(client)
    assert plan["model"]["arch_family"] == "dense"
    assert len(plan["model"]["targets"]) == 16
    assert plan["model"]["non_target_params"] == 512


def test_export_compressed_tensors_endpoint(client: TestClient) -> None:
    plan = client.get("/api/recipes/demo-dense-2l").json()
    resp = client.post(
        "/api/export/compressed-tensors",
        json={
            "plan": plan,
            "solution_id": "p_04",
            "include_yaml": True,
        },
    )
    assert resp.status_code == 200
    out = resp.json()
    assert out["valid"] is True
    qcfg = out["quantization_config"]
    assert qcfg["quant_method"] == "compressed-tensors"
    assert qcfg["format"] == "mixed-precision"
    assert "config_groups" in qcfg
    assert isinstance(out["llm_compressor_yaml"], str) and len(out["llm_compressor_yaml"]) > 0


def test_export_security_guards(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = client.get("/api/recipes/demo-dense-2l").json()
    same_dir = tmp_path / "model"
    same_dir.mkdir()
    same_resp = client.post(
        "/api/export/compressed-tensors",
        json={
            "plan": plan,
            "solution_id": "p_04",
            "model_path": str(same_dir),
            "output_dir": str(same_dir),
        },
    )
    assert same_resp.status_code == 422

    allowed_root = tmp_path / "exports"
    allowed_root.mkdir()
    monkeypatch.setenv("AUTOAMQ_EXPORT_ROOT", str(allowed_root))
    outside_resp = client.post(
        "/api/export/compressed-tensors",
        json={
            "plan": plan,
            "solution_id": "p_04",
            "model_path": str(same_dir),
            "output_dir": str(tmp_path / "outside"),
        },
    )
    assert outside_resp.status_code == 403


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_live_search_polling_and_ws(client: TestClient) -> None:
    plan = _tiny_introspected_plan(client)
    start_resp = client.post(
        "/api/search/start",
        json={
            "plan": plan,
            "use_synthetic": True,
            "generations": 1,
            "population_size": 4,
            "num_calibration_samples": 2,
            "seq_len": 32,
            "candidate_specs": ["w4a16_int_g128", "w8a8_fp8", "bf16"],
        },
    )
    assert start_resp.status_code == 200
    job_id = start_resp.json()["job_id"]

    final = _poll_job_until_done(client, job_id)
    assert final["status"] == "completed", final.get("error")
    assert final["plan"] is not None
    assert len(final["plan"]["pareto_frontier"]) >= 1

    ws_start = client.post(
        "/api/search/start",
        json={
            "plan": plan,
            "use_synthetic": True,
            "generations": 1,
            "population_size": 4,
            "num_calibration_samples": 2,
            "seq_len": 32,
        },
    )
    assert ws_start.status_code == 200
    ws_job_id = ws_start.json()["job_id"]

    terminal_event: dict[str, Any] | None = None
    with client.websocket_connect(f"/api/search/ws/{ws_job_id}") as ws:
        for _ in range(50):
            evt = ws.receive_json()
            if evt.get("status") in ("completed", "failed"):
                terminal_event = evt
                break
    assert terminal_event is not None
    assert terminal_event["status"] == "completed", terminal_event.get("error")
    assert terminal_event.get("plan") is not None


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_reoptimize_preserves_user_locks(client: TestClient) -> None:
    plan = _tiny_introspected_plan(client)
    plan["constraints"]["L00_qkv"] = {
        "mode": "lock",
        "spec_id": "w8a8_fp8",
        "reason": "user_ui_lock",
    }

    resp = client.post(
        "/api/search/reoptimize",
        json={
            "plan": plan,
            "use_synthetic": True,
            "generations": 1,
            "population_size": 4,
            "num_calibration_samples": 2,
            "seq_len": 32,
        },
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    final = _poll_job_until_done(client, job_id)
    assert final["status"] == "completed", final.get("error")
    updated_plan = final["plan"]
    assert updated_plan is not None
    assert updated_plan["constraints"]["L00_qkv"]["mode"] == "lock"
    assert updated_plan["constraints"]["L00_qkv"]["spec_id"] == "w8a8_fp8"
    assert len(updated_plan["pareto_frontier"]) >= 1
    for pt in updated_plan["pareto_frontier"]:
        assert pt["assignments"]["L00_qkv"] == "w8a8_fp8"


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_verify_exact_synthetic(client: TestClient) -> None:
    plan = _tiny_introspected_plan(client)
    resp = client.post(
        "/api/verify/exact",
        json={
            "plan": plan,
            "solution_id": "p_00",
            "use_synthetic": True,
            "num_samples": 2,
            "seq_len": 32,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "verified", data["message"]
    assert data["exact_jsd"] is not None
    assert math.isfinite(data["exact_jsd"])
