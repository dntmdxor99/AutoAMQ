"""M4 tests: Python facade, Fail-Fast CLI, no silent calibration fallback, and hardened Studio API."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM

import autoamq
from autoamq.cli import main as cli_main
from autoamq.runtime import build_calibration_inputs
from autoamq.studio.server.app import create_app
from autoamq.studio.server.jobs import SearchJobManager


@pytest.fixture()
def tiny_llama_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "tiny_llama"
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(model_dir, safe_serialization=True)
    return model_dir


def test_python_facade_e2e_on_real_tiny_llama(tiny_llama_dir: Path, tmp_path: Path) -> None:
    plan = autoamq.introspect(tiny_llama_dir)
    assert plan.model.arch_family == "dense"
    assert len(plan.model.targets) > 0

    vram = autoamq.estimate_vram(plan, serving=autoamq.ServingConfig(context_length=256, vram_budget_gb=16.0))
    assert vram.total_gb > 0
    assert vram.fits_budget is True

    searched = autoamq.search(
        tiny_llama_dir,
        plan=plan,
        specs=["w4a16_int_g128", "w8a8_fp8", "bf16"],
        serving=autoamq.ServingConfig(context_length=256, vram_budget_gb=16.0),
        num_calib_samples=2,
        calib_seq_len=16,
        synthetic_calib=True,
        generations=1,
        population_size=6,
        candidate_wave_size=3,
    )
    assert searched.pareto_frontier
    assert searched.active_solution_id is not None

    out_dir = tmp_path / "exported_recipe"
    res = autoamq.export(searched, tiny_llama_dir, out_dir, track="track_b")
    assert (out_dir / "recipe.yaml").is_file()
    assert (out_dir / "quantization_config.json").is_file()
    assert res.config_dict["quant_method"] == "compressed-tensors"


def test_fail_fast_calibration_never_silently_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    # Block datasets import -> must raise explicit RuntimeError, NEVER silent 6-sentence fallback
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets|tokenizer"):
        build_calibration_inputs(
            model_path="nonexistent-model-path",
            dataset="wikitext2",
            synthetic=False,
        )


def test_cli_e2e_and_fail_fast_errors(tiny_llama_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan_path = tmp_path / "introspect.amq.json"
    searched_path = tmp_path / "searched.amq.json"
    export_dir = tmp_path / "cli_export"

    # 1. introspect
    rc = cli_main(["introspect", "--model", str(tiny_llama_dir), "--output", str(plan_path)])
    assert rc == 0
    assert plan_path.is_file()

    # 2. export on unsearched introspect plan -> clean exit 1 with clear "No searched solution found"
    rc_unsearched = cli_main(
        ["export", "--plan", str(plan_path), "--model", str(tiny_llama_dir), "--output", str(export_dir)]
    )
    assert rc_unsearched == 1
    assert "No searched solution found" in capsys.readouterr().err

    # 3. vram with symmetric options (--tp, --batch-size, --kv-dtype)
    rc_vram = cli_main(
        ["vram", "--plan", str(plan_path), "--context-length", "256", "--batch-size", "2", "--tp", "1"]
    )
    assert rc_vram == 0
    vram_json = json.loads(capsys.readouterr().out)
    assert "total_gb" in vram_json

    # 4. search with bad spec fails fast with exit 1 (no traceback)
    rc_bad_spec = cli_main(
        [
            "search",
            "--model",
            str(tiny_llama_dir),
            "--specs",
            "totally_fake_spec",
            "--synthetic-calib",
            "--output",
            str(searched_path),
        ]
    )
    assert rc_bad_spec == 1
    assert "Unknown preset QuantSpec" in capsys.readouterr().err

    # 5. search linked with --plan -> export track_b
    rc_search = cli_main(
        [
            "search",
            "--model",
            str(tiny_llama_dir),
            "--plan",
            str(plan_path),
            "--specs",
            "w4a16_int_g128",
            "w8a8_fp8",
            "bf16",
            "--generations",
            "1",
            "--population",
            "6",
            "--wave-size",
            "3",
            "--num-calib-samples",
            "2",
            "--calib-seq-len",
            "16",
            "--synthetic-calib",
            "--output",
            str(searched_path),
        ]
    )
    assert rc_search == 0
    assert searched_path.is_file()

    rc_exp = cli_main(
        [
            "export",
            "--plan",
            str(searched_path),
            "--model",
            str(tiny_llama_dir),
            "--output",
            str(export_dir),
            "--track",
            "track_b",
        ]
    )
    assert rc_exp == 0
    assert (export_dir / "recipe.yaml").is_file()


def test_studio_server_hardening_and_live_endpoints(
    tiny_llama_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(static_dir=tmp_path / "missing_dist")
    with TestClient(app) as client:
        # Root returns 200 HTML fallback instead of 404 when web/dist is absent
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "AutoAMQ Studio API Server" in r_root.text

        # Health check
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["version"] == "2.0.0"

        # Legacy recipes Path Traversal endpoint is completely removed (404)
        r_trav = client.get("/api/recipes/..%2F..%2Fetc%2Fpasswd")
        assert r_trav.status_code == 404

        # Introspect & VRAM estimate
        r_intro = client.post(
            "/api/introspect",
            json={"repo_id": str(tiny_llama_dir), "preset_specs": ["w4a16_int_g128", "w8a8_fp8", "bf16"]},
        )
        assert r_intro.status_code == 200
        plan_payload = r_intro.json()["plan"]

        r_vram = client.post(
            "/api/vram/estimate",
            json={"plan": plan_payload, "serving": {"context_length": 512, "tensor_parallel_size": 2}},
        )
        assert r_vram.status_code == 200
        assert r_vram.json()["tensor_parallel_size"] == 2

        # Export preview + path confinement guard
        allowed_root = tmp_path / "exports"
        allowed_root.mkdir()
        monkeypatch.setenv("AUTOAMQ_EXPORT_ROOT", str(allowed_root))

        r_escape = client.post(
            "/api/export/compressed-tensors",
            json={
                "plan": plan_payload,
                "model_path": str(tiny_llama_dir),
                "output_dir": str(tmp_path / "outside"),
            },
        )
        assert r_escape.status_code == 403

        r_preview = client.post(
            "/api/export/compressed-tensors",
            json={"plan": plan_payload, "include_yaml": True},
        )
        assert r_preview.status_code == 200
        assert r_preview.json()["valid"] is True
        assert r_preview.json()["quantization_config"]["quant_method"] == "compressed-tensors"

        # Live search job + WebSocket stream + completion
        r_start = client.post(
            "/api/search/start",
            json={
                "plan": plan_payload,
                "model_path": str(tiny_llama_dir),
                "synthetic_calib": True,
                "num_calibration_samples": 2,
                "seq_len": 16,
                "population_size": 6,
                "generations": 1,
                "candidate_wave_size": 3,
            },
        )
        assert r_start.status_code == 200
        job_id = r_start.json()["job_id"]

        with client.websocket_connect(f"/api/search/ws/{job_id}") as ws:
            seen_final = False
            for _ in range(30):
                msg = json.loads(ws.receive_text())
                if msg.get("status") in ("completed", "failed", "cancelled"):
                    assert msg["status"] == "completed", msg
                    seen_final = True
                    break
            assert seen_final

        # Exact verification endpoint
        r_verify = client.post(
            "/api/verify/exact",
            json={
                "plan": plan_payload,
                "model_path": str(tiny_llama_dir),
                "synthetic_calib": True,
                "num_samples": 2,
                "seq_len": 16,
            },
        )
        assert r_verify.status_code == 200
        assert r_verify.json()["status"] == "verified"
        assert r_verify.json()["exact_jsd"] is not None


@pytest.mark.asyncio
async def test_job_manager_semaphore_cancel_and_lru_eviction() -> None:
    mgr = SearchJobManager(max_jobs=2)
    j1 = mgr.create_job("search", None, 1)
    j2 = mgr.create_job("search", None, 1)
    mgr.cancel_job(j1)
    assert mgr.get_status(j1).status == "cancelled"  # type: ignore[union-attr]
    # Creating a 3rd job evicts the oldest finished/cancelled job (j1)
    j3 = mgr.create_job("search", None, 1)
    assert mgr.get_status(j1) is None
    assert mgr.get_status(j2) is not None
    assert mgr.get_status(j3) is not None
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_job_manager_cancel_holds_gpu_semaphore_until_worker_exits() -> None:
    """Regression P2: cancelling a running GPU job must not release gpu_semaphore prematurely."""
    import threading

    mgr = SearchJobManager()
    w1_started = threading.Event()
    w1_release = threading.Event()
    timeline: list[str] = []

    def _worker1(_emit, cancel_event):
        timeline.append("w1_start")
        w1_started.set()
        assert cancel_event.wait(timeout=2.0)
        # Simulate brief GPU cleanup after observing cancel_event
        w1_release.wait(timeout=2.0)
        timeline.append("w1_exit")
        return "done"

    def _worker2(_emit, _cancel_event):
        timeline.append("w2_start")
        return "done"

    j1 = mgr.create_job("search", None, 1)
    j2 = mgr.create_job("search", None, 1)
    mgr.launch(j1, _worker1)
    await asyncio.to_thread(w1_started.wait, 2.0)

    mgr.launch(j2, _worker2)
    await asyncio.sleep(0.05)
    mgr.cancel_job(j1)
    assert mgr.get_status(j1).status == "cancelled"  # type: ignore[union-attr]

    # Even after cancel_job(j1), w2 MUST NOT start while w1 is still inside executor thread
    await asyncio.sleep(0.1)
    assert "w2_start" not in timeline, f"gpu_semaphore released early: {timeline}"

    # Let w1 exit -> w2 should now acquire gpu_semaphore and complete
    w1_release.set()
    for _ in range(50):
        st2 = mgr.get_status(j2)
        if st2 is not None and st2.status == "completed":
            break
        await asyncio.sleep(0.02)

    assert timeline == ["w1_start", "w1_exit", "w2_start"]
    assert mgr.get_status(j2).status == "completed"  # type: ignore[union-attr]
    await mgr.shutdown()
