"""Command-line interface (`autoamq`) for Introspection, VRAM, Search, Export, and Studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _introspect_model(
    model_id_or_path: str,
    vllm_fused: bool = True,
    moe_granularity: str = "per_layer_moe",
    revision: str = "main",
) -> Any:
    from autoamq_core.introspect import ModelGraphIntrospector

    introspector = ModelGraphIntrospector(
        vllm_fused_grouping=vllm_fused,
        moe_granularity=moe_granularity,  # type: ignore[arg-type]
    )
    return introspector.introspect_pretrained(model_id_or_path, revision=revision)


def _cmd_introspect(args: argparse.Namespace) -> int:
    from autoamq_core.constraints import ConstraintEngine
    from autoamq_core.hub import save_quant_plan
    from autoamq_core.ir import QuantPlan, get_preset_specs

    model_meta = _introspect_model(
        args.model,
        vllm_fused=args.vllm_fused,
        moe_granularity=args.moe_granularity,
    )
    catalog = get_preset_specs()
    space = ConstraintEngine(catalog=catalog).resolve(model=model_meta)
    slug = model_meta.repo_id.rstrip("/").split("/")[-1].lower().replace(" ", "-")
    plan = QuantPlan(
        recipe_id=f"autoamq/{slug}-introspect",
        model=model_meta,
        quant_catalog=catalog,
        constraints=space.to_constraint_rules(),
    )
    save_quant_plan(plan, args.output)
    print(
        f"Introspected '{model_meta.repo_id}' ({model_meta.arch_family}, "
        f"{len(model_meta.targets)} targets, {len(model_meta.co_assign_groups)} groups) -> {args.output}"
    )
    return 0


def _cmd_vram(args: argparse.Namespace) -> int:
    from autoamq_core.hub import load_quant_plan
    from autoamq_core.ir import ServingConfig
    from autoamq_core.vram import VRAMEstimator

    plan = load_quant_plan(args.plan)
    serving = ServingConfig(
        context_length=args.context_length,
        batch_size=args.batch_size,
        kv_dtype=args.kv_dtype,
        vram_budget_gb=args.budget_gb,
    )
    assignments = plan.resolve_target_assignments(solution_id=args.solution_id)
    breakdown = VRAMEstimator().estimate(
        model=plan.model,
        catalog=plan.quant_catalog,
        assignments=assignments,
        serving=serving,
    )

    print(json.dumps(breakdown.model_dump(), indent=2))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from autoamq_core.hub import save_quant_plan
    from autoamq_core.ir import ServingConfig, get_preset_specs
    from autoamq_core.runtime import build_calibration_inputs, load_model_for_evaluation
    from autoamq_core.search import AMQSearchEngine, SearchConfig

    catalog = get_preset_specs(args.specs)
    model_meta = _introspect_model(args.model, revision=args.revision)
    model = load_model_for_evaluation(args.model, revision=args.revision)

    device = next(model.parameters()).device
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 32000))
    calib_inputs, calib_desc = build_calibration_inputs(
        model_path=args.model,
        dataset=args.calibration_dataset,
        num_samples=args.num_calib_samples,
        seq_len=args.calib_seq_len,
        seed=args.seed,
        synthetic=args.synthetic_calib,
        vocab_size=vocab_size,
        device=device,
        revision=args.revision,
    )

    serving = ServingConfig(
        context_length=args.context_length,
        batch_size=1,
        vram_budget_gb=args.budget_gb,
    )
    search_cfg = SearchConfig(
        generations=args.generations,
        population_size=args.population,
        seed=args.seed,
        calibration_dataset=calib_desc,
    )

    def _on_progress(event: Any) -> None:
        print(f"[{event.phase}] {event.message}", flush=True)

    engine = AMQSearchEngine()
    plan = engine.search(
        model=model,
        model_meta=model_meta,
        calib_inputs=calib_inputs,
        catalog=catalog,
        serving=serving,
        search_config=search_cfg,
        progress_cb=_on_progress,
    )
    plan.provenance.calibration_dataset = calib_desc
    provenance_meta = (
        f"dataset={args.calibration_dataset}, seq_len={args.calib_seq_len}, "
        f"num_samples={args.num_calib_samples}, seed={args.seed}, revision={args.revision}"
    )
    plan.provenance.notes = (
        f"{plan.provenance.notes} | {provenance_meta}"
        if plan.provenance.notes
        else provenance_meta
    )

    save_quant_plan(plan, args.output)
    if plan.active_solution_id is None:
        print(
            f"WARNING: No Pareto solution fits the VRAM budget! {plan.provenance.notes}",
            file=sys.stderr,
        )
    print(f"Saved QuantPlan ({len(plan.pareto_frontier)} Pareto solutions) -> {args.output}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from autoamq_core.hub import load_quant_plan

    try:
        from autoamq_exporters.compressed_tensors import CompressedTensorsExporter
    except ImportError:
        print(
            "Error: 'autoamq-exporters' is not installed. Install with: pip install autoamq-exporters",
            file=sys.stderr,
        )
        return 1

    plan = load_quant_plan(args.plan)
    solution_id = args.solution_id or plan.active_solution_id
    if solution_id is None:
        detail = f" ({plan.provenance.notes})" if plan.provenance.notes else ""
        print(
            f"Error: QuantPlan has no active solution (VRAM budget infeasible){detail}. "
            "Pass --solution-id explicitly to export a specific Pareto solution.",
            file=sys.stderr,
        )
        return 1

    exporter = CompressedTensorsExporter()
    issues = exporter.validate(plan, solution_id=solution_id)
    for issue in issues:
        level = getattr(issue, "severity", "info")
        msg = getattr(issue, "message", str(issue))
        print(f"[{level}] {msg}")

    pack_kwargs: dict[str, Any] = {
        "plan": plan,
        "model_path": args.model,
        "output_dir": str(Path(args.output)),
        "solution_id": solution_id,
        "track": args.track,
    }
    if args.track == "track_b":
        pack_kwargs["algorithm"] = args.algorithm
    else:
        pack_kwargs["overwrite"] = args.overwrite
    result = exporter.pack_checkpoint(**pack_kwargs)
    label = "Track B recipe" if args.track == "track_b" else "Track A checkpoint"
    print(f"Exported {label} -> {result.output_dir}")
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from autoamq_studio.server.app import create_app
    except ImportError:
        print(
            "Error: 'autoamq-studio' extra is not installed. Install with: pip install 'autoamq[studio]'",
            file=sys.stderr,
        )
        return 1

    if args.reload:
        uvicorn.run(
            "autoamq_studio.server.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `autoamq` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="autoamq",
        description="AutoAMQ v1.0 — On-the-Fly RTN AutoML Mixed-Precision Quantization CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # introspect
    p_intro = subparsers.add_parser("introspect", help="Introspect model graph without loading weights")
    p_intro.add_argument("--model", required=True, help="Hugging Face repo ID or local model path")
    p_intro.add_argument("--output", required=True, help="Output QuantPlan JSON path (*.amq.json)")
    p_intro.add_argument(
        "--vllm-fused",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable vLLM fused co-assignment grouping",
    )
    p_intro.add_argument(
        "--moe-granularity",
        choices=["per_layer_moe", "per_expert"],
        default="per_layer_moe",
        help="MoE expert grouping granularity",
    )
    p_intro.set_defaults(func=_cmd_introspect)

    # vram
    p_vram = subparsers.add_parser("vram", help="Estimate serving VRAM breakdown for a QuantPlan")
    p_vram.add_argument("--plan", required=True, help="Input QuantPlan JSON path")
    p_vram.add_argument("--context-length", type=int, default=4096, help="Serving context length")
    p_vram.add_argument("--batch-size", type=int, default=1, help="Serving batch size")
    p_vram.add_argument(
        "--kv-dtype",
        choices=["fp16", "bf16", "fp8", "int8"],
        default="bf16",
        help="KV cache dtype",
    )
    p_vram.add_argument("--budget-gb", type=float, default=None, help="Target VRAM budget in GiB")
    p_vram.add_argument("--solution-id", default=None, help="Pareto solution ID to evaluate")
    p_vram.set_defaults(func=_cmd_vram)

    # search
    p_search = subparsers.add_parser("search", help="Run On-the-Fly RTN AMQ mixed-precision search")
    p_search.add_argument("--model", required=True, help="Hugging Face repo ID or local model path")
    p_search.add_argument("--revision", default="main", help="Hugging Face model revision")
    p_search.add_argument(
        "--specs",
        nargs="+",
        default=["w4a16_int_g128", "w8a8_fp8", "bf16"],
        help="Candidate preset QuantSpec IDs",
    )
    p_search.add_argument("--budget-gb", type=float, default=None, help="Target VRAM budget in GiB")
    p_search.add_argument("--context-length", type=int, default=4096, help="Target serving context length")
    p_search.add_argument("--generations", type=int, default=20, help="NSGA-II generations")
    p_search.add_argument("--population", type=int, default=40, help="NSGA-II population size")
    p_search.add_argument("--seed", type=int, default=42, help="Random seed")
    p_search.add_argument(
        "--calibration-dataset",
        default="wikitext2",
        help="Calibration dataset name (e.g., wikitext2, c4)",
    )
    p_search.add_argument(
        "--num-calib-samples",
        type=int,
        default=8,
        help="Number of calibration token sequences",
    )
    p_search.add_argument(
        "--calib-seq-len",
        type=int,
        default=512,
        help="Sequence length per calibration sample",
    )
    p_search.add_argument(
        "--synthetic-calib",
        action="store_true",
        help="Use seeded synthetic token IDs instead of tokenizer/dataset text",
    )
    p_search.add_argument("--output", required=True, help="Output QuantPlan JSON path (*.amq.json)")
    p_search.set_defaults(func=_cmd_search)

    # export
    p_export = subparsers.add_parser("export", help="Export QuantPlan to vLLM compressed-tensors")
    p_export.add_argument("--plan", required=True, help="Input QuantPlan JSON path")
    p_export.add_argument("--model", required=True, help="Source model path or HF repo ID")
    p_export.add_argument("--output", required=True, help="Output directory")
    p_export.add_argument("--solution-id", default=None, help="Pareto solution ID to export")
    p_export.add_argument(
        "--track",
        choices=["track_a", "track_b"],
        default="track_a",
        help="track_a: Streaming RTN Packer, track_b: llm-compressor recipe",
    )
    p_export.add_argument(
        "--algorithm",
        default="rtn",
        help="Quantization algorithm for Track B llm-compressor recipe",
    )
    p_export.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in Track A output directory",
    )
    p_export.set_defaults(func=_cmd_export)

    # studio
    p_studio = subparsers.add_parser("studio", help="Launch AutoAMQ Studio FastAPI + Web UI server")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_studio.add_argument("--port", type=int, default=8000, help="Bind port")
    p_studio.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    p_studio.set_defaults(func=_cmd_studio)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `autoamq`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
