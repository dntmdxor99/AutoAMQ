"""Fail-Fast CLI (`autoamq`) for Introspection, VRAM, Search, Export, and Studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from autoamq.ir import DEFAULT_SEARCH_SPECS


def _cmd_introspect(args: argparse.Namespace) -> int:
    import autoamq

    plan = autoamq.introspect(
        args.model,
        vllm_fused=args.vllm_fused,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    autoamq.save_plan(plan, args.output)
    print(
        f"Introspected '{plan.model.repo_id}' ({plan.model.arch_family}, "
        f"{len(plan.model.targets)} targets, {len(plan.model.co_assign_groups)} groups) -> {args.output}"
    )
    return 0


def _cmd_vram(args: argparse.Namespace) -> int:
    import autoamq
    from autoamq.ir import ServingConfig

    plan = autoamq.load_plan(args.plan)
    serving = ServingConfig(
        context_length=args.context_length,
        batch_size=args.batch_size,
        kv_dtype=args.kv_dtype,
        tensor_parallel_size=args.tp,
        max_num_batched_tokens=args.max_batched_tokens,
        vram_budget_gb=args.budget_gb,
    )
    breakdown = autoamq.estimate_vram(
        plan,
        serving=serving,
        solution_id=args.solution_id,
    )
    print(json.dumps(breakdown.model_dump(), indent=2))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    import autoamq
    from autoamq.ir import ServingConfig

    base_plan = autoamq.load_plan(args.plan) if args.plan else None
    serving = ServingConfig(
        context_length=args.context_length,
        batch_size=args.batch_size,
        kv_dtype=args.kv_dtype,
        tensor_parallel_size=args.tp,
        max_num_batched_tokens=args.max_batched_tokens,
        vram_budget_gb=args.budget_gb,
    )

    def _on_progress(event: Any) -> None:
        print(f"[{event.phase}] {event.message}", flush=True)

    plan = autoamq.search(
        args.model,
        plan=base_plan,
        specs=args.specs,
        serving=serving,
        calibration_dataset=args.calibration_dataset,
        num_calib_samples=args.num_calib_samples,
        calib_seq_len=args.calib_seq_len,
        synthetic_calib=args.synthetic_calib,
        generations=args.generations,
        population_size=args.population,
        candidate_wave_size=args.wave_size,
        seed=args.seed,
        vllm_fused=args.vllm_fused,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        progress_cb=_on_progress,
    )

    provenance_meta = (
        f"dataset={args.calibration_dataset}, seq_len={args.calib_seq_len}, "
        f"num_samples={args.num_calib_samples}, seed={args.seed}, revision={args.revision}"
    )
    plan.provenance.notes = (
        f"{plan.provenance.notes} | {provenance_meta}"
        if plan.provenance.notes
        else provenance_meta
    )

    autoamq.save_plan(plan, args.output)
    if plan.active_solution_id is None:
        print(
            f"WARNING: No Pareto solution fits the VRAM budget! {plan.provenance.notes}",
            file=sys.stderr,
        )
    print(f"Saved QuantPlan ({len(plan.pareto_frontier)} Pareto solutions) -> {args.output}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    import autoamq
    from autoamq.exporters.compressed_tensors import CompressedTensorsExporter

    plan = autoamq.load_plan(args.plan)
    if not plan.pareto_frontier:
        print(
            "Error: No searched solution found in this QuantPlan (`pareto_frontier` is empty). "
            "Run `autoamq search` first to generate candidate solutions.",
            file=sys.stderr,
        )
        return 1

    solution_id = args.solution_id or plan.active_solution_id
    if solution_id is None:
        detail = f" ({plan.provenance.notes})" if plan.provenance.notes else ""
        print(
            f"Error: QuantPlan has no active budget-feasible solution{detail}. "
            "Pass `--solution-id` explicitly to export a specific Pareto solution.",
            file=sys.stderr,
        )
        return 1

    exporter = CompressedTensorsExporter()
    issues = exporter.validate(plan, solution_id=solution_id)
    for issue in issues:
        print(f"[{issue.severity}] {issue.code}: {issue.message}")

    result = exporter.export(
        plan=plan,
        model_path=args.model,
        output_dir=str(Path(args.output)),
        solution_id=solution_id,
        track=args.track,
        algorithm=args.algorithm,
        overwrite=args.overwrite,
        dataset=args.dataset,
        trust_remote_code=args.trust_remote_code,
    )
    label = "Track B recipe" if args.track == "track_b" else "Track A checkpoint"
    print(f"Exported {label} -> {result.output_dir}")
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from autoamq.studio.server.app import create_app
    except ImportError:
        print(
            "Error: Studio dependencies are not installed. Install with: pip install 'autoamq[studio]'",
            file=sys.stderr,
        )
        return 1

    if args.reload:
        uvicorn.run(
            "autoamq.studio.server.app:create_app",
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
        description="AutoAMQ v2 — Block-wise Streaming On-the-Fly RTN Mixed-Precision Quantization CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # introspect
    p_intro = subparsers.add_parser(
        "introspect", help="Introspect model graph without loading weights"
    )
    p_intro.add_argument("--model", required=True, help="Hugging Face repo ID or local model path")
    p_intro.add_argument("--revision", default="main", help="Hugging Face model revision")
    p_intro.add_argument("--trust-remote-code", action="store_true", help="Trust remote model code")
    p_intro.add_argument("--output", required=True, help="Output QuantPlan JSON path (*.amq.json)")
    p_intro.add_argument(
        "--vllm-fused",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable vLLM fused co-assignment grouping",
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
    p_vram.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree")
    p_vram.add_argument(
        "--max-batched-tokens",
        type=int,
        default=2048,
        help="Chunked prefill max_num_batched_tokens cap",
    )
    p_vram.add_argument("--budget-gb", type=float, default=None, help="Target VRAM budget in GiB")
    p_vram.add_argument("--solution-id", default=None, help="Pareto solution ID to evaluate")
    p_vram.set_defaults(func=_cmd_vram)

    # search
    p_search = subparsers.add_parser(
        "search", help="Run Block-wise Streaming On-the-Fly RTN AMQ mixed-precision search"
    )
    p_search.add_argument("--model", required=True, help="Hugging Face repo ID or local model path")
    p_search.add_argument("--plan", default=None, help="Optional base QuantPlan JSON from introspect")
    p_search.add_argument("--revision", default="main", help="Hugging Face model revision")
    p_search.add_argument("--trust-remote-code", action="store_true", help="Trust remote model code")
    p_search.add_argument(
        "--specs",
        nargs="+",
        default=list(DEFAULT_SEARCH_SPECS),
        help="Candidate preset QuantSpec IDs",
    )
    p_search.add_argument("--budget-gb", type=float, default=None, help="Target VRAM budget in GiB")
    p_search.add_argument("--context-length", type=int, default=4096, help="Target serving context length")
    p_search.add_argument("--batch-size", type=int, default=1, help="Target serving batch size")
    p_search.add_argument(
        "--kv-dtype",
        choices=["fp16", "bf16", "fp8", "int8"],
        default="bf16",
        help="KV cache dtype",
    )
    p_search.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree")
    p_search.add_argument(
        "--max-batched-tokens",
        type=int,
        default=2048,
        help="Chunked prefill max_num_batched_tokens cap",
    )
    p_search.add_argument(
        "--vllm-fused",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable vLLM fused co-assignment grouping",
    )
    p_search.add_argument("--generations", type=int, default=20, help="NSGA-II generations")
    p_search.add_argument("--population", type=int, default=40, help="NSGA-II population size")
    p_search.add_argument("--wave-size", type=int, default=8, help="Fixed candidate wave size")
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
        default="track_b",
        help="track_a: llm-compressor checkpoint packing, track_b: recipe.yaml + quantization_config.json",
    )
    p_export.add_argument(
        "--algorithm",
        choices=["rtn", "gptq", "awq"],
        default="rtn",
        help="Quantization algorithm",
    )
    p_export.add_argument(
        "--dataset",
        default=None,
        help="Calibration dataset for Track A calibrated algorithms (GPTQ/AWQ/NVFP4)",
    )
    p_export.add_argument("--trust-remote-code", action="store_true", help="Trust remote model code")
    p_export.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in output directory",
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
    """CLI entrypoint for `autoamq` with clean user-facing error handling."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        KeyError,
        ValueError,
        ValidationError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
