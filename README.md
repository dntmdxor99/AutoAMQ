# AutoAMQ v1.0

**On-the-Fly RTN AutoML Mixed-Precision Quantization Compiler, vLLM `compressed-tensors` Exporter & Interactive Studio**

AutoAMQ builds upon the EMNLP 2025 paper *AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models* (`arXiv:2509.12019`), extending it for production text LLMs across **Dense**, **MoE**, and **Mamba / Hybrid (SSM + Attention)** architectures with native **vLLM `compressed-tensors`** deployment.

## Architecture

```text
[HF / Local Model (Dense / MoE / Mamba / Hybrid)]
       │
       ▼  1. ModelGraphIntrospector + ConstraintEngine + VRAMEstimator
[autoamq-core]  ──► On-the-Fly RTN Proxy (Single GPU Scratch Buffer + Block Streaming)
       │        ──► Sensitivity + Thin-Plate Spline RBF Predictor + NSGA-II
       ▼
[Universal IR: QuantPlan v1.0 (*.amq.json)]  ◄──►  [autoamq-studio (Static & Live UI)]
       │
       ▼  CompressedTensorsExporter
[Track A: Streaming RTN Packer | Track B: llm-compressor Recipe]
       │
       ▼
[vLLM Serving (`vllm serve ./output_model`)]
```

## Monorepo Packages

- `packages/autoamq-core` — Model introspector, vLLM co-assignment constraints, VRAM estimator, Pure PyTorch On-the-Fly RTN proxy, block-wise multi-candidate streaming, sensitivity & RBF/MLP predictor, NSGA-II search engine, and `autoamq` CLI.
- `packages/autoamq-exporters` — `BaseExporter` plugin interface and `CompressedTensorsExporter` (validator, `config.json` builder, Track A streaming safetensors bit-packer, Track B `llm-compressor` recipe/script generator).
- `packages/autoamq-studio` — FastAPI + WebSocket live server and React + TypeScript + Vite Studio UI (Matrix Heatmap, Expandable Block Graph, Pareto Explorer, VRAM Breakdown, Client-side RBF What-If, and Export).
- `recipes/` — Shareable self-contained `*.amq.json` `QuantPlan` v1.0 recipes.

## Installation (GPU / Dev Environment)

Using `uv` (recommended):

```bash
uv sync --all-packages --extra dev
```

Or with `pip` in editable mode:

```bash
pip install -e packages/autoamq-core
pip install -e packages/autoamq-exporters
pip install -e "packages/autoamq-studio[dev]"
```

For the Studio Web UI:

```bash
cd packages/autoamq-studio/web
npm install
npm run build   # outputs dist/ served automatically by autoamq-studio
# or npm run dev for Vite HMR alongside FastAPI
```

## Quick Start

```bash
# 1. Introspect model structure & estimate VRAM without downloading weights
autoamq introspect --model Qwen/Qwen3-30B-A3B --output plan.amq.json

# 2. Estimate VRAM for a target serving configuration
autoamq vram --plan plan.amq.json --context-length 16384 --batch-size 1 --budget-gb 24

# 3. Run On-the-Fly RTN AMQ Search
autoamq search --model /path/to/model --specs w4a16_int_g128 w8a8_fp8 bf16 --budget-gb 24 --output recipe.amq.json

# 4. Export vLLM compressed-tensors checkpoint (Track A Streaming RTN Packer from local .safetensors dir)
autoamq export --plan recipe.amq.json --model /path/to/local-model-dir --output ./quantized-model

# Or generate Track B llm-compressor recipe/script (supports HF repo ID or local path)
autoamq export --plan recipe.amq.json --model meta-llama/Llama-3.1-8B-Instruct --output ./recipe-out --track track_b

# 5. Launch AutoAMQ Studio (localhost by default; use SSH port forwarding for remote GPUs)
autoamq studio --host 127.0.0.1 --port 8000
```

> **Studio Live Security Note:** By default, `autoamq studio` binds to `127.0.0.1` and restricts CORS to localhost origins (`5173`/`8000`). Set `AUTOAMQ_CORS_ORIGINS` (comma-separated) to allow additional origins, and optionally set `AUTOAMQ_EXPORT_ROOT` to confine checkpoint pack outputs to a specific base directory.

## Running Tests

```bash
pytest
```

See [docs/autoamq_spec.md](docs/autoamq_spec.md) for the full technical specification.
