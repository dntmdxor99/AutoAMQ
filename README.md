# AutoAMQ v2.0

**Block-wise Streaming On-the-Fly RTN Mixed-Precision Quantization Compiler & vLLM `compressed-tensors` Exporter**

AutoAMQ builds upon the EMNLP 2025 paper *AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models* (`arXiv:2509.12019`), refactored for production text LLMs across **Dense**, **MoE**, and **Mamba / Hybrid (SSM + Attention)** architectures with native **vLLM `compressed-tensors`** and **`llm-compressor`** integration.

## Architecture

```text
[HF / Local Text LLM (Dense / MoE / Mamba / Hybrid)]
       │
       ▼  1. Config-First Introspector + Strict ConstraintEngine + VRAMEstimator
[autoamq]  ──► Pure PyTorch Block-wise Streaming On-the-Fly RTN (Per-Layer Catcher + Fixed Wave)
       │   ──► Fixed-Probe Sensitivity + One-Hot Ridge Surrogate + NSGA-II Exact Archive
       ▼
[Universal IR: QuantPlan v1.0 (*.amq.json)]  ◄──►  [Optional Live Studio (`autoamq[studio]`)]
       │
       ▼  CompressedTensorsExporter (direct `compressed-tensors` validation)
[Track A: `llm-compressor` delegation | Track B: `recipe.yaml` + `quantization_config.json`]
       │
       ▼
[vLLM Serving (`vllm serve ./output_model`)]
```

## Installation

Default install is lightweight (`pydantic`, `pyyaml`, `safetensors`), with optional extras:

```bash
# Core lightweight install (IR, introspect from safetensors, VRAM, Track B export)
pip install -e .

# With PyTorch + Transformers for On-the-Fly RTN search
pip install -e ".[torch]"

# With calibration datasets (`datasets`)
pip install -e ".[torch,calib]"

# With vLLM compressed-tensors + llm-compressor for Track A checkpoint packing
pip install -e ".[torch,vllm]"

# With optional Live Studio API server
pip install -e ".[torch,studio]"
```

## Quick Start (Python API & CLI)

```python
import autoamq

plan = autoamq.introspect("/path/to/model")
vram = autoamq.estimate_vram(plan, serving=autoamq.ServingConfig(context_length=16384, vram_budget_gb=24))
searched = autoamq.search("/path/to/model", plan=plan, specs=["w4a16_int_g128", "w8a8_fp8", "bf16"])
autoamq.export(searched, "/path/to/model", "./out-recipe", track="track_b")
```

```bash
# 1. Introspect model structure without loading weights
autoamq introspect --model /path/to/model --output plan.amq.json

# 2. Estimate VRAM with chunked prefill, Mamba-2, and TP support
autoamq vram --plan plan.amq.json --context-length 16384 --batch-size 1 --tp 1 --budget-gb 24

# 3. Run Block-wise Streaming On-the-Fly RTN AMQ Search (Fail-Fast calibration)
autoamq search --model /path/to/model --plan plan.amq.json \
  --specs w4a16_int_g128 w8a8_fp8 bf16 --budget-gb 24 --output recipe.amq.json

# 4. Export vLLM compressed-tensors recipe (Track B) or pack via llm-compressor (Track A)
autoamq export --plan recipe.amq.json --model /path/to/model --output ./recipe-out --track track_b
autoamq export --plan recipe.amq.json --model /path/to/model --output ./quantized-model --track track_a

# 5. Launch optional Live Studio API server
autoamq studio --host 127.0.0.1 --port 8000
```

## Running Tests

```bash
pytest
```

See [docs/autoamq_spec_v2.md](docs/autoamq_spec_v2.md) for the full v2 technical specification.
