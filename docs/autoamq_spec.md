# AutoAMQ v1.0 기술 명세서 (Technical Specification)

> [!NOTE]
> 본 문서는 EMNLP 2025 논문 **AMQ (*Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models*)**을 기반으로, MoE·Mamba 등 최신 텍스트 LLM 아키텍처 지원, vLLM `compressed-tensors` 네이티브 서빙 통합, 레시피 공유 생태계 및 인터랙티브 Studio UI까지 확장한 **AutoAMQ v1.0**의 공식 설계 명세서입니다.

---

## 1. 개요 및 설계 원칙 (Overview & Guiding Principles)

### 1.1 배경 및 목표
기존 연구용 AMQ 구현체는 Dense LLM 중심의 `2/3/4-bit` weight-only 탐색에 초점이 맞추어져 있었으나, 실전 배포 환경에서는 다음 요구사항을 동시에 충족해야 합니다.
1. **아키텍처 범용성**: Dense Transformer뿐 아니라 Mixture-of-Experts(MoE), Mamba 및 Hybrid(SSM + Attention) 모델까지 일관된 파이프라인으로 지원.
2. **포맷 확장성**: `W2A16/W3A16/W4A16/W8A16`뿐만 아니라 `W8A8_INT8`, `W8A8_FP8`, `NVFP4/MXFP4`, `BF16/FP16` 등 Weight + Activation 혼합 포맷을 자유롭게 탐색.
3. **메모리 효율성**: 대형 모델(30B~70B+)에서도 후보별 가중치 사본을 CPU/GPU 메모리에 중복 적재하지 않고 On-the-Fly로 탐색 및 패킹.
4. **프로덕션 직결성**: 탐색 결과가 vLLM의 표준 `compressed-tensors`(`mixed-precision`) 포맷으로 즉시 변환되어 서빙 가능.
5. **시각화 및 협업**: 모델 구조를 UI로 직접 보며 레이어별 비트를 확인·편집·고정(Lock)하고, 경량 레시피 파일(`QuantPlan`)을 통해 팀 및 커뮤니티와 공유.

### 1.2 핵심 설계 원칙
1. **Simple-First & Incremental**: v1.0에서는 가장 핵심적인 경로(Pure PyTorch On-the-Fly RTN + vLLM `compressed-tensors` + 경량 Studio)만 견고하게 구현하고, 커널 최적화나 부가 익스포터는 플러그인 슬롯만 열어둔 채 점진적으로 확장합니다.
2. **3-Layer 완전 분리**: `autoamq-core`(탐색/IR/VRAM), `autoamq-exporters`(직렬화/변환), `autoamq-studio`(시각화/UI)를 독립 패키지로 분리하여 의존성 충돌을 차단하고, 외부 라이브러리 패치(PR) 시 코어만 단독으로 재사용할 수 있게 합니다.
3. **On-the-Fly RTN 단일화**: HQQ 등 특정 아키텍처에 종속되는 사전 캐싱 방식을 제거하고, 순수 PyTorch 기반의 On-the-Fly RTN(Round-to-Nearest) Fake-Quant로 탐색과 기본 패킹을 일원화합니다.
4. **vLLM `compressed-tensors` 1급 지원**: vLLM의 Fused Layer(`qkv_proj`, `gate_up_proj`, `FusedMoE`) 제약을 탐색 단계의 Constraint로 내재화하여, 생성된 레시피가 vLLM에서 오류 없이 로드·서빙되도록 보장합니다.
5. **`QuantPlan` 단일 진실 공급원(SSOT)**: 탐색 결과, 제약 조건, 민감도, Pareto Frontier, Surrogate Predictor 가중치를 하나의 JSON 스키마로 캡슐화하여 CLI·Studio·Exporter가 모두 동일한 IR을 참조합니다.

### 1.3 v1.0 범위 및 제외 사항 (Scope vs. Out-of-Scope)

| 구분 | v1.0 In-Scope (구현 대상) | v1.0 Out-of-Scope (이연 / 제외) |
|---|---|---|
| **지원 모델 패밀리** | 텍스트 LLM 전용: Dense Transformer, MoE, Mamba / Hybrid(SSM + Attention) | VLM (Vision-Language Model, Vision Encoder, 이미지 토큰 KV 캐시) |
| **양자화 Proxy & 실행** | 100% Pure PyTorch On-the-Fly RTN (`torch.compile` 선택적 적용 가능) | HQQ 제거, 커스텀 CUDA / Triton 커널 직접 구현(향후 커널 훅으로 확장) |
| **후보 포맷 선택** | `W2A16`, `W3A16`, `W4A16`, `W8A16`, `W8A8_INT8`, `W8A8_FP8`, `NVFP4`, `MXFP4`, `BF16/FP16` 중 **사용자가 직접 후보군 설정** | GPU SM 아키텍처별 자동 커널 제한 매트릭스 강제(예: H100에서 탐색 후 B200 배포 시나리오를 막지 않음) |
| **배포 백엔드 / 포맷** | **vLLM 네이티브 `compressed-tensors`** (`mixed-precision`, `config_groups`, `ignore`) + `llm-compressor` 레시피 출력 | `GPTQModel`, `llama.cpp`, `TorchAO` 실제 구현체 (`BaseExporter` 확장 인터페이스만 정의) |
| **VRAM 계산기** | Packed Weights + Metadata, KV Cache(MHA/GQA/MLA), Mamba SSM State Cache, Runtime 마진 | VLM 이미지 인코딩 버퍼 및 비전 토큰 KV 계산 |
| **Studio UI** | Static Zero-GPU 모드(레시피 뷰어/편집/What-If/Export) + Live GPU 모드(FastAPI + WebSocket) | 다중 사용자 클라우드 인증/DB 호스팅 인프라 |

---

## 2. 전체 시스템 아키텍처 (System Architecture)

### 2.1 시스템 데이터 흐름

```mermaid
flowchart TD
    M["HF / Local Model (Dense / MoE / Mamba)"] --> I["1. Model Graph Introspector"]
    U["User Config (Candidate QuantSpecs + VRAM Target)"] --> CE["2. Constraint Engine"]
    I --> CE
    I --> VE["3. Precision VRAM Estimator"]
    U --> VE

    CE --> SE["4. AMQ Search Engine (NSGA-II + RBF Predictor)"]
    VE --> SE
    SE <--> PX["On-the-Fly RTN Proxy (Single GPU Scratch Buffer + Block Streaming)"]

    SE --> IR["Universal IR: QuantPlan v1.0 JSON"]
    IR <--> ST["AutoAMQ Studio UI (Heatmap / Graph / Pareto / What-If)"]
    IR --> EX["CompressedTensorsExporter"]

    EX --> TA["Track A: Streaming RTN Packer (Default)"]
    EX --> TB["Track B: llm-compressor Recipe (Optional)"]
    TA --> CK["vLLM Checkpoint (compressed-tensors mixed-precision)"]
    TB --> CK
    CK --> VLLM["vLLM Serving Engine"]
```

### 2.2 Monorepo 패키지 구조

```text
AutoAMQ/
├── pyproject.toml
├── packages/
│   ├── autoamq-core/                  # 순수 PyTorch + NumPy/SciPy + Pydantic (UI/백엔드 의존성 0)
│   │   ├── pyproject.toml
│   │   └── src/autoamq_core/
│   │       ├── ir/                    # QuantSpec, QuantTarget, ConstraintRule, QuantPlan 스키마
│   │       ├── introspect/            # Dense / MoE / Mamba 그래프 파싱, Role 태깅, Fusion 그룹핑
│   │       ├── vram/                  # 정밀 VRAM 계산기 (Weights + MHA/GQA/MLA + SSM State + Runtime)
│   │       ├── constraints/           # Prior Pruning, vLLM Co-Assignment, 아키텍처 보호, Lock/Range
│   │       ├── proxy/                 # Pure PyTorch On-the-Fly RTN (W/A), Scratch Buffer, Block Streaming
│   │       ├── search/                # JSD Sensitivity, RBF/MLP Quality Predictor, NSGA-II 탐색기
│   │       └── hub/                   # QuantPlan 직렬화, fingerprint 검증, 레시피 로드/병합
│   │
│   ├── autoamq-exporters/             # 백엔드 변환 및 체크포인트 패킹 레이어
│   │   ├── pyproject.toml
│   │   └── src/autoamq_exporters/
│   │       ├── base.py                # BaseExporter 추상 인터페이스 (향후 확장 슬롯)
│   │       └── compressed_tensors/    # vLLM 호환성 검증, config.json 생성, Track A/B 실행기
│   │
│   └── autoamq-studio/                # 인터랙티브 시각화 & 편집 스튜디오
│       ├── pyproject.toml
│       ├── server/                    # FastAPI + WebSocket (Live Search, Exact Verify 브릿지)
│       └── web/                       # React + TypeScript + Vite (Static Zero-GPU 빌드 포함)
│
└── recipes/                           # 커뮤니티/공식 검증된 QuantPlan JSON 레시피 저장소
```

---

## 3. 핵심 데이터 모델 및 레시피 표준 IR (`QuantSpec` & `QuantPlan` v1.0)

### 3.1 `QuantSpec` (통합 양자화 포맷 명세)
단순 정수 비트 수 대신 Weight와 Activation의 자료형, 비트 수, 그룹 크기, 스케일 포맷을 단일 불변 객체로 표현합니다. **사용자가 탐색 시작 시 원하는 `QuantSpec` 목록을 직접 선택·구성**하며, 시스템은 특정 GPU SM에 따라 후보를 강제 차단하지 않습니다.

| 필드명 | 타입 | 설명 | 예시 값 |
|---|---|---|---|
| `id` | `str` | 고유 식별자 | `"w4a16_int_g128"`, `"w8a8_fp8_e4m3"` |
| `weight_dtype` | `"int" \| "fp" \| "bf16" \| "fp16"` | 가중치 표현 타입 | `"int"`, `"fp"` |
| `weight_bits` | `int` | 가중치 비트 폭 | `2`, `3`, `4`, `8`, `16` |
| `weight_group_size` | `int \| None` | 그룹 단위 양자화 크기 (`None`=per-channel) | `128`, `64`, `32`, `16`, `None` |
| `weight_symmetric` | `bool` | 대칭/비대칭 양자화 여부 | `True`, `False` |
| `scale_dtype` | `"fp16" \| "bf16" \| "fp8_e4m3" \| "e8m0"` | 그룹/채널 스케일 저장 포맷 | `"fp16"`, `"e8m0"` |
| `act_dtype` | `"none" \| "int" \| "fp"` | 활성화 양자화 타입 (`"none"`이면 A16) | `"none"`, `"fp"`, `"int"` |
| `act_bits` | `int` | 활성화 비트 폭 | `16`, `8`, `4` |
| `act_granularity` | `"per_tensor" \| "per_token" \| "per_group"` | 활성화 스케일링 단위 | `"per_token"`, `"per_group"` |
| `act_group_size` | `int \| None` | 활성화 그룹 크기 (`per_group` 시 사용) | `16`, `32`, `None` |
| `clip_method` | `"minmax" \| "mse_grid"` | On-the-Fly RTN 스케일 산출 방식 | `"minmax"` |

#### 대표 프리셋 카탈로그
| `id` | Weight | Activation | Group Size | Scale | vLLM `compressed-tensors` 매핑 |
|---|---|---|---|---|---|
| `w2a16_int_g64` | INT2 asym/sym | A16 (`none`) | `64` | `fp16` | `pack-quantized` (`num_bits=2`) |
| `w3a16_int_g128` | INT3 asym/sym | A16 (`none`) | `128` | `fp16` | `pack-quantized` (`num_bits=3`) |
| `w4a16_int_g128` | INT4 sym | A16 (`none`) | `128` | `fp16` | `pack-quantized` (`num_bits=4`) |
| `w8a16_int_ch` | INT8 sym | A16 (`none`) | `None` | `fp16` | `int-quantized` / `pack-quantized` |
| `w8a8_int8` | INT8 sym | INT8 dynamic per-token | `None` | `fp16` | `int-quantized` |
| `w8a8_fp8` | FP8 E4M3 | FP8 E4M3 dynamic per-token | `None` | `fp32/fp16` | `float-quantized` |
| `nvfp4` | FP4 E2M1 | FP4 E2M1 dynamic per-group | `16` | `fp8_e4m3` | `nvfp4-pack-quantized` |
| `mxfp4` | FP4 E2M1 | FP4 E2M1 dynamic per-group | `32` | `e8m0` | `mxfp4` / block-scaled FP4 |
| `bf16` | BF16 (원본 유지) | A16 (`none`) | `None` | `None` | `ignore` (Unquantized) |

### 3.2 `QuantTarget`, `CoAssignmentGroup`, `ConstraintRule`

- **`QuantTarget`**: 양자화 탐색 대상이 되는 개별 파라미터/모듈.
  - `name` (FQN, 예: `"model.layers.0.self_attn.q_proj"`), `layer_idx`, `block_id`, `role` (`"attention" | "mlp" | "moe_router" | "moe_expert" | "ssm" | "embed" | "lm_head"`), `module_type` (`"Linear" | "FusedExpert" | "Conv1d" | "Param"`), `shape`, `param_count`, `co_assign_group_id`.
- **`CoAssignmentGroup`**: vLLM Fused Layer 등으로 인해 **반드시 동일한 `QuantSpec`을 공유해야 하는 타겟 집합**.
  - 예: `block_0_qkv = ["model.layers.0.self_attn.q_proj", "...k_proj", "...v_proj"]`
  - 탐색 변수(Decision Variable)는 개별 타겟이 아니라 **그룹 단위(또는 비그룹 개별 타겟 단위)**로 정의되어 vLLM 호환성과 탐색 효율을 동시에 확보합니다.
- **`ConstraintRule`**:
  - `mode`: `"free"` (모든 허용 카탈로그 탐색) | `"lock"` (특정 `spec_id` 고정) | `"range"` (허용 `spec_id` 부분집합 제한) | `"skip"` (양자화 제외 및 `ignore` 처리)

### 3.3 `QuantPlan` v1.0 전체 스키마 예시 및 레시피 공유 생태계

`QuantPlan` 파일(`*.amq.json`)은 **자기 완결적(Self-Contained)** 구조로 설계되어, 원본 모델 가중치나 GPU가 없는 환경에서도 Studio UI에서 모델 구조·민감도·Pareto 곡선·What-If 예측을 100% 재현하고 익스포트할 수 있습니다.

```json
{
  "schema_version": "1.0",
  "recipe_id": "autoamq/qwen3-30b-a3b-vllm-mixed",
  "model": {
    "repo_id": "Qwen/Qwen3-30B-A3B",
    "revision": "main",
    "arch_family": "moe",
    "model_type": "qwen3_moe",
    "config_snapshot": {
      "hidden_size": 2048,
      "num_hidden_layers": 48,
      "num_attention_heads": 32,
      "num_key_value_heads": 4,
      "num_experts": 128,
      "num_experts_per_tok": 8
    },
    "total_params": 30532122624,
    "targets": [
      {
        "name": "model.layers.0.self_attn.q_proj",
        "layer_idx": 0,
        "role": "attention",
        "module_type": "Linear",
        "shape": [4096, 2048],
        "param_count": 8388608,
        "co_assign_group_id": "L00_qkv"
      }
    ],
    "co_assign_groups": {
      "L00_qkv": [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj"
      ],
      "L00_gate_up": [
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.0.mlp.shared_expert.up_proj"
      ]
    }
  },
  "quant_catalog": {
    "w4a16_int_g128": {
      "weight_dtype": "int",
      "weight_bits": 4,
      "weight_group_size": 128,
      "weight_symmetric": true,
      "scale_dtype": "fp16",
      "act_dtype": "none",
      "act_bits": 16
    },
    "w8a8_fp8": {
      "weight_dtype": "fp",
      "weight_bits": 8,
      "weight_group_size": null,
      "weight_symmetric": true,
      "scale_dtype": "fp16",
      "act_dtype": "fp",
      "act_bits": 8,
      "act_granularity": "per_token"
    },
    "bf16": {
      "weight_dtype": "bf16",
      "weight_bits": 16,
      "act_dtype": "none",
      "act_bits": 16
    }
  },
  "constraints": {
    "lm_head": { "mode": "skip", "reason": "default_head_protection" },
    "re:.*\\.mlp\\.gate$": { "mode": "lock", "spec_id": "bf16", "reason": "moe_router_protection" }
  },
  "sensitivity": {
    "L00_qkv": 0.0412,
    "L00_o": 0.0389
  },
  "pareto_frontier": [
    {
      "id": "p_04",
      "avg_bpw": 4.52,
      "weight_gb": 17.24,
      "pred_jsd": 0.0084,
      "exact_jsd": 0.0081,
      "exact_ppl": 6.12,
      "assignments": {
        "L00_qkv": "w8a8_fp8",
        "L00_o": "w8a8_fp8"
      }
    }
  ],
  "active_solution_id": "p_04",
  "surrogate_predictor": {
    "type": "rbf_v1",
    "spec_order": ["w4a16_int_g128", "w8a8_fp8", "bf16"],
    "group_order": ["L00_qkv", "L00_o"],
    "centers": [[0, 1], [1, 1]],
    "weights": [0.012, -0.004],
    "bias": 0.015,
    "kernel": "thin_plate_spline"
  },
  "provenance": {
    "autoamq_version": "1.0.0",
    "calibration_dataset": "wikitext2-128x2048",
    "created_at": "2026-12-17T23:30:00Z"
  }
}
```

> [!TIP]
> **레시피 공유 워크플로우**: 연구자/엔지니어가 수십 GB 모델 탐색으로 얻은 `recipe.amq.json`(수백 KB 수준)을 GitHub이나 Hugging Face Hub에 공유하면, 다른 사용자는 GPU 없이도 Studio 웹앱에서 레시피를 열어 본인 GPU VRAM 조건에 맞는 Pareto 지점을 고르거나 레이어 비트를 미세 조정한 뒤 `compressed-tensors` 설정/체크포인트를 생성할 수 있습니다.

---

## 4. Core Engine 상세 명세 (`autoamq-core`)

### 4.1 Model Graph Introspector
가중치 전체를 GPU에 올리지 않고도 `transformers`의 `init_empty_weights()`(meta tensor) 또는 체크포인트 `index.json` + `config.json`만으로 모델 그래프를 분석합니다.

1. **자동 패밀리 판별 (`arch_family`)**:
   - `config.json` 및 모듈 구조를 검사해 `dense` / `moe` / `mamba` / `hybrid`로 분류.
2. **모듈 스캔 및 Role 태깅**:
   - `nn.Linear`, MoE 3D Fused Expert Parameter(`gate_up_proj`, `down_proj`), Mamba `conv1d` / `in_proj` / `out_proj` / `dt_proj` / `x_proj`를 탐색하고 Role을 부여합니다.
3. **vLLM Fused Co-Assignment 자동 생성 (`vllm_fused_grouping: bool = True`)**:
   - 동일 블록 내 `q_proj`, `k_proj`, `v_proj` → `L{i}_qkv`
   - 동일 블록 내 `gate_proj`, `up_proj` → `L{i}_gate_up`
   - MoE 라우티드 익스퍼트:
     - `granularity == "per_layer_moe"` (기본값): 레이어 `i`의 모든 routed expert의 `gate/up`을 `L{i}_moe_w13`으로, `down`을 `L{i}_moe_w2`로 묶어 `FusedMoE` 커널 호환성과 탐색 차원 축소를 동시에 달성합니다.
     - `granularity == "per_expert"` (연구/고정밀 모드): 개별 expert 단위 그룹핑도 옵션으로 지원합니다.

### 4.2 Constraint Engine
모든 제약 규칙을 단일 우선순위 파이프라인으로 병합해 각 결정 변수(Decision Variable)의 허용 `QuantSpec` 부분집합을 산출합니다.

1. **아키텍처 기본 보호 규칙 (Default Guards, 사용자 해제 가능)**:
   - `embed_tokens`, `lm_head` → 기본 `skip` (`BF16/FP16`)
   - MoE `router` / `gate` (`num_experts` 차원을 출력하는 Linear) → 기본 `lock(bf16)`
   - Mamba 비-Linear/상태 파라미터 (`conv1d`, `A_log`, `D`, `dt_bias`) → 기본 `skip`
2. **vLLM Co-Assignment 규칙**:
   - 동일 `CoAssignmentGroup`에 속한 모든 타겟은 항상 동일한 `QuantSpec`만 허용.
3. **Prior Knowledge Pruning (논문 기법 계승)**:
   - 초기 민감도(JSD) 상위 `k%` 레이어 또는 첫/마지막 디코더 블록에 대해 초저비트(`2-bit`, `3-bit`) 후보를 탐색 공간에서 사전 가지치기(Prune).
4. **사용자 Override (UI Lock / Range)**:
   - UI나 CLI에서 사용자가 명시한 `lock`, `range`, `skip` 규칙이 최상위 우선순위를 가집니다.

### 4.3 정밀 VRAM 예상 계산기 (Precision VRAM Estimator)
텍스트 LLM(Dense, MoE, Mamba, Hybrid)의 실제 서빙 메모리 사용량을 계산합니다.

$$V_{\text{total}} = V_{\text{weights}} + V_{\text{cache}} + V_{\text{act}} + V_{\text{runtime}}$$

1. **가중치 + 메타데이터 ($V_{\text{weights}}$)**:
   - 각 타겟 $t$와 할당된 스펙 $s$에 대해:
     $$V_w(t, s) = \frac{N_t \cdot b_w(s)}{8} + N_{\text{groups}}(t, s) \cdot \left(\text{bytes}(s_{\text{scale}}) + \mathbb{1}_{\text{asym}}(s) \cdot \frac{b_w(s)}{8}\right)$$
   - `bf16`/`fp16` 또는 `skip` 레이어는 2 bytes/param으로 합산하며, MoE는 활성 파라미터가 아닌 **전체 Expert 파라미터 합계**를 반영합니다.
2. **캐시 메모리 ($V_{\text{cache}}$ — 아키텍처별 자동 분기)**:
   - **Standard Attention (MHA / GQA / MQA)**:
     $$V_{\text{kv,attn}} = 2 \cdot L_{\text{attn}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S_{\text{total}} \cdot B \cdot \text{bytes}(\text{kv\_dtype})$$
   - **MLA (DeepSeek 계열 `kv_lora_rank` 감지 시)**:
     $$V_{\text{kv,mla}} = L_{\text{attn}} \cdot (d_{\text{kv\_lora}} + d_{\text{rope}}) \cdot S_{\text{total}} \cdot B \cdot \text{bytes}(\text{kv\_dtype})$$
   - **Mamba / SSM State Cache** (컨텍스트 길이 $S_{\text{total}}$에 무관하고 배치 크기 $B$에만 비례하는 상수항):
     $$V_{\text{ssm}} = L_{\text{ssm}} \cdot B \cdot \left(d_{\text{inner}} \cdot d_{\text{state}} \cdot \text{bytes}(\text{state\_dtype}) + d_{\text{inner}} \cdot (d_{\text{conv}} - 1) \cdot \text{bytes}(\text{conv\_dtype})\right)$$
   - Hybrid 모델은 $V_{\text{cache}} = V_{\text{kv,attn/mla}} + V_{\text{ssm}}$ 으로 정확히 합산합니다.
3. **활성화 및 런타임 마진 ($V_{\text{act}} + V_{\text{runtime}}$)**:
   - Prefill/Decode 피크 활성화 버퍼 추정치 + CUDA 컨텍스트(기본 0.8 GB) + 서빙 엔진 단편화 마진(`gpu_memory_utilization` 설정 반영).

### 4.4 On-the-Fly RTN Proxy Engine
대형 모델에서도 메모리 폭증 없이 빠르게 후보를 평가하는 순수 PyTorch 기반 프록시 실행 엔진입니다.

1. **Pure PyTorch Weight & Activation RTN Fake-Quant**:
   - **Weight Fake-Quant**:
     - `int` (`2/3/4/8-bit`, sym/asym, `per-channel` 또는 `group_size`): `scale`/`zero_point` 산출 후 clamp → round → dequantize.
     - `fp` (`fp8_e4m3`, `fp4_e2m1` + `fp8_e4m3`/`e8m0` block scale): 지수/가수 범위 내 최근접 부동소수점 격자 라운딩 시뮬레이션.
     - `clip_method`: 기본 `"minmax"`(최고 속도) 및 선택적 `"mse_grid"`(10~20 step 1D clipping 탐색으로 outlier 민감도 보정).
   - **Activation Fake-Quant**:
     - `act_dtype != "none"`인 스펙(`W8A8_FP8`, `W8A8_INT8`, `NVFP4/MXFP4`)에 한해 `forward` 입력 텐서 `x`에 `per_token` 또는 `per_group` 동적 RTN fake-quant를 즉석 적용합니다.
2. **Zero-Duplicate-Weight & Single GPU Scratch Buffer**:
   - 원본 모델 가중치는 단 1벌만 유지합니다(모델이 단일/멀티 GPU VRAM 내에 들어가면 GPU 상주, 초과 시 `safetensors` mmap 또는 CPU pinned에서 블록 단위 스트리밍 로드).
   - 양자화 변환 시 **사전 생성된 단일 GPU 스크래치 버퍼(`O(최대 단일 레이어 크기)`)** 위에서만 On-the-Fly 가중치 fake-quant를 수행하고 연산 직후 버퍼를 재사용하므로, 추가 VRAM 오버헤드가 모델 크기와 무관하게 일정합니다.
3. **Block-wise Multi-Candidate Streaming 평가 (대형 모델 스트리밍 가속)**:
   - 모델이 GPU VRAM을 초과할 때 한 세대의 $M$개 후보를 각각 전체 forward하면 디스크 I/O가 $M$배로 늡니다.
   - 대신 **Block `i`를 GPU에 1회만 적재한 뒤, $M$개 후보의 Calibration hidden states를 순차(동일 `QuantSpec` 후보끼리 배치 병합) 통과**시키고 다음 Block `i+1`로 넘어갑니다.

```mermaid
sequenceDiagram
    participant Loader as "Safetensors Block Loader"
    participant GPU as "GPU Compute + Single Scratch Buffer"
    participant State as "Candidate Hidden States (M개)"

    loop "Block i = 0 .. N-1"
        Loader->>GPU: "Load Block i Original BF16 Weights (1회)"
        loop "Unique QuantSpec 그룹 in Candidates"
            GPU->>GPU: "On-the-Fly RTN Fake-Quant into Scratch Buffer"
            State->>GPU: "Forward Calibration Batch for Matching Candidates"
            GPU-->>State: "Update Hidden States for Block i+1"
        end
        GPU->>GPU: "Release Block i Weights"
    end
```

4. **Top-K Reference Logits 압축 캐싱**:
   - 탐색 시작 전 FP16/BF16 원본 모델로 Calibration 데이터의 Reference Logits를 1회만 추출합니다.
   - 전체 Vocab($128\text{K}\sim 152\text{K}$)을 저장하는 대신 **Top-K(기본 $K=256$) 확률 + 잔여 tail 확률 질량($1 - \sum p_{\text{top-K}}$)**으로 압축 저장하여 메모리와 JSD 계산 비용을 절감합니다.

### 4.5 AMQ Search Engine (Sensitivity → Predictor → NSGA-II)
원 논문의 4대 핵심 컴포넌트를 `QuantPlan`과 제약 엔진에 맞추어 통합합니다.

1. **Sensitivity Analyzer**: 각 결정 변수(그룹)만 단독으로 최저/중간 후보 스펙으로 낮췄을 때의 Reference 대비 JSD 증가량을 측정해 `sensitivity` 맵을 생성합니다(UI 히트맵 오버레이 및 Prior Pruning에 활용).
2. **Quality Predictor (Surrogate Model)**:
   - **기본값: RBF (Radial Basis Function, Thin-Plate Spline)** — 파라미터 수가 수백 개~수천 개 수준으로 매우 가볍고, `QuantPlan` JSON 내부에 그대로 직렬화해 브라우저 TypeScript에서도 수 ms 내 What-If 추론이 가능합니다.
   - 선택 옵션: 대규모 변수 환경용 경량 MLP Predictor (로컬 GPU/CPU 서버 추론용).
3. **Constraint-Aware NSGA-II Iterative Search-and-Update**:
   - 다목적 최적화:
     - Objective 1: `weight_gb` (또는 `V_total`) 최소화
     - Objective 2: `pred_jsd` (품질 손실) 최소화
   - Hard Constraint: 사용자 지정 `V_budget`(또는 최대 허용 용량) 초과 해 페널티/필터링 및 모든 `lock`/`range`/`co_assign` 제약 준수.
   - 매 세대 상위 후보 중 불확실성이 높거나 Pareto 경계에 있는 소수 샘플을 **실제 On-the-Fly RTN Proxy로 Exact 평가**하여 Surrogate Predictor를 반복 갱신(Iterative Update)합니다.

---

## 5. Exporter 상세 명세 (`autoamq-exporters`)

### 5.1 `BaseExporter` 추상 인터페이스
v1.0에서는 `CompressedTensorsExporter`만 구현하지만, 추후 `GPTQModel`, `llama.cpp`, `TorchAO` 등을 플러그인처럼 추가할 수 있도록 인터페이스를 고정합니다.

```python
class BaseExporter(ABC):
    name: str

    @abstractmethod
    def validate(self, plan: QuantPlan) -> list[ValidationIssue]:
        """백엔드 호환성 검사 (Fused group 일치, alignment 경고 등)."""

    @abstractmethod
    def export_config(self, plan: QuantPlan, solution_id: str) -> dict[str, Any]:
        """타겟 백엔드용 설정(config.json / recipe dict) 생성."""

    @abstractmethod
    def pack_checkpoint(
        self,
        plan: QuantPlan,
        model_path: str,
        output_dir: str,
        solution_id: str,
    ) -> Path:
        """실제 양자화 및 가중치 패킹을 수행하여 배포 가능한 체크포인트 저장."""
```

### 5.2 `CompressedTensorsExporter` (vLLM 네이티브 통합)
v1.0의 핵심 익스포터로, vLLM이 `--quantization` 별도 플래그 없이 `config.json`만으로 자동 인식·실행하는 표준 체크포인트를 생성합니다.

#### (1) vLLM 호환성 사전 검증 (`validate`)
- `CoAssignmentGroup`(`q/k/v`, `gate/up`, 레이어별 MoE `w13`) 내 모든 타겟이 동일한 `QuantSpec`을 가지는지 검증합니다. 불일치 시 에러(또는 자동 정렬 제안)를 반환합니다.
- 비-Linear/상태 파라미터(`conv1d`, `A_log`, `D`) 및 `skip` 지정 모듈이 누락 없이 `ignore` 목록에 포함되는지 검증합니다.
- 2-bit / 3-bit 등 일부 vLLM 커널 미지원 포맷이 포함된 경우 에러로 막지 않고 **Warning 배지**를 띄워 사용자가 의도를 확인한 뒤 내보낼 수 있게 합니다.

#### (2) `config.json` 매핑 규칙
선택된 해(`assignments`)를 `QuantSpec`별로 역그룹핑하여 `quantization_config`를 생성합니다.

- `quant_method`: `"compressed-tensors"`
- `format`: 단일 스펙만 사용 시 해당 포맷(`"pack-quantized"`, `"float-quantized"` 등), 2개 이상 스펙 혼합 시 **`"mixed-precision"`**
- `ignore`: `skip` 및 `bf16`/`fp16`으로 지정된 모든 모듈 FQN 목록
- `config_groups`: 스펙 ID별 그룹 정의 (`targets`, `format`, `weights`, `input_activations`)

```json
{
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "quantization_status": "compressed",
    "ignore": [
      "lm_head",
      "re:.*\\.mlp\\.gate$",
      "re:.*\\.conv1d$"
    ],
    "config_groups": {
      "group_w4a16_int_g128": {
        "format": "pack-quantized",
        "targets": [
          "model.layers.2.mlp.gate_proj",
          "model.layers.2.mlp.up_proj",
          "model.layers.2.mlp.down_proj"
        ],
        "weights": {
          "num_bits": 4,
          "type": "int",
          "symmetric": true,
          "strategy": "group",
          "group_size": 128,
          "dynamic": false
        },
        "input_activations": null
      },
      "group_w8a8_fp8": {
        "format": "float-quantized",
        "targets": [
          "model.layers.0.self_attn.q_proj",
          "model.layers.0.self_attn.k_proj",
          "model.layers.0.self_attn.v_proj",
          "model.layers.0.self_attn.o_proj"
        ],
        "weights": {
          "num_bits": 8,
          "type": "float",
          "symmetric": true,
          "strategy": "channel",
          "dynamic": false
        },
        "input_activations": {
          "num_bits": 8,
          "type": "float",
          "symmetric": true,
          "strategy": "token",
          "dynamic": true
        }
      }
    }
  }
}
```

#### (3) 체크포인트 생성 2-Track 지원
- **Track A — Streaming On-the-Fly RTN Packer (v1.0 기본)**:
  - 원본 `safetensors`를 레이어/블록 단위로 스트리밍 로드 → `QuantPlan`에 매핑된 `QuantSpec`으로 On-the-Fly RTN 양자화 및 `scale`/`zero_point` 산출 → `compressed-tensors` 공식 compressor로 비트 패킹(`pack-quantized` int32 등) 후 샤드 저장.
  - Calibration/Hessian 없이 동작하므로 **Dense, MoE, Mamba 모든 모델에서 OOM 없이 빠르게 vLLM 체크포인트 생성 가능**.
- **Track B — `llm-compressor` Recipe Export (선택 옵션)**:
  - 동일한 `config_groups` 매핑을 `llm-compressor`의 `QuantizationModifier` / `GPTQModifier` / `AWQModifier` 설정 코드(Python/YAML)로 내보내어, 고도화된 캘리브레이션 기반 양자화가 필요할 때 재사용.

---

## 6. Studio UI 상세 명세 (`autoamq-studio`)

### 6.1 두 가지 실행 모드

| 항목 | Static Zero-GPU Mode (웹/정적 빌드) | Live GPU Server Mode (`autoamq studio`) |
|---|---|---|
| **구동 방식** | 정적 HTML/JS/CSS (`QuantPlan` JSON 로드) | FastAPI + WebSocket + GPU 코어 엔진 |
| **가능한 작업** | 모델 구조·민감도 시각화, Pareto 탐색, 수동 비트 편집, Lock/Range 설정, VRAM 계산, **클라이언트 측 RBF What-If 예측**, `QuantPlan` & `compressed-tensors` config Export | 위 전부 + **HF 모델 즉시 Introspect**, **실시간 AMQ Search 스트리밍**, **Lock 반영 재최적화(Re-optimize)**, **Exact JSD/PPL 검증**, **체크포인트 패킹 실행** |
| **활용처** | GitHub Pages / HF Spaces 데모, 팀 내 레시피 리뷰 | 로컬 워크스테이션 / 원격 GPU 서버(SSH 포트포워딩) |

### 6.2 3-Pane 화면 구조 및 주요 기능

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ [Model: Qwen3-30B-A3B (MoE)] [Target VRAM: 24 GB | Ctx: 16K | Batch: 1]    │
│ [▶ Run AMQ Search] [🔄 Re-optimize Unlocked] [✓ Verify Exact] [Export ▾]   │
├────────────────────────────────────────────┬───────────────────────────────┤
│ LEFT/CENTER: Model Visualizer & Editor     │ RIGHT TOP: Pareto Frontier    │
│ Tabs: [Matrix Heatmap] [Expandable Graph]  │   Quality Loss (JSD)          │
│ Overlay: [● QuantSpec] [○ Sensitivity]     │    ▲ ●                        │
│                                            │    │   ●  ★ (Active: p_04)    │
│       qkv🔗  o   gate_up🔗 down  moe_w13🔗 │    │       ●   ●             │
│ Emb  [        BF16 🔒 (skip)             ] │    └─────────┬────────────►   │
│ L00  [FP8 ][FP8 ][W4A16 ][W4A16][W4A16   ] │          24GB Budget   VRAM   │
│ L01  [FP8 ][W4  ][W4A16 ][W4A16][W4A16   ] │  [======●==========] Slider   │
│ ...  (드래그 다중선택 / 행·열 일괄 편집)    ├───────────────────────────────┤
│ L47  [FP8 ][FP8 ][FP8   ][FP8  ][W4A16   ] │ RIGHT MIDDLE: VRAM Breakdown  │
│ Head [        BF16 🔒 (skip)             ] │  [Weights 17.2G|KV 2.1G|OS 1G]│
│                                            │  Total: 20.3 / 24.0 GB (OK)   │
├────────────────────────────────────────────┼───────────────────────────────┤
│ BOTTOM: Export & Recipe Bar                │ RIGHT BOTTOM: Inspector       │
│ • `QuantPlan.amq.json` Download / Import   │ Selected: L00_qkv (3 modules) │
│ • `compressed-tensors` config.json 미리보기 │ Params: 12.5M | JSD: 0.0412   │
│ • vLLM 검증 상태: ✅ Fused Group OK         │ Spec: [W4][●FP8][NVFP4][BF16] │
│                                            │ [🔒 Lock] [Range]             │
│                                            │ What-If: +0.04GB / ΔJSD -0.002│
└────────────────────────────────────────────┴───────────────────────────────┘
```

#### 주요 UI 컴포넌트 명세
1. **Model Visualizer (`Matrix Heatmap` & `Expandable Block Graph`)**
   - **Matrix Heatmap (기본 작업 뷰)**: 행은 레이어(`L0..LN` + `Embed`/`Head`), 열은 Role/Fused Group(`qkv🔗`, `o`, `gate_up🔗`, `down`, MoE의 `router`/`w13🔗`/`w2🔗`, Mamba의 `in_proj`/`conv1d`/`out_proj`). Canvas/가상화 그리드로 수백 개 레이어·MoE도 60fps로 렌더링합니다.
   - **Expandable Block Graph (구조 탐색 뷰)**: `Embed → [Decoder / MoE / Mamba Block × N] → Norm → Head` 매크로 플로우를 보여주고, 블록 클릭 시 내부 연산 그래프(Attention/SSM/MoE 경로)와 각 노드별 파라미터 비중 및 할당 포맷 색상을 표시합니다.
   - **링크 아이콘(🔗)**: vLLM Fused Co-Assignment로 묶인 모듈을 시각적으로 표시하여, 하나를 바꾸면 연결된 모듈이 함께 변경됩니다.
2. **Pareto Frontier Explorer**: ECharts/Plotly 산점도 + VRAM Budget 수직 경계선 + 슬라이더 연동(슬라이더 이동 시 좌측 모델 전체의 비트/포맷 색상이 실시간 전환).
3. **VRAM Breakdown Bar**: `Weights + Metadata`, `KV / SSM State Cache`, `Runtime` 스택 막대와 컨텍스트 길이·배치 크기·KV dtype 조절 컨트롤 제공.
4. **Layer Inspector & Live What-If Predictor**:
   - 클릭·드래그·행/열 헤더 클릭으로 단일 또는 다중 레이어에 `QuantSpec` 할당, `Lock`, `Range` 지정.
   - 변경 즉시 `QuantPlan.surrogate_predictor`(RBF)를 브라우저 내 TypeScript로 실행해 예상 용량 변화(`ΔGB`)와 예상 품질 변화(`ΔJSD`)를 5ms 이내에 표시.
   - Live GPU 모드에서는 `[✓ Verify Exact]`로 실제 Calibration 정확도 확인, `[🔄 Re-optimize Unlocked]`로 고정된 레이어를 제외한 나머지 영역 재탐색 가능.

### 6.3 Studio Server API 요약 (Live GPU Mode)

| 엔드포인트 | 프로토콜 | 역할 |
|---|---|---|
| `POST /api/introspect` | REST | HF 모델 ID / 로컬 경로 파싱 → 초기 `QuantPlan` + VRAM 메타데이터 반환 |
| `POST /api/vram/estimate` | REST | 컨텍스트 길이, 배치, KV dtype, 할당안 변경에 따른 실시간 VRAM 재계산 |
| `POST /api/search/start` | REST | 후보 `QuantSpec`, 예산, Constraint를 받아 백그라운드 AMQ 탐색 시작 |
| `WS /api/search/ws/{job_id}` | WebSocket | 세대별 탐색 진행률, 최신 Pareto Frontier, Predictor 상태 실시간 스트리밍 |
| `POST /api/verify/exact` | REST | 현재 수동 편집된 할당안 1개를 On-the-Fly RTN Proxy로 Exact JSD 검증 |
| `POST /api/export/compressed-tensors` | REST | `config.json` 미리보기 생성 또는 지정 디렉터리에 체크포인트 패킹 실행 |

---

## 7. 단계별 구현 로드맵 (Incremental Milestones)

| 마일스톤 | 핵심 산출물 | 완료 검증 기준 (Definition of Done) |
|---|---|---|
| **M1: Core Foundation & IR** | Monorepo 셋업, `QuantSpec`/`QuantPlan` v1.0 Pydantic 스키마, `ModelIntrospector` (Dense/MoE/Mamba), `ConstraintEngine`, `VRAM Estimator` | 가중치 다운로드 없이 Meta Tensor만으로 Llama(Dense), Qwen-MoE(MoE), Mamba/Hybrid 모델의 타겟 목록, vLLM Fused Group, 정확한 VRAM 내역을 산출하고 단위 테스트 통과 |
| **M2: On-the-Fly RTN & Search** | Pure PyTorch On-the-Fly RTN Fake-Quant(W/A), Single Scratch Buffer, Block Streaming Evaluator, Top-K JSD, RBF Predictor, Constraint-aware NSGA-II | 소형 Dense/MoE/Mamba 모델에서 `W4A16` + `W8A8_FP8` + `BF16` 혼합 탐색이 OOM 없이 실행되고 `QuantPlan.amq.json`(RBF 가중치 포함)을 출력 |
| **M3: vLLM `compressed-tensors` Exporter** | `BaseExporter`, `CompressedTensorsExporter` (호환성 검증, `config.json` 생성, Track A Streaming RTN Packer, Track B `llm-compressor` 레시피) | 생성된 혼합 정밀도 체크포인트(`W4A16` + `FP8` + `BF16`)가 실제 `vLLM`에서 에러 없이 로드되어 텍스트 생성 추론 성공 |
| **M4: AutoAMQ Studio UI** | React + TS 앱(Matrix Heatmap, Expandable Graph, Pareto Slider, VRAM Breakdown, Client RBF What-If, Export) + FastAPI WebSocket 서버 | Static Zero-GPU 모드에서 `QuantPlan` 편집·Export 동작 확인 + Live 모드에서 탐색 스트리밍 및 재최적화 E2E 동작 |
| **v1.1+ (Future Extensions)** | 커스텀 Triton/CUDA RTN 커널 훅 연결, `GPTQModel`/`llama.cpp` 익스포터 추가, `llm-compressor` 업스트림 PR | 코어 엔진 코드 수정 없이 플러그인 등록만으로 확장 |
