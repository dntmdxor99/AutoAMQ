# AutoAMQ 기술 명세서 v2 (Technical Specification)

> [!NOTE]
> 본 문서는 [autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md)(v1)를 기반으로 **On-the-Fly RTN QDQ 프록시 실행 구조의 안전성과 구현 단순성을 검증·구체화**한 **AutoAMQ v2** 설계 명세서입니다.

### v1 → v2 주요 변경 요약
1. **프록시 실행 경로 단일화 (Block-wise Streaming Only)**: 복잡한 분기(Resident/Streaming 이원화) 및 비현실적인 "블록 단위 동일 `QuantSpec` 배치 병합" 제거 → **Decoder Block 1개 원본 BF16 적재 → 후보별 순차 On-the-Fly RTN QDQ** 단일 경로로 단순화.
2. **Per-Layer Catcher 패턴 추가**: 최신 `transformers`(Llama 3, Qwen2/3, Gemma 2/3, Hybrid Mamba+Attention 등)의 블록별 `position_embeddings`, `attention_mask` 및 시그니처 차이를 원본 Reference 추출 1회 시 자동 캡처해 재사용.
3. **고정 Wave 청킹 (`candidate_wave_size`)**: 복잡한 동적 메모리 프로빙 대신 고정 설정값(예: 기본 `8`)으로 후보를 나누어 Hidden State 메모리 사용량을 단순·예측 가능하게 제어.
4. **비파괴적 QDQ 및 안전성 규격 명문화**: 후보별 입력 `.clone()`(in-place 오염 방지), 원본 `weight` 무훼손 원칙, `nn.Linear` + MoE 3D `nn.Parameter` 통합 Hook 명세 추가.
5. **QDQ ↔ vLLM `compressed-tensors` 수치 정합성 검증 필수화**: INT(`W2~W8`), `FP8`, `NVFP4`(2단계 스케일), `MXFP4`(`E8M0` 스케일)의 **스케일 양자화 포함 QDQ**와 실제 역양자화 결과 일치 검증을 마일스톤 완료 기준(DoD)에 명시.
6. **단일 패키지 + Optional Extras & Python 파사드 정립 (과설계 제거 / 필수 추가)**: 4-패키지 모노레포 분리를 단일 패키지 `autoamq` + 경량 기본 의존성 + extras(`[torch]`, `[vllm]`, `[studio]`, `[calib]`)로 단순화하고, 최상위 Python API 파사드(`import autoamq`)와 Fail-Fast CLI(무음 캘리브레이션 폴백 금지) 계약을 추가.
7. **탐색 엔진 필수 수정 (Surrogate 교체 · Exact Archive · 고정 프로브 Sensitivity)**: 고차원/상수 컬럼에서 수치 폭발하는 TPS-RBF를 Locked 제외 + 고차원 안정 Surrogate(Ridge/Additive)로 교체하고, NSGA-II Exact Archive와 고정 프로브 Sensitivity를 필수 규격화.
8. **Introspect · Constraints · VRAM 실전 정합성 보강**: Config-first 구조 추론, `transformers` 5.x non-`nn.Linear` MoE Router 감지, tied-weight `fingerprint` 정규화, Strict 제약 충돌/오타 검증, vLLM chunked prefill 기반 VRAM·Mamba-2 `conv_state`·TP 반영.
9. **Exporter & Studio 과설계 정리 (안 A / 안 A 확정)**: Track A 자체 수동 bit-packer(`packer.py`, ~670줄)를 제거하고 **`llm-compressor` (`model_free_ptq` / `oneshot(pipeline="sequential")`) 위임**으로 통일하며, 스키마 검증·구성은 공식 `compressed-tensors`를 직접 사용합니다. `NVFP4`/`NVFP4A16`은 업스트림 수식(`tensor_group`, 역수 `weight_global_scale = 2688.0 / amax`)으로 정렬해 카탈로그에 두되 기본 탐색 목록에서는 제외(Blackwell opt-in 전용)하며, vLLM 미지원 `W2A16`/`W3A16`은 제거합니다. Studio의 Static Zero-GPU TS 이중 구현 및 빈 `recipes/` 호스팅도 제거·이연해 Python SSOT Live 모드로 단일화합니다.

---

## 1. 개요 및 설계 원칙 (Overview & Guiding Principles)

### 1.1 배경 및 목표
기존 연구용 AMQ(EMNLP 2025) 구현체는 Dense LLM 중심의 `2/3/4-bit` weight-only 탐색에 초점이 맞추어져 있었으나, 실전 배포 환경에서는 다음 요구사항을 동시에 충족해야 합니다.
1. **아키텍처 범용성**: Dense Transformer뿐 아니라 Mixture-of-Experts(MoE), Mamba 및 Hybrid(SSM + Attention) 모델까지 일관된 파이프라인으로 지원.
2. **포맷 확장성**: `W2A16/W3A16/W4A16/W8A16`뿐만 아니라 `W8A8_INT8`, `W8A8_FP8`, `NVFP4/MXFP4`, `BF16/FP16` 등 Weight + Activation 혼합 포맷을 자유롭게 탐색.
3. **메모리 효율성**: 대형 모델(30B~70B+)에서도 후보별 가중치 사본을 CPU/GPU 메모리에 중복 적재하지 않고, 블록 1개만 GPU에 올려 On-the-Fly RTN QDQ로 탐색 및 패킹.
4. **프로덕션 직결성**: 탐색 결과가 vLLM의 표준 `compressed-tensors`(`mixed-precision`) 포맷으로 즉시 변환되어 서빙 가능.
5. **시각화 및 협업**: 모델 구조를 UI로 직접 보며 레이어별 비트를 확인·편집·고정(Lock)하고, 경량 레시피 파일(`QuantPlan`)을 통해 팀 및 커뮤니티와 공유.

### 1.2 핵심 설계 원칙
1. **Simple-First & Incremental**: v2에서도 가장 핵심적이고 단순한 단일 경로(Pure PyTorch Block-wise Streaming On-the-Fly RTN + vLLM `compressed-tensors` + 경량 Studio)를 먼저 견고하게 구현하고, `transformers`/`accelerate` 동적 오프로드 최적화나 커스텀 커널은 이후 점진적으로 붙입니다.
2. **단일 패키지 + 내부 레이어 분리 & Optional Extras**: 4-패키지 모노레포 의존성 역전·중복을 없애기 위해 `autoamq` 단일 패키지 내부에 서브모듈(`ir`, `introspect`, `vram`, `constraints`, `proxy`, `search`, `exporters`, `studio`) 경계를 유지하되, 기본 설치는 경량(`pydantic`, `safetensors`, `pyyaml`)으로 두고 `torch`/`vllm`/`studio`/`calib`을 optional extras로 분리합니다.
3. **On-the-Fly RTN 단일화**: HQQ 등 특정 아키텍처에 종속되는 사전 캐싱 방식을 제거하고, 순수 PyTorch 기반의 On-the-Fly RTN(Round-to-Nearest) QDQ로 탐색과 기본 패킹을 일원화합니다.
4. **vLLM `compressed-tensors` 1급 지원**: vLLM의 Fused Layer(`qkv_proj`, `gate_up_proj`, `FusedMoE`) 제약을 탐색 단계의 Constraint로 내재화하여, 생성된 레시피가 vLLM에서 오류 없이 로드·서빙되도록 보장합니다.
5. **`QuantPlan` 단일 진실 공급원(SSOT)**: 탐색 결과, 제약 조건, 민감도, Pareto Frontier를 하나의 JSON 스키마로 캡슐화하여 CLI·Studio·Exporter가 모두 동일한 IR을 참조합니다. 단, `co_assign_groups` 중복 직렬화는 제거하고 `surrogate_predictor`는 optional/sidecar로 취급합니다.

### 1.3 범위 및 제외 사항 (Scope vs. Out-of-Scope)

| 구분 | In-Scope (필수 구현 대상) | Out-of-Scope (과설계 제거 / v2.1+ 이연) |
|---|---|---|
| **패키징 & 진입점** | 단일 패키지 `autoamq` + optional extras, 최상위 Python API 파사드(`import autoamq`), Fail-Fast CLI | 4-패키지 모노레포 분리(`autoamq` + `core` + `exporters` + `studio`) |
| **지원 모델 패밀리** | 텍스트 LLM 전용: Dense Transformer, MoE, Mamba / Hybrid(SSM + Attention) | VLM (Vision-Language Model, Vision Encoder, 이미지 토큰 KV 캐시) |
| **탐색 엔진 & 제약** | Config-first Introspect(TF 5.x Router·Tied 정규화), 고정 프로브 Sensitivity, Locked 제외 Ridge/Additive Surrogate + NSGA-II Exact Archive, Strict 제약 검증 | TPS-RBF(고차원 불안정), `weight_bits > 3` Prior Pruning 기본 활성화, `per_expert` MoE 탐색, 탐색용 `mse_grid` |
| **양자화 Proxy & 실행** | 100% Pure PyTorch **Block-wise Streaming On-the-Fly RTN QDQ** + 고정 Wave 청킹 (`torch.compile` 선택 적용) | HQQ 제거, 커스텀 CUDA / Triton 커널 직접 구현, Resident/Dynamic Offload 자동 전환 (향후 확장) |
| **후보 포맷 선택** | vLLM 네이티브 지원 포맷(`W4A16`, `W8A16`, `W8A8_INT8`, `W4A8_FP8`, `W8A16_FP8`, `W8A8_FP8`, `FP8_BLOCK`, `MXFP4/MXFP4A16`, `BF16/FP16`) + Blackwell opt-in(`NVFP4/NVFP4A16`) 중 **사용자가 직접 후보군 설정** | vLLM `WNA16` 미지원 `W2A16`/`W3A16`, GPU SM 아키텍처별 자동 커널 제한 매트릭스 강제 |
| **배포 백엔드 / 포맷** | 공식 `compressed-tensors` 스키마 직접 검증 + Track A **`llm-compressor` (`model_free_ptq` / `oneshot`) 위임**, Track B `recipe.yaml`/`quantization_config.json` (`AWQModifier` + `QuantizationModifier` 체이닝 포함) | 자체 수동 bit-packer(`packer.py`), `BaseExporter` 다중 백엔드 동적 레지스트리, Track B 자동 실행 Python 스크립트, `GPTQModel`/`llama.cpp`/`TorchAO` |
| **VRAM 계산기** | Packed Weights + Metadata, KV Cache(MHA/GQA/MLA), Mamba-1/2 SSM State, Chunked Prefill 기반 Activation, 단일화된 Runtime 마진 + `tensor_parallel_size` | VLM 비전 버퍼, `B * L` 선형 Activation 추정 |
| **Studio UI** | Python API 단일 진실원(SSOT) 기반 Live GPU 모드(Optional `autoamq[studio]`, 보안·동시성 가드 포함) | Static Zero-GPU TS 이중 구현(`vramEstimator.ts`/`compressedTensorsExport.ts`/`rbfPredictor.ts`), `recipes/` 파일 호스팅, 다중 사용자 클라우드 DB |

---

## 2. 전체 시스템 아키텍처 (System Architecture)

### 2.1 시스템 데이터 흐름

```mermaid
flowchart TD
    M["HF / Local Model (Dense / MoE / Mamba)"] --> I["1. Model Graph Introspector"]
    U["User Config (Candidate QuantSpecs + VRAM Target + Wave Size)"] --> CE["2. Constraint Engine"]
    I --> CE
    I --> VE["3. Precision VRAM Estimator"]
    U --> VE

    CE --> SE["4. AMQ Search Engine (NSGA-II + Ridge/Additive Surrogate)"]
    VE --> SE
    SE <--> PX["Block-wise Streaming On-the-Fly RTN Proxy (Per-Layer Catcher + Fixed Wave)"]

    SE --> IR["Universal IR: QuantPlan v1.0 JSON"]
    IR <--> ST["AutoAMQ Studio UI (Optional Live GPU SSOT)"]
    IR --> EX["CompressedTensorsExporter"]

    EX --> TA["Track A: llm-compressor Delegation (model_free_ptq / oneshot)"]
    EX --> TB["Track B: llm-compressor Recipe YAML/JSON"]
    TA --> CK["vLLM Checkpoint (compressed-tensors mixed-precision)"]
    TB --> CK
    CK --> VLLM["vLLM Serving Engine"]
```

### 2.2 단일 패키지 구조 및 Optional Extras

기존 4-패키지 모노레포에서 발생하던 최하위 코어의 상위 패키지 역참조·CLI 중복·경량 모듈의 PyTorch 강제 설치 문제를 해소하기 위해 **단일 패키지 `autoamq`** 내부의 논리적 레이어 분리 구조로 전환합니다.

```text
AutoAMQ/
├── pyproject.toml                     # default: pydantic, safetensors, pyyaml (초경량 ~120ms)
│                                      # extras: [torch], [calib] (datasets), [vllm], [studio]
├── docs/
│   ├── autoamq_spec.md                # v1 초기 설계서
│   └── autoamq_spec_v2.md             # v2 현행 설계서 (본 문서)
├── src/autoamq/
│   ├── __init__.py                    # 최상위 Python API 파사드 (introspect, estimate_vram, search, export, load_plan, save_plan)
│   ├── cli.py                         # 단일 `autoamq` CLI 엔트리포인트
│   ├── ir/                            # QuantSpec, QuantTarget, ConstraintRule, QuantPlan 스키마
│   ├── graph/                         # Config-first + Dense / MoE / Mamba 파싱, Role 태깅, Fusion 그룹핑
│   ├── vram/                          # 정밀 VRAM 계산기 (Weights + MHA/GQA/MLA + SSM State + Chunked Activation + TP)
│   ├── constraints/                   # vLLM Co-Assignment, 아키텍처 보호, Strict Lock/Range 검증
│   ├── proxy/                         # Pure PyTorch On-the-Fly RTN QDQ (W/A), Non-destructive Hook, Catcher, Block Streaming
│   ├── optimizer/                     # 고정 프로브 JSD Sensitivity, Ridge Surrogate, NSGA-II + Exact Archive
│   ├── hub/                           # QuantPlan 직렬화, 정규화된 fingerprint 검증
│   ├── exporters/
│   │   └── compressed_tensors/        # vLLM 호환성 검증, config.json 생성, Track A/B 실행기
│   └── studio/                        # [Optional] FastAPI + WebSocket + Python SSOT 기반 Web UI (dist 번들 포함)
└── tests/                             # 단위 테스트 + 실제 HF 소형 모델 / compressed-tensors 통합 테스트
```

### 2.3 Python API 파사드 및 CLI 필수 계약

1. **최상위 Python API 파사드 (`import autoamq`)**:
   - 사용자가 8개 서브패키지 경로를 외우지 않아도 되도록 `autoamq.introspect()`, `autoamq.estimate_vram()`, `autoamq.search()`, `autoamq.export()`, `autoamq.load_plan()`, `autoamq.save_plan()`을 최상위 네임스페이스에 제공합니다.
2. **Fail-Fast & 무음 캘리브레이션 폴백 금지**:
   - `search` 실행 시 모델 가중치를 메모리에 올리기 **전**에 토크나이저, 캘리브레이션 데이터셋, 후보 `QuantSpec` ID 유효성을 먼저 검증합니다.
   - `datasets` 미설치, 데이터셋명 오타, 네트워크 장애 시 하드코딩된 내장 텍스트로 조용히 폴백하지 않고 명시적 에러를 발생시킵니다. 합성 토큰은 `--synthetic-calib` / `synthetic=True` 명시적 opt-in에서만 허용합니다.
3. **CLI 일관성 및 에러 처리**:
   - `introspect` 산출물(`--plan`)을 `search`에 그대로 연계할 수 있어야 하며, `vram`과 `search` 간 서빙 파라미터(`--batch-size`, `--kv-dtype`, `--vllm-fused`, `--tp`)를 대칭 지원합니다.
   - CLI 최상위에서 `KeyError`, `ValueError`, `ValidationError`, `FileExistsError`를 캐치하여 원시 traceback 대신 원인·해결 방법이 담긴 메시지와 `exit code 1`을 반환합니다. `introspect` 직후 플랜(`pareto_frontier=[]`)을 export할 때 `"VRAM budget infeasible"` 대신 `"No searched solution found"`를 안내합니다.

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
| `global_scale_dtype` | `"fp32" \| None` | 2단계 스케일링용 전역 스케일 포맷 (`NVFP4` 등) | `"fp32"`, `None` |
| `act_dtype` | `"none" \| "int" \| "fp"` | 활성화 양자화 타입 (`"none"`이면 A16) | `"none"`, `"fp"`, `"int"` |
| `act_bits` | `int` | 활성화 비트 폭 | `16`, `8`, `4` |
| `act_granularity` | `"per_tensor" \| "per_token" \| "per_group"` | 활성화 스케일링 단위 | `"per_token"`, `"per_group"` |
| `act_group_size` | `int \| None` | 활성화 그룹 크기 (`per_group` 시 사용) | `16`, `32`, `None` |

> [!NOTE]
> `clip_method`(`minmax` / `mse_grid`)는 포맷 IR(`QuantSpec`)에서 제거하고 패킹/캘리브레이션 실행 옵션으로 분리합니다. 또한 `weight_dtype`과 `weight_bits`/`act_dtype`/`scale_dtype` 간 비정상 조합(예: `weight_dtype="fp", weight_bits=2`, `weight_dtype="bf16"`인데 `act_dtype="int"`, `scale_dtype=None`인 양자화 스펙)은 Pydantic 검증에서 즉시 거부합니다.

#### 대표 프리셋 카탈로그 (vLLM 네이티브 지원 전용)
> vLLM `WNA16_SUPPORTED_BITS = [4, 8]` 정책에 맞춰 미지원 `W2A16`/`W3A16`은 카탈로그에서 제거했습니다. 기본 탐색 프리셋은 `w4a16_int_g128`, `w8a8_fp8`, `bf16`이며, `nvfp4`/`nvfp4a16`은 업스트림 수식(`tensor_group`, 역수 `weight_global_scale = 2688.0 / amax`)으로 정렬해 **Blackwell opt-in 전용**으로 카탈로그에 유지합니다.

| `id` | Weight | Activation | Group / Block | Scale | vLLM `compressed-tensors` 매핑 |
|---|---|---|---|---|---|
| `w4a16_int_g32` / `g64` / `g128` | INT4 sym | A16 (`none`) | `32` / `64` / `128` | `fp16` | `pack-quantized` (`num_bits=4`) |
| `w4a16_asym_g128` | INT4 asym | A16 (`none`) | `128` | `fp16` | `pack-quantized` (`num_bits=4`, asym) |
| `w8a16_int_ch` | INT8 sym | A16 (`none`) | `None` (channel) | `fp16` | `pack-quantized` (`num_bits=8`) |
| `w8a8_int8` | INT8 sym | INT8 dynamic per-token | `None` (channel) | `fp32` | `int-quantized` |
| `w4a8_fp8` | INT4 sym | FP8 E4M3 dynamic per-token | `128` | `fp16` | `pack-quantized` (W4A8 FP8) |
| `w8a16_fp8` | FP8 E4M3 | A16 (`none`) | `None` (channel) | `fp32` | `float-quantized` |
| `w8a8_fp8` | FP8 E4M3 | FP8 E4M3 dynamic per-token | `None` (channel) | `fp32` | `float-quantized` |
| `fp8_block` | FP8 E4M3 | FP8 E4M3 dynamic group-128 | `[128, 128]` block | `fp32` | `float-quantized` (`strategy="block"`) |
| `mxfp4` / `mxfp4a16` | FP4 E2M1 | FP4 E2M1 dynamic per-group / A16 | `32` | `e8m0` (`uint8`) | `mxfp4-pack-quantized` |
| `nvfp4` / `nvfp4a16` *(Blackwell opt-in)* | FP4 E2M1 | FP4 E2M1 `dynamic="local"` / A16 | `16` (`tensor_group`) | `fp8_e4m3` + global `fp32` (`2688/amax`) | `nvfp4-pack-quantized` |
| `bf16` / `fp16` | BF16 / FP16 (원본 유지) | A16 (`none`) | `None` | `None` | `ignore` (Unquantized, top-level `"dense"`) |

### 3.2 `QuantTarget`, `CoAssignmentGroup`, `ConstraintRule`

- **`QuantTarget`**: 양자화 탐색 대상이 되는 개별 파라미터/모듈.
  - `name` (FQN, 예: `"model.layers.0.self_attn.q_proj"`), `layer_idx`, `block_id`, `role` (`"attention" | "mlp" | "moe_router" | "moe_expert" | "ssm" | "embed" | "lm_head"`), `module_type` (`"Linear" | "FusedExpertParam" | "Conv1d" | "Param"`), `param_name` (기본 `"weight"`, 3D MoE Parameter의 경우 `"gate_up_proj"` / `"down_proj"` 등), `shape` (양수 차원 검증 필수), `param_count`, `co_assign_group_id`.
- **`CoAssignmentGroup`**: vLLM Fused Layer 등으로 인해 **반드시 동일한 `QuantSpec`을 공유해야 하는 타겟 집합**.
  - 예: `L00_qkv = ["model.layers.0.self_attn.q_proj", "...k_proj", "...v_proj"]`
  - 탐색 변수(Decision Variable)는 개별 타겟이 아니라 **그룹 단위(또는 비그룹 개별 타겟 단위)**로 정의되어 vLLM 호환성과 탐색 효율을 동시에 확보합니다.
  - **중복 직렬화 제거**: `co_assign_groups` 딕셔너리는 각 `QuantTarget.co_assign_group_id`에서 100% 파생 가능하므로 JSON 파일에 중복 저장하지 않고 런타임 파생 프로퍼티로 제공합니다(256-expert 비융합 MoE에서 JSON 비대화 방지).
- **`ConstraintRule`**:
  - `mode`: `"free"` (모든 허용 카탈로그 탐색) | `"lock"` (특정 `spec_id` 고정) | `"range"` (허용 `spec_id` 부분집합 제한) | `"skip"` (양자화 제외 및 `ignore` 처리)

### 3.3 `QuantPlan` v1.0 전체 스키마 예시 및 교차 검증 규칙

`QuantPlan` 파일(`*.amq.json`)은 **자기 완결적(Self-Contained)** 구조로 설계되어 CLI·Studio·Exporter 간 단일 진실 공급원 역할을 수행합니다. Pydantic 교차 검증은 `model_copy(update=...)`로 우회하지 않고 모든 변경·병합 연산 후 반드시 재검증하며, 다음 불변식을 강제합니다:
- `pareto_frontier`가 비어 있을 때 `active_solution_id` 설정 금지, `quant_catalog` 키와 `spec.id` 일치, `ParetoPoint.assignments` 내 모든 변수/스펙 ID 유효성 확인.
- `surrogate_predictor`는 필수 필드가 아닌 optional/sidecar 필드로 취급(미포함 시 경량 레시피 유지 가능).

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
        "param_name": "weight",
        "shape": [4096, 2048],
        "param_count": 8388608,
        "co_assign_group_id": "L00_qkv"
      }
    ]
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
      "scale_dtype": "fp32",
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
    "type": "ridge_v1",
    "active_groups": ["L00_qkv", "L00_o"],
    "spec_order": ["w4a16_int_g128", "w8a8_fp8", "bf16"],
    "weights": [[0.012, -0.003, -0.009], [0.008, -0.002, -0.006]],
    "bias": 0.011
  },
  "provenance": {
    "autoamq_version": "2.0.0",
    "calibration_dataset": "wikitext2-32x2048",
    "created_at": "2026-12-18T00:55:00Z"
  }
}
```

> [!TIP]
> **경량 레시피 공유 원칙**: `co_assign_groups`를 직렬화에서 생략하고 `surrogate_predictor`를 optional로 분리하면 대형 모델 레시피도 수백 KB 수준으로 유지할 수 있습니다.

---

## 4. Core Engine 상세 명세 (`autoamq` 코어 모듈)

### 4.1 Model Graph Introspector
가중치 전체를 GPU에 올리지 않고도 체크포인트 `safetensors` 헤더 + `config.json` 또는 `transformers` `init_empty_weights()`(meta tensor)로 모델 그래프를 분석합니다.

1. **Config-first 구조 추론 + Tensor-Shape 교차 검증**:
   - 기존 "Pure tensor-shape-first" 다수결 추론(GPT-2 `Conv1D` 4x 오차, Mamba-2 `n_groups` 8x 오차 원인)을 폐기하고, **`config.json` 우선 참조 후 tensor shape로 교차 검증**합니다. `Conv1D` weight(`[in, out]`)는 `safetensors` 경로에서도 `[out, in]`으로 정규화합니다.
2. **자동 패밀리 판별 (`arch_family`)**:
   - `config.json`(예: `layer_types`, `num_experts`, 0이 아닌 `state_size` 등) 및 모듈 구조를 검사해 `dense` / `moe` / `mamba` / `hybrid`로 분류합니다. (Phi-1/2 `mixer`나 `state_size=0` Dense의 `hybrid` 오분류 차단)
3. **모듈 스캔 및 Role 태깅 (TF 5.x MoE Router & 3D Fused Weight 필수 반영)**:
   - `nn.Linear`뿐만 아니라 `transformers` 5.x에서 `nn.Linear`를 상속하지 않는 **non-Linear MoE Router (`*TopKRouter`, `shared_expert_gate`)**와 **`.weight` 접미사를 포함한 3D Fused Expert 텐서(`experts.w1.weight` 등)**, Mamba `conv1d`/`in_proj`/`out_proj`/`dt_proj`/`x_proj`를 누락 없이 탐색하고 Role을 부여합니다.
4. **Tied-Weight `fingerprint` 정규화**:
   - `tie_word_embeddings=True` 모델에서 `module` 경로와 `safetensors` 경로의 `targets`와 `fingerprint`가 100% 일치하도록, `tied_to` 타겟을 해시·VRAM 합산에서 일관되게 정규화(중복 계산 방지)합니다.
5. **vLLM Fused Co-Assignment 자동 생성 (`vllm_fused_grouping: bool = True`)**:
   - 동일 블록 내 `q_proj`, `k_proj`, `v_proj` → `L{i:03d}_qkv` (100레이어 이상 정렬 보장)
   - 동일 블록 내 `gate_proj`, `up_proj` → `L{i:03d}_gate_up`
   - MoE 라우티드 익스퍼트: 기본값은 `per_layer_moe`(`L{i:03d}_moe_w13`, `L{i:03d}_moe_w2`)로 `FusedMoE` 커널 호환성과 탐색 차원 축소를 동시에 달성합니다. (`per_expert` 모드는 탐색 차원 폭증 및 3D Fused 체크포인트 비호환으로 v2.1+ 후순위로 이연)

### 4.2 Constraint Engine
모든 제약 규칙을 단일 우선순위 파이프라인으로 병합해 각 결정 변수(Decision Variable)의 허용 `QuantSpec` 부분집합을 산출합니다.

1. **아키텍처 기본 보호 규칙 (Default Guards, 사용자 해제 가능)**:
   - `embed_tokens`, `lm_head` → 기본 `skip` (`BF16/FP16`)
   - MoE `router` / `gate` (`*TopKRouter`, `shared_expert_gate` 포함) → 기본 `lock(bf16)` (카탈로그에 `bf16`이 없을 때는 `QuantPlan` 검증과 충돌하지 않도록 `skip` 또는 카탈로그 동기화 규칙을 일관되게 적용)
   - Mamba 비-Linear/상태 파라미터 (`conv1d`, `A_log`, `D`, `dt_bias`) → 기본 `skip`, 민감 선형 레이어(`dt_proj`, `x_proj`) → 기본 `lock(bf16)` 권장
2. **vLLM Co-Assignment 규칙 & Strict 충돌 검증**:
   - 동일 `CoAssignmentGroup`에 속한 모든 타겟은 항상 동일한 `QuantSpec`만 허용합니다.
   - **Strict 검증 (필수)**: 동일 `CoAssignmentGroup` 내 상충하는 사용자 제약(`q_proj=w4`, `k_proj=w8`) 지정 시 침묵 덮어쓰기 대신 **즉시 `ValueError`**를 발생시킵니다. 또한 매칭되는 타겟/그룹이 없는 오타 제약 키에 대해서도 기본 `strict=True`로 `ValueError`를 반환하며, `range`와 `lock`의 카탈로그 검증 기준 및 FQN > Group ID 우선순위를 일관되게 적용합니다.
3. **사용자 Override (UI/CLI Lock / Range / Skip)**:
   - 사용자가 명시한 `lock`, `range`, `skip` 규칙이 최상위 우선순위를 가지며, Core 탐색기뿐 아니라 Exporter/Validator에서도 동일하게 강제 검증됩니다.
4. **Prior Knowledge Pruning (`min_protected_bits` Opt-in)**:
   - 기존 `weight_bits > 3` 하드코딩으로 `W4/FP8/BF16` 카탈로그에서 무음 no-op이 되던 문제를 정리하여, 기본 탐색에서는 강제 가지치기를 끄고 사용자가 `min_protected_bits`를 명시한 경우에만 동작하는 선택 옵션으로 축소합니다.

### 4.3 정밀 VRAM 예상 계산기 (Precision VRAM Estimator)
텍스트 LLM(Dense, MoE, Mamba, Hybrid)의 실제 서빙 메모리 사용량을 계산합니다.

$$V_{\text{total}} = V_{\text{weights}} + V_{\text{cache}} + V_{\text{act}} + V_{\text{runtime}}$$

1. **가중치 + 메타데이터 ($V_{\text{weights}}$)**:
   - 각 타겟 $t$와 할당된 스펙 $s$에 대해:
     $$V_w(t, s) = \frac{N_t \cdot b_w(s)}{8} + N_{\text{groups}}(t, s) \cdot \left(\text{bytes}(s_{\text{scale}}) + \mathbb{1}_{\text{asym}}(s) \cdot \frac{b_w(s)}{8}\right)$$
   - `bf16`/`fp16` 또는 `skip` 레이어는 2 bytes/param으로 합산하며(tied `lm_head` 중복 제외), MoE는 **전체 Expert 파라미터 합계**를 반영합니다.
2. **캐시 메모리 ($V_{\text{cache}}$ — 아키텍처별 자동 분기)**:
   - **Standard Attention (MHA / GQA / MQA)**:
     $$V_{\text{kv,attn}} = 2 \cdot L_{\text{attn}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S_{\text{total}} \cdot B \cdot \text{bytes}(\text{kv\_dtype})$$
   - **MLA (DeepSeek 계열 `kv_lora_rank` 감지 시)**:
     $$V_{\text{kv,mla}} = L_{\text{attn}} \cdot (d_{\text{kv\_lora}} + d_{\text{rope}}) \cdot S_{\text{total}} \cdot B \cdot \text{bytes}(\text{kv\_dtype})$$
   - **Mamba / SSM State Cache** (컨텍스트 길이 $S_{\text{total}}$에 무관하고 배치 크기 $B$에만 비례하는 상수항):
     $$V_{\text{ssm}} = L_{\text{ssm}} \cdot B \cdot \left(d_{\text{inner}} \cdot d_{\text{state}} \cdot \text{bytes}(\text{state\_dtype}) + d_{\text{conv\_ch}} \cdot (d_{\text{conv}} - 1) \cdot \text{bytes}(\text{conv\_dtype})\right)$$
     - Mamba-1은 $d_{\text{conv\_ch}} = d_{\text{inner}}$, **Mamba-2는 $d_{\text{conv\_ch}} = d_{\text{inner}} + 2 \cdot n_{\text{groups}} \cdot d_{\text{state}}$**를 적용합니다(`n_groups`는 `config.json` 우선 참조).
   - Hybrid 모델은 $V_{\text{cache}} = V_{\text{kv,attn/mla}} + V_{\text{ssm}}$ 으로 정확히 합산합니다.
3. **활성화, 런타임 마진 및 Tensor Parallelism (`tp_size`)**:
   - **Chunked Prefill 기반 Activation**: 기존 `batch_size * context_length` 선형 공식(32K~128K 컨텍스트에서 4~16 GiB 폭증)을 폐기하고, vLLM 서빙 현실에 맞춰 **`max_num_batched_tokens` (예: 기본 2048~8192) 기반 상한 모델**을 사용합니다.
   - **단일 Runtime 예산 모델 & `tp_size`**: `gpu_memory_utilization`과 `cuda_context + 3% fragmentation`의 이중 차감을 제거해 단일 예산 모델을 적용하고, 대형 모델(70B~671B) 분산 서빙을 위한 **`tensor_parallel_size` (`tp_size`)**를 지원합니다.

### 4.4 Block-wise Streaming On-the-Fly RTN Proxy Engine (v2 핵심 갱신)

v2에서는 **단일 실행 경로(Block-wise Streaming Only)**로 통일하여 초대형 모델(70B+)과 소형 모델을 동일한 로직으로 처리합니다. (`transformers`/`accelerate`의 동적 offload 연동이나 GPU 상주 고속 경로는 추후 필요 시 확장)

#### (1) 수학적 정확성 원칙: End-to-End Propagated Streaming
- 분할 단위는 개별 `nn.Linear`가 아니라 **Decoder Block 1개(`model.layers[i]`)**입니다.
- 각 후보 $m$은 직전 블록의 **양자화된 출력 hidden state $h_i^{(m)}$**을 그대로 다음 블록 `i+1`에 전달합니다:
  $$h_{i+1}^{(m)} = \text{Block}_i\!\left(h_i^{(m)};\, \text{QDQ}(W_i, \text{spec}_i^{(m)})\right)$$
- `use_cache=False`(Calibration Prefill) 조건에서 Dense, MoE, Mamba, Hybrid 모두 전체 모델에 QDQ를 적용한 forward와 **수치적으로 동일**하며 레이어 간 오차 누적을 100% 보존합니다. (원본 $h_i^{\text{ref}}$를 매 블록 입력으로 재사용하지 않음)

#### (2) 실행 프로토콜: Per-Layer Catcher + 고정 Wave 스트리밍
1. **Phase 0 — Reference Pass & Per-Layer Catcher (탐색 시작 전 1회)**:
   - 원본 BF16/FP16 모델을 블록 단위로 1회 통과시키며 다음 두 가지를 동시에 확보합니다.
     - **Top-K Reference Logits 캐시**: 전체 Vocab 대신 Top-K(기본 $K=256$) 확률 + 잔여 tail 확률 질량($1 - \sum p_{\text{top-K}}$)만 저장.
     - **Per-Layer Call Signature 캡처**: 각 블록 `i`에 실제로 전달된 `(extra_args, kwargs)` 템플릿(`position_embeddings`, 레이어별 `attention_mask` — Sliding Window/Local-Global RoPE/2D Mamba mask 등 — 및 출력 튜플 언패킹 규칙)을 Pre-hook으로 기록합니다.
     - **초기 임베딩 출력 $h_0$**를 CPU에 저장합니다.
2. **Phase 1 — Fixed-Wave Block Streaming (탐색 중 후보 평가)**:
   - 한 세대의 평가 대상 후보들을 **고정 크기 `candidate_wave_size`**(설정값, 기본 `8`)로 나누어 Wave 단위로 평가합니다. (동적 RAM 프로빙 로직 없이 예측 가능한 고정 메모리 상한 유지)
   - 각 Wave 시작 시, 후보마다 **`h_wave[m] = h_0.clone()`**으로 독립 텐서를 생성해 in-place 연산에 의한 후보 간 입력 오염을 원천 차단합니다.
   - `Block i = 0 .. N-1`을 순회하며:
     1. **Block `i`의 원본 BF16 가중치를 GPU에 단 1회 적재** (디스크/CPU `safetensors` 스트리밍).
     2. 복잡한 블록 단위 배치 병합 없이, Wave 내 후보 `m = 0 .. W-1`을 **순차 실행**하며 해당 후보의 `assignments`에 맞춰 비파괴적 On-the-Fly RTN QDQ Hook을 적용하고 forward를 수행합니다.
     3. 모든 후보의 `h_wave[m]`이 갱신되면 Block `i` 가중치를 즉시 GPU에서 해제하고 `Block i+1`로 이동합니다.
   - 마지막 블록 종료 후 `Norm → LM Head`를 통과시켜 캐시된 Top-K Reference Logits 대비 JSD를 계산합니다.

```mermaid
sequenceDiagram
    participant Loader as "Safetensors Block Loader"
    participant GPU as "GPU Compute (1 Block BF16 + Ephemeral QDQ)"
    participant Wave as "Wave Hidden States (Fixed W개, CPU/GPU)"

    Note over Loader,Wave: "Phase 0 (1회): Reference Forward + Per-Layer (args, kwargs) 캡처 + h0 & Top-K Logits 저장"
    Note over Wave: "Wave 시작: 후보 m=0..W-1 각각 h_wave[m] = h0.clone() 생성"

    loop "Block i = 0 .. N-1"
        Loader->>GPU: "Load Block i Original BF16 Weights (1회)"
        loop "Candidate m = 0 .. W-1 in Wave"
            Wave->>GPU: "Pass h_wave[m] + Captured Block i kwargs"
            GPU->>GPU: "Non-destructive On-the-Fly RTN QDQ (Linear & 3D MoE Param) -> Forward"
            GPU-->>Wave: "Store updated h_wave[m] for Block i+1"
        end
        GPU->>GPU: "Release Block i Weights"
    end
```

#### (3) 비파괴적 QDQ Hook 규격 (`nn.Linear` + MoE 3D `nn.Parameter` 통합)
- **원본 가중치 무훼손(Non-destructive)**: `module.weight.data`를 절대 덮어쓰지 않습니다. 연산 직전에 원본 BF16 가중치로부터 임시 QDQ 텐서를 생성해 연산하고, forward 종료 직후 참조를 해제해 PyTorch CUDA Caching Allocator가 `O(단일 최대 레이어 크기)` 수준에서 메모리를 자동 재사용하도록 합니다.
- **대상 모듈 통합 지원**:
  - **`nn.Linear`**: `forward` 실행 시 `w_qdq = rtn_qdq_weight(self.weight, spec)`, `x_qdq = rtn_qdq_act(x, spec)` 후 `F.linear(x_qdq, w_qdq, self.bias)` 수행 (`register_forward_pre_hook(..., with_kwargs=True)`로 keyword 인자 호출 시 활성화 양자화 누락 방지).
  - **MoE 3D Fused `nn.Parameter`** (예: `experts.gate_up_proj`, `experts.down_proj` 등 `nn.Linear`가 아닌 파라미터): 해당 부모 모듈의 `forward_pre_hook`에서 원본 `nn.Parameter` 참조를 보관한 채 임시 QDQ 텐서로 바인딩하고, `try ... finally`(또는 post-hook)로 **예외 발생 시에도 원본 BF16 파라미터를 반드시 복구**합니다.
- **전체 실행은 `torch.inference_mode()`**로 감싸 autograd 그래프 생성을 완전히 차단합니다.
- **필수 수치·메모리 가드**:
  1. **비대칭 INT 0-앵커링 & 스케일 하한**: 비대칭(`W2/W3`) 그룹 내 모든 원소가 양수 또는 음수여도 `0`을 범위 내에 포함시켜 단일 상수로 붕괴하지 않도록 앵커링하고, 소규모 가중치(`1e-4` 이하) 보호를 위해 `scale` 하한은 `1e-12` 수준으로 설정합니다.
  2. **FP4 메모리 폭증 차단**: FP4 E2M1 양자화 시 `(abs_x.unsqueeze(-1) - grid)` 같은 8배 크기 브로드캐스트 임시 텐서 생성을 금지하고, 경계 비교/`torch.bucketize` 방식으로 $O(1)$ 임시 메모리만 사용합니다.

#### (4) On-the-Fly RTN QDQ 연산 및 vLLM 수치 정합성 규격 (필수 검증 대상)
실제 vLLM `compressed-tensors` 서빙 결과와의 괴리를 막기 위해, 각 포맷의 **가중치 격자뿐만 아니라 스케일 자체의 양자화 규칙**까지 QDQ에 정확히 모델링합니다.

| 포맷군 | Weight QDQ 규칙 (`compressed-tensors` 정렬) | Scale 양자화 규칙 (핵심) | Activation QDQ 규칙 |
|---|---|---|---|
| **INT (`W4/8A16`, `W4A8`)** | Sym: `abs_max / ((qmax - qmin) / 2)` (`7.5`/`127.5`), Asym: 0-앵커링 + `round` (IEEE half-to-even) + `clamp` | `fp16` 또는 `bf16` 캐스팅 (`compressed-tensors`와 동일) | 없음 (`none`) 또는 `W4A8` FP8 dynamic per-token |
| **INT8 (`W8A8_INT8`)** | INT8 Sym `per-channel` (`abs_max / 127.5`) | `fp32` | Dynamic `per-token` INT8 Sym |
| **FP8 (`W8A8_FP8`, `W8A16_FP8`, `FP8_BLOCK`)** | `torch.float8_e4m3fn` 캐스팅 (`clamp(-448, 448)`), `FP8_BLOCK`은 2D `[128, 128]` 블록 | `fp32` (channel 또는 block scale) | Dynamic `per-token` 또는 `per-group(128)` `float8_e4m3fn` |
| **NVFP4 (`nvfp4`, `nvfp4a16`)** *(Blackwell opt-in)* | FP4 E2M1 격자(`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`), `group_size=16`, `strategy="tensor_group"` | **2단계 역수 스케일**: `global_scale = 2688.0 / amax` (`fp32`) + group-16 **`fp8_e4m3fn`** 로컬 스케일(`round_to_fp8(global_scale * group_amax / 6.0)`) | `nvfp4`: `dynamic="local"` per-group(16) FP4 E2M1 (`nvfp4a16`: A16) |
| **MXFP4 (`mxfp4`, `mxfp4a16`)** | FP4 E2M1 격자, `group_size=32` | `round_to_power_2` 기반 **`E8M0` `uint8` (`127 + floor(log2(p2)) - 2`)** 라운딩 반영 | `mxfp4`: Dynamic `per-group(32)` FP4 E2M1 + `E8M0` (`mxfp4a16`: A16) |

> [!IMPORTANT]
> **수치 정합성 필수 검증 (Parity Gate)**: M2/M3 단계에서 모든 지원 `QuantSpec`(`W4A16`, `W8A16`, `W8A8_FP8`, `NVFP4`, `MXFP4`)에 대해 ① **AutoAMQ On-the-Fly QDQ 출력 vs `compressed-tensors` 실제 패킹·역양자화 출력 간의 텐서 오차 검증**, ② **Block-wise Streaming 출력 vs Full-Model QDQ 출력 간의 수치 동일성(`atol`/`rtol`) 검증**을 자동화 단위 테스트로 통과해야 합니다.

### 4.5 AMQ Search Engine (Sensitivity → Surrogate Predictor → NSGA-II)
원 논문의 핵심 컴포넌트를 `QuantPlan`과 제약 엔진에 맞추어 통합하되, 실증 평가에서 드러난 고차원 수치 불안정 및 Pareto 도태 결함을 제거합니다.

1. **고정 프로브 Sensitivity Analyzer**:
   - `protect_edge_blocks` 적용 **전**, 모든 비-스킵 결정 변수에 대해 **동일한 고정 기준 프로브 스펙**(예: 카탈로그 내 대표 4-bit 스펙)을 적용했을 때의 Reference 대비 JSD 증가량을 측정해 공정하게 레이어 간 민감도를 비교합니다.
2. **고차원 안정 Quality Predictor (Surrogate 교체)**:
   - 기존 Thin-Plate Spline RBF(`rbf_v1`)는 Locked/Skipped 상수 컬럼으로 인한 특이행렬 폭발(`cond ~ 1e20`) 및 LLM 고차원 소표본($d \gg n$)에서 음의 상관(`Pearson -0.08 ~ -0.43`)이 실증되어 **폐기**합니다.
   - 대신 **Locked/Skipped 상수 변수를 입력 피처에서 완전히 제외**하고, 이질적 포맷 간 임의 서수 거리 문제를 없앤 **One-Hot/Per-Spec 기반 Ridge 또는 가산형(Additive + Low-Rank) Surrogate (`ridge_v1` / `additive_v1`)**를 기본 채택합니다. (선형/가산형 모델이므로 경량 JSON 직렬화 및 향후 UI 연산에도 <1ms로 동작)
   - `MLPSurrogatePredictor` 등 추가 비선형 모델은 v2.1+ 선택 옵션으로 이연합니다.
3. **Constraint-Aware NSGA-II + Exact Archive**:
   - 다목적 최적화: Objective 1 `weight_gb` (또는 `V_total`) 최소화 / Objective 2 `pred_jsd` 최소화.
   - Hard Constraint: 사용자 지정 `V_budget` 초과 해 페널티/필터링 및 모든 `lock`/`range`/`co_assign` 제약 준수.
   - **Exact Archive 보존 (필수)**: 실제 On-the-Fly RTN Proxy로 Exact 평가된 Pareto 해를 별도 `ExactArchive`에 보존하여, 미평가 Surrogate 예측치(특히 과소/음수 예측)가 이미 검증된 우수 Exact 해(예: `all-w8a8_fp8`)를 지배·탈락시키지 못하도록 차단합니다.
   - `reoptimize_unlocked()` 실행 시에도 원본 탐색에서 적용된 제약 정책을 임의로 해제하지 않고 일관되게 유지합니다.

---

## 5. Exporter 상세 명세 (`autoamq.exporters`)

### 5.1 직접 인터페이스 (`CompressedTensorsExporter`)
v2에서는 실제 구현 백엔드가 vLLM `compressed-tensors` 단일 타겟이므로, `**kwargs`로 타입 안전성을 해치는 `BaseExporter` 다중 백엔드 동적 레지스트리는 **v2.1+ 후순위**로 이연하고 명시적 옵션 모델을 갖춘 **`CompressedTensorsExporter` 직접 인터페이스**를 사용합니다.

### 5.2 `CompressedTensorsExporter` (vLLM 네이티브 통합)
vLLM이 `--quantization` 별도 플래그 없이 `config.json`만으로 자동 인식·실행하는 표준 체크포인트를 생성합니다.

#### (1) vLLM 호환성 사전 검증 (`validate`)
- `CoAssignmentGroup`(`q/k/v`, `gate/up`, 레이어별 MoE `w13`) 내 모든 타겟이 동일한 `QuantSpec`을 가지는지 검증합니다. 단, `bf16`과 `skip`처럼 결과적으로 동일한 unquantized 상태는 오탐(`FUSED_GROUP_MISMATCH`)으로 막지 않습니다.
- `tie_word_embeddings=True` 모델에서 `lm_head`를 양자화 대상으로 지정한 경우 경고에 그치지 않고 **`error`로 차단**합니다(체크포인트 내 `lm_head` 텐서 누락 방지).
- `in_features`뿐만 아니라 **`out_features` pack_factor 정렬**, `FusedMoE` `w13/w2` 정합성 및 3D 차원, **`ConstraintRule(mode="lock")` / `range` 위반 여부**를 모두 검증합니다.
- 비-Linear/상태 파라미터(`conv1d`, `A_log`, `D`) 및 `skip` 지정 모듈이 누락 없이 `ignore` 목록에 포함되는지 검증합니다.
- `compressed-tensors`가 설치된 환경에서는 **`compressed_tensors.QuantizationConfig.model_validate()`**를 연동해 스키마 정합성을 직접 확인합니다.

#### (2) `config.json` 매핑 규칙
선택된 해(`assignments`)를 `QuantSpec`별로 역그룹핑하여 `quantization_config`를 생성하며, `ConstraintRule`의 `skip`뿐 아니라 **`lock`/`range` 규칙도 일관되게 반영**합니다.

- `quant_method`: `"compressed-tensors"`
- `format`: 단일 스펙만 사용 시 해당 포맷(`"pack-quantized"`, `"float-quantized"` 등), 2개 이상 스펙 혼합 시 **`"mixed-precision"`**, 전체 미양자화 시 **`"dense"`** (`"unquantized"` 비표준 문자열 금지)
- `ignore`: `skip` 및 `bf16`/`fp16`으로 지정된 모든 모듈 FQN 목록
- `config_groups`: 스펙 ID별 그룹 정의 (`targets`, `format`, `weights`, `input_activations`) — `w8a8_int8` `weight_scale`은 **`fp32`**, `weight_shape`는 **`int64`** 규약을 따릅니다.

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

#### (3) 체크포인트 생성 2-Track 지원 (`llm-compressor` 위임 통일)
- **Track A — `llm-compressor` Delegation (기본)**:
  - 자체 수동 비트패커(`packer.py`, ~670줄)를 제거하여 패킹 불일치 위험을 원천 차단합니다.
  - vLLM 호환성 검증(`validate`)과 `output_dir` 안전성 검사(원본 경로 동일 여부, `overwrite` 보호) 통과 후, 데이터 없는 RTN/동적 포맷은 `llmcompressor.model_free_ptq`(또는 `oneshot` RTN)로, 캘리브레이션이 필요한 포맷/알고리즘은 `llmcompressor.oneshot(..., pipeline="sequential", moe_calibrate_all_experts=True)`에 위임합니다.
- **Track B — `llm-compressor` Recipe Export**:
  - `recipe.yaml` + `quantization_config.json` 출력에 집중합니다. `algorithm="awq"` 시 `AWQModifier` 단독이 아닌 **`[AWQModifier, QuantizationModifier]` 체이닝**을 생성하고, MoE/Hybrid 대형 모델용 `pipeline="sequential"`, `moe_calibrate_all_experts=True` 메타 구성을 반영합니다. 자동 실행 Python 스크립트 생성은 v2.1+로 이연합니다.

---

## 6. Studio UI 상세 명세 (`autoamq.studio`, Optional `autoamq[studio]`)

### 6.1 실행 모드 단순화: Python API 단일 진실원(SSOT) Live 모드 단일화
v1/초기 설계에서 제안했던 **Static Zero-GPU Mode (TypeScript 700줄 이중 구현: `vramEstimator.ts`, `compressedTensorsExport.ts`, `rbfPredictor.ts`) 및 빈 `recipes/` 파일 호스팅은 스펙 드리프트와 유지보수 비용을 폭증시키는 과설계로 판단해 v2.1+로 이연**합니다.
- v2의 Studio는 **Optional 패키지(`pip install 'autoamq[studio]'`)**로서 코어 CLI/Python API가 안정화된 뒤 연동하며, 모든 VRAM 계산·Surrogate 예측·`compressed-tensors` 검증/생성 로직은 **Python 백엔드 API를 단일 진실원(SSOT)**으로 호출합니다.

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
│ • vLLM 검증 상태: ✅ Fused Group OK         │ Spec: [W4][●FP8][BF16]       │
│                                            │ [🔒 Lock] [Range]             │
│                                            │ What-If: +0.04GB / ΔJSD -0.002│
└────────────────────────────────────────────┴───────────────────────────────┘
```

#### 주요 UI 컴포넌트 명세
1. **Model Visualizer (`Matrix Heatmap` & `Expandable Block Graph`)**: 행(레이어) × 열(Role/Fused Group🔗) 가상화 그리드 및 클릭 확장형 블록 그래프.
2. **Pareto Frontier Explorer & VRAM Breakdown Bar**: Pareto 산점도 + VRAM Budget 슬라이더 연동 + `Weights + Metadata` / `KV or SSM Cache` / `Runtime` 스택 막대.
3. **Layer Inspector & Live What-If**: 클릭·드래그로 `QuantSpec`, `Lock`, `Range` 지정 시 Python 백엔드 API를 호출해 정확한 `ΔGB`/`ΔJSD`를 반영하고, `[✓ Verify Exact]` 및 `[🔄 Re-optimize Unlocked]` 실행.

### 6.3 필수 서버 안전장치 및 API 계약
1. **동시성·상태·수명주기 가드**:
   - GPU 작업(`search`, `reoptimize`, `verify`, `pack`)은 **`asyncio.Semaphore(1)`**로 동시 실행을 1개로 제한해 중복 요청에 의한 CUDA OOM을 차단합니다.
   - Job 취소(`DELETE /api/search/{job_id}`), 완료 Job LRU eviction, FastAPI `lifespan` 종료 정리 훅을 필수로 구현합니다.
   - Track A 대용량 체크포인트 패킹(`POST /api/export/compressed-tensors`)은 HTTP 동기 블로킹 대신 비동기 Job으로 실행합니다.
2. **보안·패키징·포트 단일화**:
   - 임의 경로 읽기/쓰기(Path Traversal 및 무제한 `overwrite`) 차단을 위해 파일 경로는 명시된 작업 루트(`is_relative_to`) 내부로 제한합니다.
   - `autoamq studio` 단일 엔트리포인트(기본 포트 `8000`으로 Vite proxy/CORS 통일)로 통합하고, 빌드된 `web/dist` 정적 자산을 wheel 패키지에 포함(미빌드 시 명확한 안내 HTML 반환)합니다.

| 엔드포인트 | 프로토콜 | 역할 |
|---|---|---|
| `POST /api/introspect` | REST | HF 모델 ID / 로컬 경로 파싱 → 초기 `QuantPlan` + VRAM 메타데이터 반환 |
| `POST /api/vram/estimate` | REST | 컨텍스트 길이, 배치, KV dtype, TP, 할당안 변경에 따른 실시간 VRAM 재계산 |
| `POST /api/search/start` | REST | 후보 `QuantSpec`, 예산, Constraint, `candidate_wave_size`를 받아 백그라운드 AMQ 탐색 시작 |
| `DELETE /api/search/{job_id}` | REST | 실행 중인 탐색 Job 취소 및 리소스 해제 |
| `WS /api/search/ws/{job_id}` | WebSocket | 세대별 탐색 진행률, 최신 Pareto Frontier, Predictor 상태 실시간 스트리밍 |
| `POST /api/verify/exact` | REST | 현재 수동 편집된 할당안 1개를 Block Streaming RTN Proxy로 Exact JSD 검증 |
| `POST /api/export/compressed-tensors` | REST | `config.json` 미리보기 생성 또는 비동기 Track A 체크포인트 패킹 Job 시작 |

---

## 7. 단계별 구현 로드맵 (Incremental Milestones)

| 마일스톤 | 핵심 산출물 | 완료 검증 기준 (Definition of Done) |
|---|---|---|
| **M1: Core Foundation & IR** | 단일 패키지 `autoamq` + optional extras, 최상위 Python API 파사드, Fail-Fast CLI, `QuantSpec`/`QuantPlan` IR(중복 제거·엄격 검증), Config-first `ModelIntrospector` (TF 5.x Router·Tied 정규화), Strict `ConstraintEngine`, `VRAM Estimator` (Mamba-2·Chunked Prefill·TP) | ① 가중치 다운로드 없이 Llama(Dense), Qwen-MoE/Mixtral(MoE), Mamba-1/2·Hybrid의 타겟/Fused Group/일관된 `fingerprint`/정밀 VRAM 산출 ② 실제 소형 `LlamaForCausalLM` + MoE 단위 테스트 통과 |
| **M2: Block-wise On-the-Fly RTN & Search** | Pure PyTorch On-the-Fly RTN QDQ(수치/메모리 가드 포함), Non-destructive `Linear`+`3D Param` Hook(`with_kwargs=True`), Per-Layer Catcher, 고정 Wave Block Streaming Evaluator, Top-K JSD, 고정 프로브 Sensitivity, Ridge/Additive Surrogate, NSGA-II + Exact Archive | ① 소형 Dense/MoE/Mamba 모델에서 **Block Streaming 출력 == Full-Model QDQ 출력 수치 동일성 테스트 통과** ② 실제 소형 `LlamaForCausalLM` E2E 탐색(CLI + Python API)에서 우수 해 도태 없이 `QuantPlan.amq.json` 출력 |
| **M3: vLLM `compressed-tensors` Exporter** | `CompressedTensorsExporter` (공식 `compressed-tensors` 스키마 검증·`config.json` 생성, Track A `llm-compressor` 위임, Track B `recipe.yaml`/`quantization_config.json`) | ① **실제 `compressed_tensors.QuantizationConfig.model_validate()` 역직렬화 및 On-the-Fly QDQ ↔ `compressed_tensors.fake_quantize` 오라클 수치 정합성 테스트 통과** ② 생성된 혼합 정밀도 레시피·체크포인트가 `llm-compressor` / `vLLM` 규약과 100% 일치 |
| **M4: AutoAMQ Studio UI *(Optional)*** | Python SSOT 기반 React + TS 앱 + FastAPI WebSocket 서버(`Semaphore(1)`·취소·`lifespan`·경로 보안·wheel `dist` 번들) | `pip install 'autoamq[studio]'` 후 `autoamq studio` 실행 시 UI 정상 서빙 + Live 탐색 스트리밍·재최적화·Export E2E 동작 확인 |
| **Future Extensions (v2.1+)** | Static Zero-GPU 웹 뷰어/TS 예측기, NVFP4/MXFP4/3-bit 정식 패킹, Track B 자동 실행 스크립트, `BaseExporter` 플러그인(`GPTQModel`/`llama.cpp`), `transformers`/`accelerate` 동적 오프로드, 커스텀 Triton/CUDA 커널 훅 | 코어 엔진 아키텍처 변경 없이 optional extra 및 플러그인으로 확장 |

---

## 8. 실증 평가 기반 필수 vs 과설계 판정 요약

실제 파이썬 환경에서 코드와 CLI/API를 직접 실행해 검증한 결과를 바탕으로, v2 구현 시 **반드시 유지·고쳐야 할 필수 항목**과 **단순화를 위해 제거·이연할 과설계 항목**을 정리합니다.

| 구분 | 항목 | 판정 | 핵심 이유 |
|---|---|---|---|
| **패키징 / 진입점** | 단일 패키지 `autoamq` + optional extras + `import autoamq` 파사드 + Fail-Fast CLI | **[필수]** | 기존 4-패키지 분리는 의존성 역전·스크립트 중복·경량 모듈의 PyTorch 강제 설치를 유발했고, 무음 캘리브레이션 폴백은 유저를 오도함. |
| | 4-패키지 모노레포 분리 & 빈 `recipes/` 디렉터리 호스팅 | **[과설계 / 제거]** | 독립 배포 단위가 아닌 상태에서 복잡도만 4배 증가시키고 Path Traversal 위험만 노출. |
| **Introspect / Constraints / VRAM** | Config-first Introspect (TF 5.x Router·3D `.weight`·Tied `fingerprint` 정규화) & Strict Constraint 검증 | **[필수]** | 실전 모델(Mixtral/Qwen-MoE/GPT-2/Mamba-2)에서 오분류·가드 누락·오타 무시 버그를 막는 핵심 안전망. |
| | `QuantPlan` 내 `co_assign_groups` 중복 저장, `per_expert` MoE, `weight_bits > 3` Prior Pruning 기본값, `B*L` 선형 Activation 공식 | **[과설계 / 제거·이연]** | 256-expert JSON을 11~20 MB로 키우고, `W4/FP8` 카탈로그에서 무음 no-op이거나 장컨텍스트 VRAM을 4~16 GiB씩 과대추정함. |
| **Proxy / Search** | 고정 프로브 Sensitivity + Locked 제외 Ridge/Additive Surrogate + NSGA-II Exact Archive + 비대칭 0-앵커/FP4 메모리 가드 | **[필수]** | TPS-RBF 폭발(`cond=5e20`, 고차원 음의 상관)로 인한 우수 해 탈락과 FP4 8배 메모리 폭증을 막아 탐색 자체를 정상화. |
| | 탐색용 `mse_grid` (`QuantSpec.clip_method`), `MLPSurrogatePredictor`, 코어 `runtime.py` 내 `_SyntheticPlanModel` | **[과설계 / 분리·이연]** | `mse_grid`는 10~16배 느려 패킹 옵션이 적합하며, 데모용 더미 모델은 테스트/스튜디오 영역으로 격리해야 함. |
| **Exporter (`compressed-tensors`)** | `validator` + `config_builder` (공식 `compressed-tensors` 직접 검증) + Track A `llm-compressor` (`model_free_ptq`/`oneshot`) 위임 + Track B `recipe.yaml` (`AWQModifier` 체이닝 포함) | **[필수]** | vLLM 서빙 직결의 핵심. 자체 비트패킹을 제거하고 공식 업스트림에 위임해 패킹 불일치 위험을 0%로 낮춤. |
| | 자체 수동 비트패커(`packer.py`, ~670줄)·`W2/W3` 미지원 포맷·`BaseExporter` 동적 레지스트리·Track B Python 자동 스크립트·`triton_rtn.py`/`SingleScratchBuffer` | **[과설계 / 제거·이연]** | 수동 bit-packer와 공유 스크래치 버퍼·커스텀 Triton 커널이 NVFP4 역수 붕괴, Mamba 버퍼 오염, 반올림 불일치 등 P0 결함의 주원인. |
| **Studio UI** | Python SSOT 기반 Live GPU Studio (`autoamq[studio]`, 동시성·보안 가드 포함) | **[선택 / 후순위]** | Core+Exporter 파이프라인 안정화 이후 Optional로 제공. |
| | Static Zero-GPU TS 이중 엔진(700줄 중복: `vramEstimator.ts`, `compressedTensorsExport.ts`, `rbfPredictor.ts`) | **[과설계 / 이연]** | Python과 이미 스펙 드리프트가 발생했고 wheel 패키징·테스트 복잡도를 급증시킴. |
