# AutoAMQ 개발 — 정제된 대화 원문 백업

- **대화 제목**: `AutoAMQ 개발`
- **Conversation ID**: `6a0816c5-c75a-4af2-8d99-bddc24ce03a3`
- **추출 시각**: 2026-12-19 01:24:26 UTC
- **비고**: 시스템 메시지, `thinking`, 툴 호출(`tool_calls`/`GENERIC`) JSON 노이즈를 제거하고 사용자 발화와 어시스턴트 최종 응답만 추출함.

---

## [Step 0] User
*2026-12-17T14:29:07Z*

@[conversation:"AutoAMQ 명세서"]

---

## [Step 14] Assistant
*2026-12-17T14:29:51Z*

이전 대화([AutoAMQ 명세서](conversation://7af2ed73-1fde-419e-9230-220963b410cc))와 워크스페이스에 배치된 [autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md) 내용을 모두 확인했습니다.

현재 `/home/woo/project/AutoAMQ` 저장소는 초기 `git` 저장소와 `docs/autoamq_spec.md`만 있는 상태입니다. 어떤 작업부터 시작할까요?

- **Milestone 1 (`autoamq-core` 기반 구축)**: 모노레포 스캐폴딩 + `QuantSpec`/`QuantPlan` v1.0 IR + Dense/MoE/Mamba Introspector + Constraint Engine + 정밀 VRAM 계산기 + 단위 테스트
- **개발 환경 점검**: 현재 Python/PyTorch/CUDA/`vllm`/`compressed-tensors` 환경 및 패키지 관리 도구(`uv`, `poetry`, `pip` 등) 확인 후 셋업
- **명세서 보완/수정**: 구현 전에 [autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md)에서 수정·구체화하고 싶은 항목 조정

원하시는 방향을 알려주시면 바로 진행하겠습니다.

---

## [Step 16] User
*2026-12-17T14:32:16Z*

일단 지금 개발 환경은 개발 환경이 있을 거라고 생각하면서 수정을 해. 그리고 마일스톤들 싹 다 해서 에이전트 몇 개를 돌리든 싹 다 해서 초기 구현을 만들어 놓고 말해 줘.

---

## [Step 58] Assistant
*2026-12-17T14:36:12Z*

I have scaffolded the monorepo and locked the shared `QuantSpec` / `QuantPlan` v1.0 IR under `packages/autoamq-core/src/autoamq_core/ir/`. Four specialist engineers are now implementing Milestones 1–4 in parallel:

- **Core M1 Engineer**: Model Graph Introspector (Dense / MoE / Mamba / Hybrid), Constraint Engine, Precision VRAM Estimator, and Recipe Hub + tests
- **Core M2 Engineer**: Pure PyTorch On-the-Fly RTN Proxy, Single Scratch Buffer, Block-wise Multi-Candidate Streaming, Sensitivity + RBF/MLP Predictor, NSGA-II Search Engine, and CLI + tests
- **Exporters M3 Engineer**: `BaseExporter` interface and `CompressedTensorsExporter` (vLLM compatibility validator, `config.json` builder, Track A streaming RTN packer, Track B `llm-compressor` recipe generator) + tests
- **Studio M4 Engineer**: 3 sample `QuantPlan` recipes, FastAPI + WebSocket server, and React + TypeScript + Vite Studio Web UI

I will integrate and run the cross-package verification audit once they report back.

---

## [Step 60] Assistant
*2026-12-17T14:39:32Z*

**Exporters M3 Engineer** has finished implementing `packages/autoamq-exporters` (`BaseExporter`, `CompressedTensorsExporter`, Track A `StreamingRTNPacker`, Track B `llm-compressor` recipe generator, validator, and tests), verified with `compileall`.

Waiting for Core M1, Core M2, and Studio M4 engineers to complete their modules before running the cross-package audit.

---

## [Step 64] Assistant
*2026-12-17T14:40:16Z*

**Core M1 Engineer** has completed `introspect`, `constraints`, `vram`, `hub`, and their unit tests (`compileall` exited 0).

Waiting for Core M2 Engineer and Studio M4 Engineer to finish.

---

## [Step 68] Assistant
*2026-12-17T14:41:05Z*

**Studio M4 Engineer** has completed the 3 sample recipes (`recipes/*.amq.json`), FastAPI + WebSocket server, and React + TypeScript Studio Web UI (`compileall` and JSON integrity checks passed).

Waiting for **Core M2 Engineer** to finish `proxy`, `search`, and `cli`.

---

## [Step 83] Assistant
*2026-12-17T14:42:45Z*

[autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md)의 **Milestone 1 ~ 4** 전체 초기 구현을 모노레포 구조로 완료했습니다.

---

### 구현 완료 내역

#### 0. 모노레포 & 공통 IR (`autoamq-core/ir`)
- 루트 설정: [pyproject.toml](file:///home/woo/project/AutoAMQ/pyproject.toml), [README.md](file:///home/woo/project/AutoAMQ/README.md), [.gitignore](file:///home/woo/project/AutoAMQ/.gitignore)
- 통합 `QuantSpec` 카탈로그 (`w2a16_int_g64`, `w3a16_int_g128`, `w4a16_int_g128`, `w4a16_int_g64`, `w8a16_int_ch`, `w8a8_int8`, `w8a8_fp8`, `nvfp4`, `mxfp4`, `bf16`, `fp16`): [specs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/specs.py)
- `QuantPlan` v1.0 IR (`QuantTarget`, `ConstraintRule`, `ModelMetadata`, `ParetoPoint`, `SurrogatePredictorData`, `Provenance`): [plan.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/plan.py)
- 서빙 & VRAM 스키마 (`ServingConfig`, `VRAMBreakdown`): [vram.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/vram.py)

#### 1. Milestone 1 — Core Foundation (`autoamq-core`)
- **Introspector**: Dense / MoE (DeepSeek MLA, `per_layer_moe` / `per_expert`) / Mamba / Hybrid 자동 판별 및 vLLM Fused Co-Assignment 그룹핑 (`L{i}_qkv`, `L{i}_gate_up`, `L{i}_moe_w13`, `L{i}_moe_w2`): [detector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/detector.py), [introspector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/introspector.py)
- **Constraint Engine**: 4단계 우선순위 파이프라인 (기본 아키텍처 보호 → vLLM Co-Assignment → Prior Knowledge Pruning → 사용자 `lock`/`range`/`skip`/정규식 오버라이드): [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/constraints/engine.py)
- **Precision VRAM Estimator**: Weights + Metadata + MHA/GQA/MLA KV Cache + Mamba SSM State/Conv1d Cache + Activation/Runtime 계산: [estimator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/vram/estimator.py)
- **Recipe Hub**: SHA-256 모델 Fingerprint 검증, `QuantPlan` JSON 저장/로드, 제약 병합: [recipe.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/hub/recipe.py)

#### 2. Milestone 2 — On-the-Fly RTN Proxy & Search Engine (`autoamq-core`)
- **Pure PyTorch On-the-Fly RTN**: INT2/3/4/8(sym/asym, group/per-channel, `minmax`/`mse_grid`), FP8 E4M3, NVFP4(`g16`), MXFP4(`g32`, `e8m0`), 동적 Activation RTN 및 v1.1+ 커널 훅 레지스트리(`register_rtn_kernel`): [rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py)
- **Single Scratch Buffer & Top-K JSD**: 단일 재사용 버퍼 및 Top-K + tail mass 기반 JSD: [scratch.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/scratch.py), [logits.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/logits.py)
- **Block-wise Multi-Candidate Streaming Evaluator**: `SafetensorsBlockLoader` + 후보 간 블록 스펙 배치 병합 평가: [evaluator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/evaluator.py)
- **Search Engine & CLI**: 민감도 분석([sensitivity.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/sensitivity.py)), Thin-Plate Spline RBF / MLP Predictor([predictor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/predictor.py)), Constraint-Aware NSGA-II([nsga2.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/nsga2.py)), 통합 탐색/재최적화 엔진([engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py)), `autoamq` CLI([cli.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/cli.py))

#### 3. Milestone 3 — vLLM `compressed-tensors` Exporter (`autoamq-exporters`)
- **Base Interface & Registry**: [base.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/base.py)
- **vLLM Compatibility Validator & `config.json` Builder**: [validator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/validator.py), [config_builder.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/config_builder.py)
- **Track A (Streaming On-the-Fly RTN Packer)** & **Track B (`llm-compressor` YAML/Python Generator)**: [packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py), [llm_compressor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/llm_compressor.py), [exporter.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/exporter.py)

#### 4. Milestone 4 — Sample Recipes & AutoAMQ Studio (`recipes/` & `autoamq-studio`)
- **샘플 `QuantPlan` 레시피 (Dense / MoE / Hybrid)**:
  - [llama3-8b-vllm-mixed.amq.json](file:///home/woo/project/AutoAMQ/recipes/llama3-8b-vllm-mixed.amq.json)
  - [qwen3-30b-a3b-vllm-mixed.amq.json](file:///home/woo/project/AutoAMQ/recipes/qwen3-30b-a3b-vllm-mixed.amq.json)
  - [nemotron-h-8b-hybrid.amq.json](file:///home/woo/project/AutoAMQ/recipes/nemotron-h-8b-hybrid.amq.json)
- **FastAPI + WebSocket 서버**: [app.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/app.py), [routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py), [jobs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/jobs.py), [schemas.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/schemas.py)
- **React + TypeScript + Vite Studio Web UI** (Static Zero-GPU 모드 & Live GPU 모드 겸용):
  - 클라이언트 엔진: [rbfPredictor.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/rbfPredictor.ts), [vramEstimator.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/vramEstimator.ts), [compressedTensorsExport.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/compressedTensorsExport.ts), [apiClient.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/apiClient.ts)
  - UI 컴포넌트: [App.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/App.tsx) 및 `src/components/` (`TopBar`, `MatrixHeatmap`, `ExpandableBlockGraph`, `ParetoExplorer`, `VRAMBreakdownBar`, `LayerInspector`, `ExportDrawer`)

---

### 현재 환경 검증 결과
현재 샌드박스에는 순수 Python 3.12 표준 라이브러리만 설치되어 있어(`torch`, `pydantic`, `pytest`, `node` 미설치), 아래 정적/무결성 검증을 실행해 모두 통과를 확인했습니다.
- `python3 -m compileall -q /home/woo/project/AutoAMQ/packages` → 종료 코드 `0`
- 전체 55개 Python 파일 AST 임포트/심볼 정합성 감사 → **에러 0건**
- `recipes/*.amq.json` 및 `web/src/data/*.amq.json` 스키마·RBF 차원/평가 감사 → **에러 0건**
- `routes.py` ↔ `apiClient.ts` API 엔드포인트 매칭 및 TypeScript 상대 임포트 감사 → **에러 0건**
- `python3 packages/autoamq-core/src/autoamq_core/cli.py --help` → 5개 서브커맨드(`introspect`, `vram`, `search`, `export`, `studio`) 정상 출력

---

### 실제 GPU 개발 환경에서 실행 방법
> 참고: `pytest` 및 `npm run build`는 현재 샌드박스에 의존성 패키지가 없어 실행하지 못했으므로, 개발 환경에서 아래 순서로 설치 및 테스트를 실행해 주세요.

```bash
# 1. Python 워크스페이스 설치 (uv 또는 pip)
uv sync --all-packages --extra dev
# 또는:
# pip install -e packages/autoamq-core -e packages/autoamq-exporters -e "packages/autoamq-studio[dev]"

# 2. M1~M4 전체 단위 테스트 실행
pytest

# 3. Studio 웹 프론트엔드 빌드 및 서버 실행
cd packages/autoamq-studio/web && npm install && npm run build && cd ../../..
autoamq studio --host 0.0.0.0 --port 8000
```

---

## [Step 84] User
*2026-12-17T15:02:12Z*

지금 MLP 같은 경우에 hidden size, intermediate size, 레이어 개수나 total parameter 개수 이런 것들도 다 정해 놓는데, 이런 것도 사실 모델에서 알아서 찾게끔 정의해 놔야 돼. 이렇게 일일이 정리해 놓으면 안 돼.

---

## [Step 183] Assistant
*2026-12-17T15:09:01Z*

지적해 주신 대로 `config.json`에 `hidden_size`, `intermediate_size`, `num_hidden_layers`, `total_params` 등을 수동으로 정의하거나 템플릿으로 조립하던 방식을 제거하고, **실제 모델(`nn.Module` / meta-tensor 그래프 / `.safetensors` 헤더 / 텐서 shape)에서 모든 차원과 파라미터 수를 자동 추론**하도록 리팩토링했습니다.

---

### 주요 변경 사항

1. **IR 파라미터 수 자동 계산 ([plan.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/plan.py))**
   - `QuantTarget`: `param_count` 생략 시 `shape`의 곱(`math.prod(shape)`)으로 자동 계산.
   - `ModelMetadata`: `non_target_params`(Norm, Bias 등 비양자화 파라미터) 필드 추가 및 `total_params == 0`일 때 `targets` 합계 + `non_target_params`로 자동 산출.

2. **텐서 Shape 기반 모델 구조 자동 추론 ([structure.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/structure.py))**
   - `infer_model_structure(targets, config=None)` → `ModelStructureInfo` 구현(순수 Python 표준 라이브러리 기반):
     - `num_layers`: `targets` 내 고유 `layer_idx` 개수로 산출.
     - `hidden_size` / `vocab_size`: Embedding·`lm_head`·`o_proj`·`down_proj`·`qkv_proj`·`in_proj` 등 실제 가중치 shape 투표로 자동 추론.
     - `intermediate_sizes` / `moe_intermediate_sizes`: **레이어별(`layer_idx`)**로 `down_proj`/`gate_proj`/`up_proj`/`gate_up_proj` 및 `FusedExpert` shape에서 직접 추출하여 레이어마다 크기가 다른 이질적(heterogeneous) MLP 구조도 자동 지원.
     - `attention_layer_kv_dims`: 레이어별로 MLA(`kv_a_proj_with_mqa.shape[0]`), GQA/MHA(`k_proj + v_proj`), Fused `qkv_proj`(`qkv.shape[0] - o_proj.shape[1]`)에서 정확한 토큰당 KV 차원 자동 계산.
     - `ssm_layer_dims`: Mamba1(`out_proj`, `conv1d`, `A_log` 2D shape) 및 Mamba2(`conv1d` 채널 오프셋)에서 `(d_inner, d_state, d_conv)` 자동 추출.

3. **모델 주도형 `ModelGraphIntrospector` ([introspector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/introspector.py), [detector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/detector.py))**
   - 수동 config 기반 합성 함수(`introspect_from_config` 및 `_build_*_targets`) 제거.
   - `introspect_from_module`: `config=None`이어도 동작하며, HuggingFace GPT-2 스타일 `Conv1D` 2D 가중치 및 `id(param)` 중복 제거 기반 실제 `total_params` / `non_target_params` 계산.
   - `introspect_from_state_shapes` & `introspect_from_safetensors`: 가중치 로드나 `torch` 없이도 `.safetensors` 바이너리 헤더(`struct.unpack` + JSON 메타데이터)만 읽어 전체 구조와 파라미터 수를 즉시 파싱.
   - `introspect_pretrained`: 로컬 `.safetensors` 헤더 직접 파싱 또는 `accelerate.init_empty_weights()` / `torch.device("meta")` 기반 실모델 그래프로만 분석.

4. **Shape 기반 VRAM 계산기 통일 ([estimator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/vram/estimator.py), [vramEstimator.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/vramEstimator.ts), [quantPlan.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/types/quantPlan.ts))**
   - Python `VRAMEstimator`와 TypeScript `estimateVRAM` 모두 `4096`/`32`/`16` 같은 하드코딩 폴백을 제거하고 `targets` 텐서 shape에서 추론된 레이어별 KV/SSM 차원 및 `non_target_params`를 직접 합산하도록 통일.

5. **Studio 서버·UI 연동 수정 및 테스트 갱신**
   - [schemas.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/schemas.py), [routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py), [apiClient.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/apiClient.ts), [TopBar.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/components/TopBar.tsx), [App.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/App.tsx): `/api/introspect` 요청을 `config_snapshot` 수동 입력 대신 `repo_id`(HF 모델/로컬 체크포인트) 또는 `tensor_shapes` 기반으로 전환하고, `routes.py` 내 `_estimate_vram`, `_default_constraints_for`, `RBFSurrogatePredictor.from_ir`, `pack_checkpoint` 호출 불일치도 함께 수정했습니다.
   - M1/M2/M4 테스트([conftest.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/conftest.py), [test_m1_ir.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_ir.py), [test_m1_introspect.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_introspect.py), [test_m1_constraints.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_constraints.py), [test_m1_vram.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_vram.py), [test_m1_hub.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_hub.py), [test_m2_search.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m2_search.py), [test_m4_server.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/tests/test_m4_server.py))를 `config=None` 실모듈/텐서 shape/바이너리 `.safetensors` 헤더 테스트로 업데이트했습니다.

---

### 검증 결과
- `python3 -m compileall -q /home/woo/project/AutoAMQ/packages` → 종료 코드 `0`
- 56개 Python 파일 cross-package AST 임포트/심볼 정합성, `recipes/*.amq.json` 및 `web/src/data/*.amq.json` 무결성, `routes.py` ↔ `apiClient.ts` 라우트 및 TypeScript 상대 임포트 감사 → **에러 0건**
- 순수 Python 3.12 라이브 구조 추론 테스트(`verify_structure.py`): 이질적 레이어별 MLP(`{0: 96, 1: 160}`), MLA(`kv_a_proj_with_mqa`), Mamba1, `.safetensors` 바이너리 헤더 파싱 및 3개 샘플 레시피(`llama3-8b`, `qwen3-30b-a3b`, `nemotron-h-8b`)에 대해 `config={}` 상태에서 정확한 `num_layers`, `hidden_size`, `vocab_size`, `intermediate_sizes`, `num_experts` 추론 통과 (`ALL_SHAPE_INFERENCE_CHECKS_PASSED`)

> 참고: `pytest` 및 `npm run build`는 현재 샌드박스에 `torch`/`pydantic`/`pytest`/`node`가 없어 실행하지 못했으며, GPU 개발 환경에서 `pytest`로 전체 테스트를 실행해 최종 확인하실 수 있습니다.

---

## [Step 184] User
*2026-12-17T15:15:14Z*

반영 후 수정

# AutoAMQ v1.0 명세 대비 코드 검토

2026-12-18 · 기준 문서 `docs/autoamq_spec.md` §3–7 · 대상 `/home/woo/project/AutoAMQ`

**판정은 v1.0 배포 보류다.** 소형 모델의 탐색 흐름과 정적 UI 빌드는 동작한다. 그러나 Mamba 품질 평가, VRAM 예산 판정, 원본 모델 대조, 편집 내용 저장에서 오류 메시지 없이 잘못된 결과가 나올 수 있다. 처음 고칠 곳은 이 네 경로다.

## 1. 실행 결과

원본이 검토 중 갱신되어 다시 복사하고 비교했다. 소스는 수정하지 않았다. 아래 경로는 각 패키지의 `src/autoamq_core`, `src/autoamq_exporters/compressed_tensors`, `src/autoamq_studio/server`, `web/src` 기준이다. 행 번호는 검토 시점 기준이다.

| 검증 | 결과 | 해석 |
|---|---|---|
| 루트 `uv build --wheel`, `uv pip install --no-deps -e .` | 모두 실패 | Hatchling이 배포 파일을 찾지 못함. 하위 패키지 3개 개별 설치는 성공 |
| 루트 `pytest` | 수집 단계 중단 | `test_m1_introspect.py:18`의 `tests.conftest` import 실패 |
| `PYTHONPATH=packages/autoamq-core pytest -o addopts="" -q` | 89 통과, 3 실패 | 없는 경로에서 기대한 RuntimeError 대신 OSError 발생. 나머지 두 건은 테스트 모델의 `torch.silu` 호출 오류 |
| `npm install` 후 `npm run build` | 성공 | TypeScript와 Vite 빌드 확인. 브라우저 조작과 60fps 측정은 미실시 |
| 로컬 2층 Llama, Qwen3-MoE, Mamba | 세 모델 모두 탐색을 끝내고 JSON 생성 | 각각 Pareto 해 5개, 4개, 1개. 무작위 초기화 모델의 흐름만 확인 |
| FastAPI TestClient | 구조 분석, VRAM, 설정 미리보기 성공 | 탐색 시작, 재최적화, Exact 검증 실패 |
| W4 + FP8 + BF16 혼합 Track A | 파일 생성 및 설정 스키마 파싱 성공 | Transformers 재로딩 시 아래 버전에서 `mixed-precision` compressor 등록 오류 |
| 별도 결함 재현 테스트 | 12건 모두 예상한 지점에서 실패 | 문제를 골라 작성한 검증이다. 기존 테스트 92건과 합산하지 않는다 |

WSL Ubuntu 24.04, Python 3.12.3, PyTorch 2.8.0+cpu, Transformers 4.57.6, compressed-tensors 0.12.2, FastAPI 0.168.1, pytest 9.2.0, Node 24.19.0, Vite 5.4.21에서 확인했다. 재로딩에는 Accelerate 1.16.0을 추가했다. 실제 vLLM GPU 생성, 30B 이상 메모리 피크, 학습된 모델의 품질, llm-compressor 실행은 미검증이다. Transformers 로더 오류만으로 vLLM도 실패한다고 결론 내릴 수 없다.

## 2. 배포 전에 고칠 문제

### P0 · Mamba에서 평가용 가중치가 계산 도중 바뀐다

**재현** · `proxy/evaluator.py:177–234`, `proxy/scratch.py:45–74`, `proxy/rtn.py:367–373`  
FP32 소형 Mamba에 전부 BF16을 할당하고 같은 입력 4개를 평가했다. 기본 버퍼에서는 Top-K JSD가 **0.29174019**, 호출마다 독립 텐서를 준 대조군에서는 **0.00000267**이었다. Linear만 W4로 두면 각각 0.290623과 0.006738이었다. 단일 버퍼에서 보호할 상태 변수를 훅 대상에서 빼도 BF16 JSD가 0.00000127까지 내려갔다.

부모 모듈의 상태 파라미터를 공유 버퍼의 뷰로 바꾸고 자식 Linear가 같은 공간을 덮어쓴다. 부모의 후처리 훅은 이미 계산을 마친 뒤 실행된다. 특히 FP32 모델에서 보호 대상까지 BF16으로 캐스팅하는 경로에서 발생했다.

**수정과 완료 기준** · skip은 훅에서 제외한다. 단일 버퍼는 수명이 겹치지 않는 leaf 연산에 사용하고 부모가 사용 중인 텐서는 분리한다. 독립 버퍼와 공유 버퍼의 JSD가 일치하고, 예외 발생 후에도 원래 파라미터와 dtype이 유지돼야 한다.

### P0 · 잘못된 체크포인트도 성공으로 내보낸다

**재현** · `packer.py:401–469, 471–509`, `hub/recipe.py:34–38`, `ir/plan.py:145–154`  
Llama 레시피에 `foo.weight` 하나만 있는 소스를 전달했다. 검증 이슈는 빈 목록이었고 출력 가중치는 그대로 하나였다. 설정에는 W4와 FP8 그룹이 기록됐다. 없는 solution ID도 첫 번째 해로 바뀐다. 번들 레시피 3개는 각각 자기 메타데이터를 넣은 `verify_fingerprint(plan, plan.model)`조차 통과하지 못했다.

**코드상 원본 손실 위험** · 입력과 출력이 같은 디렉터리여도 단일 샤드와 config를 교체할 수 있다. 기존 출력 디렉터리에 다른 샤드나 인덱스가 남는 경우도 처리하지 않는다. 원본 덮어쓰기는 실행하지 않았다.

**수정과 완료 기준** · 출력 전에 소스 헤더의 이름·shape·타깃 수를 검사하고 누락 목록을 반환한다. tied weight와 fused/unfused MoE 변환이 의도된 경우 명시적으로 대응시킨다. 번들 fingerprint는 정규화 규칙 확정 후 다시 생성한다. 잘못된 ID, 동일한 입력·출력, 기존 체크포인트와 충돌하는 경로는 쓰기 전에 거부한다. 별도 임시 디렉터리에서 검증까지 마친 뒤 결과를 확정한다.

### P0 · 예산을 충족한 후보가 없어도 활성 해가 저장된다

**재현** · `search/engine.py:434–444, 529–552`, `vram/estimator.py:140–152`  
Llama에 `--budget-gb 0.1`을 전달했다. 기본 활용률 0.9로 실효 예산은 0.09 GiB인데 **0.800493 GiB인 p_00**을 활성화하고 성공 종료했다. NSGA-II가 위반량이 작은 후보를 탐색 중 유지하는 것은 합리적이다. 최종 해를 고를 때도 이를 그대로 허용한다는 점이 문제다.

**수정과 완료 기준** · 최종 결과에서 실효 예산을 다시 검사한다. 충족 후보가 없으면 최소 필요량과 초과량을 보여 주고 자동 export를 차단한다. 대표 해를 마지막으로 실측한 뒤에는 목적함수와 순위를 다시 계산한다. 현재는 최종 실측 캐시만 바꾸고 이전 순위를 재사용한다.

### P0 · Studio Live의 탐색과 검증 경로가 끊겨 있다

**재현** · `routes.py:93–100, 355–432, 474–530`, `jobs.py:133–140`, `search/engine.py:139–149, 225–233`  
`/api/search/start`와 `/api/search/reoptimize`는 동기 핸들러가 실행되는 스레드에서 `asyncio.get_running_loop()`를 호출해 `no running event loop`가 발생한다. `/api/verify/exact`는 존재하지 않는 `evaluator.evaluate`를 호출하며 HTTP 200 본문에 `status=failed`가 담긴다.

이벤트 루프만 고쳐도 작업자는 계속 실패한다. 인자 필터가 `model_path`, `config`, `progress_callback` 등을 조용히 버린다. 실제 search에 필요한 `model`, `model_meta`, `calib_inputs`, `catalog`는 전달되지 않는다.

**수정과 완료 기준** · 비동기 라우트에서 작업을 예약하고 모델 로딩과 추론만 작업 스레드에 맡긴다. CLI와 서버가 같은 모델·입력 준비 함수를 쓰고 코어 메서드를 직접 호출하도록 한다. 검증은 `extract_reference`와 `evaluate_single`에 연결한다. POST 성공에 이어 WS 세대 이벤트, 완료된 plan, lock 유지, 유한한 exact JSD까지 테스트한다.

### P0 · Studio에서 변경한 비트가 다운로드한 레시피에서 사라진다

**코드 확인** · `App.tsx:203–227, 502–509`, `components/ExportDrawer.tsx:50–79`, `components/LayerInspector.tsx:104–109`  
포맷 편집은 별도 `assignments` 상태만 바꾼다. 설정 미리보기는 이 값을 쓰지만 다운로드는 기존 plan과 활성 ID만 저장한다. 서로 다른 포맷의 여러 그룹을 잠글 때도 첫 그룹의 포맷을 전체에 고정한다.

**수정과 완료 기준** · 편집본을 새 해로 저장하고 활성화한다. 이전 해의 실측 JSD/PPL은 제거하고 추정치를 다시 계산한다. 다중 Lock은 그룹별 현재 값을 보존한다. 편집 → 다운로드 → 다시 열기 → CLI export의 배정과 미리보기가 일치해야 한다.

## 3. 탐색과 실제 출력의 차이

| 항목 | 검증 결과 | 권장 변경 |
|---|---|---|
| 후보 선택 | `--specs w4a16_int_g128`만 주면 보호된 lm_head에 대해 `Unknown QuantSpec 'bf16'` 발생 | `constraints/engine.py:73–82`에서 보호용 정밀도와 탐색 후보를 구분하고 IR·평가기에 모두 일관되게 전달 |
| 보정 입력 | `cli.py:102–125`에서 무작위 토큰 4배치, 길이 최대 128로 고정. 토크나이저·실제 데이터 선택 기능과 PPL 계산이 없음 | 기본 입력을 실제 텍스트 샘플로 구성하고 합성 모드를 명시적 옵션으로 분리. 데이터, seed, 길이, revision을 기록 |
| 블록 스트리밍 | `proxy/evaluator.py:306`에 함수가 있으나 `search/engine.py:385–400`, `search/sensitivity.py:122`는 후보마다 `evaluate_single` 사용 | 큰 모델에서 실제로 활성화되는 경로를 연결. 세대별 블록 로드 횟수와 최대 메모리를 측정. GPU의 `device_map="auto"` 경로에서 Accelerate 설치도 보장 |
| 3D MoE FP8 | 입력 [4,128,256]의 scale이 코어 [4,1], packer [4,128,1]로 달랐음 | `proxy/rtn.py:262–267`과 `packer.py:259–272`에서 expert별 출력 채널 축을 통일 |
| 클리핑 | W4 `mse_grid`와 `minmax`의 패킹 결과가 동일. 난수 행렬에서 MSE 프록시와 복원값의 최대 절대차 약 0.899 | `packer.py:195–315`에서 코어의 양자화 파라미터 계산을 공유. 비대칭 W3의 전부 1인 그룹도 저장 scale이 0이 되지 않게 검증 |
| 저비트 저장 형식 | [128,256] 입력의 W3 packed shape은 자체 [128,24], 공식 0.12.2 [128,26]. W2 zero point는 자체 [128,1], 공식 [8,4] | 공식 packer에 위임하거나 규격별 교차 검증. 자체 pack → 자체 unpack 성공만으로 호환성을 판정하지 않기 |
| Track B | `cli.py:173–183`에서 config JSON 한 개만 생성. 존재하지 않는 메서드를 `hasattr`로 검사 | 이미 YAML과 Python을 쓰는 `exporter.py:56–94`의 `pack_checkpoint(track="track_b")` 호출로 통합 |
| 묶인 가중치 | 공유 임베딩 Llama의 전부 16비트 추정값은 18.8756 bpw. Mamba는 모듈 경로 19.4330, 파일 경로 16.0 | `introspect/introspector.py:184–203`에서는 전체 수만 중복 제거. `vram/estimator.py:42–88`에서도 공유 저장 공간을 한 번만 합산 |

**호환성 판정** · W4와 W8 대칭 예제는 공식 0.12.2 역패킹 후 프록시와의 최대 절대차가 각각 약 0.0025, 0.0022였다. 혼합 설정 파싱과 실제 로딩은 따로 테스트해야 한다. 이 검토에서 사용한 Transformers + compressed-tensors 조합은 혼합 체크포인트 재로딩에 실패했다. vLLM 버전, compressed-tensors 버전, GPU, 모델 revision을 고정한 생성 테스트가 명세 §7 M3의 완료 조건이다. 사용자가 고른 연구 후보는 유지하고, 내보내기 화면에서 검증된 조합과 미확인 조합을 구분하는 편이 좋다.

## 4. 오버엔지니어링과 설계 판단

**유지할 구조** · 코어·익스포터·Studio의 패키지 분리, QuantPlan, fused 그룹 단위의 결정 변수, NSGA-II와 RBF는 명세의 핵심 기능과 연결된다. 정적 모드에는 브라우저 계산도 필요하다.

**우선 줄일 코드**

1. `_call_with_supported_kwargs`와 메서드 존재 여부 추측을 제거한다. 고정된 내부 API를 직접 호출하면 필수 인자 누락을 테스트에서 바로 찾을 수 있다.
2. 프록시와 패커가 RTN 수식을 각각 구현하는 구조를 없앤다. 수치 결정은 코어가 맡고, 저장 형식과 shard 처리는 익스포터가 맡도록 한다.
3. Python과 TypeScript의 계산은 같은 입력·기대값을 담은 테스트로 묶는다. Python은 activation 계산에 `max(hidden, intermediate // 4)`를 쓰지만 웹은 hidden만 쓴다. config의 mixed 판정 기준도 Python은 그룹 수, 웹은 서로 다른 format 수다. 번들 JSON은 한 곳에서 관리하고 빌드할 때 포함한다.
4. MLP 추가 최적화, 새 백엔드, UI 가상화 확대는 실제 병목 측정 뒤에 진행한다. 특히 `search/predictor.py:71–97`의 RBF 행렬 크기는 표본 수와 변수 수의 합에 따라 커진다. per-expert 모드는 고정 변수를 제외하고 메모리 상한부터 측정한다.

## 5. 명세와 검증에 더할 내용

- **설치와 CI** · 루트 `pyproject.toml:48–49`의 빈 패키지 목록을 정리한다. 루트를 workspace 전용으로 설정하거나 실제 배포할 파일을 지정한다. 테스트 공용 코드는 import 가능한 모듈로 이동한다. `test_m2_search.py:50,169,187`에서 `torch.nn.functional.silu`로 대체한 진단 실행에서는 188행의 32/64 차원 불일치도 드러났다.
- **IR 계약** · 명세 §3.3 JSON의 catalog 값에는 필수 `id`가 없다. 키에서 유도하거나 예시를 수정하고 실행 가능한 전체 샘플을 둔다. 부분 override를 VRAM 계산은 교체로, export는 병합으로 해석하는 차이도 없앤다. 잘못된 ID, 상충하는 lock/range, 잘못된 RBF 차원은 로드 시 검증한다.
- **VRAM 오차 기준** · 저장용 padding과 행별 그룹 수를 포함한다. `ir/specs.py:112–120`은 전체 원소 수를 한 번만 올림한다. 128열 그룹에 [2,129]이면 실제 4개를 3개로 센다. 실측 VRAM과의 허용 오차, 컨텍스트·배치·KV dtype·활용률을 레시피에 함께 기록한다.
- **Live 운영 범위** · `README.md:73`은 전체 인터페이스 바인딩을 예시로 든다. 서버는 요청의 경로로 파일을 쓰며 `app.py:40–46`은 모든 origin을 허용한다. 기본 예시는 localhost와 SSH 포워딩으로 두고 허용 origin, 출력 루트와 덮어쓰기 정책을 명시한다.
- **지원 범위** · 명세 §5.2의 설정 파일 생성과 실제 모델 패킹을 구분한다. 정적 모드에서는 모델 가중치가 필요한 작업을 표시한다. Live는 무게 파일을 로드할 수 있는 경로가 필요하다. CLI의 HF ID 안내와 로컬 디렉터리만 읽는 Track A 구현도 일치시킨다.

## 6. 재현 방법과 수정 순서

설치된 세 패키지와 pytest, httpx가 있는 환경에서 첨부 파일을 저장소 바깥에 놓고 실행한다. 검토용 테스트는 CPU에서만 실행하며 자체 생성한 소형 모델과 pytest 임시 디렉터리를 사용한다. 공식 패킹 비교는 compressed-tensors 0.12.2 기준이다. Live 테스트는 API 시작과 검증 응답을 확인하며 완료까지의 WS 검증은 별도로 필요하다.

```bash
cd /home/woo/project/AutoAMQ
PYTHONPATH=packages/autoamq-core pytest -o addopts="" -q
pytest -q /path/to/test_autoamq_review.py --tb=short
```

1. 테스트 수집과 패키지 빌드를 복구하고, 모델 대조·원본 보호·예산 초과 차단·레시피 저장을 먼저 고친다.
2. Mamba 버퍼와 MoE 채널 축을 수정하고 RTN을 통합한다. 동일 입력으로 프록시와 공식 복원 결과를 비교한다.
3. 실제 보정 데이터와 스트리밍을 연결한다. 혼합 체크포인트로 vLLM에서 짧은 문장을 생성하고 VRAM을 기록한다.
4. Live 작업을 코어에 직접 연결하고 편집·재최적화·검증·저장·재로딩의 전체 흐름을 자동화한다.

---

## [Step 234] Assistant
*2026-12-17T15:18:30Z*

Phase A (루트 패키지 빌드 설정 및 공유 IR 계약 보강)를 완료하고, 리뷰에서 지적된 모든 P0 결함과 탐색/익스포트/스튜디오 정합성 이슈를 해결하기 위해 3명의 전담 엔지니어를 병렬로 실행했습니다:

- **Core Engine Fix Engineer**: Mamba 스크래치 버퍼 손상(P0), 예산 초과 활성 해 차단 및 실측 후 재순위(P0), 단일 후보 선택 시 보호 스펙 누락 수정, 3D MoE FP8 스케일 축·FP16 언더플로우, 묶인 가중치 중복 계산 제거, 공용 런타임/실제 보정 입력·블록 스트리밍 연동 및 테스트 수정
- **Exporters Fix Engineer**: 소스 체크포인트 매니페스트/shape 사전 검증 및 원자적 스테이징·덮어쓰기 차단(P0), 코어 RTN 파라미터 통합 및 `compressed-tensors` 패킹 연동
- **Studio & Recipes Fix Engineer**: 번들 레시피 SHA-256 fingerprint 재계산(P0), Live async 라우트·직접 코어 API 호출·Exact 검증 복구(P0), UI 편집본 저장·다중 Lock 보존(P0), Python↔TS 수식 일치화 및 CORS/출력 경로 보안 적용

모든 엔지니어 작업이 완료되면 교차 패키지 감사와 검증을 실행하겠습니다.

---

## [Step 238] Assistant
*2026-12-17T15:22:43Z*

**Studio & Recipes Fix Engineer**가 번들 레시피 fingerprint 재계산, Live async 라우트·Exact 검증 복구, UI 편집본 저장 및 다중 Lock 보존, Python↔TS 수식 일치화 수정을 완료했습니다.

Core Engine Fix Engineer 및 Exporters Fix Engineer 완료를 기다리고 있습니다.

---

## [Step 242] Assistant
*2026-12-17T15:23:57Z*

**Exporters Fix Engineer**가 소스 체크포인트 매니페스트/shape 사전 검증, 원자적 임시 디렉터리 스테이징 및 덮어쓰기 차단, 코어 RTN 파라미터 통합, `compressed-tensors` 패킹 위임 및 회귀 테스트 추가를 완료했습니다.

**Core Engine Fix Engineer** 완료를 기다리고 있습니다.

---

## [Step 251] Assistant
*2026-12-17T15:25:10Z*

코드 검토 문서에서 지적된 **모든 P0 결함, 탐색·익스포트 정합성 문제, 패키징/테스트 오류, 보안 및 Python↔TS 수식 불일치**를 반영하여 수정했습니다.

---

### 1. P0 치명적 결함 수정 내역

1. **Mamba 평가 시 공유 스크래치 버퍼 손상 및 보호 대상 dtype 캐스팅 방지**
   - [evaluator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/evaluator.py): `_HookManager`와 `evaluate_single` / `evaluate_candidates_streaming`에 `skipped_targets`를 전달해 `skip` 및 `spec.is_unquantized` 대상은 훅을 아예 걸지 않도록 수정했습니다(FP32 보호 변수 BF16 강제 캐스팅 제거).
   - `SingleScratchBuffer`(`out=scratch`)는 자식 모듈이 없는 **leaf 모듈(`not any(mod.children())`)이면서 단일 파라미터**인 경우에만 사용하고, Mamba `mixer` 등 부모 모듈의 상태 파라미터(`A_log`, `D`)에는 항상 독립 버퍼(`out=None`)를 사용하도록 분리했습니다. `finally` 블록의 `cleanup()`으로 forward 예외 발생 시에도 원본 파라미터와 dtype이 복원됩니다.

2. **잘못된 체크포인트 내보내기 차단, 원자적 스테이징 및 Fingerprint 복구**
   - [plan.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/plan.py), [config_builder.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/config_builder.py), [validator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/validator.py): 존재하지 않는 `solution_id` 전달 시 첫 번째 해로 대체하지 않고 `KeyError`를 발생시키며, `pareto_frontier`가 있는데 `active_solution_id is None`이면 export를 거부(`ValueError`)합니다.
   - [packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py): 쓰기 시작 전 소스 safetensors 헤더의 모든 텐서 이름과 shape(`target.shape` 및 tied `lm_head` 처리)를 사전 검증하고, 동일 입출력 경로(`src_dir == dst_dir`) 및 기존 체크포인트 충돌(`overwrite=False` 시 `FileExistsError`)을 차단하며, `tempfile.TemporaryDirectory`에서 패킹·검증 완료 후 원자적으로 반영합니다.
   - [recipe.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/hub/recipe.py), `recipes/*.amq.json`, `packages/autoamq-studio/web/src/data/*.amq.json`: 번들 레시피 3종의 `model.fingerprint`를 `compute_model_fingerprint` 표준 SHA-256으로 재계산하고 `web/src/data/*.amq.json`과 바이트 단위로 동기화했습니다.

3. **VRAM 예산 초과 시 활성 해 저장 차단 및 실측 후 재순위**
   - [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py): 마지막 대표 해 실측 이후 `predictor.fit` → `_eval_batch` → `nsga2.select_next_generation`으로 순위와 목적함수를 재계산합니다. `serving.vram_budget_gb`가 설정된 경우 실효 예산(`vram_budget_gb * gpu_memory_utilization`) 이하인 해만 후보로 선택하며, 충족 해가 없으면 `active_solution_id = None`으로 두고 `provenance.notes` 및 종료 이벤트에 최소 필요 VRAM과 초과량을 기록합니다.

4. **Studio Live 탐색·재최적화·Exact 검증 경로 복구**
   - [routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py), [schemas.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/schemas.py), [jobs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/jobs.py): `_call_with_supported_kwargs`를 제거하고, `/api/search/start`와 `/api/search/reoptimize`를 `async def`로 전환해 `asyncio.get_running_loop()`가 정상 동작하도록 고쳤습니다.
   - 공용 [runtime.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/runtime.py)를 통해 모델과 보정 입력을 준비한 뒤 `AMQSearchEngine.search` / `reoptimize_unlocked`를 직접 호출하고, `/api/verify/exact`는 `OnTheFlyProxyEvaluator.extract_reference` + `evaluate_single`로 연결했습니다.

5. **Studio 편집본 레시피 저장 및 다중 Lock 보존**
   - [App.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/App.tsx), [ExportDrawer.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/components/ExportDrawer.tsx): 수동 비트 편집이 있을 때 `exportablePlan`에 `"p_custom"` 해(`active_solution_id = "p_custom"`, 갱신된 `avg_bpw`/`weight_gb`/`total_vram_gb`/`pred_jsd`, 기존 해 `exact_jsd` 초기화)를 반영해 다운로드·패킹·미리보기가 모두 동일한 배정을 사용하도록 수정했습니다.
   - [LayerInspector.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/components/LayerInspector.tsx): 다중 그룹 선택 후 Lock 시 첫 그룹 포맷으로 덮어쓰지 않고 각 그룹의 현재 할당 포맷을 유지해 잠그도록 수정했습니다.

---

### 2. 탐색·익스포트·수식·보안·패키징 보완 내역

- **후보 선택과 보호 스펙 분리** ([engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/constraints/engine.py), [sensitivity.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/sensitivity.py)): `--specs w4a16_int_g128`만 지정해도 보호 대상(`lm_head`, `embed_tokens`, `moe_router`, `conv1d`, `A_log`)용 `bf16`/`fp16`은 `effective_catalog`에 유지해 `Unknown QuantSpec 'bf16'` 오류를 없앴습니다.
- **3D MoE 채널 축 및 FP16 스케일 언더플로우** ([rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py), [packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py)): `per-channel` 리셰이프를 `(-1, orig_shape[-1])`로 통일해 `[4, 128, 256]` MoE의 스케일이 `[4, 128, 1]`로 일치하도록 수정했고, 스케일 최솟값 클램프를 `1e-5`로 올려 FP16 언더플로우를 방지했습니다. 또한 패커가 코어 `quantize_weight_with_params`를 직접 재사용하고 `compressed_tensors`가 설치된 경우 공식 `pack_to_int32`에 위임하도록 통일했습니다.
- **묶인 가중치 & 행별 그룹 수 계산 & Python↔TS 수식 일치** ([introspector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/introspector.py), [specs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/specs.py), [estimator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/vram/estimator.py), [vramEstimator.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/vramEstimator.ts), [compressedTensorsExport.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/lib/compressedTensorsExport.ts)): `tied_to` 태깅으로 공유 임베딩 중복 합산을 제거하고, `cols` 기반 행별 그룹 수(`num_rows * ceil(cols / group_size)`), 활성화 버퍼(`max(hidden, max_inter // 4)`), `mixed-precision` 판정 기준(`config_groups > 1`)을 Python과 TypeScript에 동일하게 적용했습니다.
- **보정 입력·블록 스트리밍·CLI·패키징·보안** ([cli.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/cli.py), [app.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/app.py), [pyproject.toml](file:///home/woo/project/AutoAMQ/pyproject.toml), [__init__.py](file:///home/woo/project/AutoAMQ/src/autoamq/__init__.py), [README.md](file:///home/woo/project/AutoAMQ/README.md)):
  - 실제 텍스트 보정 입력(`build_calibration_inputs`, 합성 입력은 `--synthetic-calib` 분리), `accelerate` 유무 안전 로딩, `AMQSearchEngine` `streaming_blocks` 연동, CLI Track B `pack_checkpoint(track="track_b")` 통합.
  - 루트 `src/autoamq` 패키지 추가(`uv build --wheel` / `uv pip install --no-deps -e .` 대응), `app.py` 기본 localhost CORS 제한(`AUTOAMQ_CORS_ORIGINS`), `AUTOAMQ_EXPORT_ROOT` 경로 제한, `README.md` `127.0.0.1` 기본 안내 반영.
- **테스트 수정 및 회귀 테스트 추가** ([test_m1_introspect.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_introspect.py), [test_m1_constraints.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_constraints.py), [test_m1_vram.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m1_vram.py), [test_m2_rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m2_rtn.py), [test_m2_streaming.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m2_streaming.py), [test_m2_search.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m2_search.py), [test_m3_packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/tests/test_m3_packer.py), [test_m4_server.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/tests/test_m4_server.py)): `tests.conftest` 임포트 오류, `torch.silu` 및 `_TinyMambaLLM` 차원 오류를 수정하고 각 결함에 대한 회귀 테스트를 추가했습니다.

---

### 3. 검증 결과 및 개발 환경 실행 안내
현재 샌드박스에는 순수 Python 3.12 표준 라이브러리만 설치되어 있어 정적·구조 검증을 실행했고 모두 통과했습니다:
- `python3 -m compileall -q /home/woo/project/AutoAMQ/src /home/woo/project/AutoAMQ/packages` → 종료 코드 `0`
- 전체 58개 Python 파일 AST 임포트/심볼 감사, 3개 번들 레시피의 표준 SHA-256 fingerprint·`web/src/data/` 동기화·RBF 차원 감사, `routes.py` ↔ `apiClient.ts` 라우트 및 TypeScript 상대 임포트 감사, 금지 패턴(`_call_with_supported_kwargs`, `tests.conftest`, `torch.silu(`) 검사 → **모두 에러 0건**
- `verify_structure.py` 및 `cli.py --help` → 정상 통과 (`ALL_SHAPE_INFERENCE_CHECKS_PASSED`)

`pytest` 전체 회귀 테스트, `uv build --wheel`, `npm run build`, `compressed-tensors` 재로딩 및 실제 vLLM GPU 추론 검증은 의존성이 설치된 개발/GPU 환경에서 아래 명령으로 확인해 주세요:

```bash
cd /home/woo/project/AutoAMQ
uv sync --all-packages --extra dev
pytest -q
cd packages/autoamq-studio/web && npm install && npm run build
```

---

## [Step 252] User
*2026-12-17T15:15:33Z*

배포 환경은 설정하지말 것.

---

## [Step 259] Assistant
*2026-12-17T15:25:42Z*

알겠습니다. 별도의 배포·운영 환경(Docker, CI/CD, 서버/클라우드 설정, 가상환경·패키지 설치 등)은 구성하지 않았으며, 직전 리뷰에서 지적된 코드 결함 수정만 반영하고 마쳤습니다.

참고로 코드 수정 과정에서 리뷰 §5 항목에 대응해 들어간 아래 두 부분은 로컬 개발용 최소 안전장치로만 남아 있습니다:
- [app.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/app.py) / [routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py): 기본 localhost CORS 및 선택적 `AUTOAMQ_CORS_ORIGINS` / `AUTOAMQ_EXPORT_ROOT` 환경 변수 지원
- [README.md](file:///home/woo/project/AutoAMQ/README.md): Studio `127.0.0.1` 기본 바인딩 안내 문구

이 환경 변수 처리나 안내 문구까지도 제거하고 순수 로컬 코드만 남기길 원하시면 말씀해 주세요. 바로 정리하겠습니다.

---

## [Step 260] User
*2026-12-17T15:36:56Z*

지금 quantization, dequantization 하는 연산을 Triton으로 하는 게 낫지 않나?

---

## [Step 263] Assistant
*2026-12-17T15:37:02Z*

**결론부터 말씀드리면, 탐색(Proxy) 단계의 On-the-Fly RTN 연산은 Triton으로 구현하는 편이 확실히 낫습니다.** 다만 **Pure PyTorch를 완전히 없애는 게 아니라, 레퍼런스/CPU 폴백으로 두고 CUDA 환경에서 Triton 커널로 가속하는 구조**가 가장 이상적입니다.

---

### 1. 현재 Pure PyTorch ([rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py))의 실제 병목

현재 구현은 GPU에서 **심한 메모리 대역폭(HBM) 병목 + 임시 VRAM 스파이크**가 발생합니다.

1. **HBM 왕복 및 중간 FP32 할당**
   - `to(fp32)` → `abs` → `amax` → `div` → `round` → `clamp` → `mul` → `to(bf16)` → `out.copy_()`까지 레이어당 8~10개 커널이 각각 HBM을 읽고 씁니다.
   - `SingleScratchBuffer`로 최종 출력 버퍼는 1벌만 쓰더라도, 연산 도중 중간 `fp32` 텐서들이 BF16 가중치의 2~4배 크기로 임시 할당됩니다.
2. **FP4 E2M1의 8배 메모리 폭증 ([rtn.py#L62-L68](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py#L62-L68))**
   - `(abs_x.unsqueeze(-1) - grid).abs().argmin(dim=-1)` 방식은 가중치 원소 수 × 8배 크기의 `fp32` 텐서를 만듭니다. 대형 Linear나 3D MoE 텐서에서 VRAM 스파이크와 속도 저하가 매우 큽니다.
3. **`mse_grid` 16-step 루프 ([rtn.py#L142-L153](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py#L142-L153))**
   - Python `for` 루프로 전체 가중치를 HBM에서 16번 반복 읽기/쓰기합니다.
4. **MoE 다수 레이어 런치 오버헤드**
   - Expert 수가 많은 모델에서는 수백~수천 개 모듈에 대해 매 후보 평가마다 Python/CUDA 커널 런치 오버헤드가 누적됩니다.

---

### 2. Triton으로 바꾸면 얻는 이점

On-the-Fly RTN은 전형적인 **Group/Row Reduction + Elementwise Fused** 연산이라 Triton의 최적 케이스입니다.

- **1-Pass SRAM 융합**: group 1개(예: 128원소)를 레지스터/SRAM에 **딱 1번만 로드**해서 `min/max`(또는 16-step `mse_grid`) → 양자화 → 역양자화 → `out` 저장까지 단일 커널로 끝냅니다.
- **중간 VRAM 할당 0**: `fp32` 임시 텐서 없이 진짜 `SingleScratchBuffer` 1벌만으로 동작합니다.
- **FP4 E2M1 분기 스냅**: 8-way 브로드캐스트 `argmin` 대신 레지스터에서 임계값 비교(`0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0`)로 즉시 스냅해 **8배 메모리 스파이크를 완전히 제거**합니다.
- **`torch.compile` 대비 장점**: `torch.compile`은 레이어별 shape이 다양한 모델(이질적 MLP, MoE, Attention)에서 리컴파일/가드 오버헤드가 생기고 `mse_grid` 루프나 FP4 스냅을 수동 Triton만큼 깔끔하게 레지스터 융합하지 못합니다.

---

### 3. 어디까지 Triton화할 것인가 (추천 범위)

| 대상 | Triton 추천 여부 | 이유 |
|---|---|---|
| **Proxy Weight/Activation Fake-Quant** (`rtn.py`) | **강력 추천** | 탐색 중 수백~수천 번 반복 호출됨. 커널 3개(INT sym/asym + `mse_grid`, FP4 E2M1, FP8 E4M3)로 전 포맷 커버 가능 |
| **Pure PyTorch 구현 유지** | **필수 유지** | CPU 테스트, Triton 미설치 환경 폴백, 그리고 Triton 커널의 수치 정합성(`torch.allclose`) 검증용 레퍼런스 |
| **Track A Packer bit-packing** (`packer.py`) | **후순위** | 최종 체크포인트 생성 시 1회만 실행되며, 속도보다 `compressed-tensors` 포맷 호환성이 훨씬 중요 |

---

### 4. 현재 코드에 붙이는 깔끔한 구조

이미 [rtn.py#L25-L36](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py#L25-L36)에 `register_rtn_kernel` 훅이 마련되어 있으므로:
1. `packages/autoamq-core/src/autoamq_core/proxy/triton_rtn.py`를 추가해 3개 fused 커널(`triton_int_rtn`, `triton_fp4_rtn`, `triton_fp8_rtn`)을 구현
2. CUDA 텐서 + `triton` 사용 가능 시 자동 디스패치(또는 `backend="auto" | "triton" | "pytorch"` 옵션 제공), CPU/미지원 조건은 자동으로 기존 PyTorch 경로 폴백
3. 단위 테스트에서 CUDA 환경일 때 **Triton 출력 vs Pure PyTorch 출력 오차 검증** 추가

원하시면 바로 `triton_rtn.py` 구현과 자동 디스패치·정합성 테스트까지 작성해 드릴까요?

---

## [Step 264] User
*2026-12-17T15:38:29Z*

그거 구현하고, 레시피에 있는 거 꼭 필요 없으면 삭제해도 돼. 그리고 오버 엔지니어링 평가하는 서브 에이전트 만들어서 오버 엔지니어링 되어 있는 부분 파악해서 쓸모없는 코드들을 좀 줄여줘. 내가 나중에 이 코드들 하나하나씩 검토해야 되는데 지금 너무 복잡하면 내가 읽기 너무 힘들 것 같아. 일단은 지금 코어 쪽 코드만 보면 되는 거지?

---

## [Step 279] Assistant
*2026-12-17T15:39:42Z*

오버 엔지니어링 평가 전담 서브 에이전트(`Over-Engineering Auditor`)가 `autoamq-core`와 주요 익스포터/스튜디오 모듈의 불필요한 복잡도·중복 코드·미사용 추상화를 분석 중입니다. 리포트를 받는 대로 Triton RTN 구현, 대용량 레시피 정리 및 코드 경량화를 진행하겠습니다.

---

## [Step 296] Assistant
*2026-12-17T15:43:22Z*

오버 엔지니어링 감사 리포트를 바탕으로 두 명의 엔지니어를 병렬 실행했습니다:

- **Core Triton & Simplification Engineer**: Triton 1-Pass 융합 RTN 커널(`triton_rtn.py`: INT sym/asym+`mse_grid`, FP4 E2M1, FP8 E4M3) 구현 및 CUDA/CPU 자동 폴백 연동 + 감사 리포트의 `autoamq-core` 경량화 적용 (`MLPSurrogatePredictor` 제거, `search`/`reoptimize` 통합, `mse_grid` 루프 통합 등)
- **Recipes & Exporters/Studio Simplification Engineer**: 약 47,500줄 규모의 대형 합성 레시피 JSON 6개 삭제 + 경량 프로그래밍 데모 레시피(`bundledRecipes.ts`) 대체 + `packer.py`·`routes.py` 중복 코드 정리

작업이 완료되면 전체 검증과 코어 코드 읽기 가이드를 정리해 드리겠습니다.

---

## [Step 300] Assistant
*2026-12-17T15:46:56Z*

**Recipes & Exporters/Studio Simplification Engineer**가 대형 합성 레시피 6개 삭제, 경량 프로그래밍 데모 레시피(`bundledRecipes.ts`) 생성, `packer.py`/`routes.py`/`schemas.py` 경량화 및 `test_m4_server.py` 업데이트를 완료했습니다.

**Core Triton & Simplification Engineer**의 Triton 커널 구현 및 코어 경량화 완료를 기다리고 있습니다.

---

## [Step 334] Assistant
*2026-12-17T15:50:49Z*

요청하신 대로 **(1) Triton Fused RTN 커널 구현**, **(2) 대형 합성 레시피 삭제**, **(3) 오버 엔지니어링 감사 서브 에이전트를 통한 코드 경량화**를 모두 완료했습니다.

---

### 1. Triton Fused RTN 커널 구현 & 자동 디스패치
- [triton_rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/triton_rtn.py) (464줄, 신규)
  - 3개의 `@triton.jit` 1-Pass 융합 커널 구현(그룹당 HBM 로드 1회 → 레지스터 내 축약/양자화/역양자화 → `out` 저장 1회):
    - `_int_rtn_dequant_kernel`: INT2/3/4/8 대칭/비대칭 + 레지스터 내 16-step `mse_grid` (`USE_MSE_GRID`)
    - `_fp4_e2m1_rtn_dequant_kernel`: NVFP4(`g=16`, FP8 스케일 + global scale) / MXFP4(`g=32`, `e8m0` 스케일) 레지스터 임계값 스냅(8배 메모리 스파이크 제거)
    - `_fp8_e4m3_rtn_dequant_kernel`: FP8 E4M3 그룹/채널 양자화 + `mse_grid`
  - `triton` 미설치 또는 CPU 환경에서는 `HAS_TRITON`/`is_triton_available()`로 안전하게 가드됩니다.
- [rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py), [pyproject.toml](file:///home/woo/project/AutoAMQ/packages/autoamq-core/pyproject.toml), [test_m2_triton_rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/tests/test_m2_triton_rtn.py)
  - `rtn_fake_quant_weight` / `rtn_fake_quant_activation`에 `backend="auto" | "triton" | "pytorch"`(환경 변수 `AUTOAMQ_RTN_BACKEND` 지원)를 추가해 CUDA+Triton 환경에서는 자동 가속하고, CPU/초대형 행(`> 8192`)에서는 Pure PyTorch로 폴백합니다.

---

### 2. 대용량 합성 레시피 삭제 & 오버 엔지니어링 경량화
- **대형 합성 JSON 6개 삭제**: `recipes/*.amq.json` 3개(23,774줄)와 `packages/autoamq-studio/web/src/data/*.amq.json` 3개를 삭제하고 `recipes/`에는 `.gitkeep`만 남겼습니다. Studio UI 정적 데모용으로는 [bundledRecipes.ts](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/data/bundledRecipes.ts) (132줄)에서 4층 소형 데모 플랜을 생성하며, [App.tsx](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/web/src/App.tsx) 기본 레시피 ID도 `demo-moe-4l-mixed`로 맞췄습니다.
- **오버 엔지니어링 감사 & 코드 감축** (P0 안전장치 100% 유지):
  - **불필요 기능 제거**: IR/Studio에서 실제로 쓰지 않던 `MLPSurrogatePredictor` 및 관련 분기 제거 ([predictor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/predictor.py) 272→147줄, [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py) 687→557줄).
  - **탐색·제약·IR 중복 통합**: `search()`와 `reoptimize_unlocked()`를 `_execute_search()`로 통합, `ResolvedSearchSpace.to_constraint_rules()` 추가([engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/constraints/engine.py)), `pick_unquantized_spec_id`·`expand_target_assignments`를 IR로 통합([specs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/specs.py), [plan.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/plan.py)).
  - **프록시/런타임/CLI/익스포터/서버 정리**: `rtn.py`의 3중 `mse_grid` 루프 통합, `evaluator.py` 스트리밍 로더·훅 unnest, `introspector.py`↔`packer.py`의 `discover_safetensors_shards` 공용화([packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py) 735→670줄), `runtime.py` 내장 `get_submodule`/`get_parameter` 사용(358→344줄), `cli.py` Track A/B 통합(367→343줄), `routes.py` 죽은 헬퍼 삭제 및 탐색 라우트 통합([routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py) 709→633줄).
  - **결과**: 전체 Python 소스는 새 Triton 커널(+464줄)을 포함하고도 **8,260줄**(`autoamq-core` 5,799줄)로 정리되었습니다.

---

### 3. "일단은 지금 코어 쪽 코드만 보면 되는 거지?"

**네, 맞습니다.** 논문의 알고리즘과 시스템 설계(데이터 모델, 모델 구조 파싱, 제약/VRAM 계산, On-the-Fly RTN/Triton, 블록 스트리밍, 민감도/RBF/NSGA-II)는 전부 **`packages/autoamq-core/src/autoamq_core/`** 안에 있고, `autoamq-exporters`와 `autoamq-studio`는 그 결과를 vLLM 포맷으로 패킹하거나 화면에 띄우는 어댑터입니다.

코어를 검토하실 때는 아래 순서로 읽으시면 흐름이 가장 빨리 잡힙니다:

1. **데이터 계약 (IR)** — 전체가 주고받는 객체 구조
   - [specs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/specs.py) (282줄): `QuantSpec`, 프리셋 카탈로그, 그룹 바이트 계산
   - [plan.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/plan.py) (265줄): `QuantTarget`, `ConstraintRule`, `QuantPlan`
   - [vram.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/ir/vram.py) (40줄): `ServingConfig`, `VRAMBreakdown`
2. **모델 분석 · 제약 · VRAM 계산 (M1)** — 가중치 없이 모델 파악
   - [detector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/detector.py) (264줄) → [structure.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/structure.py) (310줄) → [introspector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/introspector.py) (476줄)
   - [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/constraints/engine.py) (334줄): 4단계 제약 파이프라인
   - [estimator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/vram/estimator.py) (167줄): MHA/GQA/MLA/SSM VRAM 계산
3. **On-the-Fly RTN & Triton 프록시 (M2 앞단)** — 실제 양자화 평가
   - [rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py) (469줄) & [triton_rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/triton_rtn.py) (464줄)
   - [scratch.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/scratch.py) (79줄) & [logits.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/logits.py) (88줄) & [evaluator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/evaluator.py) (416줄)
4. **탐색 엔진 (M2 뒷단)** — 민감도 → RBF → NSGA-II
   - [sensitivity.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/sensitivity.py) (144줄) → [predictor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/predictor.py) (147줄) → [nsga2.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/nsga2.py) (319줄) → [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py) (557줄)

(`runtime.py` 344줄과 `cli.py` 343줄은 위 엔진을 실행하는 얇은 진입점이며, `packer.py`는 코어를 다 보신 뒤 실제 vLLM 체크포인트 직렬화가 궁금할 때 보시면 됩니다.)

---

### 4. 현재 환경 검증 결과
- `python3 -m compileall -q /home/woo/project/AutoAMQ/src /home/woo/project/AutoAMQ/packages` → 종료 코드 `0`
- 60개 Python 파일 cross-package AST 임포트/심볼 감사, `bundledRecipes.ts`, `routes.py` ↔ `apiClient.ts` 라우트 및 TypeScript 상대 임포트 감사, 금지 패턴 검사 → **에러 0건**
- `verify_structure.py` 및 `cli.py --help` → 정상 통과 (`ALL_SHAPE_INFERENCE_CHECKS_PASSED`)

> 참고: 현재 샌드박스에는 `torch`/`triton`/`pydantic`/`pytest`가 설치되어 있지 않으므로, 실제 CUDA+Triton 패리티 테스트(`test_m2_triton_rtn.py`)와 전체 `pytest`는 GPU 개발 환경에서 실행해 확인해 주세요.

---

## [Step 335] User
*2026-12-17T15:46:32Z*

LLM Compressor나 Compressed Tensor에 있는 코드들을 적극적으로 가져와서 병합할 수 있으면 좋을 것 같아. VLLM에서 가져올 거 있으면 가져오고. LLM Compressor나 Compressed Tensor에서 한번 찾아봐. 일단 찾아오는 서브 에이전트 하나 만들고, 병합은 하지 마 일단은. 근데 병합을 판단하는 서브 에이전트도 만들어서 이걸 병합을 했을 때 이득이 있는지 아니면 따로 유지하는 게 좋은지를 좀 판단해 줘. 왜냐면 결국에는 LLM Compressor에 레시피를 넣어서 양자화를 할 건데 양자화하는 방식이 다르면은 아무래도 얼라인이 잘 안 되니까 문제가 생길 것 같다는 생각이 들어. 양자화 레시피는 vLLM에서 지원하는 것만 넣는 걸로 하자. 그룹 사이즈는 32, 64, 128 중에 지원되는 것만 하고, FP도 지원되는 거 위주로만 옵션을 정할 수 있게 해.

---

## [Step 347] Assistant
*2026-12-17T15:51:48Z*

**Upstream Code Finder** 서브 에이전트가 `compressed-tensors`, `llm-compressor`, `vLLM`의 양자화 수식·옵저버·프리셋 스킴·패커·vLLM 지원 매트릭스(그룹 사이즈 32/64/128 및 FP 지원 범위)를 조사 중입니다.

결과를 받으면 바로 **Merge vs Separate Judge** 서브 에이전트에게 넘겨 병합 이득 여부를 평가하겠습니다(현재 코드 병합/수정은 수행하지 않습니다).

---

## [Step 353] Assistant
*2026-12-17T15:59:42Z*

**Upstream Code Finder**가 `compressed-tensors`, `llm-compressor`, `vLLM`의 코드·수식·지원 매트릭스 조사 및 현재 AutoAMQ와의 불일치 6건(NVFP4 `global_scale` 역수 반전, MXFP4 `e8m0` 라운딩, W2/W3 vLLM 미지원, `AWQModifier` 체이닝 등) 분석을 완료했습니다.

이제 **Merge vs Separate Judge** 서브 에이전트가 해당 조사 결과를 바탕으로 컴포넌트별 병합·직접 임포트·독립 유지 판단과 vLLM 지원 전용 카탈로그 설계안을 평가 중입니다. 완료되는 대로 종합 리포트를 정리해 드리겠습니다.

---

## [Step 357] Assistant
*2026-12-17T16:02:33Z*

요청하신 대로 **코드 병합/수정은 하지 않고**, ① `Upstream Code Finder` 서브 에이전트(조사)와 ② `Merge vs Separate Judge` 서브 에이전트(병합 이득 평가)를 차례로 실행해 결과를 종합했습니다.

---

### 1. `Upstream Code Finder` 핵심 발견: 현재 AutoAMQ와 업스트림의 불일치 6건

실제로 `compressed-tensors` · `llm-compressor` · `vLLM` 코드를 대조해 보니, **우려하신 대로 지금 상태로는 레시피 얼라인 및 vLLM 로딩에서 6가지 문제가 발생**합니다.

1. **NVFP4 `weight_global_scale` 부호(역수) 반전 및 `strategy` 오류**
   - 현재 AutoAMQ ([packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py#L312-L333)): `global_scale = amax / 2688.0`, `strategy = "group"`.
   - 업스트림 `compressed-tensors` (`generate_gparam`, `lifecycle/forward.py`) & vLLM (`compressed_tensors_w4a4_nvfp4.py`): **역수** `weight_global_scale = 2688.0 / amax`, `strategy = "tensor_group"`, `scale_dtype = "torch.float8_e4m3fn"`, W4A4 시 `input_global_scale` + `dynamic = "local"` 필요.
2. **MXFP4 `e8m0` 지수 라운딩 불일치**
   - 현재 AutoAMQ: `rtn.py`는 `ceil(log2)`, `packer.py`는 `round(log2)`.
   - 업스트림 `compressed_tensors/compressors/mx_utils.py:compress_mx_scale`: **`127 + floor(log2(scale))`** + `scale_dtype = "torch.uint8"`.
3. **Symmetric INT 스케일 분모 차이 (INT4 기준 약 7.1% 스케일 편차)**
   - 현재 AutoAMQ: `abs_max / qmax` (INT4에서 `7`, INT8에서 `127`).
   - 업스트림 `compressed_tensors.quantization.utils.helpers:calculate_qparams`: `abs_max / ((q_max - q_min) / 2)` (`[-8, 7]` 기준 `7.5` / `127.5`).
4. **W2A16 / W3A16은 vLLM `CompressedTensorsWNA16`에서 로드 시 하드 에러**
   - vLLM `WNA16_SUPPORTED_BITS = [4, 8]`로 고정되어 있어 2·3비트는 `ValueError`로 즉시 거부됨.
5. **Track B `AWQModifier` 레시피 생성 버그**
   - 현재 [llm_compressor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/llm_compressor.py#L15-L48)는 `AWQModifier(config_groups=...)`만 단독 출력.
   - 업스트림 `llm-compressor`에서 `AWQModifier`는 스무딩 변환기이므로 `[AWQModifier(...), QuantizationModifier(config_groups=..., ignore=...)]`로 체이닝해야 하며, 대형 MoE/Hybrid에는 `pipeline="sequential"`, `moe_calibrate_all_experts=True`가 필요.
6. **Triton 반올림 규칙 미세 차이**
   - 현재 [triton_rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/triton_rtn.py#L37-L38)는 half-away-from-zero, PyTorch/`compressed-tensors`는 IEEE round-half-to-even(`rint`).

---

### 2. `Merge vs Separate Judge` 최종 판단: **Targeted Hybrid 전략**

> **핵심 결론**: `vllm` 전체를 의존성으로 끌어오는 것은 비추천(무거운 CUDA 종속)이고, 탐색 루프의 Triton 프록시를 `compressed-tensors` Eager 훅으로 바꾸는 것도 비추천(3~10배 속도 저하)입니다. 대신 **스키마·패킹은 업스트림에 직접 위임(중복 제거)**하고, **탐색 프록시는 독립 유지하되 수식을 `compressed-tensors`와 비트 단위로 일치**시키는 것이 최선입니다.

| 컴포넌트 | 판단 | 이유 (얼라인 · 속도 · 복잡도 · 의존성) | 코드 증감 |
|---|---|---|---|
| **1. Schema & Config** (`config_builder.py`, `validator.py`) | **직접 임포트 (`compressed-tensors`)** | `compressed-tensors`는 순수 PyTorch+Pydantic(Apache-2.0, 경량). 수동 dict 조립이 스키마 버그의 주원인이므로 `QuantizationConfig`/`QuantizationScheme`/`QuantizationArgs`/`match_named_modules`를 `autoamq-exporters`에서 직접 사용 | 약 -40줄 |
| **2. Checkpoint Packing** (`packer.py` Track A) | **중복 제거 → `llm-compressor` 위임** | 최종 목표가 `llm-compressor` 실행이므로 670줄짜리 자체 비트패커(`packer.py`)를 유지할 이유가 없음. 데이터 없는 빠른 RTN은 `llmcompressor.model_free_ptq`, 보정 기반은 `oneshot(..., pipeline="sequential")`에 위임하면 패킹 불일치 위험 **0%** | **약 -590줄** |
| **3. Proxy 양자화 연산** (`rtn.py`, `triton_rtn.py`) | **독립 유지 + 수식 완전 정렬** | `compressed_tensors.fake_quantize`는 Eager 커널 6~12개 + 중간 텐서 할당으로 `SingleScratchBuffer`와 호환 불가(3~10배 느림). AutoAMQ의 Triton/PyTorch 프록시를 유지하되 위 불일치 6건을 수정하고, 테스트에서 `compressed_tensors.fake_quantize`를 **정답 오라클(CI parity test)**로 대조 | +120줄 (`FP8_BLOCK`+오라클 테스트) |
| **4. Observers / Clipping** (`mse_grid`) | **독립 유지 + 옵션 전달** | 업스트림 `MSEObserver`(100~200 step)는 탐색 내부 루프에서 너무 느림. 기본 `minmax` 유지 + `mse_grid` 선택 시 `QuantizationArgs(observer="mse")`까지 레시피에 정상 전파 | +25줄 |
| **5. Fused Layer 매핑** (`introspector.py`) | **경량 벤더링 (`vLLM` 매핑 표만)** | `vllm` 설치 없이 vLLM의 `packed_modules_mapping`(Llama/Qwen/Mixtral/DeepSeek/Phi3/Gemma2 등) 선언적 매핑 표만 가져와 적용 | +60줄 (vLLM 의존성 0) |
| **6. 탐색 코어 & Studio** (`NSGA-II`, `RBF`, `VRAM`, `Constraints`, `Studio`) | **독립 유지** | AutoAMQ 고유의 강점(`llm-compressor` HIGGS는 로컬 MSE+ILP만 지원, End-to-End JSD + KV 캐시 VRAM + UI 없음) | +20줄 |

---

### 3. vLLM 지원 전용 `QuantSpec` 카탈로그 제안

vLLM `compressed-tensors` 실제 지원 매트릭스(그룹 사이즈 **`{32, 64, 128}`** + channel + block `[128,128]`, vLLM 지원 FP) 기준으로 정리한 카탈로그입니다.

- **제거 대상 (vLLM 미지원 → 에러 발생)**: ❌ `w2a16_int_g64`, ❌ `w3a16_int_g128` (`validator.py`도 `<4`-bit를 warning이 아닌 `error`로 상향)
- **유지/추가 대상 (100% vLLM 네이티브 지원)**:
  - **Unquantized**: `bf16`, `fp16`
  - **INT Weight-Only (`WNA16`)**:
    - `w4a16_int_g32` (Marlin 전용), `w4a16_int_g64` (Marlin/Machete), `w4a16_int_g128` (Marlin/Machete)
    - `w4a16_asym_g128` (`PRESET: W4A16_ASYM`, Marlin)
    - `w8a16_int_ch` (`PRESET: W8A16`, channel)
  - **INT Weight+Act / Mixed**:
    - `w8a8_int8` (`PRESET: W8A8`, channel + dynamic token)
    - `w4a8_fp8` (`PRESET: W4A8_FP8`, INT4 `g128` + FP8 dynamic token)
  - **FP (`FP8` / `MXFP4`)**:
    - `w8a16_fp8` (FP8 channel weight-only, Ampere Marlin FP8 호환)
    - `w8a8_fp8` (`PRESET: FP8_DYNAMIC`, FP8 channel + FP8 dynamic token)
    - `fp8_block` (`PRESET: FP8_BLOCK`, **2D block `[128, 128]`** + dynamic group `128`, DeepSeek-V3/Qwen3 표준)
    - `mxfp4` (`PRESET: MXFP4`, FP4 `group=32` + E8M0 + FP4 dynamic `group=32`)
    - `mxfp4a16` (`PRESET: MXFP4A16`, FP4 `group=32` + E8M0 weight-only, 구형 GPU Marlin 폴백)

#### 확인이 필요한 의사결정 2가지
1. **`NVFP4` / `NVFP4A16` 처리 방향**: NVIDIA Blackwell 하드웨어 규격상 NVFP4는 **`group_size=16`이 실리콘 고정**(`32/64/128` 불가)입니다.
   - **안 A (추천)**: `nvfp4`/`nvfp4a16`은 업스트림 수식(`tensor_group`, 역수 `global_scale`)으로 고쳐 카탈로그에 두되 **기본 탐색 목록에서는 제외(Blackwell opt-in 전용)**
   - **안 B**: 엄격하게 `{32, 64, 128}`만 허용하고 **`nvfp4` 완전 제거**
2. **Track A 자체 비트패커(`packer.py`, 670줄) 정리 여부**:
   - `llm-compressor` (`model_free_ptq` / `oneshot`) 위임으로 통일하고 `packer.py` 자체 비트패킹 코드를 제거할까요? (코드량이 크게 줄고 vLLM 호환성·얼라인이 100% 보장됩니다.)

방향을 결정해 주시면 바로 반영해 드리겠습니다.

---
