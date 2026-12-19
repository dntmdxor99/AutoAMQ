# AutoAMQ 유저 — 정제된 대화 원문 백업

- **대화 제목**: `AutoAMQ 유저`
- **Conversation ID**: `1bf71ed4-22e7-4bcd-9130-5c57cd5193f5`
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
*2026-12-17T15:49:14Z*

AutoAMQ 유저로서 파이썬 기반으로 실행해 보고 불편한 점, 구조적 문제, 필수 여부 등을 판단해 줘. 서브 에이전트 여러 개 돌려서 여러 관점에서 판단할 수 있도록 병렬 처리해.

---

## [Step 113] Assistant
*2026-12-17T15:56:33Z*

격리된 파이썬 평가 환경(`/tmp/autoamq-eval-venv`)을 구성하고, 아래 5개 관점의 서브 에이전트를 병렬로 실행했습니다. 각 에이전트가 실제 파이썬/CLI/테스트를 실행해 보고 결과를 회신하면 종합 보고서로 정리해 드리겠습니다.

1. **Python API & CLI UX 관점** — 첫 사용자 온보딩, `import autoamq` / CLI E2E 파이프라인, 에러 처리·마찰점
2. **Introspector · Constraints · VRAM 관점** — Dense/MoE/Mamba/Hybrid 아키텍처 감지, 제약 충돌, VRAM 계산 정합성
3. **RTN Proxy · Streaming · Search Engine 관점** — On-the-Fly RTN 전 포맷·Triton·블록 스트리밍 실연동·RBF/NSGA-II 품질
4. **Exporter & vLLM 실전 호환성 관점** — Track A 비트 패킹/텐서 레이아웃·`config.json` vLLM 규격 대조, Track B `llm-compressor` 검증
5. **Studio Server & 전체 아키텍처 관점** — 전체 `pytest` 실행, FastAPI/WebSocket 실전 검증, 4-패키지 모노레포 구조 및 필수 여부 판정

---

## [Step 115] Assistant
*2026-12-17T16:00:44Z*

1/5 완료 (**Python API & CLI UX**). 나머지 4개 서브 에이전트의 실행 결과를 기다리고 있습니다.

---

## [Step 117] Assistant
*2026-12-17T16:01:35Z*

2/5 완료 (**Python API & CLI UX**, **Studio Server & 아키텍처**). 나머지 3개 서브 에이전트 완료를 기다리고 있습니다.

---

## [Step 119] Assistant
*2026-12-17T16:02:59Z*

3/5 완료 (**Python API & CLI UX**, **Studio Server & 아키텍처**, **RTN Proxy & Search Engine**). 나머지 2개 서브 에이전트 완료를 기다리고 있습니다.

---

## [Step 121] Assistant
*2026-12-17T16:03:33Z*

4/5 완료 (**Python API & CLI UX**, **Studio Server & 아키텍처**, **RTN Proxy & Search Engine**, **Introspector · Constraints · VRAM**). 마지막 1개(**Exporter & vLLM 실전 호환성**) 완료 후 종합 보고서를 정리해 드리겠습니다.

---

## [Step 126] Assistant
*2026-12-17T16:04:49Z*

5개 관점의 서브 에이전트를 병렬로 돌려 격리된 파이썬 환경(`/tmp/autoamq-eval-venv`, Python 3.12 / `torch 2.16` / `transformers 5.27.1`)에서 **실제 CLI·Python API·FastAPI·`pytest`를 모두 실행**해 검증한 종합 평가입니다. (워크스페이스 파일은 일절 수정하지 않았습니다.)

---

## 1. 한눈에 보는 실측 요약

| 평가 영역 | 실측 결과 | 핵심 한 줄 결론 |
|---|---|---|
| **전체 `pytest`** | **6 failed**, 110 passed, 11 skipped (63.3s) | 기존 테스트 자체가 6건 깨져 있음(`NameError`, JSD parity, format assertion, `TestClient` 30초 타임아웃 2건). CLI·실제 HF 모델·실제 `vLLM`/`compressed-tensors` 통합 테스트는 **0건**. |
| **Python API & CLI UX** | CLI 기본 흐름은 동작, Python API 진입 장벽 매우 높음 | `import autoamq`가 사실상 빈 껍데기(`__version__`만 존재). `datasets` 미설치/오타 시 **경고 없이 6문장 하드코딩 코퍼스로 조용히 폴백**. |
| **Introspect · Constraints · VRAM** | Llama/Qwen2 Dense는 통과, **TF 5.x MoE·GPT-2·Mamba-2·Tied 모델에서 다수 버그** | `transformers 5.x` MoE Router 전면 누락, tied 모델 `fingerprint` 영구 불일치, GPT-2 `kv_cache` 3배 오차, 256-expert JSON 11~20MB 비대화. |
| **RTN Proxy · Streaming · Search** | 소형 모델 탐색은 돌아가나 **알고리즘·메모리 핵심 결함 실증** | **RBF Surrogate가 특이행렬로 폭발(`cond=5e20`, 고차원 Pearson `-0.08 ~ -0.43`)** → 음수 0-클램핑으로 우수 해(`w8a8_fp8`)가 Pareto에서 탈락. Block Streaming은 실제 HF `LlamaDecoderLayer`에서 즉시 크래시. |
| **Exporter (`compressed-tensors`)** | 대칭/FP 혼합 패킹은 생성되나 **실전 vLLM 로딩 시 다수 P0 비호환** | 비대칭 프리셋(`w2/w3`)은 `save_file`에서 즉시 크래시. **NVFP4 `weight_global_scale` 역수 방향 반대(~$8.7\times 10^8$배 발산)**, `weight_shape` dtype 불일치, 3D MoE·Tied `lm_head`·Track B 스크립트 비호환. |
| **Studio & 모노레포 구조** | `TestClient` API 동작, **웹 UI 패키징 단절 + 보안/동시성 미완성** | `web/dist`가 wheel에 미포함되어 `GET /` 404. `GET /api/recipes/..%2F...` Path Traversal 실증, GPU 동시성 락 없음, TS↔Python 700줄 이중 구현 드리프트. |

---

## 2. 파이썬 유저로서 가장 불편한 점 (UX / Ergonomics)

1. **`import autoamq`로 할 수 있는 일이 없음 (8개 서브모듈 import 지옥)**
   - [src/autoamq/__init__.py](file:///home/woo/project/AutoAMQ/src/autoamq/__init__.py#L1-L7)는 `__version__`만 노출하고, [autoamq_core/__init__.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/__init__.py#L1-L36)도 IR 스키마만 노출합니다.
   - 파이썬에서 단순 E2E(모델 분석 → 탐색 → 저장 → Export)를 짜려면 8개 서브패키지 경로를 소스코드를 뒤져 직접 import해야 하며, [README.md](file:///home/woo/project/AutoAMQ/README.md)에도 Python API 예제가 단 한 줄도 없습니다.
2. **치명적인 Silent Calibration Fallback (`datasets` 누락 + 예외 삼킴)**
   - [runtime.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/runtime.py#L89-L118)는 `datasets`가 없거나(`pyproject.toml` 어디에도 선언 안 됨), `--calibration-dataset totally_fake_999`처럼 오타를 내도 `except Exception: pass`로 삼키고 **경고 1줄 없이 하드코딩된 6문장을 반복 복제한 토큰**으로 탐색을 끝냅니다.
3. **CLI Fail-Fast 부재, 원시 Traceback, 서브커맨드 간 단절**
   - [cli.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/cli.py#L85-L100): `autoamq search`가 모델 가중치를 **100% 메모리에 올린 뒤**에야 토크나이저 부재로 크래시합니다.
   - `introspect`로 만든 `plan.amq.json`을 `search`에 넘길 수 없고(`--plan` 미지원), `search`에는 `--batch-size`, `--kv-dtype`, `--vllm-fused`, `--moe-granularity`, 사용자 `lock`/`skip` 제약 전달 옵션이 빠져 있습니다.
   - 잘못된 `--specs`/`--solution-id`/`--budget-gb` 입력이나 `--overwrite` 누락 시 친절한 CLI 에러 대신 원시 Python traceback이 출력되며, `introspect` 직후 플랜(`pareto_frontier=[]`)을 `export`하면 `"VRAM budget infeasible"`이라는 오해 소지 메시지가 뜹니다([cli.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/cli.py#L162-L169)).
4. **사용자 제약 오타·충돌의 침묵 무시**
   - [constraints/engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/constraints/engine.py#L269-L291): 레이어명 오타를 넣어도 경고 없이 무시되고, 같은 `co_assign_group` 내 상충하는 lock(`q_proj=w4`, `k_proj=w8`)도 에러 없이 dict 순서대로 덮어씁니다.
   - `QuantPlan.constraints`에 `lock`을 걸어두어도 Exporter([config_builder.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/config_builder.py#L32-L35))와 Validator([validator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/validator.py#L86))는 `skip`만 보고 `lock`은 무시합니다.
5. **내장 프리셋 선택만으로 크래시 & 서빙 보조 파일 누락**
   - 기본 카탈로그의 `w2a16_int_g64`/`w3a16_int_g128`을 선택해 Track A Export하면 [packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py#L136-L138)의 비연속(`non-contiguous`) `weight_zero_point` 때문에 `save_file()`에서 즉시 크래시합니다.
   - `_copy_auxiliary_files()`([packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py#L51-L60))가 고정 8개 파일만 복사해 `chat_template.jinja`, `modeling_*.py`(`trust_remote_code` 모델)가 출력 체크포인트에서 조용히 사라집니다.

---

## 3. 구조적 문제 및 핵심 버그 (우선순위순)

### [P0 — 핵심 알고리즘·vLLM 배포가 실제로 깨지는 결함]

1. **RBF Surrogate 수치 폭발 → NSGA-II 탐색 붕괴** ([predictor.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/predictor.py#L72-L88), [engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py#L403))
   - Locked/Skipped 상수 컬럼(`embed`, `lm_head`, `router` 등)이 `group_order`에 그대로 들어가 TPS 다항식 행렬이 rank-deficient가 되고(`cond=5.015e+20`), `bias = -7.11e+11`, `||linear_weights|| = 3.76e+13 ~ 1.41e+29`로 폭발합니다.
   - 실전 LLM 차원(`dim=128~288`, `n=40~88`)에서 Unseen 예측 상관계수가 **Pearson `-0.08 ~ -0.43`(랜덤보다 나쁨)**으로 실측되었습니다.
   - 더 치명적으로, `engine.py:403`이 미평가 후보의 음수 예측을 `max(0.0, pred_jsd) = 0.0`으로 클램핑해, **쓰레기 4-bit 후보가 실제 exact 평가된 `all-w8a8_fp8`(`exact_jsd=0.000015`)를 지배(dominate)하고 Pareto에서 탈락**시키는 현상이 재현되었습니다.
2. **Track A 체크포인트의 실전 vLLM `compressed-tensors` 비호환** ([packer.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/packer.py#L229-L333), [config_builder.py](file:///home/woo/project/AutoAMQ/packages/autoamq-exporters/src/autoamq_exporters/compressed_tensors/config_builder.py#L58-L138))
   - **NVFP4**: `weight_global_scale`을 `amax/(6*448)`로 저장(vLLM은 역수 `1/weight_global_scale` 변환 → ~$8.7\times 10^8$배 발산), `strategy: "group"`(표준 `"tensor_group"`), `dynamic: true`(표준 `"local"`), `input_global_scale` 누락, 미등록 `weight_shape` 키 포함.
   - **비대칭 INT(`w2/w3/asym-w4`)**: `weight_zero_point` 비연속 텐서로 저장 자체 크래시 + 3-bit 커스텀 패킹은 vLLM/`compressed-tensors`에 언패커 부재.
   - **dtype/포맷 규약**: `weight_shape`를 `int32`(표준 `int64`), `w8a8_int8` `weight_scale`을 `fp16`(vLLM 기대 `fp32`), all-BF16 시 비표준 `"format": "unquantized"`(표준 `"dense"`).
   - **Tied `lm_head` & 3D MoE**: tied 모델에서 `lm_head` 양자화 시 `config.json`에는 들어가고 `.safetensors`에는 텐서가 0개인 깨진 체크포인트 생성; 3D MoE는 `gate_up_proj_packed` 등 vLLM `FusedMoE`와 맞지 않는 키를 생성.
3. **비대칭 RTN 0-미포함 그룹 붕괴 & FP4 8배 메모리 폭증** ([rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py#L122-L128), [rtn.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/rtn.py#L206-L215))
   - `w2a16`/`w3a16` 비대칭 양자화에서 그룹 내 값이 모두 양수이거나 음수이면 `zp` 클램핑 버그로 전체 그룹이 단일 상수로 붕괴(`MSE=0.336`).
   - `_quantize_fp4_e2m1_values`가 `(abs_x.unsqueeze(-1) - grid)`로 FP32 8배 텐서를 할당해 `[4096, 4096]` BF16(32 MiB)에 **단일 512 MiB / 총 2,017 MiB**(70B `gate_proj` 기준 **단일 7 GiB**)를 잡아 `SingleScratchBuffer`의 $O(\text{largest layer})$ 보장을 무력화합니다.
4. **Transformers 5.x MoE Router 전면 누락 & Tied `fingerprint` 영구 불일치** ([introspector.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/introspect/introspector.py#L160-L213), [hub/recipe.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/hub/recipe.py#L18-L27))
   - TF 5.x의 `MixtralTopKRouter`, `Qwen2MoeTopKRouter`, `Qwen3MoeTopKRouter`, `DeepseekV3TopkRouter`, `JambaTopKRouter`가 `nn.Linear`를 상속하지 않아 `introspect_from_module`에서 모든 MoE router가 증발하고 router guard가 적용되지 않습니다.
   - `module` 경로에는 tied `lm_head`가 포함되고 `safetensors` 경로에는 빠져, 모든 tied 모델(`Llama`, `Gemma2`, `GPT2`, `Mamba`)에서 두 경로의 `verify_fingerprint()`가 항상 `False`입니다.
5. **Block Streaming 미연동·HF 비호환 & 3D MoE Hook 사각지대** ([evaluator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/evaluator.py#L208-L229), [evaluator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/proxy/evaluator.py#L308-L416))
   - `evaluate_candidates_streaming`은 `block_module(h_in)` 단일 인자로 호출해 `position_embeddings`가 필수인 실제 HF `LlamaDecoderLayer`에서 즉시 `TypeError` 크래시가 나며, `AMQSearchEngine`의 Reference 추출과 Sensitivity 단계는 애초에 스트리밍을 쓰지 않습니다.
   - 부모 모듈이 `self.experts.gate_up_proj`를 직접 참조하는 패턴(AutoAMQ 자체 `_SyntheticPlanModel` 포함!)에서는 hook이 전혀 안 걸려 JSD가 `0.0`으로 무음 무시됩니다.

### [P1 — 아키텍처·패키징·운영 구조 문제]

6. **4-패키지 모노레포의 의존성 역전과 패키징 모순**
   - 최하위 패키지 [autoamq_core/cli.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/cli.py#L152)가 상위 패키지 `autoamq_exporters`, `autoamq_studio`를 역참조하고, `autoamq` 콘솔 스크립트가 루트와 `autoamq-core` 양쪽에 중복 선언되어 있습니다.
   - 정작 `ir`/`vram`/`introspect`는 순수 Python+Pydantic으로 ~120ms에 `torch` 없이 동작하는데, `autoamq-core/pyproject.toml`이 `torch`+`transformers`를 필수 의존성으로 묶어두었습니다. 반대로 `autoamq-studio`는 `web/dist`를 wheel에 포함하지 않아 `pip install`로는 UI 실행 자체가 불가능합니다.
7. **Studio 서버 보안/동시성 결함 및 Python↔TS Split-Brain**
   - [routes.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/routes.py#L296-L302): `GET /api/recipes/..%2Fsecret_outside` Path Traversal 실증(`200 OK`).
   - [jobs.py](file:///home/woo/project/AutoAMQ/packages/autoamq-studio/src/autoamq_studio/server/jobs.py#L30-L190): GPU 동시 실행 락(`Semaphore(1)`), 취소 API, 메모리 eviction, FastAPI `lifespan` 정리 훅이 모두 없어 중복 요청 시 OOM 및 테스트 30초 타임아웃 발생.
   - `vramEstimator.ts` / `compressedTensorsExport.ts` / `rbfPredictor.ts` (700줄+)를 TS로 이중 구현한 결과 이미 JSON 래핑 구조·YAML 출력·VRAM `avg_bpw` 분모가 Python과 어긋나 있습니다.
8. **기타 확인된 구조적 정확성 결함**
   - `SensitivityAnalyzer`: `protect_edge_blocks=True` 적용 후 측정해 엣지 블록(4-bit)과 중간 블록(2-bit)이 서로 다른 프로브로 측정됨([engine.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/search/engine.py#L194-L217)).
   - `VRAMEstimator`: `activation_gb = B * L * dim * 8` 선형 공식이 32K~128K 컨텍스트에서 4~16 GiB로 폭증(vLLM chunked prefill과 괴리), `gpu_memory_utilization`과 `cuda_context + 3% frag` 이중 차감, Mamba-2 `conv_state` 누락, TP(Tensor Parallelism) 미지원([estimator.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/vram/estimator.py#L110-L153)).
   - `hub/recipe.py`: `merge_user_constraints()`가 `model_copy(update=...)`로 Pydantic 검증을 우회해 로드 불가능한 깨진 `.amq.json`을 저장([recipe.py](file:///home/woo/project/AutoAMQ/packages/autoamq-core/src/autoamq_core/hub/recipe.py#L56-L63)).

---

## 4. 컴포넌트별 필수 여부 판정표

| 구분 | 컴포넌트 / 기능 | 판정 | 핵심 판단 근거 |
|---|---|---|---|
| **핵심 파이프라인** | `QuantSpec` / `QuantPlan` IR + `save/load` + `fingerprint` | **[필수]** | 전체 시스템의 단일 진실 원천(SSOT). 단, 256-expert JSON 비대화(중복 `co_assign_groups` 제거), `tied_to` fingerprint 정규화, Pydantic 교차 검증 보강 필수. |
| | `ModelGraphIntrospector` (`safetensors` + `module`) + vLLM Fused Grouping | **[필수]** | 대형 LLM 무가중치 분석 및 vLLM 커널 호환의 토대. TF 5.x MoE Router 감지·GPT-2 `Conv1D`·3D `.weight` 수정 필수. |
| | `ConstraintEngine` (Default Guards, Co-assignment, User Lock/Range/Skip) | **[필수]** | `embed`/`lm_head`/`router`/Mamba 보호와 사용자 제어권 확보. 충돌/오타 에러 처리 필수. |
| | `VRAMEstimator` (`weights` + `metadata` + `kv_cache` MHA/GQA/MLA + `ssm_state`) | **[필수]** | 탐색 예산 및 서빙 판단의 핵심. Mamba-2 공식·chunked prefill 기반 activation·TP 옵션 보강 필요. |
| | Pure PyTorch On-the-Fly RTN (`rtn.py`: W4A16, W8A16, W8A8_FP8, W8A8_INT8, FP4) | **[필수]** | HQQ 없이 아키텍처 범용 탐색을 가능케 하는 핵심. 비대칭 0-앵커 버그와 FP4 8배 메모리 폭증 즉시 수정. |
| | `TopKReferenceCache` + `SensitivityAnalyzer` + `ConstraintAwareNSGA2` | **[필수]** | AMQ 알고리즘의 본체. 고정 프로브 Sensitivity + exact Archive 보존 추가 필요. |
| | 경량 Surrogate Predictor | **[필수 (알고리즘 교체)]** | 현재 TPS-RBF는 locked 컬럼 폭발 + 고차원 음의 상관으로 탐색을 망침. Locked 제외 + Ridge/가산형 선형·저랭크 Surrogate로 교체 권장. |
| | `CompressedTensorsExporter` (`validator` + `config_builder` + Track A 스트리밍 I/O) | **[필수]** | 실제 vLLM 서빙으로 이어지는 최종 산출물. 단, 실제 `compressed-tensors` 라이브러리 스키마 검증과 연동 필수. |
| | 고수준 Python API + CLI (`introspect`, `vram`, `search`, `export`) | **[필수]** | 파이썬 유저의 1차 진입점. 현재 빈 `autoamq` 패키지를 파사드 API로 채워야 함. |
| **선택 / 후순위** | `clip_method="mse_grid"` | **[선택/후순위]** | `w2/w3`에서 +1.3~2.0 dB 효과는 있으나 10~16배 느려 탐색 프록시보다 최종 패킹 옵션이 적합. |
| | Track B `llm-compressor` 생성기 (`llm_compressor.py`) | **[선택/후순위]** | GPTQ/AWQ 연동 가치는 있으나 현재 생성 스크립트가 실전에서 바로 안 돔(`DATASET_ID`, `tokenizer`, 이종 포맷 단일 modifier 문제). v1.0은 `recipe.yaml` 출력 위주로 축소 후 실제 통합 테스트로 고도화. |
| | `moe_granularity="per_expert"` | **[선택/후순위]** | 현대 MoE는 3D FusedExpert로 `per_layer_moe`로 fallback되며, 비융합 시 탐색 차원이 수만 개로 폭증. |
| | `BaseExporter` 동적 레지스트리 | **[선택/후순위]** | 현재 백엔드가 `compressed-tensors` 1개뿐이며 `**kwargs`가 타입 안전성을 해침. 2번째 백엔드(GGUF 등) 도입 시 구체 스키마와 함께 정리. |
| | Studio FastAPI 서버 (`autoamq-studio/server`) | **[선택/후순위]** | CLI/Python API가 탄탄해진 뒤 붙이는 것이 순서. 현재 동시성 락·취소·보안·lifespan 미완성. |
| **과설계 / 재검토** | **4-패키지 모노레포 분리** (`autoamq` + `core` + `exporters` + `studio`) | **[과설계/재검토]** | `autoamq`는 7줄 빈 껍데기, `core/cli.py`가 상위 2개 패키지를 역참조해 경계가 이미 무너짐. **단일 패키지 `autoamq` + optional extras (`[torch]`, `[studio]`, `[vllm]`)**로 통합하면 의존성·CLI·패키징 문제가 한 번에 해소됨. |
| | **Triton 커널 (`proxy/triton_rtn.py`, 464줄)** | **[과설계/재검토]** | [autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md#L30)의 v1.0 Out-of-Scope와 충돌 + 플러그인 훅 우회 강결합 + PyTorch와 수치 미세 불일치 + NVFP4 `.item()` GPU 스톨. 제거하거나 별도 optional 플러그인으로 격리 권장. |
| | **Studio React Web + TS 700줄 이중 엔진 (Zero-GPU Static Mode)** | **[과설계/재검토]** | `vramEstimator.ts`/`compressedTensorsExport.ts`/`rbfPredictor.ts` 이중 관리로 스키마 드리프트 발생, `web/dist` wheel 미포함, 테스트 0건. v1.0에서는 Python API 단일 진실원(SSOT)만 유지하거나 Studio 자체를 v1.1로 분리 권장. |
| | **Track A 7개 포맷 자체 수동 bit-packer** (`packer.py:63-345`) | **[과설계/재검토]** | 3-bit 커스텀 패킹·NVFP4·MXFP4·3D MoE까지 수동 재구현한 것이 P0 vLLM 비호환의 근본 원인. v1.0 Track A는 vLLM 검증 완료 포맷(**W4A16 sym, W8A8 FP8, W8A8 INT8**)에 집중하고 `compressed-tensors` 공식 compressor/Pydantic 스키마에 위임 권장. |
| | **현재 `BlockStreamingEvaluator` 구현** | **[과설계/재검토 → 재설계]** | 대형 모델 지원 목표는 필수이나, 현재 단일 인자 `block_module(h_in)` 방식은 HF DecoderLayer에서 동작 불가이고 Reference/Sensitivity와 미연동. HF `accelerate`/kwargs 캡처 기반으로 재설계 전까지 공개 API에서 숨겨야 함. |
| | **"Pure tensor-shape-first" 구조 추론 (`structure.py`)** | **[과설계/재검토]** | `config.json`이 있는데도 shape 투표/역산을 우선하다 GPT-2 4배·Mamba-2 8배 오차 자초. **Config-first + tensor-shape 검증**으로 전환 권장. |
| | **Tier 3 `Prior Pruning` (`weight_bits > 3` 하드코딩)** & `runtime.py` 내 `_SyntheticPlanModel` & `hub.merge_user_constraints` & 빈 `recipes/` | **[과설계/재검토]** | `Prior Pruning`은 `w4/w8/bf16`에서 무음 no-op; `_SyntheticPlanModel`은 Studio 데모 코드가 Core에 침투; `merge_user_constraints`는 검증 우회 버그 함수; `recipes/`는 빈 폴더에 Path Traversal만 노출. |

---

## 5. "지금 당장 쓸 수 있는 강한 v1.0"을 위한 권장 실행 순서

1. **1단계 — 신뢰성 복구 (P0 버그 & 실전 테스트 게이트)**:
   - 깨진 `pytest` 6건 수정 + **실제 소형 `LlamaForCausalLM` + `compressed-tensors` 역직렬화 E2E 테스트** 추가.
   - RBF Surrogate 교체(locked 제외 + 고차원 안정 모델) 및 NSGA-II exact Archive 보존, 비대칭 RTN 0-앵커 + FP4 메모리 폭증 수정, TF 5.x MoE Router 감지 및 tied `fingerprint` 정규화.
   - Track A 범위 정리(non-contiguous ZP 수정, `weight_shape` `int64`, NVFP4 역수/스키마 수정 또는 v1.0 지원 포맷 명확히 제한, 보조 파일 블랙리스트 복사).
2. **2단계 — 파이썬 유저 경험 정상화**:
   - `import autoamq` 고수준 파사드(`autoamq.introspect`, `autoamq.estimate_vram`, `autoamq.search`, `autoamq.export`, `autoamq.load_plan`) 제공 + `README.md` Python Quick Start 추가.
   - Silent calibration fallback 차단(`datasets` optional 명시 + 실패 시 에러/강한 경고), CLI fail-fast·예외 정리·옵션 대칭화, 오타/충돌 제약 즉시 에러화.
3. **3단계 — 구조 다이어트**:
   - 4-패키지 → 단일 `autoamq` 패키지 + 경량 기본 의존성(`pydantic`, `safetensors`, `pyyaml`) + extras(`[torch]`, `[studio]`, `[vllm]`) 전환 검토.
   - `triton_rtn.py` 격리, `_SyntheticPlanModel` 코어 분리, Studio를 유지한다면 보안/동시성 패치 및 TS 중복 엔진 제거(Python SSOT 통일).

원하시면 위 항목 중 **어느 단계(예: P0 버그 수정, 고수준 Python API/단일 패키지 리팩토링, 또는 vLLM 호환성 실전 수정)부터 바로 착수할지** 알려주시면 실행 계획으로 바로 이어가겠습니다.

---

## [Step 127] User
*2026-12-17T16:07:20Z*

이거 반영해서 지금 auto_awq spec v2.md가 작성됐는데 거기에 추가해 봐. 이미 수정된 제안 같은 경우에는 굳이 안 써도 되고, 과설계와 필수 위주로 작성하도록 해.

---

## [Step 147] Assistant
*2026-12-17T16:10:19Z*

[autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md)에 기존 v2 내용(Block-wise Streaming 단일화, Per-Layer Catcher, Fixed Wave, 비파괴 Hook, Triton Out-of-Scope, QDQ↔`compressed-tensors` Parity Gate 등)과 중복되지 않게 **필수 보강 사항**과 **과설계 제거·이연 기준**을 반영했습니다.

### 반영된 핵심 요약
- **과설계 제거 / v2.1+ 이연**:
  - **4-패키지 모노레포 분리 → 단일 패키지 `autoamq` + Optional Extras**(`[torch]`, `[calib]`, `[vllm]`, `[studio]`)로 통합하고 기본 설치를 경량화([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L78-L103)).
  - **`QuantPlan` 내 `co_assign_groups` 중복 직렬화**, `per_expert` MoE 탐색, `weight_bits > 3` 하드코딩 Prior Pruning 기본값, 탐색용 `mse_grid`(`QuantSpec.clip_method`), `B * L` 선형 Activation 공식 제거/이연([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L138-L165), [L303-L326](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L303-L326)).
  - **TPS-RBF 폐기** 및 `MLPSurrogatePredictor` 이연([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L402-L405)).
  - **Track A 수동 패커 과잉 범위 축소**(3-bit 커스텀 패킹·캘리브레이션 없는 W4A4 NVFP4 패킹 제외), `BaseExporter` 동적 레지스트리 및 Track B 자동 실행 Python 스크립트 v2.1+ 이연([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L416-L500)).
  - **Studio Static Zero-GPU 모드(TS 700줄 이중 구현) 및 빈 `recipes/` 파일 호스팅 이연** → Python SSOT 기반 Live 모드 단일화([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L506-L509)).
- **필수 규격 보강**:
  - **Python API 파사드(`import autoamq`) + Fail-Fast CLI**: 가중치 로드 전 토크나이저/데이터셋 선검증, 무음 캘리브레이션 폴백 금지, `--plan` 연계 및 에러 처리 일원화([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L105-L115)).
  - **Introspect · Constraints · VRAM 정합성**: Config-first 구조 추론, `transformers` 5.x non-`nn.Linear` MoE Router·3D `.weight` 감지, tied-weight `fingerprint` 정규화, Strict 제약 충돌/오타 `ValueError`, Mamba-2 `conv_state` 및 Chunked Prefill + `tp_size` 반영([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L275-L326)).
  - **탐색 · QDQ · Exporter · Studio 안전장치**: 비대칭 0-앵커링/FP4 $O(1)$ 메모리 가드/`with_kwargs=True`, 고정 프로브 Sensitivity + Locked 제외 Ridge/Additive Surrogate + NSGA-II Exact Archive, `compressed-tensors` `QuantizationConfig` 검증·`.contiguous()`·`int64 weight_shape`·블랙리스트 보조 파일 복사, Studio `Semaphore(1)`·취소·`lifespan`·경로 보안([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L376-L499), [L544-L561](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L544-L561)).
  - **판정 요약표 신설**: 전체 항목의 `[필수]` vs `[과설계 / 제거·이연]` 기준을 한눈에 볼 수 있는 **Section 8** 추가([autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md#L577-L592)).

---
