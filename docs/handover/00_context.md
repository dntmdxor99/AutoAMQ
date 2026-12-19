# AutoAMQ 핸드오버 SSOT (`00_context.md`)

> 이 문서는 Antigravity에서 진행하던 **AutoAMQ** 프로젝트를 Orca의 3개 역할 워크트리(`AutoAMQ 헤드`, `AutoAMQ 개발`, `AutoAMQ 유저`)로 이관하기 위한 단일 진실 원천(SSOT)입니다.

## 1. 프로젝트 목표 및 계보
- **출발점**: EMNLP 2025 논문 *AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models* (`arXiv:2509.12019`, `dlwns147/amq`)를 실전 프로덕션 라이브러리로 고도화.
- **최종 목표**: 텍스트 LLM(**Dense**, **MoE**, **Mamba / Hybrid**)을 대상으로 **On-the-Fly RTN 프록시 기반 혼합 정밀도 자동 탐색 → vLLM 네이티브 `compressed-tensors` 체크포인트/레시피 내보내기 → (선택) 경량 Studio 시각화**를 제공하는 도구.
- **원본 저장소**: `/home/woo/project/AutoAMQ` (`origin = https://github.com/dntmdxor99/AutoAMQ.git`, 초기 커밋 `f50b5aa` 완료, 원격 푸시 보류).
- **기준 명세서**: **`docs/autoamq_spec_v2.md`** (v1 `docs/autoamq_spec.md`를 대체하는 최신 기준 — `AutoAMQ 헤드`의 Block-wise Streaming v2 설계와 `AutoAMQ 유저`의 실증 QA 필수/과설계 판정을 통합).

## 2. 현재 저장소 스냅샷 vs 목표 스펙(v2)
| 구분 | 현재 디스크 상태 (커밋 `f50b5aa`) | 목표 상태 (`docs/autoamq_spec_v2.md`) |
|---|---|---|
| 패키지 구조 | 4-패키지 모노레포 (`packages/autoamq-core`, `packages/autoamq-exporters`, `packages/autoamq-studio`, `src/autoamq` 빈 껍데기) | 단일 패키지 `autoamq` + Optional Extras (`[torch]`, `[calib]`, `[vllm]`, `[studio]`) |
| 진입점 | `src/autoamq/__init__.py`에 `__version__`만 존재 | 고수준 Python API 파사드 (`import autoamq`) + Fail-Fast CLI |
| Proxy 연산 | `proxy/rtn.py` + `proxy/triton_rtn.py` (464줄, 개발 채팅에서 추가) | Pure PyTorch Block-wise Streaming 단일 경로 (`triton`은 v2.1+ 플러그인 격리/제거 검토) |
| Surrogate | `MLPSurrogatePredictor` 제거 완료, TPS-RBF 잔존 | TPS-RBF 폐기 → Locked 제외 Ridge/Additive Surrogate + NSGA-II Exact Archive |
| Exporter | 자체 비트패커 `packer.py` (670줄) + `config_builder.py` + `validator.py` + `llm_compressor.py` | 공식 `compressed-tensors` 스키마 직접 사용 + 핵심 포맷 집중 / `llm-compressor` 위임 검토 |
| Studio | FastAPI + React/TS (대형 합성 레시피 6개는 삭제 완료, `bundledRecipes.ts` 대체) | Python SSOT 기반 Live 모드 단일화 (`autoamq[studio]`), Static TS 이중 구현은 v2.1+ 이연 |

## 3. 확정된 비협상 결정사항 (Non-Negotiable)
1. **HQQ 제외, On-the-Fly RTN 단일화**: MoE·Mamba·Hybrid까지 아키텍처 제약 없이 다루기 위해 가중치 사본을 CPU/GPU에 중복 적재하지 않고 On-the-Fly RTN만 사용.
2. **VLM 제외 (텍스트 LLM 전용)**: Dense, MoE, Mamba/Hybrid에 집중.
3. **GPU SM별 자동 커널 제한 매트릭스 제외**: H100에서 탐색하고 B200에서 서빙할 수 있으므로 포맷 후보군은 사용자가 직접 선택.
4. **배포 환경 설정 금지**: Docker, CI/CD, 클라우드/운영 서버 배포 스크립트 등은 구성하지 않음 (`AutoAMQ 개발` Step 251 사용자 명시).
5. **프록시 실행 경로 단일화 (Tier 2 Block-wise Streaming)**:
   - 블록 단위 동일 `QuantSpec` 배치 병합 가정 제거.
   - Per-Layer Catcher (`with_kwargs=True`)로 실제 블록 `(args, kwargs)` 템플릿을 1회 캡처해 재사용.
   - 동적 RAM 프로빙 대신 고정 `candidate_wave_size` (기본 `8`).
   - 후보별 `h0.clone()`, 원본 BF16 `weight` 무훼손, `nn.Linear` + MoE 3D `nn.Parameter` 비파괴 Hook.
6. **vLLM 지원 포맷 중심**: 그룹 사이즈 `{32, 64, 128}` + channel + block `[128, 128]` 및 vLLM 네이티브 지원 FP 포맷만 허용 (`W2A16`/`W3A16` 제거 대상).
7. **QDQ ↔ `compressed-tensors` 수치 정합성 게이트 필수**: `fake_quantize`/역양자화 오라클과의 parity 테스트를 DoD로 포함.

## 4. 미결 의사결정 (코드 수정 전 `헤드`·사용자 확정 필요)
1. **`NVFP4` / `NVFP4A16` (`group_size=16` 실리콘 고정)**:
   - **안 A (추천)**: 업스트림 수식(`tensor_group`, 역수 `weight_global_scale = 2688.0 / amax`)으로 수정해 카탈로그에 두되 기본 탐색 목록에서는 제외 (Blackwell opt-in 전용).
   - **안 B**: 엄격하게 `{32, 64, 128}`만 허용하고 `nvfp4` 완전 제거.
2. **Track A 자체 비트패커 (`packer.py`, ~670줄)**:
   - **안 A (추천)**: `llm-compressor` (`model_free_ptq` / `oneshot`) 위임으로 통일하고 자체 비트패킹 코드 제거 (패킹 불일치 위험 0%).
   - **안 B**: 핵심 검증 포맷(`W4A16 sym`, `W8A8_FP8`, `W8A8_INT8`)만 축소 유지.
3. **작업 순서 및 `triton_rtn.py` 처리**:
   - 현재 존재하는 `proxy/triton_rtn.py`를 v2 명세(Out-of-Scope)에 맞춰 격리/제거할지 유지할지 결정.
   - 6건 깨진 `pytest` + 6건 업스트림 불일치 수정을 먼저 할지, 단일 패키지 리팩토링과 함께 진행할지 결정.

## 5. 확인된 주요 블로커 요약
### A. 실증 QA 결과 (`AutoAMQ 유저`, `/tmp/autoamq-eval-venv`)
- `pytest`: **6 failed / 110 passed / 11 skipped** (CLI·실제 HF·실제 `vLLM`/`compressed-tensors` 통합 테스트 0건).
- TPS-RBF 특이행렬 폭발(`cond=5e20`, 고차원 Pearson `-0.08 ~ -0.43`)로 우수 해(`w8a8_fp8`) 도태.
- `datasets` 미설치/오타 시 경고 없이 하드코딩 6문장으로 조용히 폴백(Silent Fallback).
- `transformers 5.x` MoE Router 감지 누락, tied-weight `fingerprint` 영구 불일치, GPT-2 KV 캐시 3배 오차, Block Streaming의 HF `LlamaDecoderLayer` 즉시 크래시.
- Studio `web/dist` 미번들(`GET /` 404), Path Traversal(`/api/recipes/..%2F...`), GPU 동시성 락 부재.

### B. 업스트림 대조 불일치 6건 (`AutoAMQ 개발` 최신 조사, 미병합)
1. NVFP4 `weight_global_scale` 역수 반전(`amax/2688` vs `2688/amax`) 및 `strategy` 오류(`group` vs `tensor_group`).
2. MXFP4 `e8m0` 라운딩 불일치(`ceil`/`round` vs `127 + floor(log2(scale))`, `uint8`).
3. Symmetric INT 스케일 분모 차이(`7`/`127` vs `7.5`/`127.5`, INT4 약 7.1% 편차).
4. `W2A16`/`W3A16`은 vLLM `WNA16_SUPPORTED_BITS = [4, 8]`에서 하드 에러.
5. Track B `AWQModifier` 단독 출력 버그 (`[AWQModifier, QuantizationModifier]` 체이닝 + `pipeline="sequential"` + `moe_calibrate_all_experts=True` 필요).
6. Triton 반올림(half-away-from-zero) vs PyTorch/`compressed-tensors` IEEE round-half-to-even(`rint`).

## 6. Orca 3-워크트리 역할 매핑
| 워크트리 이름 | 브랜치 | 역할 | 필독 문서 | 원문 백업 |
|---|---|---|---|---|
| `AutoAMQ 헤드` | `role/head` | Coordinator (총괄 / 기획 / 태스크 분배) | `README.md`, `docs/autoamq_spec_v2.md`, `00_context.md`, `01_head.md` | `raw/head.md`, `raw/spec.md` |
| `AutoAMQ 개발` | `role/dev` | Worker (구현 / 테스트 / 수정) | `README.md`, `docs/autoamq_spec_v2.md`, `00_context.md`, `02_dev.md` | `raw/dev.md`, `raw/spec.md` |
| `AutoAMQ 유저` | `role/user` | Reviewer / QA (CLI·Python API·Studio UX 및 호환성 검증) | `README.md`, `docs/autoamq_spec_v2.md`, `00_context.md`, `03_user.md` | `raw/user.md`, `raw/spec.md` |

## 7. 바로 진행할 다음 3가지 우선순위
1. **헤드/사용자 의사결정 확정**: `NVFP4` opt-in 여부, Track A `packer.py` 위임 여부, `triton_rtn.py` 유지/격리 여부 및 리팩토링 순서 확정.
2. **P0 신뢰성·정합성 복구 (`개발`)**: 업스트림 불일치 6건 수정, 깨진 `pytest` 6건 수정, TPS-RBF → Ridge/Additive 교체 및 NSGA-II Exact Archive, `BlockStreamingEvaluator` Per-Layer Catcher 재설계, `compressed-tensors` 오라클 parity 테스트 추가.
3. **유저 검증 게이트 (`유저`)**: 단일 패키지/`import autoamq` 파사드 + Fail-Fast CLI + 실제 소형 `LlamaForCausalLM`/`compressed-tensors` E2E 검증 수행.
