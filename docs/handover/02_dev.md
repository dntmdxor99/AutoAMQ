# AutoAMQ 개발 핸드오버 (`02_dev.md`)

- **기존 대화**: `AutoAMQ 개발` (`6a0816c5-c75a-4af2-8d99-bddc24ce03a3`)
- **원문 백업**: [raw/dev.md](raw/dev.md), [raw/spec.md](raw/spec.md)
- **역할**: Worker (구현 / 리팩토링 / 테스트 / 업스트림 정렬)
- **사용자 제약**: **"배포 환경은 설정하지 말 것"** (Docker, CI/CD, 클라우드/서버 설정, 불필요한 배포 인프라 구성 금지).

## 1. 현재 저장소(`f50b5aa`)까지 완료된 구현 이력
1. **M1~M4 초기 모노레포 구현**:
   - `packages/autoamq-core` (IR, Introspector, ConstraintEngine, VRAMEstimator, RecipeHub, On-the-Fly RTN, SingleScratchBuffer, Top-K JSD, Streaming Evaluator, Sensitivity, Predictor, NSGA-II, CLI).
   - `packages/autoamq-exporters` (`BaseExporter`, `CompressedTensorsExporter`, `config_builder`, `validator`, Track A `packer.py`, Track B `llm_compressor.py`).
   - `packages/autoamq-studio` (FastAPI + WebSocket 서버, React + TS + Vite UI).
2. **모델 구조 자동 추론 리팩토링**:
   - `config.json`의 차원/파라미터 수를 수동 조립하던 방식 제거 → `introspect/structure.py` (`infer_model_structure`) 및 `QuantTarget.param_count` / `ModelMetadata.total_params` shape 기반 자동 계산으로 전환.
   - *(주의: `유저` 실증 평가에서 GPT-2 4배·Mamba-2 8배 오차가 확인되어 v2에서는 Config-first + shape 검증으로 재전환 권장됨)*
3. **1차 코드 검토 P0 결함 수정**:
   - Mamba 평가 시 공유 스크래치 버퍼 손상 방지 (`skipped_targets` 훅 제외, leaf 단일 파라미터만 `SingleScratchBuffer` 사용, `finally cleanup()`).
   - Export 시 존재하지 않는 `solution_id` `KeyError`, `active_solution_id is None` 거부, 소스 safetensors 매니페스트/shape 사전 검증, `TemporaryDirectory` 원자적 스테이징, 번들 레시피 SHA-256 fingerprint 복구.
   - VRAM 예산 초과 활성 해 차단 및 실측 후 재순위.
   - Studio `async def` 전환, 공용 `runtime.py` 직접 호출, `/api/verify/exact` 연결, 편집본 `p_custom` 저장/다중 Lock 보존.
4. **Triton Fused RTN + 대형 레시피 삭제 + 경량화**:
   - `proxy/triton_rtn.py` (464줄) 신규: `_int_rtn_dequant_kernel`, `_fp4_e2m1_rtn_dequant_kernel`, `_fp8_e4m3_rtn_dequant_kernel` (`HAS_TRITON` 가드 및 CPU 폴백).
   - 약 47,500줄 규모 대형 합성 레시피 JSON 6개 삭제 → `web/src/data/bundledRecipes.ts` 경량 데모로 대체.
   - 오버 엔지니어링 감사 반영: `MLPSurrogatePredictor` 제거, `search`/`reoptimize` 통합 등.

## 2. 최신 미완료 작업: 업스트림 조사 및 병합 평가 (코드 미병합!)
마지막 턴에서 **코드 병합/수정은 하지 않고** `Upstream Code Finder` + `Merge vs Separate Judge` 서브 에이전트로 `compressed-tensors` · `llm-compressor` · `vLLM`을 대조했습니다.

### A. 확인된 업스트림 불일치 6건 (수정 필요)
1. **NVFP4 `weight_global_scale` 역수 반전 & `strategy` 오류**:
   - 현재 (`packer.py`): `amax / 2688.0`, `strategy = "group"`.
   - 업스트림 (`compressed-tensors`, vLLM): **`2688.0 / amax`**, `strategy = "tensor_group"`, `scale_dtype = "torch.float8_e4m3fn"`, W4A4 시 `input_global_scale` + `dynamic = "local"`.
2. **MXFP4 `e8m0` 지수 라운딩 불일치**:
   - 현재: `rtn.py`는 `ceil(log2)`, `packer.py`는 `round(log2)`.
   - 업스트림 (`compress_mx_scale`): **`127 + floor(log2(scale))`** + `scale_dtype = "torch.uint8"`.
3. **Symmetric INT 스케일 분모 차이 (INT4 기준 ~7.1% 편차)**:
   - 현재: `abs_max / qmax` (INT4 `7`, INT8 `127`).
   - 업스트림 (`calculate_qparams`): `abs_max / ((q_max - q_min) / 2)` (`[-8, 7]` 기준 `7.5` / `127.5`).
4. **W2A16 / W3A16 vLLM 미지원**:
   - vLLM `WNA16_SUPPORTED_BITS = [4, 8]` 고정 → 2·3비트 로드 시 `ValueError`. (`validator.py`도 error로 상향 필요)
5. **Track B `AWQModifier` 레시피 생성 버그 (`llm_compressor.py`)**:
   - `AWQModifier` 단독 출력 중 → `[AWQModifier(...), QuantizationModifier(config_groups=..., ignore=...)]` 체이닝 필요 + 대형 MoE/Hybrid용 `pipeline="sequential"`, `moe_calibrate_all_experts=True`.
6. **Triton 반올림 규칙 미세 차이 (`triton_rtn.py`)**:
   - 현재 half-away-from-zero vs PyTorch/`compressed-tensors` IEEE round-half-to-even(`rint`).

### B. 권고된 Targeted Hybrid 전략
| 컴포넌트 | 권고 전략 | 이유 / 코드 증감 |
|---|---|---|
| Schema & Config (`config_builder.py`, `validator.py`) | **`compressed-tensors` 직접 임포트** | 순수 PyTorch+Pydantic(경량), 수동 dict 조립 버그 제거 (~ -40줄) |
| Checkpoint Packing (`packer.py` Track A) | **`llm-compressor` 위임** | `model_free_ptq` / `oneshot(pipeline="sequential")` 위임으로 패킹 불일치 0% (~ -590줄) |
| Proxy 연산 (`rtn.py`, `triton_rtn.py`) | **독립 유지 + 수식 완전 정렬** | `fake_quantize`는 3~10배 느려 `SingleScratchBuffer` 비호환; CI 오라클 parity test 추가 (+120줄) |
| Observers (`mse_grid`) | **독립 유지 + 옵션 전달** | 내부 루프 속도 유지, 선택 시 `QuantizationArgs(observer="mse")` 전파 (+25줄) |
| Fused Layer 매핑 (`introspector.py`) | **vLLM 매핑 표 경량 벤더링** | `vllm` 무거운 의존성 없이 `packed_modules_mapping` 선언 표만 도입 (+60줄) |
| 탐색 코어 & Studio | **독립 유지** | End-to-End JSD + KV 캐시 VRAM + UI는 AutoAMQ 고유 영역 (+20줄) |

### C. 제안된 vLLM 지원 전용 `QuantSpec` 카탈로그
- **제거**: `w2a16_int_g64`, `w3a16_int_g128`
- **유지/추가**:
  - Unquantized: `bf16`, `fp16`
  - INT Weight-Only: `w4a16_int_g32`, `w4a16_int_g64`, `w4a16_int_g128`, `w4a16_asym_g128`, `w8a16_int_ch`
  - INT Weight+Act/Mixed: `w8a8_int8`, `w4a8_fp8`
  - FP: `w8a16_fp8`, `w8a8_fp8`, `fp8_block` (2D `[128, 128]`), `mxfp4`, `mxfp4a16`
  - *(보류)* `nvfp4`/`nvfp4a16` (`group_size=16` 고정)

## 3. 착수 전 확인 대기 사항
1. `NVFP4`/`NVFP4A16`: Blackwell opt-in 유지(안 A) vs `{32, 64, 128}` 엄격 규칙으로 제거(안 B).
2. `packer.py` (670줄): `llm-compressor` 완전 위임(안 A) vs 핵심 포맷 축소 유지(안 B).
3. `docs/autoamq_spec_v2.md`의 **단일 패키지 `autoamq` 전환**, **TPS-RBF → Ridge/Additive 교체**, **`BlockStreaming` Per-Layer Catcher 재설계**, **`triton_rtn.py` 격리 여부**를 헤드와 합의한 뒤 구현 착수.
