# AutoAMQ 유저(QA) 핸드오버 (`03_user.md`)

- **기존 대화**: `AutoAMQ 유저` (`1bf71ed4-22e7-4bcd-9130-5c57cd5193f5`)
- **원문 백업**: [raw/user.md](raw/user.md), [raw/spec.md](raw/spec.md)
- **역할**: Reviewer / QA (실제 파이썬 사용자 관점 E2E 실행 · CLI/API/Studio UX · vLLM 실전 호환성 검증)

## 1. 실증 평가 환경
- 격리 venv: `/tmp/autoamq-eval-venv` (Python 3.12 / `torch 2.16` / `transformers 5.27.1`).
- 5개 병렬 서브 에이전트로 **워크스페이스 파일 수정 없이** 실제 CLI · Python API · FastAPI · `pytest` 실행 검증 완료.

## 2. 영역별 실측 발견사항 (6대 영역)
| 영역 | 실측 결과 | 핵심 문제 |
|---|---|---|
| **전체 `pytest`** | **6 failed**, 110 passed, 11 skipped (63.3s) | `NameError`, JSD parity, format assertion, `TestClient` 30초 타임아웃 2건. CLI · 실제 HF 모델 · 실제 `vLLM`/`compressed-tensors` 통합 테스트 **0건** |
| **Python API & CLI UX** | 진입 장벽 매우 높음, 무음 실패 존재 | `import autoamq`가 `__version__`뿐인 빈 껍데기 (E2E에 8개 서브모듈 import 필요). `datasets` 미설치/오타 시 **경고 없이 6문장 하드코딩 코퍼스로 조용히 폴백**. `search`가 가중치 로드 후 토크나이저 부재로 크래시. `--plan` 연계 및 대칭 옵션 부재, 원시 traceback 노출. 제약 오타/충돌 침묵 무시 |
| **Introspect · Constraints · VRAM** | Llama/Qwen2 Dense 통과, 특수 모델 버그 다수 | `transformers 5.x` MoE Router 전면 누락, tied-weight `fingerprint` 영구 불일치, GPT-2 `kv_cache` 3배 오차, Mamba-2 `conv_state`/Chunked Prefill/`tp_size` 누락, 256-expert JSON 11~20 MB 비대화, `hub.merge_user_constraints()`가 Pydantic 검증 우회 |
| **RTN Proxy · Streaming · Search** | 알고리즘/메모리 핵심 결함 실증 | **TPS-RBF 특이행렬 폭발(`cond=5e20`, 고차원 Pearson `-0.08 ~ -0.43`)** → 음수 0-클램핑으로 우수 해(`w8a8_fp8`) Pareto 탈락. `BlockStreamingEvaluator`는 실제 HF `LlamaDecoderLayer`에서 즉시 크래시(`block_module(h_in)` 단일 인자). 비대칭 0-앵커 버그, FP4 8배 메모리 스파이크 |
| **Exporter (`compressed-tensors`)** | 실전 vLLM 로딩 시 다수 P0 비호환 | 비대칭 프리셋(`w2/w3`) `save_file` 즉시 크래시(non-contiguous ZP), NVFP4 `weight_global_scale` 역수 반전(~$8.7\times10^8$배 발산), `weight_shape` dtype(`int64` 필요), 3D MoE · tied `lm_head` · Track B 스크립트 비호환 |
| **Studio & 패키징** | UI 패키징 단절, 보안/동시성 미완성 | `web/dist` wheel 미포함(`GET /` 404), `GET /api/recipes/..%2F...` Path Traversal 실증, GPU 동시성 락(`Semaphore(1)`)·취소·`lifespan` 부재, TS↔Python 700줄 이중 구현 드리프트 |

## 3. `docs/autoamq_spec_v2.md`에 이미 반영된 내용 (Section 8 요약)
- **필수(Essential)로 추가 반영**:
  - 단일 패키지 `autoamq` + Optional Extras (`[torch]`, `[calib]`, `[vllm]`, `[studio]`) + `import autoamq` 파사드 + Fail-Fast CLI(가중치 로드 전 선검증, 무음 캘리브레이션 폴백 금지).
  - Config-first Introspect (TF 5.x non-`nn.Linear` MoE Router · 3D `.weight` · tied `fingerprint` 정규화) + Strict 제약 검증(`ValueError`) + Mamba-2 `conv_state` / Chunked Prefill / `tp_size`.
  - 비대칭 0-앵커링 · FP4 $O(1)$ 메모리 가드 · `with_kwargs=True` · 고정 프로브 Sensitivity · Locked 제외 Ridge/Additive Surrogate · NSGA-II Exact Archive.
  - `compressed-tensors` `QuantizationConfig` 검증 · `.contiguous()` · `int64 weight_shape` · 블랙리스트 보조 파일 복사.
  - Studio `Semaphore(1)` · 취소 · `lifespan` · 경로 보안 (Live 모드 단일화).
- **과설계 / 제거·이연으로 정리**:
  - 4-패키지 모노레포 분리, 빈 `recipes/` 파일 호스팅, `QuantPlan` 내 `co_assign_groups` 중복 직렬화, `per_expert` MoE, `weight_bits > 3` Prior Pruning 기본값, `B * L` 선형 Activation 공식.
  - TPS-RBF 폐기, `MLPSurrogatePredictor` 이연, 탐색용 `mse_grid` (`QuantSpec.clip_method`), 코어 `runtime.py` 내 `_SyntheticPlanModel`.
  - Track A 3-bit 커스텀/비캘리브레이션 NVFP4 수동 패킹, `BaseExporter` 동적 레지스트리, Track B 자동 실행 Python 스크립트.
  - Studio Static Zero-GPU TS 이중 구현(700줄 중복: `vramEstimator.ts`, `compressedTensorsExport.ts`, `rbfPredictor.ts`).

## 4. 개발 수정 후 QA 재검증 체크리스트
1. **기본 회귀**: `pytest` 전체 **0 failed** (기존 실패 6건 해소 + 타임아웃 제거).
2. **실전 E2E 테스트**: 소형 `LlamaForCausalLM` 기준 `BlockStreaming == Full-Model QDQ` 수치 동등성 + `import autoamq` 파사드 및 CLI `--plan` 연계 E2E 통과.
3. **Fail-Fast & UX**: `datasets` 미설치/오타 시 즉시 에러(또는 명시적 차단), 잘못된 제약/오타/`solution_id`/`--overwrite` 시 깔끔한 에러 메시지, 가중치 로드 전 토크나이저 검증.
4. **알고리즘 건전성**: Locked 컬럼 포함 환경에서 Surrogate가 폭발하지 않고 우수 해(`w8a8_fp8`)가 Pareto Archive에 보존됨을 확인.
5. **vLLM 호환성**: `compressed_tensors.QuantizationConfig.model_validate()` 역직렬화 + On-the-Fly QDQ ↔ 패킹·역양자화 오라클 parity 통과 + 보조 파일 복사 및 `weight_shape` `int64` 검증.
6. **Studio(활성화 시)**: wheel 내 `web/dist` 서빙 확인, Path Traversal 차단, `Semaphore(1)` 동시 요청 제어 확인.
