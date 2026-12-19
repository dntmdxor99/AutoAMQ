# AutoAMQ 헤드 핸드오버 (`01_head.md`)

- **기존 대화**: `AutoAMQ 헤드` (`297d83bc-8cab-4847-89d2-d636b279a458`)
- **원문 백업**: [raw/head.md](raw/head.md), [raw/spec.md](raw/spec.md)
- **역할**: Coordinator (방향성 · 아키텍처 의사결정 · 우선순위 조율 · 개발/유저 태스크 분배)

## 1. 핵심 검증 결과: 블록 단위 On-the-Fly RTN QDQ의 수학적 타당성
- **결론**: 아래 두 조건을 만족하면 전체 모델에 QDQ를 걸어 한 번에 `model(input_ids)`를 실행한 것과 **수치적으로 동일**.
  1. 단위는 개별 `Linear`가 아니라 **`Decoder Block` (`model.layers[i]`) 1개** (Attention, RoPE, Norm, Residual, MoE Router 포함).
  2. 각 후보 $m$의 양자화된 출력 $h_i^{(m)}$을 다음 블록 입력으로 끝까지 전파:
     $$h_{i+1}^{(m)} = \text{Block}_i(h_i^{(m)};\, \text{QDQ}(W_i, \text{spec}_i^{(m)}))$$
     - Dense, MoE뿐 아니라 **Mamba/Hybrid**도 `use_cache=False` (calibration prefill)에서는 SSM 상태가 시퀀스 방향으로만 흐르므로 블록 분할 성립.
     - 반대로 원본 FP16 $h_i^{\text{ref}}$를 매 블록 입력으로 재사용하면 레이어 간 오차 상호작용이 사라지므로 부적합.

## 2. 도출된 실전 함정 5가지 & `autoamq_spec_v2.md` 반영 내용
| # | v1에서 발견된 함정 | v2 확정 해결책 (`docs/autoamq_spec_v2.md`) |
|---|---|---|
| 1 | 블록 단위 동일 `QuantSpec` 배치 병합 가정은 혼합 정밀도에서 거의 일치하지 않음 | **배치 병합 제거**. 블록 `i` 원본 BF16 1회 적재 후 후보 $m$마다 즉석 RTN QDQ 수행 |
| 2 | 최신 `transformers` 블록 시그니처 차이 (`position_embeddings`, sliding window mask, Hybrid Mamba+Attn, Zamba2 등) / `device_map` 오프로드는 후보 수만큼 전체 모델 반복 로드 | **Tier 2 (Block-wise Streaming) 단일 경로 + Per-Layer Catcher**: Reference 추출 1회 시 블록별 `(args, kwargs)` 템플릿을 Pre-hook으로 캡처해 재사용 (`accelerate`/동적 오프로드는 v2.1+ 이연) |
| 3 | $M$개 후보의 Hidden State 메모리 폭증 (70B, 128×2048 기준 후보당 4.0 GiB) | 동적 RAM 프로빙 대신 **고정 `candidate_wave_size`** (예: 기본 `8`)로 Wave 분할 실행 |
| 4 | ① In-place 연산 오염 ② 원본 BF16 `weight` 덮어쓰기 ③ MoE 3D `nn.Parameter` 누락 | ① Wave 시작 시 후보별 `h0.clone()` ② 임시 QDQ 텐서만 생성 후 즉시 폐기 ③ `nn.Linear` + 3D `nn.Parameter` 통합 비파괴 Hook |
| 5 | QDQ 프록시와 실제 vLLM `compressed-tensors` 역양자화 간 스케일/라운딩 편차 위험 | **Section 4.4 (4) 및 M2/M3 DoD에 수치 정합성 검증 필수화** (INT `W2~W8`, FP8, NVFP4, MXFP4 스케일 양자화 포함 대조) |

## 3. 헤드(Coordinator)의 즉시 챙길 과제
1. **`개발`·`유저` 결과 간 충돌 해소 및 최종 범위 확정**:
   - `개발` 채팅에는 `proxy/triton_rtn.py` (464줄)가 추가되어 있으나, `docs/autoamq_spec_v2.md`에는 Triton이 Out-of-Scope/v2.1+ 플러그인으로 기록됨 → 유지/격리 여부 확정.
   - `개발` 최신 보고의 **미결 의사결정 2건** (`NVFP4`/`NVFP4A16` opt-in 유지 vs 제거, Track A `packer.py`의 `llm-compressor` 완전 위임 vs 축소 유지)에 대한 방향을 사용자와 확정.
   - 4-패키지 → 단일 패키지 `autoamq` 리팩토링과 P0 버그/업스트림 불일치 6건 수정의 실행 순서 결정.
2. **작업 배분 및 게이트 설정**:
   - `AutoAMQ 개발`에 단계별 구현 태스크 지시 (배포 환경/Docker/CI 설정 금지 원칙 유지).
   - `AutoAMQ 유저`에 각 마일스톤별 E2E 검증 기준(깨진 `pytest` 6건, `BlockStreaming` ↔ Full-Model QDQ 동등성, `compressed_tensors.QuantizationConfig` 역직렬화 및 수치 parity, Python API/CLI UX) 부여.
3. **명세서 단일화 유지**: 확정된 의사결정을 `docs/autoamq_spec_v2.md`와 `docs/handover/00_context.md`에 지속 동기화.
