# AutoAMQ 헤드 — 정제된 대화 원문 백업

- **대화 제목**: `AutoAMQ 헤드`
- **Conversation ID**: `297d83bc-8cab-4847-89d2-d636b279a458`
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

## [Step 15] User
*2026-12-17T15:48:20Z*

레이어 하나만 가져와서 QDQ를 하고 hidden state를 통과시키는 방식이 확실한지 확인해 줘.

---

## [Step 18] Assistant
*2026-12-17T15:49:16Z*

결론부터 말씀드리면, **수학적으로는 100% 확실(전체 모델 QDQ forward와 동일)**하지만, **구현 방식에 따라 깨지거나 OOM이 나는 함정이 5가지** 있습니다. 특히 기존 명세서([autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md#L320-L339))에도 수정이 필요한 부분이 하나 보입니다.

---

### 1. 왜 수학적으로 확실한가? (성립 조건)

다음 두 조건을 지키면 **전체 모델에 QDQ를 걸어 한 번에 `model(input_ids)`를 돌린 것과 수치적으로 완전히 동일**합니다.

1. **단위는 개별 `Linear`가 아니라 `Decoder Block` (`model.layers[i]`) 1개**여야 합니다. (Attention, RoPE, Norm, Residual, MoE Router가 블록 내부에 묶여 있기 때문)
2. **각 후보 $m$의 양자화된 출력 $h_i^{(m)}$을 다음 블록 입력으로 끝까지 전파(Propagate)**해야 합니다:
   $$h_{i+1}^{(m)} = \text{Block}_i\!\left(h_i^{(m)};\, \text{QDQ}(W_i, \text{spec}_i^{(m)})\right)$$
   - Dense, MoE뿐 아니라 **Mamba/Hybrid**도 `use_cache=False`(calibration prefill)에서는 SSM 상태가 *레이어 간*이 아니라 *시퀀스 길이 $S$ 방향*으로만 흐르므로, 샘플 시퀀스 전체를 통과시키면 블록 단위 분할이 100% 정확합니다.
   - ⚠️ 반면 원본 FP16의 $h_i^{\text{ref}}$를 매 블록 입력으로 재사용하면 레이어 간 오차 누적(상호작용)이 사라지므로 AMQ 목적에 맞지 않습니다.

---

### 2. 실전 구현 시 반드시 잡아야 할 5가지 함정

#### ① 명세서의 "블록 단위 동일 `QuantSpec` 배치 병합" 가정은 실제로 거의 안 맞음
[autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md#L322-L336)에는 블록 `i`에서 동일 `QuantSpec` 후보끼리 배치 병합한다고 되어 있는데, 혼합 정밀도에서는 한 블록 안의 `qkv`, `o`, `gate_up`, `down`, `moe_w13`, `moe_w2` 조합이 후보마다 다르므로 **블록 전체 스펙 튜플이 같은 후보는 거의 없습니다.**
- **수정 방향**: 배치 병합에 집착할 필요 없이, **블록 `i`의 원본 BF16 가중치만 GPU에 1회 적재**하고 후보 $m=1\dots M$을 순회하며 각 선형 연산 직전에 On-the-Fly RTN QDQ를 즉석 수행하면 됩니다.
  - 70B(140 GB) × 20후보를 순회해도 GPU 메모리 대역폭(1~3 TB/s) 기준 QDQ 자체 연산은 전체 합산 **1~3초 수준**이라, 디스크/CPU 전송을 $M$배 줄이는 이득이 훨씬 큽니다.

#### ② 최신 모델의 Block `forward` 시그니처 차이 (가장 큰 구현 함정)
최근 `transformers` 모델은 `layer(hidden_states)`만으로 실행되지 않습니다.
- **RoPE / Mask**: Llama 3, Qwen2/3 등은 최상위 모델이 만든 `position_embeddings=(cos, sin)`을 넘겨야 하고, Gemma 2/3 등은 **레이어마다 Sliding Window Mask와 Local/Global RoPE가 다릅니다.**
- **Hybrid(Mamba + Attention)**: Attention 블록은 4D causal mask + RoPE를, Mamba 블록은 2D padding mask나 `cache_params`를 기대하며, 일부 MoE 블록은 `(hidden_states, router_logits)` 튜플을 반환합니다.
- **Cross-layer 의존 모델**: Zamba2처럼 블록 간 가중치를 공유하거나 초기 임베딩을 다시 주입하는 예외 아키텍처도 있습니다.

> **권장 해결책 — 2-Tier 실행 전략**
> - **Tier 1 — Resident Full-Model Mode (기본값)**: 원본 BF16 1벌이 단일/멀티 GPU VRAM에 들어가면 **블록을 쪼개지 않고 일반 `model(input_ids)`를 그대로 실행**하면서 각 모듈에 On-the-Fly QDQ Hook만 겁니다. HuggingFace의 모든 아키텍처 특수성을 코드 한 줄 안 짜고 100% 보장합니다.
> - **Tier 2 — Block Streaming Mode (VRAM 초과 대형 모델 전용)**: 블록 루프를 직접 돌리되, **원본 Reference Logits를 1회 추출할 때 각 블록 `i`에 실제로 전달된 `(args, kwargs)` 템플릿을 Pre-hook으로 캡처(Per-layer Catcher)**해 그대로 재사용합니다.

#### ③ $M$개 후보의 Hidden State 메모리 폭증
70B($H=8192$, BF16) 기준으로 후보 1개의 calibration hidden state 크기는 다음과 같습니다.
- `128 samples × 2048 tokens`: 후보 1개 = **4.0 GiB** → $M=20$ 동시 유지 시 **80 GiB**
- `16 samples × 2048 tokens`: 후보 1개 = **512 MiB** → $M=16$ 동시 유지 시 **8 GiB** (CPU pinned RAM에 여유롭게 적재)
- **해결책**: 가용 CPU RAM/VRAM에 맞춰 동시 평가 후보 수 `M_wave`(예: 4~16개)를 자동 청킹(Wave 실행)해야 OOM을 막을 수 있습니다.

#### ④ In-place 연산 오염 & 3D MoE Parameter
- 일부 블록이 `hidden_states += residual` 같은 in-place 연산을 수행하므로, 후보 간 초기 입력 텐서를 공유할 때 `.clone()`하지 않으면 앞 후보가 뒤 후보 입력을 오염시킵니다.
- 원본 `module.weight`를 절대 덮어쓰면 안 되며, 최신 MoE의 **3D Fused Expert `nn.Parameter`**(`experts.gate_up_proj` 등)는 `nn.Linear`가 아니므로 `Linear` 래퍼만으로는 잡히지 않습니다. → `nn.Linear`와 3D `nn.Parameter` 모두를 비파괴적으로 감싸는 Hook/`parametrize` 설계가 필요합니다.

#### ⑤ QDQ와 실제 vLLM 커널 간의 수치 정합성
- `W4A16`/`W8A16` INT 및 `W8A8_FP8`(`torch.float8_e4m3fn`)는 scale dtype과 rounding 규칙만 맞추면 실제 vLLM 결과와 거의 일치합니다.
- 다만 `NVFP4`(group-16 `FP8 E4M3` + global FP32 2단계 스케일)와 `MXFP4`(group-32 `E8M0` 2의 거듭제곱 스케일)는 **스케일 값 자체의 양자화까지 QDQ에 반영**해야 실제 배포 성능과 괴리가 생기지 않습니다.

---

### 정리

"블록 1개 적재 → On-the-Fly QDQ → hidden state 전파" 방식은 **원리적으로 확실하고 70B+ 모델에서 필수적인 전략**이지만, 처음부터 모든 모델에 블록 스트리밍을 강제하기보다:
1. **Tier 1 (GPU 상주 + Full-Model QDQ Hook)**을 기본으로 두고,
2. **Tier 2 (Per-layer Catcher + Wave 기반 Block Streaming)**를 VRAM 초과 시 자동 활성화하며,
3. **단위 테스트로 `Tier 1 출력 == Tier 2 출력` 수치 동일성(atol/rtol)을 검증**

하는 구조로 잡으면 가장 안전하고 간단합니다.

이 내용을 [autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md)의 Section 4.4에 바로 반영해 둘까요, 아니면 바로 Milestone 1 구현으로 넘어갈까요?

---

## [Step 19] User
*2026-12-17T15:55:46Z*

배치 병합이라는 게 뭐지? 그리고 네가 말한 것처럼 원본 BF16 가중지만 적재해서 온더플라이 RTN QDQ 즉석 수행 후 양자화하는 게 원래 방식 아니었나? 2번 같은 경우에는 Transformers 모델을 로드할 때 offload를 설정할 수 있잖아. 이거 기반으로 동적으로 변경하는 게 좋을 것 같은데? 아니면 그냥 티어 2만 해도 될 것 같아. 일단 지금은 티어 2만 하는 걸로 하자. 3번 같은 경우에는 일단 지금 복잡하니까 청킹은 고정시키는 게 나을 것 같고. 4번은 뭔 소린지 이해가 잘 안 되네. 5번은 확인해야 되고. 일단 명세서 아래에 autoamq_spec v2로 작성해 줘.

---

## [Step 22] Assistant
*2026-12-17T15:57:25Z*

질문하신 항목들을 먼저 간단히 정리해 드리고, 결정하신 내용을 반영한 v2 명세서를 [autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md)에 작성했습니다.

---

### 1. "배치 병합"이란 무엇이었나?
- **원래 생각하신 방식이 맞습니다.** 원본 BF16 블록 1개를 GPU에 올려두고, 각 후보마다 즉석에서 On-the-Fly RTN QDQ 후 forward하는 것이 정석입니다.
- v1([autoamq_spec.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec.md#L322))에 적혀 있던 "동일 `QuantSpec` 후보끼리 배치 병합"은 *후보 A와 B가 블록 `i` 전체에서 똑같은 비트 설정을 골랐다면 QDQ를 1번만 하고 `torch.cat([h_A, h_B], dim=0)`으로 묶어 돌리자*는 최적화 아이디어였는데, 블록 내부 모듈마다 비트가 다른 혼합 정밀도에서는 거의 일치하지 않으므로 **v2에서 깔끔하게 제거**했습니다.

### 2. `transformers` offload vs Tier 2 단일 경로
- 참고로 `transformers`의 `device_map` / CPU·Disk offload는 `model(input_ids)`를 후보 $M$번 돌릴 때마다 **전체 모델을 디스크/CPU에서 $M$번 반복 로드**합니다. 반면 **Tier 2(Block-wise Streaming)**는 블록 `i`를 **1회만 GPU에 올리고** 후보들을 다 통과시킨 뒤 넘어가므로 I/O가 훨씬 적습니다.
- 말씀하신 대로 v2에서는 **Tier 2(Block-wise Streaming + Per-Layer Catcher) 단일 경로**로 단순화했고, `transformers`/`accelerate` 동적 오프로드 연동은 향후 확장 항목으로 뺐습니다.

### 3. 고정 청킹 (`candidate_wave_size`)
- 동적 RAM 계산 대신 고정 설정값 `candidate_wave_size`(예: 기본 `8`)로 후보를 나누어 실행하도록 v2에 반영했습니다.

### 4. 4번 항목 쉽게 풀어서 설명 (PyTorch 구현 시 자주 터지는 버그 3가지)
1. **In-place 연산 오염 (`h0.clone()` 필요)**:
   - 모든 후보가 Block 0에 들어가기 전 시작 입력 `h0 = embed_tokens(input_ids)`는 같습니다.
   - 만약 복사 없이 `[h0, h0, ...]`을 그대로 넘겼는데 Block 0 안에서 `hidden_states += residual` 같은 in-place 연산이 일어나면, **후보 1을 돌릴 때 `h0` 원본 메모리 자체가 바뀌어서 후보 2가 망가진 입력을 받게 됩니다.**
   - 해결: Wave 시작 시 후보마다 `h0.clone()`으로 독립 복사본을 만들어 넘깁니다.
2. **원본 BF16 가중치 훼손 금지**:
   - QDQ를 적용할 때 `layer.weight.data = qdq(layer.weight)`처럼 덮어쓰면 원본 BF16이 영구적으로 손상되어 다음 후보(예: 더 높은 비트인 FP8/BF16) 평가가 망가집니다.
   - 해결: 원본 `weight`는 절대 수정하지 않고, 연산 순간에만 임시 QDQ 텐서를 만들어 쓰고 바로 버립니다.
3. **MoE의 3D `nn.Parameter` 누락 문제**:
   - 일반 레이어는 `nn.Linear`라서 `isinstance(m, nn.Linear)`로 잡히지만, 최신 `transformers`의 일부 MoE 구현은 128개 expert 가중치를 `nn.Linear`가 아니라 **하나의 3차원 `nn.Parameter` 텐서 `(num_experts, out, in)`**로 들고 있다가 `forward()`에서 `torch.bmm` 등으로 직접 곱합니다.
   - `nn.Linear`에만 Hook을 걸면 이런 MoE expert가 양자화를 안 타고 그대로 통과하므로, `nn.Linear`와 3D `nn.Parameter`를 함께 감싸는 비파괴적 Hook이 필요합니다.

### 5. QDQ ↔ vLLM 수치 정합성 검증
- v2 명세서의 **Section 4.4 (4)** 및 **M2/M3 완료 검증 기준(DoD)**에 INT(`W2~W8`), `FP8`, `NVFP4`(2단계 `fp8_e4m3`+`fp32` 스케일), `MXFP4`(`E8M0` 스케일) 각각의 **스케일 양자화 포함 QDQ 구현 및 `compressed-tensors` 역양자화 결과와의 수치 일치 검증 테스트**를 필수 항목으로 명문화했습니다.

---

작성된 명세서: [autoamq_spec_v2.md](file:///home/woo/project/AutoAMQ/docs/autoamq_spec_v2.md)

내용 확인해 보시고 괜찮으시면 **M1 (`autoamq-core` 스캐폴딩 + IR + Introspector + ConstraintEngine + VRAM 계산기)** 또는 **5번 QDQ 수치 정합성 프로토타입 검증** 중 원하시는 쪽부터 바로 시작하겠습니다.

---
