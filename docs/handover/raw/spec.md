# AutoAMQ 명세서 — 정제된 대화 원문 백업

- **대화 제목**: `AutoAMQ 명세서`
- **Conversation ID**: `7af2ed73-1fde-419e-9230-220963b410cc`
- **추출 시각**: 2026-12-19 01:24:26 UTC
- **비고**: 시스템 메시지, `thinking`, 툴 호출(`tool_calls`/`GENERIC`) JSON 노이즈를 제거하고 사용자 발화와 어시스턴트 최종 응답만 추출함.

---

## [Step 0] User
*2026-12-17T12:48:54Z*

https://github.com/dntmdxor99/AutoAMQ

---

## [Step 5] Assistant
*2026-12-17T12:49:12Z*

What would you like me to do with `https://github.com/dntmdxor99/AutoAMQ`?

For example, I can:
- Clone the repository into a local project directory and explore or explain the codebase
- Review the architecture, code quality, or specific files/issues
- Help set up the environment, run tests, or make changes/add features

Let me know what you'd like to focus on (and if the repo is private, whether you already have GitHub CLI / SSH access configured).

---

## [Step 6] User
*2026-12-17T12:50:24Z*

혹시 AMQ라는 논문 알아? 내가 쓴 논문인데, 내가 이거를 조금 더 고도화해서 실제 양자화 라이브러리에 패치까지 적용을 하고 싶거든. 혹은 이거를 고도화해서 내 개인 라이브러리를 만들어서 좀 남들한테 공유를 하던가 하고 싶어. 네가 이 논문을 읽고 어떤 식으로 디자인하면 좋을지 생각해 줘. 그리고 추가로 나는 개인적으로 UI로 들어온 모델의 모습까지 보고 거기에 몇 비트를 할당할지도 설정할 수 있으면 좋겠다는 생각이 들어. 한번 좀 생각 좀 많이 해 봐.

---

## [Step 21] Assistant
*2026-12-17T12:51:25Z*

EMNLP 2025에 발표하신 **AMQ (*Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models*)** 논문과 구현체(`dlwns147/amq`) 내용을 바탕으로, **실전 라이브러리화 + 기존 생태계 패치 + 인터랙티브 UI 스튜디오**까지 아우르는 설계안을 정리해 보았습니다.

---

## 1. 전략적 포지셔닝: "패치 vs 개인 라이브러리" — 둘 다 잡는 구조

현재 2025~2026년 LLM 양자화 생태계를 보면 흥미로운 비대칭이 있습니다.

- **실행·직렬화 인프라는 이미 성숙함**:
  - `llm-compressor` + `compressed-tensors` (vLLM/SGLang 네이티브 mixed-precision 서빙)
  - `GPTQModel` (`dynamic={regex: {"bits": ...}}` 기반 레이어별 비트 할당)
  - `llama.cpp` (`--tensor-type` + `imatrix` 기반 텐서별 GGUF 혼합 양자화)
  - `TorchAO` / `HQQ`
- **정작 "어떤 레이어에 몇 비트를 줄지" 찾는 엔진은 여전히 빈약함**:
  - 대부분 수동 정규식, 고정 프리셋(`Q4_K_M`), 단순 layer-wise MSE 합산(레이어 간 상호작용 무시)에 머물러 있거나, Unsloth Dynamic GGUF처럼 레시피 생성 로직이 휴리스틱/비공개에 가깝습니다.

반면 **AMQ의 핵심 강점**은 ① Quantization Proxy로 탐색 비용을 분리하고, ② JSD + Surrogate Quality Predictor(RBF/MLP) + NSGA-II로 **레이어 간 상호작용을 반영한 Pareto Frontier 전체**를 한 번에 찾는다는 점입니다.

따라서 **AutoAMQ를 직접 양자화 커널까지 다 만드는 모놀리식 라이브러리가 아니라, "Mixed-Precision Bit-Allocation Compiler & Studio"로 설계**하는 것이 가장 강력합니다.

```text
[HF / Local Model]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                    AutoAMQ Core Engine                   │
│  1. Model Graph Introspector (Dense / MoE / VLM 자동 파싱) │
│  2. Constraint & Pruning Engine (Sensitivity + 유저 Lock) │
│  3. Proxy Evaluator (Low-VRAM Streaming Weight Swap)     │
│  4. Surrogate Predictor + NSGA-II Iterative Search       │
└───────────────────────────┬──────────────────────────────┘
                            │  Universal IR: `QuantPlan` (JSON)
            ┌───────────────┴───────────────┐
            ▼                               ▼
┌───────────────────────┐       ┌──────────────────────────┐
│   AutoAMQ Studio UI   │◄─────►│     Backend Exporters    │
│  - 모델 구조/히트맵 뷰  │       │  - llm-compressor (vLLM) │
│  - Pareto 슬라이더     │       │  - GPTQModel (`dynamic`) │
│  - 수동 비트 편집/Lock │       │  - llama.cpp (`--tensor- │
│  - Predictor 실시간예측 │       │    type` GGUF CLI)       │
└───────────────────────┘       │  - HQQ / TorchAO / AWQ   │
                                └──────────────────────────┘
```

**이 구조의 장점**:
1. **독립 라이브러리(`autoamq`)로 즉시 배포 가능**: "모델 하나 넣으면 vLLM/GPTQ/GGUF용 최적 mixed-precision 레시피를 뽑아주고 시각화까지 해주는 도구"는 연구자·실무자·로컬 LLM 유저 모두에게 명확한 가치가 있습니다.
2. **기존 라이브러리 패치(PR)로 확장 용이**: 핵심 탐색기와 `QuantPlan` IR이 백엔드와 분리되어 있으므로, 추후 `llm-compressor`의 `Modifier`/`Planner`나 `GPTQModel`의 `auto_dynamic` 플러그인으로 그대로 이식할 수 있습니다.

---

## 2. 논문(AMQ) → 실전 라이브러리(AutoAMQ) 5가지 고도화 포인트

논문 코드를 실전 오픈소스 제품으로 끌어올릴 때 가장 임팩트가 큰 업그레이드 지점들입니다.

### ① Backend-Aware Search Space (정수 비트 → 실제 포맷/커널 카탈로그)
- 논문에서는 `{2, 3, 4}` 같은 추상 비트 집합이 중심이지만, 실제 백엔드마다 지원 포맷과 오버헤드가 다릅니다.
- Search space의 선택지를 **`QuantOption(id, bits, group_size, format, effective_bpw, latency_cost)`** 객체로 추상화하세요.
  - 예: `vLLM/Marlin` 프로필 → `{W4A16_g128, W4A16_g64, W8A16, FP8, NVFP4, BF16}`
  - 예: `llama.cpp` 프로필 → `{IQ2_XXS, Q2_K, Q3_K_S, Q3_K_M, Q4_K_M, Q6_K, Q8_0}`
- 이렇게 하면 **Proxy는 빠르고 통일된 방식(예: HQQ/RTN + scale 보정)으로 평가**하되, 각 후보의 메모리 비용과 탐색 공간은 **실제 배포 백엔드에 정확히 맞물리게** 됩니다.

### ② 아키텍처 일반화 (Dense LLM → MoE, VLM, Hybrid)
- Llama/Qwen2 계열 하드코딩을 제거하고, PyTorch `nn.Module` 트리를 분석하는 **Model Introspector**를 둡니다.
- 각 `nn.Linear`를 자동 태깅: `layer_idx`, `block_type` (`attention`, `mlp`, `moe_router`, `moe_expert`, `vision`, `projector`, `embed`, `lm_head`), `param_count`, `shape`.
- **Granularity(탐색 단위) 추상화**:
  - `per-linear`: 기본 AMQ 방식 (`q/k/v/o/gate/up/down` 개별 할당)
  - `per-group`: MoE처럼 레이어 수가 수천 개인 모델에서는 `routed_experts`를 레이어/그룹 단위로 묶고 `router`/`shared_expert`는 고비트 고정하여 탐색 차원 폭발을 방지
  - `per-block`: 초고속 탐색 모드

### ③ Constraint Engine (Prior Knowledge Pruning의 일반화)
- 논문의 "민감 레이어 상위 고정(Search Space Pruning)"을 **일반 제약 조건 엔진**으로 확장합니다.
- 모든 레이어에 대해 `Constraint(mode: free | locked | range | skip, allowed_options)`를 지원하면:
  - 자동 프루닝 규칙(예: 첫/마지막 레이어 4bit 이상, MoE router 8bit 고정)과
  - **UI에서 유저가 직접 걸어둔 Lock/범위 제약**을 완전히 동일한 코드 경로로 처리할 수 있습니다.

### ④ 실전 목적함수 & 저VRAM 스트리밍 평가
- **목적함수 확장**: 단순 평균 비트(avg bpw) 대신 **실제 VRAM 예산 계산기**(Weights + KV Cache @ target context length + activation overhead)를 제공하여 *"24GB GPU, 16K 컨텍스트에 맞춰 최적화"* 같은 UX를 구현합니다. 선택적으로 3번째 목적함수에 **Kernel Latency LUT**를 넣을 수 있습니다.
- **대형 모델(32B~70B+) 지원**: 후보 비트별 Proxy weight를 전부 GPU에 상주시키지 않고, CPU pinned memory 또는 `safetensors` mmap에 캐싱한 뒤 평가 시 레이어 단위로 스트리밍 교체하면 **단일 24GB~48GB GPU에서도 대형 모델 탐색**이 가능해집니다.
- **도메인 Calibration 지원**: 기본 WikiText 외에 유저가 자기 데이터셋(코딩, 한국어, 사내 QA 등)을 넣으면 그 분포에 맞춘 JSD로 최적화합니다.

### ⑤ Universal IR (`QuantPlan`) — 레시피 공유 생태계
탐색 결과와 UI 상태를 하나의 표준 JSON 스키마(`QuantPlan`)로 정의합니다.

```json
{
  "schema_version": "1.0",
  "model_id": "Qwen/Qwen3-8B",
  "target_backend": "gptqmodel_marlin",
  "constraints": {
    "model.layers.0.*": {"lock": "w4_g128"},
    "lm_head": {"skip": true}
  },
  "sensitivity": { "model.layers.0.self_attn.q_proj": 0.142 },
  "pareto_frontier": [
    {
      "id": "p_12",
      "avg_bits": 3.24,
      "size_gb": 3.41,
      "pred_jsd": 0.0182,
      "exact_ppl": 6.42,
      "assignments": { "model.layers.0.self_attn.q_proj": "w4_g128" }
    }
  ]
}
```
이 파일만 있으면 **수 시간 걸린 탐색 결과를 팀원이나 Hugging Face에 몇 KB짜리 JSON으로 공유**하고, 다른 사람이 UI로 열어 수정하거나 자기 백엔드로 바로 양자화할 수 있습니다.

---

## 3. 인터랙티브 UI 설계: "AutoAMQ Studio"

단순히 모델 구조를 보여주고 비트를 찍는 툴을 넘어, **AMQ 논문 알고리즘(Sensitivity + Quality Predictor + Pareto Frontier)이 UI와 실시간으로 결합**될 때 다른 툴이 따라올 수 없는 킬러 UX가 나옵니다.

### 화면 레이아웃 (3-Pane Studio)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ [Model: Llama-3.1-8B] [Backend: vLLM/Marlin ▼] [Target: 24GB GPU 16K]   │
│ [▶ Run AMQ Search]  [🔄 Re-optimize Unlocked]  [✓ Verify Exact] [Export]│
├──────────────────────────────────────────┬──────────────────────────────┤
│  LEFT/CENTER: Model Visualizer & Editor  │  RIGHT TOP: Pareto Frontier  │
│  [Matrix Heatmap] [Graph View] [Tree]    │    Quality (JSD / PPL)       │
│                                          │     ▲  ●                     │
│        q   k   v   o  gate  up  down     │     │    ●  ★ (Selected)     │
│  Emb  [      8b 🔒                ]      │     │       ●   ●            │
│  L00  [4b][4b][4b][4b][4b][4b][8b🔒]     │     │             ●          │
│  L01  [3b][4b][3b][4b][3b][3b][4b]       │     └──────────┬──────────►  │
│  L02  [3b][3b][2b][3b][2b][2b][4b]       │            VRAM 8GB   Size   │
│  ...  (클릭/드래그 다중선택, 열/행 일괄)   │  [====●========] Bit Slider  │
│  L31  [4b][4b][4b][4b][4b][4b][4b]       ├──────────────────────────────┤
│  Head [      BF16 🔒              ]      │  RIGHT BOTTOM: Inspector     │
│                                          │  Selected: L02.mlp.down_proj │
│  Overlay: [● Bit Colors] [○ Sensitivity] │  Shape: 4096×14336 (58.7M)   │
│           [○ Param Size] [○ Diff vs Base]│  Sensitivity (JSD): 0.089 🔥 │
│                                          │  Bit: [2b][3b][●4b][8b][FP16]│
│                                          │  [🔒 Lock] [Range: 3b ~ 4b]  │
│                                          │  ── Live What-If Predictor ─ │
│                                          │  Size: 4.12 → 4.18 GB (+60M) │
│                                          │  Pred ΔJSD: -0.0041 (효율 상) │
└──────────────────────────────────────────┴──────────────────────────────┘
```

### 핵심 UI 기능 5가지

1. **2가지 모델 뷰 전환 (Matrix Heatmap + Expandable Graph View)**
   - **Matrix Heatmap View (메인 작업용)**: LLM은 보통 32~80개 레이어가 반복되므로 Netron식 전체 노드 그래프는 한눈에 편집하기 어렵습니다. 행=레이어(`L0~LN`), 열=프로젝션(`q/k/v/o/gate/up/down`, MoE는 `router/experts`) 격자로 보여주면 패턴이 즉각 보입니다.
     - 행 헤더 클릭 → 특정 레이어 전체 선택 / 열 헤더 클릭 → *"모든 `down_proj`만 4bit로 올리기"* 1클릭 가능 / 드래그로 범위 선택.
   - **Expandable Graph View (구조 탐색용)**: 모델의 전체 모습을 `Embedding → [Decoder Block × N] → Norm → LM Head` 매크로 그래프로 보여주고, 블록을 클릭하면 내부 Attention/MLP/Residual 연결 그래프가 펼쳐지면서 각 노드에 파라미터 비중과 할당 비트가 색으로 표시됩니다. (VLM일 경우 Vision Tower → Projector → LLM 연결이 한눈에 보임)

2. **Pareto Frontier 인터랙티브 슬라이더 (AMQ만의 시그니처)**
   - 탐색이 끝나면 우측 차트에 Pareto 최적해들이 찍히고, 세로 점선으로 GPU VRAM 경계(예: 8GB, 12GB, 16GB, 24GB)가 표시됩니다.
   - 슬라이더를 좌우로 밀거나 점을 클릭하면 **좌측 모델 전체의 비트 색상이 실시간으로 애니메이션처럼 변화**합니다. 사용자는 *"용량을 줄일 때 어떤 레이어부터 2비트로 내려가는지"* 직관적으로 이해할 수 있습니다.

3. **Surrogate Predictor 기반 "실시간 What-If 피드백" (논문 × UI 시너지)**
   - 유저가 수동으로 몇 개 레이어의 비트를 바꾸면, 매번 GPU forward를 돌릴 필요 없이 **AMQ가 이미 학습해 둔 RBF/MLP Quality Predictor가 10ms 이내에 예상 품질 변화(ΔJSD / ΔPPL)와 용량 변화(ΔMB)를 실시간으로 표시**해 줍니다.
   - *"이 변경이 실제 맞는지 확인하고 싶다"*면 `[✓ Verify Exact]` 버튼으로 실제 Calibration 셋 1회 평가를 돌려 점수로 확정하고, 그 결과를 Predictor 학습 데이터에 다시 추가(Online Update)할 수도 있습니다.

4. **Human-in-the-Loop Re-optimization**
   - 유저가 도메인 지식이나 감으로 특정 레이어들을 `🔒 Lock` 하거나 `Range(3~4bit)`로 묶은 뒤 `[🔄 Re-optimize Unlocked]`를 누르면, AMQ가 **고정된 레이어 조건을 지킨 상태에서 나머지 레이어만 다시 NSGA-II 탐색**하여 목표 용량에 딱 맞춥니다.

5. **1-Click Export & 실행 코드 생성**
   - 완성된 비트 배치를 탭으로 즉시 변환:
     - `llm-compressor` Python/YAML 레시피 (`compressed-tensors`)
     - `GPTQModel` `dynamic={...}` 코드 스니펫
     - `llama.cpp` `llama-quantize --tensor-type ...` 쉘 스크립트
     - `QuantPlan.json` (재현 및 공유용)

---

## 4. 구현 기술 스택 및 아키텍처 제안

오픈소스로 배포했을 때 **설치가 간편하고(`pip install autoamq`) 원격 GPU 서버에서도 바로 쓸 수 있게** 설계하는 것이 중요합니다.

- **Core Library (`autoamq/`)**: Python + PyTorch + `transformers` / `accelerate` / `safetensors`
  - `autoamq/introspect/`: 모델 구조 자동 분석, 모듈 태깅, 파라미터/VRAM 계산기
  - `autoamq/proxy/`: 비트별 사전 양자화 캐시 (HQQ / RTN 등) 및 저VRAM 레이어 스와퍼
  - `autoamq/search/`: Sensitivity 분석(JSD), Constraint Engine, Quality Predictor(RBF/MLP), NSGA-II 탐색기
  - `autoamq/ir/`: `QuantPlan` Pydantic 스키마, 직렬화/역직렬화
  - `autoamq/backends/`: `gptqmodel`, `llm_compressor`, `llamacpp`, `hqq` 어댑터 (선택적 의존성 `pip install autoamq[gptq]`, `[vllm]`)
- **UI Studio (`autoamq/studio/`)**:
  - **Backend**: `FastAPI` + `WebSocket` (탐색 진행률, 세대별 Pareto 점 업데이트, 실시간 Predictor 추론 스트리밍)
  - **Frontend**: `React + TypeScript + Vite`로 개발 후 정적 빌드(`dist/`)를 Python 패키지 안에 포함
    - Heatmap/Matrix: HTML Canvas 또는 가상화 Grid (70B/MoE처럼 레이어가 많아도 60fps)
    - Graph View: `React Flow` (`@xyflow/react`)
    - Pareto Chart: `ECharts` 또는 `Plotly.js`
  - **실행 경험**:
    ```bash
    pip install autoamq
    autoamq studio --model Qwen/Qwen3-8B --port 7860
    ```
    SSH 원격 서버라면 포트 포워딩만으로 로컬 브라우저에서 쾌적하게 조작 가능합니다.
  - **홍보용 팁**: 프론트엔드에 `QuantPlan.json` 읽기 전용 모드를 넣어 **GitHub Pages나 Hugging Face Spaces에 데모**를 띄워두면, GPU가 없는 사람도 Llama/Qwen/DeepSeek의 AMQ 결과를 브라우저에서 직접 만져볼 수 있어 프로젝트 주목도가 크게 올라갑니다.

---

## 5. 기존 양자화 라이브러리 패치(PR) 우선순위 추천

실제 외부 라이브러리에 기여까지 생각하신다면, 아래 순서가 가성비와 임팩트 면에서 가장 좋습니다.

1. **1순위 — `GPTQModel` (빠른 통합 & 즉각적 효용)**
   - 이미 `dynamic` regex 딕셔너리 인터페이스가 완벽히 있어서, `AutoAMQ`가 출력한 `QuantPlan`을 `dynamic` dict로 변환하는 브릿지가 매우 깔끔합니다.
2. **2순위 — `llm-compressor` (`compressed-tensors` / vLLM 생태계, 프로덕션 임팩트 최강)**
   - 최근 `HIGGS` 같은 mixed-precision allocator가 들어오고 있어서, AMQ를 **AutoML 기반 Bit-Allocation Planner / Modifier**로 제안할 명분이 아주 좋습니다. vLLM/SGLang으로 바로 서빙되는 점이 큰 무기입니다.
3. **3순위 — `llama.cpp` (커뮤니티 파급력 최강)**
   - `llama.cpp` C++ 코어를 직접 고치기보다, `llama-quantize --tensor-type` 조합을 AMQ로 자동 생성해 주는 파이썬 도구/연동기로 내놓는 편이 유지보수도 쉽고 로컬 LLM 커뮤니티 반응이 가장 뜨겁습니다.

---

## 6. 단계별 개발 로드맵 (MVP → Full Release)

- **Phase 1 (Core Refactor & IR)**: 기존 `dlwns147/amq` 코드를 모듈화하여 `ModelIntrospector`, `QuantPlan` JSON IR, `ConstraintEngine` 구축 + 단일 백엔드(`GPTQModel` 또는 `HQQ`) 연동
- **Phase 2 (AutoAMQ Studio MVP)**: `FastAPI + React`로 **모델 로딩 → Matrix Heatmap + Graph View → 수동 비트 편집/Lock → Export** 먼저 완성 (탐색 없이도 "모델 시각화 + mixed-precision 설정기"로 바로 동작!)
- **Phase 3 (AMQ Search + Live Predictor 연동)**: UI에서 `[Run AMQ Search]` 실행, WebSocket으로 Pareto Frontier 실시간 그리기, 수동 수정 시 Quality Predictor What-If 예측 & Re-optimize 연결
- **Phase 4 (Scale & Ecosystem)**: MoE/VLM 지원, 저VRAM 스트리밍 평가, `llm-compressor` / `llama.cpp` 어댑터 확장 및 업스트림 PR

---

혹시 지금 구상하시는 방향에 대해 몇 가지 여쭤보고 싶습니다:
1. 처음에 보내주신 `https://github.com/dntmdxor99/AutoAMQ` 레포에 이미 어느 정도 코드나 초안이 올라가 있나요? (비공개 레포라 제가 아직 내용은 못 보았습니다.)
2. **1순위로 붙이고 싶은 타겟 양자화 라이브러리/런타임**이 있으신가요? (예: `llm-compressor`/vLLM, `GPTQModel`, `llama.cpp` GGUF, `HQQ`, `TorchAO` 등)
3. 당장 시작한다면 **아키텍처 상세 설계서 작성**, **MVP 백엔드(Core + IR) 스캐폴딩**, **UI Studio 프로토타입 먼저 시각화** 중 어느 쪽부터 파고들어 보고 싶으신가요?

---

## [Step 22] User
*2026-12-17T14:12:48Z*

코어 엔진, 스튜디오 UI, 백엔드 익스포저를 따로 분리해야 한다는 점에 적극적으로 동감합니다. 고도화를 위해 HQQ는 제외해야 하는데, MOE나 Mamba 같은 모델을 모두 지원하려면 RTN 방식만 가능하기 때문입니다. 이제 2, 3, 4비트 외에도 W4A16 같은 포맷도 지원해야 한다고 생각합니다. RTN 양자화는 온더플라이 방식으로 처리해야 하며, 모든 것을 CPU에 두는 것은 모델 사이즈가 커질수록 불가능합니다. 컨스트레인트 엔진은 말씀하신 대로 구현하면 될 것 같고, 실제 VLM 예상 계산기도 중요합니다. 말씀하신 것처럼 레시피 공유 생태계를 하나로 묶어서 공유하고, 이를 통해 스튜디오를 만들어 볼 수 있게 하는 것은 매우 좋은 방향인 것 같습니다.

---

## [Step 23] Assistant
*2026-12-17T14:12:48Z*

말씀하신 방향이 정말 명확하고, 실전 대형 모델 양자화의 병목을 정확히 짚으셨습니다.

특히 **① HQQ를 빼고 On-the-fly RTN으로 통일**하여 MoE·Mamba·Hybrid·VLM까지 아키텍처 제약을 없애는 판단과, **② 가중치 사본을 CPU에 쌓지 않고 온더플라이로 처리**하는 설계는 70B~수백B 모델 시대에 필수적인 결정입니다.

확정해 주신 방향을 반영해 **AutoAMQ의 구체적인 시스템 아키텍처(v1.0 Blueprint)**를 4개 축으로 정교화해 보았습니다.

---

## 1. 핵심 설계 축 ①: On-the-Fly RTN Proxy & 초대형 모델 스트리밍 엔진

기존처럼 후보 비트마다 사전 양자화된 가중치를 CPU/GPU에 캐싱하면 `모델 크기 × 후보 수`만큼 메모리가 폭증해 70B 이상에서는 불가능합니다. 이를 **Zero-Duplicate-Weight + On-the-Fly RTN**으로 완전히 해결할 수 있습니다.

### (1) Unified `QuantSpec` (단순 비트 수 → Weight + Activation 포맷 추상화)
2/3/4비트뿐만 아니라 `W4A16`, `W8A8`, `FP8`, `NVFP4/MXFP4` 등을 하나의 표준 스펙으로 통일합니다.

```python
@dataclass(frozen=True)
class QuantSpec:
    id: str                         # 예: "w4a16_int_g128", "w8a8_fp8_e4m3", "w4a4_mxfp4"
    weight_dtype: Literal["int", "fp", "bf16", "fp16"]
    weight_bits: int                # 2, 3, 4, 6, 8, 16
    weight_group_size: int | None   # None(per-channel), 128, 64, 32(MXFP4), 16(NVFP4)
    weight_symmetric: bool = True
    scale_dtype: Literal["fp16", "bf16", "fp8_e4m3", "e8m0"] = "fp16"

    act_dtype: Literal["none", "int", "fp"] = "none"   # "none" => A16 (W4A16 등)
    act_bits: int = 16                                 # 8(W8A8/FP8), 4(MXFP4)
    act_granularity: Literal["per_tensor", "per_token", "per_group"] = "per_token"
```

- **Weight Fake-Quant**: RTN으로 정수(`int2~8` sym/asym) 및 부동소수점(`fp8_e4m3`, `fp4_e2m1` + block scale)을 동일 인터페이스로 시뮬레이션합니다.
- **Activation Fake-Quant**: `act_dtype != "none"`일 때만 forward 입력 `x`에 dynamic per-token / per-group RTN fake-quant를 통과시켜 `W8A8`, `FP8`, `MXFP4` 계열의 품질 저하까지 AMQ가 정확히 측정합니다.

### (2) GPU Single Scratch Buffer + Block-wise Multi-Candidate Streaming
메모리와 속도를 동시에 잡는 실행 구조입니다.

1. **원본 가중치는 단 1벌만 유지**: 모델 전체가 GPU(또는 Multi-GPU)에 올라가면 그대로 두고, 단일 GPU VRAM을 넘으면 `safetensors` mmap에서 **Block 단위로 1벌씩만 스트리밍 로드**합니다.
2. **단일 재사용 Scratch Buffer (`O(최대 단일 레이어)`)**:
   - Forward 직전 해당 레이어의 `w`를 GPU의 공용 스크래치 버퍼에 온더플라이 RTN fake-quantize (`q_w = rtn_fake_quant(w, spec)`) → `F.linear(x_q, q_w, bias)` 수행 후 즉시 버퍼 재사용.
   - 추가 VRAM 점유는 모델이 8B든 671B든 **단일 레이어 크기(수십~수백 MB)로 고정**됩니다.
   - 1차는 `torch.compile` 벡터화 RTN으로 빠르게 구현하고, 병목 구간만 Triton fused RTN 커널로 교체하면 오버헤드가 미미합니다.
3. **Block-wise Multi-Candidate 평가 (대형 모델 탐색 가속 핵심)**:
   - 70B+ 모델에서 NSGA-II 한 세대의 `M`개 후보(예: 20~30개)를 평가할 때, 후보마다 70B 모델을 디스크에서 20번 읽으면 너무 느립니다.
   - 대신 **Block `i`를 GPU에 딱 1번 올린 뒤, `M`개 후보의 calibration hidden state를 모두 통과**시키고 다음 Block `i+1`로 넘어갑니다.
   - 심지어 같은 Block `i`에서 동일한 `QuantSpec`을 쓰는 후보끼리 그룹핑하면 RTN 연산 횟수까지 대폭 줄어듭니다.
4. **Reference Logits 압축 캐싱**:
   - JSD 계산을 위한 원본(FP16/BF16) 출력 로짓은 탐색 전 1회만 계산하고, 전체 vocab(`128K~152K`)을 다 저장하지 않고 **Top-K(예: Top-256) 확률 + 잔여 tail mass**로 압축 캐싱하면 디스크/RAM 부담 없이 거의 동일한 JSD를 얻습니다.

### (3) Dense · MoE · Mamba · VLM 통합 타겟 추상화 (`QuantTarget`)
하드코딩된 모델 클래스 분기 대신, Introspector가 모듈 트리를 스캔해 아래 3가지 타겟 타입으로 정규화합니다.

| 아키텍처 | 대상 모듈 예시 | `QuantTarget` 타입 | 기본 Constraint 제안 |
|---|---|---|---|
| **Dense LLM** | `q/k/v/o_proj`, `gate/up/down_proj` | `LinearTarget` | `embed`, `lm_head` 보호 옵션 |
| **MoE** | `router`/`gate`, `shared_expert`, `experts` (개별 Linear 또는 Fused 3D Tensor) | `LinearTarget` / `FusedExpertTarget` | `router` 고비트(BF16/FP8) Lock, `routed_experts` 레이어 단위 그룹 탐색 지원 |
| **Mamba / Hybrid** | `in_proj`, `out_proj`, `x_proj`, `dt_proj`, `conv1d` | `LinearTarget` / `Conv1dTarget` | `conv1d`, `A_log`, `D`, `dt_bias` 자동 보호(Skip/BF16) |
| **VLM** | Vision Tower (`patch_embed`, ViT blocks), Multimodal Projector, LLM | Role 태깅 (`vision`, `projector`, `llm`) | `projector`·`patch_embed` 기본 보호, 탭 분리 시각화 |

---

## 2. 핵심 설계 축 ②: 정밀 VRAM 예상 계산기 (LLM · MoE · Mamba · VLM 통합)

단순히 `파라미터 수 × 평균 비트`로 계산하면 실제 서빙 시 OOM이 자주 발생합니다. **실제 배포 환경을 그대로 시뮬레이션하는 VRAM Estimator**를 코어에 내장하고, UI와 NSGA-II 제약 조건 모두 이 계산기를 참조하게 합니다.

$$\text{Total VRAM} = V_{\text{weights}} + V_{\text{cache}} + V_{\text{activations}} + V_{\text{runtime}}$$

1. **$V_{\text{weights}}$ (정확한 Packed Bytes + 메타데이터)**
   - 각 레이어에 할당된 `QuantSpec`별로 `packed_weights + group_scales + zero_points + alignment_padding`을 정확히 합산합니다.
   - MoE는 **전체 Expert 파라미터(활성 파라미터 아님)**를, VLM은 **Vision Encoder + Projector**까지 포함합니다.
2. **$V_{\text{cache}}$ (아키텍처별 상태 메모리 자동 분기)**
   - **Standard Attention (MHA/GQA)**: $2 \times L_{\text{attn}} \times n_{\text{kv}} \times d_{\text{head}} \times (S_{\text{text}} + S_{\text{vision}}) \times B \times \text{dtype}_{\text{kv}}$
   - **MLA (DeepSeek 계열)**: `config.json`에서 `kv_lora_rank`, `qk_rope_head_dim` 감지 시 압축 latent KV 공식으로 자동 전환
   - **Mamba / Hybrid SSM**: $L_{\text{ssm}} \times (d_{\text{state}} \cdot d_{\text{inner}} + d_{\text{conv}} \cdot d_{\text{inner}}) \times B \times \text{dtype}_{\text{state}}$ (컨텍스트 길이가 늘어도 증가하지 않는 상수항으로 정확히 반영!)
   - **VLM 이미지 토큰 반영**: 입력 이미지 해상도와 장수(예: `1024×1024 × 2장`)에 따른 동적 비전 토큰 수($S_{\text{vision}}$)를 KV 캐시에 합산
3. **$V_{\text{activations}}$**: Prefill/Decode 피크 활성화 버퍼 + MoE `top_k` 활성 라우팅 버퍼 + VLM Vision 인코딩 피크 버퍼
4. **$V_{\text{runtime}}$**: CUDA 컨텍스트(약 0.5~1.2 GB) + 서빙 엔진 메모리 단편화 마진 (`vLLM gpu_memory_utilization` 등)

> **UX 연결**: 사용자가 `RTX 4090 (24GB)`, `Context 16K`, `KV Cache FP8`, `(VLM일 때) 이미지 2장`을 설정하면, **"가중치에 할당 가능한 실제 최대 용량 = 16.4 GB"**가 자동 계산되어 Pareto 차트의 붉은 경계선과 NSGA-II의 hard budget으로 직결됩니다.

---

## 3. 핵심 설계 축 ③: 레시피 공유 생태계 (`QuantPlan` IR + Zero-GPU Studio)

레시피 공유와 스튜디오를 하나로 묶을 때 가장 강력한 한 수가 있습니다. 바로 **`QuantPlan` JSON 안에 경량 Surrogate Predictor 파라미터까지 선택적으로 함께 담는 것**입니다.

```json
{
  "schema_version": "1.0",
  "recipe_id": "autoamq/qwen3-30b-a3b-vllm-w4a16-fp8",
  "model": {
    "repo_id": "Qwen/Qwen3-30B-A3B",
    "revision": "a1b2c3d",
    "arch_type": "moe",
    "config_snapshot": { "num_hidden_layers": 48, "num_experts": 128, "..." : "..." },
    "targets": [
      { "name": "model.layers.0.self_attn.q_proj", "role": "attention", "shape": [4096, 2048], "params": 8388608 }
    ]
  },
  "quant_catalog": { "...QuantSpec 정의들..." },
  "constraints": { "model.layers.*.mlp.gate": { "mode": "lock", "spec": "bf16" } },
  "sensitivity": { "model.layers.0.self_attn.q_proj": 0.142 },
  "pareto_frontier": [
    { "id": "p07", "avg_bpw": 3.48, "weight_gb": 13.8, "pred_jsd": 0.014, "exact_ppl": 6.18, "assignments": { "..." : "..." } }
  ],
  "surrogate_predictor": {
    "type": "rbf_v1",
    "centers_encoded": "...",
    "weights": "..."
  },
  "provenance": { "calibration": "wikitext2-128x2048", "eval_metrics": { "mmlu": 78.4 } }
}
```

**이 설계가 만들어내는 생태계 시너지**:
- **Zero-GPU Web Studio (정적 웹 공유 가능!)**:
  - `model.targets`, `sensitivity`, `pareto_frontier`, 그리고 수백 KB짜리 `surrogate_predictor(RBF)` 가중치가 JSON에 들어 있으므로, **GPU가 전혀 없는 일반 웹 브라우저(GitHub Pages / HF Spaces)**에서도 남이 공유한 레시피를 열어:
    1. 모델의 레이어 구조·히트맵·민감도를 탐색하고,
    2. Pareto 슬라이더를 밀며 VRAM 계산기(내 GPU 선택)를 시뮬레이션하고,
    3. 수동으로 특정 레이어 비트를 바꿨을 때 **브라우저 내 TypeScript RBF 추론(< 5ms)으로 실시간 예상 품질 변화(ΔJSD)**까지 보면서 커스터마이징한 뒤,
    4. 원하는 백엔드(`llm-compressor`, `GPTQModel`, `llama.cpp`) 설정 파일로 바로 다운로드할 수 있습니다!
- **Local/Server GPU Studio (Full Mode)**:
  - `autoamq studio --model ...`로 로컬/원격 GPU에 연결하면 위 기능에 더해 **실시간 AMQ 탐색 실행(WebSocket 스트리밍)**, **Lock 후 재최적화(Re-search)**, **실제 Calibration Exact Verify**, **바로 양자화 실행**까지 이어집니다.

---

## 4. 핵심 설계 축 ④: 3-패키지 분리 아키텍처 (Monorepo 구조)

코어, 익스포터, 스튜디오를 깔끔하게 분리해 의존성 충돌을 원천 차단하고, 추후 외부 라이브러리 패치(PR) 시 `autoamq-core`만 그대로 쓸 수 있게 설계합니다.

```text
AutoAMQ/
├── packages/
│   ├── autoamq-core/                 # 순수 PyTorch + NumPy/SciPy (외부 양자화 툴/UI 의존성 0)
│   │   ├── ir/                       # QuantSpec, QuantPlan, Constraint 스키마 (Pydantic)
│   │   ├── introspect/               # Dense / MoE / Mamba / VLM 그래프 파서 & 롤 태깅
│   │   ├── vram/                     # 정밀 VRAM 예산 계산기 (GQA/MLA/SSM/VLM)
│   │   ├── proxy/                    # On-the-fly RTN fake-quant (INT/FP8/FP4) + Block Streaming
│   │   ├── search/                   # JSD Sensitivity, Constraint Pruning, RBF/MLP Predictor, NSGA-II
│   │   └── hub/                      # Recipe 검증, fingerprint 체크, HF/URL 로드·저장
│   │
│   ├── autoamq-exporters/            # 백엔드별 변환기 & 실행 어댑터 (Plugin Registry)
│   │   ├── base.py                   # BaseExporter: validate(plan) -> export(plan) -> run()
│   │   ├── llm_compressor.py         # compressed-tensors config_groups / YAML / Python
│   │   ├── gptqmodel.py              # GPTQConfig(dynamic={regex: ...}) 자동 압축·생성
│   │   ├── llamacpp.py               # llama-quantize --tensor-type 스크립트 매핑
│   │   └── torchao.py                # TorchAO per-module quantize_ config
│   │
│   └── autoamq-studio/               # 시각화 & 인터랙티브 편집기
│       ├── server/                   # FastAPI + WebSocket (GPU 엔진 브릿지)
│       └── web/                      # React + TS + Vite (Matrix Heatmap, Expandable Graph,
│                                     #   Pareto Chart, VRAM Calculator, Client-side RBF What-If)
│                                     #   ※ 정적 빌드 시 Zero-GPU Recipe Explorer로 독립 배포 가능
└── recipes/                          # 공식 검증된 모델별 QuantPlan 레시피 허브 (초기 시드)
```

### 익스포터 설계 시 주의할 실전 디테일
- **`BaseExporter.capabilities()`**: 각 익스포터가 자신이 지원하는 `QuantSpec` 집합과 제약(예: `GPTQModel`은 W4A16/W3A16/W2A16/W8A16 지원, `llm-compressor`는 W4A16/W8A8/FP8/NVFP4 지원, `llama.cpp`는 K-quant/I-quant 지원)을 선언합니다.
- 이 `capabilities()`가 곧바로 **Core의 Search Space**이자 **Studio UI의 선택 가능한 비트 팔레트**로 공급되므로, 탐색 결과와 실제 익스포트 사이의 불일치가 원천적으로 사라집니다.

---

## 5. 현실적인 개발 순서 제안

한 번에 다 만들기보다, 각 단계가 독립적으로 의미 있는 마일스톤이 되도록 쪼개는 것을 추천합니다.

1. **Milestone 1 — Core Foundation & IR (`autoamq-core`)**
   - `QuantSpec` / `QuantPlan` 스키마 + `ModelIntrospector` (Dense/MoE/Mamba/VLM 자동 파싱) + **정밀 VRAM 계산기**
   - 이 단계만 끝나도 임의의 Hugging Face 모델 ID(가중치 다운로드 없이 `config.json` + meta tensor만으로도!)를 넣어 모델 구조와 VRAM 시뮬레이션을 즉시 뽑을 수 있습니다.
2. **Milestone 2 — On-the-Fly RTN Proxy & Search Engine**
   - `torch.compile` 기반 온더플라이 RTN fake-quant (INT2/3/4/8 + FP8 + MXFP4/NVFP4, Weight & Activation)
   - Block-wise Multi-Candidate Streaming 평가기 + Top-K JSD + Constraint-aware NSGA-II + RBF/MLP Predictor 직렬화
3. **Milestone 3 — Exporters (`autoamq-exporters`)**
   - 가장 수요가 큰 2~3개(`llm-compressor`, `GPTQModel`, `llama.cpp`) 우선 구현 및 검증
4. **Milestone 4 — AutoAMQ Studio (`autoamq-studio`)**
   - 먼저 **Recipe Viewer / Manual Editor + VRAM 계산기 + Client-side What-If + Export**가 되는 React 앱 구축 (정적 호스팅으로도 바로 공개 가능) → 이후 FastAPI WebSocket을 붙여 Live AMQ Search 연동

---

이 아키텍처에서 혹시 **더 보강하거나 조정하고 싶은 부분**(예: 특정 백엔드 우선순위, `QuantSpec`에 꼭 넣고 싶은 포맷, 혹은 `AutoAMQ` 레포에 이미 진행 중인 코드와의 통합 방식)이 있으신가요?

원하시면 바로 **`AutoAMQ` 워크스페이스에 Milestone 1(모노레포 구조 + `QuantSpec`/`QuantPlan` IR + Dense/MoE/Mamba/VLM Introspector + VRAM 계산기)**부터 설계·구현을 시작하거나, Studio UI 프로토타입을 먼저 눈으로 확인해 보실 수 있게 만들어 볼 수도 있습니다. 어떻게 진행해 볼까요?

---

## [Step 24] User
*2026-12-17T14:16:40Z*

백엔드 같은 경우에는 우리가 RTN 방식으로 온더플라이를 해도 적용할 수 있나? 그게 제일 중요할 것 같고, 포맷 같은 경우에는 vLLM이랑 무조건 통합이 돼야 되거든. 그래서 vLLM에서 지원을 하는 compressed tensor 같은 방향으로 가야 된다고 생각을 해. 그 두 개가 일단 제일 중요해.

---

## [Step 32] Assistant
*2026-12-17T14:17:28Z*

결론부터 말씀드리면 **둘 다 가능하고, 오히려 "On-the-fly RTN + `compressed-tensors` (vLLM 네이티브)" 조합이 실전성과 확장성 면에서 최고의 조합**입니다.

다만 vLLM이 실제로 체크포인트를 로드해 고속 커널로 돌릴 때 **반드시 지켜야 하는 구조적 제약(함정)**들이 몇 가지 있습니다. 이걸 AutoAMQ의 코어 Constraint에 처음부터 녹여두면 **"AMQ가 찾은 레시피는 100% vLLM에서 깨지지 않고 최고 속도로 돈다"**를 보장할 수 있습니다.

핵심 두 가지를 짚어 정리해 드립니다.

---

## 1. 백엔드에 On-the-Fly RTN을 그대로 적용할 수 있는가?

질문하신 포인트는 **① 탐색(Proxy) → 백엔드 이식성**과 **② 최종 양자화 실행(Export)** 두 층위로 나누어 보면 깔끔하게 풀립니다.

### (A) 최종 체크포인트 생성도 "On-the-Fly RTN 스트리밍"으로 바로 가능!
- `compressed-tensors`는 **특정 양자화 알고리즘(GPTQ/AWQ)에 종속된 포맷이 아니라, 압축된 텐서의 저장·실행 표준 포맷**입니다.
- 따라서 탐색이 끝난 `QuantPlan`을 받아 **레이어 1개씩 디스크에서 읽고 → 온더플라이 RTN으로 양자화 & bit-packing → `safetensors` + `compressed-tensors` `config.json`으로 즉시 저장**할 수 있습니다.
  - **장점**: Hessian 계산(GPTQ)이나 대규모 activation 캘리브레이션 없이 **MoE, Mamba, VLM 어떤 아키텍처든 100% 동작**하고, 70B+ 모델도 단일 GPU/저메모리로 수 분 만에 vLLM 체크포인트를 구울 수 있습니다.
  - 특히 **`FP8 (W8A8)`**, **`W8A16`**, **`NVFP4/MXFP4`**, **`W4A16 (group_size=64/128)`** 구간은 RTN(또는 가벼운 MSE/quantile clipping RTN)만으로도 실전 품질이 매우 높습니다.
- **확장성(2-Track Export)**:
  - **Track 1 (Fast Native RTN Packer — 기본)**: AutoAMQ 자체 스트리밍 RTN 패커가 곧바로 `compressed-tensors` 체크포인트 생성 (MoE/Mamba/VLM 100% 지원).
  - **Track 2 (`llm-compressor` Recipe Export — 선택)**: W4A16 등에서 정확도를 극한으로 짜내고 싶은 Dense/표준 모델은 동일한 `QuantPlan`을 `llm-compressor`의 `GPTQModifier`/`AWQModifier` 레시피로 그대로 넘겨서 역시 동일한 `compressed-tensors` 체크포인트로 출력.

### (B) vLLM 런타임 "로딩 시 온더플라이 RTN" vs "오프라인 `compressed-tensors` 체크포인트"
- vLLM은 런타임 로딩 시점에 레이어별 혼합 정밀도를 즉석(on-the-fly) RTN 양자화하는 경로는 공식 지원하지 않습니다(일부 uniform FP8 정도만 지원).
- **레이어별 혼합 정밀도를 vLLM 고속 커널(Marlin, CUTLASS, FlashInfer)로 돌리려면 반드시 `compressed-tensors` 체크포인트(`config.json`의 `format: "mixed-precision"` + `config_groups`)로 저장해서 vLLM에 넘겨야 합니다.**
- 대신 위 Track 1의 스트리밍 RTN 패커가 매우 빠르므로, *"AMQ 탐색 → 1-click RTN `compressed-tensors` 체크포인트 생성 → `vllm serve` 즉시 실행"* 파이프라인이 매끄럽게 이어집니다.

### (C) RTN Proxy ↔ 실제 백엔드 간 오차(Gap) 줄이기 팁
- 순수 Min-Max RTN은 activation outlier가 큰 레이어에서 실제 `W4A16`/`FP8` 대비 오차를 과대평가할 수 있습니다.
- 온더플라이 RTN 커널에 **`clip_method: "minmax" | "mse_grid"`** 옵션을 두어, 탐색 시 `scale`을 단순 max가 아니라 가벼운 1D clipping grid(10~20 step, 벡터화 시 0.1ms 미만)로 찾게 하면 **RTN의 범용성과 속도를 유지하면서도 실제 배포 품질 및 GPTQ/AWQ와의 순위 일치도**가 훨씬 정확해집니다.

---

## 2. vLLM + `compressed-tensors` 통합 시 반드시 설계에 넣어야 할 4가지 핵심 제약

논문 방식대로 `q/k/v/o/gate/up/down`에 제각각 비트를 배정해서 `compressed-tensors`로 내보내면 **vLLM 로딩 시 높은 확률로 에러가 나거나 느린 fallback으로 빠집니다.** 아래 4가지를 **`VLLMCompressedTensorsProfile`의 자동 제약(Constraint)**으로 코어에 내장하는 것이 이 프로젝트의 핵심 기술력이 됩니다.

### 제약 ①: Fused Layer Co-Assignment (가장 중요한 vLLM 함정!)
vLLM은 성능을 위해 모델 로딩 시 여러 Linear를 하나로 합칩니다(`packed_modules_mapping`):
- `q_proj`, `k_proj`, `v_proj` → **`qkv_proj`**
- `gate_proj`, `up_proj` → **`gate_up_proj`**
- MoE의 `experts.*.gate_proj`, `experts.*.up_proj` → **`FusedMoE w13`**

만약 `q_proj=W4A16`, `k_proj=FP8`, `v_proj=W8A16`처럼 **하나로 합쳐질 모듈에 서로 다른 스킴이 배정되면 vLLM `process_weights_after_loading`에서 바로 크래시**납니다.

- **AutoAMQ 해결책**:
  - `ModelIntrospector`가 모델별 fusion 그룹을 감지해 **Co-Assignment Group(결합 탐색 변수)**으로 묶습니다:
    - Attention: `{q_proj, k_proj, v_proj}` (1변수) / `{o_proj}` (1변수)
    - MLP: `{gate_proj, up_proj}` (1변수) / `{down_proj}` (1변수)
    - MoE: 같은 레이어 내 모든 routed experts의 `w13` 묶음 (1변수) / `w2` 묶음 (1변수) — *레이어 간 혼합 정밀도는 자유롭게 허용하되, 한 레이어 내 `FusedMoE` 커널 효율은 100% 보존!*
  - **부수 효과**: 탐색 공간 차원이 레이어당 7개 → **4개**(MoE는 수천 개 → 2~4개)로 줄어들어 **NSGA-II 수렴 속도와 품질이 오히려 더 좋아집니다.**
  - **UI 반영**: Studio 히트맵에서 vLLM 모드일 때 `q/k/v`와 `gate/up`이 링크 아이콘(🔗)으로 묶여 표시되어, 유저가 실수로 vLLM 비호환 조합을 만드는 일을 원천 차단합니다.

### 제약 ②: GPU 아키텍처별 vLLM 고속 커널 지원 매트릭스 (Hardware-Aware Search Space)
`compressed-tensors` 스펙 자체는 2/3-bit도 적을 수 있지만, **vLLM의 고속 커널(Marlin / CUTLASS)이 실제 지원하는 포맷**은 하드웨어(SM)별로 명확히 갈립니다.

| 타겟 GPU (Compute Capability) | vLLM 고속 커널 보장 `QuantSpec` 후보군 | `compressed-tensors` format |
|---|---|---|
| **Ampere+** (`SM ≥ 8.0`, A100/3090 등) | `W4A16 (g128/g64)`, `W8A16`, `W8A8_INT8`, `BF16` | `pack-quantized` / `int-quantized` |
| **Ada / Hopper+** (`SM ≥ 8.9`, 4090/L40S/H100) | 위 전부 + **`W8A8_FP8 (E4M3)`** (per-channel / block-128) | + `float-quantized` |
| **Blackwell** (`SM ≥ 10.0`, B200/5090) | 위 전부 + **`NVFP4` / `MXFP4`** | + `nvfp4-pack-quantized` |
| **2-bit / 3-bit (`W2A16`/`W3A16`)** | ⚠️ 표준 vLLM Marlin 미지원 (커스텀 커널 / 연구 전용 모드에서만 opt-in 허용) | `pack-quantized` (Experimental) |

- 따라서 Studio와 CLI에서 **타겟 GPU(예: H100 / RTX 4090 / B200)를 선택하면, 그 GPU의 vLLM에서 100% 고속 커널이 도는 `QuantSpec`만 자동으로 Search Space에 채워지도록** 설계합니다.
  - 예: H100 유저라면 **`{W4A16_g128, W8A8_FP8, BF16}`** 조합으로, B200 유저라면 **`{NVFP4, W8A8_FP8, BF16}`** 조합으로 AMQ를 돌리면, **"W4A16/NVFP4의 압축률 + 민감 레이어만 FP8/BF16로 방어하는 초고속 vLLM 혼합정밀도 모델"**이 자동으로 튀어나옵니다! (현재 실무에서 가장 핫한 수요입니다.)

### 제약 ③: 커널 Alignment & 특수 레이어 자동 보호 (Shape Guard)
- Marlin `W4A16`/`W8A16` 커널은 가중치 행렬의 `in_features` / `out_features`가 특정 배수(보통 64 또는 128의 배수)여야 동작합니다.
- Mamba의 `conv1d`, `dt_proj`, `A_log`, `D`, MoE의 `router(gate)`, VLM의 `patch_embed`/`projector`, 일부 비정렬 shape 레이어는 Introspector가 **Shape & Role Guard**로 자동 검사해:
  - Marlin 정렬 조건 불만족 레이어 → `W4A16` 후보에서 자동 제외 (`FP8` 또는 `BF16 ignore`만 허용)
  - 비-Linear / 상태 파라미터 (`conv1d` 등) → `compressed-tensors`의 `ignore` 목록에 자동 고정

### 제약 ④: `compressed-tensors` `mixed-precision` 정확한 출력 포맷
AutoAMQ의 `CompressedTensorsExporter`는 `QuantPlan`을 아래와 같이 vLLM이 `--quantization` 플래그 없이 자동 인식하는 표준 `config.json` 구조로 출력합니다.

```json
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
    "group_w4a16": {
      "format": "pack-quantized",
      "targets": [
        "model.layers.4.mlp.gate_proj",
        "model.layers.4.mlp.up_proj",
        "model.layers.4.mlp.down_proj"
      ],
      "weights": {
        "num_bits": 4, "type": "int", "symmetric": true,
        "strategy": "group", "group_size": 128, "dynamic": false
      },
      "input_activations": null
    },
    "group_fp8": {
      "format": "float-quantized",
      "targets": [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj"
      ],
      "weights": {
        "num_bits": 8, "type": "float", "symmetric": true,
        "strategy": "channel", "dynamic": false
      },
      "input_activations": {
        "num_bits": 8, "type": "float", "symmetric": true,
        "strategy": "token", "dynamic": true
      }
    }
  }
}
```
그리고 실제 `safetensors` 샤딩 저장 시, 각 레이어 그룹에 맞는 `compressed-tensors` 공식 compressor (`PackQuantizedCompressor`, `FloatQuantizedCompressor`, `NVFP4Compressor` 등)를 호출해 **vLLM과 바이트 단위까지 100% 호환되는 체크포인트**를 뽑아냅니다.

---

## 3. 정리된 최종 E2E 파이프라인 (AutoAMQ × vLLM)

```text
[임의의 HF 모델 (Dense / MoE / Mamba / VLM)]
      │
      ▼  1. Introspect + vLLM Profile (Co-Assignment Fusion + Shape Guard + VRAM Budget)
[AutoAMQ Core: On-the-Fly RTN Proxy + Block-wise Streaming + NSGA-II + RBF Predictor]
      │
      ▼  2. Universal Recipe IR (`recipe.amq.json`)  ◄──►  [AutoAMQ Studio UI]
      │     (공유·시각화·수동 편집·Lock·VRAM 계산·What-If)
      ▼  3. CompressedTensorsExporter
      ├── Track A (기본): Streaming On-the-Fly RTN + `compressed-tensors` Packer → 즉시 체크포인트 생성
      └── Track B (선택): `llm-compressor` Recipe Export (GPTQ/AWQ 적용) → 체크포인트 생성
      │
      ▼  4. 검증
[vLLM `vllm serve ./output_model` 바로 서빙!]
```

이 구조라면:
1. **HQQ 없이 온더플라이 RTN 하나로** Dense, MoE, Mamba, VLM 탐색부터 최종 체크포인트 패킹까지 일관되게 처리되고,
2. **`compressed-tensors` (`mixed-precision`) + vLLM Fused/Alignment 제약 내장**으로 탐색된 레시피가 vLLM에서 바로 고속 서빙되며,
3. **2/3/4-bit 연구용 모드**도 프로필 전환만으로 그대로 포용할 수 있습니다.

---

설계의 큰 퍼즐이 거의 완벽하게 맞춰진 것 같습니다! 이제 실제 구현/코드 단계로 넘어가 볼까요?
원하시는 시작점을 알려주시면 바로 진행하겠습니다:

1. **새 프로젝트 스캐폴딩 & Milestone 1 착수** (`/home/woo/.gemini/antigravity/scratch/AutoAMQ` 또는 기존 로컬 경로가 있다면 그곳에 `autoamq-core`의 `QuantSpec`/`QuantPlan` IR + `ModelIntrospector` + vLLM Co-Assignment/Shape Guard + 정밀 VRAM 계산기 구현)
2. **기존 `AutoAMQ` 레포 확인 후 설계 반영** (혹시 로컬에 이미 클론해 두신 경로가 있다면 알려주세요)
3. **Studio UI 인터랙티브 프로토타입 먼저 구축** (vLLM Fusion 링크, Heatmap/Graph, Pareto 슬라이더, VRAM 계산기, `compressed-tensors` JSON 실시간 미리보기를 먼저 눈으로 검증)

---

## [Step 33] User
*2026-12-17T14:20:49Z*

지금 다 좋은데, 일단 VLM은 할 생각이 없고, GPU 아키텍처별 고속 지원 매트릭스 같은 경우에는 H100에서 돌려서 나중에 B200에 서빙을 할 수 있으니까 이거는 지금은 패스하자. 이거는 유저가 설정을 하게끔 하면 될 것 같고, 커널 자체는 나중에 붙이는 방식으로 해야 될 것 같아. 이거는 지금 하는 건 아닌 것 같아. 최대한 간단하게 만들어 보고 계속 기능 추가하는 쪽으로 가자. HQQ는 이제 머릿속에서 잊어도 될 것 같아. 이거 명세서 좀 만들어 줄래?

---

## [Step 41] Assistant
*2026-12-17T14:22:28Z*

요청하신 내용을 반영하여 **AutoAMQ v1.0 기술 명세서**를 작성했습니다.

- 명세서 문서: [autoamq_spec.md](file:///home/woo/.gemini/antigravity/brain/7af2ed73-1fde-419e-9230-220963b410cc/autoamq_spec.md)

### 반영된 핵심 범위
- **텍스트 LLM 전용 (Simple-First)**: Dense, MoE, Mamba/Hybrid 지원 (VLM·HQQ·커스텀 CUDA/Triton 커널·GPU SM별 자동 커널 제한 매트릭스는 v1.0 범위에서 제외)
- **사용자 설정 기반 포맷**: `W2A16/W3A16/W4A16/W8A16`, `W8A8_INT8/FP8`, `NVFP4/MXFP4`, `BF16/FP16` 중 사용자가 후보군을 직접 선택
- **Pure PyTorch On-the-Fly RTN & 저메모리 스트리밍**: 단일 GPU Scratch Buffer + Block-wise Multi-Candidate 스트리밍
- **vLLM `compressed-tensors` 1급 통합**: Fused Layer Co-Assignment 제약(`qkv_proj`, `gate_up_proj`, MoE `w13/w2`) 내재화 + Streaming RTN Packer(Track A) / `llm-compressor` 레시피(Track B)
- **레시피 공유 & Studio UI**: `QuantPlan` v1.0 IR(직렬화된 RBF Predictor 포함) 기반의 Static Zero-GPU 모드 및 Live GPU 모드 설계

문서를 검토해 보시고, 수정하거나 보강할 부분이 있으시면 말씀해 주세요. 괜찮으시면 바로 **Milestone 1 (`autoamq-core` 스캐폴딩 + `QuantSpec`/`QuantPlan` IR + Dense/MoE/Mamba Introspector + 정밀 VRAM 계산기)** 구현으로 넘어가겠습니다.

---
