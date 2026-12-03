# AI Special 개념 흐름도 모음

LLM Day 1~2 및 LVM Day 1(전체 Day 3)에서 복습용으로 정리한 흐름도를 한 파일에 모았다. 기존 Mermaid 26개(유사한 도식의 상세 버전 포함)와 LVM 텍스트 설명을 바탕으로 새로 구성한 10개, 총 36개다. 기존 학습 자료는 수정하지 않는다. B=Batch, T/C=Context Length, D/E=Embedding Dimension(비전에서는 C가 채널을 뜻할 수 있음), V=Vocabulary Size. 각 절의 원본 링크에서 코드와 설명을 확인한다.

## LLM Day 1

원본: [day-01/README.md](day-01/README.md)

### 1. A-4. 전체 LLM 학습 흐름 — A. 개념 설명 (Theory)

```mermaid
flowchart TD
 T[Text] --> TK[Tokenizer]
 TK --> DS[Dataset Input and Target]
 DS --> DL[DataLoader Batch]
 DL --> TE[Token Embedding]
 PE[Position Embedding] --> SUM[Input Embedding]
 TE --> SUM
 SUM --> QKV[Q K V projections]
 QKV --> A[QK score]
 A --> M[Mask and Scaling]
 M --> S[Softmax and Dropout]
 S --> V[Weighted sum of Value]
 V --> CV[Context Vector]
 CV --> TR[Remaining Transformer layers]
 TR --> O[Output Logits]
 O --> L[Loss]
 L --> BP[Backpropagation]
 BP --> OPT[Optimizer updates weights]
```

### 2. A-6. GPT Model 및 Transformer Block (AI 보충, Chapter 4 연결) — A. 개념 설명 (Theory)

```mermaid
flowchart TD
 I[Input Token IDs] --> T[Token Embedding]
 P[Position Embedding] --> A[Add Embeddings]
 T --> A
 A --> D[Dropout]
 D --> B[Transformer Block x N]
 B --> N[Final LayerNorm]
 N --> H[Linear Output Head]
 H --> L[Logits]
 L --> S[Select next token]
 S --> C[Append token to input]
 C --> I
```

### 3. A-6. GPT Model 및 Transformer Block (AI 보충, Chapter 4 연결) — A. 개념 설명 (Theory)

```mermaid
flowchart TD
 X[Input] --> N1[LayerNorm 1]
 N1 --> AT[Masked Multi-Head Attention]
 AT --> D1[Dropout]
 D1 --> R1[Add Residual]
 X --> R1
 R1 --> N2[LayerNorm 2]
 N2 --> FF[FeedForward]
 FF --> D2[Dropout]
 D2 --> R2[Add Residual]
 R1 --> R2
 R2 --> Y[Output]
```

---

## LLM Day 2

원본: [day-02/README.md](day-02/README.md)

### 4. 전체 Chapter 연결 흐름 (AI 보충)

```mermaid
flowchart TD
 A[Ch1 Vector Space] --> B[Ch2 Dataset / Embedding]
 B --> C[Ch3 Attention]
 C --> D[Ch4 GPT Architecture]
 D --> E[Ch5 Pretraining]
 E --> F[사전학습 GPT]
 F --> G[Ch6 Classification]
 G --> H[LoRA 방식도 적용 가능]
 F --> I[Ch7 SFT]
 I --> J[Ch7 DPO]
```

### 5. 전체 흐름도 (AI 보충) — Ch1 Vector Space

```mermaid
flowchart TD
 A["run_gensim_tutorial()"] --> B["api.load: GloVe 단어 벡터"]
 B --> C["similarity: 두 단어의 방향 비교"]
 B --> D["most_similar: 가까운 단어 검색"]
 B --> E["doesnt_match: 그룹 내 이질적인 단어 찾기"]
```

### 6. 전체 흐름도 (AI 보충) — Ch2 Dataset

```mermaid
flowchart TD
 A["원본 Text"] --> B["tokenizer.encode: 토큰 ID"]
 B --> C["GPTDatasetV1: Sliding Window"]
 C --> D["Input: i부터 max_length개"]
 C --> E["Target: i+1부터 max_length개"]
 D --> F["Dataset: 같은 idx의 쌍 반환"]
 E --> F
 F --> G["DataLoader: Batch 구성"]
 G --> H["Input IDs: B × T"]
 G --> I["Target IDs: B × T"]
 H --> J["Token Embedding: B × T × D"]
 K["arange: 위치 0부터 T-1"] --> L["Position Embedding: T × D"]
 J --> M["Broadcasting으로 더하기"]
 L --> M
 M --> N["Transformer 입력: B × T × D"]
```

### 7. 전체 흐름도 (AI 보충) — Ch3 Attention — 전체 필수

```mermaid
flowchart TD
 A["입력 x: B × T × d_in"] --> Q["W_query: Q"]
 A --> K["W_key: K"]
 A --> V["W_value: V"]
 Q --> S["Q @ K transpose: B × T × T"]
 K --> S
 X["triu / register_buffer: 미래 위치 Mask"] --> M["masked_fill: -inf"]
 S --> M
 M --> N["Scaling: sqrt(d_out)로 나눔"]
 N --> W["Softmax: Key 방향"]
 W --> D["Dropout"]
 D --> R["Attention Weight @ V"]
 V --> R
 R --> O["Context Vector: B × T × d_out"]
```

### 8. Multi-Head 내부 Shape 흐름 (AI 보충 예시: H=12, D=64) — Ch3 Attention — 전체 필수

```mermaid
flowchart TD
 A["x: B × T × 768"] --> B["Q/K/V Linear: 각각 B × T × 768"]
 B --> C["view: B × T × 12 × 64"]
 C --> D["transpose(1,2): B × 12 × T × 64"]
 D --> E["Q @ K.transpose(2,3): B × 12 × T × T"]
 E --> F["Mask / Scaling / Softmax / Dropout"]
 D --> G["V: B × 12 × T × 64"]
 F --> H["Weight @ V: B × 12 × T × 64"]
 G --> H
 H --> I["transpose(1,2): B × T × 12 × 64"]
 I --> J["contiguous().view: B × T × 768"]
 J --> K["out_proj: B × T × 768"]
```

### 9. Multi-Head 내부 Shape 흐름 (AI 보충 예시: H=12, D=64) — Ch3 Attention — 전체 필수

```mermaid
flowchart LR
 A["Wrapper 입력 x"] --> B["CausalAttention head 1"]
 A --> C["CausalAttention head 2"]
 B --> D["torch.cat: 마지막 차원 결합"]
 C --> D
```

### 10. 전체 흐름도 (AI 보충) — Ch4 GPT Architecture — 전체 필수

```mermaid
flowchart TD
 A["Token IDs: B × T"] --> B["tok_emb: B × T × D"]
 C["arange: 위치 ID"] --> D["pos_emb: T × D"]
 B --> E["Token + Position Embedding"]
 D --> E
 E --> F["drop_emb"]
 F --> G["trf_blocks: TransformerBlock 반복"]
 G --> H["final_norm"]
 H --> I["out_head: D → Vocabulary"]
 I --> J["Logits: B × T × V"]
 J --> K["generate_text_simple: 마지막 위치 선택"]
 K --> L["argmax: 다음 토큰 ID"]
 L --> M["cat: 기존 입력에 추가"]
 M --> N["다음 생성 반복"]
```

### 11. TransformerBlock 내부 흐름: Residual 두 번 — Ch4 GPT Architecture — 전체 필수

```mermaid
flowchart TD
 A["x: B × T × D"] --> B["norm1"]
 B --> C["att: MultiHeadAttention"]
 C --> D["drop_shortcut"]
 A --> E["첫 Residual: x + shortcut"]
 D --> E
 E --> F["norm2"]
 F --> G["ff: Linear D → 4D"]
 G --> H["GELU"]
 H --> I["Linear 4D → D"]
 I --> J["drop_shortcut"]
 E --> K["두 번째 Residual: x + shortcut"]
 J --> K
 K --> L["Block 출력: B × T × D"]
```

### 12. LayerNorm / Generate 세부 흐름 — Ch4 GPT Architecture — 전체 필수

```mermaid
flowchart TD
 A["토큰별 특징 벡터"] --> B["mean / var: 마지막 차원"]
 B --> C["평균 빼고 sqrt(var + eps)로 나눔"]
 C --> D["scale 곱하고 shift 더함"]
 D --> E["동일 Shape 출력"]
```

### 13. LayerNorm / Generate 세부 흐름 — Ch4 GPT Architecture — 전체 필수

```mermaid
flowchart TD
 A["idx: B × T"] --> B["Context 범위로 자르기"]
 B --> C["no_grad: model Forward"]
 C --> D["logits[:, -1, :]: B × V"]
 D --> E["argmax: B × 1"]
 E --> F["cat: B × (T+1)"]
 F --> G{"생성 횟수 완료?"}
 G -->|아니오| B
 G -->|예| H["생성 결과 반환"]
```

### 14. 전체 흐름도 (AI 보충) — Ch5 Pretraining

```mermaid
flowchart TD
 A["텍스트 / Train·Validation 분리"] --> B["Dataset / DataLoader"]
 C["GPTModel + AdamW"] --> D["model.train"]
 B --> D
 D --> E["optimizer.zero_grad"]
 E --> F["calc_loss_batch: Forward"]
 F --> G["Logits flatten: B*T × V"]
 H["Target flatten: B*T"] --> I["Cross Entropy"]
 G --> I
 I --> J["loss.backward: Gradient 계산"]
 J --> K["optimizer.step: Weight 갱신"]
 K --> L{"평가 시점?"}
 L -->|예| M["eval + no_grad: Train/Val Loss 측정"]
 M --> N{"학습 종료?"}
 L -->|아니오| N
 N -->|계속| D
 N -->|종료| O["학습 결과 / 생성"]
```

### 15. 전체 흐름도 (AI 보충) — Ch6 Classification

```mermaid
flowchart TD
 A["SMS 데이터"] --> B["클래스 균형 / Label 0·1"]
 B --> C["SpamDataset: tokenize"]
 C --> D["Truncation + Padding"]
 D --> E["DataLoader: B × T"]
 F["사전학습 GPT"] --> G["requires_grad=False"]
 G --> H["out_head 교체: 768 → 2"]
 H --> I["마지막 TransformerBlock / final_norm 학습 허용"]
 E --> J["Forward: B × T × 2"]
 I --> J
 J --> K["[:, -1, :]: B × 2"]
 K --> L["Cross Entropy: Label과 비교"]
 L --> M["학습 대상 Weight만 갱신"]
```

### 16. 전체 흐름도 (AI 보충) — Ch6 LoRA / QLoRA

```mermaid
flowchart TD
 A["사전학습 GPT"] --> B["분류 Head 교체"]
 B --> C["기존 파라미터 Freezing"]
 C --> D["replace_linear_with_lora: Linear 탐색"]
 D --> E["LinearWithLoRA"]
 E --> F["기존 Linear: 고정"]
 E --> G["LoRALayer: A와 B 학습"]
 F --> H["두 출력 더하기"]
 G --> H
 H --> I["Loss / Backward"]
 I --> J["LoRA A·B 갱신"]
```

### 17. 전체 흐름도 (AI 보충) — Ch7 SFT

```mermaid
flowchart TD
 A["Instruction / Input / Output"] --> B["format_input: 지시문 구성"]
 B --> C["InstructionDataset: 답변 결합 / tokenize"]
 C --> D["custom_collate_fn: EOT 추가"]
 D --> E["Padding: 동일 길이"]
 E --> F["inputs = padded[:-1]"]
 E --> G["targets = padded[1:]"]
 G --> H["첫 EOT 유지, 추가 Padding은 -100"]
 F --> I["DataLoader / GPT Forward"]
 H --> J["Cross Entropy Loss"]
 I --> J
 J --> K["Backward / Weight 갱신"]
 K --> L["응답 생성"]
```

### 18. SFT 마스킹 상세 예시 (AI 보충) — Ch7 SFT

```mermaid
flowchart TD
 A["원본: 질문 10,20,30 / 답변 40,50"] --> B["EOT + 추가 Padding"]
 B --> C["Input: 10,20,30,40,50,50256,50256"]
 B --> D["Target: 20,30,40,50,50256,50256,50256"]
 D --> E["현재 실습: 20,30,40,50,50256,-100,-100"]
 E --> F["추가 Prompt Masking: -100,-100,40,50,50256,-100,-100"]
 C --> G["입력 토큰은 유지"]
 F --> H["답변과 EOT만 직접 Loss 계산"]
```

### 19. 전체 흐름도 (AI 보충) — Ch7 DPO

```mermaid
flowchart TD
 A["Prompt + Chosen"] --> P["Policy Model: 학습"]
 B["Prompt + Rejected"] --> P
 A --> R["Reference Model: 고정"]
 B --> R
 P --> PC["Policy Chosen logprob"]
 P --> PR["Policy Rejected logprob"]
 R --> RC["Reference Chosen logprob"]
 R --> RR["Reference Rejected logprob"]
 PC --> PD["model_logratios: Chosen - Rejected"]
 PR --> PD
 RC --> RD["reference_logratios: Chosen - Rejected"]
 RR --> RD
 PD --> L["logits = model - reference"]
 RD --> L
 L --> Z["Loss = -logsigmoid(beta * logits)"]
 Z --> U["Policy Weight만 갱신"]
```

### 20. DPO 로그 확률 계산 함수의 데이터 흐름 — Ch7 DPO

```mermaid
flowchart TD
 A["모델 logits: B × T × V"] --> B["마지막 위치 제외: B × (T-1) × V"]
 C["labels: B × T"] --> D["첫 위치 제외: B × (T-1)"]
 B --> E["log_softmax: Vocabulary 축"]
 D --> F["unsqueeze: B × (T-1) × 1"]
 E --> G["gather: 실제 정답 토큰의 logprob"]
 F --> G
 G --> H["squeeze: B × (T-1)"]
 I["Selection Mask: 필요한 위치"] --> J["Mask 적용 및 토큰별 집계"]
 H --> J
 J --> K["샘플별 로그 확률: B"]
```

---

## LLM 통합 복습

원본: [LLM/README.md](LLM/README.md)

### 21. 한 문장이 GPT의 학습 문제가 되는 과정

```mermaid
flowchart TD
 A["원문을 토큰 ID로 변환"] --> B["Ch.2 입력 토큰"]
 A --> C["Ch.2 한 칸 뒤의 정답 토큰"]
 B --> D["Ch.1~2 토큰 벡터에 위치 정보 더하기"]
 D --> E["Ch.3 Attention으로 앞 문맥 반영"]
 E --> F["Ch.4 GPT가 어휘별 점수 출력"]
 F --> G["Ch.5 예측 점수와 정답 비교"]
 C --> G
 G --> H["역전파 후 가중치 갱신"]
```

### 22. 블록을 쌓고 토큰을 하나 만드는 순서 — Ch 3과 4 Attention이 만든 결과는 어디에 쓰일까

```mermaid
flowchart TD
 A[Token IDs] --> B[Token Embedding + Position Embedding]
 B --> C[Dropout]
 C --> D[Transformer Block 반복]
 D --> E[Final LayerNorm]
 E --> F[Output Head]
 F --> G[Logits]
```

---

## Day 1 시퀀스 다이어그램

원본: AI Special Day 01 학습 기록. 기존 흐름도를 보존했다. Multi-Head 예제의 H와 C가 모두 4이므로 Shape의 숫자가 같더라도 축 순서를 구별해야 한다.

### 23. GPT 모델 학습의 전체 흐름 (12월 1일 아침 AI 보충)

```mermaid
sequenceDiagram
 participant T as 원문 및 Tokenizer
 participant D as Dataset 및 DataLoader
 participant E as Embedding
 participant A as CausalAttention
 participant G as 후속 GPT 연산
 participant L as Loss 및 Optimizer
 T->>D: 토큰 ID 시퀀스
 D->>D: Input/Target Shift 및 Batch 구성
 D->>E: inputs (8,4)
 E->>E: Token + Position Embedding
 E->>A: x (8,4,256)
 A->>A: QKV → 관계 점수 → Value 가중합
 A->>G: 문맥 벡터 (8,4,256)
 Note over G: Chapter 4 이후 상세 구현 예정
 G->>L: 최종 Logits (8,4,50257)
 D->>L: targets (8,4)
 L->>L: Cross Entropy 및 backward
 L-->>G: Gradient
 G-->>A: Gradient
 A-->>E: Gradient
 L->>L: optimizer.step으로 학습 파라미터 갱신
```

### 24. Chapter 2 입력 데이터와 Embedding 시퀀스

```mermaid
sequenceDiagram
 participant T as Tokenizer
 participant D as Dataset
 participant B as DataLoader
 participant E as Token Embedding
 participant P as Position Embedding
 participant X as Input Embedding
 T->>D: encode(raw_text)
 D->>D: X=ids[i:i+C], Y=ids[i+1:i+C+1]
 D->>B: 샘플 쌍 반환
 B->>E: inputs (8,4)
 Note over B: targets (8,4)는 Loss까지 보관
 E->>E: weight (50257,256)에서 ID 조회
 E->>X: token_embeddings (8,4,256)
 P->>P: 위치 0,1,2,3 조회
 P->>X: pos_embeddings (4,256)
 X->>X: Broadcasting 후 덧셈
 Note over X: 최종 (8,4,256)
```

### 25. Chapter 3 CausalAttention 시퀀스와 Tensor Shape

```mermaid
sequenceDiagram
 participant X as 입력 x
 participant Q as QKV Linear
 participant S as Score 및 Mask
 participant W as Softmax 및 Dropout
 participant V as Value 가중합
 X->>Q: x (2,6,3)
 Q->>Q: 독립 Linear 3→2
 Q->>S: Q,K 각각 (2,6,2)
 Q->>V: V (2,6,2)
 S->>S: K.transpose(1,2) → (2,2,6)
 S->>S: Q @ K 전치 → (2,6,6)
 S->>S: 미래 위치 -inf 마스킹
 S->>W: Score / sqrt(2)
 W->>W: softmax(dim=-1), dropout
 W->>V: 참조 비율 (2,6,6)
 V->>V: Attention Weight @ V
 Note over V: Context Vector (2,6,2)
```

### 26. Multi-Head Attention 시퀀스 (AI 보충, 분할형 구현)

```mermaid
sequenceDiagram
 participant X as Input Embedding
 participant P as QKV Projection
 participant H as 4개 Head
 participant C as Concat
 participant O as Output Linear
 X->>P: (8,4,256)
 P->>H: Q,K,V 각각 (8,4,256) 분할
 Note over H: 전체 (8,4,4,64) = B,H,C,Dh
 par Head 1
 H->>H: 4개 토큰 관계 계산
 and Head 2
 H->>H: 별도 관계 계산
 and Head 3
 H->>H: 별도 관계 계산
 and Head 4
 H->>H: 별도 관계 계산
 end
 H->>C: Head별 Context (8,4,64)
 C->>O: 결합 (8,4,256)
 O->>O: 최종 표현 (8,4,256)
```

---

## LVM Day 1 (전체 Day 3)

원본: [LVM 학습 기록](LVM/day-01/README.md). 이 절은 기존 기록의 텍스트 흐름과 Shape 표를 Mermaid로 재구성한 AI 보충 자료이며, 강의 원본 그림의 복제본이 아니다.

### 27. CNN 이미지 분류 전체 흐름

```mermaid
flowchart TD
 A["RGB 이미지"] --> B["Convolution: Kernel로 특징 계산"]
 B --> C["Activation"]
 C --> D["Pooling: 공간 축소"]
 D --> E["Conv / Activation / Pooling 반복"]
 E --> F["Flatten 또는 Global Pooling"]
 F --> G["FC: 분류 점수"]
```

### 28. Convolution 채널 계산

```mermaid
flowchart TD
 A["Input 6 × 6 × 3"] --> B["Kernel 3 × 3 × 3"]
 B --> C["각 위치: 채널 포함 27개 곱의 합"]
 C --> D["Stride 1, Padding 0"]
 D --> E["Feature Map 4 × 4 × 1"]
 E --> F["Activation Map"]
 G["필터 여러 개"] --> H["출력 채널 수 = 필터 수"]
 F --> H
```

### 29. Stride와 Pooling 비교

```mermaid
flowchart TD
 A["Input / Feature Map"] --> B["Stride: 이동 간격 조절"]
 A --> C["Pooling: 영역 내 값을 집계"]
 B --> D["건너뛴 위치는 Conv 계산하지 않음"]
 C --> E["Max 또는 Average 대표값 선택"]
 D --> F["공간 크기 감소 가능"]
 E --> F
```

### 30. VGG19 Shape 변화

```mermaid
flowchart TD
 A["224 × 224 × 3"] --> B["Conv stage 1 + Pool: 112 × 112 × 64"]
 B --> C["Stage 2: 56 × 56 × 128"]
 C --> D["Stage 3: 28 × 28 × 256"]
 D --> E["Stage 4: 14 × 14 × 512"]
 E --> F["Stage 5: 7 × 7 × 512"]
 F --> G["Flatten: 25088"]
 G --> H["FC 4096 → FC 4096 → FC 1000"]
```

### 31. ResNet18 표준 모델과 CIFAR-10 실습 비교

```mermaid
flowchart TD
 A["ImageNet: 224 × 224 × 3"] --> B["7 × 7 Conv s2 + MaxPool: 56 × 56 × 64"]
 B --> C["Layer1: 56 × 56 × 64"]
 C --> D["Layer2: 28 × 28 × 128"]
 D --> E["Layer3: 14 × 14 × 256"]
 E --> F["Layer4: 7 × 7 × 512"]
 F --> G["AvgPool 512 → FC 1000"]
 H["CIFAR: 32 × 32 × 3"] --> I["3 × 3 Conv s1 + Identity: 32 × 32 × 64"]
 I --> J["Layer1: 32 × 32 × 64"]
 J --> K["Layer2: 16 × 16 × 128"]
 K --> L["Layer3: 8 × 8 × 256"]
 L --> M["Layer4: 4 × 4 × 512"]
 M --> N["AvgPool 512 → FC 10"]
```

### 32. ResNet BasicBlock Residual

```mermaid
flowchart TD
 A["현재 Block 입력 x"] --> B["Conv 1 + BN + ReLU"]
 B --> C["Conv 2 + BN"]
 A --> D["Identity 또는 Projection Skip"]
 C --> E["Add"]
 D --> E
 E --> F["ReLU → 다음 Block"]
```

### 33. CIFAR-10 실습 학습 흐름

```mermaid
flowchart TD
 A["CIFAR-10 이미지"] --> B["Padding / Random Crop / Flip"]
 B --> C["Tensor / Normalize"]
 C --> D["DataLoader Batch"]
 D --> E["ResNet18 Forward"]
 E --> F["Prediction / Loss"]
 F --> G["Backward: Gradient"]
 G --> H["Optimizer: Weight Update"]
 H --> I{"Epoch 종료?"}
 I -->|아니오| D
 I -->|예| J["evaluate: Test set 평가"]
 J --> K["다음 Epoch 또는 종료"]
```

### 34. Attention 방향·길이·합

```mermaid
flowchart TD
 A["Q / K"] --> B["Dot Product: 방향과 크기 반영"]
 B --> C["Scale: sqrt(dk)로 나누기"]
 C --> D["Softmax: 참조 비중"]
 E["V 벡터"] --> F["비중만큼 길이 조절"]
 D --> F
 F --> G["Weighted Sum: 새로운 Context Vector"]
```

### 35. Vision Transformer 전체 Shape 흐름

```mermaid
flowchart TD
 A["Image H × W × C"] --> B["Patch 분할: N × P × P × C"]
 B --> C["Flatten: N × P²C"]
 C --> D["Linear Projection: N × D"]
 D --> E["CLS Concat: (N+1) × D"]
 E --> F["Position Embedding Add"]
 F --> G["Q/K/V Projection"]
 G --> H["Global Attention Map: (N+1) × (N+1)"]
 H --> I["Value 가중합 / Head Concat / Projection"]
 I --> J["Encoder Block 반복: (N+1) × D"]
 J --> K["첫 행 CLS: D"]
 K --> L["MLP Head → Class"]
```

### 36. ViT Encoder Pre-Norm

```mermaid
flowchart TD
 X["Token 입력"] --> N1["LayerNorm"]
 N1 --> A["Multi-Head Self-Attention"]
 A --> R1["Residual Add"]
 X --> R1
 R1 --> N2["LayerNorm"]
 N2 --> M["MLP"]
 M --> R2["Residual Add"]
 R1 --> R2
 R2 --> O["출력: 입력과 같은 Shape"]
```
