# Day 01 LLM 모델 이해와 확장

2026년 11월 30일 · 교육 1일차

## 1. 강의 주제 및 학습 목표

텍스트를 토큰으로 바꾸고 다음 토큰 예측용 데이터셋을 구성한다. 임베딩과 인과적 어텐션(Causal Attention)으로 문맥 벡터를 만드는 과정을 이해한다. [공개 강의 자료](https://github.com/heury/llm_hands_on)

## 2. 핵심 개념 및 용어

- BPE(Byte Pair Encoding)는 자주 등장하는 토큰 쌍을 반복해 병합한다. WordPiece와 Unigram은 각각 다른 기준으로 부분 단어 어휘를 구성한다.
- 입력과 정답은 한 토큰씩 어긋난다. 스트라이드(Stride)는 연속 샘플의 시작점 간격이다.
- 토큰 임베딩(Token Embedding)은 토큰 ID를 벡터로 변환한다. 위치 정보는 학습 가능한 위치 임베딩이나 RoPE(Rotary Position Embedding) 등의 방식으로 제공할 수 있다.

## 3. 동작 원리 및 아키텍처

텍스트를 토큰화한 뒤 입력과 정답을 만들고 토큰 및 위치 정보를 벡터로 표현한다. 인과적 어텐션은 쿼리(Query)와 키(Key)의 내적으로 참조 점수를 계산하고, 스케일링과 미래 위치 마스크를 적용한 뒤 소프트맥스(Softmax)로 가중치를 구한다. 이 가중치로 값(Value) 벡터를 합산하면 문맥 벡터가 된다.

## 4. 실습 코드 및 실행 방법

아래는 정답 토큰이 한 칸 이동하는 원리를 확인하는 독립 예제다. Python 3에서 실행할 수 있다.

```python
tokens = [10, 20, 30, 40]
inputs = tokens[:-1]
targets = tokens[1:]  # 각 입력 위치의 다음 토큰
assert list(zip(inputs, targets)) == [(10, 20), (20, 30), (30, 40)]
```

## 5. 교육 중 질문과 답변

- 위치 임베딩에 배치 차원이 없어도 되는 이유는? 같은 위치 벡터를 배치의 모든 샘플에 브로드캐스팅(Broadcasting)할 수 있다.
- 어텐션 가중치는 무엇을 뜻하나? 각 입력 위치의 값 벡터가 문맥 벡터에 얼마나 기여하는지 나타낸다.
- `model.eval()`의 역할은? 평가 모드로 전환해 드롭아웃(Dropout) 등의 동작을 바꾼다. 추론에서 기울기 계산을 생략하려면 별도로 `torch.no_grad()` 또는 `torch.inference_mode()`를 사용한다.

## 6. 모바일 성능 분석 업무 적용 방안

AI 보충 제안(미검증). 공개 샘플 트레이스에서 프레임 시간과 CPU 스케줄링 대기 시간 같은 특징으로 구간을 표현하고, 유사한 프레임 끊김(Jank) 사례가 검색되는지 평가한다.

## 7. 핵심 요약 및 복습 항목

- 입력과 정답의 오프셋, 배치 크기와 컨텍스트 길이를 구분한다.
- 짧은 입력으로 Query·Key·Value의 Shape와 마스크 적용 결과를 계산한다.
- GPT 전체 구현은 후속 실습에서 확인한다.


---

# 상세 학습 기록 및 실기시험 대비

2026-11-30 Day 1 기록의 공개 학습용 상세판. 기존 요약을 보존하고 아래에 개념과 코드 설명을 분리한다. 스페이스 최신 원문을 직접 다시 읽을 수 없는 상태이므로, 이전에 저장한 기록과 대화 내용 및 저장소의 공개 교안을 바탕으로 복원·보완한 내용이다. 스페이스와 바이트 단위로 동일한 복사본은 아니다. 강의 운영 관련 비공개 세부사항과 개인 정보는 공개 저장소에 포함하지 않는다.

## A. 개념 설명 (Theory)

### A-1. AI 발전과 신경망

강의 필기: 룰 기반 AI → 머신러닝 → 딥러닝 → 생성형 AI 및 추론·멀티모달. AlexNet(GPU 기반 CNN), ResNet(Residual Connection), Word2Vec(의미 벡터), AlphaGo/AlphaGo Zero/AlphaZero, Transformer, GAN/Diffusion, GPT-3, AlphaFold.

AI 보충: AlphaGo는 신경망과 MCTS를 결합하고, AlphaGo Zero는 인간 기보 없이 자기 대국으로 학습한다. AlphaZero는 동일 학습 알고리즘을 여러 게임에 적용한다. GPT-3에서는 파라미터뿐 아니라 학습 데이터 규모도 중요하다.

| 용어 | 의미 |
|---|---|
| Scalar / Vector / Matrix / Tensor | 숫자 하나 / 숫자 배열 / 행렬 / 다차원 배열 |
| Dot Product | 대응 원소 곱의 합. 방향과 크기를 반영 |
| Cosine Similarity | 벡터 크기를 제거한 방향 유사도. 직교가 의미적 무관함을 반드시 보장하지는 않음 |
| Matrix Multiplication | 앞 행렬 열과 뒤 행렬 행의 크기가 일치해야 함. PyTorch에서 @ |
| Linear | 입력 특징을 학습 가능한 Weight와 Bias로 변환 |
| Gradient Descent | Loss가 작아지도록 파라미터를 업데이트하는 최적화 원리 |
| Activation | 비선형성 추가. Sigmoid, Tanh, ReLU 등 |
| Softmax | 여러 점수를 합이 1인 분포로 변환 |
| Sigmoid | 각 값을 독립적으로 0~1 범위로 변환 |
| log / exp | 확률 곱을 로그의 합으로 바꿔 underflow 완화 등 |
| Cross Entropy | 정답과 예측 분포의 차이를 반영하는 손실 |
| KL Divergence | 두 확률 분포의 차이를 측정 |
| Perplexity | exp(평균 토큰 Cross Entropy); 동일 평가 조건에서 낮을수록 좋음 |

학습: Forward(예측) → Loss(정답 비교) → Backpropagation(Chain Rule로 Gradient 계산) → Optimizer(Weight 업데이트). Forward 자체는 Weight를 바꾸지 않는다.

### A-2. 언어 모델과 토큰화

RNN은 순차 처리 및 장거리 문맥 처리에 한계가 있다. Transformer는 Attention으로 학습 시 토큰 위치의 연산을 병렬화할 수 있지만 GPT의 자기회귀 생성은 다음 토큰 단위로 순차 진행한다.

| 모델 | 구조 |
|---|---|
| BERT | Encoder 중심, 양방향 문맥 |
| GPT | Decoder-only, causal mask |
| T5 | Encoder-Decoder; Encoder 양방향, Decoder 자기회귀 |

- BPE: 빈도가 높은 토큰 쌍을 반복 병합.
- WordPiece: 결합의 통계적 유용성을 고려.
- Unigram: 큰 후보 집합에서 불필요한 토큰을 제거.
- Special Token: BOS/EOS/PAD 등 구조 및 제어용.
- Word2Vec: 단어를 벡터로 표현. 벡터 연산, 유사 단어 검색, 차원 축소 시각화와 연결.
- Token ID는 사전 번호이며 ID 숫자 자체의 크기가 의미 유사도를 나타내지는 않는다.

### A-3. Dataset, Embedding 및 위치 정보

예시(설명용 토큰 ID): [10,20,30,40] → Input [10,20,30], Target [20,30,40]. 원문에서 정답을 자동 생성하는 자기지도학습(Self-supervised Learning)이다. 학습 시 X와 Y를 직접 비교하는 것이 아니라 모델의 예측과 Y를 비교한다.

| 항목 | 의미 |
|---|---|
| Vocabulary Size | 전체 토큰 종류 수 |
| Embedding Dimension | 토큰 하나를 표현하는 벡터 차원 수 |
| Batch Size | 한 번에 처리하는 샘플 개수 |
| Context Length / max_length | 샘플당 토큰 개수 |
| Stride | 다음 샘플의 시작 위치 이동 간격 |
| Tensor Rank | Tensor 축 개수. 벡터의 차원 수와 별개 |

위치 표현: 학습 가능한 절대 Position Embedding(Chapter 2 실습), Sinusoidal(차원마다 다른 주기의 sin/cos), Relative Bias(Attention Score에 상대 거리 정보 추가), RoPE(Q/K를 위치별로 회전하여 상대 위치를 반영). 같은 위치 임베딩은 Batch의 모든 샘플에 Broadcasting으로 더할 수 있다.

### A-4. 전체 LLM 학습 흐름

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

Day 1의 주요 실습은 Context Vector 생성까지였다.

### A-5. Attention과 Q/K/V

동일한 입력 임베딩 x에 각각 독립적으로 초기화된 Linear Weight를 적용해 Query, Key, Value를 만든다. 학습을 시작하기 전부터 세 Weight는 서로 다르다. 같은 W_query는 각 토큰에 공유되지만 입력 벡터가 다르므로 출력 Query는 달라질 수 있다.

| 항목 | 역할 | 검색 비유 |
|---|---|---|
| Query | 찾고자 하는 특징 | 검색어 |
| Key | 비교할 특징 | 검색 태그 |
| Value | 실제로 전달할 정보 | 검색 결과 본문 |

AI 보충 예시: “나는 사과를 먹었다”를 3개 토큰이라고 가정한다(실제 토크나이저 출력 아님).

| 토큰 | Q | K | V |
|---|---|---|---|
| 나는 | [1,0] | [1,0] | [2,1] |
| 사과를 | [0,1] | [0,2] | [1,5] |
| 먹었다 | [1,2] | [1,0] | [3,2] |

'먹었다'의 Query [1,2]와 모든 Key를 내적하면 [1,4,1]. sqrt(2)로 scaling한 후 Softmax를 적용하면 약 [0.0968,0.8064,0.0968]. 이 비율로 V를 가중합하면 약 [1.29,4.32]가 된다. 숫자는 설명용이며 실제 벡터의 특징은 학습으로 결정된다.

Causal Mask는 미래 토큰의 Score를 -inf로 채워 Softmax 이후 가중치를 0으로 만든다. 각 토큰은 자기 자신과 이전 토큰만 참조할 수 있다. Scaling은 큰 내적값으로 Softmax가 포화되는 현상을 완화한다. Attention Weight는 다음 토큰 확률이 아니라 Value의 참조 가중치다. Dropout 이전에는 행별 가중치 합이 1이며 학습 중 Dropout 이후에는 합이 반드시 1인 것은 아니다.

Multi-Head Attention은 여러 Head의 서로 다른 표현을 통해 문맥을 처리한다. 분할형 구현에서 head_dim=d_out//num_heads. Wrapper 방식과 출력 차원 관계가 다를 수 있다.

### A-6. GPT Model 및 Transformer Block (AI 보충, Chapter 4 연결)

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

| 구성 요소 | 역할 |
|---|---|
| LayerNorm | 각 토큰의 특징 차원을 정규화 |
| Scale / Shift | 정규화 결과를 학습 가능한 파라미터로 조정 |
| Attention | 토큰 간 정보 결합 |
| FeedForward | 토큰별 특징 가공; 실습에서 E→4E→E |
| GELU | 비선형 활성화. 상세 학습은 강사 제외 안내 |
| Residual Connection | 원래 입력을 더해 정보 및 Gradient 흐름을 유지 |
| Output Head | 임베딩 차원에서 Vocabulary 크기로 투영 |
| Logits | 다음 토큰의 정규화 이전 예측 점수 |

Shape: B=Batch, C=Context, E=Embedding Dimension, V=Vocabulary Size.

| 단계 | Shape |
|---|---|
| Token IDs | (B,C) |
| Token Embedding | (B,C,E) |
| Position Embedding | (C,E) |
| Transformer 입력/출력 | (B,C,E) |
| Final LayerNorm | (B,C,E) |
| Output Head | (B,C,V) |
| 마지막 위치 Logits | (B,V) |
| 선택한 토큰 | (B,1) |

생성은 마지막 위치의 Logits에서 토큰을 선택하고 현재 입력 뒤에 붙여 반복한다. 학습에서는 모든 위치의 다음 토큰을 예측하고 정답과 비교할 수 있다.

## B. 코드 설명 (Implementation)

원본 교안은 수정하지 않는다. 아래는 기존 실습 기록 및 저장소에 보존된 교안에서 확인한 핵심 정답과 해설이다. 코드 조각은 원본 Notebook의 변수 및 클래스 정의가 실행된 상태에서 사용한다.

### B-1. Chapter 2 Dataset & Embedding

원본: [Chapter 2](../llm_hands_on_/Chapter_2_Exercise_Dataset.ipynb)

```python
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
strings = tokenizer.decode(integers)

enc_text = tokenizer.encode(raw_text)
enc_sample = enc_text[50:]  # 예제의 시작 위치
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]
```

```python
# Dataset 내부
input_chunk = token_ids[i:i+max_length]
target_chunk = token_ids[i+1:i+max_length+1]
# __getitem__ 내부
# return self.input_ids[idx], self.target_ids[idx]

# create_dataloader_v1 내부
dataloader = DataLoader(dataset, batch_size=batch_size,
    shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
```

Dataset은 입력/정답 쌍을 구성하고 DataLoader는 Batch를 공급한다. Stride와 Target Shift는 별개다. 실습에서 batch_size=1, stride=1, shuffle=False인 경우 첫 입력 [40,367,2885,1464], 첫 정답 [367,2885,1464,1807], 다음 입력 [367,2885,1464,1807], 다음 정답 [2885,1464,1807,3619].

```python
vocab_size = 6
output_dim = 3
input_ids = torch.tensor([2, 3, 5, 1])
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
token_embeddings = embedding_layer(input_ids)
# Weight: (6,3), 결과: (4,3)
```

```python
# 마지막 Embedding 실습 — 복습 중점
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
max_length = 4
dataloader = create_dataloader_v1(raw_text, batch_size=8,
    max_length=max_length, stride=max_length, shuffle=False)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)
token_embeddings = token_embedding_layer(inputs)
context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(max_length))
input_embeddings = token_embeddings + pos_embeddings
```

| 변수 | Shape |
|---|---|
| token_embedding_layer.weight | (50257,256) |
| inputs / targets | (8,4) |
| token_embeddings | (8,4,256) |
| pos_embedding_layer.weight | (4,256) |
| pos_embeddings | (4,256) |
| input_embeddings | (8,4,256) |

Embedding은 전체 테이블에서 입력 ID에 해당하는 행을 조회한다. Position Embedding은 Batch 축 없이 더해도 Broadcasting된다. Batch Size와 Context Length는 독립이며, 동일 B×C라도 일반 Attention의 점수 수는 B×C²에 비례한다.

### B-2. Chapter 3 CausalAttention

원본: [Chapter 3](../llm_hands_on_/Chapter_3_Excercise_Attention.ipynb). 강사 중요 강조.

```python
# __init__ 내부
self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

# forward 내부
keys = self.W_key(x)
queries = self.W_query(x)
values = self.W_value(x)

attn_scores = queries @ keys.transpose(1, 2)
attn_scores.masked_fill_(
    self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
attn_weights = torch.softmax(
    attn_scores / keys.shape[-1]**0.5, dim=-1)
attn_weights = self.dropout(attn_weights)
context_vec = attn_weights @ values
return context_vec
```

```python
ca = CausalAttention(d_in, d_out, context_length, 0.0)
context_vecs = ca(batch)
print(context_vecs.shape)
```

| 단계 | Shape |
|---|---|
| x | (2,6,3) |
| Linear weight | (2,3) |
| Q, K, V | (2,6,2) |
| keys.transpose(1,2) | (2,2,6) |
| Attention Score / Weight | (2,6,6) |
| Context Vector | (2,6,2) |

transpose의 인자는 축 번호이며 순서 (1,2)와 (2,1)는 같은 교환이다. Batch 축은 보존한다. `ca(batch)`는 nn.Module.__call__을 통해 forward를 호출하고 Hook 등을 처리한다. 변수명 오류가 있었다면 레이어 선언명과 호출명을 일치시키고 클래스 정의 셀부터 다시 실행한다.

### B-3. Chapter 4 GPT (Day 1 미완료, 연결 복습용)

원본: [Chapter 4](../llm_hands_on_/Chapter_4_Excercise_GPT.ipynb). 아래는 저장소 버전의 TODO 주변에 이미 채워져 있는 코드이며 Day 1 독립 실습 완료를 의미하지 않는다.

```python
# LayerNorm.forward
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
norm_x = (x - mean) / torch.sqrt(var + self.eps)
return self.scale * norm_x + self.shift

# FeedForward.__init__ 내부
self.layers = nn.Sequential(
    nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
    GELU(),
    nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
)
```

```python
# TransformerBlock.forward
shortcut = x
x = self.norm1(x)
x = self.att(x)
x = self.drop_shortcut(x)
x = x + shortcut
shortcut = x
x = self.norm2(x)
x = self.ff(x)
x = self.drop_shortcut(x)
x = x + shortcut
return x
```

```python
# GPTModel.__init__의 핵심
self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
self.drop_emb = nn.Dropout(cfg["drop_rate"])
self.trf_blocks = nn.Sequential(
    *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
self.final_norm = LayerNorm(cfg["emb_dim"])
self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

# GPTModel.forward
batch_size, seq_len = in_idx.shape
tok_embeds = self.tok_emb(in_idx)
pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
x = tok_embeds + pos_embeds
x = self.drop_emb(x)
x = self.trf_blocks(x)
x = self.final_norm(x)
logits = self.out_head(x)
return logits
```

```python
# generate_text_simple
for _ in range(max_new_tokens):
    idx_cond = idx[:, -context_size:]
    with torch.no_grad():
        logits = model(idx_cond)
    logits = logits[:, -1, :]
    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
    idx = torch.cat((idx, idx_next), dim=1)
return idx
```

추가 필기: `model.eval()`은 평가/추론 모드로 전환해 Dropout을 비활성화한다. LayerNorm Scale/Shift 자체를 동결하는 것은 아니다. Gradient 계산은 `torch.no_grad()` 또는 `torch.inference_mode()`로 생략한다. 파라미터의 Gradient 계산을 동결하려면 `requires_grad_(False)`를 사용한다.

## C. 실제 교안 빈칸 및 TODO 정답표 (Exam Practice)

저장소에 보존된 Chapter 2~4 Notebook의 소스 셀을 직접 읽어 확인했다. 셀 번호는 Markdown을 포함한 Notebook 전체 셀의 1-based 순서다. 아래 Chapter 2, 3의 물음표 위치는 실제 교안에 있는 실행 코드 기준이며 힌트 주석의 물음표는 중복 집계하지 않는다. Chapter 4는 저장소 버전에 정답이 이미 채워진 TODO가 있으므로 실제 출제 빈칸 형태라고 단정하지 않는다.

### C-1. Chapter 2: 실제 물음표

| 셀 | 원본 문제 | 순서대로 정답 |
|---|---|---|
| 1 | `tokenizer.????(text, allowed_special=...)` | encode |
| 1 | `tokenizer.????(integers)` | decode |
| 2 | `enc_sample[????:context_size+?????]` | 1, 1 |
| 3 | `token_ids[???? : ???? + max_length]` | i, i |
| 3 | `token_ids[???? + ???? : ???? + max_length + ????]` | i, 1, i, 1 |
| 3 | `return self.input_ids[????], self.target_ids[????]` | idx, idx |
| 4 | `DataLoader(????, ...)` | dataset |
| 6 | `torch.nn.Embedding(????, ????)` | vocab_size, output_dim |
| 6 | `embedding_layer(????)` | input_ids |

### C-2. Chapter 3: 실제 물음표

| 셀 | 원본 문제 | 순서대로 정답 |
|---|---|---|
| 1 | `self.W_query = nn.????(????, ????, bias=qkv_bias)` | Linear, d_in, d_out |
| 1 | `self.W_key = nn.????(????, ????, bias=qkv_bias)` | Linear, d_in, d_out |
| 1 | `self.W_value = nn.????(????, ????, bias=qkv_bias)` | Linear, d_in, d_out |
| 1 | `keys = self.????(????)` | W_key, x |
| 1 | `queries = self.?????(????)` | W_query, x |
| 1 | `values = self.?????(????)` | W_value, x |
| 1 | `attn_scores = ???? @ ????.transpose(1, 2)` | queries, keys |
| 1 | `masked_fill_(..., ????)` | -torch.inf |
| 1 | `attn_weights = torch.????(...)` | softmax |
| 1 | `context_vec = attn_weights @ ????` | values |
| 2 | `context_vecs = ????(batch)` | ca |

### C-3. Chapter 4: 교안의 TODO 위치 (저장소 버전은 채워져 있음)

| 셀 | TODO 위치 | 정답 코드 핵심 |
|---|---|---|
| 3 | LayerNorm 통계량 | mean, var |
| 3 | LayerNorm 학습 파라미터 | self.scale * norm_x + self.shift |
| 3 | FeedForward | 4 * cfg["emb_dim"], GELU() |
| 4 | Attention 호출 | x = self.att(x) |
| 4 | FeedForward 호출 | x = self.ff(x) |
| 4 | 토큰 임베딩 | nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) |
| 4 | 위치 임베딩 | nn.Embedding(cfg["context_length"], cfg["emb_dim"]) |
| 4 | 출력층 | nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False) |
| 4 | 임베딩 합산 | x = tok_embeds + pos_embeds |
| 4 | 블록 통과 | x = self.trf_blocks(x) |
| 4 | 최종 Logits | logits = self.out_head(x) |
| 5 | 추론 Gradient 생략 | with torch.no_grad(): |
| 5 | 마지막 위치 선택 | logits = logits[:, -1, :] |
| 5 | Greedy Decoding | torch.argmax(logits, dim=-1, keepdim=True) |
| 5 | 토큰 이어붙이기 | torch.cat((idx, idx_next), dim=1) |

### C-4. AI 추가 복습 문제 (실제 교안 빈칸과 구분)

```python
pos_embeddings = pos_embedding_layer(torch.____(max_length))
input_embeddings = ____ + ____
attn_weights = torch.softmax(attn_scores / keys.shape[____]**0.5, dim=____)
model.____()
```

정답: arange; token_embeddings, pos_embeddings; -1, -1; eval.

## D. 개인 학습 질문과 답변 / 복습

| 질문 | 핵심 답변 |
|---|---|
| 50개 건너뛰는 이유? | 예제 시작 위치; 필수 아님 |
| Y를 왜 한 칸 미루나? | 다음 토큰을 정답으로 구성 |
| 같은 idx를 반환하는 이유? | 이미 Shift된 Input/Target의 짝을 반환 |
| iter / next의 역할? | 반복자 생성 / 다음 Batch 가져오기 |
| Embedding Dimension은 숫자 개수인가? | 토큰 하나의 벡터 차원 수. 숫자 개수와 같지만 Tensor Rank와 구분 |
| Position Embedding이 왜 2차원인가? | 위치를 공유하며 Broadcasting |
| Q/K/V 행렬은 학습 후에 달라지나? | 초기 Weight부터 독립적으로 다르며 학습으로 각자 업데이트 |
| bias=qkv_bias 의미? | 학습 가능한 Bias 사용 여부 |
| transpose(1,2) 의미? | 토큰 축과 벡터 축 교환 |
| Scaling과 Softmax 차이? | 내적값 크기 조정 / 참조 가중치 분포 생성 |
| Attention Weight가 다음 토큰 확률인가? | 아님. Value를 참조하는 가중치 |
| ca(batch)가 forward를 호출하는 이유? | nn.Module.__call__이 forward 실행 |
| model.eval()이 Scale/Shift를 동결하나? | 아님. 평가 모드 전환과 Gradient 계산은 별개 |

시험 대비 우선순위(개인 학습 기록): CausalAttention은 강사 중요 강조. GELU는 강사 학습 제외 안내. Chapter 2의 “아래 결과를 보면 한국어는 Exaone, 중국어는 Qwen의 Tokenizer 성능이 좋습니다” 문구 아래는 강사 시험 제외 안내로 기록. Multi-Head Attention의 출제 제외 여부는 미확인. 실제 시험 범위는 강사 안내와 해당 차수 교안을 우선한다.

- [ ] Embedding 및 Broadcasting 다시 설명
- [ ] Q/K/V 초기화와 Weight 업데이트 구분
- [ ] 작은 숫자로 Attention 내적과 가중합 직접 계산
- [ ] Chapter 2, 3 교안 빈칸을 무힌트로 채우기
- [ ] Chapter 4의 LayerNorm, TransformerBlock, GPTModel, 생성 루프 복습
- [ ] eval/train/no_grad 차이 확인

코드의 정확한 실행 여부 및 독립 실기 성취도는 이 문서 생성 과정에서 검증하지 않았다. 강의 PDF 원문은 직접 대조하지 않았으며, 저장소의 Notebook 버전과 개인 첨부본 간 차이는 있을 수 있다.
