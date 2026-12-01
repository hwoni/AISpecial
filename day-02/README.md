# Day 02 GPT 아키텍처 개념 및 실습

2026년 12월 1일 · 교육 2일차

## 1. 강의 주제 및 학습 목표

입력 토큰이 멀티헤드 어텐션(Multi-Head Attention)과 트랜스포머 블록(Transformer Block)을 거쳐 다음 토큰의 로짓(Logits)으로 변환되는 과정을 이해한다. [공개 강의 자료](https://github.com/heury/llm_hands_on)

## 2. 핵심 개념 및 용어

- **멀티헤드 어텐션**은 쿼리·키·값(Q/K/V)의 특징 축을 여러 헤드로 나눈다. 각 헤드는 전체 입력 토큰을 대상으로 관계를 계산하며 출력 투영(Output Projection)이 헤드 결과를 섞는다.
- **층 정규화(LayerNorm)**는 토큰별 특징을 정규화하고 학습 가능한 스케일과 이동량을 적용한다.
- **순방향 신경망(Feed-Forward Network)**은 토큰별로 특징을 변환한다. 두 선형 계층 사이의 GELU가 비선형성을 더한다.
- **잔차 연결(Residual Connection)**은 부분 계층의 출력에 입력을 더해 정보와 기울기가 흐를 경로를 제공한다.

## 3. 동작 원리 및 아키텍처

토큰·위치 임베딩 → 트랜스포머 블록 반복 → 최종 LayerNorm → 출력 투영 순서로 계산한다. 학습 페이지에서 다룬 사전 정규화(Pre-LayerNorm) 구조는 Attention과 Feed-Forward 각각의 앞에 정규화를 적용하고 각 결과를 해당 입력에 더한다.

시퀀스 길이가 T이고 헤드 수가 H일 때, 순진한 구현에서 점수 텐서의 모양은 (B, H, T, T)다. 쿼리와 키를 내적한 뒤 미래 위치를 마스킹하고 키 축에 소프트맥스(Softmax)를 적용한다. 추론에서는 마지막 입력 위치의 로짓에서 다음 토큰을 고르고 입력 끝에 붙이는 과정을 반복한다.

## 4. 실습 코드 및 실행 방법

**AI 보충 예제.** PyTorch가 설치된 Python 환경에서 아래 셀을 실행하면 헤드 분할과 점수 텐서의 모양을 확인할 수 있다.

```python
import torch

batch, tokens, heads, head_dim = 2, 5, 4, 8
q = torch.zeros(batch, tokens, heads * head_dim)
k = torch.zeros_like(q)

# 토큰별 특징을 헤드로 나누고 헤드 축을 토큰 축 앞으로 이동한다.
q = q.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
k = k.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
scores = (q @ k.transpose(-2, -1)) / head_dim**0.5

# 각 헤드에서 모든 쿼리와 키 위치의 조합마다 점수가 하나 생긴다.
assert scores.shape == (batch, heads, tokens, tokens)
```

## 5. 교육 중 질문과 답변

- **헤드는 무엇을 나누나?** 선형 투영을 거친 Q/K/V의 특징 축을 나눈다. 각 헤드는 전체 토큰을 본다.
- **어텐션 점수가 왜 토큰 × 토큰인가?** 쿼리 위치 한 개와 키 위치 한 개의 벡터 내적이 점수 하나를 만들기 때문이다.
- **선형 변환과 `view`의 차이는?** 선형 변환은 가중치로 특징값을 계산한다. `view`는 조건을 만족할 때 텐서의 원소를 공유하면서 모양을 바꾼다.

## 6. 모바일 성능 분석 업무 적용 방안

**AI 보충 제안(미검증).** 공개 모델에서 입력 길이를 늘리며 첫 토큰 지연 시간(Time to First Token)과 피크 메모리를 함께 측정한다. 점수 행렬을 실제로 만드는 구현에서는 그 크기가 입력 길이의 제곱에 비례한다. 커널이 점수 행렬을 구체화하는지와 텐서의 연속 배치 변환이 복사를 유발하는지는 프로파일링으로 확인한다.

## 7. 핵심 요약 및 복습 항목

- Q/K/V의 특징 분할과 두 번의 축 교환을 텐서 모양으로 설명한다.
- Pre-LayerNorm, Attention, Feed-Forward, 잔차 연결의 순서를 복습한다.
- 토큰 ID에서 로짓까지 모양을 추적하고, 마지막 위치의 로짓으로 다음 토큰을 고르는 과정을 확인한다.

---

# 추가 학습 기록: Chapter 1~7 통합 시험 대비

2026년 12월 1일 · 교육 1~2일차 통합 복습

기존 기록과 강의 원본을 유지한다. 아래 강사 안내는 학습자가 전달한 내용이며, 코드 설명 및 예시는 AI 보충이다.

## 강사 강조 사항

- **Chapter 3, 4는 무조건 전체 코드 이해: 빈칸이 없는 부분까지 포함.**
- 나머지는 중요 개념 및 핵심 코드 위주.
- LLM 시험은 약 2~3문제라는 안내. 코드 변형 가능성은 학습자 예상이며 확정된 출제 방식은 아니다.
- Ch5: Loss, 학습 루프 중심. 로그는 후순위.
- Ch6: 출력층 교체, Freezing, Padding, Truncation. LoRA Target Modules는 참고.
- Ch7 SFT: 지시문, 데이터 생성, 마스킹. DPO: 동일 모델 2개, 입력 2개, 로그 확률 4개, Loss 구현 의미.
- 수식 증명보다 코드의 역할과 작성 이유 이해.

| 실습 | 기존 집계 빈칸 | 범위 |
|---|---:|---|
| Ch1 Vector Space | 0 | 핵심 |
| Ch2 Dataset | 16 | 핵심 |
| Ch3 Attention | 21 | 전체 필수 |
| Ch4 GPT Architecture | 19 | 전체 필수 |
| Ch5 Pretraining | 15 | 핵심 |
| Ch6 Classification | 9 | 핵심 |
| Ch6 LoRA | 9 | 핵심 |
| Ch7 SFT | 5 | 핵심 |
| Ch7 DPO | 9 | 핵심 |
| 합계 | 103 | 기존 집계 |

이번 저장에서는 원본 노트북 전체를 다시 검사하거나 실행하지 않았다. 아래 코드는 복습용 발췌이며 독립 실행 프로그램은 아니다.

## 전체 Chapter 연결 흐름 (AI 보충)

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


## Ch1 Vector Space

개념: 단어의 의미를 숫자 벡터로 표현하고 Cosine Similarity로 방향의 유사도를 비교한다.

Flow: GloVe 사전학습 벡터 로드 → 단어 유사도 → 유사 단어 검색 → 이질적인 단어 찾기.

### 전체 흐름도 (AI 보충)

```mermaid
flowchart TD
 A["run_gensim_tutorial()"] --> B["api.load: GloVe 단어 벡터"]
 B --> C["similarity: 두 단어의 방향 비교"]
 B --> D["most_similar: 가까운 단어 검색"]
 B --> E["doesnt_match: 그룹 내 이질적인 단어 찾기"]
```



`run_gensim_tutorial()`, `similarity()`, `most_similar()`, `doesnt_match()`의 목적 이해. 원본 빈칸은 없다는 기존 집계.

## Ch2 Dataset

개념: Tokenizer는 문자열을 토큰 ID로 변환, Embedding은 ID를 학습 가능한 벡터로 변환. BPE는 빈번한 쌍 병합, WordPiece는 확률적 기준, Unigram은 후보 어휘를 줄이며 적합한 토큰 조합을 찾는다. 위치 정보는 학습 가능한 위치 임베딩, Sinusoidal Encoding, RoPE 등으로 표현.

Flow: Text → Tokenizer → ID → Sliding Window → Input/Target → Dataset → DataLoader → Token + Position Embedding.

### 전체 흐름도 (AI 보충)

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



```python
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
strings = tokenizer.decode(integers)
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]
# GPTDatasetV1
input_chunk = token_ids[i:i+max_length]
target_chunk = token_ids[i+1:i+max_length+1]
return self.input_ids[idx], self.target_ids[idx]
# Embedding
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
token_embeddings = embedding_layer(input_ids)
```

Input [10,20,30]의 Target은 [20,30,40]. Stride는 샘플 시작점 이동 간격이며 다음 토큰 Shift와 다르다. DataLoader의 첫 인자는 dataset. Embedding Weight (6,3), ID (4,)이면 결과 (4,3). Position Embedding (T,D)는 Token Embedding (B,T,D)에 Broadcasting으로 더해진다.

기존 빈칸 정답: encode, decode, 1, 1, i, i, i, 1, i, 1, idx, idx, dataset, vocab_size, output_dim, input_ids.

## Ch3 Attention — 전체 필수

개념: Q는 찾는 특징, K는 검색 대상의 특징, V는 전달할 정보. Linear는 Weight로 새 특징을 계산하고 view는 원소를 유지하며 Shape을 바꾼다.

Flow: Input → Q/K/V → QK 내적 → Causal Mask → Scaling → Softmax → Dropout → V 가중합 → Context. Multi-Head에서는 Head 분리/결합 및 Output Projection 추가.

### 전체 흐름도 (AI 보충)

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

### Multi-Head 내부 Shape 흐름 (AI 보충 예시: H=12, D=64)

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

```mermaid
flowchart LR
 A["Wrapper 입력 x"] --> B["CausalAttention head 1"]
 A --> C["CausalAttention head 2"]
 B --> D["torch.cat: 마지막 차원 결합"]
 C --> D
```

Wrapper는 독립 CausalAttention 객체를 반복 생성한다. MultiHeadAttention은 Q/K/V 투영 후 특징 축을 나눠 Head별 계산을 수행한다. 두 실습은 전체 출력 차원 설정이 다를 수 있다.

### CausalAttention

```python
self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
self.register_buffer("mask", torch.triu(
    torch.ones(context_length, context_length), diagonal=1))
# forward
keys = self.W_key(x)
queries = self.W_query(x)
values = self.W_value(x)
attn_scores = queries @ keys.transpose(1, 2)
attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
attn_weights = self.dropout(attn_weights)
context_vec = attn_weights @ values
```

예시 B=2,T=6,d_in=3,d_out=2: 입력 (2,6,3), Q/K/V (2,6,2), K transpose (2,2,6), 점수 (2,6,6), 출력 (2,6,2).
register_buffer는 학습 파라미터가 아닌 Mask를 등록한다. triu(diagonal=1)은 미래 위치만 가리고 자기 자신은 허용한다. -inf는 Softmax 이후 0이 된다. Scaling은 내적 점수 과대화를 완화한다. Softmax는 Key 축에 적용하며 Dropout 이후 합은 반드시 1이 아니다. 마지막에 V를 가중합한다. 실행은 context_vecs = ca(batch).

### MultiHeadAttentionWrapper / MultiHeadAttention

Wrapper는 ModuleList로 독립 Attention을 생성하고 torch.cat([head(x) for head in self.heads], dim=-1)로 결합한다.

```python
self.head_dim = d_out // num_heads
# Q/K/V 각각에 적용
keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
keys = keys.transpose(1, 2)
attn_scores = queries @ keys.transpose(2, 3)
# mask, scaling, softmax, dropout 이후
context_vec = (attn_weights @ values).transpose(1, 2)
context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
context_vec = self.out_proj(context_vec)
```

Shape 예시 H=12,D=64: (B,T,768) → (B,T,12,64) → (B,12,T,64) → 점수 (B,12,T,T) → 가중합 (B,12,T,64) → (B,T,12,64) → (B,T,768). Head는 토큰이 아닌 특징 축을 분리한다. transpose는 행렬곱에 필요한 축 재배치, contiguous는 연속 메모리 배치, out_proj는 Head 정보 혼합.

기존 빈칸: Linear,d_in,d_out (3회), W_key,x,W_query,x,W_value,x,queries,keys,-torch.inf,softmax,values,ca.

## Ch4 GPT Architecture — 전체 필수

개념: LayerNorm은 토큰별 정규화, GELU는 비선형성, FFN은 특징 가공, Residual은 입력 및 기울기 흐름 경로 보존.

Flow: Token ID → Token + Position Embedding → Dropout → Transformer Blocks → Final Norm → Output Head → Logits → Generate.

### 전체 흐름도 (AI 보충)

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

### TransformerBlock 내부 흐름: Residual 두 번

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

### LayerNorm / Generate 세부 흐름

```mermaid
flowchart TD
 A["토큰별 특징 벡터"] --> B["mean / var: 마지막 차원"]
 B --> C["평균 빼고 sqrt(var + eps)로 나눔"]
 C --> D["scale 곱하고 shift 더함"]
 D --> E["동일 Shape 출력"]
```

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

```python
# LayerNorm
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
norm_x = (x - mean) / torch.sqrt(var + self.eps)
return self.scale * norm_x + self.shift

# FeedForward
self.layers = nn.Sequential(
    nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
    GELU(),
    nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
)
```

eps는 수치 안정성, scale/shift는 학습 가능. FFN 768→3072→GELU→768. Shape을 원래대로 복원하여 Residual 연결 가능.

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
# GPTModel 선언
self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
# forward
tok_embeds = self.tok_emb(in_idx)
pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
x = tok_embeds + pos_embeds
x = self.drop_emb(x)
x = self.trf_blocks(x)
x = self.final_norm(x)
logits = self.out_head(x)
```

(B,T) → (B,T,768) → (B,T,50257). 함수명 오류 주의: self.att, self.out_head.

```python
# generate_text_simple 핵심
with torch.no_grad():
    logits = model(idx_cond)
logits = logits[:, -1, :]
idx_next = torch.argmax(logits, dim=-1, keepdim=True)
idx = torch.cat((idx, idx_next), dim=1)
```

마지막 위치에서 다음 토큰 선택 후 기존 입력에 추가. Context Length 제한과 반복 생성도 이해한다.

기존 빈칸: mean,var,scale,shift,4,GELU,4,att,ff,vocab_size,context_length,vocab_size,pos_embeds,trf_blocks,out_head,no_grad,-1,argmax,cat.

## Ch5 Pretraining

개념: 다음 토큰 예측은 다중 분류이므로 Cross Entropy 사용. Epoch=전체 데이터 순회, Step=Optimizer 업데이트, Batch=샘플 묶음, Learning Rate=업데이트 크기 조절.

Flow: Dataset → DataLoader → GPTModel → Optimizer → Forward/Loss → Backward → Step → Validation → 반복.

### 전체 흐름도 (AI 보충)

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



```python
# calc_loss_batch
logits = model(input_batch)
loss = torch.nn.functional.cross_entropy(
    logits.flatten(0, 1), target_batch.flatten())
# train_model_simple
model.train()
for input_batch, target_batch in train_loader:
    optimizer.zero_grad()
    loss = calc_loss_batch(input_batch, target_batch, model, device)
    loss.backward()
    optimizer.step()
```

Logits (B,T,V)→(B*T,V), Target (B,T)→(B*T,). zero_grad는 Weight가 아니라 이전 Gradient를 초기화. backward는 Gradient 계산, step은 Weight 업데이트. model.train/eval은 모드 변경이며 no_grad는 Gradient 계산 비활성화. Adam은 Gradient 및 제곱 Gradient 이동평균, Muon은 행렬 업데이트 방향 정규화/직교화로 소개됨. 효율 차이는 환경에 따라 다르다.

실제 학습 로그(학습자 제공): Epoch 1 Train/Val 7.851/8.043, Epoch 7 2.268/6.143, Epoch 10 0.588/6.434. 기록된 Val Loss는 7에서 최소, 이후 증가: Overfitting 예시. track_tokens_seen은 누적 토큰 처리량이지 ID가 아니다.

기존 빈칸: cross_entropy,flatten,flatten,train,zero_grad,calc_loss_batch,backward,step,-1,argmax,idx_next,unsqueeze,squeeze,parameters,lr.

## Ch6 Classification

개념: Padding은 짧은 입력 길이 맞추기, Truncation은 긴 입력 자르기, Freezing은 기존 Weight 학습 제한.

Flow: SMS → 균형 조정/Label → Tokenization → Padding/Truncation → DataLoader → GPT 로드 → Freezing → Head 교체 → 일부 레이어 학습 → 분류.

### 전체 흐름도 (AI 보충)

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



```python
# SpamDataset 핵심 표현
encoded_text[:self.max_length]
encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
label = self.data.iloc[index]["Label"]
for param in model.parameters():
    param.requires_grad = False
num_classes = 2
model.out_head = torch.nn.Linear(BASE_CONFIG["emb_dim"], num_classes)
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True
for param in model.final_norm.parameters():
    param.requires_grad = True
logits = model(input_batch)[:, -1, :]
```

768→50257를 768→2로 변경. 출력 (B,T,2)에서 마지막 위치를 선택해 (B,2). Causal Attention으로 앞쪽 문맥 참고. 마지막 위치는 Padding일 수도 있음. 새 Linear는 기본 학습 가능. 일부 레이어만 학습하는 것은 실습의 선택.

기존 빈칸: self.max_length,pad_token_id,Label,-1,False,num_classes,-1,True,True.

## Ch6 LoRA / QLoRA

개념: 기존 Weight는 고정하고 작은 A/B만 학습. 예시 A (768,16), B (16,768). B=0으로 최초 기존 출력을 유지.

Flow: 사전학습 모델 → 분류 Head 교체 → Freezing → Linear 탐색 → LoRA 추가 → 출력 결합 → A/B 학습.

### 전체 흐름도 (AI 보충)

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



```python
self.A = nn.Parameter(torch.empty(in_dim, rank))
nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
self.B = nn.Parameter(torch.zeros(rank, out_dim))
# LoRALayer.forward
x = (self.alpha / self.rank) * (x @ self.A @ self.B)
# LinearWithLoRA.forward
return self.linear(x) + self.lora(x)
```

Alpha와 Rank는 Hyperparameter. Target Modules는 참고. QLoRA는 Base Model을 저비트로 양자화하고 Adapter를 학습. NF4는 정규분포를 고려한 비균일 양자화, Double Quantization은 Scale도 압축. BF16은 데이터 타입.

기존 빈칸: rank,rank,alpha,A,B,lora,Linear,False,replace_linear_with_lora.

## Ch7 SFT

개념: 지시문(Instruction), 선택적 추가 Input, 모범 답변(Response)을 구성해 다음 토큰 예측으로 학습한다.

Flow: Instruction/Input/Output → format_input → 답변 결합 → Tokenization → EOT/Padding → Input/Target Shift → Masking → DataLoader → Fine-tuning → 응답.

### 전체 흐름도 (AI 보충)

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

### SFT 마스킹 상세 예시 (AI 보충)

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

```python
# format_input
input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
# InstructionDataset
instruction_plus_input = format_input(entry)
response_text = f"\n\n### Response:\n{entry['output']}"
full_text = instruction_plus_input + response_text
self.encoded_texts.append(tokenizer.encode(full_text))
# custom_collate_fn
new_item = item.copy()
new_item += [pad_token_id]
padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
inputs = torch.tensor(padded[:-1])
targets = torch.tensor(padded[1:])
mask = targets == pad_token_id
indices = torch.nonzero(mask).squeeze()
if indices.numel() > 1:
    targets[indices[1:]] = ignore_index
```

EOT와 Padding ID=50256. Target [20,30,50256,50256,50256] → [20,30,50256,-100,-100]. indices=[2,3,4], indices[1:]=[3,4]. 첫 EOT는 문장 종료 학습에 필요. 나머지는 CE Loss에서 제외.

Prompt Masking은 Input의 질문/답변은 유지하고 Target의 질문 예측 위치를 -100으로 처리한다. 질문을 삭제하는 것이 아니다. Shift 유지. Input에는 -100을 넣을 수 없다. 현재 SFT 실습의 Padding Masking과 구분되는 추가 개선 사항.

예시: 지시문 [10,20,30], 답변 [40,50].
- Input [10,20,30,40,50,50256,50256]
- 기존 Target [20,30,40,50,50256,-100,-100]
- Prompt Masking Target [-100,-100,40,50,50256,-100,-100]

빈칸: pad_token_id,pad_token_id,-1,1,1.

## Ch7 DPO

개념: 동일 질문의 Chosen/Rejected 선호 쌍을 직접 학습. Policy만 업데이트하고 Reference는 고정. 별도 Reward Model이나 PPO 불필요.

Flow: Prompt+Chosen / Prompt+Rejected → Tokenization/Padding/Masking → 동일 Policy/Reference 모델 Forward → 로그 확률 4개 → 각 모델의 선호도 차이 → Policy-Reference 차이 → Loss → Policy 업데이트.

### 전체 흐름도 (AI 보충)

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

### DPO 로그 확률 계산 함수의 데이터 흐름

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

```python
chosen_full_tokens = tokenizer.encode(
    f"{prompt}\n\n### Response:\n{chosen_response}")
rejected_full_tokens = tokenizer.encode(
    f"{prompt}\n\n### Response:\n{rejected_response}")
# compute_logprobs
labels = labels[:, 1:].clone()
logits = logits[:, :-1, :]
log_probs = F.log_softmax(logits, dim=-1)
selected_log_probs = torch.gather(
    input=log_probs, dim=-1, index=labels.unsqueeze(-1)
).squeeze(-1)
```

gather는 실제 정답 ID에 해당하는 로그 확률만 추출. (B,T-1,V)→(B,T-1,1)→(B,T-1). Selection Mask로 대상 토큰만 집계. 앞선 복습에서는 실습이 평균을 사용한다고 설명했으며 일반적인 DPO는 합을 사용할 수도 있다.

```python
# compute_dpo_loss — 강사 강조
model_logratios = model_chosen_logprobs - model_rejected_logprobs
reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
logits = model_logratios - reference_logratios
losses = -F.logsigmoid(beta * logits)
```

모델 2개 × 입력 2개 = 로그 확률 4개. Policy Chosen-Rejected=5, Reference=2라면 logits=3. 양의 beta에서 logits가 커질수록 Loss 감소. logits는 KL Divergence 자체가 아니라 상대적 선호도 변화량. beta는 기준 모델 제약 관련 설정. Reference의 eval만으로 Gradient가 차단되는 것은 아니므로 no_grad 및 Optimizer 제외를 확인.

빈칸: chosen_response,rejected_response,1,-1,log_probs,model_chosen_logprobs,reference_chosen_logprobs,reference_logratios,logsigmoid.

## 추가 개념 및 교육 중 질문

- CPT는 전문 문서 추가 사전학습, SFT는 지시/답변 학습, RAG는 검색된 문서 활용, RAFT는 관련 근거와 방해 문서를 통해 근거 활용 학습.
- Reversal Curse, Hallucination, Catastrophic Forgetting: 지식 주입의 한계.
- RLHF/PPO: 답변 생성 → 사람 선호 순위 → Reward Model → PPO 최적화. DPO는 선호 쌍 직접 최적화.
- Linear와 View 차이: 특징값 계산과 Shape 변경.
- zero_grad: Weight 초기화가 아님. eval: Freezing이 아님.
- 처음부터 Padding=-100 가능? Target을 별도로 만들면 가능. Input에는 유효 ID만 사용.
- Target은 답변만인가? 실제로는 예측해야 하는 토큰이며 Prompt Masking 시 답변 중심으로 학습.
- DPO logits는 KL인가? 아니다. 기준 대비 선호도 차이.
- KV Cache는 이전 K/V 재사용으로 Decode 반복 연산을 줄이는 대신 메모리 사용. MoE는 Router가 일부 Expert 활성화.
- SRAM은 칩 내부 캐시 등에, DRAM은 대용량 작업 메모리에 사용. LPDDR은 DRAM 계열, UFS는 비휘발성 저장장치.

## 모바일 성능 분석 적용 (AI 보충, 미검증)

Context Length와 KV Cache에 따른 Prefill/Decode 지연 및 메모리, CPU/GPU/NPU 및 LPDDR/DMA-BUF 관찰, Perfetto 문서 기반 RAG와 분석 모범답변 SFT/RAFT 활용 검토.

## 복습 운영 원칙

- Ch3/4 전체 코드: 쉬운 개념 → 실습별 Flow → 함수별 코드와 작성 이유 → Shape → 원본 빈칸 → 변형 문제 → 오답 재학습.
- 나머지: 핵심 개념 → 전체 Flow → 주요 함수와 빈칸 → 핵심 문제.
- 수식보다 숫자/배열 예시를 우선한다. 원본 변수명 유지, 강의/AI 보충 구분, 불확실한 사항 명시.
- 문제는 하나씩 출제하고 답변 확인 후 오답 이유를 설명한다.
- 강사 원본은 수정하지 않고 기존 학습 기록을 보존한다.
