# On-Device AI Day 2 – Model & Inference Optimization

> 2026-12-08 오전 강의 및 AVD 3·4·5번 실습 대비 정리. 강의 원본이 아닌 학습 요약이며, 중요도는 확인한 Notebook 기준으로 실제 시험 출제를 확정하지 않는다.

**학습 목표:** 모델 품질을 최대한 유지하면서 모델 크기, 메모리 사용량, 메모리 접근량, 연산량 및 Inference Latency를 줄이는 방법을 이해한다.

## 1. 최적화 대상별 정리

| 최적화 대상 | 최적화 방법 | 대표 기술 | 직접 구현 실습 |
|---|---|---|---|
| Weight 표현 크기 | 비트 수 감소 | Quantization, GPTQ, AWQ | Day 1 |
| Weight 개수 | 불필요한 Weight 제거 | **Magnitude Pruning, Wanda**, SparseGPT | 5번 |
| 모델 자체의 크기 | 작은 모델을 학습 | **Knowledge Distillation** | 3번 |
| Attention 연산량 | 일부 Attention 생략 | Longformer, BigBird, SpAtten | - |
| KV Cache 저장량 | 불필요한 KV 제거 | **H2O, SnapKV** | 4번 |
| KV Cache 접근량 | 필요한 KV만 읽기 | Quest | - |
| KV Cache 표현 크기 | 비트 수 감소 | KIVI, TurboQuant | - |
| KV Cache 구조 | Head 또는 차원 감소 | GQA, MLA | - |
| FFN 연산량 | 필요한 연산만 수행 | MoE, Deja Vu | - |
| Target Decode 횟수 | 여러 Token을 한꺼번에 검증 | **Speculative Decoding** | 5번 |
| Draft Token 수락률 | Tree 형태의 후보 생성 | **EAGLE** | 5번 |
| Draft Forward 횟수 | 여러 Token을 동시에 예측 | **DFlash**, DSpark | 5번(DFlash) |
| 중간 데이터 접근량 | 여러 Operator 결합 | Operator/Kernel Fusion | - |
| Attention 메모리 접근량 | Tiling 및 중간 데이터 저장 최소화 | FlashAttention | - |
| Peak Memory | 입력을 작은 영역으로 분할 처리 | Patch-Based Inference | - |

## 2. 크게 세 가지로 분류

```mermaid
flowchart TD
    A[On-Device AI Optimization]
    A --> B[모델 자체 경량화]
    A --> C[추론 중 RAM 최적화]
    A --> D[추론 중 실행 효율 최적화]

    B --> B1[Weight Quantization]
    B --> B2[Weight Pruning]
    B --> B3[Knowledge Distillation]
    B1 --> B11[GPTQ / AWQ]
    B2 --> B21[Magnitude / Wanda]
    B2 --> B22[SparseGPT]
    B3 --> B31[Response / Feature-based KD]

    C --> C1[KV Cache]
    C --> C2[Activation]
    C1 --> C10[KV Cache Bytes 계산]
    C1 --> C11[H2O / SnapKV]
    C1 --> C12[KIVI / TurboQuant]
    C1 --> C13[GQA / MLA]
    C2 --> C21[Operator Fusion]
    C2 --> C22[FlashAttention]
    C2 --> C23[Patch-Based Inference]

    D --> D1[Memory Traffic 최적화]
    D --> D2[Compute 최적화]
    D1 --> D11[Quest]
    D1 --> D12[Speculative Decoding]
    D12 --> D13[EAGLE / DFlash]
    D12 --> D14[MTP / DSpark]
    D2 --> D21[Sparse Attention / Longformer / BigBird / SpAtten]
    D2 --> D22[MoE / Deja Vu]
    D2 --> D23[Compiler / Kernel Fusion]

    classDef practice fill:#174C91,stroke:#60A5FA,color:#FFFFFF,stroke-width:2px;
    class B21,B31,C10,C11,D12,D13 practice;
```

**파란색:** Day 2 AVD 3·4·5번 실습에서 직접 구현하는 항목. 나머지는 이론 분류이며 Day 1 Quantization은 색상 표시에서 제외한다.

| RAM 저장 대상 | 데이터의 특징 | 대표 최적화 기술 |
|---|---|---|
| Weight | 모델 로딩 시 확보하는 파라미터 | Quantization, Pruning, KD |
| KV Cache | Inference 중 생성되어 이전 Token의 K, V를 보관 | H2O, SnapKV, KIVI, GQA, MLA |
| Activation | Layer Input/Output 및 중간 연산 데이터; 사용 후 해제 또는 재사용 | Operator Fusion, FlashAttention, Patch-Based Inference |

KV Cache 및 Activation 최적화는 일반적으로 모델 Binary 크기를 바꾸지 않고 추론 중 RAM 사용량을 줄이는 방식이다. Memory Traffic 최적화는 RAM Capacity 감소와 구분한다.

| 분류 | 핵심 질문 |
|---|---|
| 모델 자체 경량화 | 모델을 어떻게 더 작게 만들 것인가? |
| 추론 중 메모리 최적화 | 메모리를 어떻게 적게 저장하고 읽을 것인가? |
| 추론 중 연산 최적화 | 연산을 어떻게 적게, 빠르게 수행할 것인가? |

각 기술의 효과는 겹칠 수 있다. Speculative Decoding은 연산 방식을 변경하여 Memory Bandwidth 병목을 완화한다.

## 3. Pruning & Sparsity

**실습 5-1번 / 중요도 ★★★★★**

불필요한 Weight를 제거하여 메모리 사용량과 연산량을 줄이는 기술이다.

### 3.1 Pruning 방법 비교

| 기술 | Weight 제거 기준 | 남은 Weight 보정 |
|---|---|---|
| Magnitude | Weight 절댓값 | X |
| Saliency | Weight 제거에 따른 Loss 변화 | 방법에 따라 다름 |
| OBD | Hessian 대각 성분을 이용한 Loss 변화 | 일반적으로 재학습 |
| OBS | Inverse Hessian을 이용한 Loss 변화 | O |
| SparseGPT | OBS 기반 Layer-wise Pruning | O |
| **Wanda** | Weight 절댓값 × Input Activation Norm | X |

### 3.2 Magnitude vs Wanda

```mermaid
flowchart TD
    A[Pretrained Model] --> B[Magnitude Pruning]
    A --> C[Wanda Pruning]
    B --> D[Weight 절댓값 계산]
    C --> E[Calibration Input Activation 수집]
    E --> F[Weight 절댓값 × Activation L2 Norm]
    D --> G[Importance 계산]
    F --> G
    G --> H[Pruning Mask 생성]
    H --> I[Weight에 Mask 적용]
    I --> J[Pruned Model]
```

| 구분 | Magnitude | Wanda |
|---|---|---|
| Weight 사용 | O | O |
| Input Activation 사용 | X | O |
| Calibration 필요 | X | O |
| Hessian 계산 | X | X |
| 재학습 | X | X |
| 실습 구현 | Layer의 전체 Weight 기준 | Row별 동일 Sparsity |

```python
# Magnitude
importance = W.abs()

# Wanda
importance = W.abs() * activation_norm

# 공통: Pruning Mask 적용
W.mul_(mask)
```

Wanda에서는 Weight가 작더라도 Input Activation이 크면 중요한 Weight로 판단할 수 있다. Calibration 과정에서 Forward Hook으로 입력 Activation을 수집하고 L2 Norm을 계산한다.

### 3.3 Pruning Granularity

| 종류 | 제거 단위 |
|---|---|
| Fine-grained | 개별 Weight |
| Pattern | 정해진 Weight 패턴 |
| Vector | 벡터 단위 |
| Kernel | Kernel 단위 |
| Channel | 전체 Channel |
| N:M | 일정 개수마다 정해진 비율의 Weight 제거 |

Weight를 0으로 만든다고 실제 메모리 사용량과 연산 시간이 무조건 감소하지는 않는다. Sparse Storage Format(CSR, CSC 등)과 Sparse 연산을 지원하는 Kernel 및 Hardware가 필요하다.

## 4. Knowledge Distillation (KD)

**실습 3번 / 중요도 ★★★★★**

큰 Teacher Model의 지식을 이용하여 작은 Student Model을 학습시키는 기술이다. Inference 중의 최적화가 아니라 Training 과정에서 모델을 경량화하는 기술이다.

```mermaid
flowchart TD
    A[Training Input] --> B[Teacher Model]
    A --> C[Student Model]
    B --> D[Teacher Output / Feature]
    C --> E[Student Output / Feature]
    D --> F[Distillation Loss]
    E --> F
    E --> G[Classification Loss]
    H[Ground Truth] --> G
    F --> I[Total Loss]
    G --> I
    I --> J[Backpropagation]
    J --> K[Student Weight Update]
```

Teacher Model은 고정하고 Student Model만 학습한다. 실제 제품에는 학습 완료된 Student만 배포할 수 있다.

### 4.1 Knowledge Distillation 종류

| 종류 | 비교 대상 | 대표 Loss | 실습 |
|---|---|---|---|
| Response-based | 최종 Logits 및 확률 분포 | Soft Target Loss | O |
| Feature-based | 중간 Layer의 Feature | Cosine Loss, MSE Loss | O |
| Relation-based | Feature 간 관계 | Relation Loss | X |

### 4.2 실습 ① Response-based KD

Teacher의 정답 확률뿐 아니라 다른 Class의 확률 분포까지 Student가 학습한다. Temperature를 높이면 Softmax 확률 분포가 완만해지며 Class 간 관계를 학습하기 쉬워진다.

```python
with torch.no_grad():
    teacher_logits = teacher(inputs)

student_logits = student(inputs)

soft_targets = F.softmax(teacher_logits / T, dim=-1)
soft_prob = F.log_softmax(student_logits / T, dim=-1)
```

최종 Loss: $L_{total}=\alpha L_{soft}+(1-\alpha)L_{CE}$

Soft Target Loss에는 Temperature에 따른 Gradient 크기를 보정하기 위해 $T^2$를 적용한다. Hard Label CE에는 일반 Student Logits와 정답 Label을 사용한다.

### 4.3 실습 ② Feature-based KD

| 방식 | 학습 방법 |
|---|---|
| Cosine Loss | Teacher와 Student Feature 방향을 유사하게 학습 |
| MSE Loss | Teacher와 Student Feature 값을 유사하게 학습 |
| Regressor | Teacher와 Student의 다른 Feature Shape을 맞춤 |

```mermaid
flowchart LR
    A[Teacher Hidden Feature] --> D[Feature Loss]
    B[Student Hidden Feature] --> C[Regressor]
    C --> D
    D --> E[Student Weight Update]
```

실습에서는 Teacher VGGCifar9, Student VGGCifar5 구조를 사용한다. CosineEmbeddingLoss에서는 동일 방향을 목표로 하는 target ones를 사용한다. MSE 방식은 Regressor로 Student Feature 차원을 맞춘 후 Teacher Feature와 비교한다. 두 방식 모두 Classification Loss와 가중합을 계산한다.

## 5. Efficient Transformer – KV Cache Optimization

**실습 4번 / 중요도 ★★★★★**

LLM Decode 과정에서 이전 Token의 Key와 Value를 저장하고 재사용하는 것이 KV Cache이다. Token이 늘어날수록 KV Cache가 증가하므로 Memory Capacity와 Memory Bandwidth 문제가 발생한다.

### 5.1 KV Cache 메모리 계산

```python
total_bytes = (
    2 * batch_size
    * n_layers
    * n_kv_heads
    * head_dim
    * seq_len
    * dtype_bytes
)
```

| 변수 | 의미 |
|---|---|
| 2 | Key + Value |
| batch_size | Batch 개수 |
| n_layers | Transformer Layer 개수 |
| n_kv_heads | KV Head 개수 |
| head_dim | Head당 Dimension |
| seq_len | 저장된 Token 개수 |
| dtype_bytes | FP32=4, FP16=2, INT8=1 |

GQA에서는 Query Head와 KV Head 개수가 다르므로 반드시 n_kv_heads를 사용한다.

### 5.2 KV Cache 최적화 기술 비교

| 기술 | 최적화 방법 | Capacity 감소 | Traffic 감소 | 실습 |
|---|---|---|---|---|
| StreamingLLM | 초기 Token과 최근 Token 유지 | O | O | 예제 |
| **H2O** | 누적 Attention Score 기반 제거 | O | O | O |
| **SnapKV** | 최근 Query Attention 기반 제거 | O | O | O |
| Quest | 현재 Query에 필요한 KV Page만 읽기 | X | O | X |
| KIVI | KV Cache 양자화 | O | O | X |
| TurboQuant | Rotation 및 비균일 양자화 | O | O | X |
| GQA | KV Head 공유 | O | O | X |
| MLA | KV를 저차원 Latent로 압축 | O | O | X |

효과는 구현 및 하드웨어에 따라 달라질 수 있다.

### 5.3 H2O (Heavy Hitter Oracle)

Attention Score가 높은 Token과 최근 Token을 남긴다.

```mermaid
flowchart TD
    A["Attention Score B,H,Q,K"] --> B[Query Dimension 기준 Sum]
    B --> C["Token별 Importance B,H,K"]
    C --> D[최근 Token 보호]
    D --> E[Top-K 선택]
    E --> F[중요하지 않은 KV 제거]
```

```python
scores = attn_kv.sum(dim=-2)

recent_size = budget // 2
scores[..., -recent_size:] = float("inf")
```

| Tensor | Shape |
|---|---|
| Attention Score | [B, H, Q, K] |
| Query 기준 Sum | [B, H, K] |
| 최종 Score | [B, H, K] |

실제 H2O는 Decode 과정에서 Attention 중요도를 누적하는 방식이며, 실습은 주어진 Attention Tensor의 Query 차원을 합산하여 중요도를 계산한다. 최근 Token의 score를 inf로 만들어 Top-K 선택 시 보호한다.

### 5.4 SnapKV

Prefill 단계에서 최근 Query들의 Attention Score를 이용하여 앞으로 중요할 것으로 예상되는 KV Cache를 선택한다.

```mermaid
flowchart TD
    A["Attention Score B,H,Q,K"] --> B[최근 Query Window 선택]
    B --> C[Query Dimension 기준 Sum]
    C --> D[Max Pooling]
    D --> E[최근 Token 보호]
    E --> F[Top-K 선택]
    F --> G[KV Cache 압축]
```

```python
w = min(window, Q)
scores = attn_kv[:, :, -w:, :].sum(dim=-2)

half = kernel // 2
pooled_scores = scores.clone()
for j in range(K):
    start = max(0, j - half)
    end = min(K, j + half + 1)
    pooled_scores[:, :, j] = (
        scores[:, :, start:end].max(dim=-1).values
    )

scores = pooled_scores
scores[:, :, -w:] = float("inf")
```

| 구분 | H2O | SnapKV |
|---|---|---|
| Attention 참조 범위 | 누적 Attention | 최근 Query Window |
| Importance | Attention Sum | Attention Sum + Max Pooling |
| 최근 Token 유지 | O | O |
| 주요 최적화 시점 | Decode 중 | Prefill 이후 |
| 목적 | KV Cache 감소 | KV Cache 감소 |

## 6. Efficient Transformer – Speculative Decoding

**실습 5-2번 / 중요도 ★★★★★**

모델 크기를 줄이는 것이 아니라 Inference 중 Decode 단계에서 Memory Bandwidth 병목을 완화하는 기술이다.

### 6.1 기존 LLM Inference의 문제

| 구분 | Prefill | Decode |
|---|---|---|
| 처리 방식 | 입력 Token 병렬 처리 | Token 순차 생성 |
| 대표 연산 | GEMM | GEMV (Batch 1 기준) |
| 대표 병목 | Compute-bound | Memory-bound |
| Weight 재사용 효율 | 높음 | 낮음 |

일반적인 병목 경향이며 하드웨어, Batch, Context 길이에 따라 달라질 수 있다.

Decode에서는 Token 하나를 생성할 때마다 큰 모델의 Weight를 반복적으로 읽어야 한다. Speculative Decoding은 작은 모델이 여러 Token을 먼저 예측하고 큰 모델이 한 번에 검증함으로써 Weight 재사용 효율을 높인다.

### 6.2 Speculative Decoding Flow

```mermaid
flowchart TD
    A[Input Token] --> B[Draft Model]
    B --> C[여러 Token 순차 예측]
    C --> D[Target Model]
    D --> E[GEMM 병렬 Verification]
    E --> F[Accept / Reject]
    F --> G[일치하는 Prefix 채택 및 다음 Token 보정]
    G --> H[KV Cache Rollback]
    H --> I[Output Token]
    I --> B
```

| 구분 | 최적화 효과 |
|---|---|
| Model Size | 감소하지 않음 |
| Memory Capacity | Draft Model 추가로 증가 가능 |
| Memory Traffic | 큰 모델의 반복적인 Weight Read 감소 |
| Compute Intensity | 증가 |
| Decode Latency | 감소 가능 |
| Weight Update | 없음 |

### 6.3 실습 함수별 정리

| 함수 | 역할 |
|---|---|
| greedy_step() | Token 하나 예측 |
| greedy_decode() | 기존 순차 Decode |
| draft_tokens() | 작은 모델로 여러 Token 예측 |
| verify_draft() | 큰 모델에서 병렬 검증 |
| accept_draft() | 일치하는 Prefix 채택 |
| speculative_decode() | 전체 흐름 및 KV Cache 관리 |

```python
# Draft Token 생성
for _ in range(gamma):
    x, cache = greedy_step(model, x, cache)
    drafted.append(x)

drafted = torch.cat(drafted, dim=-1)
```

```python
# Target Model Verification
verify_ids = torch.cat([x, drafted], dim=-1)

result = target(
    verify_ids,
    past_key_values=cache,
    use_cache=True
)
preds = result.logits[0].argmax(-1)
```

검증 결과는 앞에서부터 비교하고 처음 불일치하는 Token 이후의 Draft 후보는 버린다. Target의 예측 Token을 추가하고 KV Cache도 이에 맞춰 Rollback한다. 모든 Draft가 맞으면 Target의 추가 Token을 사용할 수 있다. 실습은 greedy decoding 기준이며 일반적인 sampling에서는 분포 보존을 위한 acceptance/rejection 규칙이 필요하다.

### 6.4 Speculative Decoding 발전 과정

| 기술 | 기존 방식의 문제 | 해결 방법 | 실습 |
|---|---|---|---|
| **Speculative Decoding** | 큰 모델의 순차 Decode | 작은 모델 예측 + 큰 모델 병렬 검증 | O |
| MTP | 별도 Draft Model 연산 비용 | Target Hidden State 활용 | X |
| **EAGLE** | 단일 후보 경로의 낮은 수락 가능성 | Tree 방식으로 여러 후보 생성 | O |
| **DFlash** | 작은 모델에서도 순차 연산 발생 | Draft Token 병렬 생성 | O |
| DSpark | 병렬 생성 시 Token 간 의존성 부족 | 경량 순차 Head를 통한 보정 | X |

```mermaid
flowchart TD
    A[기존 LLM Decode] --> B[Speculative Decoding]
    B --> C[큰 모델 검증 병렬화]
    C --> D[EAGLE]
    D --> E[Hidden State 재사용 및 Tree 후보 생성]
    C --> F[DFlash]
    F --> G[Draft Token 생성까지 병렬화]
    G --> H[DSpark]
    H --> I[Token 간 순차 의존성 보완]
```

### 6.5 EAGLE 실습

하나의 Draft Module에서 여러 후보 경로를 생성하고 Target Model에서 한꺼번에 검증한다.

```mermaid
flowchart TD
    A[Target Hidden State] --> B[Draft Module]
    B --> C[Token A]
    B --> D[Token B]
    C --> E[Token C]
    C --> F[Token D]
    D --> G[Token E]
    E --> H[Target Verification]
    F --> H
    G --> H
    H --> I[가장 길게 일치하는 경로 선택]
```

| 실습 항목 | 핵심 |
|---|---|
| Tree Attention Mask | 자신의 조상 및 자신, 공통 Prefix 참조 |
| Position IDs | Tree Depth에 맞게 설정 |
| Tree Verification | 여러 후보 경로 병렬 검증 |
| Tree Acceptance | 가장 길게 일치하는 경로 선택 |

### 6.6 DFlash 실습

DFlash는 Target Model의 Hidden State를 이용하여 Draft Token 생성 과정까지 병렬화한다.

```text
일반 SD : 순차 예측 → 병렬 검증
EAGLE   : Tree 예측 → 병렬 검증
DFlash  : 병렬 예측 → 병렬 검증
DSpark  : 병렬 예측 + 순차 보정 → 병렬 검증
```

Parallel Block Drafting에서 여러 MASK 위치에 해당하는 Hidden State를 선택하고 Logits를 계산한 후 argmax로 Token을 선택한다. Diffusion 모델의 세부 학습 과정은 개념 위주로 이해한다.

DSpark는 병렬 예측에서 뒤쪽 Token의 acceptance가 떨어지는 Suffix Decay를 완화하기 위해 경량 Sequential Head로 이전 Token에 따른 transition bias를 반영하며, confidence 및 GPU utilization을 고려한 verification scheduler를 사용한다.

## 7. Hardware-aware Optimization

**직접 구현 실습 없음 / 개념 위주**

| 기술 | 최적화 방법 | 주요 효과 |
|---|---|---|
| Compiler Optimization | 하드웨어에 적합하게 연산 변환 | 실행 효율 향상 |
| Operator Fusion | 여러 Operator 결합 | 중간 데이터 접근 감소 |
| Kernel Fusion | 여러 연산을 하나의 Kernel로 실행 | Kernel Launch 및 Memory Traffic 감소 |
| FlashAttention | Tiling, Online Softmax 활용 | Attention Memory Traffic 감소 |
| Patch-Based Inference | 입력을 작은 영역으로 분할 처리 | Peak Memory 감소 |

```mermaid
flowchart TD
    A[기존 방식] --> B[Conv]
    B --> C[Memory Write / Read]
    C --> D[Batch Normalization]
    D --> E[Memory Write / Read]
    E --> F[ReLU]
    F --> G[Output]
    H[Fusion 방식] --> I[Conv + BN + ReLU]
    I --> J[Output]
```

FlashAttention은 기존 Attention의 수학적 결과를 유지하면서 SRAM과 DRAM/HBM 간 데이터 이동을 줄인다. Attention Score Matrix 전체를 외부 메모리에 저장하는 대신 작은 Block 단위로 처리한다. Sparse Attention처럼 Attention 자체를 생략하는 방식은 아니다.

## 8. Day 2 전체 최적화 효과 비교

| 기술 | Model Size | Peak Memory | Memory Traffic | 연산량/실행 효율 |
|---|---|---|---|---|
| Quantization | 감소 | 감소 가능 | 감소 | HW 의존 |
| Pruning | 감소 가능 | 감소 가능 | 감소 가능 | HW 의존 |
| Knowledge Distillation | 감소 | 감소 | 감소 | 개선 |
| Sparse Attention | 유지 | 감소 가능 | 감소 가능 | 개선 가능 |
| KV Cache Pruning | 유지 | 감소 | 감소 | 개선 가능 |
| KV Quantization | 유지 | 감소 | 감소 | HW 의존 |
| Quest | 유지 | 대체로 유지 | 감소 | 개선 가능 |
| GQA / MLA | 구조 변경 | 감소 | 감소 | 개선 가능 |
| MoE | 증가 가능 | 구조 의존 | 구조 의존 | 활성 연산 효율화 |
| Speculative Decoding | 증가 가능 | 증가 가능 | Target Read 감소 | 병렬화 |
| EAGLE | 증가 가능 | 증가 가능 | Target Read 감소 | 수락률 개선 |
| DFlash | 증가 가능 | 증가 가능 | Target Read 감소 | Draft 병렬화 |
| Kernel Fusion | 대체로 유지 | 감소 가능 | 감소 | 실행 효율화 |
| FlashAttention | 유지 | 감소 | 감소 | 실행 효율화 |
| Patch-Based Inference | 유지 | 감소 | 증가 가능 | 구조 의존 |

모바일 시스템 성능 분석 관점에서는 모델 자체의 크기, Peak Memory, Memory Traffic 및 실제 Latency를 구분해 측정해야 한다. Speculative Decoding 등의 효과는 수락률 및 Draft 비용에 따라 달라지며 전체 시스템 Traffic이나 Latency 감소가 보장되지는 않는다.

## 9. Day 2 실습 및 시험 대비 체크리스트

| 실습 | 반드시 이해해야 하는 코드 | 우선순위 |
|---|---|---|
| 3번 KD | Teacher no_grad() | ★★★★★ |
| 3번 KD | Temperature 및 Softmax | ★★★★★ |
| 3번 KD | Soft Target Loss + CE Loss | ★★★★★ |
| 3번 KD | CosineEmbeddingLoss | ★★★★★ |
| 3번 KD | Regressor + MSE Loss | ★★★★★ |
| 4번 KV | KV Cache Bytes 계산 | ★★★★★ |
| 4번 KV | H2O Attention Sum | ★★★★★ |
| 4번 KV | SnapKV Query Window | ★★★★★ |
| 4번 KV | SnapKV Max Pooling | ★★★★★ |
| 5번 Pruning | Magnitude Importance | ★★★★★ |
| 5번 Pruning | Wanda Activation Norm | ★★★★★ |
| 5번 Pruning | Threshold 및 Mask 생성 | ★★★★★ |
| 5번 SD | Draft Token 생성 | ★★★★★ |
| 5번 SD | Target Verification | ★★★★★ |
| 5번 SD | Accept / Reject | ★★★★★ |
| 5번 SD | KV Cache Rollback | ★★★★☆ |
| 5번 EAGLE | Tree Attention Mask | ★★★★★ |
| 5번 EAGLE | Tree Acceptance | ★★★★★ |
| 5번 DFlash | Parallel Block Drafting | ★★★★★ |
| 기타 이론 | 최적화 목적 및 동작 원리 구분 | ★★☆☆☆ |

## 10. 최종 암기 사항

| 기술 | 한 문장으로 기억하기 |
|---|---|
| Quantization | Weight의 비트 수를 줄인다. |
| Magnitude Pruning | 절댓값이 작은 Weight를 제거한다. |
| Wanda | Weight와 Input Activation을 함께 보고 제거한다. |
| Knowledge Distillation | 큰 모델의 지식을 작은 모델에 학습시킨다. |
| H2O | 누적 Attention이 높은 KV를 남긴다. |
| SnapKV | 최근 Query를 기준으로 중요한 KV를 남긴다. |
| Quest | 필요한 KV만 읽는다. |
| KIVI / TurboQuant | KV Cache 비트 수를 줄인다. |
| GQA / MLA | KV Cache 구조를 경량화한다. |
| Speculative Decoding | 큰 모델의 검증을 병렬화한다. |
| EAGLE | 여러 후보 경로를 만들어 검증 수락률을 높인다. |
| DFlash | 작은 모델의 예측까지 병렬화한다. |
| DSpark | 병렬 예측의 Token 간 의존성을 보완한다. |
| Kernel Fusion | 연산 사이 불필요한 메모리 접근을 줄인다. |
| FlashAttention | Attention의 메모리 접근을 효율화한다. |

**Day 2 핵심: Pruning, Knowledge Distillation, KV Cache Pruning, Speculative Decoding.**

실습 우선순위는 오전 이론과 앞서 확인한 AVD Notebook 기준이다. 코드 예시는 핵심 연산 위주의 학습용 발췌로 독립 실행 가능한 전체 코드는 아니다. 오후 실습 이후 함수별 Tensor Shape, 전체 실행 Flow, 빈칸 예상 문제를 추가할 수 있다.

### 실습 원본

- [3. Knowledge Distillation](hands_on/Practice_materials/3.%20%5BAVD%5D%20Knowledge%20Distillation.ipynb)
- [4. KV Cache Pruning](hands_on/Practice_materials/4.%20%5BAVD%5D%20KV%20Cache%20Pruning.ipynb)
- [5. Speculative Decoding](hands_on/Practice_materials/5.%20%5BAVD%5D%20Speculative%20Decoding.ipynb)
