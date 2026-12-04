# ResNet18 vs ViT — Encoder 및 Classification 비교

AI Special Vision 복습 | 2026-12-04

강의 참고: 02_DNN_CNN.pdf (35페이지, Architecture / Building block), 03_Attention.pdf (5페이지, Architecture 2/2). 아래는 이해를 위한 AI 보충 정리이며, CIFAR-10용 ResNet18 실습과 기본 ViT 예시를 비교한다.

## 1. 전체 Encoder 구조 비교

```mermaid
flowchart TD
 subgraph CNN["ResNet18 (CIFAR-10 실습)"]
 A["Input Image"] --> B["Conv 3×3 + BN + ReLU"]
 B --> C["Layer 1: Residual Block ×2"]
 C --> D["Layer 2: Residual Block ×2"]
 D --> E["Layer 3: Residual Block ×2"]
 E --> F["Layer 4: Residual Block ×2"]
 F --> G["Feature Map"]
 end
 subgraph VIT["ViT"]
 H["Input Image"] --> I["Patch 분할 + Flatten"]
 I --> J["Linear Embedding"]
 J --> K["CLS Token concat + Positional Embedding add"]
 K --> L["Transformer Encoder Block 1"]
 L --> M["Transformer Encoder Block 2"]
 M --> N["Transformer Encoder Block N"]
 N --> O["Feature Tokens"]
 end
```

- ResNet18: Residual Block 8개(4개 stage × 2개). 표준 ImageNet용 stem은 7×7 Conv, stride 2, BN, ReLU, MaxPool을 사용하지만 CIFAR-10 실습에서는 3×3 Conv, stride 1, padding 1로 변경하고 MaxPool을 제거한다.
- ViT: Transformer Encoder Block을 depth만큼 반복한다(ViT-Base는 12개).
- 최초 Conv부터 특징 추출 영역에 포함된다. ViT에서는 patch embedding을 encoder 입력 준비 단계로 구분하기도 한다.

## 2. Block 내부 구조 비교

```mermaid
flowchart TD
 subgraph CNN["Residual BasicBlock 1개"]
 A["Input Feature x"] --> B["3×3 Conv"]
 B --> C["BatchNorm"]
 C --> D["ReLU"]
 D --> E["3×3 Conv"]
 E --> F["BatchNorm"]
 F --> G["Add"]
 A -->|"Skip Connection (필요시 1×1 Conv + BN)"| G
 G --> H["ReLU"]
 H --> I["Output Feature"]
 end
 subgraph VIT["Transformer Encoder Block 1개 (PreNorm)"]
 J["Input Token x"] --> K["LayerNorm"]
 K --> L["Multi-Head Self-Attention"]
 L --> M["Add"]
 J -->|"Skip Connection"| M
 M --> N["LayerNorm"]
 N --> O["FFN / MLP (Linear → GELU → Linear)"]
 O --> P["Add"]
 M -->|"Skip Connection"| P
 P --> Q["Output Token"]
 end
```

| 구분 | ResNet18 | ViT |
|---|---|---|
| 기본 단위 | Residual BasicBlock | Transformer Encoder Block |
| 특징 추출 | Convolution (학습된 Kernel로 국소 정보 결합) | Self-Attention (입력 Token 간 관계로 정보 결합) |
| 특징 가공 | Conv + ReLU | FFN / MLP |
| 활성화 함수 | ReLU | GELU 등 |
| 정규화 | BatchNorm | LayerNorm |
| Skip Connection | Block당 1회 | Block당 2회 |
| 반복 횟수 | 8개 | Depth만큼 |
| 학습 파라미터 | Kernel Weight, BN 등 | Q/K/V projection, output projection, FFN, LayerNorm 등 |

- Residual Block은 Conv 결과 데이터 자체가 아니라 Conv, BN, ReLU, Skip Connection을 묶은 구조다.
- ResNet의 Skip Connection은 입력과 출력의 크기가 다르면 1×1 Conv + BN으로 맞춘다. Layer 2~4의 첫 Block에서 stride 2로 해상도를 줄인다.
- ViT의 Self는 Q, K, V가 동일한 입력에서 생성된다는 의미다. Attention은 Token 간 정보 교환, FFN은 각 Token의 특징 가공을 담당한다.
- 두 모델 모두 Skip Connection은 Add이며 Concat이 아니다.

## 3. Block을 반복할 때 Tensor 변화

가정: CIFAR-10 RGB 32×32 이미지, ViT patch size 8, embedding dimension 256. ViT의 설정은 비교를 위한 예시이며 실습 모델의 실제 설정이라고 단정하지 않는다.

| 단계 | ResNet18 (H,W,C) | ViT (Token, Dimension) |
|---|---|---|
| 입력 | (32,32,3) | (32,32,3) |
| 초기 특징 생성 | (32,32,64) | (17,256) |
| Layer 1 / Block 1 | (32,32,64) | (17,256) |
| Layer 2 / Block 2 | (16,16,128) | (17,256) |
| Layer 3 / Block 3 | (8,8,256) | (17,256) |
| Layer 4 / Block 4 | (4,4,512) | (17,256) |

ResNet의 Layer 하나는 BasicBlock 2개이므로 위 표는 동일한 Block 개수를 일대일로 대응한 것이 아니다.

ViT 초기 Tensor 변화: 32×32 RGB → 16개 8×8 patch → flatten (16,192) → Linear (16,256) → CLS concat (17,256) → Positional Embedding add (17,256).

PyTorch의 Batch 포함 Shape은 CNN (B,C,H,W), ViT 예시 (B,N,D)이다. ResNet의 최종 feature는 (B,512,4,4), ViT는 (B,17,256)이다.

**핵심:** ResNet은 stage가 깊어지면서 공간 해상도를 줄이고 Channel을 늘린다. 기본 ViT는 Token 수와 Embedding Dimension을 유지하며 Token 표현을 갱신한다.

## 4. 최종 Classification 비교

```mermaid
flowchart TD
 subgraph CNN["ResNet18"]
 A["Feature Map (B,512,4,4)"] --> B["Global Average Pooling (B,512,1,1)"]
 B --> C["Flatten (B,512)"]
 C --> D["FC: Linear 512 → 10"]
 D --> E["Logits (B,10)"]
 end
 subgraph VIT["ViT"]
 F["Feature Tokens (B,17,256)"] --> FN["Final LayerNorm (일반적인 ViT)"]
 FN --> G["CLS Token 추출"]
 G --> H["CLS (B,256)"]
 H --> I["Linear Head: 256 → 10"]
 I --> J["Logits (B,10)"]
 end
 E --> K["Cross Entropy Loss"]
 J --> K
 L["Ground Truth labels (B,)"] --> K
 K --> Z["optimizer.zero_grad()"]
 Z --> M["loss.backward(): Gradient 계산"]
 M --> N["optimizer.step(): Weight Update"]
 N --> O["다음 Batch로 반복"]
 E --> P["Softmax / Argmax: 추론"]
 J --> P
```

| 구분 | ResNet18 | ViT |
|---|---|---|
| 전체 이미지 대표 특징 | 채널별 공간 평균 (GAP) | CLS Token |
| Classification Head 입력 | 512차원 | 256차원 (예시) |
| Logits | (B,10) | (B,10) |
| Ground Truth | (B,) 정수 Class index | 동일 |
| Loss 및 학습 | CrossEntropyLoss → backward → optimizer.step | 동일 |

PyTorch CrossEntropyLoss에는 Softmax를 따로 적용하지 않은 raw logits를 전달한다. 추론 확률이 필요하면 Softmax(dim=1)를 적용하고, 예측 Class만 필요하면 logits.argmax(dim=1)을 사용한다.

분류 모델에는 별도 Decoder가 필수적이지 않다. Encoder 특징은 Detection이나 Segmentation에도 사용할 수 있으며, 이 경우 목적에 맞는 Head/Decoder를 연결한다.

**최종 암기:** ResNet = Convolution 기반 Residual Block 반복. ViT = Self-Attention + FFN 기반 Transformer Encoder Block 반복. 특징 추출 방식은 다르지만 Classification 및 Loss/Weight 학습 원리는 같다.
