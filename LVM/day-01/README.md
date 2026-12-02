# LVM 1일차 — Introduction / DNN / CNN / ResNet18 / Attention / ViT

2026-12-02 | 전체 AI Special Day 03. 강의 및 질문 기록. 실제 실습 실행은 개인 학습 예정. 원본: [Intro](https://github.com/hwoni/AISpecial/blob/main/LVM/01_Intro.pdf), [DNN/CNN](https://github.com/hwoni/AISpecial/blob/main/LVM/02_DNN_CNN.pdf), [Notebook](https://github.com/hwoni/AISpecial/blob/main/LVM/Workspace/01_ResNet18_CIFAR10.ipynb). 시험 대비 별도 문서: [PRACTICE_EXAM.md](https://github.com/hwoni/AISpecial/blob/main/LVM/day-01/PRACTICE_EXAM.md).

## 1. 강의 주제 및 학습 목표
이미지 분류 모델의 학습 원리부터 CNN과 ResNet의 구조까지 이해한다. CIFAR-10으로 ResNet18의 모델 구성, 학습, 추론, 중간 특징 및 커널 관찰 방법을 익힌다. 강사 설명과 AI 보충을 구분한다.

## 2. 핵심 개념 및 용어 — Chapter 1 Introduction
- 정보량: 사건이 희귀할수록 정보량 -log p가 크다. Entropy는 실제 분포 p 기준 평균 정보량, Cross Entropy는 실제 분포 p를 q로 표현할 때 평균 코딩 비용이다.
- AI 보충: 공장 비유로 실제 제품 비율 p와 예측 비율 q가 다르면 평균 코딩 비용이 커진다. Cross Entropy를 줄이는 방향으로 모델 파라미터 θ(Weight 등을 포함)를 조정한다. 파라미터 개수를 직접 결정하는 지표는 아니다.
- Epoch: 전체 학습 데이터 한 바퀴. Batch Size: 한 번에 처리하는 샘플 수. Iteration: Batch 단위 처리 횟수. 마지막 Batch는 작을 수 있다.
- CIFAR-10: RGB 32×32, 10개 클래스, 학습 50,000장/테스트 10,000장. 클래스별 6,000장.
- 강의 진행: 오늘 ResNet, 이후 ViT, DETR, U-Net 실습 예정.

## 3. 동작 원리 및 아키텍처 — Chapter 2 DNN/CNN
### DNN (p.2–13)
Perceptron → MLP → DNN. Perceptron은 가중합과 임계값으로 이진 분류하며 AND/OR는 가능하지만 XOR은 단일 선형 경계로 불가능하다. MLP는 여러 층과 비선형 활성화로 특징 및 차원을 변환한다. LLM FFN과 연결해서 이해했다. DNN은 여러 Hidden Layer를 쌓은 모델이다. Overfitting을 피하고 일반화해야 하며 Early Stopping을 사용할 수 있다.

Sigmoid는 이진 분류 확률, Logit은 log(p/(1-p)), Sigmoid는 그 역변환이다. **강사 강조: Sigmoid 미분 최대값 0.25.** 깊은 층에서 작은 미분값이 곱해지면 Vanishing Gradient가 발생할 수 있다. ReLU는 음수 입력에서 기울기 0. AI 보충: 죽은 ReLU 가능성.

Softmax는 여러 Logit을 합이 1인 확률(PMF)로 변환한다. max logit을 전체에서 빼도 확률은 동일하며 수치 안정성을 높인다. Temperature가 낮으면 분포가 날카롭고 높으면 평평해진다. 강사는 환각과 Temperature 조절을 언급했으나 AI 보충: 환각 제거를 보장하지 않는다.

Backpropagation: 강사는 수식 유도보다 Loss와 Gradient(편미분)의 개념을 강조했다. Weight ← Weight − learning rate × gradient. 뒤에서 앞으로 Chain Rule을 적용하고 여러 경로의 기울기는 합산한다. 학습은 Activation, Weight, Gradient 등을 저장하므로 추론보다 메모리가 더 필요하다(강사 예시 10배는 고정 비율 아님).

**p.12–13 중요:** BCE: 고양이 정답 1, 예측 .8이면 -ln(.8). CE: one-hot 정답 [1,0,0,0], 예측 [.7,.2,.05,.05]이면 -ln(.7). Regression은 연속값 예측(MSE/MAE, RMSE 등), Classification은 클래스 예측(Sigmoid/Softmax, BCE/CE, Accuracy/F1 등). PMF는 이산 확률, PDF는 연속 확률밀도. p.11은 강의에서 건너뜀.

### CNN (p.14–32)
CNN도 DNN이다. 얼굴처럼 특징들의 관계를 이용하고 FC의 큰 파라미터 수를 줄이는 데 유리하다. 수학적 convolution은 커널을 뒤집지만 일반 CNN은 cross-correlation 방식(뒤집지 않음)을 사용한다. 커널의 Weight는 학습된다.

p.18: 6×6×3 입력에 3×3×3 커널 1개, stride 1/padding 0 → 4×4×1. 위치 하나당 곱셈 27회, 덧셈 26회. 커널 깊이는 입력 채널과 같으며 출력 채널 수는 커널 개수다. 입력 채널별 결과를 합산해 출력 채널 하나를 만든다. 여러 필터의 결과를 쌓는다. p.19: 100×100 입력에서 FC 1000개 노드면 1000만 Weight; CNN은 위치마다 동일한 Weight를 공유한다. Local connectivity는 강사 별도 설명이 없어 강의 강조에서 제외한다.

Padding은 경계 보완 및 공간 크기 조절, Stride는 이동 간격, Pooling은 공간 축소(Max/Average). 강의는 Max Pooling 중심. CNN 흐름: Conv → Activation → Pooling → 특징 추출 반복 → FC → 분류. H/W는 줄고 C는 늘어나는 경향; 채널 수는 누적되지 않는다. 커널 개수는 설계, 커널 값은 학습. AI 보충: convolution은 이동 등변성, pooling은 제한적인 이동 불변성에 기여한다.

Receptive Field: 깊어질수록 입력에서 참조 범위가 커진다. 강사 강조: 3×3 두 층은 5×5 범위를 보며 동일 채널 가정 시 18 vs 25로 연산 감소. AI 보충: 중간 비선형성도 추가된다.

1×1 Pointwise: stride 1이면 H/W 유지, 채널들을 가중합해 혼합. Group Conv: 채널을 그룹별로 연결하여 연산량 감소(6→6, 3×3, 그룹3: 324→108 Weight). Depthwise: 입력 채널 하나가 한 그룹, 이후 Pointwise로 채널 혼합. 예: 64→64, 3×3 일반 36,864 / group4 9,216 / depthwise+pointwise 4,672. 강사: 모바일 활용. Transposed Conv: 학습 가능한 공간 확대, 입력 값과 커널을 곱해 겹친 영역 합산. 잃은 정보의 완전 복구는 아니다. p.27–31 deformable conv는 건너뜀.

p.32: Kernel Weight는 학습 결과, Activation Map은 입력에 따라 달라지는 연산 결과. 초기 선/점/질감 → 중간 부분 → 깊은 의미 특징으로 발전하는 경향. 얼굴 예시는 여러 채널의 계층적 표현을 설명하며, 각 맵이 반드시 얼굴 모양인 것은 아니다.

### VGGNet / ResNet (p.33–43)
**강사 강조: CNN 대표 모델 중 VGGNet, ResNet은 알아둘 것.**
VGG19: 16 Conv + 3 FC. 3×3 커널, padding으로 H/W 유지 후 5번 Max Pooling: 224→112→56→28→14→7. 채널 64→128→256→512→512. Flatten 7×7×512=25088 → FC4096 → FC4096 → FC1000. 첫 FC Weight만 102,760,448개. Activation Shape(CHW)와 Kernel Weight(OIHW)를 구분한다.

ResNet: 깊은 plain CNN의 training error가 오히려 증가하는 Degradation Problem(p.37). 단순 overfitting과 다르다. Identity Mapping을 쉽게 학습할 수 있도록 Residual Learning을 도입: H(x)=F(x)+x. Skip Connection은 기존 입력의 우회 경로이며, F(x)는 두 Conv 등에서 학습된 변화량이다. F(x)=0은 입력을 유지하고 싶을 때의 예시이며 모든 Block의 목표가 0인 것은 아니다. 두 경로 모두 연산하며 합은 element-wise, concat 아님. 같은 Shape는 identity, Shape가 바뀌는 곳은 p.40 그림의 1×1 projection stride2로 맞춘다.

ResNet18: conv1 7×7,64,stride2 → maxpool → [3×3,64; 3×3,64]×2 → 동일 형식의 128/256/512 stage 각각 ×2 → avgpool → FC. 대괄호는 BasicBlock 하나이며 2줄은 독립 Weight를 가진 Conv 2개, ×2는 Block 반복 2회. 1+4+4+4+4+1=18(주경로 Conv와 FC 기준). ResNet34 반복 횟수 3,4,6,3. 표준 HWC: 224×224×3 →112×112×64 →56×56×64 →28×28×128 →14×14×256 →7×7×512 →512→1000.

**추가 복습:** Residual Block 내부의 두 Conv 및 ×2 반복 구조를 후속 대화에서 이해함. 개인 실습에서 print(model)과 p.40을 비교하고 하단 Shape 표로 다시 복습할 것.

## 4. 실습 코드 및 실행 방법
PowerShell: `conda activate env_aias_test` → `jupyter-lab` → `01_ResNet18_CIFAR10.ipynb` 순차 실행. 수업 중 교수님은 설명 위주로 진행했고 실제 실행은 개인 실습 예정. 상세 시험 대비는 별도 PRACTICE_EXAM.md 참조.

1 Dataset: 시험 출제 가능성 높음. Padding 4로 40×40을 만든 뒤 random 32×32 crop, flip, tensor, normalize. 최종 픽셀 수는 동일하고 위치/내용이 달라진다. denorm은 x*std+mean, grid는 16장을 8장씩 배치, permute CHW→HWC.
2 모델 구성: 기존 ResNet18과 p.40 비교, conv1 3×3 stride1 padding1, maxpool Identity bypass, FC 10. 실습 HWC: 32×32×3→32×32×64→16×16×128→8×8×256→4×4×512→512→10.
3 Training Loop: **Prediction→Loss→Gradient→Weight Update**. DataLoader가 Batch 제공, 한 Epoch 196 iteration(마지막 80장). 매 Epoch 종료 후 evaluate로 test set 평가. 학습 코드에는 AMP/GradScaler 사용.
4 학습, 5 추론: 설명만 진행. 처음 20 epoch, 체크포인트 있으면 10 추가(optimizer 상태는 복구하지 않음). 6 Confusion Matrix/클래스별 정확도/오분류는 개인 학습.
7 Activation Map: **register_forward_hook 및 hook(m,i,o)에서 o가 출력**. 교수님 강조 3줄을 시험 문서에 보존. layer1.1.conv2 등 경로 네이밍. CIFAR32×32의 작은 해상도로 특징 시각화 제한.
8 Kernel: **layer.weight.detach().cpu()**와 OIHW Shape 강조. 7은 연산 결과, 8은 Weight 자체.
**교수님 확정 시험 범위: 8번까지, 9~12번(Grad-CAM/RF/t-SNE/ONNX)은 제외.**

## 5. 교육 중 질문과 답변
- Q. Cross Entropy로 모수 개수를 결정하나? A. 예측 분포와 실제 분포 차이에 따른 비용을 줄이는 학습 목표이며 파라미터 수 결정 지표 아님.
- Q. Kernel 3개 다음 4개면 7채널인가? A. 새 출력은 4채널. 앞 특징을 결합한다.
- Q. 3×3 커널의 계산? A. 입력 C=3이면 한 위치 27곱셈/26덧셈.
- Q. ResNet Skip이면 항상 같은 값? A. F(x)=0일 때만 동일(동일 Shape 가정, 최종 활성화 고려); 실제로 변화량을 학습.
- Q. Conv1 stride2이면 112채널? A. H/W=112, C=64. Weight shape=(64,3,7,7).
- Q. 표에 3×3,64 두 줄과 ×2? A. 두 Conv가 Block 하나, Block 두 번 반복.
- Q. RandomCrop으로 픽셀 수가 다르나? A. 32×32로 동일, 포함되는 픽셀 내용이 달라짐.
- Q. Hook의 o? A. 대상 모듈 출력. 이번 conv2 hook은 residual 합산 전 값.

## 6. 모바일 성능 분석 업무 적용 (AI 보충)
Depthwise/Group Conv의 연산량과 실제 latency는 동일 비율로 감소하지 않는다. 메모리 접근/하드웨어 커널 지원을 함께 봐야 한다. Hook의 CPU 복사는 GPU 동기화 및 전송 오버헤드를 유발할 수 있으므로 순수 추론 성능 측정 시 제거. Activation 메모리와 Weight 메모리를 구분하고 학습/추론 메모리 차이를 관찰한다. Netron/ONNX는 개인 관심 실습으로 시험 범위 아님.

## 7. 핵심 요약 및 복습 항목
강사 직접 강조: sigmoid 미분 0.25, Loss/Gradient, p.12–13, VGG/ResNet, 3×3 receptive field 연산 절약, 실습1 출제 가능성 높음, 2 모델 구조 비교/수정, 3 학습 순서 및 매 epoch 평가, 7 hook 3줄, 8 weight 추출. 시험 범위 0–8. 9 이후 제외. 시험 문서의 코드와 질문을 우선 복습한다.
개인 실습 미완료: 전체 Notebook 실행, CUDA 확인, 모델 출력 비교, Residual Block 이해, 학습 로그/정확도/오분류 분석, Activation 및 Kernel 시각화. 실행 결과는 아직 확인하지 않았으며 임의 수치를 기록하지 않는다.

## Chapter 3 — Attention / Vision Transformer (p.1–22)

원본: [03_Attention.pdf](https://github.com/hwoni/AISpecial/blob/main/LVM/03_Attention.pdf). 2026-12-02 이론 진도 p.22까지. 교수님 설명은 수강 중 기록한 내용을 바탕으로 정리했고, 예시와 엄밀한 해석은 AI 보충으로 표시한다.

### 1. 강의 주제 및 학습 목표
Transformer Encoder의 Self-Attention을 벡터의 방향·길이·합과 Matrix Shape로 이해하고, ViT의 Patch Embedding부터 Classification까지 연결한다. CNN과 ViT의 장단점 및 다음 강의의 개선 과제를 이해한다.

### 2. 핵심 개념 — Attention (p.2–7)
**교수님 설명:** Transformer는 번역 모델에서 출발했다. Encoder는 입력 문장 전체를 동시에 처리하고 Decoder는 추론 시 Auto-Regressive 방식으로 Token을 하나씩 생성한다. Vision에서는 Encoder와 Multi-Head Self-Attention이 중요하다. AI 보충: Decoder 학습은 causal mask로 병렬 처리 가능하다. Encoder에는 FFN/Residual/Norm도 있다.
- p.4: Embedding Matrix 및 Wq/Wk/Wv는 학습 Parameter; Q/K/V는 이들을 곱해 생성한 중간 연산 결과다. 입력 Token별 벡터를 행으로 쌓으면 Matrix가 된다. 예: N개 Token, 입력 차원 512, Head 차원 64일 때 X(N,512) × Wq(512,64) → Q(N,64); K,V도 동일. 단일 Token의 열벡터 표현에서는 Weight 방향이 전치된다.
- p.5: Q(N,dk) × Kᵀ(dk,N) → Score(N,N). 두 벡터의 내적은 스칼라 하나를 만든다. N은 높이와 너비를 모두 키운다. N이 2배면 Attention Map 원소는 4배.
- **복습 우선 p.6–7: 방향 → 길이 → 합.** Dot Product는 Q와 K가 얼마나 같은 방향을 바라보는지 점수화(벡터 크기도 반영); Scale은 √dk로 나누어 점수 변동을 안정화; Softmax는 행마다 합이 1인 참조 비중을 계산; Attention Weighting은 V 벡터의 방향을 유지하면서 길이를 조절; Weighted Sum은 가중 벡터를 더해 새로운 벡터를 만든다. 반대 방향 성분은 상쇄되며 정확한 0은 가중 크기가 같을 때 가능하다. 벡터 차원은 유지된다.
- AI 보충: dk=64이면 8로 나눈다. Score [8,16,24] → [1,2,3]; Softmax는 약 [9%,24.5%,66.5%]가 되어 과도한 집중을 완화한다. Scale의 이유는 일반적인 초기 분포 가정에서 내적 분산이 차원에 비례하기 때문이다. Cosine Similarity는 방향만 비교한다.
- A(N,N) × V(N,dv) → Z(N,dv). 예: A의 한 행 [.2,.3,.5], V의 세 행 [1,2],[3,4],[5,6]이면 Z 한 행 [3.6,4.6]. 개별 Q·K는 스칼라, A 행 × V Matrix는 벡터 가중합.
- p.6 빨간 점선 V′N은 N번째 Token의 Attention Output. 원래 VN에 다른 Token 특징을 합친 결과다. p.7 예문 Young children often solve problems by themselves. 에서 themselves가 Young/children 등을 참조하는 그림을 복습할 것. Global Attention은 모든 Token을 참조할 수 있는 Global Receptive Field를 갖는다. 실제 참조 비중은 학습된 관계에 따라 다르다.

### 3. 동작 원리 및 아키텍처 — ViT (p.8–19)
**교수님 설명:** 이미지를 작은 Patch로 나누고 각각을 Language Model의 Token처럼 처리한다. 16×16은 Patch 크기의 예시다. p.9 Architecture에서는 9개 Patch를 일렬로 배치하고 Flatten, Linear Projection을 수행한 뒤 0번째 위치에 Class Token을 추가한다. Position Embedding은 학습 Parameter. 기존 Transformer와 비교해 Norm 위치가 Pre-Norm으로 바뀐다. 최종 분류는 Class Token만 사용한다.

| 페이지 | 연산 | Shape (Batch 생략) |
|---|---|---|
| 12 | 이미지 분할 | (H,W,C) → (N,P,P,C) |
| 12 | Flatten | (N,P²C) |
| 13 | Linear Projection | (N,P²C) × (P²C,D) → (N,D) |
| 14 | Class Token Concat | (N,D) + 첫 행 (1,D) → (N+1,D) |
| 14 | Position Embedding element-wise Add | (N+1,D) + (N+1,D) → (N+1,D) |
| 15 | Q,K,V 각각의 Linear Projection | (N+1,D) × (D,Dh) → (N+1,Dh) |
| 16 | Q × Kᵀ, Scale, Softmax | (N+1,N+1) |
| 17 | Attention Weight × V | (N+1,Dh) |
| 18 | h개 Head Concat, Output Projection | (N+1,h×Dh) → (N+1,D) |
| 19 | 최종 Encoder 출력의 첫 Token 추출 | (N+1,D) → (D,) |
| 19 | MLP Head / Classification | (D,) → (Class 개수,) |

**기호:** N=HW/P² (H,W가 P로 나누어떨어지는 비중첩 Patch 가정), P=Patch 한 변, C=채널, D=설계자가 정하는 Embedding Dimension, Dh=Head 차원, h=Head 개수. N은 Patch 개수이며 실제 Encoder 입력 Token 개수는 CLS 포함 N+1. 각 Patch 값은 P²C개. Flatten은 배열 형태만 변경하며 Linear Projection은 학습된 Weight로 특징과 차원을 변경한다.
**학습 Parameter 구분:** Patch Projection Weight(P²C,D), 입력 x_class(1,D), Positional Embedding(N+1,D), Wq/Wk/Wv(D,Dh), Output Projection 및 MLP/Norm 등의 Weight. Q/K/V, Attention Map, Encoder Output 및 출력 CLS는 연산 결과. D/P/h는 설계 Hyperparameter.
**AI 보충 예시:** 224×224 RGB, P=16 → N=196, Patch 하나 16×16×3 → 768, 전체 (196,768) × (768,512) → (196,512), CLS/Position → (197,512). 별도 Multi-head 예시 D=768, h=12, Dh=64; 각 Head (N+1,64), Concat (N+1,768), Output Projection (N+1,768). Head마다 독립적인 QKV 투영을 사용하지만 역할이 미리 정해지지는 않는다.
**Pre-Norm:** x → LN → MSA → 입력 x와 Residual Add → LN → MLP → Residual Add. 기존 원본 Transformer는 Post-Norm. Pre-Norm은 깊은 모델의 Gradient 전달 안정성에 유리하다. 입력/출력 Shape는 동일.
**Classification:** Class Token은 초기에는 이미지와 무관한 공통 학습 벡터지만 Encoder를 지나면 이미지에 따라 달라진다. 다른 Patch의 특징을 Attention으로 반영했기 때문에 첫 번째 행 전체(D차원)만 MLP Head에 넣어 Bird/Ball/Car 등을 분류한다. 다른 Patch를 단순 무시하는 것이 아니며 모든 정보를 완벽히 보존한다는 뜻도 아니다.

### 4. 실습 코드 및 실행 방법
ViT 이론의 Shape 이해용 코드 예시(AI 보충, 실제 실행하지 않음):
```python
# x: 최종 Encoder Output (B, N+1, D)
cls_token = x[:, 0, :]   # (B, D), 0번째 Token의 전체 벡터
logits = self.head(cls_token)  # (B, num_classes)
```
ViT Notebook 실습 및 시험 범위는 이번 기록에서 확인되지 않았으므로 기존 ResNet PRACTICE_EXAM.md는 변경하지 않는다.

### 5. 교육 중 질문과 답변
- Q. Weighted Sum은 벡터 합인가? A. 각 V에 Attention Weight를 곱하고 element-wise로 더한다. 반대 방향 성분 상쇄.
- Q. 빨간 점선은 Token당 계산된 V인가? A. p.6의 V′N은 N번째 Token의 가중합 결과.
- Q. 왜 Scaled Dot이라 부르나? A. 내적(Dot Product)의 크기(Scale)를 조절한다. 복습 시 같은 방향을 바라보는지 먼저 설명할 것.
- Q. 16×16 Words는 각 Patch를 Token으로 본다는 의미? A. 맞다. Patch마다 Flatten 후 Projection.
- Q. x_class는 Learnable Parameter인가? A. 입력 CLS는 공통 Parameter, 출력 CLS는 입력에 따른 연산 결과. 0은 위치 인덱스이며 초기 값 0인지는 구현에 따라 다름.
- Q. Self-Attention은 Weight를 정하는 것인가? A. Weight 결정 및 V 가중합 전체 과정. Attention Weight는 입력마다 계산되는 비중이며 분류 확률이나 학습 Parameter가 아니다.
- Q. 첫 Token만 보는 이유? A. 나머지 Patch와의 Attention으로 필요한 특징이 이미 반영되었기 때문이다.
- Q. p.21 Cosine Similarity의 값이 다르다는 의미? A. 단순히 다르다는 것보다 가까운 Patch와 같은 행/열 등의 공간적 유사도 패턴이 나타난 것이 중요하다.
- Q. 학습된 Position Embedding을 사용하나? A. 모델 학습 시 Position 벡터도 업데이트하고 추론 시 학습된 값을 사용한다. Cosine Similarity는 학습 연산이 아니라 결과 분석 방법이다.

### 6. 실험 결과와 모바일 성능 분석
**p.20 교수님 설명:** 작은 데이터셋에서는 기본 ViT가 CNN보다 못할 수 있으며 큰 데이터셋에서 유리해진다. AI 보충: CNN은 locality 등 이미지에 적합한 Inductive Bias를 갖는다. 사전학습/증강/Distillation으로 ViT의 데이터 효율 개선 가능.
**p.21 교수님 설명:** Positional Embedding을 Cosine Similarity로 분석한 결과 1D 위치 벡터가 2D 공간 정보를 학습했다. 초기 Layer에서는 Head별 참조 거리가 다르고 깊어질수록 넓은 이미지 영역의 정보가 결합되며 평균 Attention Distance가 비슷해진다. Depth 설계의 참고 지표로 활용할 수 있다. AI 보충: 첫 Layer도 모든 Patch에 접근 가능하며 깊은 Head가 같은 거리를 참조한다고 동일한 Context를 학습한 것은 아니다. 모든 Patch를 반드시 동일하게 참조하지 않는다. 최종 Depth는 정확도/Latency/메모리도 함께 고려.
**p.22 교수님 설명:** ViT 장점은 Global Attention, 단순한 행렬 연산 및 병렬화, Large-scale 데이터에서의 성능. 단점은 작은 데이터셋에서의 상대적 성능과 Token 수 제곱에 비례하는 Attention Map/연산 부담. CNN은 Local 연산.
AI 보충: Global Attention은 Head당 QKᵀ와 AV가 O((N+1)²Dh), 일반적인 명시적 Attention Map은 O((N+1)²) 공간. 전체 Encoder 비용에는 Projection/MLP도 포함되며 최적화 구현은 Map을 모두 저장하지 않을 수 있다. P=16, CLS 생략 시 224²→448²→896² 이미지의 Patch 개수는 196→784→3136, Map 원소는 38,416→614,656→9,834,496. 각 변 해상도 2배면 Token 4배, Map 16배. 병렬화 적합성과 실제 Latency는 별개이며 GPU/NPU 커널 및 메모리 접근 확인 필요.

### 7. 핵심 요약 및 복습 항목
- Attention p.6–7 그림: 방향(QK 내적) → 점수 조절 → 비중(Softmax) → V 길이 → 벡터 합. 사용자 요청에 따라 다음 복습 시 방향부터 설명.
- ViT p.12–19 Shape를 이어서 복습: (H,W,C) → (N,P²C) → (N,D) → (N+1,D) → Q/K/V(N+1,Dh) → Attention Map(N+1,N+1) → Multi-Head Output(N+1,D) → 첫 Token(D,) → Class.
- p.21 Position Similarity/Attention Distance 그래프, p.22 CNN과 ViT의 장단점 복습.
- 내일 ViT Variants: 작은 데이터셋의 학습 효율 개선 및 Attention 연산량 감소 연구. AI 보충 예고: DeiT와 Swin Transformer의 개선 방향(상세 강의 내용은 아직 미수강).
- Attention/ViT의 별도 시험 출제 범위는 확인되지 않음. 교수님 설명을 시험 확정으로 표시하지 않는다.

## ResNet18 추가 복습 — Shape 기준 (AI 보충)
사용자가 Residual 개념을 다시 이해했으며, 이후 복습을 요청했다. 현재 Block 입력 A와 두 Conv 결과 C를 더한다. A=[10,20,30], C=[2,4,1] → [12,24,31] (BN/ReLU 생략). 원본은 최초 RGB가 아니라 현재 Block 입력. Skip이 있다고 Conv 연산이 생략되는 것은 아니다.
| Stage | CIFAR-10 HWC | 표준 ImageNet HWC | Conv 및 Skip |
|---|---|---|---|
| Stem | 32×32×64 | 112×112×64 | CIFAR (3,3,3)×64 s1 p1; 표준 (7,7,3)×64 s2 p3 |
| Pool | 32×32×64 | 56×56×64 | CIFAR Identity; 표준 maxpool3 s2 p1 |
| Layer1 | 32×32×64 | 56×56×64 | 두 Block, 각 (3,3,64)×64 두 번 s1 p1, identity skip |
| Layer2 | 16×16×128 | 28×28×128 | 첫 Conv (3,3,64)×128 s2 p1, 다음 (3,3,128)×128 s1 p1; skip (1,1,64)×128 s2 p0. 두 번째 Block은 두 Conv s1, identity |
| Layer3 | 8×8×256 | 14×14×256 | 동일 패턴 128→256 |
| Layer4 | 4×4×512 | 7×7×512 | 동일 패턴 256→512 |
| Pool/FC | 512→10 | 512→1000 | Global Average Pooling, Flatten, FC |
각 Conv의 Kernel 깊이는 입력 C이고 Kernel 개수는 출력 C. 표의 ×2는 BasicBlock 반복이며 Conv 2개가 각각 독립 Weight. 실습 실행 결과는 아직 없음.
