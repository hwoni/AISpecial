# LVM 2일차-Applications

2026-12-03 | AI Special Day 04 (오후)
원본: [04_Applications.pdf](../04_Applications.pdf) · [DETR 실습](../Workspace/03_DETR.ipynb) · [U-Net 실습](../Workspace/04_Unet.ipynb)
오전 학습: [Attention](README.md)

## 1. 강의 주제 및 학습 목표

Detection(무엇이 어디에 있는가), Tracking(시간에 따라 동일 객체를 추적), Segmentation(어느 픽셀이 객체에 속하는가)의 차이와 주요 모델의 발전 흐름을 이해한다. 강사 강조 사항은 수강 중 기록을 기준으로 하며, 아래의 예시와 개념 보충은 AI 설명이다.

**시험/실습 범위:** DETR notebook 10번까지(수강자 전달 기준). U-Net은 실습 파일 구현을 중심으로 복습. U-Net Architecture는 강사가 매우 중요하다고 강조. SegFormer, SAM은 시간 관계상 미진행. 35페이지 생략, Tracking metric은 MOTA만 학습. U-Net notebook 내부 코드는 수업 기록에서 확인되지 않아 실행 결과나 실제 구현을 임의로 작성하지 않음.

## 2. 핵심 개념과 모델 흐름

```mermaid
flowchart TD
 A[Vision Applications] --> B[Detection: Class + Box]
 A --> C[Tracking: Class + Box + ID]
 A --> D[Segmentation: Pixel Mask]
 B --> E[R-CNN → Fast → Faster R-CNN]
 B --> F[CenterNet: 중심점]
 B --> G[DETR: Set Prediction]
 C --> H[ByteTrack: Association]
 C --> I[TrackFormer: Track Query]
 D --> J[FCN: Semantic]
 D --> K[Mask R-CNN: Instance]
 D --> L[U-Net: Encoder Decoder]
```

### Detection 평가 (p.4–9)

- Classification은 객체 종류, Regression은 위치 좌표 4개(예: left, top, right, bottom)를 예측.
- p.5 어려움: Scale change(크기), Occlusion(가려짐), Pose change(강체 스마트폰/비강체 사람, 회전), Background complexity(유사 배경), Lighting condition(어둡거나 밝음).
- IoU = 교집합 면적 / 합집합 면적. 1 완전 일치, 0 겹치지 않음. 평가에서는 GT와 예측 Box를, NMS에서는 예측 Box끼리 비교.
- Positive/Negative는 모델의 있음/없음 예측, True/False는 예측의 정오. Detection에서 TP는 올바른 Class, 기준 이상의 IoU, GT와 유일한 매칭을 만족하는 검출. Confidence threshold 미만은 제거. TN은 배경 후보가 무수하여 일반적으로 사용하지 않음.

| 모델 예측 | 맞음 | 틀림 |
|---|---|---|
| Positive | TP | FP |
| Negative | TN | FN |

| 지표 | 계산 | 기억법 |
|---|---|---|
| Recall | TP/(TP+FN) | Re+Call: 실제 정답 중 얼마나 다시 찾아냈는가 |
| Precision | TP/(TP+FP) | 모델이 맞다고 예측한 것 중 진짜 맞은 비율 |
| F1 | 2PR/(P+R) | 두 지표의 조화평균 |
| AP | PR Curve 아래 면적에 해당하는 지표 | 단일 클래스, 1에 가까울수록 좋음 |
| mAP | 클래스별 AP 평균 | 전체 클래스 평가 |

예: 실제 100개, 예측 80개, TP 60개 → FP 20, FN 40, Recall 60%, Precision 75%. Confidence threshold를 낮추면 검출 수와 Recall은 증가하는 방향, Precision은 일반적으로 감소(반드시 반비례하는 것은 아님). PR Curve의 X축 Recall, Y축 Precision.
COCO(Common Objects in Context)는 공통 이미지 데이터셋이자 평가 기준. AP50/75는 IoU 기준 .50/.75, AP@[.50:.05:.95]는 10개 IoU 기준 평균(클래스 평균 포함). Small <32², Medium 32²~96², Large >96² 픽셀 면적. Confidence threshold와 IoU threshold를 혼동하지 않는다.

## 3. Object Detection Architecture

### p.11–21 R-CNN 계열

One-stage는 한 번에 직접 검출하여 속도 중시, Two-stage는 후보 영역을 먼저 만들어 분류/회귀하여 정확도 중시(일반적 설계 경향).
p.12 Viola-Jones는 자료에 있으나 세부 학습 기록 없음.

| 모델 | 후보 추출 | 특징 추출 | 개선점 |
|---|---|---|---|
| R-CNN | Selective Search(CPU) 약 2000개 | 각 후보마다 CNN | SVM 분류 + Box Regression |
| Fast R-CNN | Selective Search(CPU) | 전체 이미지 CNN 1회 | Feature Map 공유, RoI Pooling, Softmax |
| Faster R-CNN | RPN(GPU 가속 가능) | 전체 이미지 CNN 1회 | 후보 생성도 신경망으로 학습, 병목 개선 |

R-CNN: 후보 각각 227×227 Warping(강사 표현: 짜부시킴) → CNN → SVM Classification/Box Regression → NMS. 비율 왜곡, 반복 CNN, 연산 공유 없음, CPU Selective Search 병목. 강사: 과거 자원이 제한된 환경에서 SVM을 많이 활용.
NMS(Non-Maximum Suppression): 가장 높은 score Box를 남기고 IoU 기준 이상인 중복 Box 제거.

```mermaid
flowchart TD
 A[Input Image] --> B[CNN 공통 Feature Map]
 A --> C[Selective Search - Fast R-CNN]
 B --> D[RPN - Faster R-CNN]
 B --> E[RoI Pooling]
 C --> E
 D --> E
 E --> F[FC]
 F --> G[Softmax Class]
 F --> H[Box Regression]
 G --> I[NMS]
 H --> I
```

Fast R-CNN의 RoI Pooling은 Feature Map에서 후보 영역을 가져와 구역별 Max Pooling으로 고정 크기(예: 7×7)로 맞춤. 이미지 자체를 Warping하는 것과 다름. Max Pooling은 구역에서 가장 큰 특징값 선택.
Faster R-CNN은 Selective Search를 학습 가능한 RPN으로 대체, CNN Feature 공유 및 공동 최적화 가능(원 논문은 교대/근사 공동 학습도 제시).

**p.17–18 RPN과 Anchor:** Anchor=닻/기준점. 각 Feature Map 위치에 크기 3종×비율 3종=9개 기준 Box. 자료 예시 1900×9=17100개(격자 수는 자료 예시). RPN은 구체적 Class가 아니라 객체 있음/없음만 판단.
- Classification: 2×9=18, Regression: 4×9=36(중심 x,y, 너비, 높이의 상대 보정).
- 강의 기준 IoU >.7 Positive, <.3 Negative, 나머지 Ignore. 실제 원 논문은 GT별 최고 IoU anchor도 Positive로 지정.
- Positive anchor에 대해서만 회귀 학습.

**p.19 Loss:** 분류와 회귀 Loss를 각각 계산한 후 합산하여 Backprop. 순차적으로 L1 뒤 CE를 계산하는 것이 아님.

| 단계 | Classification | Regression |
|---|---|---|
| RPN | Binary Cross Entropy 계열(객체/배경; 원 구현 2-class softmax CE) | Smooth L1 |
| Detection | Multi-class Cross Entropy | Smooth L1 |

What → CE, Where → Smooth L1. Smooth L1은 작은 오차는 제곱 형태, 큰 오차는 선형 형태.

### p.22–23 CenterNet (Objects as Points, 2019)

Anchor-free: 박스를 미리 만들지 말고 중심점을 먼저 찾는다. 많은 Anchor 연산과 수동 크기/비율 조정 부담을 줄임. Backbone은 ResNet/Hourglass/DLA. ResNet은 F(x)+x Skip Connection으로 깊은 CNN 학습을 지원.

```mermaid
flowchart TD
 A[512×512×3] --> B[CNN Backbone 및 Upsampling]
 B --> C[128×128×C Heatmap]
 B --> D[128×128×2 Offset]
 B --> E[128×128×2 Size]
 C --> F[Class 및 중심점]
 D --> G[x y 보정]
 E --> H[w h]
 F --> I[Bounding Box]
 G --> I
 H --> I
```

| 출력 | 의미 | Loss |
|---|---|---|
| Keypoint Heatmap | 클래스별 Gaussian 중심점, C는 클래스 개수 | Modified Focal Loss |
| Local Offset | downsampling 양자화 오차 보정 | L1 |
| Object Size | w,h | L1 |

예: 원본 중심(101,203), stride4 → (25.25,50.75) → 정수(25,50), offset(.25,.75). Offset은 해상도를 키우는 것이 아니라 좌표 정밀도를 복원한다. COCO C=80이면 heatmap 128×128×80.

### p.27–34 DETR (2020)

강사 강조: Set(집합)은 중복 없음, 순서 무관. 사람 손이 들어가는 Anchor와 NMS를 없애고 직접 Set Prediction. DETR은 ViT보다 먼저 등장했으며 CNN으로 특징 Token을 생성(발표 순서 자체가 CNN 사용의 유일한 이유는 아님).
CNN은 local convolution, ViT는 patch embedding 후 attention, DETR은 CNN으로 특징 추출 후 Transformer로 관계 계산.

```mermaid
flowchart TD
 A[Image] --> B[ResNet-50]
 B --> C[1×1 Conv + Flatten]
 P[Positional Encoding] --> D[Transformer Encoder]
 C --> D
 D --> E[Transformer Decoder]
 Q[Learnable Object Queries] --> E
 E --> F[Class 또는 No Object]
 E --> G[Box Regression]
 F --> H[Detection]
 G --> H
```

- Encoder Self-Attention: 이미지 전체 특징 간 관계. Decoder Self-Attention: Query끼리 관계, Cross-Attention: Query가 이미지 특징 참고.
- Object Query는 학습 가능한 예측 슬롯(Anchor처럼 좌표/크기를 미리 정의하지 않음). 그림 4개, 원본 DETR 100개. 실제 2개이면 2개 정답 매칭, 나머지 No Object. 순서는 무관. 고정 Query 수가 최대 검출 수를 제한(큰 교차로 등에서는 예상 최대 개수와 연산 비용 고려).
- 지도학습: Training에는 GT(Class+Box), Inference에는 이미지만. GT는 사람이 표시한 정답.
- p.31–32 핵심은 Hungarian Algorithm(헝가리안)의 **전체 비용 최소 최적 1:1 매칭**. NMS는 중복 제거, Hungarian은 학습용 최적 짝짓기. GIoU는 매칭 기준 중 하나이지 매칭 자체가 아님.

```mermaid
flowchart TD
 A[예측 집합] --> C[Class cost + L1 + GIoU cost]
 B[GT 집합] --> C
 C --> D[Hungarian 최적 1대1 매칭]
 D --> E[CE 및 L1 + GIoU Loss]
 E --> F[Backprop → Weight Update]
```

매칭되지 않은 슬롯은 No Object CE 학습, Box Loss는 매칭된 실제 객체에만 계산. 원본 DETR의 matching class cost는 정답 클래스 확률 기반이며 training CE와 동일한 수식은 아니다.
GIoU = IoU − (두 Box를 포함하는 최소 사각형 내 빈 면적 / 최소 사각형 면적), 범위 -1~1. IoU가 0이어도 공간 관계를 반영. Loss=1−GIoU.
p.34 실험: Encoder는 같은 Class 내 개별 Instance도 구분, Decoder는 머리/다리 등 객체 끝부분에 attention하는 경향. p.35 생략.

## 4. Object Tracking (p.36–60)

이미지 배열/시간 순서가 필요. 입력 개념 T×H×W×C(실제 온라인 추적은 프레임별 처리 가능). Detection은 현재 위치, Tracking은 동일 ID의 시간적 유지.

**p.38 MOTA만 학습:** MOTA=1−(FN+FP+IDsw)/GT. GT는 전체 프레임의 정답 객체 수 합. ID Switch는 동일 객체 ID가 바뀌는 오류. 1에 가까울수록 좋고 오류가 많으면 음수 가능. IDF1 등 나머지 지표 생략.

**p.41 Two Major Methodologies (강사 설명 표)**

| Feature | Tracking-by-Detection | Tracking-by-Regression |
|---|---|---|
| Architecture | 2-stage | 1-stage |
| Workflow | Detect → Associate | 이전 Box → 다음 Box 회귀 |
| ID 유지 | 프레임 간 매칭 | 이전 ID 전파 |
| Detection 오류 영향 | 큼 | 상대적으로 작음 |
| Occlusion 복구 | Re-ID | Prediction |
| 한계 | 가려짐/외형 변화/미검출로 매칭 실패 | Drift 누적, 갑작스러운 변화, motion prior 한계 |

Regression은 기존 Track이 있어야 위치 예측 가능; 해당 위치에 객체가 있는지 확인, 신규 Track 생성도 필요. 강사: 최근 Detection 성능 향상으로 Tracking-by-Detection을 많이 사용. TLD(p.46)는 old-fashioned 소개만.

### p.47–52 ByteTrack

강사 강조: “Low confidence detections are not noise, they are temporal evidence.” 낮은 점수는 가려짐/흐림으로 인한 기존 객체일 수 있으므로 무조건 버리지 않는다.
입력: k번째 프레임 검출 D_k(class, bbox, score), 이전 Track. Detection score threshold τ는 high/low를 구분하기 위한 변수(검출 신뢰도 기반). 출력은 갱신된 Track 집합(ID 포함).

```python
# 강의 의사코드: 점수에 따라 후보 분류
D_high, D_low = [], []
for d in D_k:
    if d.score > tau:
        D_high.append(d)
    else:
        D_low.append(d)
# 실제 구현에서는 극히 낮은 score 제외 등 추가 기준 가능
```

Kalman Filter: 기존 상태로 예측한 값과 새 관측값을 결합하는 Data Fusion. 위치/속도로 다음 위치를 예측하고 검출 결과로 상태 갱신. 수식 생략. ByteTrack은 위치 예측도 하지만 Detection 기반 Association 방식.

```mermaid
flowchart TD
 A[Detector 결과] --> B[D high]
 A --> C[D low]
 T[이전 Track] --> K[Kalman 위치 예측]
 K --> D[1차 매칭: IoU 또는 Re-ID]
 B --> D
 D --> E[매칭 성공: ID 유지]
 D --> F[미매칭 Track]
 D --> G[미매칭 High: 신규 Track 후보]
 F --> H[2차 매칭: IoU]
 C --> H
 H --> I[Survived Tracks]
 H --> J[미매칭 Track: Buffer]
 H --> L[미매칭 Low: 버림]
```

| 그림(p.50–52) | 의미 | 처리 |
|---|---|---|
| 빨간색 | 예측한 기존 Track 집합 | 현재 검출과 매칭 |
| High 파란색 교집합 | 신뢰도 높은 기존 객체 | ID 유지 |
| High 파란색만 | 신규 객체 가능성 | 신규 Track 후보 |
| Low 파란색 교집합 | 가려짐/흐림에도 매칭 성공 | Survived Tracks |
| Low 파란색만 | 노이즈 가능성 | 제거 |
| 빨간색만 | 두 번 모두 매칭 실패 | 일정 기간 Buffer, 재등장 시 ID 복구, 만료 시 삭제 |

그림은 실제 면적이 아니라 집합 매칭 관계. Survived Tracks는 칼만 필터만으로 복구하는 것이 아니라 예측 위치와 Low-score Detection의 IoU 매칭 성공 결과.

### p.54–59 TrackFormer (DETR-based)

DETR + Track Query = TrackFormer. CNN Backbone/Transformer 구조 유지, 이전 프레임 Decoder 출력 특징 벡터를 다음 Decoder의 Track Query로 전달. ViT처럼 patch 분할로 바꾼 것이 아님.
Object Query는 신규 객체 검출, Track Query는 기존 ID 추적/위치 갱신. 사라진 객체는 No Object로 판단 가능. 별도 전통적 Association 대신 query 전파를 통해 시간적 연속성 학습(구현에는 track 관리/신규 객체 중복 억제 규칙도 존재).

```mermaid
flowchart LR
 A[Frame t] --> B[CNN + Encoder]
 B --> C[Decoder t]
 Q[Object Query] --> C
 C --> D[Track Query]
 E[Frame t+1] --> F[CNN + Encoder]
 F --> G[Decoder t+1]
 D --> G
 Q --> G
 G --> H[기존 ID 유지 + 신규 객체]
```

p.59 Track Augmentation: 프레임 건너뛰기, 의도적 FN(Track Query 누락), FP(배경 Query 추가)로 실제 추적 오류와 움직임 변화에 강건하게 학습.

## 5. Segmentation (p.62–85)

Pixel-wise Classification: 각 픽셀의 Class를 분류. H×W×C logits, 정답은 one-hot 또는 class index(CE 구현에 따라). p.64 활용: 의료 종양/정밀 경계, 겹친 객체 구분, 자율주행 도로/하늘, 제조 미세 불량, AR/카메라 Bokeh.
IoU는 동일 원리, Box 대신 Mask 픽셀 영역 비교. mIoU=클래스별 IoU 평균.

| p.67 구분 | 의미 |
|---|---|
| Semantic | 의미/종류별 픽셀 분류 |
| Instance | 동일 클래스라도 개별 객체 분리 |
| Panoptic | Things(셀 수 있는 객체) + Stuff(도로/하늘 등 배경), 전체 픽셀 분류 |

### FCN (p.68)

강사 범위: Fully Convolutional Network, CNN 기반 Semantic Segmentation 모델이라는 정도. FC 대신 convolution 기반 공간 출력.

### Mask R-CNN (p.72–80)

강사 암기: Faster R-CNN(Object Detector) + FCN 기반 Mask Branch. “Let’s segment on each bounding box!” → Instance Segmentation.
기존 Faster R-CNN 대비 두 차이: RoI Pooling → RoI Align, Mask Head 추가.

```mermaid
flowchart TD
 A[Image] --> B[CNN multi-scale features]
 B --> C[RPN]
 B --> D[RoI Align]
 C --> D
 D --> E[Class - CE]
 D --> F[Box - Smooth L1]
 D --> G[Mask - Pixel BCE]
```

Detector가 이미 Class를 예측하므로 Mask는 픽셀마다 해당 객체에 속하는지 O/X 판단. 실제 K개 class별 binary mask를 만들고 선택된 클래스 mask 사용. BCE.
p.75 RoI Pooling: ① 소수점 RoI ② 전체 좌표 rounding ③ bin 경계 rounding ④ max pooling. ③/④는 동일 Pooling 과정의 세부 단계. 2×2는 고정 출력 크기 예시, 실제 7×7/14×14 등.
p.76 RoI Align: 소수점 유지, bilinear interpolation으로 특징 샘플링 후 pooling. Feature Map stride32라면 0.5칸 오차가 원본 16px 위치 차이 가능. Segmentation은 경계 정밀도가 중요. Experiments(2/3)는 RoI Align 개선 결과 확인만.

### U-Net (p.81–85) — 매우 중요

강사: 의료 영상 논문(2015). U-Net을 이해하면 CNN 공부 여부를 알 수 있다. Contracting Path는 H/W 감소, C 증가. Expansive Path는 H/W 증가, C 감소 방향. Skip Connection은 ResNet Add와 달리 **Crop + Concat**.

```mermaid
flowchart TD
 A[572×572×1] --> B[Conv 3×3 ×2: 568×568×64]
 B --> C[Pool: 284×284×64]
 C --> D[Conv ×2: 280×280×128]
 D --> E[Pool: 140×140×128]
 E --> F[Conv ×2: 136×136×256]
 F --> G[Pool → Conv ×2: 64×64×512]
 G --> H[Pool → Conv ×2: 28×28×1024]
 H --> I[Upconv: 56×56×512]
 G -->|Crop| J[Concat + Conv ×2]
 I --> J
 J --> K[Upconv: 104×104×256]
 F -->|Crop| L[Concat + Conv ×2]
 K --> L
 L --> M[Upconv: 200×200×128]
 D -->|Crop| N[Concat + Conv ×2]
 M --> N
 N --> O[Upconv: 392×392×64]
 B -->|Crop| P[Concat + Conv ×2: 388×388×64]
 O --> P
 P --> Q[1×1 Conv: 388×388×2]
```

원본 U-Net의 H×W×C 기준 정확한 크기 흐름(예시가 아니라 원본 구조):

| 단계 | 출력 Shape |
|---|---|
| Grayscale 입력 | 572×572×1 |
| Conv3×3 + ReLU | 570×570×64 |
| Conv3×3 + ReLU | 568×568×64 |
| MaxPool2×2 | 284×284×64 |
| Conv×2 | 280×280×128 |
| MaxPool | 140×140×128 |
| Conv×2 | 136×136×256 |
| MaxPool | 68×68×256 |
| Conv×2 | 64×64×512 |
| MaxPool | 32×32×512 |
| Bottleneck Conv×2 | 28×28×1024 |
| Upconv + Concat + Conv×2 | 56×56×512 → 56×56×1024 → 52×52×512 |
| Upconv + Concat + Conv×2 | 104×104×256 → 104×104×512 → 100×100×256 |
| Upconv + Concat + Conv×2 | 200×200×128 → 200×200×256 → 196×196×128 |
| Upconv + Concat + Conv×2 | 392×392×64 → 392×392×128 → 388×388×64 |
| Conv1×1 | 388×388×2 |

- Conv3×3, stride1, padding0 → H/W 각각 2 감소. Kernel 64개→출력 채널64. ReLU shape 유지. Pool2×2 H/W 반, C 유지.
- Upconv2×2는 Transposed Conv(학습 가능) 또는 interpolation+별도 Conv로 구현 가능. H/W 2배, 채널 감소.
- 예: Encoder 280×280×128을 중앙 Crop 200×200×128, Decoder 200×200×128과 Concat → 200×200×256. Crop은 크기 맞춤, Concat은 세밀한 위치 특징 보존.
- 1×1 Conv는 H/W 유지, 채널 64→2(이진 분류). 픽셀별 Softmax. 이진분류는 1채널+Sigmoid 구현도 가능.
- 원본은 padding 없는 valid conv: 경계에 인위적인 0값 반복 삽입을 피하고 충분한 입력 문맥이 있는 중앙 영역을 예측. 현대 구현은 padding 사용 가능. Grayscale은 원본 예시이지 U-Net 필수 조건 아님.
- p.83 Overlap-Tile: 큰 이미지를 축소하지 않고 겹치는 입력 tile로 중앙 출력 예측. 이미지 가장자리 부족한 문맥은 Mirroring. 수강 질문: 미러링도 가짜 아닌가? 맞다. 실제 바깥 정보가 아닌 반사값이며 zero padding보다 경계 연속성을 유지하려는 방식.
- Data Augmentation: 의료 Label 비용이 높아 작은 데이터셋. Grid distortion/Elastic transformation으로 변형에도 강건하게 학습. 입력과 정답 Mask에 같은 공간 변환 적용.
- p.85 ISBI Cell Tracking Challenge: PhC-U373 기존 2위 .83 → U-Net .9203(+9.03%p), DIC-HeLa .46→.7756(+31.56%p), Big Jump.
- p.86 이후 SegFormer 및 p.94 이후 SAM: 시간상 미진행, 세부 이론 추가하지 않음.

## 6. 실습 코드 및 실행 방법

### DETR: 03_DETR.ipynb — 시험 10번까지

원본 notebook은 저장소에 존재 확인. 아래 코드는 수강자가 제공한 발췌와 summary를 기반으로 하며 전체 notebook 실행/검증은 하지 않았다.
Anaconda Prompt에서 `conda activate env_aias_test`, 실제 Workspace 경로로 이동 후 `jupyter lab` 실행, notebook 순서대로 실행. 모델 weight 및 데이터 경로는 원본 설정 확인.

**print(model)**: __init__에서 등록한 Module 구조/등록 순서 출력. 실제 실행 순서는 forward를 확인. print가 init을 재실행하는 것은 아님.

**수강자 제공 Model Summary** (BCHW/sequence-first 표기 구분):

| Layer | Input → Output | 의미/Param |
|---|---|---|
| Joiner/Backbone/IntermediateLayerGetter | [1,3,800,1066] → [1,2048,25,34] | ResNet 특징 추출 23,454,912 |
| PositionEmbeddingSine | [1,2048,25,34] → [1,256,25,34] | 별도 위치 정보 생성 |
| Conv2d 1×1 | [1,2048,25,34] → [1,256,25,34] | 채널 축소 524,544 |
| Flatten | [1,256,25,34] → [850,1,256] | 25×34=850개 Token |
| TransformerEncoder | [850,1,256] → 동일 | Self-Attention, ModuleList 7,890,432 |
| TransformerDecoder | [100,1,256] → [6,100,1,256] | 100 Query, 6 Decoder Layer |
| LayerNorm | [100,1,256] → 동일 | Scale256+Bias256=512; 반복 호출 표시 |
| Transformer 반환 | [6,1,100,256] | 축 순서 변경 |
| class_embed Linear | [6,1,100,256] → [6,1,100,92] | 256×92+92=23,644 |
| bbox MLP Linear1 | 256→256 | 65,792 |
| bbox MLP Linear2 | 256→256 | 65,792 |
| bbox MLP Linear3 | 256→4 | 1,028 |
| pred_logits | [1,100,92] | 마지막 Decoder 결과 |
| pred_boxes | [1,100,4] | 정규화 cx,cy,w,h |
| keep | [100] | Confidence filtering Boolean |
| bboxes_scaled | [5,4] | 통과한 객체 5개, 원본 이미지 좌표 |

숫자 암기: 850=이미지 Token, 100=객체 슬롯, 256=embedding, 6=decoder 깊이, 92=91 class index 공간+No Object, 4=box. COCO 실제 검출 클래스는 80개이며 ID가 비연속적. 25,600=100×256 학습 가능한 Query embedding.
총 params 41,524,768, trainable 41,302,368, non-trainable 222,400. summary mult-adds 76.42G, Input 10.23MB, Forward/backward 1653.40MB, Params 147.05MB, Estimated Total 1810.68MB(도구 추정치이며 실제 peak memory/정확한 FLOPs와 다름; 수치 그대로 기록).

**Forward Hook – 수강 코드 발췌**

```python
conv_features, enc_attn_weights, dec_attn_weights = [], [], []
hooks = [
    model.backbone[-2].register_forward_hook(
        lambda self, input, output: conv_features.append(output)
    ),
    model.transformer.encoder.layers[-1].self_attn.register_forward_hook(
        lambda self, input, output: enc_attn_weights.append(output[1])
    ),
    model.transformer.decoder.layers[-1].multihead_attn.register_forward_hook(
        lambda self, input, output: dec_attn_weights.append(output[1])
    ),
]
# 원본 notebook의 forward 실행 후 hook 제거
# for hook in hooks:
#     hook.remove()
```

Hook 세 번째 인자 output은 해당 모듈 결과. Attention의 output[0]은 특징, output[1]은 attention weights(반환하도록 설정된 경우). conv_features는 backbone 결과, enc_attn_weights는 마지막 encoder self-attention, dec_attn_weights는 마지막 decoder cross-attention. 모델 forward 수정 없이 중간 특징을 관찰. 실행 후 hook 제거 및 저장 Tensor 메모리 관리. 코드 발췌는 model 등 원본 환경 필요.

### U-Net: 04_Unet.ipynb

강사: 실습 범위 U-Net까지, 원본 파일 그대로 구현하고 준비. 실제 notebook 내부 코드는 확인하지 않았으므로 구체적 구현/실행 수치를 기록하지 않는다. p.81 원본 논문 구조와 실습 구현의 padding/채널 등이 다를 수 있으니 forward와 shape를 대조해서 확인.

## 7. 복습 Q&A 및 시험 체크

- Recall vs Precision? 정답 기준 vs 예측 기준. TP 분자는 같음.
- F1 vs AP? 특정 threshold의 균형 vs PR curve 전체 성능.
- R-CNN→Fast→Faster? CNN 중복 연산 제거 → CPU 후보 생성 병목을 RPN으로 해결.
- RPN 2×9, 4×9? 객체 존재 여부 2, 좌표 보정 4, 위치마다 anchor 9.
- CenterNet offset? feature map 양자화 오차 복원.
- DETR vs ViT? CNN feature token vs patch embedding, 둘 다 Transformer.
- DETR No Object? 고정 Query 중 GT에 매칭되지 않는 슬롯 처리.
- NMS vs Hungarian? 후처리 중복 제거 vs 학습 최적 1:1 매칭.
- ByteTrack Survived? Low-score 중 기존 Track과 매칭 성공.
- TrackFormer vs DETR? 이전 객체 벡터를 Track Query로 다음 프레임 전달.
- Mask R-CNN vs Faster? RoI Align과 Mask Head.
- U-Net Skip vs ResNet? Crop+Concat vs Add.
- U-Net 왜 Crop? valid conv로 크기 차이. 왜 Concat? 세밀한 위치 특징 보존.
- 왜 padding 없이? 경계 문맥 왜곡 완화, overlap tile/mirror로 외곽 예측.
- 마지막 1×1 Conv? 공간 크기 유지하며 특징 채널→Class.
- 시험 우선순위: 강사 강조 U-Net 전체 Shape 설명, DETR 실습 1~10, Detection/Tracking/Segmentation 비교. SegFormer/SAM은 미진행으로 표시.
