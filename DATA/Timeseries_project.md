# Time Series Project: SSIM Pattern Detection & Clustering

- 작성일: 2026-12-09
- 상태: 연구 및 PoC 설계 (성능 검증 전)
- 핵심 주제: Amplitude- and Temporal Scale-Invariant Time Series Pattern Detection

## 1. Background & Objective

모바일 화면의 성능 품질 분석을 위해 잘라낸 영상에서 Frame 간 SSIM(Structural Similarity Index)을 계산하고, 시간에 따른 SSIM 그래프를 생성한다.

목표는 다음 두 가지이다.

- 사전에 정의된 6가지 그래프 패턴을 자동 검출하고 발생 구간을 식별한다.
- 유사한 SSIM 그래프 또는 부분 패턴을 Clustering하여 미정의 패턴을 발굴한다.

기존 Valley/Dip 기반 Rule-based 알고리즘은 높이, 깊이, 폭, 기울기 등에 대한 조건을 직접 정의하므로 패턴 변동성이 큰 경우 검출 정확도가 떨어진다. 이를 개선하기 위해 절대값보다 상대적인 그래프 형태를 활용하는 시계열 분석 기법을 검토한다.

## 2. Data Characteristics & Challenges

| 특성 | 문제 정의 |
|---|---|
| SSIM 값 | 관측값은 0~1 사이이며 불규칙하게 변화 |
| 영상 길이 | Variable-length Time Series |
| Frame Rate | Variable Sampling Rate |
| 패턴 높이 및 진폭 | Amplitude Variation |
| 패턴 폭 및 지속 시간 | Temporal Scale Variation |
| 패턴 발생 위치 | Position Variation |
| 정해진 6개 패턴 | Time Series Pattern Classification / Detection |
| 미정의 패턴 | Time Series Clustering |

예를 들어 3초 영상이 120 Frame 또는 240 Frame일 수 있다. 인접 Frame 간 SSIM을 계산한다면 각각 119개, 239개 값이 생성된다. 실제 Frame timestamp를 보존해야 하며, 평균 FPS만으로 불규칙한 Frame 간격을 복원할 수는 없다.

동일한 형태라도 높이, 깊이, 폭이 달라질 수 있다. SSIM 값이 불규칙하다는 사실 자체가 완전한 무작위 신호를 의미하지는 않으며, 검출 가능한 형태가 데이터에 존재하는지 확인해야 한다.

## 3. Candidate Methods

| 방법 | 접근 방식 | 장점 및 한계 |
|---|---|---|
| Valley / Dip | 규칙 및 임계값 기반 | 기존 Baseline; 변동성에 취약 |
| Z-Normalized Subsequence DTW | 정규화된 부분 시계열의 정렬 거리 | 높이 및 시간 변형 대응; 탐색 비용과 과도한 warping 주의 |
| Shapelet | 구별력 있는 부분 시계열 패턴 탐색 | 패턴 해석 및 위치 추정에 유리; 길이 변화에 별도 대응 필요 |
| Random Dilated Shapelet Transform (RDST) | 다양한 dilation과 길이의 shapelet 활용 | 여러 폭의 패턴 탐색; 분류용 transform을 위치 검출에 활용하려면 별도 구현 필요 |
| Multi-scale 1D CNN | 여러 kernel 크기 및 dilation으로 특징 학습 | 다양한 국소 패턴 학습; 학습 데이터와 시간축 처리 필요 |
| Time Series Embedding + Clustering | 특징 벡터 또는 DTW 거리 기반 군집화 | 새로운 패턴 그룹 발굴; 군집 결과 검증 필요 |

### 3.1 Z-Normalization + Subsequence DTW

- 후보 구간별 평균과 표준편차를 이용해 높이와 진폭 차이를 완화한다.
- 정의된 패턴의 대표 Template과 후보 구간의 DTW 거리를 계산한다.
- 거리 및 구간 길이 제약을 통해 패턴을 검출한다.
- 상수에 가까운 구간의 표준편차가 0에 가까워지는 경우를 처리한다.
- 절대 SSIM, dip 깊이, 실제 지속 시간 등 품질 관련 정보는 별도로 보존한다.

DTW는 시간축의 비선형 정렬을 허용하지만 서로 다른 FPS에서 생성된 SSIM 값 차이를 자동으로 제거하지는 않는다. 과도한 정렬을 방지할 제약 조건을 검토한다.

### 3.2 Shapelet / Dilated Shapelet

Shapelet은 전체 그래프가 아니라 구별력 있는 부분 패턴을 탐색한다.

```text
Pattern A:   ----\\/----
Pattern B:   ----\\  /----
                  \\/
Pattern C:   ----\\       /----
                  \\_____/
```

높이와 폭이 다르더라도 동일 패턴으로 분류하고자 하는 예시이며, 실제 6가지 패턴의 정의는 별도로 확정해야 한다.

- Z-Normalization: 국소적인 높이와 진폭 차이 완화
- Dilation: 다양한 시간 폭의 형태 탐색
- Sliding Window: 패턴 발생 위치 탐색
- Distance / Similarity: 대표 패턴과의 유사도 산출

RDST는 분류에 활용되는 특징 변환 방식이다. 실제 업무에서 시작/종료 위치까지 검출하려면 후보 구간의 매칭 거리와 위치를 보존하고 후처리를 추가해야 한다.

### 3.3 Multi-scale 1D CNN

Data 실습의 Conv1D를 확장한다.

```python
# ts_practice.ipynb의 기본 구조
self.conv1d = nn.Conv1d(input_size, hidden_size, kernel_size=2, stride=1)

# Multi-scale 구조 예시 (전체 모델 아님)
self.conv_small = nn.Conv1d(1, 64, kernel_size=3, padding=1)
self.conv_medium = nn.Conv1d(1, 64, kernel_size=7, padding=3)
self.conv_large = nn.Conv1d(1, 64, kernel_size=15, padding=7)
```

여러 kernel의 특징을 결합하여 짧은 패턴과 긴 패턴을 학습한다. 구간 검출이 목표라면 temporal feature map을 유지하여 시점별 분류 또는 구간 검출 head를 구성한다. 전체 영상 분류라면 masked pooling 등을 검토한다.

높이와 폭에 대한 불변성은 kernel 크기만으로 보장되지 않는다. 정규화, 시간축 전처리, 다양한 진폭 및 폭의 학습 샘플과 augmentation이 필요하다.

## 4. Proposed Pipeline

```mermaid
flowchart TD
 A["Cropped Video"] --> B["Frame Extraction + Timestamp"]
 B --> C["SSIM Calculation"]
 C --> D["Raw SSIM + Timestamp + Delta Time"]
 D --> E["Time Alignment / Normalization"]
 E --> F["Pattern Detection"]
 E --> G["Clustering"]
 F --> H["Baseline: Valley / Dip"]
 F --> I["Subsequence DTW / Shapelet"]
 F --> J["Multi-scale 1D CNN"]
 H --> K["Detection Evaluation"]
 I --> K
 J --> K
 G --> L["Similar / Unknown Pattern Groups"]
 K --> M["Pattern Class + Start / End Time + Score"]
```

## 5. Handling Variable Length & Sampling Rate

| 방법 | 장점 | 한계 |
|---|---|---|
| Frame Index | 구현 간단 | FPS 차이를 반영하지 못함 |
| 실제 Timestamp | 물리적 지속 시간 보존 | 불균일한 간격 처리 필요 |
| 고정 시간 간격 Resampling | 동일 시간 단위 비교 | 보간 및 downsampling으로 짧은 dip 손실 가능 |
| 상대 시간 0~1 정규화 | 전체적인 형태 비교 | 실제 지속 시간 정보 손실 |
| DTW | 위치 및 시간 변화 대응 | 지나친 warping은 지속 시간 차이를 숨길 수 있음 |

권장 사항:

- 원본 SSIM과 실제 timestamp, frame 간 시간 간격, FPS, 영상 길이를 유지한다.
- Frame Rate가 다르면 인접 Frame의 비교 간격도 달라져 SSIM 자체가 달라질 수 있다. 필요하면 원본 영상에서 동일 시간 간격의 Frame pair로 SSIM을 재계산하는 방식과 SSIM 계산 후 resampling을 비교한다.
- 실제 지속 시간은 별도 Feature로 유지한다. 예를 들어 100ms 정지와 500ms 정지는 형태가 유사하더라도 품질 영향이 다르다.
- 짧은 패턴을 훼손하지 않는 sampling 간격을 데이터 기반으로 정한다.

## 6. PoC & Evaluation Plan

| 단계 | 검증 항목 | 목표 |
|---|---|---|
| 0 | 기존 Valley/Dip | Baseline 측정 및 실패 사례 분석 |
| 1 | Z-Normalization + Subsequence DTW | 높이 및 폭 변화에 대한 개선 확인 |
| 2 | Dilated Shapelet | 가변 폭의 부분 패턴 검출 및 해석 |
| 3 | Multi-scale 1D CNN | 학습 기반 검출 성능 비교 |
| 4 | Time Series Embedding / DTW Clustering | 미정의 패턴 그룹 발굴 |

- 각 영상의 6가지 패턴 class와 시작/종료 timestamp를 라벨링한다. 정상/미정의 패턴도 포함한다.
- 한 영상에 여러 패턴이 존재할 수 있다면 단일 6-class 영상 분류 대신 구간별 또는 multi-label detection으로 설계한다.
- 원본 영상 또는 시나리오 단위로 Train/Validation/Test를 분리하여 중복 구간으로 인한 데이터 누출을 방지한다.
- Precision, Recall, F1 Score(특히 class별 및 macro F1), Confusion Matrix로 검출 결과를 비교한다.
- 구간 검출은 temporal IoU 또는 허용 시간 오차를 정의하고 시작/종료 위치 정확도, 누락 및 오검출을 평가한다.
- FPS, 영상 길이, 패턴 진폭 및 폭별 성능을 분리하여 강건성을 확인한다.
- 처리 시간과 메모리 사용량도 측정한다.

## 7. Open Items

- 6가지 실제 패턴의 형태와 라벨 정의
- 패턴 전체 분류인지, 부분 구간 검출인지 또는 두 가지 모두인지 확정
- 실제 Frame timestamp 및 SSIM 계산 방식 확인
- 진폭/폭 차이 중 무시할 변동과 품질상 반드시 구분할 차이 정의
- 데이터 개수와 클래스 분포, 라벨링 가능 여부 확인

## 8. Conclusion

기존 임계값 기반 검출을 대체하거나 보완하기 위해 형태 기반 시계열 분석을 검토한다. 우선 Subsequence DTW와 Dilated Shapelet으로 비교적 단순하고 해석 가능한 PoC를 수행하고, 부족한 경우 Multi-scale 1D CNN으로 확장한다. 시간축 및 진폭 정규화 과정에서도 실제 성능 품질 정보를 잃지 않도록 원본 데이터를 보존한다.

현재 후보 기술 및 개발 순서는 가설이며 실제 패턴 데이터와 정답 라벨을 이용한 검증이 필요하다.

## 9. Shape-based Time Series Classification — 추가 검토 (2026-12-09)

### 9.1 분류 문제 정의

SSIM 그래프를 이미지로 변환하지 않고 원본 시계열 수치로 파형의 상대적인 형태를 학습하거나 비교한다. 기존 6개 패턴의 실제 정의는 아직 확정하지 않았으므로 아래는 기술 검토를 위한 예시이다.

| 예시 파형 | 형태 | 예시 분류 |
|---|---|---|
| ▂▂▂▂▂▂▂▂ | 일정하게 유지 | Stable |
| ▆▆▆▁▆▆▆▆ | 순간적으로 하락 후 복귀 | Dip |
| ▂▂▂█▂▂▂▂ | 순간적으로 상승 후 복귀 | Spike |
| ▆▆▆▁▁▁▆▆ | 하락 후 일정 시간 유지 및 복귀 | Valley / Plateau |
| ▂▂██████ | 급상승 후 유지 | Step |
| ▁▂▃▄▅▆▇█ | 지속적으로 증가 | Increasing Trend |
| █▁█▁█▁█▁ | 주기적인 반복 | Periodic |
| ▂▇▃█▁▅▂▆ | 불규칙한 변동 | Fluctuation |

위 예시를 실제 프로젝트의 6개 클래스에 그대로 대응시키지 않는다. 형태가 유사하더라도 절대 SSIM, 깊이, 지속 시간에 따른 품질 차이는 유지한다.

| Task | 목적 | Output | 라벨 필요 여부 |
|---|---|---|---|
| Classification | 사전에 정의한 유형으로 분류 | Class / Score | 지도학습은 필요 |
| Detection | 긴 영상 내 부분 패턴 검출 | Class + Start/End + Score | 지도학습은 구간 라벨 필요 |
| Clustering | 비슷한 파형 자동 그룹화 | Cluster ID / 대표 파형 | 필수 아님 |
| Pattern Matching / Retrieval | 기존 패턴이나 이슈 중 유사 사례 검색 | Top-K + Distance + 위치 | 대표 template 또는 검색 대상 필요 |
| Forecasting | 미래 SSIM 값 예측 | 미래 수치 | 현재 프로젝트의 주목적 아님 |

### 9.2 추가 후보 알고리즘 및 라이브러리

| 알고리즘 | 특징 | 프로젝트 적용 |
|---|---|---|
| DTW / Subsequence DTW | 시간축을 유연하게 정렬하여 거리 계산 | 대표 파형 매칭 및 구간 검색 |
| Shapelet / RDST | 구별력 있는 국소 형태 및 다양한 dilation 활용 | 부분 파형 기반 분류 및 해석 |
| MiniRocket | 다양한 고정 convolution으로 특징 추출 후 선형 분류 | 빠른 분류 baseline; 기본 구현은 동일 길이 입력을 전제로 검토 |
| InceptionTime | 서로 다른 크기의 1D convolution kernel | 다양한 폭의 파형 분류 |
| TimesNet | 주기 기반 2D 표현으로 변동 패턴 학습 | 반복성이 있는 복합 시계열 분류 후보 |
| DTW 기반 Clustering / Embedding Clustering | 거리 또는 특징 벡터 기반 군집화 | 미정의 패턴 발굴 및 유사 이슈 그룹화 |

MiniRocket, InceptionTime, TimesNet은 기본적으로 분류 후보이며 구간 시작/종료 검출 기능이 자동으로 제공되는 것은 아니다. Sliding window 또는 별도 detection head와 후처리가 필요하다.

참고 저장소:

- [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library): PyTorch 기반 시계열 모델 구현 참고. Forecasting뿐 아니라 Classification, Imputation, Anomaly Detection도 제공한다. TimesNet 등 모델의 classification 경로를 참고한다.
- [aeon](https://github.com/aeon-toolkit/aeon): 시계열 분류, 군집화, 거리 기반 알고리즘 및 Shapelet/MiniRocket 등 비교 실험에 활용할 후보.
- [aeon Shapelet-based Classification 예제](https://www.aeon-toolkit.org/en/stable/examples/classification/shapelet_based.html): 부분 파형 기반 분류 참고.

설치 및 실행 예시 (실제 프로젝트 환경에서 검증 전):

```bash
git clone https://github.com/thuml/Time-Series-Library.git
cd Time-Series-Library
pip install aeon
```

### 9.3 Classification 모델 구조 예시 (LSTM)

기존 Data 실습의 Forecasting 모델에서 마지막 출력층을 변경하면 window 단위의 파형 분류 baseline을 구성할 수 있다. 예시는 SSIM 한 채널, 고정 길이 window, 6개 클래스이며, 정상/미정의 클래스 포함 여부에 따라 출력 차원을 변경한다.

```python
import torch.nn as nn

class WaveformClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_classes=6):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=2, batch_first=True
        )
        self.linear = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)        # (B, T, 64)
        return self.linear(out[:, -1, :])  # (B, 6)

# x: (B, T, 1), target: (B,) with dtype=torch.long
# logits = model(x)
# loss = nn.CrossEntropyLoss()(logits, target)
# pred = logits.argmax(dim=1)
```

Forecasting은 미래 값을 예측하지만 Classification은 class별 logit을 출력한다. 위 LSTM은 고정 길이 입력을 가정하며 padding이 있는 가변 길이 입력은 실제 마지막 유효 시점 또는 packed sequence를 사용해야 한다. 코드 실행 및 정확도 검증은 아직 수행하지 않았다.

### 9.4 유사 성능 이슈 검색 및 미정의 파형 발굴

```mermaid
flowchart TD
 A["Video + SSIM + Timestamp"] --> B["Multi-scale Window / Candidate Segments"]
 B --> C["Shape Normalization + Raw Quality Features"]
 C --> D["Known Pattern Classification / Detection"]
 C --> E["Time Series Embedding or DTW Distance"]
 E --> F["Clustering: Unknown Pattern Candidates"]
 E --> G["Top-K Similar Historical Cases"]
 D --> H["Class + Start/End + Score"]
 F --> I["Engineer Review / New Labels"]
 G --> I
 H --> J["Performance Analysis Report"]
 I --> J
 K["Optional: Perfetto / CPU / GPU / Frame Time"] --> J
```

- 기존 분석 사례의 SSIM 파형, 발생 시간, 시나리오, 분석 결과를 연결해 저장한다.
- 신규 이슈 발생 시 유사한 부분 파형의 Top-K 사례를 제공한다. 미정의 패턴은 별도 후보로 표시하고 엔지니어가 검토한다.
- Perfetto의 CPU/GPU, Memory, Frame Time 및 시스템 이벤트는 필요한 경우 별도 분석 근거로 연계한다.
- 유사 파형은 동일 원인을 의미하지 않는다. SSIM만으로 CPU/GPU 병목이나 시스템 원인을 확정하지 않는다.
- 검색 품질은 Recall@K 및 엔지니어의 유사 사례 판정으로 별도 검증한다.

### 9.5 PoC 검토 우선순위 보완

기존 6절의 검증 계획을 유지하고, 분류 baseline으로 MiniRocket 또는 LSTM을 추가 비교한다.

1. 기존 Valley/Dip baseline과 실패 사례 수집
2. Z-Normalized Subsequence DTW: 라벨이 적을 때 대표 파형 검색 및 검출
3. Shapelet / RDST: 형태 기반 분류 및 부분 패턴 설명
4. MiniRocket: 고정 길이 window에서 빠른 지도학습 분류 baseline
5. Multi-scale 1D CNN / InceptionTime 또는 LSTM: 학습 기반 분류 및 필요한 경우 구간 검출로 확장
6. DTW / Embedding Clustering 및 유사 사례 검색: 미정의 패턴 발굴

TimesNet은 주기성이 강한 데이터에서 추가 비교할 후보로 유지한다. 위 순서는 실험 결과가 아니라 현재 데이터 특성을 가정한 검토 우선순위이며, 라벨 수와 검출 성능 및 실행 비용에 따라 변경한다.

## 10. Time Series Foundation Models — Chronos & MOMENT (2026-12-09)

사전 학습된 시계열 모델을 SSIM 파형의 특징 추출기로 활용할 수 있는지 검토한다. 기존 DTW, Shapelet, MiniRocket 및 Multi-scale 1D CNN의 PoC 계획은 유지한다.

### 10.1 Amazon Chronos

- [Chronos 공식 GitHub](https://github.com/amazon-science/chronos-forecasting)
- [Classification / Embedding 관련 GitHub Discussion #476](https://github.com/amazon-science/chronos-forecasting/discussions/476)

Chronos는 기본적으로 시계열 Forecasting을 목적으로 사전 학습된 모델이다. Chronos-2는 다변량 시계열 예측도 지원하며, `Chronos2Pipeline.embed`를 이용한 Embedding 추출을 분류에 활용할 수 있다. Classification과 Clustering은 별도 downstream 모델 또는 알고리즘이 필요하다. Chronos-3의 Classification 지원 및 Embedding API는 별도 확인 대상으로 남겨둔다.

SSIM 적용 방안:

- 사전 학습 Weight를 고정한 상태에서 후보 구간별 Embedding을 추출한다.
- 유효 시점/패치에 대한 pooling으로 고정 차원 feature vector를 구성한다.
- Linear classifier 또는 Logistic Regression으로 6가지 파형을 분류한다.
- K-Means 등으로 미정의 패턴을 군집화하고 Cosine Similarity로 유사 사례를 검색한다.
- Forecasting 학습으로 얻은 표현이 SSIM의 상대적 파형 구분에 적합한지 검증한다.

### 10.2 MOMENT

- [MOMENT 공식 GitHub](https://github.com/moment-timeseries-foundation-model/moment)

MOMENT는 여러 시계열 분석 task를 지원하는 Foundation Model로, Classification head와 학습 예제를 제공한다. 사전 학습된 encoder를 고정하고 classification head를 학습하는 Linear Probing 또는 fine-tuning을 비교할 수 있다. 지원되는 입력 길이, padding/mask, normalization 및 pooling 방식은 사용 checkpoint와 구현 버전에 맞춰 확인한다.

| 기능 | Chronos-2 | MOMENT |
|---|---|---|
| Pretrained Model | 지원 | 지원 |
| Forecasting | 지원 | 지원 |
| Classification | Embedding + 별도 classifier | Classification head 및 학습 예제 |
| Embedding | 지원 | 지원 |
| Clustering / Retrieval | 별도 구현 | 별도 구현 |
| Anomaly Detection | 별도 분석 로직 필요 | Reconstruction 기반 적용 예제 |
| Imputation | 주목적 아님 | 지원 |

Classification head가 제공되더라도 실제 SSIM 6개 클래스에 대한 학습 및 검증은 필요하다. 사전 학습 모델이 높이, 진폭, 폭 차이에 자동으로 불변성을 갖는다고 가정하지 않는다.

### 10.3 Proposed Foundation Model Pipeline

```mermaid
flowchart TD
 A["SSIM + Timestamp"] --> B["Candidate Segments / Multi-scale Windows"]
 B --> C["Time Alignment + Normalization"]
 C --> D["Pretrained Chronos-2 / MOMENT Encoder"]
 D --> E["Embedding + Masked Pooling"]
 E --> F["Classification Head"]
 E --> G["Clustering"]
 E --> H["Similarity Search"]
 F --> I["Known Pattern Class + Score"]
 G --> J["Unknown Pattern Candidates"]
 H --> K["Top-K Similar Historical Cases"]
 B --> L["Start/End Time + Raw SSIM Quality Features"]
 L --> M["Detection / Quality Report"]
 I --> M
 J --> M
 K --> M
```

전체 window 분류만으로 정확한 시작/종료 위치가 보장되지는 않는다. 후보 구간 생성, sliding window, 별도 detection head 및 후처리를 통해 구간 검출 정확도를 평가한다.

### 10.4 비교 검증 계획

| 후보 | 검증 목적 |
|---|---|
| Z-Normalized Subsequence DTW | 소량 라벨 및 대표 파형 기반 검색/검출 |
| Shapelet / RDST | 해석 가능한 부분 패턴 분류 |
| MiniRocket | 빠른 지도학습 분류 baseline |
| MOMENT | 사전 학습 encoder + Classification head |
| Chronos-2 | 사전 학습 Embedding + 별도 classifier |
| Multi-scale 1D CNN / InceptionTime | SSIM에 특화된 학습 기반 분류/검출 |

Foundation Model 후보 중에서는 Classification 구현이 제공되는 MOMENT를 우선 검토하고 Chronos-2를 비교한다. 전체 개발 순서를 확정하는 것은 아니며 기존 6절 및 9.5절 PoC와 병행할 수 있다.

- 동일한 원본 영상 단위의 Train/Validation/Test split을 사용해 비교한다.
- 라벨 수에 따른 macro F1, class별 Recall, temporal IoU, Recall@K를 task별로 측정한다.
- 높이/진폭, 패턴 폭, FPS 및 영상 길이 변화에 따른 성능을 평가한다.
- Embedding 추출 및 분류에 필요한 처리 시간, 메모리, 모델 크기도 비교한다.
- 정규화 전의 SSIM 절대값 및 실제 지속 시간을 별도 품질 feature로 보존한다.

현재는 기술 후보 조사 단계이며, SSIM 데이터에서의 모델 정확도, 실행 비용 및 실제 API 호환성은 검증 전이다.
