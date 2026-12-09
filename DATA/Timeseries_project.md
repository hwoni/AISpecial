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
