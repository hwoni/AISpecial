# DATA Day 1 — Concepts

- 학습일: 2026-12-09
- 강의명: Data 모델 이해 — 시계열 데이터 분석 기법 및 활용 사례
- 범위: Time Series Forecasting 및 Recommender Systems
- 작성 기준: 당일 강의 중 공유한 슬라이드 내용과 질의응답을 정리한 학습 노트. PDF 전체를 재검증한 전사본은 아님.
- [업무 응용 ★], [시험 연계 ★]는 강의 원문과 구분한 추가 설명이며, 예상 시험 포인트는 실제 출제를 보장하지 않음.

## 0. 학습 범위

| 교안 | 주제 | 상태 |
|---|---|---|
| [1](1-ts-basics.pdf) | Time Series Forecasting: Basics | 이론 완료 |
| [2](2-ts-advanced.pdf) | Time Series Forecasting: Advanced | 이론 완료 |
| [3~4](3_4-ts-practice.pdf) | Time Series Practice | PDF 건너뜀, Notebook 실습 예정 |
| [5](5-recsys-basics.pdf) | Recommender Systems: Basics | 이론 완료 |
| [6](6-recsys-advanced.pdf) | Recommender Systems: Advanced | 이론 완료 |
| [7~8](7_8-recsys-practice.pdf) | Recommender Systems Practice | PDF 건너뜀, Notebook 실습 예정 |

강의 제목은 시계열 분석이지만, 실제 학습 범위는 순차적 데이터(Time Series)와 관계 중심 데이터(Recommender Systems)의 두 영역으로 나뉜다.

~~~text
DATA
├── Time Series (Sequential Data)
│   ├── Classical forecasting
│   ├── MLP / RNN / LSTM / CNN
│   └── Encoder-Decoder / Attention
└── Recommender Systems (Interaction / Relational Data)
    ├── Content-based / Collaborative Filtering
    ├── Latent Factor Models / NCF
    └── Graph / GNN / NGCF
~~~

교수님 설명 메모: 시계열 및 그래프 분야에서는 데이터 도메인에 맞춘 모델링이 중요하며, LLM처럼 폭넓게 정착된 범용 Foundation Model이 아직 부족하다는 취지의 설명이 있었다. 시계열 Foundation Model 관련 내용을 향후 강의에 도입할 수 있다는 언급도 있었음. 이는 강의 중 전달된 설명이며 분야 전체에 Foundation Model이 존재하지 않는다는 뜻은 아니다.

---

## 1. Time Series Forecasting: Basics

### 1.1. Time Series Tasks

| 분석 단위 | Task | 의미 |
|---|---|---|
| Time series-level | Classification | 시계열 전체를 하나의 Class로 분류 |
| Time series-level | Anomaly detection | 비정상 시계열 판별 |
| Time series-level | Clustering | 비슷한 시계열끼리 그룹화 |
| Observation-level | Forecasting | 미래 시점의 값 예측 |
| Observation-level | Forecasting as classification | 미래 시점의 범주 예측 |
| Observation-level | Abnormal event detection | 특정 시점의 이상 이벤트 탐지 |

오늘 이론/실습의 Forecasting 범위는 Point Forecasting 중심이다. 미래의 값을 하나의 수치로 예측하는 방식이다.

시계열을 모델링할 때 고려할 요소:
- 관측값의 분포(Distribution)
- 시간 순서 및 의존성(Sequence)
- 외부 변수(External Attributes/Covariates)
- Univariate 또는 Multivariate

### 1.2. Sliding Window 및 데이터 분할

시계열을 먼저 시간 순서에 따라 Train/Test로 분할하고 각 구간에서 Window를 만들어 입력과 Target을 구성한다. 미래 정보가 학습에 섞이지 않도록 주의한다.

예시: Window 길이 6, 이동 간격 3.

~~~text
시간:    1 2 3 4 5 6 7 8 9 10 ...
Window1: [1 2 3 4 5 6] -> 이후 Target
Window2:       [4 5 6 7 8 9] -> 이후 Target
~~~

Window Size는 한 번에 입력할 과거 길이, Stride/Offset은 다음 Window로 이동하는 간격이다.

[시험 연계 ★] 실습에서 MinMaxScaler(Train 기준 fit), 시간 순서 분할, Sliding Window, TensorDataset, DataLoader, 입력과 Target의 Shape를 확인한다.

### 1.3. Evaluation

| 구분 | 목적 |
|---|---|
| Training Loss | Weight 업데이트를 위한 학습 목표 |
| Backtesting Metric | 과거 데이터를 이용한 미래 예측 성능 검증 |
| Stakeholder Report | 실제 업무 의사결정에 유용한 결과 전달 |

MSE는 학습 손실로, RMSE/MAPE 등은 예측 오차 평가에 사용할 수 있다. MAPE는 실제 값이 0이거나 0에 가까운 경우에 주의해야 한다. 예측 정확도가 높아도 반드시 더 좋은 의사결정으로 이어지지는 않는다.

### 1.4. Local / Global / Multivariate

| 구분 | 학습 방식 | 입력 |
|---|---|---|
| Local Univariate | 시계열마다 별도의 모델 | 개별 시계열 |
| Global Univariate | 여러 시계열에서 하나의 모델을 공유 | 개별 시계열 |
| Multivariate | 여러 시계열의 상호 관계까지 학습 | 여러 변수 동시 입력 |

Global Univariate는 다양한 시계열의 데이터를 공유하여 학습할 수 있다. Multivariate는 변수가 서로 관련될 때 유용하지만 모델과 입력 구성이 복잡해질 수 있다. 길이와 Window 조건이 같은 N개 시계열이라면 Global Univariate가 N개의 개별 Window를 만드는 동안 Multivariate는 같은 구간을 하나의 다변량 Window로 구성한다.

### 1.5. Classical Forecasting

| 방식 | 예측 방법 |
|---|---|
| Naive | 가장 최근의 관측값 사용 |
| Mean | 과거 관측값의 평균 사용 |
| Seasonal Naive | 이전 시즌의 같은 위치에 있는 관측값 사용 |
| Linear Regression | 여러 Feature에 Weight를 적용해 예측 |
| AutoRegression (AR) | 과거 Target 자체를 Feature로 사용 |

Linear Regression:

$$
\hat y_t=b+\sum_i w_i x_{t,i}
$$

Feature에는 외부 변수, Lagged Values, Trend, Seasonality, Average 등을 사용할 수 있다. Feature를 무조건 늘리면 Overfitting이 발생할 수 있다.

AR(p):

$$
y_t=c+\sum_{i=1}^{p}\phi_i y_{t-i}+\epsilon_t
$$

Classical 모델은 규칙적인 과거 패턴과 해석 가능한 구조에서 유용하고, 계산 자원 요구량이 적은 편이다. 복잡하고 불규칙한 패턴을 모델링할 때 전문가의 Feature 설계 및 튜닝에 의존할 수 있다.

---

## 2. Time Series Forecasting: Advanced

강의 순서: State Space Models → Linear to Deep → CNN → Encoder-Decoder → Summary.

### 2.1. Error Correction / Exponential Smoothing

예측값과 실제 값의 차이를 이용해 다음 예측을 보정한다.

$$
\hat y_{t+1}=\hat y_t+\alpha(y_t-\hat y_t)
=\alpha y_t+(1-\alpha)\hat y_t
$$

- alpha가 크면 최근 관측값을 더 많이 반영한다.
- alpha가 작으면 기존 예측값 및 과거 경향을 더 많이 유지한다.

General Exponential Smoothing에서는 Level, Trend, Seasonality 등의 상태를 벡터로 표현할 수 있다.

### 2.2. State Space Models (SSM)

Measurement Equation: 상태에서 관측값을 생성.
Transition Equation: 이전 상태에서 다음 상태를 생성.

일반적인 선형 SSM의 예:

$$
y_t=a^T l_{t-1}+w^T x_t+\epsilon_t
$$

$$
l_t=F l_{t-1}+g\eta_t
$$

- l: 시간에 따라 전달되는 State
- x: 해당 시점의 외부 Feature
- a, w, F, g: 모델 구성에 필요한 계수
- epsilon, eta: Noise

Innovation State Space Model에서는 관측 오차를 상태 업데이트에도 사용하는 형태가 가능하다. 일반 SSM에서는 관측 Noise와 상태 Noise를 별도로 정의할 수 있다. 위 식은 개념 이해를 위한 대표적인 표현이며 교안의 시점 인덱스와 정확히 일치한다고 가정하지 않는다.

### 2.3. Linear Model → Deep Learning

| 모델 | 핵심 연산 |
|---|---|
| Linear | Linear Transformation |
| MLP | Linear + Activation |
| RNN | Linear(Current Input + Previous State) + Activation |
| LSTM | Gate 연산 + Cell State 업데이트 |
| CNN | Convolution + Activation |
| Transformer | Attention + FeedForward |

MLP는 비선형 Activation을 이용해 복잡한 관계를 학습한다. 수작업 Feature Engineering을 줄일 수 있지만 데이터와 모델 튜닝이 필요하다.

RNN:

$$
h_t=\sigma(W_x x_t+W_h h_{t-1}+b)
$$

이전 시점의 Hidden State와 현재 입력을 함께 사용한다. 시간축에서 Weight를 공유하며 긴 Sequence에서는 Gradient Vanishing/Explosion 문제가 생길 수 있다.

LSTM은 Input/Forget/Output Gate와 Cell State를 이용하여 장기 정보를 유지한다.

[시험 연계 ★] LSTM/RNN의 입력은 batch_first=True 기준 (B, T, F), 출력 Sequence는 (B, T, H), 마지막 시점 특징은 (B, H). Linear(H, 1)을 적용하면 (B, 1)의 예측값을 생성한다.

### 2.4. 1D CNN

시간축 방향으로 Kernel을 이동시키며 주변 시점의 패턴을 추출한다. 여러 Filter는 서로 다른 패턴을 학습한다.

- RNN보다 시간축 병렬 연산이 용이하다.
- Layer를 쌓으면 Receptive Field가 증가한다.
- Dilated Convolution은 Kernel 사이에 간격을 두어 넓은 시간 범위를 고려한다.

[시험 연계 ★] Conv1d 입력 Shape는 (B, C, T). LSTM/RNN용 (B, T, F) 입력을 사용할 때 transpose 또는 permute로 차원을 바꾼다.

### 2.5. Encoder-Decoder

과거 Target 및 Feature를 Encoder로 특징 벡터 h에 압축하고, Decoder로 필요한 Output을 생성한다.

~~~text
Past observations / External features
                ↓
             Encoder
                ↓
          Representation h
                ↓
             Decoder
                ↓
         Future predictions
~~~

| 구성 | 특징 |
|---|---|
| Encoder + Linear | 단일 미래 값 예측 |
| RNN-MLP | 여러 미래 값을 한 번에 예측 가능 |
| RNN-RNN | Decoder를 통해 여러 시점 출력 생성 |

강의 예시에서는 미래의 외부 입력을 제공하지 않는 Decoder 및 Dummy Input을 사용하는 RNN Decoder 구조를 다뤘다. Encoder를 분류 등 다른 Task에 재사용할 수도 있다.

### 2.6. Attention

기존 Encoder-Decoder가 마지막 Hidden State 하나에 의존하는 문제를 완화한다. Decoder State와 각 Encoder State의 관련도를 계산하고 Softmax로 정규화한다.

$$
e_i=f(s,h_i),\qquad
\alpha_i=\frac{\exp(e_i)}{\sum_j\exp(e_j)},\qquad
c=\sum_i\alpha_i h_i
$$

Dot Product를 관련도 함수로 사용할 수 있으며, Softmax Weight는 양수이고 합이 1이다.

### 2.7. Summary

- MLP: 단순하고 강한 Baseline.
- RNN/LSTM: 순차적 State 전달, 전통적으로 시계열에서 널리 사용.
- CNN: 지역적 시간 패턴 추출과 병렬 처리.
- Transformer: Attention 기반으로 장거리 관계를 고려할 수 있으나 일반적인 Full Attention은 길이에 대해 O(T²)의 연산/메모리 부담이 있다.

### 2.8. [업무 응용 ★] 이미지 변화도 기반 정상/비정상 분류

업무 문제명: **Variable-length, Variable-sampling-rate Time Series Classification (가변 길이·가변 샘플링 주기의 시계열 분류)**.

Forecasting과 달리, 사용자 입력 단위로 이미 구분된 이미지 변화도 Sequence 전체를 정상/비정상 또는 전문가 정의 패턴으로 분류하는 문제이다.

예시: 3초 동안 360 Frame을 측정한 Sequence와 5초 동안 240 Frame을 측정한 Sequence는 길이와 Sampling Rate가 모두 다르다. 5가지 전문가 정의 패턴의 구체적 정의는 미기록.

고려할 사항 (AI 추가 설명, 검증 전 설계 후보):
- Frame Index만 맞추지 않고 실제 Timestamp, Frame Interval, FPS 및 전체 소요시간을 보존한다.
- 필요 시 공통 시간축 Resampling, Padding/Masking을 검토하되 이상 신호가 보간/평활화로 사라지지 않도록 한다.
- 길이가 서로 다른 입력을 처리하는 RNN/LSTM 또는 1D CNN + Masked/Global Pooling을 비교한다.
- 짧은 변화와 긴 변화 패턴을 함께 보기 위해 Multi-scale/Dilated CNN 또는 Encoder + Classification Head를 검토한다.
- 정상/비정상 Label 기준과 Train/Test 분리, Class별 Recall/Precision 및 False Negative를 먼저 정의한다.

~~~text
User input 단위 시계열 (timestamps + image changes)
                    ↓
     길이 및 Sampling Rate 차이 처리
                    ↓
       Encoder (1D CNN / LSTM 후보)
                    ↓
             Classification Head
                    ↓
      Normal / Abnormal 또는 Pattern Class
~~~

이 모델 설계는 강의 내용을 업무에 적용하기 위한 후보이며 실제 성능을 검증하지 않았다.

---

## 3. Recommender Systems: Basics

### 3.1. Recommendation 및 Utility Matrix

추천 시스템은 사용자에게 적합한 Item을 예측한다.

| 방식 | 기준 |
|---|---|
| Non-personalized | 인기 순위, 편집/큐레이션 |
| Content-based | 사용자 선호 Profile 및 Item Feature |
| Collaborative Filtering (CF) | 사용자와 Item의 Interaction |
| Hybrid | Content 및 Collaborative 정보 결합 |

Utility Matrix R: User 수 × Item 수의 선호도 행렬. 대부분의 사용자가 모든 Item을 평가하지 않으므로 Sparse하다.

| Feedback | 의미 |
|---|---|
| Explicit | 평점, 직접 평가 |
| Implicit | 클릭, 시청, 구매 등 행동 |

Implicit에서 1은 관측된 Interaction, 0은 미관측 상태이며 반드시 싫어한다는 의미는 아니다.

### 3.2. Content-based Recommendation

장르, 감독 등 Item Feature 및 User Profile을 비교해 추천한다. Deep Learning으로 이미지 등의 특징을 추출할 수도 있다. 사전학습된 Feature를 이용하거나 추천 Loss로 End-to-end Feature를 학습하는 방식이 가능하다.

### 3.3. Collaborative Filtering

| 구분 | User-User CF | Item-Item CF |
|---|---|---|
| 비교 대상 | User 간 | Item 간 |
| Utility Matrix | Row | Column |
| 예측 | 비슷한 사용자의 평점 참고 | 내가 평가한 비슷한 Item의 평점 참고 |

Jaccard Similarity (집합의 공통 원소 비율):

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

Jaccard는 단순 집합으로 정의하면 평점 크기를 직접 반영하지 않고 평가/상호작용 여부를 이용한다.

Cosine Similarity:

$$
\cos(x,y)=\frac{x^T y}{\|x\|\|y\|}
$$

Rating Prediction: 유사한 K명 중 해당 Item을 평가한 사람들의 평점을 평균 또는 유사도 가중 평균하여 예측한다. 미평가 값을 0으로 채우거나 사용자 평균을 제거하는 방식 등은 유사도 결과에 영향을 줄 수 있다.

장점: 별도의 Item Feature나 Profile을 설계할 필요가 적다.
단점: Interaction이 충분히 필요하고 신규 User/Item(Cold Start), 독특한 취향, 인기 편향 등의 문제가 있다.

강의 추가 설명 메모: 현대 추천 시스템은 Hybrid 및 Multimodal 방식도 활용한다.

### 3.4. Latent Factor Model (LFM)

Utility Matrix를 저차원 User/Item Embedding으로 분해하여 잠재 특징을 학습한다.

$$
R\approx UV^T
$$

| Matrix | Shape |
|---|---|
| R | (M, N) |
| U | (M, K) |
| V | (N, K) |

점수 계산:

$$
\hat r_{ui}=u_u^Tv_i
$$

Explicit Feedback에서는 관측된 평점에 대해서만 Loss를 계산하고 미관측 평점을 예측하는 형태로 학습할 수 있다.

$$
RMSE=\sqrt{\frac{1}{|E|}\sum_{(u,i)\in E}(r_{ui}-\hat r_{ui})^2}
$$

### 3.5. Neural Collaborative Filtering (NCF)

Dot Product 대신 Neural Network를 사용하여 User-Item 사이의 비선형 관계를 학습할 수 있다.

~~~text
User ID → User Embedding ─┐
                          ├→ Concatenate → MLP → Score
Item ID → Item Embedding ─┘
~~~

[시험 연계 ★] RecSys_NCF.ipynb의 구조 메모:

| 연산 | Shape |
|---|---|
| User / Item Embedding 각각 | (B, 32) |
| Concatenate | (B, 64) |
| Linear + ReLU | (B, 32) |
| Linear | (B, 1) |
| Score와 Rating | Shape를 맞춰 MSE Loss |

### 3.6. Implicit Feedback / BPR Loss

미관측 Item 전체를 실제 Negative라고 간주하면 안 된다. Ranking 학습에서는 관측된 Positive Item의 점수가 무작위로 샘플링한 미관측 Item보다 높아야 한다고 가정한다.

Bayesian Personalized Ranking:

$$
J=-\sum_{(u,i,j)}\log \sigma(s_{ui}-s_{uj})
$$

Sigmoid:

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

- 입력 범위: 모든 실수
- 출력 범위: (0,1)
- sigma(0)=0.5, 단조 증가
- Positive Score - Negative Score가 클수록 BPR Loss 감소.

[시험 연계 ★] 대표 PyTorch 연산 (설명용):

~~~python
pos_scores = (user_emb * pos_item_emb).sum(dim=1)
neg_scores = (user_emb * neg_item_emb).sum(dim=1)
loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
~~~

실제 실습에서는 Regularization 항이 추가될 수 있다.

---

## 4. Recommender Systems: Advanced

강의 순서: Graph-based Recommendation → Graph Neural Networks → Neural Graph Collaborative Filtering → Summary.

### 4.1. Graph-based Recommendation

Graph는 Node(객체)와 Edge(연결 관계)로 구성된다. Adjacency Matrix A는 연결 여부를 0/1로 표현할 수 있으며 일반적으로 Sparse하다.

| Directed Graph | Undirected Graph |
|---|---|
| 방향이 있는 Edge | 방향이 없는 Edge |
| 예: SNS Follow | 예: 친구 관계 |
| A가 비대칭일 수 있음 | A가 대칭 |

이번 강의는 구조가 단순한 **Undirected Graph**를 다룬다.

주요 Task:
- Link Prediction: 아직 연결되지 않은 두 Node 사이의 연결 예측.
- Node Classification: Node의 Class 예측.

Graph Representation Learning은 Node, Subgraph 또는 Entire Graph의 저차원 Embedding을 학습하여 그래프 구조가 특징 벡터에 반영되도록 하는 것이다.

추천 시스템은 User와 Item이라는 두 그룹으로 이루어진 Bipartite Graph로 표현할 수 있다. Edge는 Click, Purchase, Review 등의 Interaction이다. Timestamp가 붙을 수도 있으나 기본 CF/NGCF가 반드시 시간축을 학습하는 것은 아니다.

~~~mermaid
graph LR
    U1[User 1] --- I1[Item 1]
    U1 --- I2[Item 2]
    U2[User 2] --- I2
    U2 --- I3[Item 3]
~~~

추천은 과거 Edge를 기반으로 미래 User-Item Edge를 예측하는 Link Prediction 문제로 볼 수 있다. Score Function f(u,v)를 학습하여 점수가 높은 Item을 추천한다.

### 4.2. GNN (Graph Neural Networks)

Node의 주변 연결 관계(Neighborhood)가 Computation Graph를 결정한다. MLP의 Chain 형태 연산 구조를 그래프로 확장한 개념이다.

각 Node는 이전 Layer의 자기 자신 및 주변 Node의 특징을 이용해 새로운 특징을 계산한다. 동일 Layer의 모든 Node는 병렬 계산이 가능하다.

~~~text
A ─ B ─ C ─ D ─ E

A의 Layer 0: A
A의 Layer 1: A, B
A의 Layer 2: A, B, C
A의 Layer 3: A, B, C, D
~~~

L개의 GNN Layer를 통과하면 최대 L-hop 주변 정보를 반영할 수 있다. Layer 수가 많을수록 고려 가능한 Neighborhood는 넓어지나, 과도한 깊이는 Over-smoothing 등을 일으킬 수 있다.

### 4.3. GNN Layer: Message / Aggregation / Self-Connection / Activation

핵심: 주변 특징을 가져오고, 내 특징도 포함해서 하나의 새로운 특징 벡터로 만든다.

| 용어 | 실제 연산 |
|---|---|
| Neighborhood | 연결된 주변 Node |
| Message | 주변 Node의 특징을 변환 (Linear 등) |
| Aggregation | Feature별 Sum / Mean / Max |
| Self-Connection | 자기 자신의 특징도 포함 |
| Activation | ReLU, Sigmoid 등으로 비선형성 부여 |
| Hop | 연결 거리 |

~~~text
자기 자신 + 주변 Node의 특징 벡터
          ↓
Message (개별 특징 변환)
          ↓
Aggregation (특징 벡터 통합)
          ↓
Activation
          ↓
새로운 Node Embedding
~~~

예시:

~~~python
messages = torch.tensor([[1., 2.],
                         [3., 4.],
                         [5., 6.]])
messages.sum(dim=0)        # [9, 12]
messages.mean(dim=0)       # [3, 4]
messages.max(dim=0).values # [5, 6]
~~~

입력 Shape (3, 2) → 출력 Shape (2,). Aggregation은 점수 계산이 아니라 특징 벡터 통합 연산 자체이다.

Self-Connection은 이웃 집합 N(v)에 자기 자신 v를 포함하는 방식이다. 예를 들어 Mean 방식에서 (B+C+D)/3 대신 (A+B+C+D)/4를 적용한다(별도 변환 없는 단순 예시).

General Framework:

$$
m_u=\mathrm{MSG}(h_u),\quad u\in N(v)\cup\{v\}
$$

$$
\bar h_v=\mathrm{AGG}(\{m_u\mid u\in N(v)\},m_v)
$$

$$
h'_v=\sigma(\bar h_v)
$$

구성 요소의 선택에 따라 GCN, GraphSAGE, GAT, GIN 등 다양한 GNN이 존재한다.

### 4.4. GCN in the Matrix Form

모든 Node를 행렬로 구성하여 Message/Aggregation을 행렬 곱으로 계산할 수 있다.

$$
\tilde A=A+I,\qquad \tilde D_{ii}=\sum_j\tilde A_{ij}
$$

$$
H^{(l)}=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l-1)}W^{(l)}
$$

| Symbol | 의미 |
|---|---|
| A | Adjacency Matrix |
| I | Identity Matrix (Self-loop 추가) |
| D tilde | Self-loop 포함 연결 개수의 대각 행렬 |
| H | 모든 Node의 특징 행렬 |
| W | 학습할 Weight |

연결 개수에 따른 정규화로 연결이 많은 Node의 영향이 과도하게 커지는 것을 완화한다. 위 식은 Activation 전 연산으로, 이후 Activation을 적용할 수 있다.

### 4.5. Neural Graph Collaborative Filtering (NGCF)

기존 LFM은 User/Item Embedding의 Dot Product로 점수를 계산한다. 간접적인 관계를 학습에서 일부 반영할 수 있지만 고차 그래프 연결을 명시적으로 전파하지는 않는다.

~~~text
2-hop: User A — Item 1 — User B
4-hop: User A — Item 1 — User C — Item 2 — User B
~~~

NGCF는 GNN을 이용해 High-order Graph Structure를 Embedding에 명시적으로 반영한다.

#### Utility Matrix → Graph

예시: User 2명, Item 3개.

$$
R=\begin{bmatrix}1&1&0\\0&1&1\end{bmatrix}
$$

$$
A=\begin{bmatrix}0&R\\R^T&0\end{bmatrix}
$$

R은 (2,3), A는 (5,5). Graph 실습은 Dense Adjacency Matrix 대신 Edge Index 형태로 연결 정보를 저장할 수 있다.

#### NGCF Framework

~~~text
User-Item Interaction
        ↓
Graph 생성
        ↓
초기 User / Item Embedding
        ↓
GNN Layer 반복
        ↓
Graph-aware 최종 Embedding
        ↓
Dot Product (Score)
        ↓
BPR Loss
        ↓
Backpropagation
        ↓
초기 Embedding 및 GNN Weight 업데이트
~~~

| Parameter | 규모 |
|---|---|
| Shallow Embeddings | O(VD) |
| GNN Weights | O(LD²), 동일 차원의 단순화된 경우 |

V: 전체 Node 수, D: Embedding Dimension, L: Layer 수. 실제 NGCF는 Layer별 복수의 Weight가 존재할 수 있다.

Neighborhood Aggregation: 초기 Embedding을 Feature로 사용하고, 주변 특징을 AGG로 통합한 후 자기 자신의 특징을 COMBINE한다.

$$
h_v^{(l)}=\mathrm{COMBINE}\left(h_v^{(l-1)},\mathrm{AGG}(\{h_u^{(l-1)}:u\in N(v)\})\right)
$$

AGG에는 Sum/Mean/Max, COMBINE에는 Add/Concatenate 등을 사용할 수 있다. 모든 User/Item에 병렬로 적용한다.

Score Function:

$$
f(u,v)=z_u^Tz_v
$$

최종 Embedding으로 Dot Product를 계산하고 Implicit Feedback용 Loss(예: BPR)를 사용해 Gradient Descent로 학습한다.

[AI 추가 설명] NGCF 원래 구조는 여러 Layer의 Embedding을 결합할 수 있다. 실제 Notebook의 최종 Embedding 구성은 구현 코드를 기준으로 확인한다.

### 4.6. Summary

| 모델 | 특징 처리 | Score 계산 |
|---|---|---|
| CF | 기존 평점/Interaction 활용 | 유사도 기반 예측 |
| LFM | User/Item Embedding 학습 | Dot Product |
| NCF | Embedding 학습 + 비선형 관계 학습 | MLP |
| NGCF | Embedding 학습 + Graph 특징 전파 | Dot Product |

GNN은 Convolution의 아이디어를 그래프에 일반화한다. 그래프 연결 구조를 통해 User/Item의 간접 관계까지 특징에 반영한다.

---

## 5. 전체 모델 핵심 연산 비교

| 모델 | 내부 핵심 연산 | 데이터 구조 |
|---|---|---|
| MLP | Linear + Activation | Feature Vector |
| RNN | Linear(Input + Previous State) + Activation | Sequence |
| LSTM | Gate + Cell/Hidden State | Sequence |
| CNN | Convolution + Activation | Spatial/Temporal Grid |
| Transformer | Attention + FeedForward | Token Sequence 등 |
| GNN | Message + Aggregation + Activation | Graph |

용어를 외우기보다는 어떤 Tensor가 입력되고 어떤 연산을 거쳐 어떤 Shape의 Tensor가 출력되는지 이해한다.

## 6. [시험 연계 ★] Notebook 실습 준비

아래는 앞서 확인한 Notebook 구성에 기반한 복습 포인트이며, 출제 확정 목록이 아니다.

| Notebook | 핵심 구현 |
|---|---|
| [ts_practice.ipynb](3_4-ts-practice/ts_practice.ipynb) | Scaling, Sliding Window, DataLoader, LSTM/RNN/Conv1d, MSE, RMSE/MAPE, Encoder-Decoder |
| [RecSys_NCF.ipynb](7_8-recsys-practice/RecSys_NCF.ipynb) | User/Item Embedding, concatenate, MLP, MSE, RMSE, Recall@K/Precision@K |
| [RecSys_GCF_practice.ipynb](7_8-recsys-practice/RecSys_GCF_practice.ipynb) | Edge Index, NGCFLayer, Embedding, Message/Aggregation, Dot Product, BPR + Regularization, Recall@K/Precision@K/NDCG@K |

정답 Notebook: ts_solution.ipynb, RecSys_GCF_sol.ipynb. NCF는 완성된 코드 기반으로 연산을 이해하는 용도로 확인한다.

GCF 구현 복습 포인트:
- create_edge_index: User-Item Interaction을 Edge Index로 변환.
- NGCFLayer: W1/W2 등 학습 가능한 Linear, Message 및 Aggregation, LeakyReLU.
- NGCF: nn.Embedding(num_users + num_items, embedding_dim), 초기화, nn.ModuleList, Forward.
- Positive/Negative Score 및 BPR Loss: -mean(logsigmoid(pos_scores - neg_scores)).
- Backpropagation으로 초기 Node Embedding과 GNN Weight를 업데이트.

실습 PDF 3~4, 7~8은 이론 기록에서 제외하였다. Notebook 실습 진행 결과와 빈칸 정답은 별도 기록 대상으로 남겨 둔다.
