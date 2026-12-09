# Data Day 1 — Hands-on Practice

- Date: 2026-12-09
- Scope: Time Series Forecasting, NCF, NGCF
- Status: 시계열 실습 및 모델 변경 실험 완료, NCF 데이터 로딩 확인, NGCF 모델 TODO 학습 진행. NGCF 전체 학습/평가 완료 여부는 미확인.
- 원본 실습 Notebook은 변경하지 않음.

## 1. Source Notebooks

- [Time Series Practice](hands_on/3_4-ts-practice/ts_practice.ipynb) / [Solution](hands_on/3_4-ts-practice/ts_solution.ipynb)
- [NCF](hands_on/7_8-recsys-practice/RecSys_NCF.ipynb)
- [NGCF Practice](hands_on/7_8-recsys-practice/RecSys_GCF_practice.ipynb) / [Solution](hands_on/7_8-recsys-practice/RecSys_GCF_sol.ipynb)

교안 코드 및 실습 중 확인한 결과를 중심으로 정리한다. 추가 설명, 수정 제안 및 별도 실험은 구분하여 기록한다.

## 2. Time Series Forecasting

### 2.1 Overall Flow

```mermaid
flowchart TD
 A["GOOG 데이터 수집"] --> B["Train/Test Split (80:20)"]
 B --> C["Open 선택 + MinMax Scaling"]
 C --> D["Sliding Window (50)"]
 D --> E["DataLoader (32)"]
 E --> F["LSTM / Conv1D / RNN"]
 F --> G["MSE Loss + Adam"]
 G --> H["Forecasting / RMSE / MAPE"]
 D --> I["Optional: 50일 Input / 10일 Target"]
 I --> J["Encoder-Decoder"]
 J --> H
```

### 2.2 Data Preprocessing

실행 결과: 2020-01-02~2024-12-30, 1257개 거래일, Close/High/Low/Open/Volume 5개 열. Open만 선택하여 단변량 시계열 예측 수행.

| 단계 | Train shape | Test shape |
|---|---|---|
| 원본 | (1257, 5) 전체 | |
| 시간 순서 80:20 분리 및 Open 선택 | (1006, 1) | (251, 1) |
| MinMax Scaling | (1006, 1) | (251, 1) |
| Sliding Window X | (956, 50, 1) | (201, 50, 1) |
| Target y | (956,) | (201,) |
| 일반 Batch X/y | (32, 50, 1) / (32,) | 동일 (마지막 Batch 제외) |

```python
train_data = df[:training_data_len][['Open']]
test_data = df[training_data_len:][['Open']]
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data.values)
test_scaled = scaler.transform(test_data.values)

sequence_length = 50
def convert_data_into_tensors(data_seq):
    features, labels = [], []
    for i in range(len(data_seq) - sequence_length):
        features.append(data_seq[i:i + sequence_length])
        labels.append(data_seq[i + sequence_length, 0])
    features, labels = np.array(features), np.array(labels)
    return (torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.float32))
```

- fit: Train의 Min/Max 계산 및 저장. transform: 동일 기준으로 정규화. Test가 Train 범위를 벗어나면 0~1 외의 값도 가능.
- Sliding Window: 1~50일 → 51일, 2~51일 → 52일. 샘플 생성 단계이며 Batch는 샘플 묶기 단계.
- Train shuffle=True는 독립 Window의 순서만 변경한다. Window 내부 시간 순서는 유지. Test shuffle=False는 결과 순서 보존. Stateful RNN에서는 별도 고려 필요.

### 2.3 Model: LSTM / CNN / RNN

```python
input_size = X_train.shape[-1]  # 1, 각 시점의 Feature 수
hidden_size = 64
num_layers = 2
# LSTM
self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
self.linear = nn.Linear(hidden_size, 1)
# forward
out, _ = self.lstm(x)
return self.linear(out)
```

| 모델 | Input | 특징 추출 결과 | Linear Output |
|---|---|---|---|
| LSTM | (B,50,1) | (B,50,64) | (B,50,1) |
| RNN | (B,50,1) | (B,50,64) | (B,50,1) |
| Conv1D | (B,1,50) (transpose 후) | (B,64,49) | (B,49,1) (transpose 후) |

- input_size가 5라도 hidden_size=64이면 출력 Feature는 64. num_layers=2는 두 층을 쌓는 것.
- Linear는 마지막 차원에 64→1 변환 적용. Weight (1,64), Bias (1,).
- __init__은 Layer 및 초기 파라미터 생성, forward는 실제 연산 순서.
- RNN은 hidden state(h), LSTM은 hidden state(h)와 cell state(c)를 사용. h/c shape=(2,B,64). LSTM에서 반환값을 무시하더라도 내부적으로 c는 사용된다.
- Cell State: Forget/Input/Output Gate를 통해 기억을 유지 및 갱신하는 경로. 장기 정보 유지에 유리하지만 정확도 향상 보장은 아님.

CNN TODO:

```python
self.conv1d = nn.Conv1d(in_channels=input_size,
                        out_channels=hidden_size, kernel_size=2, stride=1)
self.fc = nn.Linear(hidden_size, 1)
# forward
x = x.transpose(1, 2)  # (B,1,50)
x = self.conv1d(x)     # (B,64,49)
x = x.transpose(1, 2)  # (B,49,64)
return self.fc(x)      # (B,49,1)
```

Kernel Size는 참조 범위, Stride는 이동 간격, Out Channels는 특징 차원. 현재 Conv1D 한 층과 마지막 출력 선택 방식은 실제로 마지막 2일만 사용한다. kernel size는 Hyperparameter이며 multi-scale CNN으로 확장 가능.

RNN TODO:

```python
self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
self.fc = nn.Linear(hidden_size, 1)
# forward
out, _ = self.rnn(x)
return self.fc(out)
```

### 2.4 Training / Evaluation — TODO

```python
loss_fn = nn.MSELoss(reduction='mean')
optimizer = optim.Adam(model.parameters(), lr=1e-3)
model.train()
for batch_x, batch_y in train_loader:
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    pred = model(batch_x)[:, -1, 0]
    loss = loss_fn(pred, batch_y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    total_train_loss += loss.item()
avg_loss = total_train_loss / len(train_loader)
train_hist.append(avg_loss)

model.eval()
with torch.no_grad():
    for test_x, test_y in test_loader:
        test_x, test_y = test_x.to(device), test_y.to(device)
        test_pred = model(test_x)[:, -1, 0]
        test_loss = loss_fn(test_pred, test_y)
        total_test_loss += test_loss.item()
```

[:, -1, 0]는 모든 Batch, 마지막 Time Step, 첫 번째 Feature 선택: (B,T,1) → (B,). 정답 y와 Shape를 맞춘다. Epoch Loss는 교안 기준 Batch Loss 평균이며 마지막 Batch 크기 차이가 있다. Evaluation에서는 Weight Update 없음.

### 2.5 Forecasting / Test

교안 plot_forecasting은 60번 예측: 처음 30번은 실제 정답을 다음 입력에 넣고, 이후 30번은 예측값을 다음 입력으로 넣는다. np.roll로 Window 이동. Recursive Forecasting에서 오차 누적 및 특정 값 수렴 가능. 미래 날짜축 pd.date_range는 실제 거래일과 다를 수 있다.

```python
model.eval()
with torch.no_grad():
    X_test = X_test.to(device)
    test_predictions = model(X_test)[:, -1, 0]
test_predictions = test_predictions.cpu().numpy()
y_test = y_test.cpu().numpy()
rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
mape = mean_absolute_percentage_error(y_test, test_predictions)
```

사용자 실측 LSTM 결과: RMSE 0.0802, MAPE 0.0561. 교안 예시 0.1194 / 0.0847. 데이터/환경 동일 여부 미검증. 정규화 값 기준이므로 MAPE 5.61%는 실제 달러 주가 오차율이 아님. 실제 주가 평가에는 inverse_transform 필요. 이 Test는 1-step 성능이며 30-step 성능과 구별.

### 2.6 Optional: Encoder-Decoder — TODO

목표: 과거 50일 → 미래 10일. Encoder는 최종 h를 반환. Decoder는 이전 예측값 및 h를 받아 예측값과 갱신된 h 반환.

```python
class EncoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
    def forward(self, x):
        _, h = self.rnn(x)
        return h

class DecoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x, h):
        out, h = self.rnn(x, h)
        return self.fc(out), h

# RNNRNN.forward
h = self.encoder(source)
predictions = []
input = source[:, -1, :].unsqueeze(1)  # (B,1,1)
for t in range(target_len):
    out, h = self.decoder(input, h)
    predictions.append(out.squeeze(1))
    input = out
outputs = torch.stack(predictions, dim=1)  # (B,10,1)
return outputs
```

Encoder에는 Linear 불필요 (기억 전달). Decoder에는 주가 예측을 위해 Linear 필요. 이전 예측값은 다음 step에 입력되며 h 갱신에 반영. 다중 시점 Loss를 직접 학습하지만 오차 누적은 여전히 가능.

### 2.7 Additional Experiment (교안 외 실험)

RNN Encoder-Decoder → LSTM Encoder-Decoder 변경:

```python
# Encoder: nn.RNN -> nn.LSTM
_, (h, c) = self.rnn(x)
return h, c
# Decoder: nn.RNN -> nn.LSTM
def forward(self, x, h, c):
    out, (h, c) = self.rnn(x, (h, c))
    return self.fc(out), h, c
# RNNRNN
h, c = self.encoder(source)
# inside loop
out, h, c = self.decoder(input, h, c)
```

- UnboundLocalError: c 초기화 누락 → h,c = self.encoder(source).
- TypeError: Decoder forward 인자 불일치 → x,h,c로 선언 및 반환 변경. Notebook 클래스 수정 후 모델 재생성 필요.
- 관측: RNN 64/10은 과소 예측 및 하락 경향, LSTM 64/10은 평탄해졌지만 실제 상승 미반영. LSTM 128/50은 일부 추세 개선, 여전히 장기 하락. 그래프 관찰이며 정확한 비교 지표는 미확인.
- Epoch 50 실험에서 초반 Loss 감소 후 개선이 제한적. 10 Epoch도 검토. 최적 Epoch는 Seed마다 달라질 수 있으므로 단일 그래프로 확정하지 않는다.
- Seed 자체가 바뀌는 것이 아니라 난수 생성기의 상태가 진행. 각 실험 전 seed 고정 → 모델 재생성 → 학습. 여러 Seed 평균/편차, Validation 기반 Early Stopping/Best Checkpoint, 1~10 step별 RMSE, 단순 persistence baseline을 추가 검토.
- 시험 대비 핵심은 원래 Notebook의 빈칸. LSTM Encoder-Decoder 변경은 추가 실험.

## 3. Recommendation System: NCF

Notebook: RecSys_NCF.ipynb. 명시적인 TODO 없음.

MovieLens 데이터 로딩 결과: 100836개 평점, 610명 User, 9724개 Movie. 기존 ZIP 재사용/압축 해제 메시지는 오류 아님.

```mermaid
flowchart TD
 A["User ID + Movie ID + Rating"] --> B["LabelEncoder / Train-Test Split"]
 B --> C["Dataset / DataLoader"]
 C --> D["User / Movie Embedding + NCF"]
 D --> E["예측 평점"]
 E --> F["Training / RMSE / Recall@k / Precision@k"]
```

- 교안은 userId/movieId를 연속 정수로 인코딩하고 9:1 split, rating 기준 stratify 사용.
- NCF는 사용자와 영화의 관계를 학습하는 지도학습 방식. 오늘 NCF는 데이터 로딩까지 확인. 모델/평가 전체 코드 실행은 확인되지 않음.
- 로컬 실행 환경에서는 Colab 경로를 실제 ratings.csv 위치로 변경할 필요가 있을 수 있다.

## 4. Recommendation System: NGCF

Notebook: RecSys_GCF_practice.ipynb. TODO 2개 클래스, 총 8개 빈칸 표시. BPR Loss, Training, Evaluation은 제공 코드.

### 4.1 Overall Flow

```mermaid
flowchart TD
 A["MovieLens Data"] --> B["User-Movie Bipartite Graph"]
 B --> C["Initial Node Embedding H0"]
 C --> D["NGCFLayer: Degree / Normalization"]
 D --> E["Message Passing: User ↔ Movie"]
 E --> F["Aggregation: Neighbor + Self"]
 F --> G["Activation / Updated Embedding"]
 G --> H["Repeat Layers"]
 H --> I["Concat H0...HL"]
 I --> J["Split User / Item"]
 J --> K["BPR Loss / Backpropagation"]
 K --> L["Evaluation"]
 class D,E,F,I,J todo
 classDef todo fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
```

### 4.2 NGCFLayer — TODO 4곳

- src: User index, dst: Movie index(전체 node index에서 User 뒤에 위치).
- node_features: 각 Node의 이전 Layer Embedding, shape (N,d).
- W1: 특징 변환; W2: User/Movie element-wise interaction 변환.
- deg: 각 Node의 연결 개수. index_add_로 Edge 수 누적.

```python
src, dst = edge_index
deg = torch.zeros(node_features.size(0), device=node_features.device)
deg.index_add_(0, src, torch.ones_like(src, dtype=torch.float))
deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))

# TODO 1
norm = 1.0 / torch.sqrt(deg[src] * deg[dst])
src_feat = node_features[src]
dst_feat = node_features[dst]

# Provided: Movie -> User
edge_messages_for_src = self.W1(dst_feat) + self.W2(src_feat * dst_feat)
edge_messages_for_src *= norm.unsqueeze(1)

# TODO 2, 3: User -> Movie
edge_messages_for_dst = self.W1(src_feat) + self.W2(src_feat * dst_feat)
edge_messages_for_dst *= norm.unsqueeze(1)

aggregated_messages = torch.zeros_like(node_features)
# 아래 User index_add_는 교안 index_add의 수정 제안
aggregated_messages.index_add_(0, src, edge_messages_for_src)
aggregated_messages[:user_num] += self.W1(node_features[:user_num])

# TODO 4
aggregated_messages.index_add_(0, dst, edge_messages_for_dst)
aggregated_messages[user_num:] += self.W1(node_features[user_num:])

aggregated_features = self.leaky_relu(aggregated_messages)
return aggregated_features
```

- Normalization: 1/sqrt(deg(u)*deg(i)). 연결 수 차이 보정.
- Message는 Edge 단위; Aggregation은 같은 Node index의 Message 합산 + 자기 자신의 W1 변환.
- [:user_num]은 User, [user_num:]은 Movie. 좌우 범위를 동일하게 맞춰야 한다. 사용자가 작성한 aggregated_messages[:user_num] += self.W1(node_features[user_num:])는 서로 다른 Node 그룹이므로 수정 필요.
- 교안 및 정답지에서 User aggregation에 index_add()를 사용하고 반환값을 버리는 문제가 확인됨. index_add_() 또는 반환값 대입이 수정 제안이며 원본은 미수정.
- zeros_like(node_features)는 input_dim==output_dim을 전제. 다른 출력 차원이 필요하면 (N, output_dim)으로 초기화하는 것이 추가 개선 방향.

### 4.3 NGCF — TODO 4곳

nn.Embedding(num_users+num_items, embedding_dim)으로 초기 학습 가능한 Node Embedding 생성, Xavier 초기화. ModuleList로 NGCFLayer 반복.

```python
def forward(self, edge_index):
    node_features = self.node_embeddings.weight
    layer_outputs = [node_features]
    for layer in self.layers:
        # TODO 1
        node_features = layer(edge_index, node_features,
                              self.num_users, self.num_items)
        layer_outputs.append(node_features)

    # TODO 2, 3, 4
    final_features = torch.cat(layer_outputs, dim=1)
    user_features = final_features[:self.num_users]
    item_features = final_features[self.num_users:]
    return user_features, item_features
```

예시: 610 User + 9724 Movie, embedding_dim=64, 3개 Layer가 모두 64라고 가정하면 H0/H1/H2/H3 각각 (10334,64) → concatenate (10334,256) → User (610,256), Movie (9724,256). 이는 설명용 Shape이며 실제 NGCF 설정은 Notebook 실행값 기준.

H0=초기 Embedding, H1=직접 이웃, H2=최대 2-hop, H3=최대 3-hop 정보. 마지막 Layer만 사용하는 대신 모든 Layer 특징을 결합.

### 4.4 BPR Loss (제공 코드)

```python
pos_scores = torch.sum(user_emb * pos_item_emb, dim=1)
neg_scores = torch.sum(user_emb * neg_item_emb, dim=1)
loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
reg_loss = reg_weight * (
    user_emb.norm(2).pow(2) +
    pos_item_emb.norm(2).pow(2) +
    neg_item_emb.norm(2).pow(2)
) / user_emb.size(0)
return loss + reg_loss
```

BPR: Positive item score가 Negative보다 높도록 학습. 점수는 User/Item Embedding의 내적. Negative는 관측되지 않은 상호작용으로, 실제 비선호를 확정하는 것은 아님.

## 5. Exam Review Checklist

| 실습 | 직접 작성/복습 포인트 |
|---|---|
| TS | Train/Eval device 이동, 마지막 시점 선택, MSE, zero_grad/backward/step |
| TS Test | RMSE/MAPE 인자 순서 및 CPU→NumPy |
| CNN | Conv1d 채널, kernel/stride, transpose, Linear |
| RNN | nn.RNN 선언 및 forward |
| Encoder-Decoder (Optional) | h 반환, Decoder x/h 입력, 예측/h 반환 |
| NCF | 데이터 흐름 이해 (명시적 TODO 없음) |
| NGCF Layer | Degree normalization, 역방향 message, normalization, aggregation |
| NGCF Model | Layer 호출, torch.cat(dim=1), User/Item 분리 |

실습 빈칸 중심의 우선순위이며 실제 시험 출제를 보장하지 않음.

## 6. Related Work Project

[Timeseries_project.md](Timeseries_project.md): SSIM 시계열의 가변 FPS/길이/진폭/폭을 고려한 6개 패턴 검출 및 Clustering. 지도학습의 정답 데이터 구축과 비지도 군집화 기반 라벨링 보조, Multi-scale CNN, DTW, Shapelet 등의 검토는 별도 프로젝트 문서 참조.
