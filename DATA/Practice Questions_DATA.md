# Practice Questions — DATA

> AI Specialist 인증시험 대비. 전체 10문제 중 Time Series 1문제, Graph 1문제 예상(공식 배분 아님). 아래 6개 대문제는 복습용 문제은행이다.
> 실제 교안 기반 코드 빈칸형. 각 소문항은 독립적으로 풀이하며 import와 skeleton을 제공한다. 정답은 하단에 분리했다.

## 0. Flow

### Time Series

```mermaid
flowchart TD
 A[Time Series] --> B[Chronological Split]
 B --> C[MinMax Scaling]
 C --> D[Sliding Window]
 D --> E[DataLoader]
 E --> F[LSTM / RNN / Conv1D]
 E --> G[Encoder-Decoder]
 F --> H[MSE Loss]
 G --> H
 H --> I[Backward / Optimizer]
 I --> J[Eval / RMSE / MAPE]
```

### Graph

```mermaid
flowchart TD
 A[User / Movie / Rating] --> B[ID Encoding]
 B --> C[Bipartite Graph]
 C --> D[Initial Embedding H0]
 D --> E[Degree Normalization]
 E --> F[Message Passing]
 F --> G[Aggregation + Self Connection]
 G --> H[Activation / Repeat Layers]
 H --> I[Concat H0 to HL]
 I --> J[Split User / Item]
 J --> K[Inner Product]
 K --> L[BPR Loss]
 L --> M[Backward / Optimizer]
 B --> N[NCF Embeddings]
 N --> O[Concatenate / MLP / Rating]
```

| 문제 | 범위 | 우선순위 | 시간 |
|---|---|---|---|
| Q1 | Time Series Preprocessing | 높음 | 8분 |
| Q2 | Model / Training / Evaluation | 최상 | 15분 |
| Q3 | Encoder-Decoder (Optional) | 높음 | 10분 |
| Q4 | NGCF Layer | 최상 | 12분 |
| Q5 | NGCF Model / BPR | 최상 | 10분 |
| Q6 | NCF | 보충 | 5분 |

실전 예상: Time Series는 Q1~Q2 결합 또는 Q3 변형, Graph는 Q4~Q5 결합. NCF는 원본에 명시적 TODO가 없어 후순위. 총 60분 + 오답 반복 15분.

## Common Imports

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
```

## Q1. Time Series — Data Preprocessing

출처: ts_practice.ipynb 데이터 구성 코드. 단변량 Open 가격, (N,1), 충분한 데이터 길이 가정.

### Q1-1. Chronological Split / Scaling

요구사항: 첫 80% train, 나머지 test. Train만 fit하여 test leakage 방지.

```python
def preprocess(data):
    cut = int(len(data)*0.8)
    train_data = ___ # (a)
    test_data = ___ # (b)
    scaler = MinMaxScaler(feature_range=(0,1))
    train_scaled = ___ # (c)
    test_scaled = ___ # (d)
    return train_scaled, test_scaled, scaler
```

### Q1-2. Sliding Window

요구사항: 과거 L일 -> 다음 1일. X=(N-L,L,1), y=(N-L,).

```python
def make_windows(data_seq, L=50):
    features, labels = [], []
    for i in range(___): # (a)
        features.append(___) # (b)
        labels.append(___) # (c)
    X = torch.tensor(np.array(features),dtype=torch.float32)
    y = torch.tensor(np.array(labels),dtype=torch.float32)
    return X,y
```

### Q1-3. Dataset / DataLoader

요구사항: train은 window 단위 shuffle, test는 시간 순서 유지.

```python
def make_loaders(X_train,y_train,X_test,y_test,batch_size=32):
    train_ds = ___ # (a)
    test_ds = TensorDataset(X_test,y_test)
    train_loader = ___ # (b)
    test_loader = ___ # (c)
    return train_loader,test_loader
```

## Q2. Time Series — Model / Training / Evaluation

출처: ts_practice.ipynb cells 23,27,29,34. LSTM은 제공 코드 변형.

### Q2-1. RNN / LSTM

입력 (B,T,I), output (B,T,1). batch_first=True.

```python
class RNNModel(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers):
        super().__init__()
        self.rnn = ___ # (a)
        self.fc = ___ # (b)

    def forward(self,x):
        out, h = ___ # (c)
        return ___ # (d)

class LSTMModel(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers):
        super().__init__()
        self.lstm = ___ # (e)
        self.fc = nn.Linear(hidden_size,1)

    def forward(self,x):
        out,(h,c) = ___ # (f)
        return self.fc(out)
```

### Q2-2. Conv1D

입력 (B,T,I), kernel=2,stride=1,padding=0. Conv 출력 (B,H,T-1), 최종 (B,T-1,1).

```python
class Conv1DModel(nn.Module):
    def __init__(self,input_size,hidden_size):
        super().__init__()
        self.conv1d = ___ # (a)
        self.fc = ___ # (b)

    def forward(self,x):
        x = ___ # (c) Conv1d 입력 순서로 변환
        x = self.conv1d(x)
        x = ___ # (d) Linear 입력 순서로 복원
        return self.fc(x)
```

### Q2-3. Train / Eval

요구사항: 모든 모델의 마지막 시점, 첫 feature를 예측으로 선택. y=(B,). 각 batch MSE 평균을 기록한다(교안 방식).

```python
def run_epoch(model,train_loader,test_loader,optimizer,device):
    loss_fn = nn.MSELoss()
    model.train()
    total_train_loss = 0.
    for batch_x,batch_y in train_loader:
        batch_x,batch_y = ___ # (a)
        pred = ___ # (b)
        loss = ___ # (c)
        ___ # (d) gradient 초기화
        ___ # (e) 역전파
        ___ # (f) parameter update
        total_train_loss += loss.item()

    ___ # (g) eval 모드
    total_test_loss = 0.
    with torch.no_grad():
        for test_x,test_y in test_loader:
            test_x,test_y = test_x.to(device),test_y.to(device)
            test_pred = ___ # (h)
            test_loss = ___ # (i)
            total_test_loss += test_loss.item()
    return total_train_loss/len(train_loader),total_test_loss/len(test_loader)
```

### Q2-4. RMSE / MAPE

교안과 동일하게 normalized 값 기준 평가. y_test는 CPU tensor, 모델은 device에 배치됨.

```python
def test(model,X_test,y_test,device):
    model.eval()
    with torch.no_grad():
        y_hat = model(X_test.to(device))
        pred = ___ # (a)
    pred = ___ # (b) CPU numpy
    y = y_test.cpu().numpy()
    rmse = ___ # (c)
    mape = ___ # (d)
    return rmse,mape
```

실제 가격 단위 평가가 요구되면 scaler.inverse_transform을 y 및 pred에 적용한다. sklearn MAPE는 비율이며 정답 0 근처에서 불안정하다.

## Q3. Time Series — Encoder-Decoder (Optional)

출처: ts_practice.ipynb cell 43. 단변량 50일 입력 -> 10일 예측.

### Q3-1. Encoder / Decoder RNN

Encoder는 최종 hidden state만 반환. Decoder는 예측과 갱신된 hidden state 반환.

```python
class EncoderRNN(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers):
        super().__init__()
        self.rnn = ___ # (a)

    def forward(self,x):
        _,h = ___ # (b)
        return ___ # (c)

class DecoderRNN(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers):
        super().__init__()
        self.rnn = nn.RNN(input_size,hidden_size,num_layers,batch_first=True)
        self.fc = ___ # (d)

    def forward(self,x,h):
        out,h = ___ # (e)
        return ___ # (f)
```

### Q3-2. Autoregressive Multi-step Forward

Encoder와 Decoder는 제공된 상태. source=(B,T,1), 결과=(B,target_len,1). target_len>=1.

```python
def forward(self,source,target_len):
    h = ___ # (a)
    predictions = []
    x = ___ # (b) 마지막 관측값 (B,1,1)
    for t in range(target_len):
        out,h = ___ # (c)
        predictions.append(___) # (d)
        x = ___ # (e) 이전 예측값을 다음 입력으로
    return ___ # (f)
```

## Q4. Graph — NGCFLayer

출처: RecSys_GCF_practice.ipynb cell 13 (원본 TODO 집중 영역).
edge_index=(2,E), src=user, dst=item의 전체 그래프 node ID. node_features=(U+I,d_in).
모든 edge는 user->item으로 한 번만 저장, 양방향 message 계산.

### Q4-1. Degree / Normalization

```python
def edge_norm(edge_index,node_features):
    src,dst = edge_index
    deg = torch.zeros(node_features.size(0),device=node_features.device)
    deg.index_add_(0,src,torch.ones_like(src,dtype=torch.float))
    ___ # (a) movie degree 누적
    norm = ___ # (b) 1/sqrt(deg(u)*deg(i))
    return norm
```

### Q4-2. Bidirectional Message

W1/W2는 nn.Linear(d_in,d_out). element-wise interaction과 normalization을 적용한다.

```python
def messages(self,src,dst,node_features,norm):
    src_feat = node_features[src]
    dst_feat = node_features[dst]
    edge_messages_for_src = self.W1(dst_feat) + self.W2(src_feat*dst_feat)
    edge_messages_for_src *= norm.unsqueeze(1)
    edge_messages_for_dst = ___ # (a) user -> item
    edge_messages_for_dst *= ___ # (b)
    return edge_messages_for_src,edge_messages_for_dst
```

### Q4-3. Aggregation / Self Connection

동일 node로 향하는 모든 message를 더하고, user/item 자기 자신의 W1 변환을 더한다. d_out이 d_in과 달라도 동작해야 한다.

```python
def aggregate(self,src,dst,node_features,user_num,msg_src,msg_dst):
    aggregated_messages = node_features.new_zeros(
        node_features.size(0),self.W1.out_features)
    ___ # (a) user neighbor aggregation
    ___ # (b) user self connection
    ___ # (c) item neighbor aggregation
    ___ # (d) item self connection
    return ___ # (e) LeakyReLU
```

주의: 원본 문제/정답지의 user aggregation은 index_add() 반환값을 버린다. 여기서는 index_add_()로 수정한 skeleton을 사용한다. zeros_like(node_features)는 d_in==d_out일 때만 가능하다.

## Q5. Graph — NGCF Model / BPR Loss

출처: RecSys_GCF_practice.ipynb cell 14. BPR은 원본 제공 코드에서 변형.

### Q5-1. Initial Embedding / Multiple Layers

NGCFLayer는 Q4의 로직을 구현한 제공 클래스. 초기 embedding 포함 모든 layer의 feature 결합.

```python
class NGCF(nn.Module):
    def __init__(self,num_users,num_items,embedding_dim,layer_dims):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.node_embeddings = ___ # (a)
        nn.init.xavier_uniform_(self.node_embeddings.weight)
        self.layers = nn.ModuleList([
            NGCFLayer(embedding_dim if i==0 else layer_dims[i-1],d)
            for i,d in enumerate(layer_dims)
        ])

    def forward(self,edge_index):
        node_features = self.node_embeddings.weight
        layer_outputs = [node_features]
        for layer in self.layers:
            node_features = ___ # (b)
            layer_outputs.append(node_features)
        final_features = ___ # (c) feature dimension concat
        user_features = ___ # (d)
        item_features = ___ # (e)
        return user_features,item_features
```

### Q5-2. BPR Loss

u,p,n=(B,D). positive score가 negative score보다 높아지도록 학습.

```python
def bpr_loss(u,p,n,reg_weight=1e-4):
    pos_scores = ___ # (a) inner product
    neg_scores = ___ # (b)
    loss = ___ # (c) negative log sigmoid
    reg_loss = reg_weight*(u.norm(2).pow(2)+p.norm(2).pow(2)+n.norm(2).pow(2))/u.size(0)
    return loss+reg_loss
```

### Q5-3. Recommendation Score / Training

user_ids,pos_ids,neg_ids는 각각 user/item embedding의 로컬 index. optimizer에는 모델 전체 parameter 포함.

```python
def train_step(model,edge_index,user_ids,pos_ids,neg_ids,optimizer):
    model.train()
    optimizer.zero_grad()
    user_features,item_features = model(edge_index)
    u = ___ # (a)
    p = ___ # (b)
    n = ___ # (c)
    loss = bpr_loss(u,p,n)
    ___ # (d)
    ___ # (e)
    return loss.item()

def topk_items(user_vector,item_features,k):
    scores = ___ # (f) 모든 item과 inner product
    return scores.topk(k).indices
```

top-k는 score 계산 연습이며 실제 평가에서는 이미 소비한 train item을 제외해야 한다.

## Q6. Graph — NCF (보충)

출처: RecSys_NCF.ipynb. 원본 명시 TODO 없음. 교안 모델 변형.

### Q6-1. ID Encoding / Embedding

```python
def encode_ids(df):
    df = df.copy()
    df["userId"] = ___ # (a)
    df["movieId"] = ___ # (b)
    return df

class NCF(nn.Module):
    def __init__(self,n_users,n_movies,dim=32):
        super().__init__()
        self.user_embedding = ___ # (c)
        self.movie_embedding = ___ # (d)
        self.fc1 = nn.Linear(2*dim,dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dim,1)

    def forward(self,users,movies):
        u = self.user_embedding(users)
        m = self.movie_embedding(movies)
        x = ___ # (e) (B,2*dim)
        hidden = ___ # (f)
        return ___ # (g) (B,1)
```

## 정답 — 풀이 후 확인

<details>
<summary>Q1 정답</summary>

```python
# Q1-1
train_data = data[:cut]
test_data = data[cut:]
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)
# Q1-2
# a: len(data_seq)-L
# b: data_seq[i:i+L]
# c: data_seq[i+L,0]
# Q1-3
train_ds = TensorDataset(X_train,y_train)
train_loader = DataLoader(train_ds,batch_size=batch_size,shuffle=True)
test_loader = DataLoader(test_ds,batch_size=batch_size,shuffle=False)
```

Train만 fit. Window 내부 시간 순서는 유지.
</details>

<details>
<summary>Q2 정답</summary>

```python
# Q2-1
self.rnn = nn.RNN(input_size,hidden_size,num_layers,batch_first=True)
self.fc = nn.Linear(hidden_size,1)
out,h = self.rnn(x)
# d: self.fc(out)
self.lstm = nn.LSTM(input_size,hidden_size,num_layers,batch_first=True)
out,(h,c) = self.lstm(x)
# Q2-2
self.conv1d = nn.Conv1d(input_size,hidden_size,kernel_size=2,stride=1)
self.fc = nn.Linear(hidden_size,1)
x = x.transpose(1,2)
x = x.transpose(1,2) # conv 이후
# Q2-3
batch_x,batch_y = batch_x.to(device),batch_y.to(device)
pred = model(batch_x)[:,-1,0]
loss = loss_fn(pred,batch_y)
optimizer.zero_grad()
loss.backward()
optimizer.step()
model.eval()
test_pred = model(test_x)[:,-1,0]
test_loss = loss_fn(test_pred,test_y)
# Q2-4
pred = y_hat[:,-1,0]
pred = pred.cpu().numpy()
rmse = np.sqrt(mean_squared_error(y,pred))
mape = mean_absolute_percentage_error(y,pred)
```

[:, -1, 0]는 (B,T,1) -> (B,). Conv1d는 (B,C,T).
</details>

<details>
<summary>Q3 정답</summary>

```python
# Q3-1
self.rnn = nn.RNN(input_size,hidden_size,num_layers,batch_first=True)
_,h = self.rnn(x)
# c: h
self.fc = nn.Linear(hidden_size,1)
out,h = self.rnn(x,h)
# f: self.fc(out),h
# Q3-2
h = self.encoder(source)
x = source[:,-1,:].unsqueeze(1)
out,h = self.decoder(x,h)
# d: out.squeeze(1)
x = out
# f: torch.stack(predictions,dim=1)
```

Encoder에는 Linear 없음. Decoder는 hidden state와 이전 예측을 전달.
</details>

<details>
<summary>Q4 정답</summary>

```python
# Q4-1
deg.index_add_(0,dst,torch.ones_like(dst,dtype=torch.float))
norm = 1.0/torch.sqrt(deg[src]*deg[dst])
# Q4-2
edge_messages_for_dst = self.W1(src_feat)+self.W2(src_feat*dst_feat)
edge_messages_for_dst *= norm.unsqueeze(1)
# Q4-3
aggregated_messages.index_add_(0,src,msg_src)
aggregated_messages[:user_num] += self.W1(node_features[:user_num])
aggregated_messages.index_add_(0,dst,msg_dst)
aggregated_messages[user_num:] += self.W1(node_features[user_num:])
# e: self.leaky_relu(aggregated_messages)
```

src에 더할 message는 movie 정보, dst에 더할 message는 user 정보. dst는 전체 node index이고 self connection의 slice는 양쪽이 같아야 한다.
</details>

<details>
<summary>Q5 정답</summary>

```python
# Q5-1
self.node_embeddings = nn.Embedding(num_users+num_items,embedding_dim)
node_features = layer(edge_index,node_features,self.num_users,self.num_items)
final_features = torch.cat(layer_outputs,dim=1)
user_features = final_features[:self.num_users]
item_features = final_features[self.num_users:]
# Q5-2
pos_scores = torch.sum(u*p,dim=1)
neg_scores = torch.sum(u*n,dim=1)
loss = -F.logsigmoid(pos_scores-neg_scores).mean()
# Q5-3
u = user_features[user_ids]
p = item_features[pos_ids]
n = item_features[neg_ids]
loss.backward()
optimizer.step()
scores = item_features @ user_vector
```

H0...HL은 node dimension이 아니라 feature dimension으로 concat. BPR은 positive-negative score 차이를 최적화.
</details>

<details>
<summary>Q6 정답</summary>

```python
# Q6-1
df["userId"] = LabelEncoder().fit_transform(df["userId"])
df["movieId"] = LabelEncoder().fit_transform(df["movieId"])
self.user_embedding = nn.Embedding(n_users,dim)
self.movie_embedding = nn.Embedding(n_movies,dim)
x = torch.cat([u,m],dim=1)
hidden = self.relu(self.fc1(x))
# g: self.fc2(hidden)
```
</details>

## Sources

- [Exam Guide](../README.md)
- [Practice Notes](1day_practice.md)
- [Concepts](hands_on/1day_Concepts.md)
- [Time Series Practice](hands_on/3_4-ts-practice/ts_practice.ipynb)
- [NGCF Practice](hands_on/7_8-recsys-practice/RecSys_GCF_practice.ipynb)
- [NCF](hands_on/7_8-recsys-practice/RecSys_NCF.ipynb)

개인 업무 프로젝트 Timeseries_project.md 제외. 원본 notebook의 TODO와 제공 코드 기반 변형이며 원본은 수정하지 않았다. 전체 실행 검증 및 실제 시험 배점 확인은 하지 않았다.
