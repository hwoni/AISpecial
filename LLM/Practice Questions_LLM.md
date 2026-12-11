# Practice Questions — LLM

AI Specialist 인증시험 대비 · 2026-12-11

실제 기출이 아닌 실습 기반 예상문제. Chapter 1 제외. 모든 빈칸(____ 및 YOUR CODE HERE)을 완성한다. 각 번호는 소문제이며 같은 번호의 연속 빈칸은 함께 채운다. 총 18문제, 소문제 118개. 문제별 독립 실행을 원칙으로 하며 Q12는 제공 모델, Q2는 실습 유틸리티, Q18은 Q17의 완성 DPO 함수를 제공받는다고 가정한다. 일부 실습을 작은 텐서로 변형했다. 정답은 하단에 접어 두었다. 코드는 실제 환경에서 실행 검증하지 않았다.

공식 범위: 모델 주요 layer 및 Tensor 흐름, 학습 대상 및 과정, 데이터 구성. [인증시험 안내](../README.md) · [Day 1](day-01/README.md) · [Day 2](day-02/README.md) · [실습 원본](llm_hands_on_/)

## LLM 전체 학습 Flow

```mermaid
flowchart TD
    A["Q1 Tokenizer → Dataset → DataLoader"] --> B["Q2 Train / Validation Split"]
    B --> C["Q3 Token + Position Embedding"]
    C --> D["Q4 Causal Attention"]
    D --> E["Q5 Multi-Head Attention"]
    E --> F["Q6 LayerNorm / FFN / Transformer Block"]
    F --> G["Q7 GPT Model / Generation"]
    G --> H["Q8 Next-token Loss / Pretraining"]
    H --> I["Q9 Evaluation / Perplexity"]
    I --> J["Q10 Checkpoint / Inference"]
    J --> K["Pretrained GPT"]
    K --> L["Q11 Classification Data / Accuracy"]
    L --> M["Q12 Classification Fine-tuning"]
    M --> N["Q13 LoRA"]
    K --> O["Q14 Instruction Dataset / Prompt"]
    O --> P["Q15 SFT Collate / Padding"]
    P --> R["SFT Model"]
    R --> S["Q16 Preference Dataset / Response Mask"]
    S --> T["Q17 Log Probabilities / DPO Loss"]
    T --> U["Q18 Policy / Reference Training"]
```

Classification과 Instruction Fine-tuning은 사전학습 모델에서 분기하는 별도의 경로다. LoRA는 classification뿐 아니라 다른 fine-tuning에도 적용할 수 있다. DPO는 일반적으로 SFT 이후 진행한다. Q7의 생성과 Q11의 accuracy는 각각 추론 및 평가에 해당하지만 관련 모델/데이터 실습과 함께 배치했다.

| Stage | 문제 | 학습 범위 |
|---|---|---|
| 1 | Q1–Q3 | 데이터 구성, 임베딩 |
| 2 | Q4–Q7 | Attention, Transformer, GPT |
| 3 | Q8–Q10 | 사전학습, 평가, 저장 및 추론 |
| 4 | Q11–Q13 | Classification, LoRA |
| 5 | Q14–Q15 | Instruction Dataset, SFT |
| 6 | Q16–Q18 | Preference Dataset, DPO |

# Stage 1 — Data Preparation & Embedding

## Q1. Tokenizer / Dataset / DataLoader

**범위:** Chapter 2 | **소문제:** 7개

**요구사항:** 문자열을 GPT-2 토큰으로 변환하고 길이 L, 간격 stride의 next-token 학습 데이터를 구성하시오. 입력과 타깃은 long tensor로 반환한다.

```python
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
tokenizer = tiktoken.get_encoding("gpt2")
text = "Hello world. " * 20
ids = ____  # Q1-1: 인코딩
decoded = ____  # Q1-2: 복원

class NextTokenDataset(Dataset):
    def __init__(self, ids, L, stride):
        self.x, self.y = [], []
        for i in range(0, ____, stride):  # Q1-3: 반복 종료 조건
            a = ____  # Q1-4: 입력 슬라이스
            b = ____  # Q1-5: 정답 슬라이스
            self.x.append(torch.tensor(a, dtype=torch.long))
            self.y.append(torch.tensor(b, dtype=torch.long))
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return ____  # Q1-6

ds = NextTokenDataset(ids, 4, 2)
loader = ____  # Q1-7: batch_size=2, shuffle=True, drop_last=True
x, y = next(iter(loader))
assert x.shape == y.shape == (2, 4)
assert torch.equal(x[:, 1:], y[:, :-1])
```

## Q2. Train / Validation DataLoader

**범위:** Chapter 5 | **소문제:** 5개

**요구사항:** 원문을 먼저 90:10으로 분리한다. 학습은 shuffle/drop_last=True, 검증은 False. 제공된 실습 유틸리티를 사용한다.

```python
from previous_chapters import create_dataloader_v1
text = "A short sentence. " * 500
ratio = 0.9
split = ____ # Q2-1
train_text = ____ # Q2-2
val_text = ____ # Q2-3
train_loader = ____ # Q2-4: batch_size=2, max_length=16, stride=16
val_loader = ____ # Q2-5: 동일 크기, 검증 설정
assert len(train_text)+len(val_text)==len(text)
```

## Q3. Token / Position Embedding

**범위:** Chapter 2, 4 | **소문제:** 6개

**요구사항:** 토큰 ID와 절대 위치 ID를 각각 학습 가능한 벡터로 변환하고 합산한다. 위치 벡터는 배치에 공유한다.

```python
import torch
import torch.nn as nn
B, T, V, D, C = 2, 5, 100, 16, 32
ids = torch.randint(0, V, (B,T))
tok_emb = ____  # Q3-1: 토큰 임베딩 레이어
pos_emb = ____  # Q3-2: 위치 임베딩 레이어
tokens = ____  # Q3-3
positions = ____  # Q3-4: 0부터 T-1까지, ids와 동일 device
position_vectors = ____  # Q3-5
x = ____  # Q3-6: 합산
assert x.shape == (B,T,D)
```

# Stage 2 — Attention & GPT Architecture

## Q4. Causal Self-Attention

**범위:** Chapter 3 | **소문제:** 7개

**요구사항:** 미래 토큰은 참조하지 않도록 마스크를 적용한다. Q/K/V는 서로 독립적인 Linear이며 bias는 사용하지 않는다.

```python
import torch
import torch.nn as nn
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length):
        super().__init__()
        self.W_query = ____  # Q4-1
        self.W_key = ____
        self.W_value = ____
        self.register_buffer("mask", ____ )  # Q4-2: 미래 위치 True
        self.dropout = nn.Dropout(0.0)
    def forward(self, x):
        B,T,_ = x.shape
        q = ____  # Q4-3
        k = ____
        v = ____
        scores = ____  # Q4-4: QK 내적
        scores = ____  # Q4-5: 미래 위치를 -inf 처리
        weights = ____  # Q4-6: scaling, softmax
        weights = self.dropout(weights)
        return ____  # Q4-7: context vector
m = CausalAttention(8,4,16)
assert m(torch.randn(2,5,8)).shape == (2,5,4)
```

## Q5. Multi-Head Attention

**범위:** Chapter 3 | **소문제:** 7개

**요구사항:** 분할형 MHA를 구현한다. 입력 (B,T,D), head 수 H, 각 head 차원 D/H. 마지막에는 head를 결합하고 출력 projection을 적용한다.

```python
import torch
import torch.nn as nn
class MultiHeadAttention(nn.Module):
    def __init__(self,D,H,C):
        super().__init__()
        assert D % H == 0
        self.D,self.H = D,H
        self.head_dim = ____  # Q5-1
        self.q = nn.Linear(D,D)
        self.k = nn.Linear(D,D)
        self.v = nn.Linear(D,D)
        self.out_proj = nn.Linear(D,D)
        self.register_buffer("mask",torch.triu(torch.ones(C,C,dtype=torch.bool),1))
    def forward(self,x):
        B,T,D = x.shape
        def split(z):
            return ____  # Q5-2: (B,H,T,head_dim)
        q,k,v = split(self.q(x)),split(self.k(x)),split(self.v(x))
        scores = ____  # Q5-3
        scores = ____  # Q5-4
        weights = ____  # Q5-5
        context = ____  # Q5-6
        context = ____  # Q5-7: (B,T,D), contiguous 처리
        return self.out_proj(context)
assert MultiHeadAttention(16,4,8)(torch.randn(2,5,16)).shape == (2,5,16)
```

## Q6. Transformer Block

**범위:** Chapter 4 | **소문제:** 7개

**요구사항:** LayerNorm은 마지막 축 기준, 분산은 unbiased=False. FFN은 D→4D→D, GELU 적용. Pre-Norm과 residual을 각각 attention/FFN에 적용한다.

```python
import torch
import torch.nn as nn
class LayerNorm(nn.Module):
    def __init__(self,D):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(D))
        self.shift = nn.Parameter(torch.zeros(D))
        self.eps = 1e-5
    def forward(self,x):
        mean = ____  # Q6-1
        var = ____  # Q6-2
        norm = ____  # Q6-3
        return ____  # Q6-4
class FeedForward(nn.Module):
    def __init__(self,D):
        super().__init__()
        self.layers = nn.Sequential(
            ____,  # Q6-5: 확장
            ____,  # 활성화
            ____   # 축소
        )
    def forward(self,x):
        return self.layers(x)
class TransformerBlock(nn.Module):
    def __init__(self,D,att):
        super().__init__()
        self.att = att
        self.ff = FeedForward(D)
        self.norm1,self.norm2 = LayerNorm(D),LayerNorm(D)
        self.drop = nn.Dropout(0.0)
    def forward(self,x):
        shortcut = x
        # Q6-6: norm1, attention, dropout, residual (여러 줄)
        ### YOUR CODE HERE ###
        shortcut = x
        # Q6-7: norm2, FFN, dropout, residual (여러 줄)
        ### YOUR CODE HERE ###
        return x
assert TransformerBlock(8,nn.Identity())(torch.randn(2,4,8)).shape == (2,4,8)
```

## Q7. GPTModel / Greedy Generation

**범위:** Chapter 4, 5 | **소문제:** 7개

**요구사항:** 제공된 블록 생성 함수로 decoder-only 모델을 구성한다. 생성 시 context 크기 제한과 마지막 토큰 logits를 이용한다.

```python
import torch
import torch.nn as nn
class GPTModel(nn.Module):
    def __init__(self,V,C,D,N,block_factory):
        super().__init__()
        self.tok_emb = nn.Embedding(V,D)
        self.pos_emb = nn.Embedding(C,D)
        self.drop_emb = nn.Dropout(0.0)
        self.trf_blocks = ____  # Q7-1: N개 블록
        self.final_norm = nn.LayerNorm(D)
        self.out_head = ____  # Q7-2: bias 없음
    def forward(self,idx):
        B,T = idx.shape
        x = ____  # Q7-3: 토큰+위치 임베딩
        x = self.drop_emb(x)
        x = ____  # Q7-4: 블록 및 final norm 적용
        return self.out_head(x)
@torch.no_grad()
def generate(model,idx,max_new_tokens,context_size):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = ____  # Q7-5: 최근 context_size 토큰
        logits = model(idx_cond)
        next_id = ____  # Q7-6: 마지막 위치, greedy, (B,1)
        idx = ____  # Q7-7: 토큰 추가
    return idx
# Identity는 shape 확인용 대역이며 실제 Transformer가 아님
m = GPTModel(30,8,16,2,lambda: nn.Identity())
ids = torch.randint(0,30,(2,5))
assert m(ids).shape == (2,5,30)
assert generate(m,ids,3,8).shape == (2,8)
```

# Stage 3 — Pretraining & Evaluation

## Q8. Pretraining / Loss / Training Loop

**범위:** Chapter 5 | **소문제:** 8개

**요구사항:** next-token logits (B,T,V)와 정답 (B,T)로 CE를 계산한다. 평가 시 gradient를 계산하지 않으며 학습 모드로 복귀한다.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
def calc_loss_batch(x,y,model,device):
    x,y = x.to(device),y.to(device)
    logits = model(x)
    return ____  # Q8-1: CE, 배치 및 토큰 축 평탄화
def train_one_epoch(model,loader,optimizer,device):
    ____  # Q8-2: 학습 모드
    for x,y in loader:
        ____  # Q8-3: gradient 초기화
        loss = ____  # Q8-4
        ____  # Q8-5: 역전파
        ____  # Q8-6: 업데이트
def evaluate(model,loader,device):
    model.eval()
    with ____:  # Q8-7
        losses = [calc_loss_batch(x,y,model,device).item() for x,y in loader]
    model.train()
    return sum(losses)/len(losses)
model = nn.Sequential(nn.Embedding(20,8),nn.Linear(8,20))
optimizer = ____  # Q8-8: AdamW, lr=1e-3
loader = [(torch.randint(0,20,(2,4)),torch.randint(0,20,(2,4)))]
train_one_epoch(model,loader,optimizer,"cpu")
assert evaluate(model,loader,"cpu") >= 0
```

## Q9. Evaluation / Average Loss / Perplexity

**범위:** Chapter 5 | **소문제:** 7개

**요구사항:** 고정 크기 배치의 평균 loss를 계산한다. 평가 후 train 모드 복귀. PPL은 개념 복습용 확장.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
def calc_loss_loader(loader,model,num_batches=None):
    if len(loader)==0:
        return float("nan")
    n = ____ # Q9-1: None이면 전체, 아니면 최대 loader 길이
    assert n>0
    total=0.
    for i,(x,y) in enumerate(loader):
        if i>=n: break
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
        total += ____ # Q9-2: scalar
    return ____ # Q9-3
def evaluate(model,loader):
    ____ # Q9-4
    with ____: # Q9-5
        loss=calc_loss_loader(loader,model)
    ____ # Q9-6
    ppl=____ # Q9-7
    return loss,ppl
m=nn.Sequential(nn.Embedding(10,4),nn.Linear(4,10))
loader=[(torch.zeros(2,3,dtype=torch.long),torch.ones(2,3,dtype=torch.long))]
assert evaluate(m,loader)[1]>=1
```

## Q10. Checkpoint / Token Conversion / Inference

**범위:** Chapter 5 | **소문제:** 6개

**요구사항:** state_dict 저장 및 CPU 로드. 단일 문장 배치 차원 추가/제거. gradient 없이 추론.

```python
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import tiktoken
tokenizer=tiktoken.get_encoding("gpt2")
def text_to_ids(text):
    ids=tokenizer.encode(text)
    return ____ # Q10-1: (1,T)
def ids_to_text(ids):
    return ____ # Q10-2
def make_model():
    return nn.Sequential(nn.Embedding(50257,4),nn.Linear(4,50257))
m=make_model()
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/"model.pth"
    ____ # Q10-3: 저장
    restored=make_model()
    ____ # Q10-4: map_location="cpu", weights_only=True
    ____ # Q10-5: 평가 모드
    x=text_to_ids("Hello")
    with ____: # Q10-6
        logits=restored(x)
    assert logits.shape[-1]==50257
    assert ids_to_text(x)=="Hello"
```

# Stage 4 — Classification Fine-tuning & LoRA

## Q11. Classification Data Balance / Accuracy

**범위:** Chapter 6 | **소문제:** 6개

**요구사항:** ham을 spam 개수만큼 undersampling. ham=0, spam=1. 마지막 토큰 logits 기준 정확도.

```python
import pandas as pd
import torch
def balance(df):
    spam=df[df["Label"]=="spam"]
    ham=df[df["Label"]=="ham"]
    sampled=____ # Q11-1: random_state=123, 비복원
    result=____ # Q11-2: 두 그룹 결합
    result["Label"]=____ # Q11-3
    return result
def accuracy(model,loader):
    model.eval()
    correct,total=0,0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x)
            preds=____ # Q11-4
            correct+=____ # Q11-5
            total+=____ # Q11-6
    return correct/total
df=pd.DataFrame({"Label":["ham","ham","ham","spam"],"Text":["a","b","c","d"]})
assert balance(df)["Label"].value_counts().to_dict()=={0:1,1:1}
```

## Q12. Classification Fine-tuning

**범위:** Chapter 6 | **소문제:** 8개

**요구사항:** 스팸 분류용 입력을 고정 길이로 만들고 GPT의 마지막 위치 logits를 사용한다. 기존 파라미터를 동결한 후 출력층, 마지막 블록, final norm만 학습한다. model은 사전학습 GPTModel 객체로 제공된다고 가정한다.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
def prepare_sample(token_ids,label,max_length,pad_token_id=50256):
    ids = ____  # Q12-1: 길이 제한
    ids = ____  # Q12-2: 오른쪽 padding
    return torch.tensor(ids,dtype=torch.long),torch.tensor(label,dtype=torch.long)
def configure(model,emb_dim,num_classes=2):
    for param in model.parameters():
        ____  # Q12-3: 동결
    model.out_head = ____  # Q12-4
    for param in model.trf_blocks[-1].parameters():
        ____  # Q12-5
    for param in model.final_norm.parameters():
        ____  # Q12-6
    return model
def classification_loss(model,x,y):
    logits = ____  # Q12-7: (B,2)
    return F.cross_entropy(logits,y)
def predict(model,x):
    model.eval()
    with torch.no_grad():
        logits = model(x)[:,-1,:]
        return ____  # Q12-8: 클래스 인덱스
assert prepare_sample([1,2],1,4)[0].tolist() == [1,2,50256,50256]
```

## Q13. LoRA Fine-tuning

**범위:** Chapter 6 LoRA | **소문제:** 8개

**요구사항:** A는 (in_dim, rank), B는 (rank,out_dim), 초기 B=0. alpha/rank scaling을 사용하며 원래 Linear는 동결한다. 모든 Linear를 재귀적으로 교체한다.

```python
import math
import torch
import torch.nn as nn
class LoRALayer(nn.Module):
    def __init__(self,in_dim,out_dim,rank,alpha):
        super().__init__()
        self.A = ____  # Q13-1
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B = ____  # Q13-2
        self.rank,self.alpha = rank,alpha
    def forward(self,x):
        return ____  # Q13-3
class LinearWithLoRA(nn.Module):
    def __init__(self,linear,rank,alpha):
        super().__init__()
        self.linear = linear
        for p in linear.parameters():
            ____  # Q13-4
        self.lora = ____  # Q13-5
    def forward(self,x):
        return ____  # Q13-6
def replace_linear_with_lora(model,rank,alpha):
    for name,module in model.named_children():
        if ____:  # Q13-7
            setattr(model,name,LinearWithLoRA(module,rank,alpha))
        else:
            ____  # Q13-8
base = nn.Linear(8,4)
x = torch.randn(2,8)
expected = base(x).detach()
wrapped = LinearWithLoRA(base,2,4)
assert torch.allclose(wrapped(x),expected)
```

# Stage 5 — Instruction Fine-tuning (SFT)

## Q14. Instruction Dataset / Prompt Formatting

**범위:** Chapter 7 SFT | **소문제:** 6개

**요구사항:** instruction, 비어 있지 않은 input, response를 합쳐 전체 텍스트를 토큰화한다.

```python
import tiktoken
from torch.utils.data import Dataset
def format_input(entry):
    instruction="### Instruction:\n"+____ # Q14-1
    input_text=____ # Q14-2: input이 있으면 "\n\n### Input:\n" 추가
    return instruction+input_text
class InstructionDataset(Dataset):
    def __init__(self,data,tokenizer):
        self.encoded_texts=[]
        for entry in data:
            prompt=____ # Q14-3
            response="\n\n### Response:\n"+____ # Q14-4
            full_text=____ # Q14-5
            self.encoded_texts.append(____) # Q14-6
    def __getitem__(self,index):
        return self.encoded_texts[index]
    def __len__(self):
        return len(self.encoded_texts)
tok=tiktoken.get_encoding("gpt2")
ds=InstructionDataset([{"instruction":"Say hi","input":"","output":"Hi"}],tok)
assert tok.decode(ds[0]).endswith("### Response:\nHi")
```

## Q15. SFT / Custom Collate / Padding

**범위:** Chapter 7 SFT | **소문제:** 5개

**요구사항:** EOS와 동일한 pad ID를 사용한다. 첫 EOS 타깃은 유지하고 후속 padding은 -100 처리한다. 입력과 정답은 한 토큰씩 이동한다.

```python
import torch
def collate(batch,pad=50256,ignore=-100):
    n = max(len(row)+1 for row in batch)
    inputs,targets = [],[]
    for row in batch:
        seq = ____  # Q15-1: EOS 추가
        seq = ____  # Q15-2: n까지 padding
        x = torch.tensor(____)  # Q15-3: input
        y = torch.tensor(____)  # Q15-4: target
        indices = (y == pad).nonzero(as_tuple=True)[0]
        if len(indices)>1:
            ____  # Q15-5: 첫 EOS 이후 ignore
        inputs.append(x)
        targets.append(y)
    return torch.stack(inputs),torch.stack(targets)
x,y = collate([[1,2],[3,4,5,6]])
assert y[0].tolist() == [2,50256,-100,-100]
```

# Stage 6 — Direct Preference Optimization (DPO)

## Q16. Preference Dataset / Response Mask

**범위:** Chapter 7 DPO | **소문제:** 5개

**요구사항:** 동일 prompt에 chosen/rejected를 붙여 공통 padding. 변형 문제로 토큰 경계는 이미 제공되며 EOS는 추가하지 않는다. 응답만 mask=True.

```python
import torch
def collate_preferences(batch,pad=50256):
    n=max(len(e["prompt"])+max(len(e["chosen"]),len(e["rejected"])) for e in batch)
    result={"chosen":[],"rejected":[],"chosen_mask":[],"rejected_mask":[]}
    for e in batch:
        prompt=e["prompt"]
        for key in ("chosen","rejected"):
            seq=____ # Q16-1
            pad_count=____ # Q16-2
            padded=____ # Q16-3
            mask=____ # Q16-4: prompt/padding=False, response=True
            result[key].append(torch.tensor(padded,dtype=torch.long))
            result[key+"_mask"].append(torch.tensor(mask,dtype=torch.bool))
    return {k: ____ for k,v in result.items()} # Q16-5
b=collate_preferences([{"prompt":[1,2],"chosen":[3,4],"rejected":[5]}])
assert b["rejected"].tolist()==[[1,2,5,50256]]
assert b["rejected_mask"].tolist()==[[False,False,True,False]]
```

## Q17. DPO / Log Probabilities / Preference Loss

**범위:** Chapter 7 DPO | **소문제:** 5개

**요구사항:** 실습의 평균 응답 로그확률 방식을 사용하고 chosen/rejected의 policy 및 reference 차이로 DPO loss를 계산한다.

```python
import torch
import torch.nn.functional as F
# DPO: mask는 (B,T), True=응답 토큰. 각 행에 선택된 타깃이 1개 이상 존재
def compute_logprobs(logits,labels,mask):
    logits = ____  # Q17-1: 마지막 위치 제거
    labels = labels[:,1:]
    log_probs = F.log_softmax(logits,dim=-1)
    selected = ____  # Q17-2: gather로 실제 토큰 로그확률, (B,T-1)
    mask = mask[:,1:].to(selected.dtype)
    return (selected*mask).sum(-1)/mask.sum(-1)
def compute_dpo_loss(pc,pr,rc,rr,beta):
    policy_ratio = ____  # Q17-3
    reference_ratio = ____  # Q17-4
    return ____  # Q17-5: 평균 DPO loss
assert torch.allclose(compute_dpo_loss(*[torch.zeros(2)]*4,0.1),torch.tensor(0.6931472))
```

## Q18. DPO Policy / Reference Training

**범위:** Chapter 7 DPO | **소문제:** 8개

**요구사항:** 동일 초기 가중치, reference 동결 및 no_grad. compute_logprobs와 compute_dpo_loss는 Q17 완성 함수가 제공된다고 가정한다.

```python
import torch
import torch.nn as nn
def setup(policy,reference):
    ____ # Q18-1: policy 가중치를 reference로 복사
    reference.eval()
    for p in reference.parameters():
        ____ # Q18-2
    return ____ # Q18-3: policy AdamW lr=5e-6
def loss_batch(batch,policy,reference,beta):
    c,r=batch["chosen"],batch["rejected"]
    cm,rm=batch["chosen_mask"],batch["rejected_mask"]
    pc=____ # Q18-4
    pr=____ # Q18-5
    with ____: # Q18-6
        rc=compute_logprobs(reference(c),c,cm)
        rr=compute_logprobs(reference(r),r,rm)
    return ____ # Q18-7
def train_step(batch,policy,reference,optimizer,beta=0.1):
    policy.train()
    optimizer.zero_grad()
    loss=loss_batch(batch,policy,reference,beta)
    # Q18-8: backward 및 update
    ### YOUR CODE HERE ###
    return loss.item()
policy=nn.Sequential(nn.Embedding(10,4),nn.Linear(4,10))
reference=nn.Sequential(nn.Embedding(10,4),nn.Linear(4,10))
optimizer=setup(policy,reference)
assert all(not p.requires_grad for p in reference.parameters())
```

## Answer Key

동등한 동작을 하는 다른 구현도 정답으로 인정한다. 여러 줄 답안의 세미콜론은 줄바꿈으로 바꿔도 된다.

<details>
<summary>Q1. Tokenizer / Dataset / DataLoader 정답</summary>

Q1-1.

```python
tokenizer.encode(text)
```

Q1-2.

```python
tokenizer.decode(ids)
```

Q1-3.

```python
len(ids) - L
```

Q1-4.

```python
ids[i:i+L]
```

Q1-5.

```python
ids[i+1:i+L+1]
```

Q1-6.

```python
self.x[i], self.y[i]
```

Q1-7.

```python
DataLoader(ds, batch_size=2, shuffle=True, drop_last=True)
```

</details>

<details>
<summary>Q2. Train / Validation DataLoader 정답</summary>

Q2-1.

```python
int(len(text)*ratio)
```

Q2-2.

```python
text[:split]
```

Q2-3.

```python
text[split:]
```

Q2-4.

```python
create_dataloader_v1(train_text,batch_size=2,max_length=16,stride=16,shuffle=True,drop_last=True)
```

Q2-5.

```python
create_dataloader_v1(val_text,batch_size=2,max_length=16,stride=16,shuffle=False,drop_last=False)
```

</details>

<details>
<summary>Q3. Token / Position Embedding 정답</summary>

Q3-1.

```python
nn.Embedding(V, D)
```

Q3-2.

```python
nn.Embedding(C, D)
```

Q3-3.

```python
tok_emb(ids)
```

Q3-4.

```python
torch.arange(T, device=ids.device)
```

Q3-5.

```python
pos_emb(positions)
```

Q3-6.

```python
tokens + position_vectors
```

</details>

<details>
<summary>Q4. Causal Self-Attention 정답</summary>

Q4-1.

```python
nn.Linear(d_in,d_out,bias=False) (세 레이어 각각)
```

Q4-2.

```python
torch.triu(torch.ones(context_length,context_length,dtype=torch.bool), diagonal=1)
```

Q4-3.

```python
self.W_query(x); self.W_key(x); self.W_value(x)
```

Q4-4.

```python
q @ k.transpose(-2,-1)
```

Q4-5.

```python
scores.masked_fill(self.mask[:T,:T], -torch.inf)
```

Q4-6.

```python
torch.softmax(scores / k.shape[-1]**0.5, dim=-1)
```

Q4-7.

```python
weights @ v
```

</details>

<details>
<summary>Q5. Multi-Head Attention 정답</summary>

Q5-1.

```python
D // H
```

Q5-2.

```python
z.view(B,T,self.H,self.head_dim).transpose(1,2)
```

Q5-3.

```python
q @ k.transpose(-2,-1)
```

Q5-4.

```python
scores.masked_fill(self.mask[:T,:T], -torch.inf)
```

Q5-5.

```python
torch.softmax(scores / self.head_dim**0.5, dim=-1)
```

Q5-6.

```python
weights @ v
```

Q5-7.

```python
context.transpose(1,2).contiguous().view(B,T,D)
```

</details>

<details>
<summary>Q6. Transformer Block 정답</summary>

Q6-1.

```python
x.mean(dim=-1,keepdim=True)
```

Q6-2.

```python
x.var(dim=-1,keepdim=True,unbiased=False)
```

Q6-3.

```python
(x-mean)/torch.sqrt(var+self.eps)
```

Q6-4.

```python
self.scale*norm+self.shift
```

Q6-5.

```python
nn.Linear(D,4*D), nn.GELU(), nn.Linear(4*D,D)
```

Q6-6.

```python
x = self.norm1(x); x = self.att(x); x = self.drop(x); x = x + shortcut
```

Q6-7.

```python
x = self.norm2(x); x = self.ff(x); x = self.drop(x); x = x + shortcut
```

</details>

<details>
<summary>Q7. GPTModel / Greedy Generation 정답</summary>

Q7-1.

```python
nn.Sequential(*(block_factory() for _ in range(N)))
```

Q7-2.

```python
nn.Linear(D,V,bias=False)
```

Q7-3.

```python
self.tok_emb(idx)+self.pos_emb(torch.arange(T,device=idx.device))
```

Q7-4.

```python
self.final_norm(self.trf_blocks(x))
```

Q7-5.

```python
idx[:, -context_size:]
```

Q7-6.

```python
torch.argmax(logits[:,-1,:],dim=-1,keepdim=True)
```

Q7-7.

```python
torch.cat((idx,next_id),dim=1)
```

</details>

<details>
<summary>Q8. Pretraining / Loss / Training Loop 정답</summary>

Q8-1.

```python
F.cross_entropy(logits.flatten(0,1),y.flatten())
```

Q8-2.

```python
model.train()
```

Q8-3.

```python
optimizer.zero_grad()
```

Q8-4.

```python
calc_loss_batch(x,y,model,device)
```

Q8-5.

```python
loss.backward()
```

Q8-6.

```python
optimizer.step()
```

Q8-7.

```python
torch.no_grad()
```

Q8-8.

```python
torch.optim.AdamW(model.parameters(),lr=1e-3)
```

</details>

<details>
<summary>Q9. Evaluation / Average Loss / Perplexity 정답</summary>

Q9-1.

```python
len(loader) if num_batches is None else min(num_batches,len(loader))
```

Q9-2.

```python
loss.item()
```

Q9-3.

```python
total/n
```

Q9-4.

```python
model.eval()
```

Q9-5.

```python
torch.no_grad()
```

Q9-6.

```python
model.train()
```

Q9-7.

```python
math.exp(loss)
```

</details>

<details>
<summary>Q10. Checkpoint / Token Conversion / Inference 정답</summary>

Q10-1.

```python
torch.tensor(ids).unsqueeze(0)
```

Q10-2.

```python
tokenizer.decode(ids.squeeze(0).tolist())
```

Q10-3.

```python
torch.save(m.state_dict(),path)
```

Q10-4.

```python
restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
```

Q10-5.

```python
restored.eval()
```

Q10-6.

```python
torch.no_grad()
```

</details>

<details>
<summary>Q11. Classification Data Balance / Accuracy 정답</summary>

Q11-1.

```python
ham.sample(n=len(spam),random_state=123,replace=False)
```

Q11-2.

```python
pd.concat([sampled,spam],ignore_index=True)
```

Q11-3.

```python
result['Label'].map({'ham':0,'spam':1})
```

Q11-4.

```python
logits[:,-1,:].argmax(dim=-1)
```

Q11-5.

```python
(preds==y).sum().item()
```

Q11-6.

```python
y.numel()
```

</details>

<details>
<summary>Q12. Classification Fine-tuning 정답</summary>

Q12-1.

```python
token_ids[:max_length]
```

Q12-2.

```python
ids+[pad_token_id]*(max_length-len(ids))
```

Q12-3.

```python
param.requires_grad=False
```

Q12-4.

```python
nn.Linear(emb_dim,num_classes)
```

Q12-5.

```python
param.requires_grad=True
```

Q12-6.

```python
param.requires_grad=True
```

Q12-7.

```python
model(x)[:,-1,:]
```

Q12-8.

```python
logits.argmax(dim=-1)
```

</details>

<details>
<summary>Q13. LoRA Fine-tuning 정답</summary>

Q13-1.

```python
nn.Parameter(torch.empty(in_dim,rank))
```

Q13-2.

```python
nn.Parameter(torch.zeros(rank,out_dim))
```

Q13-3.

```python
(self.alpha/self.rank)*(x @ self.A @ self.B)
```

Q13-4.

```python
p.requires_grad=False
```

Q13-5.

```python
LoRALayer(linear.in_features,linear.out_features,rank,alpha)
```

Q13-6.

```python
self.linear(x)+self.lora(x)
```

Q13-7.

```python
isinstance(module,nn.Linear)
```

Q13-8.

```python
replace_linear_with_lora(module,rank,alpha)
```

</details>

<details>
<summary>Q14. Instruction Dataset / Prompt Formatting 정답</summary>

Q14-1.

```python
entry['instruction']
```

Q14-2.

```python
'\n\n### Input:\n'+entry['input'] if entry['input'] else ''
```

Q14-3.

```python
format_input(entry)
```

Q14-4.

```python
entry['output']
```

Q14-5.

```python
prompt+response
```

Q14-6.

```python
tokenizer.encode(full_text)
```

</details>

<details>
<summary>Q15. SFT / Custom Collate / Padding 정답</summary>

Q15-1.

```python
list(row)+[pad]
```

Q15-2.

```python
seq+[pad]*(n-len(seq))
```

Q15-3.

```python
seq[:-1]
```

Q15-4.

```python
seq[1:]
```

Q15-5.

```python
y[indices[1:]]=ignore
```

</details>

<details>
<summary>Q16. Preference Dataset / Response Mask 정답</summary>

Q16-1.

```python
prompt+e[key]
```

Q16-2.

```python
n-len(seq)
```

Q16-3.

```python
seq+[pad]*pad_count
```

Q16-4.

```python
[False]*len(prompt)+[True]*len(e[key])+[False]*pad_count
```

Q16-5.

```python
torch.stack(v)
```

</details>

<details>
<summary>Q17. DPO / Log Probabilities / Preference Loss 정답</summary>

Q17-1.

```python
logits[:,:-1,:]
```

Q17-2.

```python
torch.gather(log_probs,dim=-1,index=labels.unsqueeze(-1)).squeeze(-1)
```

Q17-3.

```python
pc-pr
```

Q17-4.

```python
rc-rr
```

Q17-5.

```python
-F.logsigmoid(beta*(policy_ratio-reference_ratio)).mean()
```

</details>

<details>
<summary>Q18. DPO Policy / Reference Training 정답</summary>

Q18-1.

```python
reference.load_state_dict(policy.state_dict())
```

Q18-2.

```python
p.requires_grad=False
```

Q18-3.

```python
torch.optim.AdamW(policy.parameters(),lr=5e-6)
```

Q18-4.

```python
compute_logprobs(policy(c),c,cm)
```

Q18-5.

```python
compute_logprobs(policy(r),r,rm)
```

Q18-6.

```python
torch.no_grad()
```

Q18-7.

```python
compute_dpo_loss(pc,pr,rc,rr,beta)
```

Q18-8.

```python
loss.backward(); optimizer.step()
```

</details>

## 복습 순서 (예상 우선순위, 공식 배점 아님)

- 1회차: Q1부터 Q18까지 흐름대로 풀기.
- 2회차 핵심: Q1, Q4, Q5, Q6, Q8, Q12, Q13, Q15, Q17.
- 3회차: 오답 및 기억이 불확실한 빈칸만 반복.
