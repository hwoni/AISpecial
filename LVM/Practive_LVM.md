# Practice Questions — LVM

AI Specialist 인증시험 대비 · 2026-12-11

총 21개 대문제, 156개 소문제. 실제 기출이 아닌 실습 기반 예상문제. LVM 실제 시험 2문제 예상은 개인 추정이며 공식 출제 수가 아니다. 모델 구조, Tensor 흐름, 데이터 구성, 학습 및 평가 중심. Imports와 Skeleton 제공, ____ 또는 YOUR CODE HERE를 채운다. 문제별 독립 실행 원칙이며 외부 모델/블록/유틸리티가 필요한 문제는 요구사항에 명시한다. 작은 Tensor와 assert로 변형했으며 Jupyter 실행 검증은 하지 않았다.

## 근거 및 시험 범위

- [인증시험 안내](../README.md)
- [Day 1 이론](day-01/README.md) / [ResNet 시험 정리](day-01/PRACTICE_EXAM.md)
- [Day 2 이론](day-02/README.md) / [Applications](day-02/Applications.md)
- [ResNet18](Workspace/01_ResNet18_CIFAR10.ipynb) / [ViT](Workspace/02_ViT_CIFAR10.ipynb) / [DETR](Workspace/03_DETR.ipynb) / [U-Net](Workspace/04_Unet.ipynb)

ResNet 9~12(Grad-CAM, RF 추가 실습, t-SNE, ONNX/Netron) 제외. DETR 1~10까지만 포함(11~15 제외). DeiT/Swin/CLIP/DINO/Tracking/SegFormer/SAM은 별도 구현 문제로 확대하지 않음. Q21만 이론 Metric 기반 변형 문제로 별도 표시. U-Net은 원 논문 valid convolution과 달리 실제 실습 padding=1, Up에서 F.pad 사용.

## 전체 학습 Flow

```mermaid
flowchart TD
    A["Input Image"] --> B["Q1–Q2 Dataset / Transform / Denorm"]
    B --> C["CNN Classification"]
    B --> D["ViT Classification"]
    A --> E["DETR Detection"]
    A --> F["U-Net Segmentation"]
    C --> C1["Q3 ResNet18 CIFAR-10"]
    C1 --> C2["Q4–Q5 Train / Eval"]
    C2 --> C3["Q6–Q7 Activation / Kernel"]
    D --> D1["Q8 Patch Embedding"]
    D1 --> D2["Q9 Attention"]
    D2 --> D3["Q10 PreNorm / FFN / Transformer"]
    D3 --> D4["Q11 CLS / ViT Forward"]
    D4 --> D5["Q12 NLL / Attention Map"]
    E --> E1["Q13 Preprocess / Box Conversion"]
    E1 --> E2["Q14 Inference / Filtering"]
    E2 --> E3["Q15 Hook / Decoder Attention"]
    F --> F1["Q16 Synthetic Image / Mask"]
    F1 --> F2["Q17 DoubleConv / Down / OutConv"]
    F2 --> F3["Q18 Up / Skip Concat"]
    F3 --> F4["Q19 Full UNet Forward"]
    F4 --> F5["Q20 BCE / Binary Prediction"]
    E2 -.-> G["Q21 Metric 보충"]
    F5 -.-> G
```

분류, 검출, 분할은 독립된 Task이며 DETR/U-Net이 분류 모델의 학습을 선행 조건으로 요구하지 않는다.

| Stage | 문제 | 내용 |
|---|---|---|
| 1 | Q1–Q7 | CNN classification / 공통 데이터, 학습, 평가, 시각화 |
| 2 | Q8–Q12 | ViT classification |
| 3 | Q13–Q15 | DETR detection |
| 4 | Q16–Q20 | U-Net segmentation |
| 5 | Q21 | 평가 Metric 보충 |

# Stage 1 — CNN Classification

## Q1. CIFAR-10 Transform / Dataset / DataLoader

**출처:** ResNet 1 / ViT dataset | **우선순위:** 최상 | **소문제:** 8개

**요구사항:** 학습은 32×32 random crop(padding=4), horizontal flip, tensor, normalize. 테스트에는 랜덤 증강을 사용하지 않는다. 다운로드 없이 이미 준비된 data_root를 사용한다.

```python
import torchvision
from torchvision import transforms as T
from torch.utils.data import DataLoader
mean=(0.4914,0.4822,0.4465)
std=(0.2470,0.2435,0.2616)
def build_loaders(data_root):
    train_tfms=T.Compose([
        ____, # Q1-1: random crop
        ____, # Q1-2: flip
        ____, # Q1-3: tensor
        ____  # Q1-4: normalize
    ])
    test_tfms=T.Compose([T.ToTensor(),T.Normalize(mean,std)])
    train_set=____ # Q1-5: CIFAR10 학습 데이터, download=False
    test_set=____ # Q1-6: CIFAR10 테스트 데이터, download=False
    train_loader=____ # Q1-7: batch_size=64, shuffle
    test_loader=____ # Q1-8: batch_size=64, 순서 유지
    return train_loader,test_loader
```

## Q2. Denormalization / Image Grid

**출처:** ResNet 1 / ViT dataset | **우선순위:** 상 | **소문제:** 6개

**요구사항:** BCHW 정규화 입력을 역정규화하고 0~1로 제한하여 CHW grid를 HWC로 변경한다.

```python
import torch
from torchvision.utils import make_grid
mean=(0.4914,0.4822,0.4465)
std=(0.2470,0.2435,0.2616)
def denorm(x):
    m=____ # Q2-1: (1,3,1,1), x와 동일 device/dtype
    s=____ # Q2-2
    return ____ # Q2-3: 역정규화
images=torch.randn(8,3,32,32)
images_dn=____ # Q2-4: 역정규화 및 clamp
grid=____ # Q2-5: 한 행 4장
hwc=____ # Q2-6: HWC
assert hwc.shape[-1]==3
```

## Q3. ResNet18 CIFAR-10 Model Adaptation

**출처:** ResNet 2 | **우선순위:** 최상 | **소문제:** 9개

**요구사항:** 사전학습 없이 ResNet18을 생성한다. conv1은 3→64, 3×3, stride=1, padding=1, bias=False. maxpool bypass, FC 10클래스.

```python
import torch
import torch.nn as nn
from torchvision import models
def build_model(num_classes=10):
    model=____ # Q3-1
    model.conv1=____ # Q3-2
    model.maxpool=____ # Q3-3
    model.fc=____ # Q3-4: 기존 입력 특징 수 사용
    return model
model=build_model()
params=____ # Q3-5: 전체 파라미터 개수
x=torch.randn(2,3,32,32)
model.eval()
with torch.no_grad():
    x1=model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))
    x2=model.layer2(x1)
    x3=model.layer3(x2)
    x4=model.layer4(x3)
    assert model(x).shape==(2,10)
assert x1.shape==____ # Q3-6
assert x2.shape==____ # Q3-7
assert x3.shape==____ # Q3-8
assert x4.shape==____ # Q3-9
```

## Q4. Classification Training / AMP

**출처:** ResNet 3,4 | **우선순위:** 최상 | **소문제:** 10개

**요구사항:** CE는 raw logits 사용. CPU에서도 실행 가능한 AMP disabled 설정으로 학습 순서를 구현한다. 샘플 수 가중 평균 loss/accuracy.

```python
import torch
import torch.nn as nn
def train_one_epoch(model,loader,optimizer,criterion,device,scaler):
    ____ # Q4-1: 학습 모드
    total_loss=correct=n=0
    for images,labels in loader:
        images,labels=images.to(device),labels.to(device)
        ____ # Q4-2: gradient 초기화(set_to_none=True)
        with torch.amp.autocast(device_type=device.type,enabled=device.type=="cuda"):
            logits=____ # Q4-3
            loss=____ # Q4-4
        ____ # Q4-5: scaler로 backward
        ____ # Q4-6: scaler로 optimizer step
        ____ # Q4-7: scaler update
        bs=labels.size(0)
        total_loss+=loss.item()*bs
        correct+=____ # Q4-8
        n+=bs
    return total_loss/n,correct/n
device=torch.device("cpu")
model=nn.Linear(4,10)
optimizer=____ # Q4-9: SGD lr=.01 momentum=.9
criterion=____ # Q4-10
scaler=torch.amp.GradScaler("cuda",enabled=False)
train_one_epoch(model,[(torch.randn(2,4),torch.tensor([1,2]))],optimizer,criterion,device,scaler)
```

## Q5. Classification Evaluation / Inference / Confusion Matrix

**출처:** ResNet 3,5,6 | **우선순위:** 상 | **소문제:** 8개

**요구사항:** 평가에서 gradient 기록을 하지 않고 accuracy 및 샘플 가중 loss를 계산한다. confusion matrix 행=GT, 열=Pred.

```python
import torch
import torch.nn.functional as F
def evaluate(model,loader):
    ____ # Q5-1
    total=correct=n=0
    with ____: # Q5-2
        for x,y in loader:
            logits=model(x)
            total+=____ # Q5-3: CE sum
            correct+=____ # Q5-4
            n+=y.numel()
    return total/n,correct/n
def predict(logits):
    probs=____ # Q5-5
    conf,pred=____ # Q5-6
    return conf,pred
def confusion(pred,gt,K):
    cm=torch.zeros(K,K,dtype=torch.long)
    for t,p in zip(gt,pred):
        ____ # Q5-7: 해당 위치 증가
    per_class=____ # Q5-8: GT 없는 클래스는 0 처리
    return cm,per_class
cm,acc=confusion(torch.tensor([0,1,1]),torch.tensor([0,0,1]),2)
assert cm.tolist()==[[1,1],[0,1]]
```

## Q6. Activation Map / Forward Hook

**출처:** ResNet 7 | **우선순위:** 최상 | **소문제:** 6개

**요구사항:** 선택된 Conv의 forward 출력만 CPU에 저장한다. 등록→실행→제거, 첫 이미지 CHW 반환.

```python
import torch
import torch.nn as nn
def capture_activation(model,layer_name,x):
    layer=dict(model.named_modules())[layer_name]
    activ={}
    def hook(m,i,o):
        activ["feat"]=____ # Q6-1: output, detach, CPU
    h=____ # Q6-2: hook 등록
    model.eval()
    with ____: # Q6-3
        ____ # Q6-4: forward 실행
    ____ # Q6-5: hook 제거
    return ____ # Q6-6: 첫 이미지
m=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU())
assert capture_activation(m,"0",torch.randn(2,3,16,16)).shape==(8,16,16)
```

## Q7. Conv Kernel Weight Extraction

**출처:** ResNet 8 | **우선순위:** 최상 | **소문제:** 5개

**요구사항:** Forward 없이 일반 Conv2d kernel을 추출한다. OIHW에서 앞 K개 필터를 선택하고 각 필터를 시각화용 0~1로 변환한다(정규화는 변형 복습).

```python
import torch
import torch.nn as nn
def get_kernels(layer,max_kernels):
    assert isinstance(layer,nn.Conv2d)
    w=____ # Q7-1: weight 추출
    O,I,kH,kW=____ # Q7-2
    K=____ # Q7-3
    selected=____ # Q7-4
    lo=selected.amin(dim=(1,2,3),keepdim=True)
    hi=selected.amax(dim=(1,2,3),keepdim=True)
    return ____ # Q7-5: min-max normalization, eps=1e-8
layer=nn.Conv2d(3,64,3,bias=False)
assert get_kernels(layer,16).shape==(16,3,3,3)
```

# Stage 2 — ViT Classification

## Q8. ViT Patch Embedding

**출처:** ViT model | **우선순위:** 최상 | **소문제:** 5개

**요구사항:** 32×32 RGB 이미지를 8×8 patch로 분할하고 Flatten→Linear로 D=64로 투영한다. 실습 einops 순서 p1 p2 c 유지.

```python
import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
H=W=32
P=8
C,D=3,64
N=____ # Q8-1: patch 개수
patch_dim=____ # Q8-2
to_patch_embedding=nn.Sequential(
    Rearrange(____,p1=P,p2=P), # Q8-3: einops pattern
    ____ # Q8-4: projection
)
x=to_patch_embedding(torch.randn(2,C,H,W))
assert x.shape==____ # Q8-5
```

## Q9. ViT Attention.forward

**출처:** ViT Attention | **우선순위:** 최상 | **소문제:** 10개

**요구사항:** QKV는 하나의 Linear로 생성 후 chunk. head dimension은 D/H로 강제하지 않고 dim_head 사용. 미래 마스크는 적용하지 않는다.

```python
import torch
import torch.nn as nn
from torch import einsum
from einops import rearrange
class Attention(nn.Module):
    def __init__(self,dim,heads=4,dim_head=16):
        super().__init__()
        inner_dim=____ # Q9-1
        self.heads=heads
        self.scale=____ # Q9-2
        self.to_qkv=____ # Q9-3: bias=False
        self.attend=nn.Softmax(dim=-1)
        self.to_out=nn.Linear(inner_dim,dim)
        self.last_attn=None
    def forward(self,x):
        h=self.heads
        qkv=____ # Q9-4: 세 부분 분리
        q,k,v=map(lambda t: rearrange(t,____,h=h),qkv) # Q9-5
        dots=____ # Q9-6: einsum + scale
        attn=____ # Q9-7
        self.last_attn=____ # Q9-8
        out=____ # Q9-9: 가중합 einsum
        out=____ # Q9-10: head 합치기
        return self.to_out(out)
m=Attention(32,4,16)
assert m(torch.randn(2,17,32)).shape==(2,17,32)
assert m.last_attn.shape==(2,4,17,17)
```

## Q10. ViT PreNorm / FeedForward / Transformer

**출처:** ViT Transformer | **우선순위:** 최상 | **소문제:** 6개

**요구사항:** PreNorm 이후 attention/FFN 각각 residual add. 원본 실습 FFN은 GELU가 아니라 ReLU.

```python
import torch
import torch.nn as nn
class PreNorm(nn.Module):
    def __init__(self,dim,fn):
        super().__init__()
        self.norm=nn.LayerNorm(dim)
        self.fn=fn
    def forward(self,x,**kwargs):
        return ____ # Q10-1
class FeedForward(nn.Module):
    def __init__(self,dim,hidden_dim,dropout=0.):
        super().__init__()
        self.net=nn.Sequential(
            ____, # Q10-2: 확장
            ____, # Q10-3: 활성화
            nn.Dropout(dropout),
            ____, # Q10-4: 축소
            nn.Dropout(dropout)
        )
    def forward(self,x): return self.net(x)
class Transformer(nn.Module):
    def __init__(self,dim,depth,attention_factory):
        super().__init__()
        self.layers=nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim,attention_factory()),
                PreNorm(dim,FeedForward(dim,dim*2))
            ]))
    def forward(self,x):
        for attn,ff in self.layers:
            x=____ # Q10-5
            x=____ # Q10-6
        return x
# Identity는 shape 확인용 attention 대역
assert Transformer(32,2,lambda:nn.Identity())(torch.randn(2,17,32)).shape==(2,17,32)
```

## Q11. ViT.forward / CLS / Classification Head

**출처:** ViT model | **우선순위:** 최상 | **소문제:** 9개

**요구사항:** patch_embedding 및 encoder는 제공된 모듈. CLS를 배치 크기만큼 반복해 맨 앞에 추가하고 위치 임베딩 후 encoder, CLS 또는 mean pooling, 분류 head.

```python
import torch
import torch.nn as nn
from einops import repeat
class ViT(nn.Module):
    def __init__(self,patch_embedding,encoder,N,D,K,pool="cls"):
        super().__init__()
        self.to_patch_embedding=patch_embedding
        self.transformer=encoder
        self.cls_token=____ # Q11-1: trainable
        self.pos_embedding=____ # Q11-2: trainable, N+1
        self.dropout=nn.Dropout(0.)
        self.pool=pool
        self.mlp_head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,K))
    def forward(self,img):
        x=____ # Q11-3
        b,n,_=x.shape
        cls_tokens=____ # Q11-4: repeat
        x=____ # Q11-5: concat
        x=____ # Q11-6: 위치 임베딩
        x=self.dropout(x)
        x=____ # Q11-7: encoder
        x=____ # Q11-8: CLS 또는 mean
        return ____ # Q11-9
# 입력 토큰을 이미 제공한 shape 테스트 (실제 patch/encoder 아님)
m=ViT(nn.Identity(),nn.Identity(),16,32,10)
assert m(torch.randn(2,16,32)).shape==(2,10)
```

## Q12. ViT Train / NLL Loss / Attention Map

**출처:** ViT train/evaluation/visualization | **우선순위:** 상 | **소문제:** 8개

**요구사항:** 원본 ViT의 log_softmax + NLL 방식으로 학습한다. 별도 attention 텐서에서 CLS→patch 가중치를 2D로 변환한다.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
def train_step(model,x,y,optimizer):
    model.train()
    ____ # Q12-1
    output=____ # Q12-2: log probabilities
    loss=____ # Q12-3
    ____ # Q12-4
    ____ # Q12-5
    return loss.item()
def cls_attention_map(attn,gh,gw,head_idx=None):
    # (B,heads,N+1,N+1), 첫 이미지
    weights=____ # Q12-6: CLS query, patch keys만
    weights=____ # Q12-7: head 평균 또는 특정 head
    return ____ # Q12-8: gh,gw
m=nn.Linear(4,10)
train_step(m,torch.randn(2,4),torch.tensor([1,2]),torch.optim.SGD(m.parameters(),lr=.01))
assert cls_attention_map(torch.randn(1,4,17,17),4,4).shape==(4,4)
```

# Stage 3 — DETR Detection

## Q13. DETR Input / Bounding Box Conversion

**출처:** DETR 2,4,6 | **우선순위:** 최상 | **소문제:** 7개

**요구사항:** 짧은 변 800, ImageNet normalize. 정규화 cxcywh→xyxy→픽셀 좌표. PIL size=(W,H). 모델 로드는 함수로만 제공(네트워크 실행 불필요).

```python
import torch
from torchvision import transforms as T
transform=T.Compose([
    ____, # Q13-1
    T.ToTensor(),
    ____ # Q13-2
])
def load_model():
    model=____ # Q13-3: 공식 DETR ResNet50 pretrained hub
    model.eval()
    return model
def box_cxcywh_to_xyxy(x):
    cx,cy,w,h=____ # Q13-4: 4개 성분 분리
    return ____ # Q13-5: xyxy (N,4)
def rescale_bboxes(boxes,size):
    W,H=size
    xyxy=____ # Q13-6
    return ____ # Q13-7: pixel scale, 동일 device/dtype
assert torch.allclose(rescale_bboxes(torch.tensor([[.5,.5,.2,.4]]),(100,200)),torch.tensor([[40.,60.,60.,140.]]))
```

## Q14. DETR Inference / Confidence Filtering

**출처:** DETR 7,8 | **우선순위:** 최상 | **소문제:** 8개

**요구사항:** 제공된 model/transform 및 rescale_bboxes 함수로 단일 이미지 추론. 전체 클래스 softmax 후 no-object 제거, confidence>.9, 동일 mask로 box 선택.

```python
import torch
@torch.no_grad()
def infer(model,im,transform,rescale_bboxes):
    model.eval()
    img=____ # Q14-1: 전처리 후 batch 축
    outputs=____ # Q14-2
    probas=____ # Q14-3: no-object 제외, (Q,C)
    keep=____ # Q14-4
    boxes=____ # Q14-5: keep 선택 및 원본 이미지 좌표
    labels=____ # Q14-6: 선택된 class id
    return probas,keep,boxes,labels
# 별도 작은 텐서 테스트: 전체 softmax 후 마지막 클래스 제외
outputs={"pred_logits":torch.tensor([[[8.,0.,-2.],[0.,0.,8.]]]),
         "pred_boxes":torch.rand(1,2,4)}
probas=____ # Q14-7
keep=____ # Q14-8
assert keep.tolist()==[True,False]
```

## Q15. DETR Forward Hooks / Decoder Cross-Attention

**출처:** DETR 9,10 | **우선순위:** 최상 | **소문제:** 7개

**요구사항:** 공식 DETR model과 전처리 img가 제공된다. backbone[-2], 마지막 encoder self-attention, 마지막 decoder cross-attention을 관찰한다. attention weight는 output[1].

```python
import torch
def capture(model,img):
    conv_features,enc_attn_weights,dec_attn_weights=[],[],[]
    hooks=[
        ____ , # Q15-1: backbone hook, output 저장
        ____ , # Q15-2: encoder hook, weight 저장
        ____   # Q15-3: decoder hook, weight 저장
    ]
    model.eval()
    try:
        with torch.no_grad():
            ____ # Q15-4: forward
    finally:
        for hook in hooks:
            ____ # Q15-5
    return conv_features[0],enc_attn_weights[0],dec_attn_weights[0]
def decoder_map(conv_features,dec_attn_weights,query_id):
    h,w=____ # Q15-6: NestedTensor dict key '0'
    return ____ # Q15-7: 첫 이미지, 선택 query를 H,W로 복원
# 실습의 head-averaged attention 형태 (1,Q,HW) 가정
```

# Stage 4 — U-Net Segmentation

## Q16. U-Net Synthetic Dataset / Binary Mask

**출처:** U-Net 2 | **우선순위:** 상 | **소문제:** 6개

**요구사항:** 원 중심과 반지름으로 binary mask를 만들고 노이즈 이미지 생성. 입력/타깃 float32 (1,H,W). 원본 구현을 작은 이미지로 변형.

```python
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
class CircleDataset(Dataset):
    def __init__(self,length=8,size=32):
        self.length,self.size=length,size
    def __len__(self): return self.length
    def __getitem__(self,idx):
        S=self.size
        cx=cy=S//2
        r=S//4
        y,x=np.ogrid[:S,:S]
        dist=____ # Q16-1: 중심 거리
        mask=np.zeros((S,S),dtype=np.float32)
        ____ # Q16-2: 원 내부 1
        img=mask+.2*np.random.randn(S,S).astype(np.float32)
        img=____ # Q16-3: [0,1] 제한
        img=____ # Q16-4: 채널 추가 및 Tensor
        mask=____ # Q16-5
        return img,mask
loader=____ # Q16-6: batch_size=2, shuffle=True
x,y=next(iter(loader))
assert x.shape==y.shape==(2,1,32,32)
```

## Q17. U-Net DoubleConv / Down / OutConv

**출처:** U-Net 3 | **우선순위:** 최상 | **소문제:** 5개

**요구사항:** 실습은 padding=1이라 H/W 유지. Conv→ReLU 두 번, Down은 MaxPool 후 DoubleConv, 출력은 1×1 Conv.

```python
import torch
import torch.nn as nn
class DoubleConv(nn.Module):
    def __init__(self,Cin,Cout,mid=None):
        super().__init__()
        mid=Cout if mid is None else mid
        self.net=nn.Sequential(
            ____, # Q17-1: 3x3, padding=1, bias=False
            nn.ReLU(inplace=True),
            ____, # Q17-2
            nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)
class Down(nn.Module):
    def __init__(self,Cin,Cout):
        super().__init__()
        self.pool=____ # Q17-3
        self.conv=DoubleConv(Cin,Cout)
    def forward(self,x):
        return ____ # Q17-4
class OutConv(nn.Module):
    def __init__(self,Cin,K):
        super().__init__()
        self.conv=____ # Q17-5
    def forward(self,x): return self.conv(x)
x=Down(1,8)(torch.randn(2,1,32,32))
assert x.shape==(2,8,16,16)
assert OutConv(8,1)(x).shape==(2,1,16,16)
```

## Q18. U-Net Up / Padding / Skip Concatenation

**출처:** U-Net 3 | **우선순위:** 최상 | **소문제:** 8개

**요구사항:** DoubleConv 클래스는 Q17 완성본과 동일하게 제공. bilinear / transposed convolution 두 가지 분기, 홀수 해상도 차이를 pad로 정렬. 채널 concat 후 conv.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
class Up(nn.Module):
    def __init__(self,Cin,Cout,bilinear=False):
        super().__init__()
        if bilinear:
            self.up=____ # Q18-1: bilinear, scale=2, align_corners=True
            self.conv=DoubleConv(Cin,Cout,mid=Cin//2)
        else:
            self.up=____ # Q18-2: transposed conv, 채널 절반
            self.conv=DoubleConv(Cin,Cout)
    def forward(self,x1,x2):
        x1=____ # Q18-3: upsample
        diff_y=____ # Q18-4
        diff_x=____ # Q18-5
        x1=____ # Q18-6: F.pad(left,right,top,bottom)
        x=____ # Q18-7: skip concat
        return ____ # Q18-8
# DoubleConv 제공 시 실행:
# assert Up(16,8)(torch.randn(2,16,8,8),torch.randn(2,8,17,17)).shape==(2,8,17,17)
```

## Q19. U-Net Full Architecture / Forward

**출처:** U-Net 3,4 | **우선순위:** 최상 | **소문제:** 9개

**요구사항:** DoubleConv, Down, Up, OutConv는 제공된다고 가정. 원본 채널 64→128→256→512→1024/f, bilinear factor=2. skip 연결 순서와 output shape 구현.

```python
import torch
import torch.nn as nn
class UNet(nn.Module):
    def __init__(self,n_channels=1,n_classes=1,bilinear=False):
        super().__init__()
        factor=____ # Q19-1
        self.inc=DoubleConv(n_channels,64)
        self.down1=Down(64,128)
        self.down2=Down(128,256)
        self.down3=Down(256,512)
        self.down4=____ # Q19-2
        self.up1=____ # Q19-3
        self.up2=____ # Q19-4
        self.up3=____ # Q19-5
        self.up4=____ # Q19-6
        self.outc=____ # Q19-7
    def forward(self,x):
        x1=self.inc(x)
        x2=self.down1(x1)
        x3=self.down2(x2)
        x4=self.down3(x3)
        x5=self.down4(x4)
        # Q19-8: decoder 4단계, x5와 x4부터 시작
        ### YOUR CODE HERE ###
        return ____ # Q19-9
# 제공된 블록으로 실행 시:
# assert UNet()(torch.randn(1,1,128,128)).shape==(1,1,128,128)
```

## Q20. U-Net Binary Segmentation / Loss / Prediction

**출처:** U-Net training/evaluation/visualization | **우선순위:** 최상 | **소문제:** 9개

**요구사항:** binary segmentation logits와 float mask는 같은 BCHW. BCEWithLogitsLoss에 sigmoid를 미리 적용하지 않는다. 예측에만 sigmoid, threshold>.5.

```python
import torch
import torch.nn as nn
def train_step(model,images,masks,optimizer):
    model.train()
    criterion=____ # Q20-1
    ____ # Q20-2
    logits=____ # Q20-3
    loss=____ # Q20-4
    ____ # Q20-5
    ____ # Q20-6
    return loss.item()
@torch.no_grad()
def predict(model,images):
    ____ # Q20-7
    logits=model(images)
    probs=____ # Q20-8
    preds=____ # Q20-9
    return preds
m=nn.Conv2d(1,1,1)
x=torch.randn(2,1,16,16)
y=(x>0).float()
train_step(m,x,y,torch.optim.Adam(m.parameters(),lr=.001))
assert predict(m,x).shape==y.shape
```

# Stage 5 — Metric Supplement

## Q21. Detection / Segmentation Metrics (보충)

**출처:** Applications 이론 및 인증시험 평가 Metric | **우선순위:** 중 | **소문제:** 7개

**요구사항:** 이 문제는 원본 notebook의 직접 구현이 아닌 강의 지표 기반 코딩 변형이다. xyxy 단일 box IoU, precision/recall/F1을 계산한다. GT/예측 matching은 제공되었다고 가정.

```python
import torch
def iou(a,b):
    lt=____ # Q21-1: 교집합 왼쪽 위
    rb=____ # Q21-2: 교집합 오른쪽 아래
    inter=____ # Q21-3: 음수 길이 0 처리
    area_a=(a[2:]-a[:2]).clamp_min(0).prod()
    area_b=(b[2:]-b[:2]).clamp_min(0).prod()
    return ____ # Q21-4: union, eps
def metrics(tp,fp,fn):
    precision=____ # Q21-5
    recall=____ # Q21-6
    f1=____ # Q21-7
    return precision,recall,f1
a=torch.tensor([0.,0.,2.,2.])
assert torch.isclose(iou(a,a),torch.tensor(1.))
assert metrics(60,20,40)[:2]==(.75,.6)
```

## Answer Key

동등한 동작의 구현도 정답으로 인정한다. 아래 답안은 예시이며 제공 모듈/데이터가 필요한 문제는 해당 환경에서 실행한다.

<details>
<summary>Q1. CIFAR-10 Transform / Dataset / DataLoader 정답</summary>

Q1-1.

```python
T.RandomCrop(32,padding=4)
```

Q1-2.

```python
T.RandomHorizontalFlip()
```

Q1-3.

```python
T.ToTensor()
```

Q1-4.

```python
T.Normalize(mean,std)
```

Q1-5.

```python
torchvision.datasets.CIFAR10(root=data_root,train=True,download=False,transform=train_tfms)
```

Q1-6.

```python
torchvision.datasets.CIFAR10(root=data_root,train=False,download=False,transform=test_tfms)
```

Q1-7.

```python
DataLoader(train_set,batch_size=64,shuffle=True)
```

Q1-8.

```python
DataLoader(test_set,batch_size=64,shuffle=False)
```

</details>

<details>
<summary>Q2. Denormalization / Image Grid 정답</summary>

Q2-1.

```python
x.new_tensor(mean).view(1,3,1,1)
```

Q2-2.

```python
x.new_tensor(std).view(1,3,1,1)
```

Q2-3.

```python
x*s+m
```

Q2-4.

```python
denorm(images).clamp(0,1)
```

Q2-5.

```python
make_grid(images_dn,nrow=4)
```

Q2-6.

```python
grid.permute(1,2,0)
```

</details>

<details>
<summary>Q3. ResNet18 CIFAR-10 Model Adaptation 정답</summary>

Q3-1.

```python
models.resnet18(weights=None)
```

Q3-2.

```python
nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias=False)
```

Q3-3.

```python
nn.Identity()
```

Q3-4.

```python
nn.Linear(model.fc.in_features,num_classes)
```

Q3-5.

```python
sum(p.numel() for p in model.parameters())
```

Q3-6.

```python
(2,64,32,32)
```

Q3-7.

```python
(2,128,16,16)
```

Q3-8.

```python
(2,256,8,8)
```

Q3-9.

```python
(2,512,4,4)
```

</details>

<details>
<summary>Q4. Classification Training / AMP 정답</summary>

Q4-1.

```python
model.train()
```

Q4-2.

```python
optimizer.zero_grad(set_to_none=True)
```

Q4-3.

```python
model(images)
```

Q4-4.

```python
criterion(logits,labels)
```

Q4-5.

```python
scaler.scale(loss).backward()
```

Q4-6.

```python
scaler.step(optimizer)
```

Q4-7.

```python
scaler.update()
```

Q4-8.

```python
(logits.detach().argmax(dim=1)==labels).sum().item()
```

Q4-9.

```python
torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
```

Q4-10.

```python
nn.CrossEntropyLoss()
```

</details>

<details>
<summary>Q5. Classification Evaluation / Inference / Confusion Matrix 정답</summary>

Q5-1.

```python
model.eval()
```

Q5-2.

```python
torch.no_grad()
```

Q5-3.

```python
F.cross_entropy(logits,y,reduction='sum').item()
```

Q5-4.

```python
(logits.argmax(1)==y).sum().item()
```

Q5-5.

```python
F.softmax(logits,dim=1)
```

Q5-6.

```python
probs.max(dim=1)
```

Q5-7.

```python
cm[t,p]+=1
```

Q5-8.

```python
cm.diag()/cm.sum(dim=1).clamp_min(1)
```

</details>

<details>
<summary>Q6. Activation Map / Forward Hook 정답</summary>

Q6-1.

```python
o.detach().cpu()
```

Q6-2.

```python
layer.register_forward_hook(hook)
```

Q6-3.

```python
torch.no_grad()
```

Q6-4.

```python
model(x)
```

Q6-5.

```python
h.remove()
```

Q6-6.

```python
activ['feat'][0]
```

</details>

<details>
<summary>Q7. Conv Kernel Weight Extraction 정답</summary>

Q7-1.

```python
layer.weight.detach().cpu()
```

Q7-2.

```python
w.shape
```

Q7-3.

```python
min(O,max_kernels)
```

Q7-4.

```python
w[:K]
```

Q7-5.

```python
(selected-lo)/(hi-lo).clamp_min(1e-8)
```

</details>

<details>
<summary>Q8. ViT Patch Embedding 정답</summary>

Q8-1.

```python
(H//P)*(W//P)
```

Q8-2.

```python
C*P*P
```

Q8-3.

```python
'b c (h p1) (w p2) -> b (h w) (p1 p2 c)'
```

Q8-4.

```python
nn.Linear(patch_dim,D)
```

Q8-5.

```python
(2,16,64)
```

</details>

<details>
<summary>Q9. ViT Attention.forward 정답</summary>

Q9-1.

```python
heads*dim_head
```

Q9-2.

```python
dim_head**-0.5
```

Q9-3.

```python
nn.Linear(dim,inner_dim*3,bias=False)
```

Q9-4.

```python
self.to_qkv(x).chunk(3,dim=-1)
```

Q9-5.

```python
'b n (h d) -> b h n d'
```

Q9-6.

```python
einsum('b h i d, b h j d -> b h i j',q,k)*self.scale
```

Q9-7.

```python
self.attend(dots)
```

Q9-8.

```python
attn.detach()
```

Q9-9.

```python
einsum('b h i j, b h j d -> b h i d',attn,v)
```

Q9-10.

```python
rearrange(out,'b h n d -> b n (h d)')
```

</details>

<details>
<summary>Q10. ViT PreNorm / FeedForward / Transformer 정답</summary>

Q10-1.

```python
self.fn(self.norm(x),**kwargs)
```

Q10-2.

```python
nn.Linear(dim,hidden_dim)
```

Q10-3.

```python
nn.ReLU()
```

Q10-4.

```python
nn.Linear(hidden_dim,dim)
```

Q10-5.

```python
attn(x)+x
```

Q10-6.

```python
ff(x)+x
```

</details>

<details>
<summary>Q11. ViT.forward / CLS / Classification Head 정답</summary>

Q11-1.

```python
nn.Parameter(torch.randn(1,1,D))
```

Q11-2.

```python
nn.Parameter(torch.randn(1,N+1,D))
```

Q11-3.

```python
self.to_patch_embedding(img)
```

Q11-4.

```python
repeat(self.cls_token,'1 1 d -> b 1 d',b=b)
```

Q11-5.

```python
torch.cat((cls_tokens,x),dim=1)
```

Q11-6.

```python
x+self.pos_embedding[:,:n+1]
```

Q11-7.

```python
self.transformer(x)
```

Q11-8.

```python
x[:,0] if self.pool=='cls' else x.mean(dim=1)
```

Q11-9.

```python
self.mlp_head(x)
```

</details>

<details>
<summary>Q12. ViT Train / NLL Loss / Attention Map 정답</summary>

Q12-1.

```python
optimizer.zero_grad()
```

Q12-2.

```python
F.log_softmax(model(x),dim=1)
```

Q12-3.

```python
F.nll_loss(output,y)
```

Q12-4.

```python
loss.backward()
```

Q12-5.

```python
optimizer.step()
```

Q12-6.

```python
attn[0,:,0,1:]
```

Q12-7.

```python
weights.mean(dim=0) if head_idx is None else weights[head_idx]
```

Q12-8.

```python
weights.reshape(gh,gw)
```

</details>

<details>
<summary>Q13. DETR Input / Bounding Box Conversion 정답</summary>

Q13-1.

```python
T.Resize(800)
```

Q13-2.

```python
T.Normalize([.485,.456,.406],[.229,.224,.225])
```

Q13-3.

```python
torch.hub.load('facebookresearch/detr','detr_resnet50',pretrained=True)
```

Q13-4.

```python
x.unbind(dim=1)
```

Q13-5.

```python
torch.stack([cx-.5*w,cy-.5*h,cx+.5*w,cy+.5*h],dim=1)
```

Q13-6.

```python
box_cxcywh_to_xyxy(boxes)
```

Q13-7.

```python
xyxy*xyxy.new_tensor([W,H,W,H])
```

</details>

<details>
<summary>Q14. DETR Inference / Confidence Filtering 정답</summary>

Q14-1.

```python
transform(im).unsqueeze(0)
```

Q14-2.

```python
model(img)
```

Q14-3.

```python
outputs['pred_logits'].softmax(-1)[0,:,:-1]
```

Q14-4.

```python
probas.max(-1).values>.9
```

Q14-5.

```python
rescale_bboxes(outputs['pred_boxes'][0,keep],im.size)
```

Q14-6.

```python
probas[keep].argmax(-1)
```

Q14-7.

```python
outputs['pred_logits'].softmax(-1)[0,:,:-1]
```

Q14-8.

```python
probas.max(-1).values>.9
```

</details>

<details>
<summary>Q15. DETR Forward Hooks / Decoder Cross-Attention 정답</summary>

Q15-1.

```python
model.backbone[-2].register_forward_hook(lambda m,i,o:conv_features.append(o))
```

Q15-2.

```python
model.transformer.encoder.layers[-1].self_attn.register_forward_hook(lambda m,i,o:enc_attn_weights.append(o[1]))
```

Q15-3.

```python
model.transformer.decoder.layers[-1].multihead_attn.register_forward_hook(lambda m,i,o:dec_attn_weights.append(o[1]))
```

Q15-4.

```python
model(img)
```

Q15-5.

```python
hook.remove()
```

Q15-6.

```python
conv_features['0'].tensors.shape[-2:]
```

Q15-7.

```python
dec_attn_weights[0,query_id].reshape(h,w)
```

</details>

<details>
<summary>Q16. U-Net Synthetic Dataset / Binary Mask 정답</summary>

Q16-1.

```python
np.sqrt((x-cx)**2+(y-cy)**2)
```

Q16-2.

```python
mask[dist<=r]=1.
```

Q16-3.

```python
np.clip(img,0,1)
```

Q16-4.

```python
torch.from_numpy(np.expand_dims(img,axis=0))
```

Q16-5.

```python
torch.from_numpy(np.expand_dims(mask,axis=0))
```

Q16-6.

```python
DataLoader(CircleDataset(),batch_size=2,shuffle=True)
```

</details>

<details>
<summary>Q17. U-Net DoubleConv / Down / OutConv 정답</summary>

Q17-1.

```python
nn.Conv2d(Cin,mid,3,padding=1,bias=False)
```

Q17-2.

```python
nn.Conv2d(mid,Cout,3,padding=1,bias=False)
```

Q17-3.

```python
nn.MaxPool2d(kernel_size=2)
```

Q17-4.

```python
self.conv(self.pool(x))
```

Q17-5.

```python
nn.Conv2d(Cin,K,kernel_size=1)
```

</details>

<details>
<summary>Q18. U-Net Up / Padding / Skip Concatenation 정답</summary>

Q18-1.

```python
nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True)
```

Q18-2.

```python
nn.ConvTranspose2d(Cin,Cin//2,kernel_size=2,stride=2)
```

Q18-3.

```python
self.up(x1)
```

Q18-4.

```python
x2.size(2)-x1.size(2)
```

Q18-5.

```python
x2.size(3)-x1.size(3)
```

Q18-6.

```python
F.pad(x1,[diff_x//2,diff_x-diff_x//2,diff_y//2,diff_y-diff_y//2])
```

Q18-7.

```python
torch.cat([x2,x1],dim=1)
```

Q18-8.

```python
self.conv(x)
```

</details>

<details>
<summary>Q19. U-Net Full Architecture / Forward 정답</summary>

Q19-1.

```python
2 if bilinear else 1
```

Q19-2.

```python
Down(512,1024//factor)
```

Q19-3.

```python
Up(1024,512//factor,bilinear)
```

Q19-4.

```python
Up(512,256//factor,bilinear)
```

Q19-5.

```python
Up(256,128//factor,bilinear)
```

Q19-6.

```python
Up(128,64,bilinear)
```

Q19-7.

```python
OutConv(64,n_classes)
```

Q19-8.

```python
x=self.up1(x5,x4)
x=self.up2(x,x3)
x=self.up3(x,x2)
x=self.up4(x,x1)
```

Q19-9.

```python
self.outc(x)
```

</details>

<details>
<summary>Q20. U-Net Binary Segmentation / Loss / Prediction 정답</summary>

Q20-1.

```python
nn.BCEWithLogitsLoss()
```

Q20-2.

```python
optimizer.zero_grad()
```

Q20-3.

```python
model(images)
```

Q20-4.

```python
criterion(logits,masks)
```

Q20-5.

```python
loss.backward()
```

Q20-6.

```python
optimizer.step()
```

Q20-7.

```python
model.eval()
```

Q20-8.

```python
torch.sigmoid(logits)
```

Q20-9.

```python
(probs>.5).float()
```

</details>

<details>
<summary>Q21. Detection / Segmentation Metrics (보충) 정답</summary>

Q21-1.

```python
torch.maximum(a[:2],b[:2])
```

Q21-2.

```python
torch.minimum(a[2:],b[2:])
```

Q21-3.

```python
(rb-lt).clamp_min(0).prod()
```

Q21-4.

```python
inter/(area_a+area_b-inter).clamp_min(1e-8)
```

Q21-5.

```python
tp/(tp+fp) if tp+fp else 0.
```

Q21-6.

```python
tp/(tp+fn) if tp+fn else 0.
```

Q21-7.

```python
2*precision*recall/(precision+recall) if precision+recall else 0.
```

</details>

## 반복 학습 순서 (개인 예상 우선순위)

1. Q1~Q20 순서대로 한번 풀이, Q21은 보충.
2. 핵심 반복: Q1, Q3, Q4, Q6, Q7, Q8~Q11, Q13~Q15, Q17~Q20.
3. 오답 및 기억이 불확실한 빈칸만 반복.

특히 ViT는 원본 FFN ReLU 및 log_softmax+NLL, DETR은 softmax 후 no-object 제거, U-Net은 padding=1 / channel concat / BCEWithLogitsLoss 차이를 구분한다.
