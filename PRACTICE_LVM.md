# 꼭 외우기 — LVM 실습 4개 (AI Special 코딩시험 복습)

> 실습 예제 선정 기준은 [Day 01 ResNet18 시험 대비 기록](LVM/day-01/PRACTICE_EXAM.md)과 [Day 02 Applications 수업 기록](LVM/day-02/Applications.md)이다. ViT는 Workspace 노트북 기반으로 복습한다.
>
> 구현 원본: [01 ResNet18 CIFAR10](LVM/Workspace/01_ResNet18_CIFAR10.ipynb) · [02 ViT CIFAR10](LVM/Workspace/02_ViT_CIFAR10.ipynb) · [03 DETR](LVM/Workspace/03_DETR.ipynb) · [04 U-Net](LVM/Workspace/04_Unet.ipynb). **실제 Workspace 구현을 우선**하며, 코드마다 '암기 흐름 → 구현 → 텐서 차원 → 흔한 실수'로 정리. 각 예제는 해당 노트북에서 앞서 정의된 데이터와 모델을 사용하는 복습용 발췌다.

## 시험 1분 요약

| 실습 | 먼저 직접 써 볼 코드 | 함께 설명할 내용 |
|---|---|---|
| ResNet18 | §1 전처리·역정규화, CIFAR-10 모델 수정, `train_one_epoch`/`evaluate`, Activation Map hook, Conv Kernel 추출 | 실습 1~8번. 4~6번은 학습·추론·Confusion Matrix 흐름 위주 |
| DETR | §3 confidence 필터, box 좌표 환산, 3개 hook 등록, Decoder cross-attention의 `view(h, w)` | 기록상 실습 10번까지. `pred_logits`/`pred_boxes`의 각 축과 Query 인덱스 |
| U-Net | §4 `DoubleConv`/`Down`/`Up`, Skip 연결, 전체 `forward`, Loss와 Mask | 논문의 Crop + Concat과 실습의 Pad + Concat에서 각각 H/W/C 추적 |
| ViT | §2 Patch Embedding → CLS → Position → QKV | Workspace의 64 patches, 65 tokens, 임베딩 64 |


> **이전 복습 정정:** 224×224/patch16/196 tokens/768-dim은 ViT 일반 예시일 뿐 **이 실습 설정이 아니다**. 또한 실습 ViT의 Patch Embedding은 `Conv2d`가 아닌 **`Rearrange + Linear`**, CLS 복제는 `einops.repeat`다. 실습 U-Net에는 **BatchNorm이 없으며** (Conv→ReLU)×2이다. 실습 ViT FFN 활성화 함수는 설명과 달리 **ReLU**다.

---

## 1. ResNet18 — Classification

### 1-1. CIFAR-10 데이터 준비

**암기 흐름:** 32×32 RGB 이미지 → 훈련 시 RandomCrop/Flip → ToTensor → Normalize → DataLoader. Test에는 무작위 증강 없음.

```python
import os

import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

train_tfms = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

test_tfms = T.Compose([
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

data_root = './data'
train_set = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tfms)
test_set  = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_tfms)

class_names = train_set.classes
num_classes = len(class_names)
print('classes:', class_names)

x0, y0 = train_set[0]
print('Sample image tensor shape (C,H,W):', tuple(x0.shape))

batch_size = 256
num_workers = min(8, os.cpu_count() or 2)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

print('Total batch size (train: %d, test: %d)' % (len(train_loader), len(test_loader)))
```

**직접 작성할 예제**는 훈련용 증강과 시각화용 역정규화다. 패딩으로 32×32 → 40×40이 된 뒤 다시 32×32를 뽑는다. 평가 입력에는 `ToTensor`와 `Normalize`만 적용한다.

```python
def denorm(x):
    mean = torch.tensor(CIFAR10_MEAN).view(1,3,1,1)
    std  = torch.tensor(CIFAR10_STD).view(1,3,1,1)
    return x * std + mean

images, labels = next(iter(train_loader))
images_dn = denorm(images[:16]).clamp(0,1)

grid = torchvision.utils.make_grid(images_dn, nrow=8)
plt.figure(figsize=(12,4))
plt.imshow(grid.permute(1,2,0))
plt.axis('off')
plt.title('CIFAR-10 samples (denormalized)')
plt.show()

print('labels:', [class_names[int(x)] for x in labels[:16]])
```

`x * std + mean`은 픽셀값을 역정규화한다. `(1,3,1,1)`을 사용해 배치와 공간 축에 브로드캐스트한다. `make_grid` 출력은 CHW이고 `imshow`에는 HWC를 전달한다.

### 1-2. ResNet18 수정 — 가장 먼저 외우기

```python
import torchvision.models as models
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_resnet18_for_cifar10(num_classes: int = 10):
    model = models.resnet18(weights=None)
    print("\n" + "="*40)
    print("=== PyTorch model structure (Before) ===")
    print("="*40 + "\n")
    print(model)

    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

model = build_resnet18_for_cifar10(num_classes).to(device)

print("\n" + "="*40)
print("=== PyTorch model structure (After) ===")
print("="*40 + "\n")
print(model)

num_params = sum(p.numel() for p in model.parameters())
print(f'params: {num_params:,}')
```

- 작은 32×32 CIFAR 이미지를 처음부터 과도하게 축소하지 않으려고 기존 stem의 7×7/stride2를 3×3/stride1로 변경하고 MaxPool을 제거.
- 출력 크기 공식: `floor((N+2P-K)/S)+1`; 이 경우 `(32+2-3)/1+1=32`.
- **Residual:** `y = F(x) + x` (shape가 다르면 projection shortcut 등으로 크기 정합). U-Net의 skip `cat`과 다름.
- 마지막 FC 입력은 512다. classifier를 교체할 때 `model.fc.in_features`로 읽는다.
- `print(model)`로 구조 변경을 확인한다. CIFAR-10에서는 conv1과 layer1이 32×32를 유지하고, layer2/3/4에서 16→8→4로 줄어든다. AvgPool 뒤 `(B,512)`를 FC에 전달한다.

### 1-3. Train/Eval/AMP/Scalar — 복습에서 헷갈렸던 부분

```python
import time
import torch

def accuracy_top1(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())
print(scaler)

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    n = 0
    t0 = time.time()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy_top1(logits.detach(), labels) * bs
        n += bs

    dt = time.time() - t0
    return total_loss / n, total_acc / n, dt

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    n = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy_top1(logits, labels) * bs
        n += bs
    return total_loss / n, total_acc / n
```

- 배치마다 `zero_grad → model(images) → criterion → backward → step → scaler.update` 순서로 작성한다. `CrossEntropyLoss` 입력은 raw logits `(B,10)`와 정답 클래스 인덱스 `(B,)`다.
- `loss`는 0차원 텐서이고 `loss.item()`은 Python 숫자다. `GradScaler`는 작은 FP16 gradient의 underflow를 줄인다.
- 배치별 평균에 `bs`를 곱해 누적한 뒤 전체 샘플 수 `n`으로 나눈다. 훈련 50,000장, 배치 256이면 196회이고 마지막 배치는 80장이다.
- 실습은 매 epoch 뒤 `evaluate`를 호출한다. `model.eval()`은 BatchNorm/Dropout 동작을 바꾸고, `@torch.no_grad()`는 gradient 기록을 끈다.

**실습 4~6번 흐름**은 SGD로 학습 후 epoch마다 평가, `softmax(dim=1).max(dim=1)`으로 신뢰도와 클래스 확인, Confusion Matrix에서 GT 행과 예측 열 확인이다.

### 1-4. 실습 7번 — Activation Map 추출

```python
def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    cur = model
    for part in name.split('.'):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur

def capture_activation(model, layer_name, x_single):
    layer = get_module_by_name(model, layer_name)
    activ = {}
    def hook(m, i, o):
        activ['feat'] = o.detach().cpu()

    h = layer.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        _ = model(x_single)
    h.remove()
    assert 'feat' in activ, f"Hook failed for layer {layer_name}"
    return activ['feat'][0]
```
- 콜백의 세 번째 인자 `output`이 대상 레이어의 출력이다. 등록 → 모델 forward → 제거 순서로 작성한다.
- `layer4.1.conv2`는 `layer4`의 두 번째 BasicBlock에 있는 두 번째 Conv다. Hook 결과 `(B,512,4,4)`의 첫 이미지를 꺼내면 `(512,4,4)`다.
- 시각화할 채널을 고를 때 `feat_chw.abs().mean(dim=(1, 2))`로 채널별 평균 크기를 구한다.

### 1-5. 실습 8번 — Conv Kernel 추출

```python
layer = get_module_by_name(model, "conv1")
assert isinstance(layer, nn.Conv2d)
w = layer.weight.detach().cpu()
O, I, kH, kW = w.shape
K = min(O, 64)
ker = w[0]  # 첫 번째 출력 필터
```
`conv1`의 weight는 `(64,3,3,3)`이다. 출력 필터 하나를 고르면 `(3,3,3)`이다. Activation Map은 입력에 따른 forward 결과이고, Kernel은 레이어에서 바로 읽는 학습된 파라미터다.

ResNet 실습 범위는 8번까지다. 9번 Grad-CAM, 10번 Receptive Field **추가 실습**, 11번 t-SNE, 12번 ONNX/Netron은 Day 01 기록상 제외다.

---

## 2. ViT — 실제 노트북의 Patch/Attention 구현

### 2-1. Patch Embedding, Token Shape — 반드시 기억

**실습 실제 설정:** `image_size=32, patch_size=4, channels=3, dim=64, depth=6, heads=4, dim_head=64, mlp_dim=128, num_classes=10, pool='cls'`.

```python
from einops.layers.torch import Rearrange


# ViT.__init__의 Patch Embedding 부분
def __init__(self, cfg):
    super().__init__()
    image_height, image_width = pair(cfg.image_size)
    patch_height, patch_width = pair(cfg.patch_size)
    assert image_height % patch_height == 0 and image_width % patch_width == 0
    num_patches = (image_height // patch_height) * (image_width // patch_width)
    patch_dim = cfg.channels * patch_height * patch_width

    self.to_patch_embedding = nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                  p1=patch_height, p2=patch_width),
        nn.Linear(patch_dim, cfg.dim),
    )
    self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.dim))
    self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, cfg.dim))
```

| 단계 | Shape |
|---|---|
| 입력 | `(B,3,32,32)` |
| Rearrange | `(B,64,48)` |
| Linear | `(B,64,64)` |
| CLS Token 연결 | `(B,65,64)` |
| Transformer 출력 | `(B,65,64)` |
| CLS 추출 | `(B,64)` |
| Classification Head | `(B,10)` |

**64 Patch ≠ 64개 클래스.** 두 번째 축 64는 토큰 개수, 세 번째 축 64는 임베딩 차원. CIFAR-10 클래스 수는 10. `patch_size=4`는 픽셀 4×4 한 조각이며 32÷4=8이므로 8×8=64 Patch.

### 2-2. CLS + Positional Embedding — 우리가 직접 질문한 코드

```python
from einops import repeat


# ViT.forward
def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding[:, : (n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x[:, 0] if self.pool == "cls" else x.mean(dim=1)

        return self.mlp_head(x)
```

- CLS는 Patch마다 하나가 아닌 **이미지 한 장마다 1개**. `torch.cat(dim=1)`은 **토큰 축**을 이어붙인다.
- `repeat`은 실습 코드의 방법. 앞서 공부한 `expand(B,-1,-1)`도 유사 결과 shape를 만들지만 여기서는 `repeat`.
- `pos_embedding`은 Token 위치 정보, `+` 연산과 broadcasting이므로 shape 유지.
- `nn.Parameter`는 학습 가능한 텐서.

### 2-3. MHSA — 노트북과 같은 핵심 코드

```python
from torch import einsum
from einops import rearrange

class Attention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        self.last_attn = None
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = self.attend(dots)
        self.last_attn = attn.detach()

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)
```

- `x: (B,65,64)` → `to_qkv: (B,65,768)` → `chunk(3):` 각 `(B,65,256)`.
- Q/K/V 각 `(B,4,65,64)`, attention weights `(B,4,65,65)`.
- 최종 각 head concat은 `(B,65,256)`; `to_out`이 `(B,65,64)`로 되돌림.
- **주의: 모델 `dim=64`와 전체 head Q/K/V 차원 `heads*dim_head=256`은 다를 수 있다.** 노트북은 실제로 그렇게 설정됨.
- `softmax(dim=-1)`는 각 Query가 보는 **Key 위치 방향**으로 확률을 정규화.

### 2-4. Transformer PreNorm/Residual/Head

```python
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x
```

분류 헤드는 `LayerNorm(cfg.dim) → Linear(cfg.dim, cfg.num_classes)`를 사용한다. 실제 ViT의 `FeedForward`는 **Linear→ReLU→Dropout→Linear→Dropout**. 일반 ViT 구현에서 GELU를 쓰는 경우가 있어도 이 노트북은 ReLU.

### 2-5. ViT 학습, CLS Attention 분석

```python
optimizer.zero_grad()
output = F.log_softmax(model(data), dim=1)
loss = F.nll_loss(output, target)
loss.backward()
optimizer.step()
```

`log_softmax + nll_loss`는 `CrossEntropyLoss(raw_logits, target)`와 수학적으로 대응하는 패턴이다.

```python
model.eval()
with torch.no_grad():
    _ = model(x1)

attn_module = model.transformer.layers[layer_idx][0].fn
attn = attn_module.last_attn
cls_attn = attn.mean(dim=1)[0, 0, 1:]
attn_2d = cls_attn.reshape(8, 8)
attn_2d = attn_2d - attn_2d.min()
attn_2d = attn_2d / (attn_2d.max() + 1e-8)
```

먼저 단일 이미지 `x1`을 forward해서 `last_attn`을 채운다. `[0,0,1:]`는 첫 번째 이미지에서 CLS Query가 각 Patch Key에 준 가중치를 고른다. `mean(dim=1)`는 **head 평균**. 시각화 시 `F.interpolate`로 8×8을 32×32로 확대.

---

## 3. DETR — Object Detection (실습은 pretrained 추론·시각화)

### 3-1. 전체 흐름과 출력

`Image → ResNet50 Backbone → Feature Map → Transformer Encoder(Self-Attn) → Transformer Decoder(Object Queries, Cross-Attn) → Class/Box Heads`.

```python
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T

transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = torch.hub.load("facebookresearch/detr", "detr_resnet50", pretrained=True)
model.eval()
img = transform(im).unsqueeze(0)
with torch.no_grad():
    outputs = model(img)

logits = outputs["pred_logits"]  # (B,Q,클래스 슬롯 수 + 1)
boxes = outputs["pred_boxes"]    # (B,Q,4), 정규화된 (cx, cy, w, h)
```

`im`은 노트북에서 준비한 PIL 이미지다. 원본은 Setup 셀에서 `torch.set_grad_enabled(False)`를 호출한다. 이 문서는 DETR forward에만 `torch.no_grad()`를 적용한다.

### 3-2. 실습 2·7번 — Confidence 필터와 Bounding Box 환산

```python
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    b = [x_c-0.5*w, y_c-0.5*h, x_c+0.5*w, y_c+0.5*h]
    return torch.stack(b, dim=1)

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size   # PIL.size = (W,H)
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b

probas = outputs["pred_logits"].softmax(-1)[0, :, :-1]
keep = probas.max(-1).values > 0.9
bboxes_scaled = rescale_bboxes(outputs["pred_boxes"][0, keep], im.size)
```

- `softmax(-1)`는 클래스 축. `[:, :-1]`는 마지막 **no-object** 클래스를 제외.
- `max(-1).values`는 각 Object Query의 최고 클래스 확률, `keep`는 boolean mask.
- 중심 좌표를 꼭짓점 좌표로 변환한 뒤, 0~1 정규화 좌표를 원래 이미지 크기의 pixel 좌표로 복원.
- `unbind(1)`: 네 좌표 분리. `stack(dim=1)`: 네 좌표를 다시 (N,4)로 묶음.

### 3-3. 실습 9번 — Forward Hook

```python
conv_features, enc_attn_weights, dec_attn_weights = [], [], []
hooks = [
    model.backbone[-2].register_forward_hook(
        lambda m, i, o: conv_features.append(o)
    ),
    model.transformer.encoder.layers[-1].self_attn.register_forward_hook(
        lambda m, i, o: enc_attn_weights.append(o[1])
    ),
    model.transformer.decoder.layers[-1].multihead_attn.register_forward_hook(
        lambda m, i, o: dec_attn_weights.append(o[1])
    ),
]
with torch.no_grad():
    outputs = model(img)
for hook in hooks:
    hook.remove()

conv_features = conv_features[0]
enc_attn_weights = enc_attn_weights[0]
dec_attn_weights = dec_attn_weights[0]
```

- `backbone[-2]`는 공식 DETR의 `Joiner`에서 CNN Backbone이다. 마지막 요소 `[-1]`는 위치 임베딩 모듈이다. hook 결과 리스트에서 첫 forward 결과를 꺼낸 뒤 `conv_features["0"].tensors`로 특징맵 텐서에 접근한다.
- `encoder.layers[-1].self_attn`: 마지막 Encoder **이미지 Token↔이미지 Token** Attention.
- `decoder.layers[-1].multihead_attn`: 마지막 Decoder **Object Query↔이미지 Token** Cross-Attention.
- `output[1]`은 해당 `MultiheadAttention`이 반환하는 **Attention Weight** (`output[0]`은 attention 결과 특징). **hook의 `lambda m,i,o`는 module, inputs, output**.
- `[-1]`은 마지막 레이어. `register_forward_hook`은 분석 목적, 가중치 학습/변경이 아니다.
- 해당 공식 DETR 구현에서 일반적인 hook 결과: Encoder `(B,HW,HW)`, Decoder `(B,num_queries,HW)` (헤드 평균형).

### 3-4. 실습 10번 — Decoder cross-attention 시각화

```python
h, w = conv_features["0"].tensors.shape[-2:]
if len(bboxes_scaled) > 0:
    fig, axs = plt.subplots(
        ncols=len(bboxes_scaled), nrows=2, figsize=(22, 7), squeeze=False
    )
    for idx, ax_i, (xmin, ymin, xmax, ymax) in zip(keep.nonzero(), axs.T, bboxes_scaled):
        ax_i[0].imshow(dec_attn_weights[0, idx].view(h, w))
        ax_i[0].axis("off")
        ax_i[0].set_title(f"query id: {idx.item()}")

        ax_i[1].imshow(im)
        ax_i[1].add_patch(plt.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            fill=False, color="blue", linewidth=3,
        ))
        ax_i[1].axis("off")
        ax_i[1].set_title(CLASSES[probas[idx].argmax()])
    fig.tight_layout()
```
§3-3의 `dec_attn_weights`는 `(B,Q,HW)`다. `dec_attn_weights[0, idx]`에서 첫 이미지와 검출된 Query ID를 고른 뒤 `(h,w)`로 복원한다. 위에는 attention map, 아래에는 원본 이미지와 박스를 표시한다. 실습 예시의 특징맵은 25×34다. 예제에는 검출 0개일 때 건너뛰는 조건과, 1개여도 `axs`를 2차원으로 유지하는 `squeeze=False`를 덧붙였다.

**11~12번 참고.** Encoder self-attention의 `(HW,HW) → (H,W,H,W)` 복원은 별도 예제다. 첫 `(H,W)`는 Query 위치, 다음 `(H,W)`는 Key 위치다.

---

## 4. U-Net — Binary Segmentation (실습은 Synthetic Circle)

### 4-1. 학습 데이터와 Loss

실습 데이터는 RGB/다중클래스가 아닌 **1채널 128×128 원 이미지 + 0/1 Binary Mask**.

```python
train_dataset = SyntheticCircleDataset(length=400, image_size=128)
val_dataset   = SyntheticCircleDataset(length=100, image_size=128)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=8, shuffle=False)

print("Train batches:", len(train_loader))
print("Val batches:", len(val_loader))

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
```

학습에서는 `BCEWithLogitsLoss`에 raw logits와 0/1 mask를 전달한다. `model`은 §4-3의 `UNet(n_channels=1, n_classes=1).to(device)`로 먼저 생성한다.

### 4-2. DoubleConv / Down / Up

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """U-Net 기본 블록: (Conv → ReLU) × 2

    - 첫 번째 Conv가 채널을 '중간 채널(mid_channels)'로 바꾸고,
      두 번째 Conv가 '출력 채널(out_channels)'로 맞춥니다.
    - 기본값(mid_channels=None)일 때는 mid_channels=out_channels로 두어,
      (C_in → C_out → C_out) 형태가 됩니다.

    입력/출력 텐서 형태:
      - 입력:  (B, C_in, H, W)
      - 출력:  (B, C_out, H, W)
    """
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()

        if mid_channels is None:
            mid_channels = out_channels

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),

            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Down(nn.Module):
    """Downsampling 블록: MaxPool(2)로 해상도 1/2 → DoubleConv

    입력/출력 텐서 형태:
      - 입력:  (B, C_in,  H,  W)
      - 출력:  (B, C_out, H/2, W/2)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.conv(x)
        return x
```

`padding=1, kernel_size=3`로 H/W 유지. Down의 MaxPool2d(2)는 H/W를 반으로 축소. **원본 노트북 DoubleConv에는 BatchNorm이 없다.**

```python
class Up(nn.Module):
    """Upsampling 블록: 업샘플링 → (Skip concat) → DoubleConv

    구현 관점(중요):
    - in_channels 는 concat 이후 채널 수를 의미합니다.
      예) x1(디코더) 채널=512, x2(skip) 채널=512 → concat 채널=1024 → in_channels=1024

    - bilinear=True:
        1) 업샘플은 파라미터 없는 bilinear interpolation으로 수행
        2) concat 후 DoubleConv에서 mid_channels를 in_channels//2 로 두어
           채널을 자연스럽게 '절반'으로 줄이는 방식(원 논문/레퍼런스 구현과 동일 계열)

    - bilinear=False:
        ConvTranspose2d로 업샘플 자체를 학습(파라미터 증가)
    """
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

            self.conv = DoubleConv(in_channels, out_channels, mid_channels=in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:

        x1 = self.up(x1)

        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)

        return self.conv(x)
```

- `x1`: Decoder에서 올라온 feature, `x2`: Encoder Skip.
- `bilinear=False`가 **실습 기본값**: `ConvTranspose2d`로 크기 2배, 채널 절반.
- `F.pad`의 리스트 순서는 **left, right, top, bottom** (해상도 정렬).
- `cat(dim=1)`: (B,C,H,W)의 **채널 축** 결합. ViT에서의 `cat(dim=1)`은 (B,N,D)의 **토큰 축** 결합이었다!
- ResNet Residual은 `+` (더함), U-Net Skip은 `cat` (채널 결합).

### 4-3. U-Net forward 전체 뼈대

```python
class OutConv(nn.Module):
    """마지막 1x1 conv: 채널을 클래스 수로 매핑

    예)
      - binary segmentation: n_classes=1 (logits 1채널)
      - multi-class:         n_classes=K (logits K채널)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """U-Net 전체 모델

    전형적인 채널 구성 예:
      1 → 64 → 128 → 256 → 512 → 1024 (down)
      1024 → 512 → 256 → 128 → 64 (up)
    """
    def __init__(self, n_channels: int, n_classes: int, bilinear: bool = False):
        super().__init__()

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits


model = UNet(n_channels=1, n_classes=1).to(device)
```

**실습 기본 모델의 Shape**는 배치 축을 생략하고 `(C,H,W)`로 적었다.

| 단계 | 출력 Shape |
|---|---|
| 입력 → x1 | (1,128,128) → (64,128,128) |
| Down1 → Down4 | (128,64,64) → (256,32,32) → (512,16,16) → (1024,8,8) |
| Up1의 Transposed Conv → Skip concat → DoubleConv | (512,16,16) → (1024,16,16) → (512,16,16) |
| Up2 → Up4 | (256,32,32) → (128,64,64) → (64,128,128) |
| 1×1 Conv | (1,128,128) |

**강의 p.81 원논문 Shape**는 `H×W×C` 기준으로 추적한다. Encoder 공간 크기 572 → 568 → 284 → 280 → 140 → 136 → 68 → 64 → 32 → 28, Decoder 공간 크기 28 → 56 → 52 → 104 → 100 → 200 → 196 → 392 → 388이다. 첫 Upconv 출력 `56×56×512`에 `64×64×512` Skip을 중앙 Crop해 연결하면 `56×56×1024`가 된다. 마지막 1×1 Conv의 출력은 `388×388×2`다. 실습은 `padding=1`인 DoubleConv로 H/W를 유지하고, Up에서 Skip의 공간 크기에 맞춰 `F.pad`를 적용한다.

### 4-4. Train/Eval + Binary Mask

```python
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for imgs, masks in dataloader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    for imgs, masks in dataloader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        logits = model(imgs)
        loss = criterion(logits, masks)
        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

@torch.no_grad()
def visualize_predictions(model, dataloader, device, num_samples=3):
    model.eval()
    imgs, masks = next(iter(dataloader))
    imgs = imgs.to(device)
    masks = masks.to(device)

    logits = model(imgs)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    return preds
```

학습 `logits`와 정답 `masks`의 shape는 둘 다 `(B,1,H,W)`다. `evaluate`는 검증 loss를 반환하고, `visualize_predictions`의 앞부분은 `sigmoid → >0.5`로 이진 mask를 만든다. 위 예제는 그 mask를 반환하는 데서 끝난다.

---

## 5. 헷갈리기 쉬운 공통 코드 비교

| 코드 | 정확한 의미 |
|---|---|
| `torch.cat(...,dim=1)` ViT | `(B,N,D)` Token 수 증가 (64→65) |
| `torch.cat(...,dim=1)` U-Net | `(B,C,H,W)` Channel 수 증가 |
| `x[:,0]` ViT | 첫 번째 CLS Token 선택 `(B,D)` |
| `argmax(dim=1)` ResNet | 클래스 로짓 최대 인덱스 `(B,)` |
| `argmax(dim=1)` 다중분할 | 각 픽셀 최종 클래스 `(B,H,W)` |
| `softmax(-1)[:, :, :-1]` DETR | no-object 제외한 Query별 클래스 확률 |
| `torch.sigmoid(logits)` U-Net | 픽셀별 foreground 확률 |
| `output[1]` DETR MHA Hook | Attention Weight |
| `F.pad` U-Net | Skip Feature와 공간 크기 맞추기 |
| `loss.item()` | 0차원 Tensor의 단일 값을 Python 숫자로 꺼내기 |
| `scaler.scale(loss)` | AMP에서 역전파 수치 범위 보정 |
| `model.eval(), torch.no_grad()` | 추론 모드 설정 / Autograd 계산 비활성화 — 서로 다른 목적 |

## 6. 코드 가리고 다시 풀기

| 실습 | 직접 작성할 것 | 정답 확인 |
|---|---|---|
| ResNet18 | train/test transform을 구분하고, 채널별 역정규화와 CHW → HWC 변환을 작성한다. | §1-1 |
| ResNet18 | CIFAR-10용 conv1, maxpool bypass, 10-class FC를 작성한다. | §1-2 |
| ResNet18 | 한 배치의 forward → loss → backward → update와 epoch 평균을 구현하고, 평가 함수까지 완성한다. | §1-3 |
| ResNet18 | `layer4.1.conv2`의 Activation Map을 hook으로 추출하고, `conv1` Kernel은 weight에서 꺼낸다. 두 텐서의 shape를 적는다. | §1-4, §1-5 |
| ViT | 패치를 토큰으로 바꾸고 CLS/Position을 붙인 뒤 Q/K/V와 Attention의 shape를 적는다. | §2-1~§2-3 |
| DETR | 마지막 no-object 확률을 제외하고, 점수 0.9 초과인 Query의 박스를 원본 픽셀 좌표로 복원한다. | §3-2 |
| DETR | Backbone, Encoder, Decoder에 hook을 달고, 살아남은 Query 하나의 cross-attention을 H×W로 복원한다. | §3-3, §3-4 |
| U-Net | `Up.forward`에서 업샘플 → 공간 정렬 → 채널 concat → DoubleConv를 구현한다. 첫 Up의 shape와 전체 skip 연결 순서를 적는다. | §4-2, §4-3 |
| U-Net | raw logits와 mask로 학습 loss를 구하고, 추론에서는 sigmoid와 threshold로 이진 mask를 만든다. | §4-4 |
