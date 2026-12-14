# LVM 모델 흐름 복습 — 문제 및 전체 정답 2쌍

출제 기준: [PRACTICE_LVM.md](https://github.com/hwoni/AISpecial/blob/main/PRACTICE_LVM.md). ResNet은 설계 연습용 BasicBlockPractice, ViT는 Workspace 기반 구현. ViT의 Transformer는 기존 실습 클래스를 사용한다.

## 1. ResNet18 BasicBlock

### 제공 코드

```python
import torch
import torch.nn as nn

in_channels = 64
out_channels = 128
stride = 2
x = torch.randn(2, 64, 32, 32)
```

### 문제 코드 전체

```python
class BasicBlockPractice(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # Shortcut 실행 (2,64,32,32) → (2,128,16,16)
        residual = ①

        # Conv1
        out = ②

        # BatchNorm1
        out = ③

        # ReLU
        out = ④

        # Conv2
        out = ⑤

        # BatchNorm2
        out = ⑥

        # Residual 합산
        out = ⑦

        # 최종 ReLU
        return ⑧
```

### 정답 코드 전체

```python
class BasicBlockPractice(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # Shortcut 실행 (2,64,32,32) → (2,128,16,16)
        residual = self.shortcut(x)

        # Conv1
        out = self.conv1(x)

        # BatchNorm1
        out = self.bn1(out)

        # ReLU
        out = self.relu(out)

        # Conv2
        out = self.conv2(out)

        # BatchNorm2
        out = self.bn2(out)

        # Residual 합산
        out = out + residual

        # 최종 ReLU
        return self.relu(out)
```

---

## 2. ViT 전체 모델

### 제공 코드

```python
import torch
from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange
from dataclasses import dataclass

# Transformer: 기존 실습에서 구현한 클래스 사용

def pair(value):
    return value if isinstance(value, tuple) else (value, value)

@dataclass
class ViTConfig:
    image_size: int = 32
    patch_size: int = 4
    channels: int = 3
    dim: int = 64
    depth: int = 6
    heads: int = 4
    dim_head: int = 64
    mlp_dim: int = 128
    num_classes: int = 10
    pool: str = "cls"
    dropout: float = 0.0
    emb_dropout: float = 0.0

cfg = ViTConfig()
img = torch.randn(2, 3, 32, 32)
```

### 문제 코드 전체

```python
class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        image_height, image_width = pair(cfg.image_size)
        patch_height, patch_width = pair(cfg.patch_size)
        num_patches = (
            (image_height // patch_height) *
            (image_width // patch_width)
        )
        patch_dim = cfg.channels * patch_height * patch_width
        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height, p2=patch_width
            ),
            nn.Linear(patch_dim, cfg.dim)
        )
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, cfg.dim)
        )
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_patches + 1, cfg.dim)
        )
        self.dropout = nn.Dropout(cfg.emb_dropout)
        self.transformer = Transformer(
            dim=cfg.dim, depth=cfg.depth,
            heads=cfg.heads, dim_head=cfg.dim_head,
            mlp_dim=cfg.mlp_dim, dropout=cfg.dropout
        )
        self.pool = cfg.pool
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(cfg.dim),
            nn.Linear(cfg.dim, cfg.num_classes)
        )

    def forward(self, img):
        # Patch Embedding (2,3,32,32) → (2,64,64)
        x = ①
        b, n, _ = x.shape

        # CLS Token 복제 (1,1,64) → (2,1,64)
        cls_tokens = ②

        # CLS 연결 (2,64,64) → (2,65,64)
        x = ③

        # Position Embedding 합산, n+1개 위치 사용
        x = ④

        # Dropout
        x = ⑤

        # Transformer Encoder
        x = ⑥

        # CLS 또는 Mean Pooling (2,65,64) → (2,64)
        x = ⑦

        # Classification Head (2,64) → (2,10)
        return ⑧
```

### 정답 코드 전체

```python
class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        image_height, image_width = pair(cfg.image_size)
        patch_height, patch_width = pair(cfg.patch_size)
        num_patches = (
            (image_height // patch_height) *
            (image_width // patch_width)
        )
        patch_dim = cfg.channels * patch_height * patch_width
        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height, p2=patch_width
            ),
            nn.Linear(patch_dim, cfg.dim)
        )
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, cfg.dim)
        )
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_patches + 1, cfg.dim)
        )
        self.dropout = nn.Dropout(cfg.emb_dropout)
        self.transformer = Transformer(
            dim=cfg.dim, depth=cfg.depth,
            heads=cfg.heads, dim_head=cfg.dim_head,
            mlp_dim=cfg.mlp_dim, dropout=cfg.dropout
        )
        self.pool = cfg.pool
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(cfg.dim),
            nn.Linear(cfg.dim, cfg.num_classes)
        )

    def forward(self, img):
        # Patch Embedding (2,3,32,32) → (2,64,64)
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        # CLS Token 복제 (1,1,64) → (2,1,64)
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)

        # CLS 연결 (2,64,64) → (2,65,64)
        x = torch.cat((cls_tokens, x), dim=1)

        # Position Embedding 합산, n+1개 위치 사용
        x = x + self.pos_embedding[:, : (n + 1)]

        # Dropout
        x = self.dropout(x)

        # Transformer Encoder
        x = self.transformer(x)

        # CLS 또는 Mean Pooling (2,65,64) → (2,64)
        x = x[:, 0] if self.pool == "cls" else x.mean(dim=1)

        # Classification Head (2,64) → (2,10)
        return self.mlp_head(x)
```

---


## 3. LLM — TransformerBlock (전체 정답 코드)

출처: `LLM/llm_hands_on_/Chapter_4_Excercise_GPT.ipynb`, Cell 3.

```python
import torch
import torch.nn as nn

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

cfg = GPT_CONFIG_124M
x = torch.randn(2, 6, cfg["emb_dim"])

# MultiHeadAttention, FeedForward, LayerNorm은 앞서 구현한 LLM 클래스 사용
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x
```

입력 및 출력 Shape: `(2,6,768)`.

LLM은 LayerNorm을 직접 호출하고 Causal Mask를 사용한다. ViT는 PreNorm 내부에서 정규화하고 Causal Mask를 사용하지 않는다. 두 모델 모두 Attention과 FeedForward 각각에 Residual Connection을 적용한다.

---

### 3-1. LLM — FeedForward 및 GELU (전체 정답 코드)

GPT 실습의 `FeedForward`는 `emb_dim → 4 × emb_dim → emb_dim`으로 변환한다. 원본의 사용자 정의 `GELU`도 함께 제공한다.

```python
import torch
import torch.nn as nn

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)
```

- 입력 `(B,N,768)` → Linear `(B,N,3072)` → GELU → Linear `(B,N,768)`.
- TransformerBlock에서 `self.ff = FeedForward(cfg)`, `x = self.ff(x)`로 연결한다.
- 출처: `LLM/llm_hands_on_/Chapter_4_Excercise_GPT.ipynb`, Cell 2.

---

### 3-2. LLM — self.att와 MultiHeadAttention 실행 흐름

`self.att`는 Attention Score가 아니라 MultiHeadAttention 모델 전체다.

```python
self.att = MultiHeadAttention(
    d_in=cfg["emb_dim"],
    d_out=cfg["emb_dim"],
    context_length=cfg["context_length"],
    num_heads=cfg["n_heads"],
    dropout=cfg["drop_rate"],
    qkv_bias=cfg["qkv_bias"]
)

# TransformerBlock.forward 내부
x = self.att(x)
```

```text
self.att(x)
 ├── Q, K, V 생성
 ├── Head 분리 (view)
 ├── Transpose
 ├── Attention Score (Q @ Kᵀ)
 ├── Causal Mask
 ├── Scaling + Softmax
 ├── Dropout
 ├── Context Vector (Weight @ V)
 ├── Head 병합 (transpose → contiguous → view)
 └── Output Projection
```

| 변수 | 의미 |
|---|---|
| `self.att` | MultiHeadAttention 모델 전체 |
| `attn_scores` | Q와 K의 내적 점수 |
| `attn_weights` | Softmax를 적용한 Attention 가중치 (이후 Dropout 적용) |
| `context_vec` | Value 가중합 및 후속 병합·투영 결과 |
| `self.ff` | FeedForward 모델 전체 |

핵심 연산:

```python
attn_scores = queries @ keys.transpose(2, 3)
mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
attn_scores.masked_fill_(mask_bool, -torch.inf)
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
attn_weights = self.dropout(attn_weights)
context_vec = (attn_weights @ values).transpose(1, 2)
context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
context_vec = self.out_proj(context_vec)
```

Attention의 행렬 곱은 두 번: Q @ Kᵀ, Attention Weight @ V.

---

## 4. LVM — U-Net (전체 정답 코드)

출처: `PRACTICE_LVM.md` §4-1. 하위 `DoubleConv`, `Down`, `Up`은 기존 실습 코드 사용.

```python
import torch
import torch.nn as nn

class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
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


# 복습용 입력 (원본 기본 모델 설정)
model = UNet(n_channels=1, n_classes=1)
x = torch.randn(2, 1, 128, 128)
logits = model(x)
```

### 모델 흐름 및 Shape (bilinear=False)

| 단계 | 출력 Shape |
|---|---|
| Input | (B,1,128,128) |
| inc / x1 | (B,64,128,128) |
| down1 / x2 | (B,128,64,64) |
| down2 / x3 | (B,256,32,32) |
| down3 / x4 | (B,512,16,16) |
| down4 / x5 | (B,1024,8,8) |
| up1(x5,x4) | (B,512,16,16) |
| up2(x,x3) | (B,256,32,32) |
| up3(x,x2) | (B,128,64,64) |
| up4(x,x1) | (B,64,128,128) |
| outc (1×1 Conv) | (B,1,128,128) |

Encoder에서 x1~x4를 저장하고 Decoder에서 역순으로 Skip Connection에 전달한다. Up 내부는 업샘플 → 공간 크기 맞춤 → 채널 concat → DoubleConv 순서다. 마지막 출력은 sigmoid를 적용하지 않은 logits이다.

---

## 5. LVM — DETR (전체 정답 코드)

출처: `PRACTICE_LVM.md` §3-1. Workspace는 사전학습 DETR을 불러오며, 아래는 공식 DETR의 추론 경로를 따르는 설계 연습 코드다.

```python
import torch
from torch import nn
from models.detr import MLP
from util.misc import nested_tensor_from_tensor_list


class DETRPractice(nn.Module):
    def __init__(self, backbone, transformer,
                 num_classes=91, num_queries=100):
        super().__init__()
        self.backbone = backbone
        self.transformer = transformer
        dim = transformer.d_model

        self.input_proj = nn.Conv2d(
            backbone.num_channels, dim, kernel_size=1
        )
        self.query_embed = nn.Embedding(num_queries, dim)
        self.class_embed = nn.Linear(dim, num_classes + 1)
        self.bbox_embed = MLP(dim, dim, 4, 3)

    def forward(self, samples):
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        features, positions = self.backbone(samples)
        src, mask = features[-1].decompose()
        assert mask is not None

        hidden, _ = self.transformer(
            self.input_proj(src),
            mask,
            self.query_embed.weight,
            positions[-1]
        )

        last_decoder = hidden[-1]

        return {
            "pred_logits": self.class_embed(last_decoder),
            "pred_boxes": self.bbox_embed(last_decoder).sigmoid(),
        }
```

### 모델 흐름 및 Shape

| 단계 | Shape |
|---|---|
| Backbone 마지막 Feature Map | (B,2048,h,w) |
| 1×1 Input Projection | (B,256,h,w) |
| Query Embedding Weight | (100,256) |
| Transformer Decoder 전체 출력 | (6,B,100,256) |
| 마지막 Decoder 출력 | (B,100,256) |
| Class Head (no-object 포함) | (B,100,92) |
| Box Head (sigmoid) | (B,100,4) |

Backbone → Feature/Mask/Position → 1×1 Projection → Transformer (Object Query) → 마지막 Decoder → Class/Box Head.

Class Head는 raw logits를 반환하고, Box Head는 sigmoid를 적용하여 정규화된 (cx,cy,w,h)를 반환한다. Backbone, Transformer, MLP 및 NestedTensor 유틸리티는 공식 DETR 프로젝트 구현을 사용하는 전제다. 독립 실행용 전체 프로젝트는 아니다.

### 5-1. DETR Class Head와 Bounding Box Head — 전체 구현

Class Head는 별도 사용자 정의 클래스가 아니라 `nn.Linear`이다. Box Head는 공식 DETR의 3층 MLP 구조를 사용한다.

```python
import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k)
            for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x
```

#### DETR `__init__`에서 Head 생성

```python
# dim = transformer.d_model = 256
# num_classes = 91
self.class_embed = nn.Linear(dim, num_classes + 1)
self.bbox_embed = MLP(dim, dim, 4, 3)
```

#### DETR `forward`에서 Head 실행

```python
last_decoder = hidden[-1]  # (B,100,256)

pred_logits = self.class_embed(last_decoder)          # (B,100,92)
pred_boxes = self.bbox_embed(last_decoder).sigmoid()   # (B,100,4)

return {
    "pred_logits": pred_logits,
    "pred_boxes": pred_boxes,
}
```

| Head | 실행 흐름 |
|---|---|
| Class | Linear(256,92) → raw logits |
| Box | Linear(256,256) → ReLU → Linear(256,256) → ReLU → Linear(256,4) → Sigmoid |

- Class Head의 마지막 슬롯은 no-object. Softmax는 후처리에서 적용한다.
- Box Head는 마지막 Linear 뒤에 ReLU를 적용하지 않는다. MLP 외부의 sigmoid로 (cx, cy, w, h)를 0~1 범위로 정규화한다.
- `class_embed`, `bbox_embed`는 공식 DETR의 변수명이다.