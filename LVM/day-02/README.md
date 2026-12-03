# LVM 2일차-Attention

2026-12-03 | AI Special Day 04 | 이론 03_Attention.pdf p.10–57 및 02_ViT_CIFAR10 실습(Attention.forward 분석까지).
원본: [Attention PDF](../03_Attention.pdf), [ViT notebook](../Workspace/02_ViT_CIFAR10.ipynb). 강사 강조는 수강자 기록에 근거하며 AI 보충과 구분한다. 실습 결과 수치는 제공되지 않아 기록하지 않는다.

## 1. 강의 주제 및 학습 목표
ViT의 전체 구조와 Attention 연산을 이해하고, DeiT/Swin/CLIP/DINO가 어떤 문제를 개선하는지 구분한다. ViT를 직접 구현하는 실습에서 특히 Attention, Transformer, ViT의 forward를 이해한다.

## 2. 핵심 개념 및 필수 복습 도식

### Vision Model 계열 — 수강자 지정 필수 Flow Chart
```mermaid
flowchart TD
 A["Vision Model"] --> B["CNN 계열"]
 A --> C["Transformer 계열"]
 B --> D["ResNet"]
 B --> E["VGG, EfficientNet 등"]
 C --> F["ViT"]
 F --> G["DeiT - 데이터 학습 효율 개선"]
 F --> H["Swin - 연산 효율 및 계층적 구조 개선"]
 B -. "학습된 지식 전달" .-> G
 B -. "지역성과 계층성 도입" .-> H
```
DeiT는 CNN의 지식을, Swin은 CNN의 설계 장점을 활용한다. 둘 다 핵심 연산은 Attention이다. CLIP은 이미지와 텍스트를 함께 학습하는 모델(이미지 Encoder로 ResNet/ViT 사용 가능), DINO는 라벨 없는 자기 증류 학습 방식이다.

### Backbone과 Task의 구분
```mermaid
flowchart TD
 A["Input Image"] --> B["Backbone"]
 B --> C["CNN - Convolution"]
 B --> D["ViT - Global Attention"]
 B --> E["Swin - Window Attention + Hierarchy"]
 C --> F["Feature Tensor - 실수형 특징"]
 D --> F
 E --> F
 F --> G["Classification Head"]
 F --> H["Detection Head"]
 F --> I["Segmentation Head"]
 G --> J["Logit → Softmax → 클래스"]
 H --> K["객체 종류 및 위치와 크기"]
 I --> L["픽셀별 클래스 예측"]
```
CNN/ViT/Swin은 특징 추출 방식이며 Binary Classification/Classification/Detection/Segmentation은 Task다. CNN이 이진 분류 전용인 것은 아니다. 모든 Backbone은 적절한 Head와 연결 가능하다.

**수강자 지정 필수 표:** 입력 224×224 RGB, Batch 제외, 대표 마지막 Feature(분류용 pooling 전, 공간형은 HWC 표기).

| 모델 | 특징 추출 결과 Shape | 의미 |
|---|---|---|
| ResNet-50 | (7,7,2048) | 7×7 공간에 각각 2048개 특징 값 |
| ViT-Base/16 | (197,768) | CLS 1개 + Patch 196개, 각각 768개 특징 값 |
| Swin-Tiny | (7,7,768) | 7×7 공간에 각각 768개 특징 값 |

실제 PyTorch CNN은 보통 BCHW. Feature Tensor는 확률이 아니다. **Linear Head는 특징을 추출하는 것이 아니라 이미 추출된 특징으로 최종 판단을 내리는 부분이다**(분류 Head 문맥). 예: Linear(768,3) → 클래스 Logit 3개 → Softmax. Detection에는 좌표 출력도 있다.

**필수 암기:** −log(P)는 정답을 낮은 확률로 예측할수록 더 큰 페널티를 부여한다. Cross Entropy와 CLIP의 InfoNCE에 공통으로 사용되는 원리(정답 쌍 확률의 음의 로그).
| P | −ln(P) |
|---:|---:|
| 1 | 0 |
| .9 | .105 |
| .5 | .693 |
| .1 | 2.303 |
| .01 | 4.605 |

```mermaid
xychart-beta
 title "정답 확률과 Loss"
 x-axis ["0.01","0.1","0.5","0.9","1.0"]
 y-axis "−ln(P)" 0 --> 5
 line [4.605,2.303,0.693,0.105,0]
```
가로축은 예시 확률의 범주(등간격 수치축 아님).

## 3. 동작 원리 및 아키텍처

### ViT (p.10–19)
강의: p.10 전체 아키텍처를 p.11–19에서 단계적으로 설명. p.11–12 Patch Embedding 중심 질문.
이미지를 P×P로 자르고 Flatten → Linear Projection → CLS Token 추가 → Position Embedding을 각 Token에 더함.
Flatten은 값 그대로 재배열, Linear Projection은 학습 Weight로 가중합/재조합(y=Wx+b). LLM의 Token ID는 이산적 범주로 Embedding 조회, ViT 픽셀은 수치 자체에 의미가 있어 Linear 사용. 둘 모두 Embedding 이후 실수 벡터 처리. 입력의 연속/이산 여부와 분류 Task는 별개.
예: 32×32×3 이미지, 8×8 patch → 16×192 → 16×768 → CLS 포함 17×768(예시).
CLS는 이미지에서 잘라낸 0번째 Patch가 아니라 학습 가능한 초기 벡터. 모든 이미지에 동일 초기 CLS를 넣되 Encoder 결과는 이미지별로 달라진다. 각 Block의 Attention/FFN/Residual을 거쳐 전체 이미지의 대표 특징을 갱신한다. 합집합이나 차원 누적이 아니다.

```mermaid
flowchart TD
 A["Input image"] --> B["Patch 분할 → Flatten → Linear Embedding"]
 B --> C["CLS 추가 + Position Embedding"]
 C --> D["LayerNorm"]
 D --> E["Multi-Head Self-Attention"]
 E --> F["Add"]
 C -- "Skip 1" --> F
 F --> G["LayerNorm"]
 G --> H["FFN / MLP"]
 H --> I["Add"]
 F -- "Skip 2" --> I
 I --> J["Encoder Block 반복 (Depth)"]
 J --> K["CLS 또는 Token Pooling"]
 K --> L["Linear Head → Logits"]
```
Attention은 Token 간 관계, FFN은 Token 내부 특징 가공. 기본 ViT는 Block을 반복해도 (B,N,D) 유지, 값만 갱신. Heads는 여러 관점, Depth는 Block 반복 횟수. CNN은 일반적으로 H/W를 줄이고 C를 늘린다.

### DeiT (p.25–29 구간)
강사 강조/질문: 데이터 효율 개선, p.27 Soft/Hard Distillation, Hard가 실험에서 더 정확했으나 Soft에도 장점이 있음.
Distillation(증류): 이미 학습한 Teacher의 지식을 Student에 전달. DeiT의 증류형은 CLS와 Distillation Token을 사용.
```mermaid
flowchart TD
 A["Image"] --> B["Student ViT"]
 A --> C["Pretrained CNN Teacher - Freeze"]
 B --> D["Class Token"]
 B --> E["Distillation Token"]
 D --> F["CE with GT"]
 E --> G["Soft: KL / Hard: CE"]
 C --> G
 F --> H["Combined Loss"]
 G --> H
 H --> I["Student Weight Update"]
```
| 구분 | Soft | Hard |
|---|---|---|
| Teacher 출력 | Softmax 확률분포 | Argmax 클래스(개념상 one-hot) |
| Loss | KL Divergence | Cross Entropy |
| 전달 지식 | 클래스별 상대 확률 | 최종 판단 |
예: Teacher [.8,.15,.05], Student [.6,.3,.1]. Soft는 두 분포 비교. Hard는 Teacher를 [1,0,0]으로 만든 후 CE 계산. CE 결과는 스칼라이지 one-hot이 아니다. PyTorch CE는 클래스 index와 logits를 직접 받을 수 있다.
KL(P||Q)=H(P,Q)−H(P), 두 분포가 같으면 0; 방향에 주의. Soft는 과도한 확신을 줄이는 regularization 효과 가능, 항상 Hard보다 좋거나 과적합을 막는 것은 아님.
**수강 중 지적한 p.27 수식 표기 정정:** 두 Student 출력은 각각 z_s,cls와 z_s,dist로 구분(앞은 실제 Label CE, 뒤는 Teacher와 비교). 원본 PDF 수정하지 않음.

### Swin (p.30–34 및 이후 요약)
강사 강조: Window, Shifted Window(경계 문제), Hierarchy(Detection에 유리). 연산 효율과 정확도 개선 실험 언급. 실제 속도/정확도는 모델과 환경에 따라 다름.
```mermaid
flowchart TD
 A["기존 ViT의 한계"] --> B["Window Attention"]
 B --> C["연산량 감소"]
 B --> D["Window 경계 문제"]
 D --> E["Shifted Window"]
 E --> F["경계 영역 특징 연결"]
 A --> G["Hierarchical Structure"]
 G --> H["Patch Merging"]
 H --> I["다양한 해상도 특징"]
 C --> J["효율적인 Object Detection"]
 F --> J
 I --> J
```
Window는 여러 Patch를 묶어 Attention 범위만 제한(합치는 연산 아님), 크기는 설계 Hyperparameter. 예: 7×7 patch window, 다음 Block에서 3 patch shift. W-MSA와 SW-MSA를 교대로 적용. Cyclic Shift의 반대편으로 순환된 실제 비인접 영역을 mask; 기존 Window 경계 전체를 막는 것이 아니다. Score에 −∞를 더하면 Softmax Weight=0 (학습 Weight와 구별).
p.33 Patch Merging: 2×2 Patch의 C차원 특징을 concatenate하여 4C, Linear(4C,2C)로 2C. H/W 각각 반, Token 1/4, 채널 2배, 원소 수 반. C는 embedding 차원이지 kernel/head 개수 아님. 1×1 Conv로 같은 선형 변환 구현 가능; 채널 그룹 pooling 등 대안은 원본 Swin 구현과 구분.
| 단계 | Shape (HWC) | 224 입력, C=96 |
|---|---|---|
| Patch Partition | H/4,W/4,48 | 56,56,48 |
| Stage1 | H/4,W/4,C | 56,56,96 |
| Stage2 | H/8,W/8,2C | 28,28,192 |
| Stage3 | H/16,W/16,4C | 14,14,384 |
| Stage4 | H/32,W/32,8C | 7,7,768 |
Detection은 객체 종류+위치+크기 예측. 여러 해상도의 Feature를 활용하여 작은/큰 객체를 탐지하기 좋은 구조. 기본 ViT도 적절한 Detection Head로 가능.
p.34: N 전체 Token, M×M Window일 때 score 연산량 ViT N², Swin (N/M²)×(M²)²=N M². M 고정 시 O(N). 예: 100개 Patch, Window당 25개 → 10000 vs 2500. Window 내부도 제곱 연산한다.

### CLIP (p.38–48)
강사: 자연어의 감독하에 Visual Model 학습, 멀티모달의 중요한 기반. p.39 기존 수작업 Label 비용/어휘 제한/새 Task 재학습 문제. 인터넷 이미지+텍스트 활용, Contrastive Learning.
```mermaid
flowchart TD
 A["Image"] --> B["Image Encoder: ResNet 또는 ViT"]
 C["Text"] --> D["Text Transformer"]
 B --> E["Projection + Normalize"]
 D --> F["Projection + Normalize"]
 E --> G["Dot Product / Cosine Similarity"]
 F --> G
 G --> H["Similarity Matrix + Temperature"]
 H --> I["Softmax + CE: Image→Text / Text→Image"]
 I --> J["평균 Loss → Encoder 및 Projection 학습"]
```
p.41: Projection은 공통 공간으로 벡터 변환, Dot Product는 유사도 계산. 단위 벡터 내적=cosine. Positive pair는 대응하는 이미지/문장, Negative는 대응하지 않는 쌍(반대 의미일 필요 없음).
p.43 InfoNCE: 올바른 쌍의 대각선 유사도가 다른 쌍보다 높아지게 양방향 CE 평균. −log(P)는 낮은 정답 확률에 큰 페널티.
p.44–45: Prompt engineering(예: dog → A photo of a dog)으로 문맥/모호성 개선, 여러 Prompt embedding을 ensemble. 별도 Weight 학습 없이 정확도 개선. 강의 p.44 ImageNet 약 1.3%p, p.45 prompt+ensemble 효과(실험 조건별 차이).
p.47: Zero-shot CLIP은 4-shot linear probe와 비슷한 평균 성능을 보인 실험. 1–2개 샘플로 학습하면 overfit 가능.
| 방식 | Backbone | Head/추론 |
|---|---|---|
| Zero-shot | 고정 | Prompt와 이미지의 유사도, 추가 학습 없음 |
| Linear Probe | 고정 | 새로운 Linear Head만 학습 |
| Full Fine-tuning | 업데이트 | Head도 학습 |
Linear probing은 사전학습 Feature 자체의 유용성을 평가하고 새로운 분류에 저비용 적용. 예: 스마트폰 정상/스크래치/찍힘 Linear(768,3).
p.48: Distribution Shift(사진→그림/스케치/새 환경)에도 기존 supervised ImageNet 모델보다 robust한 실험. 정확도 수치는 별도 원본 그래프 참조.

### DINO (p.50–57)
Self-Distillation with No Labels. 강사: 사람이 붙인 Label 없이 이미지 자체에서 특징 추출, Segmentation에 활용. AI 보충: 본래 목적은 범용 표현 학습, attention에서 객체 경계가 나타나는 것이 완전한 segmentation을 의미하지 않음. 관심 객체/배경은 Task에 따라 달라짐.
```mermaid
flowchart TD
 A["같은 원본 이미지"] --> B["Global crops"]
 A --> C["Global + Local crops"]
 B --> D["Teacher"]
 C --> E["Student"]
 D --> F["Centering + 낮은 Temperature Softmax"]
 E --> G["Softmax"]
 F --> H["Cross Entropy"]
 G --> H
 H --> I["Backpropagation: Student만"]
 I --> J["Student Weight"]
 J --> K["EMA"]
 K --> D
 F -. "Stop Gradient" .-> H
```
Teacher는 Student 복제에서 시작, 동일 구조의 천천히 변하는 자기 자신. Teacher는 global view, Student는 global/local view. 동일 이미지의 다른 view에서 일관된 출력을 학습. 사람이 이름을 지정하지 않아도 비슷한 Feature끼리 semantic cluster를 형성할 수 있다(명시적 clustering 알고리즘 아님).
EMA(지수이동평균): 기존 값과 새 값을 가중평균하여 점진적으로 업데이트. W_t←m W_t+(1−m)W_s. m은 초기 .996에서 1에 가까워지는 schedule, 후반 Teacher 안정화. Weight 자체가 1이 되는 것이 아님.
Centering: Teacher Logit에서 배치 출력 이동평균 c를 빼 편중 완화. c←m_c c+(1−m_c)mean(z_t). 예: [10,4,2]−[8,2,1]=[2,2,1]. Sharpening은 낮은 Temperature로 균일한 출력 붕괴 방지. Teacher P_t=softmax((z_t−c)/τ_t), Student P_s=softmax(z_s/τ_s). 두 종류의 Collapse(한 차원 집중 또는 균일/상수 출력)를 방지하기 위한 조합.
p.56 CE=−Σ P_t log P_s. Teacher 분포를 닮도록 Student Weight 업데이트(출력 확률 직접 수정 아님). p.57 Stop Gradient: **Student는 Loss/Backprop으로만 직접 학습, Teacher는 EMA로만 Weight 업데이트.** Teacher softmax 출력은 고양이라는 사람이 정한 클래스 확률이 아니다.

## 4. 실습 코드 및 실행 방법 — 02_ViT_CIFAR10
강사/수강자 강조: pretrained 모델 호출이 아니라 아키텍처 직접 설계. DataLoader는 Batch 단위 묶음 개념만; Attention.forward 최우선, Transformer.forward Skip, ViT.forward 전체 흐름 중요. Testing은 결과만 확인. 실제 notebook 전체 설정/ViT.forward 원문은 이 기록에서 확인하지 못했으며 아래 Shape는 명시적 예시이다.

실행: Anaconda Prompt에서 `conda activate env_aias_test`, Workspace로 이동 후 `jupyter lab`, 원본 [02_ViT_CIFAR10.ipynb](../Workspace/02_ViT_CIFAR10.ipynb) 셀 순차 실행. CIFAR10 데이터 경로 등은 notebook 설정에 맞춘다. 제공된 코드 발췌는 독립 실행용 전체 notebook이 아님.

### Dataset / DataLoader
```python
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
```
이미지와 Label을 Batch 단위로 공급한다.

### PreNorm 및 FeedForward
```python
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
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
```
원래 주석은 GELU이나 실제 코드 ReLU. MLP=Multi-Layer Perceptron, 활성화 함수 자체가 아님. 두 Dropout은 확장 특징과 최종 변환 특징 각각에 적용, 무작위로 0 처리하여 과적합 완화(불필요한 특징을 선별하는 것이 아님). eval 시 비활성. self.net은 연산 객체, self.net(x)는 출력. 예시 (64,65,256)→(64,65,512)→(64,65,256). 각 Token 독립적으로 특징 변환.

### Attention 전체 코드 — 최우선
```python
class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.last_attn = None
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = self.attend(dots)
        self.last_attn = attn.detach()
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)
```
실습 발췌(주석 정리); nn, einsum, rearrange는 원본 import 사용.
- inner_dim=heads×dim_head; Head가 여러 개면 차원이 동일해도 Projection으로 재조합. 하나이고 dim_head==dim이면 이 구현은 Identity 선택. Head 하나여도 Projection 가능. Identity는 forward에서 동일 호출을 유지하며 값을 그대로 전달.
- self.scale=dim_head**−0.5=1/√d; d=64이면 .125. 내적 크기 증가로 Softmax 포화를 막기 위한 고정 계수.
- dim=-1은 마지막 축(4차원에서는 3번), dim=1은 Head 축. Sequence Length N은 CLS 포함 Token 수. 각 Query의 Key 전체에 대한 참고 비율 합=1.
- QKV Linear는 값 변환, chunk는 3개 분할. rearrange는 값 변경 없이 차원 재배치; h 지정하면 d 추론. map은 Q/K/V 각각 동일 규칙 적용.
- einsum 첫 줄: i Query, j Key, d를 합산하여 N×N 관계 점수. 두 번째: j를 합산하여 V 가중합. Head별 모든 Token을 본다(패치를 Head로 나누는 것이 아님).
- detach는 저장된 attention map을 gradient graph에서 분리; 실제 out 계산의 attn은 그대로 Gradient 유지.
```mermaid
flowchart TD
 A["Input (B,N,D)"] --> B["Linear to_qkv"]
 B --> C["chunk: Q,K,V 각각 (B,N,h*d)"]
 C --> D["rearrange: (B,h,N,d)"]
 D --> E["einsum QKᵀ × scale"]
 E --> F["Score (B,h,N,N)"]
 F --> G["Softmax 마지막 축"]
 G --> H["Attention Map"]
 H --> I["einsum with V: (B,h,N,d)"]
 H --> J["detach: 시각화용"]
 I --> K["Concat: (B,N,h*d)"]
 K --> L["Output Projection"]
 L --> M["Output (B,N,D)"]
```
예시 B=64,N=65,D=256,h=4,d=64(실제 notebook 설정이라고 단정하지 않음).
| 연산 | Shape |
|---|---|
| Input | (64,65,256) |
| QKV 전체 | (64,65,768) |
| Q/K/V 각각 | (64,65,256) |
| Head 분리 | (64,4,65,64) |
| QK score | (64,4,65,65) |
| Softmax | (64,4,65,65) |
| V 가중합 | (64,4,65,64) |
| Head 결합 | (64,65,256) |
| Output Projection | (64,65,256) |

### Transformer — Skip Connection
```python
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x
```
두 +x가 Skip Connection, 각 Block에 2개. 입력과 출력 Shape 동일. 두 번째 skip은 첫 번째 Add 이후의 x를 사용. PreNorm은 각 Token의 embedding 차원 정규화.
### ViT.forward — 전체 모델 개요
수강자 중요 지정. 실제 구현 전체는 붙여넣지 않았으므로 아래는 개념 흐름이며 원본과 대조 필요.
```mermaid
flowchart TD
 A["Image"] --> B["Patch Embedding"]
 B --> C["CLS 추가, Position Embedding"]
 C --> D["Transformer.forward"]
 D --> E["Attention.forward + Skip"]
 E --> F["FFN + Skip"]
 F --> G["Depth 반복"]
 G --> H["CLS 추출 또는 Pooling"]
 H --> I["Linear Classification Head"]
 I --> J["CIFAR10 Logits"]
```
Training: logits→CE→backprop→optimizer step. Testing: Accuracy/Test Loss 등 결과 중심(실측 미제공). ResNet 실습은 CNN 구조, ViT 실습은 Transformer 구조로 동일 CIFAR10 분류 목적.

## 5. 교육 중 질문 및 답변 — 오개념 교정
- Q. CLS 생성 기준? A. 학습 가능한 초기 벡터, 이미지별 출력은 attention으로 달라짐.
- Q. Head가 Patch 그룹인가? A. 모든 Patch를 각각 다른 QKV Weight로 바라보고, head 출력 concat 후 projection.
- Q. MLP가 활성화 함수인가? A. Linear, activation, dropout 등을 포함하는 블록.
- Q. Dropout은 불필요한 특징 제거? A. 무작위 비활성화로 특정 특징 의존을 줄임.
- Q. Softmax 결과가 Backbone 출력? A. Attention softmax는 참고 비율, V 가중합 이후 실수 Feature. Classification softmax는 클래스 확률.
- Q. CNN은 이진 분류, ViT는 다중 분류? A. Backbone과 Task를 혼동한 것.
- Q. Swin Window는 어떻게 선택? A. 사전 설정 크기로 규칙적 분할; 중요도는 학습.
- Q. Patch Merging에서 C는 kernel 수? A. Token embedding 차원.
- Q. Hard에서 CE 결과를 one-hot? A. 순서 반대: Teacher argmax/one-hot을 target으로 CE.
- Q. CLIP 대조학습은 반대 의미만? A. 대응 여부를 비교, 반대 의미일 필요 없음.
- Q. Linear Probe는 왜? A. 기존 Feature 유용성 평가 및 적은 비용의 Task 적응.
- Q. DINO는 Teacher가 어떻게 존재? A. Student 복제 후 EMA로 천천히 갱신.
- Q. DINO의 출력은 고양이 라벨? A. 이름 없는 출력 분포/표현이며 유사 Feature 군집 가능.
- Q. EMA가 1에 가까워지는 이유? A. Momentum 계수 증가로 Teacher의 변화량 감소.
- Q. Projection은? A. 학습 Weight로 기존 벡터 값 재조합.
- Q. -0.5? A. 제곱근 역수. -1 Softmax dim은 마지막 축.

## 6. 실무 적용 및 성능 분석 (AI 보충)
QKV/output/FFN Linear는 행렬곱. Attention score 및 V 가중합은 Token 수에 대해 제곱 복잡도; score tensor B×h×N×N 메모리. rearrange는 view 가능 여부 및 layout에 따라 복사 발생 가능. last_attn.detach()도 저장 메모리는 유지(gradient graph 분리와 메모리 해제는 다름). Swin은 고정 Window로 score 복잡도를 줄이며 Patch Merging으로 해상도 감소. 실제 CPU/GPU/NPU 속도는 kernel 구현, layout, memory bandwidth 등에 따라 검증 필요.

## 7. 복습 우선순위 및 다음 단계
1. 모델 계열 Flow Chart / Backbone→Head Flow Chart / Feature Shape 표.
2. ViT p.10 Encoder 한 턴 및 CLS 역할.
3. DeiT Soft/Hard, Swin Window/Shift/Hierarchy, CLIP −log(P)/Zero-shot, DINO EMA/Centering/Sharpening/Stop Gradient.
4. Attention.forward 전체 코드와 Shape, Transformer.forward 두 skip, ViT.forward 실제 notebook 대조.
5. Testing은 결과만. DETR/U-Net 등 이후 실습은 본 기록 범위 밖.
