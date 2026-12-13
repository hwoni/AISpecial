# 꼭 외우기

## ONDEVICE

### Basic Quantization · 실습 1 (Linear Quantization)

주어진 `scale`로 나누기 → 반올림 → `int8` 변환 → `zero_point` 더하기 → 정수 범위로 clamp. `get_quantized_range()`의 반환 순서는 `(min, max)`다.

```python
import torch


def get_quantized_range(bitwidth):
    quantized_min = -(1 << (bitwidth - 1))
    quantized_max = (1 << (bitwidth - 1)) - 1
    return quantized_min, quantized_max


def linear_quantize(fp_tensor, bitwidth, scale, zero_point, dtype=torch.int8):
    scaled_tensor = fp_tensor / scale
    rounded_tensor = scaled_tensor.round()
    rounded_tensor = rounded_tensor.to(dtype)
    shifted_tensor = rounded_tensor + zero_point

    quantized_min, quantized_max = get_quantized_range(bitwidth)
    quantized_tensor = shifted_tensor.clamp_(quantized_min, quantized_max)
    return quantized_tensor
```

### Basic Quantization · 실습 2 (Scale / Zero Point)

실수 범위의 폭 ÷ 정수 범위의 폭 → `scale`. 정수 최솟값 − 실수 최솟값 ÷ `scale` → `zero_point`.

**실습 1–2 연결:** `linear_quantize_feature(x, bitwidth)` → `get_quantization_scale_and_zero_point(x, bitwidth)`로 `(scale, zero_point)` 계산 → 실습 1의 `linear_quantize()` 호출 → `(quantized_tensor, scale, zero_point)` 반환.

```python
def get_quantization_scale_and_zero_point(fp_tensor, bitwidth):
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    fp_max = fp_tensor.max().item()
    fp_min = fp_tensor.min().item()

    scale = (fp_max - fp_min) / (quantized_max - quantized_min)
    zero_point = quantized_min - fp_min / scale

    if zero_point < quantized_min:
        zero_point = quantized_min
    elif zero_point > quantized_max:
        zero_point = quantized_max
    else:
        zero_point = round(zero_point)

    return scale, int(zero_point)


def linear_quantize_feature(fp_tensor, bitwidth):
    scale, zero_point = get_quantization_scale_and_zero_point(fp_tensor, bitwidth)
    quantized_tensor = linear_quantize(fp_tensor, bitwidth, scale, zero_point)
    return quantized_tensor, scale, zero_point
```

교안 실습용 코드입니다. 상수 텐서에서는 `scale=0`이 되고, 큰 값은 `clamp_` 전에 `int8` 범위를 벗어날 수 있습니다.

[실습 노트북](ONDEVICE/hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb) · [Day 1 복습 노트](ONDEVICE/1day_Quantization_test.md)

### Basic Quantization · 실습 3 (FC)

이미지 분류용 CNN에서 Conv나 FC 같은 레이어의 학습된 가중치를 양자화할 수 있다. 이 실습에서는 특징을 클래스 점수로 바꾸는 마지막 FC(완전연결층)를 예로, 양자화된 입력과 가중치로 계산하고 출력도 다시 양자화한다.

**암기 4번. FC의 양자화 대상** — 입력 activation(`input_scale`), 레이어 weight(`weight_scale`), 출력 activation(`output_scale`) 세 가지를 모두 양자화한다. 양자화된 입력과 가중치로 FC를 계산하고, 그 결과를 출력 activation 기준으로 재양자화한다.

**암기 흐름:** 양자화된 입력·가중치와 보정된 bias로 `F.linear()` → 출력 채널별 `weight_scale`을 `(1, out_channels)`로 맞춤 → `input_scale * weight_scale / output_scale`을 곱함 → `output_zero_point`를 더함 → 반올림 → 범위 제한 → `int8`.

```python
def quantized_linear(
    input, weight, bias, feature_bitwidth, weight_bitwidth,
    input_zero_point, output_zero_point,
    input_scale, weight_scale, output_scale,
):
    # bias에 입력 zero point 보정이 미리 적용되어 있다.
    if input.device.type == "cpu":
        output = torch.nn.functional.linear(
            input.to(torch.int32), weight.to(torch.int32), bias
        )
    else:
        float_bias = bias.float() if bias is not None else None
        output = torch.nn.functional.linear(input.float(), weight.float(), float_bias)

    weight_scale = weight_scale.flatten().view(1, -1)
    output = output.float()

    output = output * (input_scale * weight_scale / output_scale)  # 중요
    output = output + output_zero_point  # 중요

    output = output.round().clamp(*get_quantized_range(feature_bitwidth)).to(torch.int8)
    return output
```

`input_scale * weight_scale`은 FC 누산값을 실수 단위로 옮기고, `/ output_scale`은 다시 출력 정수 단위로 옮긴다. `view(1, -1)`은 출력 `(batch, out_channels)`의 각 열에 해당 가중치 scale을 적용하기 위한 shape이다.

[실습 노트북](ONDEVICE/hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb)

### Basic Quantization · 실습 4 (Non-Uniform 양자화 · K-means)

비슷한 가중치를 `2 ** bitwidth`개의 그룹으로 묶고 각 값을 해당 그룹의 대표값으로 바꾼다. 대표값 사이의 간격은 달라질 수 있다.

**암기 흐름:** 가중치를 `(N, 1)`로 펼침 → `2 ** bitwidth`개 그룹으로 분류 → `centroids[labels]`로 각 가중치의 대표값을 선택 → 원래 shape로 복원해 입력 텐서에 반영 → `codebook` 반환.

아래 코드는 교안 앞 셀의 `KMeans`를 사용한다.

```python
from collections import namedtuple

Codebook = namedtuple("Codebook", ["centroids", "labels"])


def k_means_quantize(fp32_tensor: torch.Tensor, bitwidth=4, codebook=None):
    if codebook is None:
        # 중요
        n_clusters = 2 ** bitwidth
        kmeans = KMeans(n_clusters=n_clusters, mode="euclidean", verbose=0)
        labels = kmeans.fit_predict(fp32_tensor.view(-1, 1)).to(torch.long)
        centroids = kmeans.centroids.to(torch.float).view(-1)
        codebook = Codebook(centroids, labels)

    # 중요
    quantized_tensor = codebook.centroids[codebook.labels]
    fp32_tensor.set_(quantized_tensor.view_as(fp32_tensor))
    return codebook
```

**두 빈칸:** `2 ** bitwidth`로 대표값 개수를 정하고, `codebook.centroids[codebook.labels]`로 코드북을 디코딩한다. 예를 들어 2비트이면 대표값이 4개다. 교안의 텐서는 대표값으로 바뀐 뒤에도 FP32이며, 실제 저비트 저장에는 대표값 표와 압축된 인덱스가 필요하다.

[실습 노트북](ONDEVICE/hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb)

### Basic Quantization · 실습 5 (K-means 기반 QAT)

실습 4의 K-means 방식으로 가중치를 먼저 양자화한 뒤, 실습 5에서는 대표값으로 맞춘 가중치로 forward를 수행하며 모델을 추가 학습한다. 이 교안에서는 그룹 번호(`labels`)를 고정하고, 학습 중 바뀐 가중치에 맞춰 대표값(`centroids`)을 갱신한다.

**암기 흐름:** 양자화된 가중치로 forward → loss → backward → `optimizer.step()` → 같은 그룹의 갱신된 가중치 평균으로 대표값 갱신 → 새 대표값을 가중치에 적용 → 다음 배치.

```python
def update_codebook(fp32_tensor: torch.Tensor, codebook: Codebook):
    n_clusters = codebook.centroids.numel()
    fp32_tensor = fp32_tensor.view(-1)

    for k in range(n_clusters):
        # 중요
        codebook.centroids[k] = fp32_tensor[codebook.labels == k].mean()
```

`codebook.labels == k`는 k번 그룹의 가중치만 고르는 마스크다. 예를 들어 같은 그룹의 가중치가 학습 후 `0.28`, `0.34`가 되면 새 대표값은 `0.31`이다. 함수는 `centroids`를 제자리에서 갱신한다.

[실습 노트북](ONDEVICE/hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb)

### 교안 3 · Knowledge Distillation · 실습 1 (Response-based KD)

큰 모델(Teacher)의 예측 결과를 작은 모델(Student)의 추가 학습 신호로 사용한다. 같은 이미지를 두 모델에 넣고, Student가 **Teacher의 예측 분포**와 **실제 정답**을 함께 배우도록 한다. Teacher의 forward는 `torch.no_grad()`로 감싸고, Student 파라미터만 업데이트한다.

**암기 흐름:** Teacher·Student logits 계산 → 각각 `T`로 나누고 softmax → `KL(Teacher || Student) × T²` → Student 원본 logits와 정답으로 CE → 두 loss를 가중합 → Student 업데이트.


**중요 · 작성 순서대로 다시 확인**

| 위치 | 작성한 코드에서 보완할 부분 |
|---|---|
| Scheduler·반복문 | `train_laoder` → `train_loader`, `epcoh` → `epoch`. |
| Teacher·Student forward | 처음 초안에서 Teacher 호출이 물음표였고 Student 호출이 비어 있었다. 다시 쓴 코드에서는 두 호출을 채웠고, `student_lotits`만 `student_logits`로 고치면 된다. |
| Teacher·Student 확률 | 처음 초안에서는 두 줄이 비어 있었다. 다시 쓴 `softmax(logits / T, dim=-1)` 두 줄은 맞다. |
| **Soft target loss (KL)** | 처음 초안에서 비어 있었고, 다시 쓴 코드에서는 `student.prob` → `student_prob`, `dim=1`을 `torch.sum()`의 인자로 옮긴다. 클래스 합 → 배치 평균 → `T ** 2`를 곱한다. |
| **Label loss (CE)** | 처음 초안에서 비어 있었고, 다시 쓴 `ce_loss(soft_targets, labels)`는 `ce_loss(student_logits, labels)`로 수정한다. |
| 두 loss의 가중합 | 처음 초안에서는 비어 있었다. 다시 쓴 가중합은 맞다. |
| 배치 마무리 | 다시 쓴 코드는 가중합에서 끝났다. 이어서 `loss.backward()` → `optimizer.step()` → `scheduler.step()` → `running_loss += loss.item()`을 같은 배치 안에서 실행한다. |

```python
import torch
from torch import nn, optim


def train_knowledge_distillation(
    teacher, student, train_loader, epochs, learning_rate, T,
    soft_target_loss_weight, ce_loss_weight,
):
    ce_loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs * len(train_loader)
    )

    teacher.eval()
    student.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.cuda(), labels.cuda()
            optimizer.zero_grad()

            # 중요: 먼저 두 모델의 logits을 구한다.
            with torch.no_grad():
                teacher_logits = teacher(inputs)
            student_logits = student(inputs)

            # 중요: 두 모델 모두 logits을 T로 나눈 뒤 softmax.
            soft_targets = nn.functional.softmax(teacher_logits / T, dim=-1)
            student_prob = nn.functional.softmax(student_logits / T, dim=-1)

            # 중요: 클래스 축으로 합하고, 배치 평균을 내고, T²를 곱한다.
            soft_targets_loss = torch.sum(
                soft_targets * (soft_targets.log() - student_prob.log()), dim=1
            ).mean() * (T ** 2)

            # 중요: CE에는 Student의 원본 logits을 넣는다.
            label_loss = ce_loss(student_logits, labels)
            # 중요: KL과 CE를 가중합한다.
            loss = (
                soft_target_loss_weight * soft_targets_loss
                + ce_loss_weight * label_loss
            )

            # 중요: Student 업데이트와 배치 loss 누적까지 이어서 쓴다.
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader)}")
```

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/3.%20%5BAVD%5D%20Knowledge%20Distillation_answer.ipynb)

### 교안 3 · Knowledge Distillation · 실습 2 (Cosine KD)

Teacher와 Student에 같은 이미지를 넣는다. **비교 기준은 중간 특징 벡터의 방향(Cosine Similarity)**이다. Teacher의 logits은 버리고, Student의 logits은 실제 정답과 비교하는 CE에 쓴다. 실습 1은 최종 예측 확률을 KL로 비교했고, 실습 2는 중간 특징을 CosineEmbeddingLoss로 비교한다.

**암기 흐름:** Teacher 특징은 `no_grad()`로 추출 → Student logits·특징 추출 → 샘플마다 `+1`인 타깃으로 cosine loss 계산 → Student logits으로 CE 계산 → 두 loss를 가중합해 Student 업데이트.

```python
def train_cosine_loss(teacher,
                      student,
                      train_loader,
                      epochs,
                      learning_rate,
                      hidden_rep_loss_weight,
                      ce_loss_weight):
    ce_loss = nn.CrossEntropyLoss()
    cosine_loss = nn.CosineEmbeddingLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * len(train_loader))

    teacher.eval()
    student.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.cuda(), labels.cuda()

            optimizer.zero_grad()

            # 중요: Teacher의 중간 특징만 가져온다.
            with torch.no_grad():
                _, teacher_hidden_representation = teacher(inputs)

            # 중요: Student의 logits과 중간 특징을 모두 가져온다.
            student_logits, student_hidden_representation = student(inputs)

            # 중요: 같은 이미지의 두 특징이 가까워지도록 target을 +1로 둔다.
            hidden_rep_loss = cosine_loss(
                student_hidden_representation,
                teacher_hidden_representation,
                target=torch.ones(inputs.size(0)).cuda(),
            )

            # 중요: CE에는 Student의 원본 logits을 넣는다.
            label_loss = ce_loss(student_logits, labels)

            # 중요: 특징 정렬 loss와 정답 분류 loss를 가중합한다.
            loss = hidden_rep_loss_weight * hidden_rep_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader)}")
```

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/3.%20%5BAVD%5D%20Knowledge%20Distillation_answer.ipynb)

### 교안 3 · Knowledge Distillation · 실습 3 (Hint-based KD · MSE)

실습 2의 연장선으로 Teacher와 Student의 중간 특징을 비교한다. **비교 기준은 feature map의 각 채널·공간 위치에 있는 값**이다. Student 쪽 regressor로 Teacher의 feature map과 shape를 맞춘 뒤, 위치별 값의 차이를 제곱해 평균을 낸다(MSE).

**암기 흐름:** Teacher feature map을 `no_grad()`로 추출 → Student logits과 regressor를 거친 feature map 받기 → 두 feature map의 MSE 계산 → Student 원본 logits으로 CE 계산 → 두 loss를 가중합해 Student 업데이트.

```python
def train_mse_loss(teacher,
                   student,
                   train_loader,
                   epochs,
                   learning_rate,
                   feature_map_weight,
                   ce_loss_weight):
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * len(train_loader))

    teacher.eval()
    student.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.cuda(), labels.cuda()

            optimizer.zero_grad()

            # 중요: Teacher의 중간 feature map을 꺼낸다.
            with torch.no_grad():
                _, teacher_feature_map = teacher(inputs)

            # 중요: Student의 logits과 regressor를 통과한 feature map을 받는다.
            student_logits, regressor_feature_map = student(inputs)

            # 중요: 같은 위치의 feature map 값을 MSE로 비교한다.
            hidden_rep_loss = mse_loss(regressor_feature_map, teacher_feature_map)

            # 중요: CE는 Student의 원본 logits으로 구한다.
            label_loss = ce_loss(student_logits, labels)

            # 중요: feature map MSE와 정답 CE를 가중합한다.
            loss = feature_map_weight * hidden_rep_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader)}")
```

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/3.%20%5BAVD%5D%20Knowledge%20Distillation_answer.ipynb)

### 교안 4 · KV Cache Pruning

모델이 답을 생성하는 동안 이전 토큰에서 계산해 둔 **Key·Value 캐시**의 크기를 줄이는 기법이다. 중요도가 낮은 토큰의 K·V를 캐시에서 제거하고, 앞으로 사용할 K·V를 남긴다.

#### 실습 1 · KV Cache 메모리 계산

캐시에 토큰이 `seq_len`개 남아 있을 때 필요한 K·V 텐서의 총 바이트 수를 계산한다.

**암기 공식:** `2(K와 V) × batch_size × n_layers × n_kv_heads × seq_len × head_dim × dtype_bytes`.

```python
def kv_cache_bytes(config, seq_len, batch_size=1, dtype_bytes=2):
    n_layers = config.num_hidden_layers
    n_kv_heads = config.num_key_value_heads

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads

    # 중요: Key와 Value를 모두 저장하므로 2를 곱한다.
    total_bytes = (
        2 * batch_size * n_layers * n_kv_heads * seq_len * head_dim * dtype_bytes
    )
    return total_bytes
```

캐시 용량에는 Query head 수 대신 **KV head 수**를 쓴다. Query head 수는 `head_dim`이 config에 없을 때 `hidden_size // num_attention_heads`로 구하는 데 사용한다. FP16/BF16은 원소당 2바이트, FP32는 4바이트다.

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/4.%20%5BAVD%5D%20KV%20Cache%20Pruning%20answer.ipynb)

#### 실습 2 · H2O (Heavy-Hitter Oracle)

전체 Query가 각 과거 Key 토큰에 준 attention을 합산해, 누적 점수가 큰 토큰의 K·V를 남긴다. 캐시 예산의 절반(`budget // 2`)은 최근 토큰에 배정하고, 남은 자리는 누적 점수가 높은 과거 토큰에 배정한다.

**암기 흐름:** 예산을 정수로 반 나누기 → **`dim=-2`로 Query 축을 합쳐 Key별 점수만 남기기** → 최근 토큰의 점수를 `inf`로 올려 우선 보존.

```python
def h2o_score(attn_kv, layer, budget):
    recent_size = budget // 2

    # 중요: [B, H, Q, K]에서 Q(-2)를 합산해 [B, H, K]를 만든다.
    scores = attn_kv.sum(dim=-2)

    # 중요: 마지막 recent_size개 Key가 선택되도록 점수를 올린다.
    scores[..., -recent_size:] = float("inf")
    return scores
```

`dim=-1`은 Key 축이고, `dim=-2`는 Query 축이다. **결과에 Key별 점수가 필요하므로 Query 축을 합산한다.** 예를 들어 `budget=8`이면 최근 4개를 먼저 남긴다. 이 함수는 점수를 반환하고, 캐시에 남길 토큰의 선택은 호출하는 쪽에서 한다.

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/4.%20%5BAVD%5D%20KV%20Cache%20Pruning%20answer.ipynb)

#### 실습 3 · SnapKV

프롬프트의 끝쪽 Query가 어떤 과거 Key를 중요하게 봤는지 계산한다. H2O는 전체 Query의 attention을 합산하고, SnapKV는 마지막 `w`개 Query의 attention만 합산한 뒤 각 Key 주변의 최대 점수를 반영한다.

**암기 흐름:** 최신 Q는 `sum` → 주변 K는 `max` → 마지막 K는 `inf`.

```python
def snapkv_score(attn_kv, layer, budget, window=32, kernel=7):
    B, H, Q, K = attn_kv.shape
    w = min(window, Q)

    # 중요: 마지막 Q w개를 합산해 각 K의 점수를 구한다.
    scores = attn_kv[:, :, -w:, :].sum(dim=2)

    half = kernel // 2
    pooled_scores = scores.clone()

    for j in range(K):
        start = max(0, j - half)
        end = min(K, j + half + 1)

        # 중요: K 위치 j 주변에서 가장 큰 점수를 가져온다.
        pooled_scores[:, :, j] = scores[:, :, start:end].max(dim=-1).values

    scores = pooled_scores

    # 중요: 마지막 K w개는 점수를 inf로 올려 우선 보존한다.
    scores[:, :, -w:] = float("inf")
    return scores
```

- **Q축 슬라이스:** `-w:`는 마지막 Q `w`개를 고른다. `[B, H, w, K]`에서 `sum(dim=2)`를 하면 `[B, H, K]`가 된다.
- **K축 pooling:** `kernel=7`이면 앞 3개, 자기 자신, 뒤 3개의 점수 중 최댓값을 쓴다. 캐시 양끝에서는 범위를 잘라낸다.

[교안 정답 노트북](ONDEVICE/hands_on/Practice_materials/4.%20%5BAVD%5D%20KV%20Cache%20Pruning%20answer.ipynb)

### 교안 5 · Weight Pruning

#### 실습 2 · Wanda용 입력 채널별 activation norm

`x.t()` 뒤의 입력 `x`는 `(입력 채널, 펼친 배치·토큰)`이다. `dim=1`로 채널별 제곱합을 구해 누적하고, 수집이 끝나면 `sqrt_()`를 적용한다.

```python
# 중요: x는 float32이며, 입력 채널마다 배치·토큰 축의 L2 제곱합을 구한다.
activation_norm = torch.norm(x, p=2, dim=1) ** 2
```

#### 실습 3 · Wanda Pruning

실습 2에서 구한 **입력 채널별 norm**을 `abs(W)`의 같은 입력 채널 열에 곱해 중요도를 계산한다. `W`의 shape는 `(출력 채널, 입력 채널)`이다. 중요도가 낮은 가중치를 **출력 채널마다 같은 목표 비율로** 0으로 만든다.

**암기 흐름:** `abs(W) * input_feat[n]` → `kthvalue(..., dim=1)`로 행별 기준값 계산 → `(row, 1)`로 바꿔 각 행의 모든 열에 비교 → `W.mul_(mask)`.

```python
@torch.no_grad()
def prune_wanda(model, sparsity, input_feat):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in n:
            W = m.weight.data
            row, col = W.shape
            num_zeros_per_row = round(col * sparsity)
            if num_zeros_per_row == 0:
                continue

            # 중요: 입력 채널 norm을 같은 열의 가중치에 곱한다.
            importance = W.abs() * input_feat[n]

            # 중요: dim=1(열 방향)에서 각 행의 기준값을 하나씩 찾는다.
            threshold = torch.kthvalue(importance, num_zeros_per_row, dim=1)[0]

            # 중요: (row,)를 (row, 1)로 바꿔 각 행의 모든 열과 비교한다.
            mask = importance > threshold.reshape(row, 1)
            W.mul_(mask)
```

`kthvalue()`는 순위가 1부터 시작하므로 제거할 수가 0이면 건너뛴다. 기준값과 같은 점수가 여러 개면 `>` 마스크에서 목표보다 더 많은 가중치가 제거될 수 있다.

[실습 노트북](ONDEVICE/hands_on/Practice_materials/5.%20%5BAVD%5D%20Speculative%20Decoding.ipynb)

## TIMESERIES

### 실습 1 · Training / Evaluation

*`암기 흐름*. 입력과 정답을 device로 이동 → 마지막 시점의 예측 선택 → MSE 계산 → 이전 gradient 초기화 → backward → 파라미터 업데이트. Eval은 같은 방식으로 예측과 MSE를 구하고, 배치별 loss를 모아 평균을 낸다.

교안 Training 셀의 빈칸 9개(Train 6개, Eval 3개)를 코드에 `# 중요로 표시했다. `nn, `optim, `torch, `device는 노트북 앞 셀에서 준비한다.

```python
def train(model, train_loader, test_loader):
    train_hist = []
    test_hist = []
    num_epochs = 10
    loss_fn = nn.MSELoss(reduction="mean")
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(num_epochs):
        total_train_loss = 0.0
        total_test_loss = 0.0

        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)  # 중요
            pred = model(batch_x)[:, -1, 0]  # 중요
            loss = loss_fn(pred, batch_y)  # 중요

            optimizer.zero_grad()  # 중요: 이전 배치의 gradient 초기화
            loss.backward()  # 중요: 현재 배치의 gradient 계산
            optimizer.step()  # 중요: 계산된 gradient로 파라미터 업데이트
            total_train_loss += loss.item()

        avg_loss = total_train_loss / len(train_loader)
        train_hist.append(avg_loss)

        model.eval()
        with torch.no_grad():
            for test_x, test_y in test_loader:
                test_x, test_y = test_x.to(device), test_y.to(device)  # 중요
                test_pred = model(test_x)[:, -1, 0]  # 중요
                test_loss = loss_fn(test_pred, test_y)  # 중요
                total_test_loss += test_loss.item()

        avg_test_loss = total_test_loss / len(test_loader)
        test_hist.append(avg_test_loss)

        print(
            f"Epoch {epoch + 1:2d}/{num_epochs} - "
            f"Training Loss: {avg_loss:.4f}, Test Loss: {avg_test_loss:.4f}"
        )
```

- `[:, -1, 0]은 배치 전체, 마지막 시점, 첫 번째 출력 특징을 골라 `(B, T, 1)을 정답과 같은 `(B,)로 만든다. 초안의 `[:, -1:0]은 시간축 슬라이스라 이 경우 빈 결과가 나온다.
- `loss_fn(pred, batch_y)는 예측과 정답의 MSE를 계산한다. `optimizer.zero_grad() → `loss.backward() → `optimizer.step() 순서를 배치마다 따라 쓴다.
- `train_hist로 이름을 통일하고, `with torch.no_grad(): 아래에 평가 배치 반복문을 들여쓴다.

### 전처리 · 시간순 분리 · 정규화 · Sliding Window

**암기 흐름**. 시간순으로 Train/Test 분리 → Train에만 `fit_transform()` → Test는 같은 scaler로 `transform()` → 과거 50일로 다음 1일의 시가 예측.

```
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

features, labels = [], []
for i in range(len(data_seq) - sequence_length):
    features.append(data_seq[i:i + sequence_length])
    labels.append(data_seq[i + sequence_length, 0])

X = torch.tensor(np.array(features), dtype=torch.float32)
y = torch.tensor(np.array(labels), dtype=torch.float32)
```

- `data_seq`는 정규화한 Train 또는 Test 배열이다. `X`는 `(N, 50, 1)`, `y`는 `(N,)`이다. 첫 샘플은 `X = data_seq[:50]`, `y = data_seq[50, 0]`이다.
- `shuffle=True`는 Train 윈도우의 순서만 섞는다. 윈도우 내부의 시간 순서는 유지된다. Test는 `shuffle=False`로 결과 순서를 보존한다.
- sklearn 지표는 `정답 → 예측` 순서다. 주가 단위로 평가하려면 예측과 정답을 모두 `inverse_transform()`으로 복원한 뒤 지표를 계산한다.

### 실습 2 · Test (RMSE/MAPE)

```python
rmse = np.sqrt(mean_squared_error(y_test, test_predictions))  # 중요
mape = mean_absolute_percentage_error(y_test, test_predictions)  # 중요
```

### 실습 3 · Conv1DModel / RNNModel

#### Conv1DModel

교안의 빈칸은 `in_channels=input_size`, `out_channels=hidden_size`, `Linear(hidden_size, 1)`의 입력 차원이다. `forward()`의 두 `transpose(1, 2)`도 함께 기억한다.

```python
class Conv1DModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(Conv1DModel, self).__init__()
        self.conv1d = nn.Conv1d(
            in_channels=input_size,  # 중요
            out_channels=hidden_size,  # 중요
            kernel_size=2,
            stride=1,
        )
        self.fc = nn.Linear(hidden_size, 1)  # 중요

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, 50, 1) → (B, 1, 50)
        x = self.conv1d(x)     # (B, 1, 50) → (B, H, 49)
        x = x.transpose(1, 2)  # (B, H, 49) → (B, 49, H)
        return self.fc(x)      # (B, 49, H) → (B, 49, 1)
```

Conv1D에는 채널이 두 번째 축이어야 하고, Linear는 마지막 축의 특징을 변환한다. 그래서 Conv1D 앞뒤에서 시간축과 채널축을 바꾼다.

#### RNNModel

교안의 빈칸은 RNN의 입력 특징 수·은닉 차원·레이어 수, Linear의 입력 차원, 그리고 `forward()`다.

```python
class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(
            input_size, hidden_size, num_layers, batch_first=True  # 중요
        )
        self.fc = nn.Linear(hidden_size, 1)  # 중요

    def forward(self, x):
        out, _ = self.rnn(x)  # 중요: (B, 50, 1) → (B, 50, H)
        return self.fc(out)   # 중요: (B, 50, H) → (B, 50, 1)
```

- `batch_first=True`이면 입력과 출력의 축 순서는 `(배치, 시간, 특징)`이다. RNN의 두 번째 반환값은 마지막 은닉 상태이고, 교안에서는 모든 시점의 출력 `out`을 Linear에 넣는다. LSTM 모델도 시점별 출력에 Linear를 적용한다.
- 실습 설정은 `input_size = X_train.shape[-1]`(1), `hidden_size = 64`, RNN의 `num_layers = 2`다. 두 모델 모두 학습·평가에서 `model(x)[:, -1, 0]`으로 마지막 시점의 예측을 골라 정답과 같은 `(B,)`로 맞춘다.

### 선택 실습 · Encoder–Decoder

**암기 흐름**. 과거 50일 → Encoder의 마지막 은닉 상태 `h` → Decoder가 하루씩 예측해 미래 10일을 만듦. 첫 입력은 마지막 실제 주가이고, 이후 입력은 직전 예측값이다. 교안의 TODO 4곳에 해당하는 코드에 `# 중요`를 표시했다.

```python
class EncoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(EncoderRNN, self).__init__()  # 중요
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)  # 중요

    def forward(self, x):
        _, h = self.rnn(x)  # 중요
        return h  # 중요


class DecoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(DecoderRNN, self).__init__()  # 중요
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)  # 중요
        self.fc = nn.Linear(hidden_size, input_size)  # 중요

    def forward(self, x, h):
        out, h = self.rnn(x, h)  # 중요
        out = self.fc(out)  # 중요
        return out, h  # 중요


class RNNRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(RNNRNN, self).__init__()
        self.encoder = EncoderRNN(input_size, hidden_size, num_layers)
        self.decoder = DecoderRNN(input_size, hidden_size, num_layers)

    def forward(self, source, target_len):
        h = self.encoder(source)
        predictions = []
        decoder_input = source[:, -1, :].unsqueeze(1)

        for _ in range(target_len):
            out, h = self.decoder(decoder_input, h)
            predictions.append(out.squeeze(1))
            decoder_input = out

        return torch.stack(predictions, dim=1)
```

- `h`는 입력을 읽으면서 갱신한 각 RNN 층의 은닉 상태다. 실습의 `num_layers=2`, `hidden_size=64`에서는 `h.shape == (2, B, 64)`다. Encoder는 이 상태만 반환한다.
- Decoder의 `out`은 이번에 예측한 주가 `(B, 1, 1)`다. 다음 호출에는 `out`을 새 입력으로, 갱신된 `h`를 은닉 상태로 각각 넘긴다. `out.squeeze(1)`으로 매번 `(B, 1)`을 저장하고, `stack(dim=1)`으로 최종 `(B, 10, 1)`을 만든다.

[시계열 실습 노트북](DATA/hands_on/3_4-ts-practice/ts_practice.ipynb) · [DATA 1일차 복습 노트](DATA/1day_practice.md)

## GRAPH

### 1. edge_index · 영화 ID 오프셋

`edge_index.shape == (2, E)`. `src`는 사용자, `dst`는 영화다. 사용자와 영화를 하나의 노드 테이블에 넣으므로 그래프를 만들 때 `movie_id + num_users`를 쓴다. 분리된 `item_features`에서 영화를 조회할 때는 `dst - num_users`로 되돌린다.

### 2. NGCF.forward() · 레이어별 특징 연결

**암기 흐름**. 초기 임베딩 `H0` 저장 → 각 레이어 호출 및 출력 저장 → 마지막 축인 특징 차원으로 연결 → 사용자와 영화 행을 분리. 교안의 빈칸 4줄에만 `# 중요`를 표시했다.

```python
class NGCF(nn.Module):
    # __init__에서 self.node_embeddings, self.layers, 노드 수를 정의한다.

    def forward(self, edge_index):
        node_features = self.node_embeddings.weight
        layer_outputs = [node_features]

        for layer in self.layers:
            node_features = layer(edge_index, node_features, self.num_users, self.num_items)  # 중요
            layer_outputs.append(node_features)

        final_features = torch.concat(layer_outputs, dim=-1)  # 중요
        user_features = final_features[:self.num_users]  # 중요
        item_features = final_features[self.num_users:]  # 중요
        return user_features, item_features
```

`layer_outputs`에 초기 임베딩도 들어간다. 각 출력은 `(전체 노드 수, 특징 수)`의 2차원 텐서이므로 `dim=-1`과 `dim=1`이 같다. 연결한 뒤에는 행을 사용자와 영화로 나눈다.

### 3. NGCFLayer.forward() · 정규화, 메시지, 집계

**암기 흐름**. 노드별 연결 수 `deg` → 엣지별 `norm` → 양방향 메시지 → **받는 노드 인덱스**에 합산 → 자기 특징 더하기 → LeakyReLU.

교안의 빈칸 4곳에 해당하는 줄만 표시했다. 마지막 빈칸은 영화 노드로 온 메시지와 영화 자신의 특징을 더하는 두 줄이다.

```python
class NGCFLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.W1 = nn.Linear(input_dim, output_dim)
        self.W2 = nn.Linear(input_dim, output_dim)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, edge_index, node_features, user_num, item_num):
        src, dst = edge_index  # src: 사용자, dst: 영화

        deg = torch.zeros(node_features.size(0), device=node_features.device)
        deg.index_add_(0, src, torch.ones_like(src, dtype=torch.float))
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        norm = 1.0 / torch.sqrt(deg[src] * deg[dst])  # 중요

        src_feat = node_features[src]
        dst_feat = node_features[dst]

        edge_messages_for_src = self.W1(dst_feat) + self.W2(src_feat * dst_feat)
        edge_messages_for_src *= norm.unsqueeze(1)

        edge_messages_for_dst = self.W1(src_feat) + self.W2(src_feat * dst_feat)  # 중요
        edge_messages_for_dst *= norm.unsqueeze(1)  # 중요

        aggregated_messages = edge_messages_for_src.new_zeros(
            (node_features.size(0), edge_messages_for_src.size(1))
        )
        aggregated_messages.index_add_(0, src, edge_messages_for_src)
        aggregated_messages[:user_num] += self.W1(node_features[:user_num])

        aggregated_messages.index_add_(0, dst, edge_messages_for_dst)  # 중요
        aggregated_messages[user_num:] += self.W1(node_features[user_num:])  # 중요

        return self.leaky_relu(aggregated_messages)
```

- `norm.unsqueeze(1)`로 `(E,)`를 `(E, 1)`로 바꾸면 엣지마다 메시지 벡터 전체에 같은 값을 곱한다.
- 영화 → 사용자는 `W1(dst_feat)`를 `src`에, 사용자 → 영화는 `W1(src_feat)`를 `dst`에 더한다. 자기 특징을 더할 때는 왼쪽과 오른쪽의 그룹 슬라이스가 같다.
- `index_add_()`는 제자리에서 누적한다. 교안의 사용자 집계 줄처럼 `index_add()`를 쓰는 경우 반환값을 대입해야 합산 결과가 반영된다.

### 4. BPR · Top-K 평가

- **BPR** · 사용자와 영화 임베딩의 내적으로 점수를 구한다. 핵심 loss는 `-F.logsigmoid(pos_scores - neg_scores).mean()`이며, 관측한 영화의 점수를 비교용 영화보다 높이는 방향으로 학습한다.
- **평가** · `scores = item_features @ user_emb` → `torch.topk(scores, k=k)`. `Recall@K = 적중 수 / 전체 정답 수`, `Precision@K = 적중 수 / K`. `NDCG@K`는 상위 순위의 적중에 더 큰 가중치를 준다.
- **NCF** · 사용자/영화 ID → 각각 Embedding → concat → MLP → 평점 예측 흐름을 기억한다.

[NGCF 실습 노트북](DATA/hands_on/7_8-recsys-practice/RecSys_GCF_practice.ipynb) · [NCF 실습 노트북](DATA/hands_on/7_8-recsys-practice/RecSys_NCF.ipynb)
