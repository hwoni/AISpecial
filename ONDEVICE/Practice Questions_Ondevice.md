# Practice Questions — ONDEVICE

> AI Specialist 인증시험 대비. 실제 기출이 아닌 실습 기반 변형 예상문제.
> 전체 시험 10문제 중 ONDEVICE 2~3문제 예상. 아래 5개 대문제는 대비용 문제은행이며 Q1~Q4 우선, Q5 보충.
> Import 및 skeleton 제공, 빈칸 1~여러 줄 작성. 각 소문항은 독립적으로 채점한다고 가정한다. 정답은 맨 아래에 분리했다. 코드의 전체 실행 검증은 하지 않았다.

## 0. Flow

```mermaid
flowchart TD
 A[Original FP Model] --> B[Quantization]
 B --> B1[Scale / Zero Point / Q-DQ]
 B1 --> B2[FC / Conv / K-means]
 B1 --> B3[AWQ / SmoothQuant / Rotation]
 A --> C[Pruning]
 C --> C1[Magnitude / Wanda]
 C --> C2[KV Cache / SnapKV]
 A --> D[Distillation]
 D --> D1[Response / Feature KD]
 A --> E[Inference Optimization]
 E --> E1[Draft / Verify / Accept]
```

| 문제 | 범위 | 우선순위 | 권장 시간 |
|---|---|---|---|
| Q1 | Basic Quantization | 최상 | 15분 |
| Q2 | Advanced Quantization | 최상 | 20분 |
| Q3 | Weight / KV Cache Pruning | 최상 | 20분 |
| Q4 | Knowledge Distillation | 최상 | 15분 |
| Q5 | Speculative Decoding | 보충 | 10분 |

실전 모의: 2문제라면 Q1~Q2 중 하나 + Q3~Q4 중 하나; 3문제라면 Quantization, Pruning, KD 각각 하나를 우선 가정. 공식 배분은 미확인.

## Q1. Basic Quantization

출처: AVD Basic Lab cells 27,36,58,66,88,99. 비대칭 signed affine 방식.

### Q1-1. Scale / Zero Point
요구사항: min/max 기반 scale과 zero point를 구하고 상수 텐서의 0 나눗셈을 방지한다.

```python
import torch
def get_scale_zp(x, bitwidth=8):
    qmin = -(2 ** (bitwidth - 1))
    qmax = 2 ** (bitwidth - 1) - 1
    fp_min, fp_max = x.min(), x.max()
    scale = ___  # (a)
    zero_point = ___  # (b) rounding + clamp
    return scale, zero_point, qmin, qmax
```

### Q1-2. Quantize / Dequantize
요구사항: scale, rounding, shift, clamp 순서. 정수 변환은 clamp 이후 수행한다.

```python
def quantize(x, scale, zp, qmin, qmax):
    scaled = ___  # (a)
    rounded = ___ # (b)
    shifted = ___ # (c)
    return shifted.clamp(qmin, qmax).to(torch.int8)

def dequantize(q, scale, zp):
    return ___ # (d)
```

### Q1-3. Quantized Linear / Conv의 출력 재양자화
acc는 이미 입력 zero point 보정 및 정수 누산/정수 bias 적용을 마친 결과이다. Linear acc=(B,O), Conv acc=(B,O,H,W), weight_scale=(O,). 채널별로 broadcasting한다.

```python
def requantize(acc, input_scale, weight_scale, output_scale, output_zp):
    shape = [1, -1] + [1] * (acc.ndim - 2)
    factor = ___ # (a) 채널별 유효 scale
    output = ___ # (b) scale 적용
    output = ___ # (c) output zero point 적용
    return output.round().clamp(-128,127).to(torch.int8)
```

### Q1-4. K-means Quantization / QAT centroid update
labels는 flatten된 weight에 대응하는 cluster index. 비어 있는 cluster는 유지한다.

```python
def decode_codebook(centroids, labels, original_shape, bitwidth):
    n_clusters = ___ # (a)
    assert len(centroids) == n_clusters
    quantized_tensor = ___ # (b)
    return quantized_tensor.reshape(original_shape)

@torch.no_grad()
def update_centroids(weight, centroids, labels):
    flat = weight.flatten()
    for k in range(centroids.numel()):
        mask = ___ # (c)
        if mask.any():
            centroids[k] = ___ # (d)
```

## Q2. Advanced Quantization

출처: AVD Advanced Lab cells 30,37,53,58,70.
pseudo_quantize_tensor는 양자화 후 역양자화된 float weight를 반환하는 제공 함수.

### Q2-1. AWQ 중요 채널 보호
W=(out_features,in_features), importance=(in_features,). 중요도 상위 1% 입력 채널을 확대하고 pseudo quantization 후 같은 채널을 원래 scale로 되돌린다.

```python
@torch.no_grad()
def protect_channels(W, importance, scale_factor, w_bit, q_group_size):
    W = W.clone()
    k = max(1, int(importance.numel() * 0.01))
    outlier_mask = ___ # (a)
    ___ # (b) 중요 weight 열 확대
    W = pseudo_quantize_tensor(W, w_bit, q_group_size)
    ___ # (c) 중요 weight 열 축소
    return W
```

### Q2-2. AWQ Grid Search
x=(B,S,I), W=(O,I). activation 절댓값 평균 기반 scale을 구한다. 후보별 원본 W를 유지하고 출력 MSE가 최소인 ratio를 선택한다.

```python
import torch.nn.functional as F
@torch.no_grad()
def search_awq(x, W, w_bit, q_group_size, n_grid=20):
    s_x = ___ # (a) 입력 채널별 mean absolute activation
    s_x = s_x.clamp_min(1e-5)
    ref = F.linear(x,W)
    best_loss, best_ratio = float("inf"), None
    for i in range(n_grid):
        ratio = i / n_grid
        scales = ___ # (b) activation 기반 power
        scales = scales / (scales.max()*scales.min()).sqrt()
        W_scaled = ___ # (c)
        Wq = pseudo_quantize_tensor(W_scaled.clone(), w_bit, q_group_size)
        Wq = ___ # (d) 역스케일
        out = F.linear(x,Wq)
        loss = ___ # (e)
        if loss < best_loss:
            best_loss, best_ratio = loss, ratio
    return best_ratio
```

### Q2-3. SmoothQuant
LayerNorm 출력과 Linear weight를 반대 방향으로 scaling해 원래 출력 보존. act_scales=(I,), 모든 FC의 입력 차원 I는 동일하다.

```python
@torch.no_grad()
def smooth_ln_fcs(ln, fcs, act_scales, alpha=0.5):
    weight_scales = torch.stack([fc.weight.abs().amax(dim=0) for fc in fcs])
    weight_scales = weight_scales.amax(dim=0).clamp_min(1e-5)
    act_scales = act_scales.clamp_min(1e-5)
    scales = ___ # (a)
    scales = scales.clamp_min(1e-5)
    ___ # (b) LayerNorm weight
    if ln.bias is not None:
        ___ # (c) LayerNorm bias
    for fc in fcs:
        ___ # (d) Linear weight
```

### Q2-4. Rotation-based Quantization
직교 R=(H,H), row-vector hidden state x'=x@R. PyTorch Linear 저장 방식 W=(O,I). bias는 없다고 가정한다.
embedding 출력도 회전하고 hidden을 입력받는 projection과 hidden을 출력하는 projection을 보정한다.

```python
def rotate_weights(embedding, W_in, W_out, R):
    embedding_rot = ___ # (a) (V,H)
    W_in_rot = ___ # (b) (O,H)
    W_out_rot = ___ # (c) (H,I)
    return embedding_rot, W_in_rot, W_out_rot
```

## Q3. Pruning (Weight + KV Cache)

출처: AVD Speculative Decoding cells 9,15,18; KV Cache Pruning cells 10,27.

### Q3-1. Magnitude Pruning
절댓값이 작은 weight를 제거한다. k=0은 처리된 상태이며 동점 시 초과 제거 허용.

```python
@torch.no_grad()
def prune_magnitude(W, sparsity):
    num_elements = ___ # (a)
    num_zeros = ___ # (b)
    if num_zeros == 0:
        return W
    importance = ___ # (c)
    threshold = ___ # (d) kthvalue
    mask = ___ # (e) 유지할 weight
    return W * mask
```

### Q3-2. Wanda Pruning
x=(B,S,I), W=(O,I). 입력 채널별 L2 norm을 구하고 row별 낮은 중요도를 제거한다. 동점은 없다고 가정한다.

```python
def activation_norm(x):
    x = x.reshape(-1, x.shape[-1]).t().float() # (I,B*S)
    squared_norm = ___ # (a)
    return squared_norm.sqrt()

def prune_wanda(W, input_feat, sparsity):
    row, col = W.shape
    k = int(col * sparsity)
    if k == 0:
        return W
    importance = ___ # (b)
    threshold = ___ # (c) row별 threshold
    mask = ___ # (d) broadcasting
    return W * mask
```

### Q3-3. KV Cache 메모리 계산
K와 V, batch, layer, KV head, head dimension, sequence, dtype bytes를 모두 반영한다.

```python
def kv_cache_bytes(config, seq_len, batch_size=1, dtype_bytes=2):
    n_layers = config.num_hidden_layers
    n_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads)
    total_bytes = ___ # (a)
    return total_bytes
```

### Q3-4. H2O / SnapKV
attn_kv=(B,H,Q,K), Q와 K 양수. recent_size와 budget은 1 이상, budget <= K.

```python
def h2o(attn_kv, budget, recent_size):
    scores = ___ # (a) 모든 query 누적
    ___ # (b) 최근 key 보호
    return scores.topk(budget,dim=-1).indices.sort(dim=-1).values

def snapkv(attn_kv, window=32, kernel=7):
    B,H,Q,K = attn_kv.shape
    w = min(window,Q)
    scores = ___ # (c) 마지막 w query 합산
    pooled_scores = scores.clone()
    half = kernel // 2
    for j in range(K):
        start = max(0,j-half)
        end = min(K,j+half+1)
        pooled_scores[:,:,j] = ___ # (d) 인접 key 최대값
    pooled_scores[:,:,-w:] = float("inf")
    return pooled_scores
```

## Q4. Knowledge Distillation

출처: AVD Knowledge Distillation cells 26,39,52.
Teacher는 eval 및 no_grad, Student만 학습. alpha는 KD 가중치.

### Q4-1. Response-based KD
soft targets는 teacher 확률, student는 log probability, KL은 batchmean 및 T² 보정.

```python
def response_step(teacher, student, inputs, labels, optimizer, T=2., alpha=.7):
    teacher.eval()
    student.train()
    optimizer.zero_grad()
    with torch.no_grad():
        teacher_logits = ___ # (a)
    student_logits = student(inputs)
    soft_targets = ___ # (b)
    student_log_prob = ___ # (c)
    kd_loss = ___ # (d)
    label_loss = ___ # (e)
    loss = ___ # (f)
    loss.backward()
    optimizer.step()
    return loss
```

### Q4-2. Feature-based KD — Cosine
teacher/student가 (logits, hidden)을 반환. hidden=(B,D)이며 차원이 동일.

```python
import torch.nn as nn
def cosine_kd(teacher, student, inputs, labels, alpha=.5):
    teacher.eval()
    with torch.no_grad():
        _, teacher_hidden = ___ # (a)
    student_logits, student_hidden = student(inputs)
    cosine_loss = nn.CosineEmbeddingLoss()
    target = ___ # (b) 같은 방향을 유도하는 target
    feature_loss = ___ # (c)
    label_loss = F.cross_entropy(student_logits, labels)
    return ___ # (d)
```

### Q4-3. Feature-based KD — MSE
Student 내부 regressor가 teacher와 같은 shape의 feature map을 반환하며 optimizer에 포함된 상태.

```python
def mse_kd(teacher, student, inputs, labels, alpha=.5):
    teacher.eval()
    with torch.no_grad():
        _, teacher_map = teacher(inputs)
    student_logits, regressor_map = ___ # (a)
    feature_loss = ___ # (b)
    label_loss = ___ # (c)
    return ___ # (d)
```

## Q5. Speculative Decoding (보충)

출처: AVD Speculative Decoding cells 27,28. greedy, batch=1, gamma>=1, cache는 마지막 committed token 이전까지 저장된 상태라고 가정.

### Q5-1. Draft / Verify

```python
@torch.inference_mode()
def draft_tokens(model, x, cache, gamma):
    tokens = []
    for _ in range(gamma):
        x, cache = ___ # (a) 제공 함수 greedy_step 사용
        tokens.append(x)
    return ___, cache # (b)

@torch.inference_mode()
def verify_draft(target, x, drafted, cache):
    verify_ids = ___ # (c) 마지막 committed token + draft
    result = target(verify_ids, past_key_values=cache, use_cache=True)
    preds = ___ # (d) 각 위치의 greedy token
    return preds, result.past_key_values
```

### Q5-2. Accept
첫 mismatch 전까지만 draft를 유지하고 target의 다음 token을 추가한다.

```python
def accept_draft(drafted, preds, gamma):
    n = 0
    for i in range(gamma):
        if ___: # (a)
            n += 1
        else:
            ___ # (b)
    new_tokens = ___ # (c)
    return new_tokens, n
```

Cache rollback 및 catch-up은 제공 skeleton에 맞춘다. 위 함수만으로 전체 speculative decoding loop가 완성되는 것은 아니다.

---

## 정답 (풀이 후 확인)

<details>
<summary>Q1 정답</summary>

```python
# Q1-1
scale = ((fp_max - fp_min)/(qmax-qmin)).clamp_min(1e-8)
zero_point = (qmin - fp_min/scale).round().clamp(qmin,qmax)
# Q1-2
scaled = x / scale
rounded = scaled.round()
shifted = rounded + zp
# d
(q.float() - zp) * scale
# Q1-3
factor = (input_scale * weight_scale / output_scale).reshape(shape)
output = acc.float() * factor
output = output + output_zp
# Q1-4
n_clusters = 2 ** bitwidth
quantized_tensor = centroids[labels.long()]
mask = labels == k
centroids[k] = flat[mask].mean()
```

주의: affine scale과 zero point 계산, dtype 변환 전 clamp, per-output-channel broadcasting.
</details>

<details>
<summary>Q2 정답</summary>

```python
# Q2-1
outlier_mask = torch.topk(importance,k).indices
W[:,outlier_mask] *= scale_factor
# after pseudo quantization
W[:,outlier_mask] /= scale_factor
# Q2-2
s_x = x.abs().reshape(-1,x.shape[-1]).mean(dim=0)
scales = s_x.pow(ratio)
W_scaled = W * scales.view(1,-1)
Wq = Wq / scales.view(1,-1)
loss = F.mse_loss(out.float(),ref.float()).item()
# Q2-3
scales = act_scales.pow(alpha) / weight_scales.pow(1-alpha)
ln.weight.div_(scales)
ln.bias.div_(scales)
fc.weight.mul_(scales.view(1,-1))
# Q2-4
embedding_rot = embedding @ R
W_in_rot = W_in @ R
W_out_rot = R.T @ W_out
```

AWQ는 mean absolute activation 기반 weight-only 보호; SmoothQuant는 channel max 기반 activation/weight 부담 이동. Rotation은 직교성 R@R.T=I 이용.
</details>

<details>
<summary>Q3 정답</summary>

```python
# Q3-1
num_elements = W.numel()
num_zeros = int(num_elements * sparsity)
importance = W.abs()
threshold = torch.kthvalue(importance.flatten(),num_zeros).values
mask = importance > threshold
# Q3-2
squared_norm = torch.norm(x,p=2,dim=1)**2
importance = W.abs() * input_feat
threshold = torch.kthvalue(importance,k,dim=1).values
mask = importance > threshold.unsqueeze(1)
# Q3-3
total_bytes = 2*batch_size*n_layers*n_kv_heads*head_dim*seq_len*dtype_bytes
# Q3-4
scores = attn_kv.sum(dim=-2)
scores[..., -recent_size:] = float("inf")
# SnapKV
scores = attn_kv[:,:,-w:,:].sum(dim=-2)
pooled_scores[:,:,j] = scores[:,:,start:end].max(dim=-1).values
```

Magnitude는 전체 weight, Wanda는 row별 threshold. 실제 dense zero는 연산 및 저장량 감소를 보장하지 않는다. KV는 query head가 아닌 KV head 기준. 실습 Wanda hook은 배치별 squared norm을 누적한 뒤 sqrt한다.
</details>

<details>
<summary>Q4 정답</summary>

```python
# Q4-1
teacher_logits = teacher(inputs)
soft_targets = F.softmax(teacher_logits/T,dim=1)
student_log_prob = F.log_softmax(student_logits/T,dim=1)
kd_loss = F.kl_div(student_log_prob,soft_targets,reduction="batchmean") * T**2
label_loss = F.cross_entropy(student_logits,labels)
loss = alpha*kd_loss + (1-alpha)*label_loss
# Q4-2
# a: teacher(inputs)
target = torch.ones(inputs.size(0),device=student_hidden.device)
feature_loss = cosine_loss(student_hidden,teacher_hidden,target)
# d
alpha*feature_loss + (1-alpha)*label_loss
# Q4-3
# a: student(inputs)
feature_loss = F.mse_loss(regressor_map,teacher_map)
label_loss = F.cross_entropy(student_logits,labels)
# d
alpha*feature_loss + (1-alpha)*label_loss
```

CE는 raw logits, KL은 student log probability와 teacher probability. Teacher gradient 차단.
</details>

<details>
<summary>Q5 정답</summary>

```python
# Q5-1
x, cache = greedy_step(model,x,cache)
# b: torch.cat(tokens,dim=-1)
verify_ids = torch.cat([x,drafted],dim=-1)
preds = result.logits[0].argmax(dim=-1)
# Q5-2
# a: drafted[0,i] == preds[i]
# b: break
new_tokens = torch.cat([drafted[:,:n],preds[n].view(1,1)],dim=1)
```

추가 복습: EAGLE tree mask 부모 OR, tree position offset, cumprod로 연속 일치 길이; DFlash block hidden slicing 및 argmax. 공식 출제 체크포인트에 직접 명시되지 않아 Q5의 후순위로 둔다.
</details>

## 참고 자료

- [시험 안내](../README.md)
- [AVD 실습 1~5](hands_on/Practice_materials)
- [Quantization 이론](1day_Quantization.md)
- [Quantization 실습 정리](1day_Quantization_test.md)
- [Intro](1day_intro.md)
- [실습 시험 대비 코드](1day_testcode.md)
- [Pruning / Distillation / Inference](2day_part2.md)

개인 프로젝트 파일 ONDEVICE_hwoniproject.md는 제외. 원본 실습의 함수명 및 변수명을 일부 바꾸고 계산 핵심을 빈칸으로 재구성했다. 실제 시험 출제 문항/배점은 확인되지 않았으며 이 파일의 모든 코드를 실행 검증하지 않았다.
