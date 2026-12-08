# On-Device AI 실습 시험 대비 코드 (1day_testcode)

정리일: 2026-12-08. 파일명은 요청대로 1day_testcode.md이며, 범위는 12/7~12/8에 진행한 실습 1~5 및 EAGLE/DFlash이다.
강의 원본은 hands_on/Practice_materials에 보존한다. 아래는 대화에서 복습한 핵심 빈칸과 AI 보충 설명이며, 전체 노트북 실행을 재검증한 것은 아니다. Skeleton의 변수명과 shape를 우선한다.

## 1. Basic Quantization

### Uniform affine quantization (일반식)
```python
qmin, qmax = 0, 2**bitwidth - 1
scale = (fp32_tensor.max() - fp32_tensor.min()) / (qmax - qmin)
scale = scale.clamp_min(1e-8)
zero_point = torch.round(qmin - fp32_tensor.min() / scale).clamp(qmin, qmax)
q = torch.round(fp32_tensor / scale + zero_point).clamp(qmin, qmax)
dq = (q - zero_point) * scale
```
signed/symmetric 방식은 실습의 qmin/qmax 정의에 맞춘다. 실제 저장 압축은 정수 dtype 또는 bit packing 필요.

### K-means / Codebook
```python
n_clusters = 2 ** bitwidth
kmeans = KMeans(n_clusters=n_clusters, mode='euclidean', verbose=0)
labels = kmeans.fit_predict(fp32_tensor.view(-1, 1)).to(torch.long)
centroids = kmeans.centroids.to(torch.float).view(-1)
codebook = Codebook(centroids, labels)
quantized_tensor = codebook.centroids[codebook.labels]
fp32_tensor.set_(quantized_tensor.view_as(fp32_tensor))
return codebook
```
Codebook은 centroid와 각 weight의 cluster label을 보관한다. 실제 클래스의 centroid 속성명을 확인한다. set_는 storage 변경이며 no_grad 문맥이 필요할 수 있다.
PTQ: 학습 완료 모델 → 양자화 → forward → accuracy.
QAT: 양자화 고려 forward → loss → backward → weight update → (K-means 방식이면 centroid 갱신 가능) 반복.

## 2. Advanced Quantization

아래는 원리 복습용 예시이며 해당 실습의 모든 빈칸을 확인한 것은 아니다.
- AWQ: activation 기반 중요 채널을 보호하는 weight-only 양자화. Linear weight (out,in)에 대해 입력 채널별 scale을 곱하고 입력에는 역 scale을 적용한다.
- SmoothQuant: activation outlier 부담을 weight로 이동. alpha로 균형 결정.
```python
# x: (..., in), W: (out, in)
act_max = x.abs().reshape(-1, x.shape[-1]).amax(dim=0).clamp_min(1e-8)
weight_max = W.abs().amax(dim=0).clamp_min(1e-8)
s = act_max.pow(alpha) / weight_max.pow(1-alpha)
x_smooth = x / s
W_smooth = W * s
```
양자화 전에는 Linear 결과가 동일하다(부동소수점 오차 제외).
QuaRot/SpinQuant: 회전을 통해 outlier 분포를 완화. 실습의 실제 회전 행렬 및 구현 확인 필요.

## 3. Knowledge Distillation

### Response KD
```python
teacher.eval()
student.train()
optimizer.zero_grad()
with torch.no_grad():
    teacher_logits = teacher(inputs)
student_logits = student(inputs)
soft_targets = torch.nn.functional.softmax(teacher_logits / T, dim=1)
student_prob = torch.nn.functional.log_softmax(student_logits / T, dim=1)
soft_targets_loss = torch.sum(
    soft_targets * (soft_targets.log() - student_prob)
) / soft_targets.size(0) * (T ** 2)
label_loss = ce_loss(student_logits, labels)
loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss
loss.backward()
optimizer.step()
running_loss += loss.item()
```
KL divergence: teacher 확률과 student log probability 비교. CE에는 raw logits 입력. teacher는 학습하지 않는다. 가중치 및 CE 변수명은 skeleton에 맞춘다.

### Feature KD (Cosine)
```python
with torch.no_grad():
    _, teacher_hidden_representation = teacher(inputs)
student_logits, student_hidden_representation = student(inputs)
hidden_rep_loss = cosine_loss(
    student_hidden_representation,
    teacher_hidden_representation,
    torch.ones(inputs.size(0), device=student_hidden_representation.device)
)
label_loss = ce_loss(student_logits, labels)
loss = hidden_rep_loss_weight * hidden_rep_loss + ce_loss_weight * label_loss
```
target=1: 두 feature 방향을 유사하게 학습.

### Feature KD (MSE / Regressor)
```python
with torch.no_grad():
    _, teacher_feature_map = teacher(inputs)
student_logits, regressor_feature_map = student(inputs)
hidden_rep_loss = mse_loss(regressor_feature_map, teacher_feature_map)
label_loss = ce_loss(student_logits, labels)
loss = feature_map_weight * hidden_rep_loss + ce_loss_weight * label_loss
```
Regressor는 teacher/student feature shape 정렬. 이후 backward/optimizer.step.

## 4. KV Cache Pruning

### KV Cache 용량
```python
def kv_cache_bytes(config, seq_len, batch_size=1, dtype_bytes=2):
    n_layers = config.num_hidden_layers
    n_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, 'head_dim', None) or (
        config.hidden_size // config.num_attention_heads
    )
    return 2 * batch_size * n_layers * n_kv_heads * head_dim * seq_len * dtype_bytes
```
2=K,V. Qwen3-1.7B 예시: 28 layers, 8 KV heads, 128 head_dim, FP16 → 112 KiB/token. 1024 tokens=112 MiB, 4096=448 MiB, 16384=1792 MiB, 32768=3584 MiB.

Attention shape (B,H,Q,K). dim=-2는 Query, dim=-1은 Key. GQA에서는 query heads를 KV head별로 묶어 점수를 계산한다.

### StreamingLLM
sink 4개 + 최근 budget-4개를 유지 (실습 budget=256). 위치 기반.

### H2O
```python
recent_size = budget // 2
scores = attn_kv.sum(dim=-2)
scores[..., -recent_size:] = float("inf")
```
최근 토큰을 보호하고 나머지는 누적 attention score 기준 top-k. recent_size가 양수인 실습 전제.

### H2O-Norm (전체 causal prefill Q=K 전제)
```python
K = attn_kv.shape[-1]
scores = attn_kv.sum(dim=-2)
count = torch.arange(K, 0, -1, device=attn_kv.device, dtype=scores.dtype)
scores = scores / count.view(1, 1, K)
```
초기 key가 더 많은 query에 노출되는 편향을 보정. 최근 토큰 보호 등 추가 로직은 skeleton을 따른다.

### SnapKV
```python
B, H, Q, K = attn_kv.shape
w = min(window, Q)
scores = attn_kv[:, :, -w:, :].sum(dim=-2)
half = kernel // 2
pooled_scores = scores.clone()
for j in range(K):
    start = max(0, j-half)
    end = min(K, j+half+1)
    pooled_scores[:, :, j] = scores[:, :, start:end].max(dim=-1).values
scores = pooled_scores
scores[:, :, -w:] = float("inf")
return scores
```
최근 Query(window=32)에서 전체 Key 중요도를 구하고 이웃 Key(kernel=7) max pooling. 최근 토큰은 보호. shape (B,H,K) 유지.
Passkey 실습: 깊이 .1,.3,.5,.7,.9에서 key retrieval 확인. StreamingLLM 20%, H2O 60%는 대화 중 관측한 예시이며 일반적 성능 보장이 아니다. SnapKV 결과는 확인되지 않음.

## 5. Weight Pruning

### Magnitude
```python
@torch.no_grad()
def magnitude_prune(model, sparsity):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in n:
            W = m.weight.data
            num_zeros = int(W.numel() * sparsity)
            if num_zeros == 0:
                continue
            importance = W.abs()
            threshold = torch.kthvalue(importance.flatten(), num_zeros).values
            mask = importance > threshold
            W.mul_(mask)
```
kthvalue의 k는 1-based. 동점이면 목표보다 더 많이 제거될 수 있다. dense weight의 0은 자체로 저장/연산 절감을 보장하지 않는다.

### Wanda: calibration activation norm
```python
# Linear forward hook 내부; x는 input tuple
x = x[0]
if x.dim() == 2:
    x = x.unsqueeze(0)
tmp = x.shape[0]
if x.dim() == 3:
    x = x.reshape(-1, x.shape[-1])
x = x.t().type(torch.float32)
activation_norm = torch.norm(x, p=2, dim=1) ** 2
input_dict[name] *= nsamples_dict[name] / (nsamples_dict[name] + tmp)
nsamples_dict[name] += tmp
input_dict[name] += activation_norm / nsamples_dict[name]
# calibration 종료 후 각 layer norm에 sqrt_ 적용, hook 제거
```
x transpose 후 (hidden_size, B*seq_len). norm은 입력 채널별 크기. input_feat는 layer별 norm vector dictionary.

### Wanda: mask
```python
row, col = W.shape
num_zeros_per_row = int(col * sparsity)
importance = W.abs() * input_feat[n]
# num_zeros_per_row > 0 전제
threshold = torch.kthvalue(importance, num_zeros_per_row, dim=1).values
mask = importance > threshold.unsqueeze(1)
W.mul_(mask)
```
Magnitude와 달리 activation 중요도를 곱하고 row별 threshold 사용. (row,) → (row,1)로 broadcasting.

## 6. Vanilla Speculative Decoding (Greedy)

### Draft (small model sequential)
```python
@torch.inference_mode()
def draft_tokens(model, x, cache, gamma):
    tokens = []
    for _ in range(gamma):
        x, cache = greedy_step(model, x, cache)
        tokens.append(x)
    return torch.cat(tokens, dim=-1), cache
```
각 token (1,1), 결과 (1,gamma). gamma번 순차 forward.

### Verify (large target parallel)
```python
@torch.inference_mode()
def verify_draft(target, x, drafted, cache):
    verify_ids = torch.cat([x, drafted], dim=-1)
    result = target(verify_ids, past_key_values=cache, use_cache=True)
    preds = result.logits[0].argmax(-1)
    return preds, result.past_key_values
```
(1,1)+(1,gamma) → (1,gamma+1). dim=-1은 sequence 방향. logits (1,gamma+1,vocab) → preds (gamma+1,).

### Accept
```python
def accept_draft(drafted, preds, gamma):
    n = 0
    for i in range(gamma):
        if drafted[0, i] == preds[i]:
            n += 1
        else:
            break
    new_tokens = torch.cat([drafted[:, :n], preds[n].view(1, 1)], dim=1)
    return new_tokens, n
```
n은 첫 mismatch 전까지 연속 일치 개수. 불일치 뒤의 예측은 잘못된 문맥이므로 폐기. target의 다음 token 하나 추가. cache rollback/catch-up은 구현의 cache convention에 맞춘다.

## 7. EAGLE-3 (Tree Drafting)

여러 후보 경로를 Tree로 생성하고 target forward 한 번으로 검증. Tree attention mask는 다른 branch를 참조하지 않도록 제한한다.

### 실습 1: Tree Mask
```python
for child, parent in enumerate(mask_index_list, start=1):
    tree_mask[child] |= tree_mask[parent]
```
Boolean mask가 self 포함으로 초기화되고 parent가 먼저 처리된다는 전제. 실제 mask 변수명 확인.
child [0,0,0,1,0] OR parent [1,1,0,0,0] → [1,1,0,1,0].

### 실습 2: Tree Verification
```python
import eagle.model.ea_model as ea_module
def tree_decoding(model, tree_candidates, past_key_values,
                  tree_position_ids, input_ids, retrieve_indices):
    position_ids = tree_position_ids + input_ids.shape[1]
    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    outputs, tree_logits, hidden_state = model(
        tree_candidates,
        output_orig=True,
        past_key_values=past_key_values,
        position_ids=position_ids
    )
    if model.use_eagle3:
        device = model.ea_layer.lm_head.weight.device
        states = [x.to(device) for x in outputs["hidden_states"]]
        hidden_state = torch.cat(states, dim=-1)
    logits = tree_logits[0, retrieve_indices]
    return logits, hidden_state, outputs

ea_module.tree_decoding = tree_decoding
```
tree_decodings 오타 주의. tree position은 이미 확정된 길이를 offset으로 추가.

### 실습 3: Tree Acceptance
```python
def evaluate_posterior(logits, candidates, logits_processor):
    assert logits_processor is None
    matches = (
        candidates[:, 1:].to(logits.device)
        == logits[:, :-1].argmax(dim=-1)
    ).int()
    accept_lengths = torch.cumprod(matches, dim=1).sum(dim=1)
    best_candidate = torch.argmax(accept_lengths)
    accept_length = accept_lengths[best_candidate]
    sample_p = logits[best_candidate, accept_length]
    return best_candidate, accept_length, sample_p

ea_module.evaluate_posterior = evaluate_posterior
```
matches [[1,1,0,1],[1,1,1,0],[1,0,1,1]] → cumprod [[1,1,0,0],[1,1,1,0],[1,0,0,0]] → sum [2,3,1] → best_candidate=1, accept_length=3.
Vanilla의 for/break를 branch별 병렬 Tensor 연산으로 대체.

## 8. DFlash (Parallel Block Drafting)

```python
draft_hidden = hidden_states[:, -num_draft:, :]
draft_logits = model.compute_logits(draft_hidden)
draft_tokens = torch.argmax(draft_logits, dim=-1)
```
hidden_states (B,seq,H) → (B,num_draft,H) → (B,num_draft,V) → (B,num_draft).
첫 변수명 및 3D shape는 앞 skeleton 확인 필요. Vanilla draft는 순차, DFlash는 block hidden state로 병렬 예측.

## 9. 실습 환경 및 시험 전략

2026-12-08 측정: CPU 4코어, RAM 27.95 GiB (가용 14.87), Tesla T4 16 GiB (가용 14.94), PyTorch 2.5.1 CUDA 12.4. NPU 미확인.
FP16 weight만 1.7B≈3.4 GB, 7B≈14 GB (십진 단위). KV/activation/buffer 별도.
시험 장비가 동일하다면 EAGLE을 사양만으로 제외할 근거 부족. 실제 출제 및 시험 환경은 미확인.
우선순위: Quantization, KD, KV Cache, Magnitude/Wanda → Vanilla SD → EAGLE 세 빈칸 및 DFlash 세 줄. 모든 실제 모델 로딩을 반복하기보다 독립 Tensor 테스트로 빈칸 연습.

### Jupyter 오류 복구
```python
import torch
import time
import matplotlib.pyplot as plt
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16
```
Kernel 재시작 후 변수/함수/모델 초기화. NameError는 정의 셀 재실행. torch_dtype deprecation은 경고이며 EAGLE wrapper 호환성 확인 전 무조건 변경하지 않는다.
그래프 단계 plt NameError이면 기존 측정 변수 유지 여부 확인 후 plot만 재실행.
GPU 측정 전후 torch.cuda.synchronize(); time.perf_counter() 차이로 시간 측정.
Kernel 종료 원인은 미확인; GPU/CPU 메모리 및 라이브러리 문제 가능.
