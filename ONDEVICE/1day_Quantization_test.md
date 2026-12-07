# On-device AI Day 1 — Quantization 실습 복습 (2026-12-07)

## 자료 및 범위
- [Basic Quantization Lab](hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb): VGG/CIFAR10, uniform quantization, FC/Conv, K-means, QAT.
- [Advanced Quantization Lab](hands_on/Practice_materials/2.%20%5BAVD%5D%20Advanced%20Quantization%20Lab.ipynb): OPT-125M AWQ/SmoothQuant, TinyLlama R1 rotation.
- 원본 교안은 수정하지 않음. 아래 코드는 교안 빈칸 해답 및 추가 학습 설명이며, 수치 예시는 명시적으로 구분. 실제 실행 결과는 대화에서 보고된 값만 기록. 모든 코드를 재실행해 검증한 것은 아님.

## 0. 공통 Shape / 메모리 개념
PyTorch Linear: Y = X @ W.T + b. W=(O,I), b=(O,), X=(B,T,I), Y=(B,T,O). CNN Conv weight=(O,I/groups,Kh,Kw), activation=(B,C,H,W). Channel은 feature dimension이며 attention head와 동일하지 않다.
LLM 예시 B=1,T=512,I=768 (OPT hidden size), FFN intermediate=3072. 실제 calibration sequence 길이는 달라질 수 있다.
Token ID=(B,T), embedding=(V,H), embedding output=(B,T,H). Weight는 파라미터, activation은 forward 중 생성. Calibration 통계는 변환 과정의 임시 데이터. Quantization scale/zero point는 실제 저비트 모델의 메타데이터; AWQ/smoothing/rotation은 weight나 이전 layer에 흡수 가능.
Per-tensor/Per-channel/Per-group는 quantization granularity이며 AWQ의 입력 채널별 scaling과 구별해야 한다.

## Basic 1. Linear quantization (cell 27, test cell 29)
실제 더미 (5,5), bitwidth=2, scale=1/3, zero_point=-1, dtype=int8. qmin=-2, qmax=1. S와 Z는 전달받는다.
```mermaid
flowchart TD
 A["FP32 tensor (5,5)"] --> B["divide S scalar (5,5) FP32"]
 B --> C["round (5,5) FP32"]
 C --> D["cast int8 (5,5)"]
 D --> E["add Z scalar (5,5)"]
 E --> F["clamp -2 to 1 (5,5) INT8"]
 F --> G["reconstruct S*(q-Z) (5,5) FP32"]
```
```python
scaled_tensor = fp_tensor / scale
rounded_tensor = scaled_tensor.round()
# supplied: rounded_tensor = rounded_tensor.to(dtype)
shifted_tensor = rounded_tensor + zero_point
# supplied: shifted_tensor.clamp_(quantized_min, quantized_max)
```
원본 25개 FP32=100 bytes; int8 저장 25 bytes; 실제 2bit packing 최소 7 bytes (메타데이터 제외). Shape 유지, dtype 변화. 교안은 clamp 전에 int8 cast/add를 하므로 극단적인 입력에서 overflow 가능; 일반화된 구현에서는 넓은 dtype에서 clamp 후 cast 권장.

## Basic 2. Scale / Zero Point (cell 36)
```mermaid
flowchart TD
 A["FP32 (5,5)"] --> B["min/max scalar"]
 B --> C["S float scalar"]
 C --> D["Z int scalar after round/clamp"]
 D --> E["linear_quantize -> (5,5)"]
```
```python
scale = (fp_max - fp_min) / (quantized_max - quantized_min)
zero_point = quantized_min - fp_min / scale
# supplied code clips and rounds Z
```
S=(rmax-rmin)/(qmax-qmin), q=round(r/S)+Z, r_hat=S*(q-Z). 상수 텐서의 S=0 방어는 추가 구현 사항.
Weight symmetric quantization: Z=0. Conv 예시 W=(64,3,3,3), per-channel S=(64,1,1,1); Linear W=(512,256), S=(512,1). 교안 per-tensor 함수도 동일 scalar를 expand해 출력채널 형태로 반환하므로 반환 shape과 독립 scale 개수를 구별. Per-group 예시 W=(512,256), group=128 -> (1024,128), S/Z=(1024,1), 최종 논리 W=(512,256).

## Basic 3. Quantized FC (cell 58)
실제 test: X=(4,8), W=(8,8), bias=(8,), weight scale=(8,1), output=(4,8), bitwidth=2.
```mermaid
flowchart TD
 A["qX (4,8) INT8"] --> D["Linear / MAC (4,8)"]
 B["qW (8,8) INT8"] --> D
 C["shifted qBias (8,) INT32"] --> D
 D --> E["FP32 (4,8)"]
 S["weight_scale (8,1) -> (1,8); input/output scale scalar"] --> F["requantize (4,8)"]
 E --> F
 F --> G["add output Z -> round/clamp/cast INT8 (4,8)"]
```
```python
output = output * (input_scale * weight_scale / output_scale)
output = output + output_zero_point
```
bias_scale=input_scale*weight_scale; Zbias=0; shifted_bias=qBias-input_zero_point*qWeight.sum(dim=1). CPU 교안 int32 MAC, GPU는 float로 모사; 출력 requantization도 FP32 scale 사용. 실제 정수 전용 kernel의 속도 측정과 구별.

## Basic 3 (교안 중복 번호). Quantized Conv (cell 66)
예시 X=(B,3,32,32), W=(64,3,3,3), stride=1,pad=1,groups=1.
```mermaid
flowchart TD
 A["qX (B,3,32,32)"] --> P["pad with input Z (B,3,34,34)"]
 P --> C["Conv MAC (B,64,32,32)"]
 W["qW (64,3,3,3)"] --> C
 C --> D["add shifted bias (1,64,1,1)"]
 D --> E["FP32 output (B,64,32,32)"]
 S["weight_scale (64,1,1,1) -> (1,64,1,1)"] --> F["requantize"]
 E --> F
 F --> G["round/clamp/cast INT8 (B,64,32,32)"]
```
```python
output = output * (input_scale * weight_scale / output_scale)
output = output + output_zero_point
```
FC와 수식 동일; broadcasting axis만 다르다. Quantized padding은 실수 0을 나타내는 input Z 사용. Conv-BN fusion -> calibration hook -> scale/Z -> quantized layer 교체 -> accuracy 평가가 교안 PTQ 전체 흐름.

## Basic 4. K-means (cell 88)
예시 W=(64,3,3,3), N=1728, bitwidth=2, K=4.
```mermaid
flowchart TD
 A["FP32 W (64,3,3,3)"] --> B["view (1728,1)"]
 B --> C["K-means K=4"]
 C --> D["centroids (4,) FP32"]
 C --> E["labels (1728,) int64"]
 D --> F["centroids[labels] (1728,) FP32"]
 E --> F
 F --> G["view_as W (64,3,3,3)"]
```
```python
n_clusters = 2 ** bitwidth
quantized_tensor = codebook.centroids[codebook.labels]
```
Non-uniform: 균일 간격 대신 centroid 사용. 교안은 FP32 복원 weight와 Long labels를 사용하므로 실제 저비트 packing 아님; 배포 시 centroid table + packed indices 필요. 교안 모델 크기 추정은 codebook overhead 제외.

## Basic 5. QAT (cell 99)
```mermaid
flowchart TD
 A["K-means model W original shape"] --> B["Forward"]
 B --> C["Loss scalar"]
 C --> D["Backprop gradient same shape as W"]
 D --> E["optimizer.step updates W"]
 E --> F["flatten W (N,)"]
 F --> G["fixed labels (N,) -> cluster mean"]
 G --> H["centroids (K,) update"]
 H --> I["decode labels -> W original shape"]
 I --> B
```
```python
# inside for k in range(n_clusters)
codebook.centroids[k] = fp32_tensor[codebook.labels == k].mean()
```
동일 cluster의 updated weight mean으로 centroid 갱신. 빈 cluster 방어는 추가 구현 사항. 이 교안은 label 재할당 없이 고정된 label로 centroid 갱신 후 재양자화. 일반 QAT 전체가 K-means 방식인 것은 아니다. PTQ는 역전파 없이 양자화; QAT는 weight 재학습.

## Advanced 공통: LLM outlier와 pseudo quantization
X=(B,T,I), flatten=(B*T,I), 채널 통계=(I,). 특정 hidden dimension에 큰 activation이 집중되면 shared quantization scale이 커져 작은 값의 정보가 손실된다. AWQ는 activation 자체를 양자화하지 않고 중요한 weight 보호, SmoothQuant는 W/A 모두 양자화, Rotation은 좌표계를 바꿔 분산.
교안 pseudo_quantize_tensor: W=(O,I) -> reshape(-1,G)=(O*I/G,G), max/min 및 scale/zero=(O*I/G,1), Q -> DQ -> 원본 shape. 실제 dtype은 부동소수점. 예시 OPT q_proj W=(768,768), G=128 -> (4608,128), quant scale/Z=(4608,1). W3A16에서 q range 0..7 (Basic signed range와 다름).
FP32 기준 보고 PPL 27.74 / 추정 480.08 MiB (실제 GPU dtype 별도), W3 추정 47.12 MiB. 추정 크기는 실제 packed storage/RAM이 아님.

## Advanced 1. AWQ top 1% (cell 30)
```mermaid
flowchart TD
 A["Calibration X (1,512,768)"] --> B["abs mean over tokens (768,)"]
 B --> C["sum across samples (768,)"]
 C --> D["topk k=7 indices (7,)"]
 W["W (768,768)"] --> E["selected columns (768,7) multiply scalar s"]
 D --> E
 E --> F["all W group quant -> dequant (768,768)"]
 F --> G["selected columns divide s"]
 G --> H["PPL evaluation"]
 H --> I["reset original W; next s"]
 I --> E
```
```python
outlier_mask = torch.topk(importance, num_samples)[1]
m.weight.data[:, outlier_mask] *= scale_factor
# supplied pseudo_quantize_tensor
m.weight.data[:, outlier_mask] /= scale_factor
```
AWQ Scale vs quant scale: 첫 번째는 분포를 조정, 두 번째는 정수 변환 간격. 양자화 간격이 유지되면 역스케일링으로 중요 weight 오차 감소 가능. 과도하게 확대하면 그룹 범위 증가, 다른 weight 오차 증가.
실측:
| Scale | PPL | estimated MiB |
|---|---:|---:|
| 1 | 62.89 | 47.12 |
| 1.5 | 51.82 | 47.12 |
| 2 | 52.29 | 47.12 |
| 2.5 | 62.11 | 47.12 |
| 3 | 71.58 | 47.12 |
1.5가 후보 중 최적, baseline quant 대비 PPL 17.6% 감소. 원본으로 reset 후 각 후보 평가; 역전파 없음.

## Advanced 2. AWQ Grid Search (cell 37)
```mermaid
flowchart TD
 A["Calibration feature summaries (1,N,768) example"] --> B["abs mean (768,) clamp"]
 B --> C["alpha 0 to 0.95; 20 candidates"]
 C --> D["s_x.pow(alpha) (768,)"]
 D --> E["normalize -> (1,768)"]
 W["W (O,768)"] --> F["multiply scale"]
 E --> F
 F --> G["pseudo quant then divide; W (O,768)"]
 G --> H["Forward compare original output; MSE scalar"]
 H --> I["restore original W"]
 I --> J{"all candidates?"}
 J -->|No| C
 J -->|Yes| K["best scales (768,)"]
 K --> L["fuse into LN/FC and final weight quantization"]
```
```python
scales = s_x.pow(ratio)
# supplied normalization
fc.weight.data.mul_(scales.view(1, -1))
# supplied pseudo quantization
fc.weight.data.div_(scales.view(1, -1))
```
실습1과 차이: 상위 1% 동일 scale vs 전체 채널별 차등 scale, probability가 아님. MSE로 후보 선택, PPL은 최종 평가. LN weight/bias divide, subsequent FC multiply; FC-to-FC는 이전 output rows divide / 다음 input columns multiply. 실제 교안의 input_feat는 hook에서 수집한 mean-absolute summaries이며 일반적인 raw calibration activations와 구별. 후보 간 원본 state 복원. CPU에서 state snapshot은 clone이 필요할 수 있음.

## Advanced 3. SmoothQuant 고정 scalar (cell 53)
```mermaid
flowchart TD
 A["LN gamma/beta (768,)"] --> B["divide scalar s"]
 C["FC W (O,768)"] --> D["multiply same scalar s"]
 B --> E["X/s (B,T,768)"]
 D --> F["W*s (O,768)"]
 E --> G["activation pseudo quant"]
 F --> H["weight pseudo quant"]
 G --> I["linear output (B,T,O)"]
 H --> I
```
```python
ln.weight.div_(scale)
ln.bias.div_(scale)
# inside for fc in fcs:
fc.weight.mul_(scale)
```
scale=int/float: .view() 없음. 모든 채널에 동일한 수를 적용하므로 상대적 outlier 비율은 유지. 양자화 전 XW.T=(X/s)(W*s).T (bias unchanged). 적용 위치: attention LN -> Q/K/V, FFN LN -> fc1.

## Advanced 4. SmoothQuant 채널별 (cells 58,60)
```mermaid
flowchart TD
 A["X (B,T,768)"] --> B["flatten -> (B*T,768)"]
 B --> C["abs max over tokens/samples (768,)"]
 D["Q/K/V each W (768,768)"] --> E["each abs max dim=0 (1,768)"]
 E --> F["cat (3,768) -> max (768,)"]
 C --> G["s = A^alpha / W^(1-alpha) (768,)"]
 F --> G
 G --> H["LN gamma/beta (768,) divide"]
 G --> I["FC W (O,768) multiply scale (1,768)"]
 H --> J["W/A pseudo quantization"]
 I --> J
```
```python
scales = act_scales.pow(alpha) / weight_scales.pow(1 - alpha)
# subsequent code: ln.weight.div_(scales), ln.bias.div_(scales)
# fc.weight.mul_(scales.view(1, -1))
```
alpha=.5 -> sqrt(Amax/Wmax). Amax/Wmax balance; AWQ mean abs vs SmoothQuant max abs. 실제 원본의 scales.clamp(...).to(...)는 반환값을 저장하지 않아 효과가 없을 수 있음; 방어용으로 scales = scales.clamp(min=1e-5).to(device=device,dtype=dtype) 권장. Quantization scale과 smoothing scale 구별. 결과 PPL 미제공.

## Advanced 5. Rotation Based Quantization (cells 65,68,70–73)
TinyLlama R1 only. H=hidden_size (TinyLlama 일반 config H=2048, intermediate=5632, vocab=32000, KV projection output may be smaller with GQA; 실제 환경에서는 config/weight.shape 확인). 예시 H=256, intermediate=1024.
```mermaid
flowchart TD
 A["random A (H,H)"] --> B["QR decomposition Q,R (H,H)"]
 B --> C["orthogonal R1 (H,H)"]
 C --> D["LN/RMSNorm affine fusion into FC"]
 D --> E["Embedding (V,H) @ R1 -> (V,H)"]
 E --> F["rotated hidden (B,T,H)"]
 F --> G["Q/K/V and gate/up W (O,H) @ R1"]
 G --> H["internal attention / MLP"]
 H --> I["o/down W (H,I) -> R1.T @ W"]
 I --> J["rotated hidden (B,T,H)"]
 J --> K["LM head W (V,H) @ R1"]
 K --> L["logits (B,T,V)"]
```
```python
# nn.Embedding
m.weight.data = W_ @ R1
# nn.Linear, o_proj or down_proj
m.weight.data = R1.T @ W_
# other Linear
m.weight.data = W_ @ R1
```
입력 회전: X'=XR, W'=WR -> X'W'.T=XW.T; 출력 회전: W'=R.T W -> X W'.T=(X W.T)R. 직교성 RR.T=I. Bias, norm, residual, tied weights 등은 전체 모델 equivalence에 추가 고려 필요. 교안 TinyLlama는 RMSNorm affine fusion과 embedding centering을 수행하므로 unquantized rotation/fusion equivalence를 별도로 측정하는 것이 좋다.
그래프 실습: vector (100,), index50=30, R=(100,100), rotated=R@vector=(100,), 최대값 약 30 -> 약 8 (사용자 그래프). L2 norm 보존, 모든 rotation에서 max 감소 보장은 없음.
QuaRot: Hadamard 기반 회전; SpinQuant: 기존 weight 고정, 회전 행렬을 loss/gradient로 최적화하며 직교성 유지. 이번 교안은 random QR R1만 구현, 전체 QuaRot/SpinQuant 아님.
실측 PPL:
| 조건 | PPL |
|---|---:|
| Original | 7.75 |
| Quantization only | 43.26 |
| Rotation + Quantization | 38.81 |
일반 quant 대비 10.3% 감소, 원본 대비 약 5배. 증가분 회복 12.5%. R1만 적용, random rotation 등은 제한적인 개선의 가능한 원인이지 입증된 원인은 아님.
**교안 주의:** cell72 Q_BITS=8이지만 quantize_tinyllama 내부 from_float에 quantize_bits=4가 하드코딩됨. 보고된 PPL을 확정적인 W8A8 결과로 해석하지 말 것. 원본을 수정하지 않고 기록함. 실제 bitwidth/activation quant 설정과 size 산정 일치 검증 필요.

## Windows 실행 이슈
FileNotFoundError .lock 긴 경로: load_dataset에 cache_dir="C:/hf_cache" 지정. LLMModel.__init__, get_calib_dataset, get_act_scales 세 곳. 근본 해결은 HF_HOME/HF_DATASETS_CACHE/HF_HUB_CACHE를 import 전 설정 후 kernel restart. SmoothQuant scalar .view 오류는 fc.weight.mul_(scale)로 해결. 실제 성공 로그는 baseline 평가 및 이후 AWQ/Rotation 결과로 확인, 모든 셀 재실행은 하지 않음.

## 시험 대비 90분
1. Basic 1/2 15분: q=S 관련 공식, signed range, shape 유지, dtype.
2. FC/Conv 15분: output requantization, scale broadcasting, bias correction.
3. K-means/QAT 15분: 2**bitwidth, centroids[labels], mask mean, 역전파/centroid 흐름.
4. AWQ 20분: topk, mean, pow, scale up/down, group scale shape, grid search 원본 복원.
5. SmoothQuant 15분: scalar vs vector, max 통계, A**alpha/W**(1-alpha), LN divide/FC multiply.
6. Rotation 10분: W@R vs R.T@W, 직교성, R1 only.
각 실습: 목적을 한 문장으로 말하기 -> Shape flow를 기억해서 쓰기 -> 원본 skeleton 빈칸을 가리고 작성 -> 실제 실행/오답 확인. 함수/변수명 변경에 대비. 다음 날 20분, 주말 45분 재시험. 논문 세부 수식보다 교안 코드 우선.
