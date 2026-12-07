# 1day_Quantization — On-Device AI
2026-12-07 오전 강의 및 질의응답 정리. 오후 실습 대비. 강의에서 다룬 개념 중심으로 정리하며 세부 논문 수식은 확장하지 않는다.

## 전체 학습 구조
```text
Quantization
├─ [기본 개념]
│  ├─ 1. Quantization Format
│  │  ├─ ① 숫자 간격
│  │  │  ├─ Uniform (Linear) : 등간격
│  │  │  └─ Non-Uniform : 비등간격
│  │  │     ├─ NF4 : 정규분포 기반
│  │  │     ├─ 2^k : Log, Bit Shift (INQ)
│  │  │     ├─ Binary Code-based : 이진 코드 조합
│  │  │     └─ Codebook-based : 대표값, K-means
│  │  ├─ ② 표현 범위
│  │  │  ├─ Symmetric : 대칭, signed 기준 Z=0
│  │  │  └─ Asymmetric : 비대칭, Zero Point 보정
│  │  ├─ ③ Format / Bit-width
│  │  │  ├─ Integer : INT8, INT4
│  │  │  ├─ Float : FP32, FP16, BF16, FP8, FP4
│  │  │  └─ Microscaling : MXFP4, NVFP4
│  │  └─ ④ 대표값 단위
│  │     ├─ Scalar : 숫자 하나씩
│  │     └─ Vector : 여러 숫자를 묶어서 (QuIP#, AQLM)
│  ├─ 2. Parameter Sharing Scope
│  │  ├─ Per-Tensor
│  │  ├─ Per-Out-Channel
│  │  ├─ Per-Token
│  │  ├─ Per-Head (KV)
│  │  └─ Per-Group
│  ├─ 3. Decision Timing and Optimization
│  │  ├─ Static : Scale 사전 결정, Calibration, MSE/Entropy
│  │  ├─ Dynamic : Scale 실시간 결정
│  │  ├─ PTQ : 재학습 없이 양자화
│  │  │  ├─ Range Mapping / Clipping
│  │  │  ├─ RTN / AdaRound / BRECQ
│  │  │  └─ OBQ : Hessian 기반 Weight 보정
│  │  └─ QAT : 양자화 고려 재학습
│  │     ├─ Fake Quantization (Forward)
│  │     ├─ STE (Backward)
│  │     └─ FP32 Weight Update
│  ├─ 4. What to Quantize
│  │  ├─ Weight
│  │  ├─ Activation
│  │  └─ KV Cache
│  └─ 5. Preprocess and Realization
│     ├─ Clipping / Weight Equalization / Smoothing / Rotation
│     ├─ Simulated Quantization / Real Kernel
│     ├─ Integer MatMul / Precompute / Bit Shift
│     ├─ Nonlinear Approximation (I-BERT)
│     └─ Operation Fusion (내일 상세 학습)
└─ [응용 기술] LLM Quantization
   ├─ Weight / Activation Variance
   ├─ Weight-Activation Quantization
   │  ├─ LLM.int8 : Mixed Precision
   │  ├─ SmoothQuant ★
   │  ├─ QuaRot ★
   │  └─ SpinQuant ★
   ├─ Weight-Only Quantization (W4A16)
   │  ├─ GPTQ
   │  ├─ AWQ ★
   │  └─ QLoRA
   │     └─ Double Quantization
   └─ KV Cache Quantization (대상으로 언급)
```
★ Advanced Lab 직접 구현 관련. Rotation은 두 논문의 전체 알고리즘이 아닌 공통 회전 적용 실습.

## 0. 목적 및 자료형
적은 Bit로 Storage, RAM, Memory Bandwidth, 연산당 비용을 줄인다. 행렬 곱셈 횟수 자체가 줄어드는 것은 아니다. 실제 성능은 Kernel/하드웨어/변환 비용에 의존한다.
| Format | 부호 | 지수 | 가수 |
|---|---:|---:|---:|
| FP32 | 1 | 8 | 23 |
| FP16 | 1 | 5 | 10 |
| BF16 | 1 | 8 | 7 |
| FP8 E4M3 | 1 | 4 | 3 |
| FP4 E2M1 | 1 | 2 | 1 |

BF16은 FP32와 비슷한 표현 범위를 유지하되 숫자 간격이 넓다. FP16은 BF16보다 정밀하지만 범위가 좁다. Weight 10억 개 기준 FP32 4GB, FP16 2GB, INT8 1GB, INT4 0.5GB (부가 데이터 제외).

### MXFP4 / NVFP4
| 항목 | MXFP4 | NVFP4 |
|---|---|---|
| 데이터 | E2M1 FP4 | E2M1 FP4 |
| Block | 32개 | 16개 |
| Block Scale | UE8M0, 2의 거듭제곱 | FP8 E4M3 |
| Tensor Scale | 없음 | FP32 |
| 평균 Bit (Tensor Scale 제외) | 4.25 | 4.5 |

Block 개수는 고정, Scale은 Block마다 다를 수 있다. FP4 1.5 × Scale 2 = 3. Weight 96개라면 Weight Shape (3,32), Scale (3,1)로 Broadcasting. NVFP4는 작은 Block과 세밀한 Scale로 오차를 줄일 수 있지만 부가 비용이 늘 수 있다. 실제 Latency는 하드웨어 지원에 따라 다르다.

## 1. Quantization Format
### Uniform / Non-Uniform
- Uniform: 등간격. 정수 MAC 및 Scale 적용이 간단.
- Non-Uniform: 데이터 분포에 맞춰 비등간격 표현. 일반적으로 Lookup/변환이 필요할 수 있다. 항상 정확도가 높은 것은 아니다.
- Log: 2^2 × 2^3 = 2^5. 지수 덧셈, Bit Shift 활용 가능. 누적 덧셈은 별도 처리.
- NF4: 정규분포 Quantile 기반 16개 대표값. 0 근처를 세밀하게 표현. QLoRA에서 사용.
- Binary Code-based: 이진 코드와 Basis 값 조합.
- Codebook: 대표값 대신 Index 저장. K-means로 비슷한 숫자를 묶어 Centroid 결정. K=2^bitwidth. NF4도 Codebook 방식이지만 K-means가 필수는 아니다.
- INQ: 일부 Weight 양자화 및 고정 → 나머지 Weight 재학습 → 반복. 한꺼번에 양자화할 때의 정확도 손실 보완.

### Linear Quantization — 시험 필수 공식
- Scale: S = (r_max - r_min) / (q_max - q_min)
- Zero Point: Z = round(q_min - r_min / S)
- Quantize: q = clamp(round(r / S) + Z, q_min, q_max)
- Dequantize: r_hat = (q - Z) * S

```python
scale = (r_max - r_min) / (q_max - q_min)
zero_point = round(q_min - r_min / scale)
q = torch.clamp(torch.round(r / scale) + zero_point, q_min, q_max)
r_hat = (q - zero_point) * scale
```
실제 구현은 Scale=0 및 Zero Point 범위도 처리한다. Scale은 숫자 간격, Zero Point는 실수 0의 정수 위치. 양자화 및 복원 양쪽에 사용한다. 원래 정밀도는 복원되지 않는다.
- INT8 대칭 예: 최대 절댓값 3.2 → S=3.2/127≈0.0252. 0.1 → q=4 → 복원 0.1008.
- INT2 예: [-2,1], S=1.07, Z=-1. 2.09 → q=1 → 복원 2.14. 정수 -2,-1,0,1은 실수 -1.07,0,1.07,2.14에 대응.

### Symmetric / Asymmetric
대칭은 signed 기준 Z=0, S=max(abs(r))/127 (INT8 예시). 비대칭은 Min/Max 기반, Zero Point 보정 필요. Weight가 0 중심이면 대칭이 효율적이며 Activation이 치우치면 비대칭이 유리할 수 있다. -2~6 분포의 대칭 범위는 -6~6으로 일부 범위를 낭비한다.

### Scalar / Vector
Scalar는 숫자 하나씩, Vector는 여러 숫자를 묶어 대표 벡터로 표현. K-means는 양쪽 모두 사용 가능. QuIP#은 규칙적인 벡터 Codebook, AQLM은 여러 대표 벡터의 합으로 표현. Weight는 고정이라 Index 사전 계산 가능, Activation은 Runtime 대표 벡터 탐색 비용 발생 가능.

## 2. Parameter Sharing Scope
| 방식 | Scale 공유 범위 |
|---|---|
| Per-Tensor | 전체 Tensor |
| Per-Out-Channel | Weight 출력 Channel별 |
| Per-Token | Activation Token별 |
| Per-Head | Attention Head별 |
| Per-Group | 일정 개수 데이터별 |

공유 범위가 작아지면 Scale 메모리/처리 비용이 증가하지만 Outlier 영향이 국소화되어 오차 감소 가능. X(T,Ci), W(Ci,Co)에서 X Scale(T,1), W Scale(1,Co), 출력(T,Co). 대칭 양자화라면 정수 누적 후 Scale을 Broadcasting할 수 있다.

## 3. Decision Timing and Optimization
### Static / Dynamic
Weight는 보통 사전 양자화. Activation 값은 입력마다 변하지만 Scale까지 매번 바꿀 필요는 없다.
- Static: Calibration 데이터로 Min/Max, Scale, Zero Point 사전 결정.
- Dynamic: Runtime Activation의 범위와 Scale 계산. 분포 변화 대응에 유리하지만 연산 비용 추가. Layer별 조합 가능.
- MSE: 여러 Scale/Clipping 후보의 원본과 복원값 평균제곱오차를 계산해 최소값 선택. Entropy 기반 범위 결정도 가능. 배포 전 계산이며 모델 최종 정확도 자체의 측정은 아님.

### PTQ
학습 완료 모델을 일반적인 재학습 없이 양자화. Calibration → 범위 및 Scale 결정 → Quantization → 배포.
- Clipping: Outlier를 경계값으로 제한. 예: 최대 256 → 5, S=256/127 → 5/127. 작은 값이 0으로 사라지는 문제 완화.
- RTN: 가장 가까운 값으로 반올림.
- AdaRound: 개별 Weight보다 Layer 출력 오차를 줄이는 올림/내림 결정. BRECQ는 Block 재구성 기반 최적화.
- OBQ: Hessian(2차 미분, Loss 민감도)을 활용하여 Loss 증가가 작은 Weight부터 양자화하고 나머지 Weight 보정. Offline 비용 증가, 동일 Format/Kernel이면 Runtime 추가 비용 없음. GPTQ는 대규모 모델에 효율적으로 적용한 방식.
- 기본 PTQ는 모델 역전파 재학습 없이 진행하지만 고급 PTQ는 Weight 보정이나 양자화 파라미터 Gradient 최적화를 할 수 있다.

### QAT
양자화 오차를 반영해 Weight 자체를 재학습한다.
```text
FP32 Weight 유지 → Fake Quantize(Quantize → Dequantize)
→ Forward → Loss → Backward(STE) → FP32 Weight Update → 반복
→ 최종 양자화 모델 배포
```
STE: round의 미분이 대부분 0이므로 Backward에서 미분을 1로 근사하여 Gradient 전달. 구현에 따라 clipping 범위 밖은 차단할 수 있다.
Loss는 모델 목적에 따라 MSE, Cross Entropy 등 선택. 작은 Gradient 업데이트를 보존하기 위해 높은 정밀도 Weight 유지.
PTQ부터 적용하고 정확도가 부족하면 QAT 검토. 동일 Format/Kernel이면 단말 비용은 유사하며 QAT는 낮은 Bit에서 정확도 회복에 유리할 수 있다. CNN/BERT는 QAT 적용이 비교적 용이하고 LLM은 학습 비용 때문에 PTQ가 널리 사용된다. 강의의 Llama-2 학습 비용 예시는 전체 학습 비용이지 QAT 비용이 아니다.
강의 실험: MobileNet에서 Per-Tensor PTQ 정확도 손실이 컸고 Per-Channel 및 QAT로 개선. 수치 암기 불필요.

## 4. What to Quantize
- Weight: 모델 Storage, RAM, Memory Traffic 절감.
- Activation: Runtime Memory 및 연산 효율.
- KV Cache: 토큰에 따라 누적되는 Cache Memory.
- W3A16: Weight 3bit, Activation 16bit. W4A8KV4: Weight 4bit, Activation 8bit, KV 4bit.
Weight는 배포 전 양자화, Activation/KV Cache는 실제 추론 중 생성되며 사전에 정한 양자화 방식과 기준을 적용.

## 5. Preprocess and Realization
### Preprocess
- Clipping: 극단값 제한.
- Weight Equalization: 인접 Layer의 대응 Channel에 반대 방향 Scale 적용. 100×1 = 10×10. 양자화 전 출력 유지하면서 Weight 범위를 균등화. ReLU처럼 양의 Scale에 대해 동차성을 만족하는 함수에서 가능, GELU/Sigmoid/Softmax는 단순 적용 시 출력 유지 보장 없음. Activation 양자화 시 별도 검증.
- Smoothing: Activation 부담을 Weight에 이전.
- Rotation: 큰 값을 여러 차원으로 분산.

### Realization
| 방식 | Storage | Weight RAM | 변환 비용 |
|---|---|---|---|
| 전체 Dequantize 후 FP16 연산 | 감소 | 다시 증가 | Loading 때 |
| On-the-fly 부분 복원 | 감소 | 감소 가능 | 추론 중 |
| Real 저정밀 Kernel | 감소 | 감소 가능 | Scale 적용 등 |

Fake Quantization은 양자화 오차 시뮬레이션이며 실제 저비트 저장을 보장하지 않는다. Weight-only Kernel은 압축된 Weight를 읽고 필요한 부분만 복원할 수 있다.
정수 MatMul: (4×0.1)×(6×0.2) = (4×6)×(0.1×0.2). 개별 Dequantize 없이 정수 곱셈 및 누적 후 Scale 적용. 고정 Zero Point 항을 Precompute하고 Fixed-point/Bit Shift 활용. Dynamic Zero Point라면 사전 계산 제약. 행렬 곱셈 횟수 자체는 동일.
Activation Quant/Dequant Overhead: Q/K/V MatMul은 INT8 가능하지만 LayerNorm, Softmax는 강의 사례에서 FP16 유지. 정수 구현이 원천적으로 불가능한 것은 아님.
- Operation Fusion: LayerNorm/GELU + Quantize, GeMM + Dequantize를 통합하여 Kernel Launch, 중간 Tensor Memory Read/Write 감소. 내일 상세 학습.
- I-BERT: GELU, Softmax 등 비선형 연산을 정수 기반 근사로 바꿔 변환 비용 절감. 근사 오차 검증 필요.

## LLM Quantization (응용 챕터)
### Weight / Activation Variance
Activation은 Layer/Token별 범위가 크게 달라 Token-wise + Dynamic이 대표적. Weight는 고정이며 Long-tail, Head별 분포 차이로 Group-wise + Static을 사용 가능.

### Weight-Activation Quantization
| 기술 | 원리 |
|---|---|
| LLM.int8 | 일반 Feature INT8, Outlier Feature FP16으로 별도 MatMul 후 합산. 분리 및 합산 오버헤드 |
| SmoothQuant ★ | 고정 Channel의 Activation Outlier 부담을 Weight로 이전. XW=(X/S)(SW). LayerNorm을 나누고 FC Weight를 곱한다 |
| QuaRot ★ | Hadamard 기반 직교 회전으로 Outlier 분산 |
| SpinQuant ★ | 양자화 오차를 줄이는 회전 행렬 학습 |

SmoothQuant 예: 100×1=10×10. Rotation 예: [20,0,0,0] → [10,10,10,10]. 직교 R에 대해 XW=(XR)(R^T W). 양자화 전 결과 유지. Rotation 적용 방향은 Tensor Shape에 따라 결정.

### Weight-Only Quantization — 중요 성능 포인트
**강의 핵심: Weight가 모델 메모리의 큰 부분을 차지하는 경우, Weight만 양자화해 보자는 접근이다. 특히 메모리 크기 절감 그 자체보다 메모리 접근에 소요되는 시간을 줄이는 것이 중요하다.**
- W8A8도 Decode에서는 Memory-bound일 수 있다.
- W4A16은 Weight만 4bit로 저장하고 Activation은 16bit 유지.
- 혼합 정밀도 때문에 곱셈 자체의 가속은 제한적일 수 있지만 Weight Memory Traffic을 줄여 추론 시간을 단축할 수 있다.
- 정확히는 개별 DRAM 접근의 물리적 Latency를 줄인다는 뜻이 아니라, 읽어야 할 총 Byte 수와 전송/대기 시간을 줄인다는 의미.
- Decode는 작은 Batch에서 Weight 읽기 병목이 되기 쉽고 Prefill은 계산 병목이 될 수 있다. 긴 Context에서는 KV Cache도 큰 메모리를 차지할 수 있음.
| 기술 | 핵심 |
|---|---|
| GPTQ | Hessian 기반 Weight 양자화 오차 보상 |
| AWQ ★ | Activation을 분석해 중요한 Weight Channel 보호. 확대→양자화→축소를 시뮬레이션하고 최적 Scale 탐색 |
| QLoRA | NF4 등으로 양자화한 Weight 고정, LoRA Adapter만 Fine-tuning |
| Double Quantization | Scale 자체도 양자화해 부가 저장 비용 절감 |

## 시험 대비 — 실제 AVD Jupyter Notebook 기준
강사 안내: 코딩형 시험이므로 세부 논문보다 실제 빈칸 구현 중심. 아래 우선순위는 실습 확인에 기반한 분류이며 확정 출제 범위가 아님.

### Basic Quantization Lab
[노트북](hands_on/Practice_materials/1.%20%5BAVD%5D%20Basic%20Quantization%20Lab.ipynb)
| 함수 | 빈칸 핵심 |
|---|---|
| linear_quantize | Scale 나누기, round, Zero Point |
| get_quantization_scale_and_zero_point | S/Z 공식 |
| quantized_linear | 누적 Output에 input_scale * weight_scale / output_scale, output_zero_point |
| quantized_conv2d | FC와 같은 Output Scaling, Shape 차이 |
| k_means_quantize | K=2^bitwidth, Codebook Index 복원 |
| update_codebook | Cluster별 평균으로 Centroid 갱신 |

llama.cpp: Qwen3.5-4B GGUF, Q8_0, Q4_0, Q4_1, Q4_K, MXFP4_MOE, IQ4_NL 비교. 크기, 생성 결과, Perplexity 확인.

### Advanced Quantization Lab
[노트북](hands_on/Practice_materials/2.%20%5BAVD%5D%20Advanced%20Quantization%20Lab.ipynb)
| 함수 | 빈칸 핵심 |
|---|---|
| pseudo_quantize_model_weight_scaleup | AWQ: topk로 중요 1% Channel, 곱하기/나누기 |
| auto_scale_block | AWQ: Scale 후보 계산 및 출력 MSE 최소값 탐색 |
| smooth_ln_fcs_by_scale | SmoothQuant: LN weight/bias div_, FC weight mul_ |
| smooth_ln_fcs | SmoothQuant: Activation/Weight Scale의 alpha 거듭제곱 |
| rotate_model_weight | Rotation: Embedding/Linear 행렬 곱 방향, Transpose |

GPTQ, QLoRA, Double Quantization, LLM.int8은 확인한 두 문제용 노트북에서 직접 구현 빈칸을 찾지 못함. NF4, MXFP4/NVFP4 등은 우선 개념 중심. 정답 노트북은 아직 대조하지 않음.

## 성능 분석 관점 — 강의에서 논의한 과제 후보
- Weight 압축이 실제 Memory Traffic 및 읽기 시간을 감소시키는지 (가장 중요한 Weight-only 포인트).
- Loading Time, Peak RAM, Prefill/Decode Latency, Tokens/sec, Accuracy 비교.
- INT4 저장 후 전체 FP16 복원인지, 부분 복원인지, Real Kernel인지 확인.
- Static/Dynamic Scale 계산 비용, Mixed Precision 및 Quant/Dequant Overhead 확인.
- Operation Fusion 전후 Kernel 실행 횟수 및 중간 Tensor Memory Read/Write 비교.
- CPU/GPU/NPU 실제 실행 및 Fallback 여부 확인.
- KV Cache 양자화 전후 입력 길이에 따른 메모리 증가 비교.

## 핵심 기억
1. Linear의 Scale/Zero Point/Quantize/Dequantize 공식.
2. Scale 공유 범위, Static/Dynamic, PTQ/QAT/STE 구분.
3. AWQ는 중요한 Weight 보호, SmoothQuant는 Activation 부담 이전, Rotation은 Outlier 분산.
4. Weight-only는 Memory Traffic 및 전송 시간 절감이 핵심. 연산 가속과 별개로 추론 성능이 개선될 수 있다.

오전 개념 강의 정리 완료. 오후 실습은 별도 기록.


## 추가 강의: Llama.cpp Quantization (실제 구현 사례)

앞에서 학습한 양자화 기술이 실제 모델 Format으로 사용되는 사례.

| 계열 | Format 예시 | 기법 |
|---|---|---|
| Legacy block quant | Q4_0, Q5_0, Q8_0 | Symmetric, Scale |
| Legacy block quant | Q4_1, Q5_1 | Asymmetric, Scale + Min |
| K-quant | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | Mixed Precision 형식 및 Double Quantization 계열 (256 Weight Superblock, Scale/Min 압축) |
| IQ / I-quant | IQ1, IQ2, IQ3, IQ4 | 입력 Activation 기반 중요도(imatrix), Codebook/VQ 등 |
| Non-linear | IQ4_NL | 비등간격 양자화 |
| Ternary | TQ1_0, TQ2_0 | Weight를 -1, 0, +1로 표현. 각각 Base-3 Packing, 2-bit Scalar Packing |
| FP4 | MXFP4, NVFP4 | FP4 + Shared Scale |
| Ultra-low-bit | Q1_0, Q2_0 | 강의 표의 1/2-bit Block Quant 분류 |

I-quant의 Importance-aware 개념은 GPTQ와 관련되지만 GPTQ 알고리즘 자체와 동일하지는 않다.

### 실제 Basic Lab 적용 Format
- Q8_0, Q4_0, Q4_1, Q4_K, IQ4_NL, MXFP4.

### 성능 분석 포인트
- Double Quantization: Scale 저장 비용이 Weight당 0.5 bit에서 약 0.127 bit로 감소 (강의의 64 Weight / 256 Scale 예시).
- Scale도 복원해야 하므로 추가 Dequantization 비용과 Memory Traffic 감소 효과를 비교해야 한다.
- Format별 모델 크기, Runtime Memory, Weight 읽기 시간, 추론 속도, Perplexity 비교.
