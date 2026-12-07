# On-device AI 1일차 — Intro
2026-12-07 | 오전 강의 및 질의 기록

> 범위: 오늘 대화에서 다룬 LLM 추론, 메모리, 연산 병목, 경량화, 배포 Runtime 및 ExecuTorch. 강의 원본은 수정하지 않는다. 아래 실습 과제는 강의 내용을 바탕으로 추가한 제안이며 측정 결과가 아니다.

## 1. Transformer 모델과 추론
- Encoder-only: 입력 이해 및 특징 추출 (BERT, ViT).
- Encoder-Decoder: 입력 이해 후 Cross Attention을 이용한 출력 생성 (T5, BART).
- Decoder-only: Causal Self-Attention으로 다음 토큰 생성 (GPT, LLaMA).
- GPT는 Prefill과 Decode 모두 동일한 모델 Weight를 사용한다. 학습과 Prefill은 구분한다.

```mermaid
flowchart TD
 A[입력 토큰] --> B[Prefill: 전체 입력 병렬 처리]
 B --> C[첫 토큰 생성 및 KV Cache 저장]
 C --> D[Decode: 새 토큰과 기존 KV Cache]
 D --> E[다음 토큰 생성 및 Cache 추가]
 E --> D
```

## 2. 연산 방식과 Roofline
| 구분 | 연산 | 특성 |
|---|---|---|
| CNN | Conv, GEMM | 공간 위치별 Weight 재사용 |
| LLM Prefill | GEMM | 여러 토큰 병렬 처리, Compute-bound 경향 |
| LLM Decode (batch 1) | GEMV | Autoregressive, Memory-bound 경향 |
| Decode batching | GEMM | 여러 요청 간 Weight 재사용 |

- GEMM: 행렬×행렬, GEMV: 행렬×벡터.
- Masked GEMM: 강의에서 언급한 Causal Attention의 미래 토큰 참조 제한. 모든 GEMM에 Mask가 적용되는 것은 아니다.
- FLOPs: 연산 횟수, TFLOPS: 초당 부동소수점 연산량.
- Arithmetic Intensity = FLOPs / Memory Traffic(Bytes).
- Roofline 성능 상한 = min(Peak Compute, Bandwidth × Arithmetic Intensity).
- GPU 연산 능력이 충분해도 Weight/KV Cache 공급이 느리면 Memory-bound가 된다. HBM은 대역폭 확대, PIM(Processing-In-Memory)은 데이터 이동 감소, Batching은 Weight 재사용 증가가 목적이다.
- 실제 병목은 모델, 입력, Batch, 하드웨어에 따라 달라진다.

## 3. CNN: Parameters, Activations, MACs
RGB 224×224, Conv 11×11, output channel 96, stride 4, padding 2 가정.
- Weight shape: (96,3,11,11), 34,848개 (bias 포함 34,944).
- Output: (96,55,55), Activation 290,400개.
- MACs: 290,400 × 363 = 105,415,200. 곱셈과 덧셈을 각각 세면 약 210.8M FLOPs.
- FP16 Weight: 69,696 Bytes (bias 제외).
- 각 Layer의 Weight는 학습된 고정값이고 이전 Layer의 Activation이 다음 Layer 입력이 된다. Stride/Padding은 Weight 개수가 아닌 Output 크기와 MACs에 영향을 준다.

```mermaid
flowchart LR
 A[Input] --> B[Layer 1]
 W1[Weight 1] --> B
 B --> C[Activation 1]
 C --> D[Layer 2]
 W2[Weight 2] --> D
 D --> E[Activation 2]
```

## 4. 메모리 (강의 13~15p)
- Weight: 모델 로딩에 필요한 정적 데이터. 실제 DRAM은 mmap, 런타임 버퍼, 복제 및 변환, 가속기 공유 버퍼에 따라 달라진다.
- Activation: 계산 중 발생하는 중간 결과. Buffer 재사용으로 정적으로 보일 수도 있다.
- 13p: CNN 초반 큰 Feature Map 때문에 Activation이 높고, 후반 Channel 증가로 Weight가 커지는 경향. MobileNetV2-0.75는 ResNet18 대비 Parameter 용량 약 4.6배 감소하지만 Peak Activation은 약 1.8배 증가 (슬라이드 INT8 기준). 모델 파일이 작아도 작업 메모리가 작다는 보장은 없다.
- 14p: LLM은 Weight + KV Cache + Temporary Activation. 토큰 길이 및 Batch 증가에 따라 KV Cache 증가. Prefill은 주요 projection 연산이 compute-bound, Decode는 memory-bound인 사례를 제시한다.
- 15p: Llama2-7B FP16 Weight 약 14GB. MHA KV Cache = 2×B×S×L×D×P. B=batch, S=sequence length, L=layers, D=hidden dimension, P=bytes. B=1,S=4096,L=32,D=4096,P=2이면 2 GiB, 토큰당 0.5 MiB.
- MQA: 모든 Q Head가 한 KV Head 공유. GQA: 그룹별 KV Head 공유. 일반식은 D 대신 KV head 수×head dimension 사용.
- KV Cache 감소 방법: batch/context/layer 감소, MQA/GQA, KV Quantization, offloading. 정확도/처리량/전송 지연 trade-off 확인.
- ViT/BERT처럼 일반적인 비자기회귀 모델은 생성용 KV Cache가 보통 필요하지 않다.

## 5. 모델 경량화
| 모델 | FP16 Weight 이론값 | INT4 Weight 이론값 |
|---|---:|---:|
| 11B | 22GB | 5.5GB |
| 7B | 14GB | 3.5GB |
| 3B | 6GB | 1.5GB |
- FP16은 16bit 부동소수점, INT4는 4bit 정수 표현. Quantization은 Parameter 개수를 유지하면서 표현 정밀도를 감소시킨다. Scale 등 추가 용량과 품질 손실 가능성 존재.
- Small model은 Parameter 개수 자체를 줄인다.
- Weight 용량과 실제 구동 메모리를 구분한다.

## 6. Small LLM 및 배포 Framework
강의 슬라이드의 모델 예시: Gemini Nano, Gemma, Llama3.2, MobileLLM, Phi-4-mini, Ministral, Minitron, Qwen3. 모델별 최신 사양은 별도로 검증하지 않았다.

PyTorch 학습 → Export/Quantization → Inference Runtime → Hardware Backend → CPU/GPU/NPU/DSP.
Runtime 예시: LiteRT, ONNX Runtime, ExecuTorch, Core ML, TensorRT. ONNX 자체는 모델 교환 포맷이다.
- ExecuTorch (21p): PyTorch 공식 on-device 추론 솔루션.
- AOT compilation: 실행 전 연산 그래프 변환, 대상 하드웨어 최적화 및 Memory Planning.
- Backend Delegation: Apple, Qualcomm, ARM, Exynos, MediaTek, Vulkan 등 대상별 가속.
- PyTorch에서 학습하고 ExecuTorch로 배포하는 흐름. 하드웨어별 Export와 SDK가 필요할 수 있다.
- 미지원 Operator 및 CPU Fallback, 데이터 이동, 동기화로 인해 가속기가 항상 빠른 것은 아니다.

```mermaid
flowchart TD
 A[PyTorch nn.Module] --> B[Export Graph]
 B --> C[Quantization 및 AOT Compilation]
 C --> D[ExecuTorch Program]
 D --> E[Runtime / Backend Delegation]
 E --> F[CPU]
 E --> G[GPU]
 E --> H[NPU]
```

## 7. 개인 실습 과제 — On-device LLM Performance Optimization
목표: 실제 Android 디바이스에서 모델을 실행하고 Perfetto/ADB 기반 병목 분석 → 개선안 적용 → 재측정으로 효과 검증.

### 단계
1. Qwen3 0.6B GGUF로 llama.cpp CPU baseline 구축. 필요 시 Llama3.2 1B/3B, Qwen3 1.7B 추가.
2. 동일 모델/정밀도/입력 조건에서 CPU와 지원되는 GPU Backend 비교. 이후 ExecuTorch 및 NPU 지원 가능성 검토.
3. Perfetto 및 runtime 로그로 Prefill/Decode 구간, CPU scheduling/frequency, GPU activity, operator delegation 및 fallback 확인.
4. 아래 실험에서 병목을 특정하고 개선안을 실제 적용한 뒤 동일 조건으로 반복 측정.

| 실험 | 변경 조건 | 관측 지표 | 개선안 후보 |
|---|---|---|---|
| Backend | CPU vs GPU | TTFT, TPOT, utilization, power | 단계별 최적 Backend, 전환 비용 검증 |
| Thread | 2/4/8 threads | scheduling, TPOT, power | thread 수 및 core 배치 |
| Weight precision | FP16 vs INT4 | PSS/RSS, loading, tokens/s, 품질 | 양자화 |
| Context length | 512/1024/4096 | KV Cache, peak memory, TPOT | KV quantization, context 제한 |
| Prompt length | 짧은/긴 입력 | TTFT, prefill tokens/s | 병렬 연산 최적화 |
| Loading | cold/warm | loading time, PSS | Weight 로딩 최적화 |
| 지속 추론 | 10분 이상 | temperature, throughput, frequency | 전력 및 thermal 정책 검토 |
| Runtime | llama.cpp / ExecuTorch (지원 시) | peak memory, latency, fallback | buffer reuse, fusion, delegation |

### 측정 도구 및 유의사항
- ADB: top -H, dumpsys meminfo, /proc/meminfo, /proc/PID/smaps_rollup, dumpsys thermalservice.
- Perfetto: scheduling, frequency, GPU activity/counter(지원 시), 구간별 trace.
- llama-bench: Prefill/Decode throughput. TTFT/TPOT는 별도로 구간 정의 후 측정.
- DMA-BUF: 공유 버퍼 확인. NPU/GPU counter는 칩셋 및 권한에 따라 제한.
- 모델/Runtime 버전, 빌드 옵션, 칩셋, 입력 및 출력 길이, batch, 온도, 반복 횟수를 고정·기록하고 품질도 비교한다.
- 낮은 GPU utilization만으로 memory-bound를 단정하지 않고 bandwidth/stall/counter 또는 간접 실험을 통해 검증한다.
- ADB 자체가 Backend를 정하지 않는다. Runtime의 옵션, 빌드, 로그를 통해 확인한다.
- 실제 디바이스/SDK 접근 및 가속 지원은 미확인. 측정값과 개선 효과는 아직 없음.

### 성능 개선 체크리스트 (강의 기반 추가 정리)
- 모델 크기: small model, weight quantization.
- Peak memory: activation quantization, buffer reuse, operator fusion.
- KV Cache: MQA/GQA, KV quantization, context 관리.
- Compute-bound: 연산량 감소, 적절한 accelerator, kernel 최적화.
- Memory-bound: Weight 재사용, traffic 감소, bandwidth 개선.
- Runtime: fallback, 복사, 동기화, AOT memory planning.
- 전력/발열: 불필요한 boost 및 데이터 이동 검증.
- 개선 전후 TTFT, TPOT, tokens/s, peak memory, power, accuracy 비교.

참고 실습 링크:
- https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- https://github.com/pytorch/executorch
