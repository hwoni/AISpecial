# ONDEVICE hwoniproject — On-Device AI Model Efficiency & System Performance Dashboard
작성일: 2026-12-07

## 1. 배경 및 목표

**핵심 목표: 모델 품질 대비 시스템 자원 사용 효율의 적정성 검증.**

기존 제품 바이너리 분석 시스템의 모델별 Storage 정보를 활용하여 신규·변경 AI 모델을 식별하고, 모델 내부 파라미터 및 구조에 맞는 테스트를 수행한다. 예상 자원 요구량과 실제 디바이스 실행 상태, 모델 품질을 연결하는 대시보드를 제공하고 근거 기반 Optimization Point를 제시한다. 단순 경량화나 양자화 자체가 목표는 아니다.

본 과제는 AI 기능 개발이나 모델 학습이 아니라, 신규 모델이 디바이스에 탑재될 때 시스템 성능과 메모리 사용의 적정성을 판단하는 성능 분석 담당자의 검증 체계를 구축하는 것이다.
- 모델 파일의 정적 정보로 예상 자원 요구량을 산출한다.
- 실제 디바이스에서 ADB/Perfetto로 측정하고 예상값과 실측값의 차이를 분석한다.
- 최적화 기술별 Before/After 실험으로 효과와 부작용을 검증한다.
- 원인 후보와 근거, 추가 확인 방법, 개발팀 권고안을 제공한다.
- 신규 모델에 재사용할 수 있는 점검 기준 및 자동 분석 도구를 만든다.
본 문서는 지금까지의 대화에서 논의한 계획이다. 실제 구동 및 측정 결과는 아직 없다.

```mermaid
flowchart TD
 A[신규 모델 파일 및 실행 조건] --> B[Static Analysis]
 B --> C[예상 Weight / Activation / KV Cache / MACs]
 A --> D[ADB / Perfetto Runtime 측정]
 C --> E[Gap Analysis]
 D --> E
 E --> F[원인 후보 및 근거 수집]
 F --> G[조건 변경 실험 / Before After 검증]
 G --> H[개발팀 개선 권고 및 신규 모델 체크리스트]
```

## 2. 핵심 과제 A — 정적 모델 분석 및 예상 Memory Footprint
### 입력 및 파싱
- 초기 대상: ResNet18, ONNX 등 접근 가능한 공개 모델. MobileNetV2 및 LLM으로 확장.
- 포맷별 도구: ONNX Python library, TFLite Interpreter, GGUF Reader, Netron(보안 정책 준수), ExecuTorch export 정보.
- Tensor 이름/shape/dtype, initializer, operator, quantization scale/zero point, packed weight 및 mixed precision, 그래프 연결관계 추출.
- 제조사 전용/암호화 포맷은 분석 불가 또는 제한으로 표시한다. 업무 모델은 승인된 환경에서만 취급한다.

### 산출 지표
| 지표 | 계산 및 해석 |
|---|---|
| Parameters | 학습 파라미터 수; 공유 Weight는 중복 집계하지 않음 |
| Weight Bytes | 실제 저장 dtype 및 packing, scale 등 반영; 이론적 payload와 파일 크기 구분 |
| Activation | Tensor shape × dtype 크기, 입력 조건 명시 |
| Peak live Activation | Tensor lifetime과 그래프 의존관계, skip connection, 동시 보유 구간 분석 |
| KV Cache | 2 × batch × cached tokens × layers × KV heads × head dimension × bytes |
| MACs/FLOPs | 지원 operator별 산출, 계산 규칙 명시 |
| Quantization | Weight/Activation/KV precision 구분; 저장 dtype와 실행 dtype 구분 |

### CNN 예시 (가상)
| Layer | Weight | Output Activation |
|---|---:|---:|
| 1 | 10MB | 50MB |
| 2 | 20MB | 30MB |
| 3 | 30MB | 20MB |
| 4 | 40MB | 5MB |
| 합계 | 100MB | 105MB |

순차 실행, 입력/출력 동시 보유, 사용 종료 즉시 재사용 가정 시 Layer 2에서 50+30=80MB의 live activation peak. 전체 Weight가 상주한다면 모델 관련 예상량 180MB. 105MB는 출력 tensor 크기의 합이며 peak가 아니다. 최초 입력, workspace, runtime overhead, alignment, allocator 및 backend 추가 할당은 제외한 예시다. 실제 schedule/fusion/in-place/tiling/동적 shape에 따라 추정값은 달라진다.

LLM 예: Llama2-7B MHA FP16, batch 1, 32 layers, hidden 4096, context 4096이면 KV Cache 2 GiB. GQA/MQA는 KV head 수를 반영한다. Cache 예약 용량과 실제 사용량은 구분한다.

## 3. 핵심 과제 B — 실제 RAM 및 성능 측정
| 구간 | 확인 사항 |
|---|---|
| 실행 전 | baseline, 프로세스 및 시스템 상태 |
| Runtime 초기화 | framework 및 driver overhead |
| Model Loading | cold/warm loading, file mapping, Weight residency |
| 추론 시작/Prefill | TTFT, temporary allocation, peak |
| Decode | TPOT, tokens/s, token 간격, KV Cache 증가 |
| 종료/반복 | retained buffer, 재사용, 증가 추세 |
| Model Unload | 해제 여부, 공유 base 및 cache 정책 |

도구:
- ADB: dumpsys meminfo, /proc/PID/smaps 및 smaps_rollup, /proc/meminfo, top -H, dumpsys thermalservice (권한에 따라 제한).
- Perfetto: sched_switch/wakeup, CPU frequency, rss_stat, process stats, GPU work/counters/memory, DMA-BUF 관련 이벤트(지원 시), runtime trace marker.
- Runtime: backend allocation/delegation/fallback 로그, tensor allocation/precision, llama-bench 및 앱 구간 계측.
- GPU/NPU는 모바일 DRAM을 공유할 수 있다. GPU Memory/RSS/DMA-BUF는 서로 겹칠 수 있으므로 단순 합산 금지. 동일 accounting scope 및 단위로 비교한다.
- Perfetto utilization만으로 Weight 위치, 실제 연산 dtype, memory-bound를 확정할 수 없다. runtime 로그 및 counter 또는 조건 변경 실험이 필요하다.
- sampling peak는 순간적인 allocation을 놓칠 수 있으므로 가능한 경우 이벤트 기반 계측을 병행한다.

## 4. 핵심 과제 C — Gap Analysis 및 원인 후보 판별
예상값은 가정을 가진 모델 payload/live tensor 추정치이며 시스템 실측의 절대 합격 기준이 아니다. 차이를 정상 overhead와 미설명 비용으로 분류한다.

| 관측 패턴 | 원인 후보 | 확인 실험/근거 | 권고 후보 |
|---|---|---|---|
| 로딩 후 예상 Weight보다 크게 증가 | 중복, unpack/dequantize, preallocation | file/anon RSS, allocation log, CPU/GPU 비교 | 공유 및 변환 방식 검토 |
| INT4인데 메모리 감소 제한 | scale, mixed precision, FP16 변환, workspace | tensor dtype/packing, runtime allocation | precision 유지 및 kernel 검토 |
| 특정 추론 구간 급증 | Activation/workspace | layer marker, 입력 shape 변경 | fusion, buffer reuse |
| context 길이에 비례한 증가 | KV Cache | context sweep, cache dtype/예약량 확인 | GQA/MQA, KV quantization 검토 |
| 반복 추론 후 지속 증가 | cache 확대, 누수 후보 | warm 반복, plateau 및 unload 확인 | buffer lifetime 검토 |
| CPU/GPU buffer 동시 증가 | 공유 또는 복사/중복 | allocation identity, DMA-BUF, copy trace | zero-copy 검토 |
| GPU activity 낮고 latency 높음 | memory stall, fallback, launch/sync 등 | counter, backend log, 조건 변경 | 원인에 따른 backend/kernel 개선 |
| 클럭 증가 대비 속도 개선 작음 | memory-bound 등 | clock sweep, bandwidth/stall, thermal 통제 | boost 정책 검토 |
| 최초에만 큰 비용 | 초기화/compile/packing | cold/warm 반복 | 로딩 정책 검토 |

원인 판정 등급: 관측 사실 → 원인 후보 → 추가 실험으로 지지됨 → allocation/operator 등 직접 근거로 확인됨. 자동 도구는 근거가 없는 Root Cause를 단정하지 않는다.

## 5. 과제 D — 최적화 기술 Before/After 검증
동일 device/runtime/model/input 조건을 유지하고 한 번에 한 변수를 변경한다. 모델 크기 비교처럼 동일 모델 유지가 불가능한 경우 품질 및 구조 차이를 명시한다.

| 실험 | Before → After | 검증 지표 |
|---|---|---|
| Weight Quantization | FP16 → INT8/INT4 | 로딩, PSS/RSS, peak, TTFT, TPOT, 품질 |
| KV Quantization | FP16 → 지원되는 저정밀 cache | context별 메모리, decode, 품질 |
| Input/Context | 작은 → 큰 입력 | activation/KV 증가율, peak |
| Hardware Backend | CPU → GPU/NPU | latency, utilization, memory, power, fallback |
| CPU Threads | 2 → 4 → 8 | scheduling, latency, energy |
| Loading | cold → warm; 지원 옵션별 비교 | loading time, memory |
| Buffer Reuse / Fusion | 지원하는 옵션 또는 빌드 비교 | peak, traffic, latency |
| Model Size | 소형 vs 대형 | RAM, latency, 품질 |
| 지속 추론 | 초기 vs 장시간 | thermal throttling, throughput, energy |

Prefill은 GEMM 중심, Decode(batch 1)는 GEMV 중심의 경향. Arithmetic Intensity=FLOPs/Memory Traffic; Roofline 상한=min(peak compute, bandwidth×intensity). HBM/PIM은 하드웨어 설계 기술이며 즉시 적용할 SW 옵션이 아니다. 개발 구현이 필요한 개선안은 직접 구현 의무가 아니라 개발팀 권고로 구분한다.

## 6. 과제 E — LoRA 성능 및 메모리 분석
핵심 질문: Base Model이 실제로 공유되는가? Adapter 로딩/교체 및 추가 연산 비용이 적정한가?
LoRA: W' = W + (alpha/r)BA (행렬 방향은 구현에 따라 표기 다름).
Linear W의 입력 d_in, 출력 d_out이면 adapter parameter 수 = r×(d_in+d_out), 적용 layer별 합산. 별도 LoRA 경로의 추가 MACs는 입력 벡터당 대략 동일한 수이며 merge된 dense weight의 추론에는 별도 LoRA MACs가 필요하지 않다.

4096×4096 Linear 하나, FP16 가정:
| 항목 | Parameters | Weight payload |
|---|---:|---:|
| Base | 16,777,216 | 32 MiB |
| Rank 4 | 32,768 | 64 KiB |
| Rank 8 | 65,536 | 128 KiB |
| Rank 16 | 131,072 | 256 KiB |
| Rank 32 | 262,144 | 512 KiB |

| 실험 | 점검 지표 및 원인 후보 |
|---|---|
| Base only vs Base+Adapter | 추가 메모리, TTFT/TPOT, 추가 연산 경로 |
| Adapter A→B→A | switching/loading time, peak, 이전 adapter retained 여부 |
| 단일 vs 다중 Adapter | Base Weight 공유 및 중복 로딩, cache 정책 |
| Rank 4/8/16/32 | 예상 payload/MACs 대비 실측, 품질 차이 |
| Merge vs unmerged | merge 시 temporary peak, 로딩/교체 비용, 추론 성능 |
| CPU/GPU/NPU | LoRA 연산 delegation 및 fallback/copy 여부 |

예: Base 1GB, Adapter A/B 각 10MB이면 공유 구조의 Weight payload는 1.02GB, 별도 Base 복제 구조는 약 2.02GB(가상, overhead 제외). 실제 물리 중복은 mapping/공유 및 allocation 근거로 확인한다. 병합된 Weight의 별도 인스턴스는 제품 요구에 따라 정상일 수도 있다. 동적 adapter 교체 및 NPU 가속은 runtime/SDK 지원 확인 후 진행하며 adapter 간 품질 및 cache 재사용 가능성도 확인한다.

## 7. 과제 F — 모바일 시스템 영향
AI 자체가 빨라도 시스템 품질이 저하되는지 확인한다.
- AI idle vs active: 동일 UI 스크롤/애니메이션의 frame time, jank, missed frames.
- AI와 일반 앱 동시 사용: CPU scheduling 및 GPU contention, memory pressure, LMK, app launch/resume.
- 장시간: thermal/frequency, energy per token 또는 task, 속도 변화.
- 기존 Android 성능 분석 경험을 활용하며 AI와 시스템 성능 간 trade-off를 제시한다.

## 8. 신규 모델 탑재 점검 체크리스트
- [ ] 모델 버전/포맷/parameter/precision/operator 및 입력 조건 확인
- [ ] Weight/Activation/KV Cache 및 예상 메모리 산출 (가정 명시)
- [ ] Loading 전후, peak, 반복 및 unload 메모리 측정
- [ ] 양자화 효과와 실행 precision 확인
- [ ] Prefill TTFT / Decode TPOT, throughput 및 품질 확인 (CNN은 inference latency)
- [ ] 실제 backend delegation, fallback, copy 확인
- [ ] LoRA 적용 시 base 공유, switching, rank, merge 비용 점검
- [ ] CPU/GPU/NPU 효율 및 발열/전력 검증
- [ ] UI jank, memory pressure 등 시스템 영향 확인
- [ ] 이전 버전/기준 모델 대비 regression 확인
- [ ] 이상 후보, 근거, 재현 조건 및 개발팀 권고안 기록

판정 기준은 제품별 latency/memory/power/quality budget 및 반복 실측 baseline에 맞춰 설정한다. 보편적인 임의 임계값을 적용하지 않는다.

## 9. 실습 순서 및 우선순위
1. MVP: ResNet18 ONNX 정적 분석(Python) → Weight 및 live activation 추정 → Android runtime 실측 → gap report.
2. FP16/INT8 등 지원 모델로 동일 모델 양자화 전후 검증. MobileNetV2와 구조별 peak 비교.
3. Qwen3 0.6B 등 소형 LLM으로 llama.cpp/llama-bench CPU baseline 구축. context, weight/KV quantization, CPU/GPU 비교.
4. LoRA adapter 로딩/교체 및 base 공유 검증.
5. 지원 시 ExecuTorch 및 NPU, 시스템 영향 분석 확장.
6. 자동 수집/분석/리포트, 신규 모델 regression 점검 체계 구축.

실험 전 칩셋, Android 버전, runtime 빌드/commit, 모델 hash, precision, input/output shape 및 token 수, thread/batch, 온도, 전원 상태를 기록한다. warm-up과 반복 측정, median/p95, 품질 기준을 명시한다. CPU/GPU/NPU 지원이나 기기 권한은 아직 확인하지 않았다.

## 10. 최종 산출물
| 산출물 | 내용 |
|---|---|
| Static Model Analyzer | 파라미터/양자화/tensor/operator 분석 및 예상 RAM |
| Runtime Collector | ADB/Perfetto 및 runtime log 수집 |
| Gap Analyzer | 예상 대비 실제 차이 및 원인 후보/근거 |
| Optimization Validation DB | 조건별 Before/After, 성능/메모리/품질 trade-off |
| LoRA 검증 가이드 | adapter 관리 및 공유 효율 |
| 신규 모델 Checklist | 표준 점검 항목과 제품별 기준 |
| Regression Report | 버전 비교 및 개발팀 권고 |

예시 리포트(가상): CNN 예상 payload+live activation 180MB, 동일 범위 실측 350MB, 차이 170MB. 로딩/특정 layer에서 증가 관측. Weight 중복과 workspace는 원인 후보이며 allocation 근거 확인 전 확정 금지. 다음 실험과 개선 권고를 명시.


## 11. 제품 바이너리 연계 및 모델별 효율 검증 대시보드

### 11.1 전체 아키텍처

```mermaid
flowchart TD
 A[신규 제품 바이너리] --> B[기존 Storage 분석 시스템 / Model Inventory]
 B --> C[모델 식별 및 변경 감지]
 C --> D[Static Model Profiler]
 D --> E[예상 Memory / MACs / Precision]
 D --> F[모델 특성별 Test Case 선정]
 F --> G[Device Runtime Test]
 G --> H[ADB / Perfetto / Runtime Log]
 E --> I[Gap & Trade-off Analysis]
 H --> I
 Q[모델 품질 평가 결과] --> I
 I --> J[Model Efficiency Dashboard]
 I --> K[Optimization Point 및 추가 검증 방법]
 J --> L[제품 / 버전별 Regression 관리]
 K --> L
```

기존 Storage 분석 체계를 재사용하는 것을 우선한다. 제품 빌드, 모델 경로, 모델 hash, format, 파일 크기, 모델 버전을 기록하고 이전 빌드 대비 신규·변경·삭제 모델을 식별한다. 동일 hash라도 runtime/OS/backend 변경에 따라 성능이 달라질 수 있으므로 테스트 재수행 조건에 포함한다. 동일 모델 중복 후보는 hash 등으로 식별하되 실제 공유 여부는 별도로 검증한다.

### 11.2 대시보드 구성

| 영역 | 주요 지표 |
|---|---|
| Model Inventory | 제품 빌드, 모델명, 버전, 경로, hash, format, 변경 이력 |
| Storage | 실제 파일 크기, parameter 수, Weight payload, bits per weight, scale/metadata/padding 등 기타 용량, 중복 후보 |
| Architecture | Layer/operator, tensor shape/dtype, 모델 구조 및 입력 조건 |
| Precision | Weight/Activation/KV Cache의 저장 및 실제 실행 precision |
| Expected Resource | Weight, peak live activation, KV Cache, MACs/FLOPs 추정 |
| Actual Resource | RAM/PSS/RSS, peak, DMA-BUF 등 지원되는 지표와 accounting scope |
| Execution | CPU/GPU/NPU backend, delegation/fallback, scheduling 및 utilization |
| Performance | Loading/Unloading, latency, TTFT, TPOT, throughput |
| Model Quality | Accuracy, Perplexity, task별 품질 및 평가 조건 |
| System Impact | UI jank, memory pressure, thermal, power/energy |
| Gap Analysis | 예상 대비 실측 차이, 관측 근거 및 미설명 비용 |
| Optimization | 원인 후보, 추가 확인 방법, 개선 권고, 예상 trade-off |
| Regression | 동일 조건의 이전 빌드/모델 대비 변화, 품질 기준 충족 여부 |

대시보드는 모델별 비교 화면과 모델 상세 화면(구조, 테스트 조건, 구간별 메모리/성능, trace 및 분석 근거 링크)을 제공하는 방향으로 설계한다. 미지원/미측정 지표는 0이 아니라 N/A로 표시한다. 제품별 품질 및 자원 budget은 별도로 설정한다.

### 11.3 모델 특성 기반 테스트 선정

| 특성 | 테스트 |
|---|---|
| 공통 | Cold/warm loading, inference 반복, unload, peak RAM, 발열 및 시스템 영향 |
| CNN | Input resolution/batch별 latency 및 activation peak |
| Vision Transformer | Patch/token 수 변화에 따른 latency, 메모리 및 연산량 |
| LLM | Context sweep, KV Cache, prefill TTFT, decode TPOT/throughput |
| Quantized Model | 동일 baseline 대비 storage/RAM/latency/품질, 실행 precision과 kernel 지원 확인 |
| LoRA | Base 공유, adapter switching/rank/merge, 추가 메모리 및 latency |
| Streaming TTS | 첫 오디오 응답 시간, real-time factor, streaming buffer 및 끊김 |

모델 구조·입력 조건·precision·runtime 지원 정보를 바탕으로 테스트 템플릿을 선택한다. 자동 실행이 불가능한 기능은 수동 계측 또는 기존 테스트 결과 연계 대상으로 표시한다. 테스트 케이스, 환경, 입력 데이터, 반복 횟수 및 결과를 함께 저장한다.

### 11.4 품질 대비 자원 효율 및 최적화 판단

양자화는 필수 권고가 아니다. FP16/FP32 등 적절한 baseline 대비 Storage, RAM, latency, 전력/에너지와 모델 품질을 함께 비교한다. Perplexity는 낮을수록 좋지만 실제 서비스 품질과 동일한 지표가 아니므로 task별 품질을 별도로 확인한다. 동일 tokenizer, 평가 데이터 및 평가 설정에서 비교한다. 품질 평가는 기존 담당 조직 결과를 연계할 수 있으며, 결과 미확보 시 품질 판단을 보류한다.

```mermaid
flowchart TD
 A[Baseline 대비 변경 모델] --> B[Storage / RAM / Latency / Energy 비교]
 A --> C[Perplexity / Accuracy / Task Quality 비교]
 B --> D[Trade-off Analysis]
 C --> D
 D --> E{품질 및 제품 자원 기준 충족?}
 E -->|충족 및 유의미한 개선| F[적용 검토 권고]
 E -->|품질 저하 또는 자원 비효율| G[Precision / Runtime / 구조 재검토]
 E -->|측정 부족| H[판단 보류 및 추가 테스트]
```

| 관측 현상 | Optimization Point 후보 |
|---|---|
| 동일 parameter 수에서 Storage 증가 | dtype/packing/metadata/중복 Weight 변경 확인 |
| 예상 Weight 대비 로딩 RAM 과다 | Weight 복제, dequantization, 사전 할당 확인 |
| INT4인데 RAM/latency 개선 미미 | 실행 precision, kernel 지원, fallback/변환 비용 확인 |
| Context 증가에 따라 RAM 급증 | KV Cache 구조, 예약 용량, precision 확인 |
| 낮은 GPU activity와 높은 latency | Memory stall, fallback, launch/synchronization 후보 확인 |
| 반복 추론 후 지속적인 메모리 증가 | Buffer lifetime, cache 확대, 해제 정책 확인 |
| 양자화 이후 품질 기준 미충족 | Mixed precision 또는 다른 양자화 방식 검토 |
| AI 실행 중 UI jank 증가 | Scheduling, CPU/GPU 및 메모리 자원 경합 확인 |

각 권고는 관측 사실, baseline 대비 변화, 원인 후보, 근거 수준, 추가 검증 방법, 개선 방향을 포함한다. 실제 원인 확정과 개발팀 권고는 직접 근거 및 재현 실험에 기반한다. 단일 효율 점수로 서로 다른 task의 품질을 임의 비교하지 않는다.

### 11.5 구현 로드맵 (기존 과제 A~F를 제품 검증 플랫폼으로 연결)

1. 기존 바이너리 분석 시스템과 연계 가능한 Model Inventory 및 변경 감지 설계.
2. 공개 ResNet18 ONNX로 파라미터/precision/구조 자동 추출, 모델 프로파일 DB 및 Storage breakdown 구축.
3. 예상 Weight/Activation/MACs 산출 및 정적 분석 대시보드 MVP.
4. 모델 특성별 테스트 템플릿 및 Android ADB/Perfetto runtime 수집, 공개 CNN에서 소형 LLM으로 확장.
5. 예상값·실측값 비교 및 모델/제품 버전별 대시보드.
6. 근거 기반 Optimization Point 후보 추천 및 추가 테스트 연결.
7. 모델 품질 평가 결과 연계, 제품별 품질/자원 기준 및 regression 검증 자동화.

Phase 1~3을 초기 우선순위로 한다. 품질 지표와 평가 조건의 데이터 스키마는 초기부터 정의하되 자동 연계는 담당 조직과 데이터 접근 조건 확인 후 구현한다. 실제 제품 바이너리 접근, 모델 format 파싱, runtime 제어, 품질 데이터 연계 및 디바이스 권한은 미확인 상태다. 개인 GitHub에는 공개 모델을 활용한 설계 및 실습만 기록하고 사내 바이너리/모델/측정 데이터는 승인된 환경에서만 취급한다.

### 11.6 추가 최종 산출물

- Model Inventory / Static Model Profile DB
- 모델 특성 기반 Test Case Selector 및 Runtime Test Runner
- Model Efficiency & System Performance Dashboard
- Quality–Resource Trade-off Report
- 근거 기반 Optimization Point 및 Regression Report

현재는 설계 단계이며 대시보드, 자동 테스트 및 제품 연계 기능은 아직 구현하거나 검증하지 않았다.

## 참고 실습 도구
- https://github.com/ggml-org/llama.cpp
- https://github.com/pytorch/executorch
- https://perfetto.dev/docs/data-sources/gpu
- https://github.com/lutzroeder/netron

기존 강의 요약 ONDEVICE/1day_intro.md는 보존한다. 본 문서는 독립적인 성능 분석 과제 계획으로 관리한다.
