# Day 2 Practice 1 — CRAG Data Preprocessing

- 학습일: 2026-12-11
- 실습: [1. Data_preprocessing.ipynb](practice/2일차/%5BLocal%5D_Code/1.%20Data_preprocessing.ipynb)
- 목표: CRAG 평가 데이터 구조 이해, LLM 단독 답변 확인, 검색 결과 전처리 및 자체 RAG Benchmark 설계 이해

## 1. Data Preprocessing Flowchart (실제 실습)

```mermaid
flowchart TD
 A[Set Environment: Library / API 설정] --> B[CRAG JSONL BZ2 파일 로딩]
 B --> C[KG API 연결 확인]
 C --> D[Dataset 구조 확인]
 D --> E[Domain / Question Type / Dynamism]
 E --> F[유형별 대표 질문 추출 및 분포 집계]
 F --> G[LLM 단독 질의]
 G --> H[Ground Truth와 답변 비교]
 H --> I[Search Results 구조 확인]
 I --> J[HTML Parsing: BeautifulSoup]
 J --> K[Text Extraction]
 K --> L[Sentence Chunking: blingfire]
 L --> M[Chunk 길이 확인]
 M --> N[후속 Retrieval 실습 준비]
```

1번은 실제 Retrieval 구현 이전의 준비 단계이다. 질문의 특성과 LLM의 취약점을 살펴보고 검색 대상 텍스트를 전처리한다. 유형별 대표 질문을 확인하는 것이므로 전체 Benchmark에 대한 정량 평가가 완료되는 것은 아니다.

## 2. CRAG Dataset 구조

CRAG(Comprehensive RAG Benchmark)는 질문, 검증용 정답, 검색 결과 등을 포함하는 RAG 평가용 데이터셋이다.

| Key | 역할 |
|---|---|
| interaction_id | 질문 고유 ID |
| query | 사용자 질문 |
| answer / alt_ans | 정답 및 허용 가능한 대체 정답 |
| domain | 질문 분야 |
| question_type | 답변 도출 유형 |
| static_or_dynamic | 정답의 변화 주기 |
| query_time | 질문 및 검색 시점 |
| split | validation / public test 구분 |
| search_results | 미리 제공된 웹 검색 결과 |

Task 1은 질문당 최대 5개 웹 검색 결과를 제공한다. 각 결과에는 page_name, page_url, page_snippet, page_result(전체 HTML), page_last_modified가 있다.

### 파일 로딩

```python
import bz2
import json
from pathlib import Path

file_path = Path("../[Local]_CRAG_dataset/crag_task_1_dev_v4_release.jsonl.bz2")
dataset = []
with bz2.open(file_path, "rt", encoding="utf-8") as f:
    for line in f:
        dataset.append(json.loads(line))
```

현재 작업 위치가 [Local]_Code라는 가정이다. GitHub 확인 당시 압축 데이터셋은 저장소에 없었으므로 로컬 원본 강의자료에서 확보해야 한다. 전체 HTML까지 읽어 RAM에 저장하는 방식은 메모리 부담이 크다. LLM 단독 평가만 수행한다면 필요한 필드만 남기거나 레코드 단위로 처리할 수 있다. 후속 HTML 전처리에는 search_results가 필요하다.

## 3. 질문의 세 가지 분류 기준

| 기준 | 의미 | 실제 RAG 설계 활용 가능성 |
|---|---|---|
| Domain | 어떤 분야인가? | 검색 대상 DB/API 선택 |
| Question Type | 어떤 방식으로 답을 도출하는가? | 검색, 비교, 집계, 추론 전략 선택 |
| Dynamism | 정답이 얼마나 자주 변하는가? | 검색 데이터의 시점과 최신성 결정 |

### Domain (5개)
finance, music, movie, sports, open.

### Question Type (8개)

| 유형 | 의미 |
|---|---|
| simple | 단순 사실 조회 |
| simple_w_condition | 조건이 있는 조회 |
| comparison | 여러 대상 비교 |
| aggregation | 여러 정보 집계 |
| set | 여러 정답 나열 |
| false_premise | 잘못된 질문 전제 검증 |
| post-processing | 검색 결과 계산 또는 추가 가공 |
| multi-hop | 여러 사실이나 관계를 연결 |

### Dynamism (4개)
static, slow-changing, fast-changing, real-time. 정답이 빠르게 변할수록 적절한 시점의 외부 정보 확보가 중요하다. 실제 평가에서는 현재 시점이 아니라 query_time에 맞는 근거를 사용해야 한다.

### 공통 실습 코드

세 코드의 구조는 같고 참조하는 item의 Key만 달라진다.

```python
from collections import Counter

key = "question_type"  # domain / static_or_dynamic
unique_items = {}
for item in dataset:
    if key in item and item[key] not in unique_items:
        unique_items[item[key]] = item

counts = Counter(item[key] for item in dataset if key in item)
print(counts)

example = unique_items["multi-hop"]
question = example["query"]
ground_truth = example["answer"]
gpt_answer = generate_answer(question)
```

unique_items는 각 유형의 첫 번째 예시만 저장한다. Counter는 유형별 질문 개수를 집계하여 데이터 분포를 확인한다. 위 코드는 공통 구조로 재구성한 예시이며 generate_answer는 실습 노트북에 정의된 함수이다.

**중요:** 지금 LLM에 전달하는 것은 query뿐이다. 세 가지 분류값은 이미 데이터셋에 존재하는 평가용 Metadata이며, 현재 코드가 새로 분류하거나 Retrieval 조건으로 전달하지는 않는다.

## 4. Search Results 전처리

page_snippet은 짧지만 정보가 누락될 수 있다. page_result는 전체 HTML이므로 텍스트를 추출하고 문장 단위로 분리한다.

```python
from bs4 import BeautifulSoup
from blingfire import text_to_sentences_and_offsets

all_chunks = []
for page in example_data["search_results"]:
    soup = BeautifulSoup(page["page_result"], features="lxml")
    text = soup.get_text(" ", strip=True)
    if not text:
        all_chunks.append("")
    else:
        _, offsets = text_to_sentences_and_offsets(text)
        for start, end in offsets:
            all_chunks.append(text[start:end][:4000])
```

| API | 역할 |
|---|---|
| bz2.open / json.loads | 압축 JSONL 로딩 / 파싱 |
| Counter | 유형별 데이터 분포 집계 |
| BeautifulSoup | HTML 파싱 |
| soup.get_text | 텍스트 추출 |
| text_to_sentences_and_offsets | 문장별 시작·종료 위치 추출 |
| text[start:end][:4000] | 문장 단위 Chunk 생성, 최대 4000자 (토큰 수 아님) |

get_text만으로 광고나 메뉴 등 모든 불필요한 본문이 제거되는 것은 아니다.

## 5. Query Understanding과 Retrieval의 관계 (설계 확장)

```mermaid
flowchart TD
 Q[User Query] --> U[Query Understanding]
 U --> D[Domain: 어디서 검색할까]
 U --> T[Question Type: 어떻게 검색할까]
 U --> F[Dynamism: 어느 시점의 정보인가]
 D --> R[Query Routing / Retrieval]
 T --> R
 F --> R
 R --> C[Relevant Context]
 C --> L[LLM Generation]
 Q --> L
 L --> A[Answer]
```

세 분류 기준은 CRAG의 평가 기준이지 모든 RAG에 반드시 필요한 설정은 아니다. 실제 서비스에서는 필요에 따라 Query Understanding 결과를 Retrieval 설정으로 활용할 수 있다. 예를 들어 금융 API 선택, 비교를 위한 복수 검색, 최신 데이터 필터링, 관계 기반 Graph Retrieval 등이 가능하다. Multi-hop이라고 반드시 Graph RAG가 필요한 것은 아니다.

Vector RAG와 Graph RAG는 주로 지식 저장 구조와 Retrieval 방식이 다르며 두 방식을 결합할 수도 있다.

## 6. 자체 Benchmark JSON Dataset 구축 (성능분석 RAG 예시)

### 핵심 결론

**RAG 검색용 원본 데이터와 Benchmark 평가용 질문·정답은 별도로 관리한다.** 원본 문서를 기반으로 질문과 정답을 만들 수 있지만, 평가용 QA 자체를 검색 DB에 그대로 넣지 않는다. 원본 문서에 정답의 근거가 존재하는 것은 정상이다.

원본 데이터를 전부 LLM에 넣어 Domain, Question Type, Dynamism을 분류할 필요는 없다. 특히 Question Type은 문서보다 질문의 속성이다.

```mermaid
flowchart TD
 A[원본 보고서 / 측정 데이터] --> B[문서 Metadata / 전처리]
 B --> C[Indexing: Vector DB 또는 Graph DB]
 A --> D[평가 기준 정의]
 D --> E[질문 및 정답 후보 생성]
 E --> F[정답과 Evidence 검증]
 F --> G[Benchmark JSON Dataset]
 G -->|Query only| H[RAG System]
 C -->|Retrieval| H
 H --> I[Generated Answer]
 G -->|Ground Truth| J[Evaluation]
 I --> J
 G -->|Query only| K[LLM without RAG]
 K --> J
 J --> L[유형별 성능 및 개선 효과 비교]
```

### 성능분석 업무에 맞는 분류

| 기준 | 예시 |
|---|---|
| Domain | CPU, GPU, Memory, Jank, Thermal |
| Question Type | 조회, 비교, 집계, 원인 분석, Multi-hop |
| Dynamism | 고정 HW 사양, 버전 의존 정보, 실시간 Trace |
| 문서 Metadata | Device, Chipset, Binary Version, Timestamp, Test Scenario |

문서 Metadata는 기존 분석 시스템에서 자동 추출할 수 있다. 비정형 문서에만 필요에 따라 LLM을 활용한다.

### Benchmark JSON 예시 (가상 데이터)

```json
{
  "domain": "memory",
  "question_type": "comparison",
  "static_or_dynamic": "slow-changing",
  "query": "Binary A 대비 Binary B의 RAM 사용량 증가량은?",
  "answer": "120 MB",
  "evidence": ["report_example_001"],
  "binary_versions": ["A", "B"],
  "test_scenario": "App Launch"
}
```

가상 원본 보고서: Binary A = 500 MB, Binary B = 620 MB. 이 예에서는 증가량 120 MB, 증가율 24%를 계산할 수 있다. 고정된 버전과 측정 조건을 명시한 질문의 정답 자체는 static으로 분류하는 것도 가능하며, 실제 Dynamism 기준은 업무에 맞춰 일관되게 정의해야 한다.

### 가장 어려운 부분: Ground Truth 확보

| 질문 유형 | 정답 생성 및 검증 방법 |
|---|---|
| 단순 조회 | DB 조회 |
| 비교 | Python / SQL 계산 |
| 집계 | 통계 계산 |
| 원인 분석 | 보고서 근거 및 전문가 검증 |
| Multi-hop | 복수 근거 연결 후 검증 |

LLM으로 질문과 정답 후보를 자동 생성할 수 있지만, 검증되지 않은 생성 답변을 Ground Truth로 사용하면 평가 자체가 부정확해진다. 실제 업무 질문도 추가하고 질문의 대표성, 난이도, 유형별 분포 및 정답 근거를 확인해야 한다.

POC 제안: 전문가가 검증한 약 100개의 QA부터 시작한다. 예를 들어 5개 Domain × 4개 Question Type × 5개 질문을 초기 목표로 하되 실제 가능한 조합과 업무 중요도에 맞춰 조정한다. 개발용 평가셋과 최종 테스트셋을 분리하여 반복 개선 과정에서 테스트셋에 과적합하지 않도록 한다.

## 7. 시험 대비 핵심

- CRAG는 RAG 평가용 Benchmark이며 RAG 구현 자체와 다르다.
- Domain / Question Type / Dynamism은 질문의 분류 Metadata이다.
- 현재 코드는 유형별 대표 질문과 분포 확인 및 LLM 단독 질의이다.
- HTML → Text → Sentence Chunk가 전처리 핵심이다.
- 검색용 Corpus와 평가용 QA를 분리하며 Ground Truth 정확도가 중요하다.
- Query Understanding과 Routing은 위 분류를 활용할 수 있는 확장 설계이며 1번 실습에서 구현된 기능은 아니다.

시험 중요도는 실습 내용을 바탕으로 한 예상이며 실제 출제 여부는 확인되지 않았다.
