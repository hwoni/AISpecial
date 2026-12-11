# RAG 2일차 개념 정리 (2026-12-11)

## 1. DiskANN — 검색 효율
- Metric Space (M, D): M은 점의 집합, D는 거리 함수.
- NN / KNN / ANN: 최근접 이웃 1개 / K개 / 근사 최근접 이웃 검색.
- Curse of Dimensionality: 고차원에서는 거리 구분과 효율적인 탐색이 어려워질 수 있다.
- Proximity Graph: 가까운 벡터를 연결하고 Query와 가까워지는 방향으로 탐색.
- Clique: 모든 노드가 서로 연결된 집합. 무방향 완전 그래프의 Edge 수는 n(n-1)/2.
- Sparse Graph: Edge 수가 n²보다 훨씬 작은 그래프. 적은 연결로 탐색 가능성을 유지하는 것이 중요.
- DiskANN: SSD, 압축 벡터(PQ), Vamana Graph 등을 활용한 대규모 ANN 검색. 목표는 Latency/RAM/Recall의 균형.
- 참고: 1조 개의 정렬된 데이터는 이진 탐색으로 약 40번 비교 가능하지만, DiskANN의 보장된 비교 횟수는 아니다.

## 2. Graph RAG — 검색 및 답변 품질
- Knowledge Graph: Entity와 Relationship으로 사실을 표현하며, 규칙을 통한 추론도 가능.
- Fact: Triple (Subject, Predicate, Object).
- KG 구축: Document → LLM 기반 Entity/Relationship Extraction → Triple → Graph.
- Graph RAG: 개체 사이의 관계를 활용하여 관련 정보 검색 및 다단계 추론 지원.
- DiskANN은 효율적인 벡터 탐색, Graph RAG는 관계 기반 정보 검색과 품질 향상이 목적.
- 실습에서는 KG를 직접 구축하지 않고 기존 KG API를 활용한다.
- Cypher/SPARQL: 그래프 질의 언어. 이번 Notebook에서는 직접 구현하지 않음.
- Cross Encoder/Reranking: Query와 검색 후보를 함께 평가하여 순위를 재조정.

## 3. Agentic RAG / Agent Memory
- Agentic RAG: Planner → Router → Tool 실행 → Evidence → Reader → Verifier → 필요시 재검색.
- Planner: 검색 계획, Router: Web/KG 선택, Verifier: 답변 검증.
- Agent Memory: 이전 대화, 검색 결과, 실행 상태를 이후 작업에 활용.
- Short-term Memory: 현재 작업 상태. Long-term Memory: 외부 저장소 등을 통한 지속적인 기억.
- 실습 변수: evidence, critique, tried.
- LlamaIndex Context(agent)는 실행 상태 관리용이며 자체적으로 영구 기억을 보장하지 않는다.

## 4. MCP (Model Context Protocol)
- LLM이 외부 데이터와 도구에 접근하는 표준 프로토콜.
- Client: 서버 연결 및 도구 호출. Server: Tools, Resources, Prompts 제공.
- Tool: 호출 가능한 함수. Resource: 참조할 데이터. Prompt: 재사용 가능한 템플릿.
- 기존 KG API 방식은 개발자가 호출 흐름을 정의하며, MCP Agent 방식은 LLM이 적절한 Tool을 선택할 수 있다.
- 주요 API: BasicMCPClient(), McpToolSpec(), to_tool_list_async(), FunctionAgent(), Context(), agent.run().

## 5. 인증시험 대비 실습 핵심

| Notebook | 핵심 개념 | 예상 우선순위 |
|---|---|---|
| Data_preprocessing | HTML parsing, Chunking, CRAG Dataset | 낮음 |
| Task_1 | Retriever, Cosine Similarity, Reader, LlamaIndex | 높음 |
| Task_2 | Query Generation, JSON Parsing, KG API, Web+KG | 높음 |
| RAG_evaluation | Exact Match, LLM-as-a-Judge, CRAG Score | 중간 |
| Agentic_RAG | Planner, Action, Verification, Loop | 중간 |
| RAG_with_MCP | MCP Client, Tool List, FunctionAgent, Context | 높음 |

- LlamaIndex 핵심 API: Document(), SentenceSplitter(), VectorStoreIndex.from_documents(), as_retriever(), retrieve(), as_query_engine(), query(), PromptTemplate(), get_response_synthesizer().
- RAG 흐름: Document → Chunking → Embedding/Indexing → Retrieval → Context/Prompt → Generation.
- CRAG 평가: Perfect +1, Acceptable +0.5, Missing 0, Incorrect -1 (실습의 합산 점수 기준).
- 시험 평가 기준상 알고리즘 내부 구현보다 RAG 구성 요소 연결 및 Library 활용에 집중. 실제 출제 문항 수와 우선순위는 확정되지 않음.

[강의 자료](hands_on/2일차/) | [실습 Notebook](practice/2일차/%5BLocal%5D_Code/)

상태: 이론 학습 완료. 실습 수행 기록은 별도 정리 예정.
