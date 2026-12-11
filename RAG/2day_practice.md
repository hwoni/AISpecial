# RAG Day 2 Practice (2026-12-11)

## 학습 Flow
```mermaid
flowchart TD
 A[CRAG Dataset] --> B[Web RAG]
 B --> C[KG Augmentation]
 C --> D[CRAG Evaluation]
 D --> E[Agentic Loop]
 E --> F[MCP Tool Calling]
```

실습 원본: [Day 2 notebooks](practice/2일차/%5BLocal%5D_Code). 환경 설정은 How to Execute KG, MCP Server.docx 참고. 이 문서에서는 서버 실행 검증을 하지 않았다.

| 실습 | 목적 | 주요 코드 |
|---|---|---|
| Data Preprocessing | Benchmark 질문/정답/검색 문서 구성 이해 | query, answer, search_results, domain, question_type, query_time |
| Task 1 | Web RAG 직접 구현 | parse_htmls, extract_chunks, BaseRetriever, Reader, RAG |
| Task 2 | 정형 정보 조회 | generate_query, get_finance_kg_results, KGQueryEngine |
| Evaluation | 답변 평가 | CRAG_evaluation, parse_response |
| Agentic RAG | 근거 검증 및 재검색 | plan, act, read, verify_answer, inference |
| MCP | 외부 Tool 선택 및 호출 | BasicMCPClient, McpToolSpec, FunctionAgent, Context |

## Task 1
HTML → BeautifulSoup.get_text → BlingFire text_to_sentences_and_offsets → 문장 단위 chunk (최대 1000 characters) → embedding → cosine similarity → Top-K 원문 → Reader. Fixed-size chunking 자체는 아님.
```python
all_embeddings = self.embed_text(all_chunks)
query_embedding = self.embed_text(query)[0]
scores = np.dot(all_embeddings, query_embedding) / (
    np.linalg.norm(all_embeddings, axis=1) * np.linalg.norm(query_embedding)
)
top_k_chunks = np.array(all_chunks)[(-scores).argsort()[:topk]]
```
LlamaIndex 대안: SentenceSplitter → VectorStoreIndex.from_documents → as_retriever → retrieve → node.get_content(). 두 방식의 chunking 기준은 다름.
Reader는 query와 references를 prompt로 결합하고 근거 부족 시 I don't know를 출력하도록 지시.

## Task 2
자연어 → LLM Entity Extraction → JSON Dictionary (domain, market_identifier, metric, datetime) → Decision Tree → 기존 KG API 조회 → Reader. KG를 새로 구축하는 과정이 아니다.
Task 2의 최종 RAGWithSRKG는 Web과 KG를 모두 조회하지만 finance이면 KG만, 그 외에는 Web 결과만 Reader에 전달한다.

## Evaluation
실습의 CRAG weighted sum = perfect + 0.5 * acceptable - incorrect. Missing은 0점.
Exact Match → Missing 검사 → LLM-as-a-Judge. Evaluation은 금융 질문 10개, Agentic 비교는 30개를 사용한다(설정값).
Agentic 실습은 normalized score, grade distribution, 평균 LLM calls, tokens, elapsed time도 기록한다. Judge 및 embedding 호출은 inference chat call count에서 제외. Streaming token count는 불완전할 수 있음.

## Agentic RAG — 강의 강조 4 Keywords
| Keyword | 의미 |
|---|---|
| Feedback | Verifier가 부족한 정보를 Planner에 전달 |
| Routing | 매 turn Web/KG 선택 |
| Query Rewriting | 부족한 정보에 맞춰 검색어 수정 |
| Abstention | 끝까지 근거 부족하면 I don't know |

```mermaid
flowchart TD
 A[Question] --> B[Plan]
 B --> C[Act: Web or KG]
 C --> D[Read]
 D --> E{Verify}
 E -->|Supported| F[Answer]
 E -->|Unsupported| G{Retry available}
 G -->|Yes: Feedback| B
 G -->|No| H[I don't know]
```
L0 LLM only → L1 Single-pass RAG → L2 Self-verification → L3 Agentic loop → L4 MCP agent (별도 MCP 실습). L2는 검증 실패 시 포기, L3는 재검색 가능.
핵심 class AgenticRAG: plan(), act(), read(), inference(), verify_answer(). evidence 누적, critique 전달, tried 기록, max_steps 제한.
Planner JSON: action (web_search/kg_lookup/answer), query, reason. reason 출력으로 판단을 유도하고 답변 재검토(Self-Reflection)를 지시할 수 있다. 정확도 향상은 실험으로 확인해야 한다.
참고 논문: Self-RAG, Corrective RAG, Adaptive-RAG, ReAct; Meta Comprehensive RAG Benchmark는 Corrective RAG와 별개.

## MCP — 강의 강조
기존 generate_query(question)[0]를 동일 질문으로 5회 수행: MUJ/TCBIO 대소문자 차이 관찰. 이는 Query Generation의 비결정성 테스트이며 실제 KG 조회는 아직 하지 않는다.
get_finance_kg_results(generated_queries[i])로 하나의 생성된 query를 선택해 기존 KG 조회. <DOC> 구분자로 결과 분리 및 JSON 파싱, len()으로 문자 수 확인.
RAGwithoutSR로 Web 영향을 제거하고 KG만 분석. 첫 종목 결과가 길고 두 번째 종목 결과가 뒤에 붙으면 4000-character reference 제한으로 후자 정보가 잘릴 수 있다(Context Truncation).
MCP는 고정 Decision Tree를 표준 Tool Calling 방식으로 바꾸며 LLM 의존성을 제거하지는 않는다.

MCP = Model Context Protocol. Server 구성: Resource(참조 데이터), Tool(실행 함수), Prompt(재사용 지시문).
```python
mcp_client = BasicMCPClient(external_mcp_server)
mcp_tool = McpToolSpec(client=mcp_client)
tools = await mcp_tool.to_tool_list_async()
agent = FunctionAgent(name="Agent", tools=tools, llm=llm,
                      system_prompt=SYSTEM_PROMPT)
context = Context(agent)
handler = agent.run(question, ctx=context)
response = await handler
```
KGQueryEngineWithMCP.init_agent(), query(); RAGwithMCP.retrieve(), generate_response(), inference().
Query Time을 MCP Agent와 Reader 모두에 전달: 02/23/2024, 15:00:28 PT. '올해'는 2024년 기준. 실습 출력은 TCBIO distributed more dividends this year. 정답 여부는 gold_answer로 확인.
Domain-specific rule: 완전한 배당 이력에 해당 연도 기록이 없다면 0으로 해석하도록 지시할 수 있음. 데이터 누락과 실제 0은 구분.
MCP 한계: Context Overflow, Error Recovery, Debugging, Latency, Developer Control. MCP 자체가 이를 자동 해결하지 않음.
실제 RAGwithMCP는 Web 없이 KG 결과만 Reader에 전달; 문자열은 list로 감싸야 Reader가 문자별로 순회하지 않는다.

## 시험 우선순위
RAG 예상 1문제(하위 문제 포함). MCP 35%, Agentic RAG 30%, LlamaIndex/Custom Query Engine 20%, 직접 Retriever 10%, KG/Evaluation 5%. 공식 배점이 아닌 복습 전략.
[통합 예상문제](Practice_RAG.md)
