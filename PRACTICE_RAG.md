# Practice RAG — Day 1 & Day 2

> RAG 예상 1문제 / 여러 하위 빈칸. 공식 출제 정보가 아닌 교안 및 강의 강조점 기반 연습 문제은행. 7개 유형 모두 출제된다는 뜻은 아님.
> [Day 2 실습 정리](RAG/2day_practice.md)

## Flow
```mermaid
flowchart TD
 A[Document Loading] --> B[Chunking]
 B --> C[Embedding]
 C --> D[VectorStoreIndex]
 D --> E[Retriever]
 E --> F[Reader / Generator]
 F --> G[QueryEngine]
 G --> H[KG Augmentation]
 G --> I[CRAG Evaluation]
 H --> J[Agentic Loop]
 J --> K[MCP Tool Calling]
```

| 유형 | Day | 핵심 | 우선순위 |
|---|---|---|---|
| Q1 | 1 | LlamaIndex Pipeline | ★★★ |
| Q2 | 1 | CustomQueryEngine | ★★★ |
| Q3 | 2 | Retriever 직접 구현 | ★★ |
| Q4 | 2 | KGQueryEngine | ★★ |
| Q5 | 2 | CRAG Evaluation | ★★ |
| Q6 | 2 | AgenticRAG | ★★★ |
| Q7 | 2 | MCP Client / FunctionAgent | ★★★ |

## Q1. LlamaIndex Pipeline
요구사항: ./data 문서 로딩, chunk size 512, overlap 50, top-k 5. query는 제공됨.
```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

documents = ### Q1-1 YOUR CODE HERE ###
text_splitter = ### Q1-2 YOUR CODE HERE ###
index = ### Q1-3 YOUR CODE HERE ###
retriever = ### Q1-4 YOUR CODE HERE ###
retrieved_nodes = ### Q1-5 YOUR CODE HERE ###
query_engine = ### Q1-6 YOUR CODE HERE ###
response = ### Q1-7 YOUR CODE HERE ###
```

## Q2. Custom Query Engine
요구사항: 검색 노드의 텍스트를 연결하고 context_str, query_str을 PromptTemplate에 전달. Retriever 및 LLM은 제공됨.
```python
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.llms.openai import OpenAI
from llama_index.core import PromptTemplate

class SimpleRAGQueryEngine(CustomQueryEngine):
    retriever: BaseRetriever
    llm: OpenAI
    qa_prompt: PromptTemplate

    def custom_query(self, query_str):
        nodes = ### Q2-1 YOUR CODE HERE ###
        context_str = ### Q2-2 YOUR CODE HERE ###
        response = self.llm.complete(
            ### Q2-3 YOUR CODE HERE ###
        )
        return str(response)
```

## Q3. Retriever 직접 구현
요구사항: HTML parsing 및 chunk extraction 함수, OpenAI client는 제공됨. text-embedding-3-small 사용. Cosine similarity 내림차순으로 원본 chunk 반환.
```python
import numpy as np

class BaseRetriever:
    def __init__(self, client):
        self.client = client

    def embed_text(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        response = self.client.embeddings.create(
            ### Q3-1 YOUR CODE HERE ###
        )
        return np.array([np.array(item.embedding) for item in response.data])

    def retrieve(self, query, search_results, topk):
        all_documents = parse_htmls(search_results)
        all_chunks = extract_chunks(all_documents)
        all_embeddings = ### Q3-2 YOUR CODE HERE ###
        query_embedding = ### Q3-3 YOUR CODE HERE ###
        cosine_scores = ### Q3-4 YOUR CODE HERE ###
        top_k_indices = ### Q3-5 YOUR CODE HERE ###
        top_k_chunks = ### Q3-6 YOUR CODE HERE ###
        return top_k_chunks
```
Shape: all_embeddings (N,D), query_embedding (D,), cosine_scores (N,), top_k_indices (K,), top_k_chunks (K,) (K <= N 가정).

## Q4. KGQueryEngine
요구사항: JSON 문자열 파싱, finance 여부 확인 후 KG API 조회. get_finance_kg_results, prompt_generator, MODEL, oai_client 제공. 유효한 JSON 가정.
```python
import json

class KGQueryEngine:
    # get_finance_kg_results is provided
    def generate_query(self, query):
        llm_input = prompt_generator(query)
        completion = oai_client.chat.completions.create(
            model=MODEL, temperature=0, messages=llm_input
        ).choices[0].message.content
        generated_query = ### Q4-1 YOUR CODE HERE ###
        is_finance = ### Q4-2 YOUR CODE HERE ###
        return generated_query, is_finance

    def query(self, query):
        generated_query, is_finance = ### Q4-3 YOUR CODE HERE ###
        if is_finance:
            kg_results = ### Q4-4 YOUR CODE HERE ###
        else:
            kg_results = ""
        return kg_results, is_finance
```

## Q5. CRAG Evaluation
요구사항: Exact match +1, acceptable +0.5, missing 0, incorrect -1. CRAG_evaluation returns 1 for acceptable, otherwise -1.
```python
def grade_prediction(item, prediction):
    ground_truth = str(item["answer"]).strip().lower()
    prediction = str(prediction).strip().lower()
    if ### Q5-1 YOUR CODE HERE ###:
        return "perfect"
    if ### Q5-2 YOUR CODE HERE ###:
        return "missing"
    if ### Q5-3 YOUR CODE HERE ###:
        return "acceptable"
    return "incorrect"

def calculate_crag_score(counts):
    score = ### Q5-4 YOUR CODE HERE ###
    return score
```

## Q6. Agentic RAG (최우선)
Feedback, Routing, Query Rewriting, Abstention.
```mermaid
flowchart TD
 A[Question] --> B[Plan]
 B --> C{Routing}
 C --> D[Web Search]
 C --> E[KG Lookup]
 D --> F[Evidence]
 E --> F
 F --> G[Read]
 G --> H{Verify}
 H -->|Supported| I[Answer]
 H -->|Unsupported| J[Feedback]
 J --> K{Retry available}
 K -->|Yes: Rewrite| B
 K -->|No| L[I don't know]
```
요구사항: plan(), read(), verify_answer()는 제공. plan은 action, tool_query, reason 반환. verify_answer는 supported, missing_information 반환. 이 문제에서 KG engine.query는 문자열을 반환한다고 가정(Q4의 tuple 반환 구현과 구분). 최대 max_steps, evidence 누적, tried 기록, critique를 다음 plan으로 전달. 실제 노트북에서 일부 중복 방지/trace 로직을 단순화.
```python
class AgenticRAG:
    def __init__(self, retriever, kg_query_engine, reader,
                 max_steps=3, topk=5):
        self.retriever = retriever
        self.kg_query_engine = kg_query_engine
        self.reader = reader
        self.max_steps = max_steps
        self.topk = topk

    def act(self, action, tool_query, search_results):
        if action == "web_search":
            return ### Q6-1 YOUR CODE HERE ###
        if action == "kg_lookup":
            kg_results = ### Q6-2 YOUR CODE HERE ###
            return [kg_results] if kg_results else []
        return []

    def inference(self, query, search_results, query_time):
        evidence = []
        critique = ""
        tried = []
        for step in range(self.max_steps):
            action, tool_query, reason = (
                ### Q6-3 YOUR CODE HERE ###
            )
            if action != "answer":
                evidence.extend(
                    ### Q6-4 YOUR CODE HERE ###
                )
                tried.append(tool_query)
            answer = ### Q6-5 YOUR CODE HERE ###
            supported, critique = (
                ### Q6-6 YOUR CODE HERE ###
            )
            if ### Q6-7 YOUR CODE HERE ###:
                return answer
        return ### Q6-8 YOUR CODE HERE ###
```

## Q7. MCP (최우선)
```mermaid
flowchart TD
 A[MCP Server URL] --> B[BasicMCPClient]
 B --> C[McpToolSpec]
 C --> D[to_tool_list_async]
 D --> E[FunctionAgent]
 E --> F[Context]
 G[Query + Query Time] --> H[agent.run]
 F --> H
 H --> I[Tool Calling]
 I --> J[KG Result]
 J --> K[Reader]
 K --> L[Final Answer]
```

### A. MCP Client
요구사항: external_mcp_server URL 제공, Jupyter async 환경.
```python
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context

mcp_client = ### Q7-1 YOUR CODE HERE ###
mcp_tool = ### Q7-2 YOUR CODE HERE ###
tools = ### Q7-3 YOUR CODE HERE ###
```

### B. KGQueryEngineWithMCP
요구사항: llm, SYSTEM_PROMPT 제공. tools 조회, agent 초기화, context 생성 및 실행.
```python
class KGQueryEngineWithMCP:
    def __init__(self, mcp_tool_spec, llm):
        self.llm = llm
        self.mcp_tool_spec = mcp_tool_spec
        self.agent = None
        self.agent_context = None

    async def init_agent(self):
        tools = ### Q7-4 YOUR CODE HERE ###
        self.agent = ### Q7-5 YOUR CODE HERE ###
        self.agent_context = ### Q7-6 YOUR CODE HERE ###

    async def query(self, question):
        handler = ### Q7-7 YOUR CODE HERE ###
        response = ### Q7-8 YOUR CODE HERE ###
        return str(response)
```

### C. RAGwithMCP
요구사항: Query Time = "02/23/2024, 15:00:28 PT". 상대적 날짜 표현은 이 시각 기준. Reader는 list 형태 references 입력 및 query_time을 받음.
```python
class RAGwithMCP:
    def __init__(self, mcp_application, reader):
        self.mcp_application = mcp_application
        self.reader = reader

    async def retrieve(self, query, query_time):
        ### Q7-9 YOUR CODE HERE ###
        full_query = ### Q7-10 YOUR CODE HERE ###
        mcp_result = ### Q7-11 YOUR CODE HERE ###
        return mcp_result

    def generate_response(self, query, query_time, retrieved_results):
        references = ### Q7-12 YOUR CODE HERE ###
        answer = self.reader.generate_response(
            query, query_time, references
        )
        return answer

    async def inference(self, query, query_time):
        retrieved_results = ### Q7-13 YOUR CODE HERE ###
        answer = ### Q7-14 YOUR CODE HERE ###
        return {"retrieved_results": retrieved_results, "answer": answer}
```

---

# 정답

## Q1
```python
# 1
SimpleDirectoryReader("./data").load_data()
# 2
SentenceSplitter(chunk_size=512, chunk_overlap=50)
# 3
VectorStoreIndex.from_documents(documents, transformations=[text_splitter])
# 4
index.as_retriever(similarity_top_k=5)
# 5
retriever.retrieve(query)
# 6
index.as_query_engine(similarity_top_k=5)
# 7
query_engine.query(query)
```

## Q2
```python
# 1
self.retriever.retrieve(query_str)
# 2
"\n\n".join(n.node.get_content() for n in nodes)
# 3
self.qa_prompt.format(context_str=context_str, query_str=query_str)
```

## Q3
```python
# 1
model="text-embedding-3-small", input=texts
# 2
self.embed_text(all_chunks)
# 3
self.embed_text(query)[0]
# 4
np.dot(all_embeddings, query_embedding) / (
    np.linalg.norm(all_embeddings, axis=1) * np.linalg.norm(query_embedding)
)
# 5
(-cosine_scores).argsort()[:topk]
# 6
np.array(all_chunks)[top_k_indices]
```

## Q4
```python
# 1
json.loads(completion)
# 2
generated_query.get("domain") == "finance"
# 3
self.generate_query(query)
# 4
self.get_finance_kg_results(generated_query)
```

## Q5
```python
# 1
prediction == ground_truth
# 2
"i don't know" in prediction or "i do not know" in prediction
# 3
CRAG_evaluation(item["query"], ground_truth, prediction) == 1
# 4
counts["perfect"] + 0.5 * counts["acceptable"] - counts["incorrect"]
```

## Q6
```python
# 1
list(self.retriever.retrieve(tool_query, search_results, self.topk))
# 2
self.kg_query_engine.query(tool_query)
# 3
self.plan(query, query_time, evidence, critique, tried)
# 4
self.act(action, tool_query, search_results)
# 5
self.read(query, query_time, evidence)
# 6
verify_answer(query, evidence, answer)
# 7
supported
# 8
"I don't know"
```

## Q7
```python
# 1
BasicMCPClient(external_mcp_server)
# 2
McpToolSpec(client=mcp_client)
# 3
await mcp_tool.to_tool_list_async()
# 4
await self.mcp_tool_spec.to_tool_list_async()
# 5
FunctionAgent(name="Agent", tools=tools, llm=self.llm,
              system_prompt=SYSTEM_PROMPT)
# 6
Context(self.agent)
# 7
self.agent.run(question, ctx=self.agent_context)
# 8
await handler
# 9
await self.mcp_application.init_agent()
# 10
f"""Query: {query}
Use the query time as the current time.
Query time: {query_time}"""
# 11
await self.mcp_application.query(full_query)
# 12
retrieved_results if isinstance(retrieved_results, list) else [retrieved_results]
# 13
await self.retrieve(query, query_time)
# 14
self.generate_response(query, query_time, retrieved_results)
```

## 마지막 복습
- MCP 35%, Agentic 30%, LlamaIndex/Custom Query Engine 20%, 직접 Retriever 10%, KG/Evaluation 5%. 예상 복습 비중이며 공식 배점 아님.
- Agentic 4 keywords: Feedback / Routing / Query Rewriting / Abstention.
- Prompt optimization: reason, self-reflection, query_time, domain-specific rules (완전한 배당 이력에서 해당 기간 기록이 없으면 0, 누락이면 unknown).
- MCP: Resource, Tool, Prompt; BasicMCPClient → McpToolSpec → await to_tool_list_async → FunctionAgent → Context → agent.run → await handler.
- Day 1: VectorStoreIndex.from_documents → as_retriever → retrieve / as_query_engine → query.
- 예상문제는 실습 기반 재구성으로 실제 노트북의 예외처리 및 일부 반환 형식을 단순화했다. 서버/API 실행 검증은 하지 않았다. Day 1 원본 전체 재검토는 하지 않았다.
