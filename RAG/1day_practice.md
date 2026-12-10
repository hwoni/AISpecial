# RAG Day 1 Practice — 핵심 API

```mermaid
flowchart TD
 subgraph IDX["Indexing"]
 A["TXT / Wikipedia"] --> B["load_data()"]
 B --> C["Documents"]
 C --> D["SentenceSplitter"]
 D --> E["Nodes"]
 E --> F["Embedding"]
 F --> G["VectorStoreIndex"]
 end
 subgraph QE["Query Engine"]
 Q["User Query"] --> H["Query Embedding"]
 H --> I["retriever.retrieve()"]
 G --> I
 I --> J["Retrieved Nodes"]
 J --> K["PromptTemplate / Response Synthesizer"]
 Q --> K
 K --> L["LLM: Answer or Summary"]
 end
 subgraph GEN["2번 실습: 추가 Generator"]
 L --> M["generate_response()"]
 Q --> M
 M --> N["Final Answer"]
 end
 classDef api fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
 class B,D,G,I,K,M api
```

> 파란색: 주요 실습 API 및 구현 지점. 일반적인 RAG는 Query Engine의 답변을 바로 사용해도 된다. 별도 Generator는 2번 실습의 구성이다.

## 1. Data Load / Indexing

| API | Input | Output / 역할 |
|---|---|---|
| `SimpleDirectoryReader("data").load_data()` | 폴더 경로 | list[Document] |
| `SimpleDirectoryReader(input_files=[path]).load_data()` | 파일 경로 목록 | list[Document] |
| `WikipediaReader().load_data(city_names, auto_suggest=False)` | 도시 이름 목록 | list[Document] |
| `Document(text=data_text, id_="new_doc_id")` | 본문, ID | Document |
| `SentenceSplitter(chunk_size=1024, chunk_overlap=200)` | 토큰 기준 크기, 중복 | 분할기 |
| `parser.get_nodes_from_documents(documents)` | list[Document] | list[TextNode] |
| `VectorStoreIndex.from_documents(documents)` | list[Document] | VectorStoreIndex (Chunking + Embedding + Index 생성) |

```python
documents = SimpleDirectoryReader("data").load_data()
parser = SentenceSplitter(chunk_size=200, chunk_overlap=50)
nodes = parser.get_nodes_from_documents(documents)
index = VectorStoreIndex.from_documents(
    documents=documents, transformations=[parser]
)
```

- Document 1개가 여러 Node로 분할된다. Node 개수는 직접 지정하지 않는다.
- `chunk_size`는 문자 수가 아닌 토큰 기준이다. 실제 본문 길이는 문장 경계와 metadata 등에 따라 달라진다.
- `get_nodes_from_documents()`는 분할만 수행하며 기존 Index를 변경하지 않는다.

### 확인용 API

```python
node_ids = index.index_struct.nodes_dict
node_id = next(iter(node_ids.values()))
node = index.docstore.get_node(node_id)
embedding = index.vector_store.data.embedding_dict[node_id]

import tiktoken
tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
tokens = tokenizer.encode(node.text)
text = tokenizer.decode(tokens)
```

기본 로컬 Vector Store 기준: Node ID는 문자열, embedding은 list[float], token ID는 list[int]이다.

## 2. Retrieval / Query Engine

| API | Input | Output / 역할 |
|---|---|---|
| `index.as_retriever(similarity_top_k=2)` | 검색할 Node 개수 | Retriever |
| `retriever.retrieve(question)` | str | list[NodeWithScore] |
| `index.as_query_engine()` | Index 기반 설정 | Query Engine |
| `query_engine.query(question)` | str | Response (검색 + LLM 생성) |

```python
retriever = index.as_retriever(similarity_top_k=2)
ret = retriever.retrieve(question)
for r in ret:
    print(r.text, r.score)

query_engine = index.as_query_engine()
response = query_engine.query(question)
print(response)
```

- Retrieval은 Node 단위 검색이며 답변 생성용 LLM을 호출하지 않는다.
- 현재 실습의 Query Engine은 내부에서 Retrieval을 수행하므로 별도로 retrieve()를 호출할 필요가 없다.
- 기본 Query Engine의 response.source_nodes로 실제 검색 근거를 확인할 수 있다.
- 정확한 답변이 나왔다고 검색 근거가 충분하다는 뜻은 아니다. LLM 기존 지식이나 metadata의 영향도 가능하다.

## 3. Database Management

| API | Input | Output / 역할 |
|---|---|---|
| `index.insert(docu)` | Document | 신규 문서의 Node/Embedding 추가 |
| `docu.set_content(value=new_text)` | str | Document 전체 본문 교체 |
| `index.update_ref_doc(docu)` | Document | None; 기존 문서 Delete + Insert |
| `index.refresh_ref_docs([docu])` | list[Document] | list[bool]; hash 비교 후 변경 문서 갱신, 신규 문서 추가 |
| `index.delete_ref_doc(doc_id, delete_from_docstore=True)` | Document ID | 해당 문서의 Node 및 벡터 제거, docstore도 정리 |
| `index.ref_doc_info.keys()` | — | 등록된 Document ID 확인 |

```python
docu = Document(text=data_text, id_="new_doc_id")
index.insert(docu)
docu.set_content(value=new_text)
index.update_ref_doc(
    docu, update_kwargs={"delete_kwargs": {"delete_from_docstore": True}}
)
output = index.refresh_ref_docs([docu])
index.delete_ref_doc(docu.id_, delete_from_docstore=True)
```

- ID로 해당 문서의 Node를 자동으로 찾는다. 특정 문장만 수정하는 것이 아니라 문서 전체를 재처리한다.
- Refresh는 변경 없으면 False, 갱신 또는 신규 삽입이면 True를 반환한다.
- Index 갱신은 update/refresh 자체에서 완료된다. 동일 Index를 참조하는 기본 Query Engine을 반드시 다시 생성할 필요는 없다.
- LLM Weight 변경이나 학습은 없다.

## 4. Custom Query Engine

| API | 역할 |
|---|---|
| `CustomQueryEngine` | 사용자 정의 Query Engine의 기반 클래스 |
| `get_response_synthesizer(response_mode="compact")` | 답변 생성 처리 방식 설정 |
| `synthesizer.synthesize(query_str, nodes)` | 검색 결과를 이용한 응답 생성 |
| `PromptTemplate(...)` | Prompt 틀 정의 |
| `prompt.format(context_str=..., query_str=...)` | 실제 데이터 삽입 |
| `llm.complete(prompt)` | LLM 호출 |

```python
class StandardQueryEngine(CustomQueryEngine):
    retriever: BaseRetriever
    response_synthesizer: BaseSynthesizer

    def custom_query(self, query_str: str):
        nodes = self.retriever.retrieve(query_str)
        return self.response_synthesizer.synthesize(query_str, nodes)

retriever = index.as_retriever()
synthesizer = get_response_synthesizer(response_mode="compact")
query_engine = StandardQueryEngine(
    retriever=retriever, response_synthesizer=synthesizer
)
```

Custom Prompt 방식의 핵심 코드:

```python
def custom_query(self, query_str: str):
    nodes = self.retriever.retrieve(query_str)
    context_str = "\n\n".join([n.node.get_content() for n in nodes])
    response = self.llm.complete(
        self.qa_prompt.format(context_str=context_str, query_str=query_str)
    )
    return str(response)
```

- compact: 검색 내용을 Context Limit 내에서 최대한 합치고, 초과 시 추가 호출로 보완한다.
- response_mode는 처리 방식, PromptTemplate은 수행 목적(답변/요약)을 제어한다.
- 위 Custom Prompt 방식은 llm.complete()를 직접 호출하므로 선언한 response_synthesizer를 실제로 사용하지 않는다.

## 5. RAG from Scratch / Refine_RAG

```python
class RAG_from_scratch:
    def retrieve(self, query):
        return query_engine.query(query)

    def generate_response(self, query, context_str):
        # Query와 Context를 포함한 Prompt를 구성하여 LLM 호출
        ...

    def query(self, query):
        context = self.retrieve(query)
        return self.generate_response(query, context)
```

Generator 호출 핵심 API (실습의 model 설정 사용):

```python
completion = oai_client.chat.completions.create(
    model=model_name,
    messages=messages
)
answer = completion.choices[0].message.content
```

`Refine_RAG`는 교재에서 직접 정의한 클래스이다. 기존 구조에 최종 Prompt 개선과 중간 검색 결과 확인을 추가한다.

```python
def retrieve(self, query):
    ret = retriever.retrieve(query)
    results = query_engine.query(query)
    return ret, results

def query(self, query):
    ret, context_str = self.retrieve(query)
    return self.generate_response(query, context_str)
```

**주의:** 실제 원본 코드에서는 ret을 최종 Generator에 전달하지 않는다. 별도 Retrieval은 디버깅용이고, Query Engine 내부에서도 검색하므로 중복 Retrieval이 발생한다. Summary에서 정보가 누락되면 최종 Generator가 복구하기 어렵다. 원본 Node를 함께 전달하는 것은 가능한 개선안이지 현재 실습의 구현은 아니다.

## 6. RAG Configuration — 핵심 Parameter

| 설정 | 적용 단계 | 의미 |
|---|---|---|
| chunk_size | Indexing | Node 크기 |
| chunk_overlap | Indexing | 인접 Chunk 중복 범위 |
| similarity_top_k | Retrieval | 검색할 Node 개수 |
| response_mode | Generation | 검색 결과 처리 방식 |
| PromptTemplate | Query Engine | Answer / Summary 등 |
| Generator messages | Final Generation | 최종 답변 지시사항 |

```python
splitter = SentenceSplitter(chunk_size=200, chunk_overlap=50)
index_short = VectorStoreIndex.from_documents(
    documents=documents, transformations=[splitter]
)
retriever = index_short.as_retriever(similarity_top_k=2)
```

- 실습 비교: Short 200/50 vs Long 1024/200, Top-K=1로 원문 비교 후 Top-K=2로 설정 선택.
- Chunk Size 변경은 Index 재생성 필요. Top-K 변경은 기존 Index 재사용 가능.
- simple_qa_prompt는 context_str + query_str로 답변 생성. 2번 실습의 short_sum_prompt에는 query_str이 없어 질문에 필요한 세부 정보가 누락될 수 있다.
- Refine_RAG의 최종 Prompt는 간결한 답변, 근거 설명, Context가 잘못되거나 관련 없을 때 기존 지식 사용을 허용한다.
- Groundedness, Answer Relevance, Context Relevance, Latency, Total Cost는 평가 지표로 소개되었으나 실습에서는 주로 print 결과를 정성적으로 비교했다. 최적 설정이 정량적으로 검증된 것은 아니다.

## 7. 인증시험 우선 복습

1. from_documents(documents, transformations=[splitter])
2. SentenceSplitter(chunk_size=..., chunk_overlap=...)
3. as_retriever(similarity_top_k=...) / retrieve(query)
4. as_query_engine() / query(question)
5. insert / set_content / update_ref_doc / refresh_ref_docs / delete_ref_doc
6. CustomQueryEngine.custom_query() / synthesize() / PromptTemplate.format()
7. RAG 클래스의 retrieve → generate_response → query 연결

위 우선순위는 실습 기반 예상이며 실제 시험 출제 범위 확정이 아니다.

## 실습 원본

- [1. Llama_index.ipynb](practice/1%EC%9D%BC%EC%B0%A8/Code/1.%20Llama_index.ipynb)
- [2. RAG.ipynb](practice/1%EC%9D%BC%EC%B0%A8/Code/2.%20RAG.ipynb)
