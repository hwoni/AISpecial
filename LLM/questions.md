# 언어모델 빈칸 문제편

[통합 복습](README.md) · [빈칸 문제편](questions.md) · [정답과 해설](answers.md)

각 코드의 물음표를 앞에서부터 채우고 왜 그렇게 썼는지 한 문장으로 설명해 보세요. 번호는 실습별로 시작합니다.

# Ch 1 벡터 공간

[Chapter_1_Exercise_Vector Space.ipynb](https://chatgpt.com/library?file_id=libfile_31764985a8648191918f8bae61f94ab4&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_1_Exercise_Vector%20Space.ipynb)

셀 3에는 원본 빈칸이 없다. 개념 질문 하나만 풀어 보자. `similarity`가 두 단어의 ID 대신 벡터를 비교하는 이유는 무엇일까?&#x20;

# Ch 2 데이터셋

[Chapter_2_Exercise_Dataset(1).ipynb](https://chatgpt.com/library?file_id=libfile_16129757b6b88191b128b6f70b20e05c&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_2_Exercise_Dataset.ipynb)

**Tokenizer — 셀 1, 빈칸 1~2**

```python
integers = tokenizer.????(text, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.????(integers)
```

**Input과 Target 이동 — 셀 2, 빈칸 3~4**

```python
y = enc_sample[????:context_size+?????]
```

**GPTDatasetV1.__init__: Sliding Window — 셀 3, 빈칸 5~10**

```python
input_chunk = token_ids[???? : ???? + max_length]

target_chunk = token_ids[???? + ???? : ???? + max_length + ????]
```

**GPTDatasetV1.__getitem__ — 셀 3, 빈칸 11~12**

```python
return self.input_ids[????], self.target_ids[????]
```

**create_dataloader_v1 — 셀 4, 빈칸 13**

```python
dataloader = DataLoader(
    ????,
    batch_size=batch_size,
    shuffle=shuffle,
    drop_last=drop_last,
    num_workers=num_workers
)
```

**Token Embedding — 셀 6, 빈칸 14~16**

```python
embedding_layer = torch.nn.Embedding(????, ????)

print(embedding_layer.weight)

token_embeddings = embedding_layer(????)
```

# Ch 3 Attention

[Chapter_3_Excercise_Attention(2).ipynb](https://chatgpt.com/library?file_id=libfile_15c28ca7591c8191bf89cc935428952a&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_3_Excercise_Attention.ipynb)

**CausalAttention.__init__: Q/K/V Linear 선언 — 셀 1, 빈칸 1~9**

```python
self.W_query = nn.????(????, ????, bias=qkv_bias)
self.W_key   = nn.????(????, ????, bias=qkv_bias)
self.W_value = nn.????(????, ????, bias=qkv_bias)
```

**CausalAttention.forward: Q/K/V 생성 — 셀 1, 빈칸 10~15**

```python
keys = self.????(????)        # Shape: [b, num_tokens, d_out]
queries = self.?????(????)   # Shape: [b, num_tokens, d_out]
values = self.?????(????)    # Shape: [b, num_tokens, d_out]
```

**Attention Score — 셀 1, 빈칸 16~17**

```python
attn_scores = ???? @ ????.transpose(1, 2)
```

**Causal Masking — 셀 1, 빈칸 18**

```python
attn_scores.masked_fill_(
    self.mask.bool()[:num_tokens, :num_tokens], 
    ????
)
```

**Attention Weight — 셀 1, 빈칸 19**

```python
attn_weights = torch.????(
    attn_scores / keys.shape[-1]**0.5, dim=-1
)
```

**Context Vector — 셀 1, 빈칸 20**

```python
context_vec = attn_weights @ ????
```

**Attention 객체 실행 — 셀 2, 빈칸 21**

```python
context_vecs = ????(batch)
```

# Ch 4 GPT

[Chapter_4_Excercise_GPT(1).ipynb](https://chatgpt.com/library?file_id=libfile_697af2509f9c81919365b3c171a8742f&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_4_Excercise_GPT.ipynb)

**LayerNorm.forward — 셀 3, 빈칸 1~4**

```python
norm_x = (x - ????) / torch.sqrt(???? + self.eps)
return self.???? * norm_x + self.????
```

**FeedForward.__init__ — 셀 3, 빈칸 5~7**

```python
nn.Linear(cfg["emb_dim"], ???? * cfg["emb_dim"]),
????(),
nn.Linear(???? * cfg["emb_dim"], cfg["emb_dim"]),
```

**TransformerBlock.forward — 셀 4, 빈칸 8~9**

```python
x = self.????(x)   
x = self.drop_shortcut(x)
x = x + shortcut  # 원본 입력을 더해줌 (기울기 소실 방지)

shortcut = x
x = self.norm2(x)
x = self.????(x)
```

**GPTModel.__init__ — 셀 4, 빈칸 10~12**

```python
self.tok_emb = nn.Embedding(cfg["????"], cfg["emb_dim"])
self.pos_emb = nn.Embedding(cfg["????"], cfg["emb_dim"])
self.drop_emb = nn.Dropout(cfg["drop_rate"])

self.trf_blocks = nn.Sequential(
    *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

self.final_norm = LayerNorm(cfg["emb_dim"])
self.out_head = nn.Linear(cfg["emb_dim"], cfg["????"], bias=False)
```

**GPTModel.forward — 셀 4, 빈칸 13~15**

```python
x = tok_embeds + ????

x = self.drop_emb(x)

x = self.????(x)

x = self.final_norm(x)
logits = self.????(x) # 각 단어에 대한 예측 점수 (Logits)
```

**generate_text_simple — 셀 5, 빈칸 16~19**

```python
with torch.????():
    logits = model(idx_cond)

logits = logits[:, ????, :]

idx_next = torch.????(logits, dim=-1, keepdim=True) 

idx = torch.????((idx, idx_next), dim=1)
```

# Ch 5 사전학습

[Chapter_5_Excercise_Pretraining.ipynb](https://chatgpt.com/library?file_id=libfile_e4b42f5377788191944c234c28c1a224&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_5_Excercise_Pretraining.ipynb)

**calc_loss_batch — 셀 2, 빈칸 1~3**

```python
loss = torch.nn.functional.????(
    logits.????(0, 1), 
    target_batch.????()
```

**train_model_simple — 셀 3, 빈칸 4~8**

```python
model.????()  # 훈련 시작 전 반드시 train 모드 설정

for input_batch, target_batch in train_loader:
    optimizer.????()
    loss = ????(input_batch, target_batch, model, device)

    loss.????() 

    optimizer.????()
```

**generate — 셀 4, 빈칸 9~11**

```python
logits = logits[:, ????, :]

idx_next = torch.????(logits, dim=-1, keepdim=True)

if idx_next == eos_id:
    break

idx = torch.cat((idx, ????), dim=1)
```

**text_to_token_ids / token_ids_to_text — 셀 5, 빈칸 12~13**

```python
    encoded_tensor = torch.tensor(encoded).????(0) 
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    """
    모델이 뱉어낸 토큰 ID 텐서를 사람이 읽을 수 있는 텍스트로 변환합니다.
    """
    flat = token_ids.????(0)
```

**main: AdamW — 셀 5, 빈칸 14~15**

```python
optimizer = torch.optim.AdamW(
    model.????(), ????=settings["learning_rate"], weight_decay=settings["weight_decay"]
)
```

# Ch 6 분류

[Chapter_6_Excercise_Finetuning_Classification.ipynb](https://chatgpt.com/library?file_id=libfile_8d1f897dfb5c8191a91c54fed25f1049&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification.ipynb)

**SpamDataset.__init__ — 셀 1, 빈칸 1~2**

```python
        encoded_text[:????]
        for encoded_text in self.encoded_texts
    ]

self.encoded_texts = [
    encoded_text + [????] * (self.max_length - len(encoded_text))
```

**SpamDataset.__getitem__ — 셀 1, 빈칸 3**

```python
label = self.data.iloc[index]["????"]
```

**calc_loss_batch — 셀 1, 빈칸 4**

```python
logits = model(input_batch)[:, ????, :]
```

**기존 Weight 동결과 Output Head 교체 — 셀 2, 빈칸 5~6**

```python
for param in model.parameters():
    param.requires_grad = ????

torch.manual_seed(123)

num_classes = 2
model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=????)
```

**일부 기존 레이어 학습 허용 — 셀 2, 빈칸 7~9**

```python
for param in model.trf_blocks[????].parameters():
    param.requires_grad = ????

for param in model.final_norm.parameters():
    param.requires_grad = ????
```

# Ch 6 LoRA

[Chapter_6_Excercise_Finetuning_Classification_LoRA.ipynb](https://chatgpt.com/library?file_id=libfile_0f613dbc63a08191bb6ccfe0a102ff03&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification_LoRA.ipynb)

**LoRALayer.__init__ — 셀 3, 빈칸 1~2**

```python
self.A = nn.Parameter(torch.empty(in_dim, ????))
nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

self.B = nn.Parameter(torch.zeros(????, out_dim))
```

**LoRALayer.forward — 셀 3, 빈칸 3~5**

```python
x = (self.???? / self.rank) * (x @ self.???? @ self.????)
```

**LinearWithLoRA.forward — 셀 3, 빈칸 6**

```python
return self.linear(x) + self.????(x)
```

**replace_linear_with_lora — 셀 3, 빈칸 7**

```python
if isinstance(module, torch.nn.????):
```

**main: Freezing 후 LoRA 적용 — 셀 4, 빈칸 8~9**

```python
    param.requires_grad = ????

????(model, rank=LORA_RANK, alpha=LORA_ALPHA)
```

# Ch 7 지시학습

[Chapter_7_Exercise_Follow_Instructions.ipynb](https://chatgpt.com/library?file_id=libfile_dd284ff8ca3c8191b384dad54296db4f&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_7_Exercise_Follow_Instructions.ipynb)

**custom_collate_fn: 종료 토큰과 Padding — 셀 1, 빈칸 1~2**

```python
new_item += [????]

padded = new_item + [????] * (batch_max_length - len(new_item))
```

**custom_collate_fn: Input/Target Shift — 셀 1, 빈칸 3~4**

```python
inputs = torch.tensor(padded[:????]) 
targets = torch.tensor(padded[????:])
```

**custom_collate_fn: Padding Masking — 셀 1, 빈칸 5**

```python
if indices.numel() > 1:
    targets[indices[????:]] = ignore_index
```

# Ch 7 DPO

[Chapter_7_Exercise_Follow_Instructions_dpo.ipynb](https://chatgpt.com/library?file_id=libfile_a33fc75e79b081919eceea948657fcbf&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_7_Exercise_Follow_Instructions_dpo.ipynb)

**PreferenceDataset.__init__ — 셀 1, 빈칸 1~2**

```python
chosen_full_tokens = tokenizer.encode(f"{prompt}\n\n### Response:\n{????}")
rejected_full_tokens = tokenizer.encode(f"{prompt}\n\n### Response:\n{????}")
```

**compute_logprobs: Shift — 셀 1, 빈칸 3~4**

```python
labels = labels[:, ????:].clone()
logits = logits[:, :????, :]
```

**compute_logprobs: Gather — 셀 1, 빈칸 5**

```python
selected_log_probs = torch.gather(
    input=????,
    dim=-1,
    index=labels.unsqueeze(-1)
).squeeze(-1)
```

**compute_dpo_loss — 셀 1, 빈칸 6~9**

```python
model_logratios = ???? - model_rejected_logprobs
reference_logratios = ???? - reference_rejected_logprobs

logits = model_logratios - ????

losses = -F.????(beta * logits)
```
