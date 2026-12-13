# 꼭 외우기

## LLM

토크나이저로 토큰 ID 만들기 → 한 칸 밀어 정답 만들기 → 임베딩 → Causal Attention → GPT → 사전학습 → 스팸 분류·LoRA.

### Ch.2 · Tokenizer / 다음 토큰 정답

**암기 흐름** — `encode`로 문자열을 토큰 ID로 바꾸고 `decode`로 복원한다. `enc_text[50:]`는 앞의 토큰 50개를 건너뛴다. `context_size`는 입력 길이, `stride`는 다음 입력의 시작점이 이동하는 간격이다.

```python
import os

import requests
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

tokenizer = tiktoken.get_encoding("gpt2")
text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
strings = tokenizer.decode(integers)

file_path = "datas/the-verdict.txt"
os.makedirs("datas", exist_ok=True)
if not os.path.exists(file_path):
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(file_path, "wb") as file:
        file.write(response.content)

with open(file_path, encoding="utf-8") as file:
    raw_text = file.read()

enc_sample = tokenizer.encode(raw_text)[50:]
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]
```

입력이 `[A, B, C, D]`이면 정답은 `[B, C, D, E]`다. Causal Attention을 적용하면 `A → B`부터 `A B C D → E`까지 네 위치 모두 다음 토큰을 예측한다.

### Ch.2 · GPTDatasetV1 / DataLoader

**암기 흐름** — `i : i + max_length`가 입력이고, 시작과 끝을 모두 한 칸 민 `i + 1 : i + max_length + 1`이 정답이다. `__getitem__`에서 같은 샘플 번호의 입력·정답을 반환한다.

```python
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        assert len(token_ids) > max_length, "토큰이 최소 max_length + 1개 필요합니다."

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt, batch_size=4, max_length=256, stride=128,
    shuffle=True, drop_last=True, num_workers=0,
):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        drop_last=drop_last, num_workers=num_workers,
    )


dataloader = create_dataloader_v1(
    raw_text, batch_size=1, max_length=4, stride=1, shuffle=False,
)
data_iter = iter(dataloader)
first_batch = next(data_iter)
second_batch = next(data_iter)
```

`stride=1`이면 첫 입력 `[A, B, C, D]` 다음에 `[B, C, D, E]`가 온다. `next()`에는 `iter(dataloader)`로 만든 반복자를 넣는다.

### Ch.2 · Token Embedding / Positional Embedding

**암기 흐름** — `nn.Embedding(행 개수, 벡터 차원)`으로 표를 만들고 ID로 행을 조회한다. 토큰 ID `[2, 3, 5, 1]`을 넣으면 임베딩 표에서 2, 3, 5, 1번 행이 그 순서대로 나온다.

```python
torch.manual_seed(123)
input_ids = torch.tensor([2, 3, 5, 1])
embedding_layer = nn.Embedding(6, 3)
toy_embeddings = embedding_layer(input_ids)  # (4, 3)

max_length = 4
output_dim = 256
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False,
)
inputs, targets = next(iter(dataloader))  # inputs: (8, 4)

token_embedding_layer = nn.Embedding(50257, output_dim)
pos_embedding_layer = nn.Embedding(max_length, output_dim)
token_embeddings = token_embedding_layer(inputs)  # (8, 4, 256)
pos_embeddings = pos_embedding_layer(torch.arange(max_length))  # (4, 256)
input_embeddings = token_embeddings + pos_embeddings  # (8, 4, 256)
```

위치 ID의 shape은 `(4,)`이다. 배치의 모든 샘플에 같은 위치 벡터 4개가 브로드캐스팅된다. 토크나이저 비교에서는 토크나이저마다 문장을 하나씩 `encode()`하고, 나온 ID를 같은 토크나이저로 `decode()`한다. 토크나이저를 교체하면 `tiktoken` 전용 `allowed_special` 호출도 조정한다.

```python
from transformers import AutoTokenizer

qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
exaone = AutoTokenizer.from_pretrained("LGAI-EXAONE/EXAONE-4.0-1.2B")

for text in ["안녕하세요, 반갑습니다!"]:
    for model_tokenizer in (qwen, exaone):
        ids = model_tokenizer.encode(text, add_special_tokens=True)
        print(ids, model_tokenizer.decode(ids, skip_special_tokens=True))
```

[Ch.2 실습 노트북](LLM/llm_hands_on_/Chapter_2_Exercise_Dataset.ipynb)

### Ch.3 · CausalAttention

**암기 흐름** — 같은 입력에서 별도의 `nn.Linear` 세 개로 Q·K·V 생성 → `Q @ Kᵀ` → 미래 위치를 `-torch.inf`로 가리기 → `sqrt(d_out)`으로 나누고 key 축에 softmax → dropout → `attn_weights @ values`.

```python
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x):
        _, num_tokens, _ = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        mask = self.mask[:num_tokens, :num_tokens].bool()
        attn_scores.masked_fill_(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values


inputs = torch.randn(6, 3)  # 노트북의 예제와 같은 shape
batch = torch.stack((inputs, inputs), dim=0)
attention = CausalAttention(
    d_in=inputs.shape[-1], d_out=2, context_length=batch.shape[1], dropout=0.0,
)
context_vecs = attention(batch)  # (2, 6, 2)
```

점수 shape은 `(B, T_query, T_key)`다. `dim=-1`이면 query 하나가 참고할 key들의 가중치 합이 dropout 전에 1이 된다. `diagonal=1`에서 현재 위치는 볼 수 있고, 미래 위치만 가려진다.

### Ch.3 · MultiHeadAttentionWrapper / MultiHeadAttention

**암기 흐름** — Wrapper는 헤드마다 `CausalAttention`을 실행해 마지막 축에 붙인다. 이때 `d_out`은 헤드 하나의 출력 차원이다. `MultiHeadAttention`에서는 Q·K·V 각각의 전체 출력 폭 `d_out`을 헤드 수로 나눈다.

```python
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape
        shape = (b, num_tokens, self.num_heads, self.head_dim)
        keys = self.W_key(x).view(*shape).transpose(1, 2)
        queries = self.W_query(x).view(*shape).transpose(1, 2)
        values = self.W_value(x).view(*shape).transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask = self.mask[:num_tokens, :num_tokens].bool()
        attn_scores.masked_fill_(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)
```

헤드 분리에서는 `(B, T, d_out) → (B, T, H, D) → (B, H, T, D)`로 바꾼다. 점수 shape은 `(B, H, T, T)`다. `attn_weights @ values`로 헤드마다 토큰 정보를 모으고, `transpose(1, 2)` 후 같은 토큰의 헤드 결과를 합친다. `out_proj`는 합친 벡터의 성분을 섞고 출력 차원 `d_out`을 유지한다.

[Ch.3 실습 노트북](LLM/llm_hands_on_/Chapter_3_Excercise_Attention.ipynb)

### Ch.4 · LayerNorm / GELU / FeedForward

**암기 흐름** — 토큰마다 마지막 축의 평균을 빼고 표준편차로 나눈 뒤, 학습 가능한 `scale`과 `shift`를 적용한다. FFN은 `emb_dim → 4 × emb_dim → GELU → emb_dim`이다.

```python
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x, approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)
```

`keepdim=True`로 평균과 분산의 마지막 축을 크기 1로 유지해 브로드캐스팅한다. GELU 본문은 노트북의 tanh 근사를 PyTorch 함수로 적었다. 복습할 줄은 FFN 중간의 `GELU()`다.

### Ch.4 · TransformerBlock / GPTModel

**암기 흐름** — `Norm → Attention → Dropout → Add`, 이어서 `Norm → FFN → Dropout → Add`. 두 번째 shortcut은 Attention 잔차를 더한 직후 새로 잡는다. 두 LayerNorm은 위치별로 독립적인 `scale`과 `shift`를 학습한다.

```python
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.att = MultiHeadAttention(
            d_in=emb_dim, d_out=emb_dim, context_length=cfg["context_length"],
            dropout=cfg["drop_rate"], num_heads=cfg["n_heads"], qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)
```

`context_length`는 위치 임베딩 표를 만들 때 쓸 최대 길이, `seq_len`은 이번에 꺼낼 위치 벡터 개수다. 텐서는 `(B, T) → (B, T, emb_dim) → (B, T, vocab_size)`로 바뀐다.

### Ch.4–5 · Greedy Generation / EOS / Encode·Decode

**암기 흐름** — 최근 `context_size`개만 모델에 입력 → 마지막 위치의 logits 선택 → `argmax`로 다음 토큰 ID 하나 선택 → 뒤에 붙이고 반복한다. `model.eval()`은 dropout을 끄고, `torch.no_grad()`는 생성 중 역전파용 그래프를 기록하지 않게 한다.

```python
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate(model, idx, max_new_tokens, context_size, eos_id=None):
    # EOS 조건을 사용하는 실습은 배치 크기 1 기준이다.
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        idx_next = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if eos_id is not None and idx_next.item() == eos_id:
            break
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())
```

`unsqueeze(0)`은 `(T,) → (1, T)`로 문장 하나의 배치 축을 붙인다. `squeeze(0)`은 배치 크기 1일 때 그 축을 제거한다. `keepdim=True` 덕분에 `idx_next`는 `(B, 1)`이다. EOS를 만나면 `cat` 전에 멈추므로 반환 결과에는 EOS가 붙지 않는다.

[Ch.4 실습 노트북](LLM/llm_hands_on_/Chapter_4_Excercise_GPT.ipynb)

### Ch.5 · Pretraining Loss / 학습 루프

**암기 흐름** — `zero_grad() → forward → cross_entropy → backward() → step()`. 다음 토큰 맞히기는 토큰 위치마다 정답이 하나 있으므로 `logits.flatten(0, 1)`로 배치와 토큰 축만 합친다.

```python
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs, eval_freq, eval_iter, start_context, tokenizer,
):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for _ in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            tokens_seen += input_batch.numel()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter,
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen
```

예를 들어 `(8, 4, 50257) → (32, 50257)`이고, 정답은 `(8, 4) → (32,)`다. 어휘 후보 점수 50,257개와 정답 토큰 ID 하나가 위치별로 짝을 이룬다. 위 루프의 `evaluate_model`과 `generate_and_print_sample`은 노트북의 보조 함수를 사용한다.

```python
# Ch.5 main()의 모델·옵티마이저 설정
torch.manual_seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GPTModel(gpt_config).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=settings["learning_rate"],
    weight_decay=settings["weight_decay"],
)
```

[Ch.5 실습 노트북](LLM/llm_hands_on_/Chapter_5_Excercise_Pretraining.ipynb)

### Ch.6 · Classification / SpamDataset

**암기 흐름** — 정상 `0`, 스팸 `1`을 붙이고 토큰화 → 목표 길이보다 긴 입력 자르기 → 모자란 자리만큼 오른쪽 패딩. 검증·테스트에도 학습 데이터의 `max_length`를 전달한다.

```python
import pandas as pd


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length

        self.encoded_texts = [
            encoded_text[:self.max_length] for encoded_text in self.encoded_texts
        ]
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def _longest_encoded_length(self):
        return max(len(encoded_text) for encoded_text in self.encoded_texts)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(label, dtype=torch.long)
```

토큰 `[12, 34, 56]`을 길이 5로 맞추면 `5 - 3`개를 붙여 `[12, 34, 56, 50256, 50256]`이 된다. `__getitem__`은 문장별 입력 토큰 벡터와 정수 라벨 하나를 반환한다.

### Ch.6 · Classification Head / Freezing / Loss

**암기 흐름** — 기존 GPT 파라미터 동결 → 출력층을 `emb_dim → 2`로 교체 → 마지막 TransformerBlock과 `final_norm` 학습 허용 → 마지막 위치의 `(B, 2)` logits로 loss 계산.

```python
def configure_classifier(model, emb_dim, num_classes=2):
    for param in model.parameters():
        param.requires_grad = False

    model.out_head = nn.Linear(emb_dim, num_classes)
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    return model


def calc_classification_loss(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return F.cross_entropy(logits, target_batch)
```

`[:, -1, :]`는 분류에 쓸 위치를 고르고, `argmax(dim=-1)`는 그 위치의 정상·스팸 점수 중 라벨 하나를 고른다. Ch.5는 토큰 위치마다 정답이 있고, Ch.6은 메시지마다 라벨이 하나다.

[Ch.6 Classification 실습 노트북](LLM/llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification.ipynb) · [Q12 예상문제](LLM/Practice%20Questions_LLM.md#q12-classification-fine-tuning)

### Ch.6 · LoRA / LinearWithLoRA

**암기 흐름** — 기존 Linear는 동결 → 입력마다 `x @ A @ B`로 보정값 계산 → `alpha / rank`를 곱하고 기존 Linear 출력에 더하기. `A`는 `(in_dim, rank)`, `B`는 `(rank, out_dim)`이다.

```python
import math


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha
        self.rank = rank

    def forward(self, x):
        return (self.alpha / self.rank) * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)


def configure_lora_classifier(model, emb_dim, rank, alpha, device):
    model.out_head = nn.Linear(emb_dim, 2)
    for param in model.parameters():
        param.requires_grad = False

    replace_linear_with_lora(model, rank, alpha)
    return model.to(device)
```

입력이 `(8, 4, 768)`이고 `rank=16`이면 보정 경로는 `(8, 4, 768) → (8, 4, 16) → (8, 4, 768)`이다. 토큰 수는 유지하고 토큰당 차원만 바꾼다. `B=0`에서 시작하므로 어댑터를 붙인 직후에는 각 Linear의 출력이 유지된다.

분류층을 먼저 교체하고 **LoRA를 붙이기 전에 동결**해야 새 `A`와 `B`가 학습 가능하다. Q13의 변형에서는 `LinearWithLoRA.__init__()` 안에서 `linear.parameters()`만 동결한다.

[Ch.6 LoRA 실습 노트북](LLM/llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification_LoRA.ipynb) · [Q13 예상문제](LLM/Practice%20Questions_LLM.md#q13-lora-fine-tuning)
