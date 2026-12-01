# 언어모델 빈칸 정답과 해설

[통합 복습](README.md) · [빈칸 문제편](questions.md) · [정답과 해설](answers.md)

번호별 답은 위에서 아래로, 한 줄에서는 왼쪽부터 읽습니다. 강의 노트북의 TODO와 앞뒤 코드로 복원한 답이며, 이유는 이해를 돕는 AI 해설입니다. 코드는 실행 검증하지 않았습니다.

# Ch 1 벡터 공간

[Chapter_1_Exercise_Vector Space.ipynb](https://chatgpt.com/library?file_id=libfile_31764985a8648191918f8bae61f94ab4&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_1_Exercise_Vector%20Space.ipynb)

셀 3 개념 답 · ID는 단어를 찾는 번호다. 학습된 벡터에는 함께 쓰이는 문맥의 특징이 담겨 있어 방향이 얼마나 비슷한지 비교할 수 있다.

# Ch 2 데이터셋

[Chapter_2_Exercise_Dataset(1).ipynb](https://chatgpt.com/library?file_id=libfile_16129757b6b88191b128b6f70b20e05c&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_2_Exercise_Dataset.ipynb)

**Tokenizer — 셀 1, 빈칸 1~2**

`encode`, `decode`

encode는 문자열을 ID로, decode는 ID를 문자열로 되돌린다. allowed_special은 EOT 특수 토큰을 인코딩할 수 있게 한다.

**Input과 Target 이동 — 셀 2, 빈칸 3~4**

`1`, `1`

context_size=4, 원본 [10,20,30,40,50]이라면 x=[10,20,30,40], y=[20,30,40,50]. Python 슬라이스의 끝 인덱스는 포함하지 않으므로 시작과 끝을 모두 1칸 이동해야 길이가 같다.

**GPTDatasetV1.__init__: Sliding Window — 셀 3, 빈칸 5~10**

`i`, `i`, `i`, `1`, `i`, `1`

i=0, max_length=4면 Input은 [0:4], Target은 [1:5]. stride=2이면 다음 i=2, Input [2:6], Target [3:7]. stride는 샘플 사이 이동이고 Target의 이동은 항상 1이다. range의 끝 len(token_ids)-max_length는 다음 토큰 정답이 존재하는 구간까지만 반복하려는 것.

**GPTDatasetV1.__getitem__ — 셀 3, 빈칸 11~12**

`idx`, `idx`

같은 idx에 해당하는 Input과 Target을 반환해야 정답이 뒤섞이지 않는다. __len__은 샘플 개수. 각 샘플 Shape은 (max_length,)이다.

**create_dataloader_v1 — 셀 4, 빈칸 13**

`dataset`

이미 만든 GPTDatasetV1 객체를 DataLoader에 전달한다. batch_size는 한 번에 공급할 샘플 수, shuffle은 순서를 섞는 옵션, drop_last는 마지막 불완전한 배치를 버리는 옵션, num_workers는 데이터 로딩 작업 프로세스 수다. 출력 Input/Target 각각 (B,T).

**Token Embedding — 셀 6, 빈칸 14~16**

`vocab_size`, `output_dim`, `input_ids`

vocab_size=6, output_dim=3인 표는 (6,3). input_ids=[2,3,5,1]의 각 ID가 행 번호이므로 출력은 (4,3). ID 자체의 크기가 의미 유사도를 나타내는 것은 아니다.

# Ch 3 Attention

[Chapter_3_Excercise_Attention(2).ipynb](https://chatgpt.com/library?file_id=libfile_15c28ca7591c8191bf89cc935428952a&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_3_Excercise_Attention.ipynb)

**CausalAttention.__init__: Q/K/V Linear 선언 — 셀 1, 빈칸 1~9**

`Linear`, `d_in`, `d_out`, `Linear`, `d_in`, `d_out`, `Linear`, `d_in`, `d_out`

같은 입력 차원 d_in에서 출력 차원 d_out으로 변환하는 독립 Linear 세 개를 정의한다. 실제 예시 d_in=3, d_out=2. bias=False이면 b를 추가하지 않는다. __init__은 레이어 준비, forward는 실제 계산이다.

**CausalAttention.forward: Q/K/V 생성 — 셀 1, 빈칸 10~15**

`W_key`, `x`, `W_query`, `x`, `W_value`, `x`

각각 같은 x에 서로 다른 Weight를 적용한다. x (2,6,3) → Q/K/V 각각 (2,6,2). 순서가 K, Q, V인 원본에 맞춘다.

**Attention Score — 셀 1, 빈칸 16~17**

`queries`, `keys`

Q (B,T,D) @ K.transpose(1,2) (B,D,T) = (B,T,T). 실제 (2,6,2) @ (2,2,6) → (2,6,6). 각 행은 Query 위치, 각 열은 Key 위치의 관련성이다.

**Causal Masking — 셀 1, 빈칸 18**

`-torch.inf`

torch.triu(torch.ones(...), diagonal=1)로 대각선 위(미래 위치)만 True인 마스크를 만든다. register_buffer는 학습 파라미터가 아닌 모델 상태로 등록한다. masked_fill_은 값을 직접 바꾼다. -inf는 Softmax에서 0이 된다. -100으로 Loss를 제외하는 Chapter 7과 다르다.

**Attention Weight — 셀 1, 빈칸 19**

`softmax`

keys.shape[-1]는 여기서 d_out=2이다. 제곱근으로 나눠 큰 내적 때문에 Softmax가 너무 뾰족해지는 문제를 완화한다. dim=-1은 각 Query가 참고하는 Key 방향을 정규화한다. Dropout은 그 이후 적용되므로 학습 중 Dropout 이후 행의 합이 항상 1인 것은 아니다.

**Context Vector — 셀 1, 빈칸 20**

`values`

(B,T,T) @ (B,T,D) → (B,T,D). 실제 (2,6,6) @ (2,6,2) → (2,6,2). Score는 관련성이고 Value는 정보 자체다.

**Attention 객체 실행 — 셀 2, 빈칸 21**

`ca`

ca는 CausalAttention의 인스턴스다. ca(batch)는 nn.Module 호출을 통해 forward를 수행한다. 실제 입력 batch는 (2,6,3), 출력은 (2,6,2).

# Ch 4 GPT

[Chapter_4_Excercise_GPT(1).ipynb](https://chatgpt.com/library?file_id=libfile_697af2509f9c81919365b3c171a8742f&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_4_Excercise_GPT.ipynb)

**LayerNorm.forward — 셀 3, 빈칸 1~4**

`mean`, `var`, `scale`, `shift`

평균을 빼고 표준편차로 나누며 eps로 0 나눗셈을 예방한다. scale과 shift는 학습 가능한 파라미터다. 입력 (B,T,D)와 출력 Shape이 같다. 평균·분산은 마지막 특징 축에서 계산하며 keepdim=True로 Broadcasting을 가능하게 한다.

**FeedForward.__init__ — 셀 3, 빈칸 5~7**

`4`, `GELU`, `4`

GPT-2 Small 예시 768→3072→768. 중간에 GELU를 적용하여 비선형성을 넣는다. 마지막 차원을 복원해야 Residual로 입력과 더할 수 있다.

**TransformerBlock.forward — 셀 4, 빈칸 8~9**

`att`, `ff`

norm1 → att → dropout → shortcut 덧셈. norm2 → ff → dropout → shortcut 덧셈. Attention은 토큰 간 정보를 섞고 FFN은 토큰별 특징을 처리한다. self.att는 __init__에서 정의된 이름이고 self.attn이 아니다.

**GPTModel.__init__ — 셀 4, 빈칸 10~12**

`vocab_size`, `context_length`, `vocab_size`

토큰 임베딩 표 (50257,768), 위치 임베딩 표 (1024,768), 출력 Linear는 768→50257. nn.Linear의 실제 Weight 표는 (out_features,in_features) 순서다.

**GPTModel.forward — 셀 4, 빈칸 13~15**

`pos_embeds`, `trf_blocks`, `out_head`

Token Embedding과 Position Embedding을 더해 (B,T,768). 12개 Transformer Block과 Final Norm을 통과해도 Shape은 유지. out_head에서 (B,T,50257)로 변환된다. out_head라는 변수명에 주의.

**generate_text_simple — 셀 5, 빈칸 16~19**

`no_grad`, `-1`, `argmax`, `cat`

idx_cond는 최근 context_size개 토큰만 모델에 넣는다. no_grad로 추론 그래프를 만들지 않는다. logits[:, -1, :]는 마지막 토큰 위치의 다음 토큰 예측 (B,V). argmax(..., keepdim=True)는 (B,1) ID를 만들고 cat(dim=1)으로 기존 (B,T)에 붙여 (B,T+1)로 만든다.

# Ch 5 사전학습

[Chapter_5_Excercise_Pretraining.ipynb](https://chatgpt.com/library?file_id=libfile_e4b42f5377788191944c234c28c1a224&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_5_Excercise_Pretraining.ipynb)

**calc_loss_batch — 셀 2, 빈칸 1~3**

`cross_entropy`, `flatten`, `flatten`

logits=(B,T,V), target=(B,T). 예를 들어 (2,4,50257)→(8,50257), (2,4)→(8,). 각 토큰 위치의 정답을 예측한다. Cross Entropy에는 별도 Softmax를 하지 않은 logits를 전달한다.

**train_model_simple — 셀 3, 빈칸 4~8**

`train`, `zero_grad`, `calc_loss_batch`, `backward`, `step`

학습 모드를 켜고 배치마다 이전 Gradient 제거 → 순전파 및 Loss → 역전파 → Weight 업데이트. zero_grad는 Weight 초기화가 아니며 backward 자체는 Weight를 변경하지 않는다. step에서 Optimizer가 파라미터를 수정한다.

**generate — 셀 4, 빈칸 9~11**

`-1`, `argmax`, `idx_next`

마지막 위치에서 가장 점수 높은 토큰을 선택하고 EOS이면 종료, 아니면 기존 입력 끝에 추가한다. 원본의 docstring에 Top-k/Temperature가 적혀 있지만 실제 구현은 Greedy이며 해당 샘플링 연산은 없다.

**text_to_token_ids / token_ids_to_text — 셀 5, 빈칸 12~13**

`unsqueeze`, `squeeze`

문자열→토큰 리스트 (T,)→unsqueeze(0)으로 (1,T). 반대로 squeeze(0)으로 배치 축을 제거하고 decode. 한 문장 생성용 함수이다.

**main: AdamW — 셀 5, 빈칸 14~15**

`parameters`, `lr`

model.parameters()로 학습 파라미터를 전달하고 lr로 학습률을 설정한다. Weight decay는 AdamW의 정규화 설정이다.

# Ch 6 분류

[Chapter_6_Excercise_Finetuning_Classification.ipynb](https://chatgpt.com/library?file_id=libfile_8d1f897dfb5c8191a91c54fed25f1049&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification.ipynb)

**SpamDataset.__init__ — 셀 1, 빈칸 1~2**

`self.max_length`, `pad_token_id`

학습 데이터의 가장 긴 길이를 기준으로 하고 검증·테스트는 그 길이를 전달받는다. 길이가 5인데 max_length=4이면 앞 4개만, 길이가 2이면 pad_token_id=50256을 2개 붙인다.

**SpamDataset.__getitem__ — 셀 1, 빈칸 3**

`Label`

CSV의 Text가 입력, Label이 정답이다. 반환되는 정답은 다음 토큰 배열이 아니라 스칼라 0 또는 1. 배치의 target Shape은 (B,).

**calc_loss_batch — 셀 1, 빈칸 4**

`-1`

모델 출력 (B,T,2)에서 마지막 위치를 뽑아 (B,2)로 만든다. 실제 마지막 비패딩 토큰을 찾는 로직은 없고, 패딩을 포함한 마지막 위치를 사용한다. CE는 target (B,)과 비교한다.

**기존 Weight 동결과 Output Head 교체 — 셀 2, 빈칸 5~6**

`False`, `num_classes`

모든 기존 파라미터 requires_grad=False 이후 새 Linear(768,2)를 만들면 새 레이어는 기본적으로 학습 가능하다. 기존 구조 전체를 새로 학습할 필요 없이 분류 결과를 내는 층을 만든다.

**일부 기존 레이어 학습 허용 — 셀 2, 빈칸 7~9**

`-1`, `True`, `True`

마지막 Transformer Block[-1]과 Final Norm의 파라미터만 다시 학습 가능하게 한다. 새 Output Head도 학습한다. 이 범위는 실습에서 선택한 전략이지 필수 규칙은 아니다.

# Ch 6 LoRA

[Chapter_6_Excercise_Finetuning_Classification_LoRA.ipynb](https://chatgpt.com/library?file_id=libfile_0f613dbc63a08191bb6ccfe0a102ff03&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_6_Excercise_Finetuning_Classification_LoRA.ipynb)

**LoRALayer.__init__ — 셀 3, 빈칸 1~2**

`rank`, `rank`

A=(in_dim,rank), B=(rank,out_dim). 예시 768→16→768. A/B의 원소는 24,576개이고 768×768은 589,824개이다(정방형 Linear의 bias 제외 예시). B=0이라 초기 추가 출력이 0이며 기존 Linear 출력이 보존된다.

**LoRALayer.forward — 셀 3, 빈칸 3~5**

`alpha`, `A`, `B`

x @ A @ B의 Shape은 (...,in_dim)→(...,rank)→(...,out_dim). alpha/rank는 추가 출력의 크기 조절. 이 실습은 16/16=1. A/B는 학습 대상, alpha와 rank는 설정값이다.

**LinearWithLoRA.forward — 셀 3, 빈칸 6**

`lora`

self.linear(x)는 원래 경로, self.lora(x)는 추가 경로. 두 출력 Shape이 같아 더할 수 있다. 원래 Linear를 삭제하지 않는다.

**replace_linear_with_lora — 셀 3, 빈칸 7**

`Linear`

named_children으로 하위 모듈을 순회하여 Linear이면 wrapper를 설정하고, 아니면 하위로 재귀 호출한다. 원본은 특정 Target Modules 필터 없이 발견한 Linear를 감싼다.

**main: Freezing 후 LoRA 적용 — 셀 4, 빈칸 8~9**

`False`, `replace_linear_with_lora`

이 노트북은 Output Head를 먼저 교체하고 전체를 동결한 뒤 LoRA를 추가한다. 따라서 기본 분류 head도 고정되고 그 head에 추가된 A/B는 학습 가능하다. Chapter 6-1의 순서와 차이가 있다.

# Ch 7 지시학습

[Chapter_7_Exercise_Follow_Instructions.ipynb](https://chatgpt.com/library?file_id=libfile_dd284ff8ca3c8191b384dad54296db4f&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_7_Exercise_Follow_Instructions.ipynb)

**custom_collate_fn: 종료 토큰과 Padding — 셀 1, 빈칸 1~2**

`pad_token_id`, `pad_token_id`

batch_max_length는 배치에서 가장 긴 토큰 길이+1. 먼저 실제 문장 끝을 50256으로 표시한 뒤 나머지를 같은 ID로 채운다. Input에도 사용할 공통 배열이므로 처음부터 -100을 넣으면 안 된다.

**custom_collate_fn: Input/Target Shift — 셀 1, 빈칸 3~4**

`-1`, `1`

padded=[10,20,30,50256,50256,50256]이면 inputs=[10,20,30,50256,50256], targets=[20,30,50256,50256,50256]. Input의 마지막을 빼고 Target의 첫 번째를 빼면 모두 길이가 같다.

**custom_collate_fn: Padding Masking — 셀 1, 빈칸 5**

`1`

mask=targets==pad_token_id는 50256 위치를 True로 표시한다. nonzero().squeeze()는 해당 위치를 인덱스로 추출한다. indices=[2,3,4]일 때 indices[1:]=[3,4]. targets[3], targets[4]만 -100으로 바꾸고 첫 EOT는 남긴다. numel()>1 조건은 추가 Padding이 있을 때만 실행하며 scalar 인덱스인 경우에도 슬라이스를 피한다.

# Ch 7 DPO

[Chapter_7_Exercise_Follow_Instructions_dpo.ipynb](https://chatgpt.com/library?file_id=libfile_a33fc75e79b081919eceea948657fcbf&account_id=personal) · [저장소 원본](../llm_hands_on_/Chapter_7_Exercise_Follow_Instructions_dpo.ipynb)

**PreferenceDataset.__init__ — 셀 1, 빈칸 1~2**

`chosen_response`, `rejected_response`

같은 Prompt에 각각 선호 답변과 비선호 답변을 붙이고 토큰화한다. 예: 한국의 수도는? + 서울 / 한국의 수도는? + 부산. 모델 입력은 두 가지 전체 시퀀스이다.

**compute_logprobs: Shift — 셀 1, 빈칸 3~4**

`1`, `-1`

labels는 (B,T)에서 첫 위치를 제외하고 logits는 (B,T,V)에서 마지막 시간 위치를 제외한다. 결과 (B,T-1), (B,T-1,V). GPT의 각 위치는 다음 토큰을 예측하므로 한 칸 정렬이 필요하다.

**compute_logprobs: Gather — 셀 1, 빈칸 5**

`log_probs`

log_softmax를 거친 (B,T-1,V)에서 정답 ID만 뽑는다. 예를 들어 정답 ID=2, 로그 확률 [-2.0,-1.5,-0.4]라면 -0.4를 가져온다. unsqueeze(-1)으로 인덱스를 (B,T-1,1)로 만들고 gather 후 squeeze(-1)로 (B,T-1)로 되돌린다. argmax와 달리 실제 주어진 정답의 값을 찾는다.

**compute_dpo_loss — 셀 1, 빈칸 6~9**

`model_chosen_logprobs`, `reference_chosen_logprobs`, `reference_logratios`, `logsigmoid`

Policy Chosen−Rejected, Reference Chosen−Rejected의 차이를 비교한다. 예: Policy (-2)-(-7)=5, Reference (-4)-(-6)=2 → logits=3. beta>0일 때 logits가 커질수록 -logsigmoid(beta*logits)는 작아진다. 이 logits는 KL Divergence 자체가 아니다. beta는 기준 모델과의 제약에 관련된 하이퍼파라미터다. 원본은 샘플별 Loss의 평균을 반환한다.
