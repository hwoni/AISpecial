# GPT Model Flow Chart

AI Specialist LLM 강의 Ch2~7 복습 노트. Ch2~4는 텍스트를 GPT의 다음 토큰 점수로 바꾸는 과정이고, Ch5~7은 데이터와 학습 목표를 바꿔 GPT를 사용하는 과정이다.

## GPT 사전학습 Flow · Ch5 Pretraining

Train 배치 하나에서 **다음 토큰을 예측하고, 정답과 비교하고, 가중치를 업데이트하는 순서**다. 다음 배치부터는 업데이트된 가중치로 같은 연산을 수행한다.

```mermaid
flowchart TD
    A["Train 텍스트 → 토큰화"] --> B["Dataset과 DataLoader<br/>입력 X와 한 칸 이동한 정답 Y"]
    B --> C["Train 배치 하나 · optimizer.zero_grad()"]
    C --> D["X → 토큰 임베딩 + 위치 임베딩 → Dropout"]
    D --> E["LayerNorm → Causal Attention → Dropout → Residual Add"]
    E --> F["LayerNorm → FFN: Linear → GELU → Linear<br/>→ Dropout → Residual Add"]
    F --> G{"Transformer Block N개 완료?"}
    G -->|다음 블록| E
    G -->|완료| H["최종 LayerNorm → 출력층 → 다음 토큰 logits"]
    B -->|정답 Y| I["모든 위치의 logits와 정답 Y → Cross-Entropy Loss"]
    H --> I
    I --> J["loss.backward() · 기울기 계산"]
    J --> K["optimizer.step() · 가중치 업데이트"]
    K --> L{"학습할 배치가 더 있나?"}
    L -->|다음 배치 또는 다음 epoch| C
    L -->|설정한 epoch 완료| M["학습 완료"]
```

- **입력과 정답.** 원문 토큰이 `[10, 20, 30, 40]`이면 `X = [10, 20, 30]`, `Y = [20, 30, 40]`이다. X는 모델을 통과하고, Y는 Cross-Entropy에서 각 입력 위치의 다음 토큰 정답으로 쓰인다.
- **한 번의 Forward.** GPT-2 Small 실습에서는 Transformer Block 12개를 차례로 통과한다. 각 블록에서 Causal Attention은 토큰 간 문맥을 섞고, FFN은 토큰별 특징을 `D → 4D → D`로 바꾼다. GELU는 FFN의 두 Linear 사이에 있고, Attention의 Softmax는 토큰별 참조 가중치를 만든다.
- **배치당 한 번의 업데이트.** 마지막 블록 뒤에 출력층이 `(B, T, V)` 형태의 logits를 만든다. Loss 계산 시 logits는 `(B*T, V)`, 정답은 `(B*T,)`로 편다. 그 뒤 `loss.backward()`가 기울기를 계산하고 `optimizer.step()`이 가중치를 업데이트한다. Train Set 전체를 한 바퀴 돌면 1 epoch다.
- **Validation.** 학습 중 별도로 Forward와 Loss 계산을 수행해 성능을 확인한다. 이 단계에서는 가중치를 업데이트하지 않는다.

[Ch5 Pretraining 노트북](llm_hands_on_/Chapter_5_Excercise_Pretraining.ipynb)

## 참고 · 생성과 분류까지 포함한 GPT의 활용 흐름

```mermaid
flowchart TD
    A["텍스트 → 토큰화 → 입력 ID (B, T)"] --> B["토큰 임베딩 + 위치 임베딩 → Dropout (B, T, D)"]
    B --> C["블록 전반부 · LayerNorm → Causal Attention → Dropout → 입력 더하기"]
    C --> D["블록 후반부 · LayerNorm → FFN → Dropout → 입력 더하기"]
    D --> E{"Transformer Block N개를 모두 통과했나?"}
    E -->|다음 블록| C
    E -->|마지막 블록 완료| F["최종 LayerNorm → 특징 (B, T, D)"]
    F --> G["언어 모델 출력층 · D → V"]
    F --> H["분류용으로 교체한 출력층 · D → 2"]
    G --> I["다음 토큰 학습 · 모든 위치의 점수와 정답 비교"]
    G --> J["토큰 생성 · 마지막 위치의 점수로 한 토큰 선택"]
    H --> K["스팸 분류 · 마지막 위치의 두 클래스 점수 사용"]
    I --> L["Cross-Entropy Loss → backward() → optimizer.step()"]
    K -->|분류 학습| L
    K -->|분류 추론| M["점수가 높은 클래스 선택"]
    L -->|다음 학습 배치| B
    J -->|선택한 ID를 붙여 다음 토큰 생성| B
```

- **Attention 내부.** LayerNorm을 거친 입력에서 선형 투영으로 Q·K·V를 만든다. Head별로 Q와 K를 내적하고, 미래 위치 마스크와 스케일링을 적용한다. Softmax로 얻은 가중치에 Dropout을 적용한 뒤 V를 가중합한다. Head 결과를 합쳐 출력 투영을 한다. Softmax는 각 토큰 위치를 얼마나 참고할지 결정한다.
- **FFN 내부.** 첫 번째 Linear로 특징을 `D → 4D`로 늘리고, **GELU**를 적용한 뒤 두 번째 Linear로 `4D → D`로 줄인다. GELU는 **Attention을 마친 뒤 FFN의 두 Linear 사이**에서 적용한다. 차원을 `D`로 돌려놓으면 원래 입력을 더하는 Residual Connection을 적용할 수 있다.
- **블록 반복과 학습 반복.** 블록 `N`개는 **한 번의 Forward 안에서** 차례로 계산한다. GPT-2 Small 실습 설정에서는 `N=12`다. 학습 배치 하나가 모든 블록과 출력층을 통과한 뒤 Loss를 계산한다. `loss.backward()`는 기울기를 계산하고, `optimizer.step()`은 학습 가능한 가중치를 업데이트한다. 다음 배치에서는 업데이트된 가중치로 Forward를 다시 수행한다. Train Set 전체의 배치를 한 바퀴 돌면 1 epoch다.
- **같은 본체에서 갈리는 두 출력.** 다음 토큰 예측용 GPT는 단어장 크기 `V`만큼 점수를 출력한다. 사전학습에서는 모든 위치의 점수를 채점하고, 생성에서는 마지막 위치의 점수로 다음 토큰을 고른다. Ch6 스팸 분류에서는 출력층을 두 클래스용으로 교체하고 마지막 위치의 점수를 사용한다. **어떤 일을 할지는 출력층과 학습 목표를 정할 때 결정한다.**
- **평가와 추론.** Validation에서는 Forward와 평가용 Loss를 계산한다. 생성·분류 추론에서는 Forward로 예측을 얻는다. 가중치를 바꾸는 Backward와 Optimizer 단계는 학습 배치에서 수행한다.

## 1. 챕터별 학습 흐름

```mermaid
flowchart TD
    A["Ch2 · 텍스트에서 토큰 ID와 정답 만들기"] --> B["토큰 임베딩과 위치 임베딩"]
    B --> C["Ch3 · Causal Self-Attention"]
    C --> D["Ch4 · Transformer Block과 출력층으로 GPT 구성"]
    D --> E["Ch5 · 원문의 다음 토큰으로 사전학습"]
    D --> G["생성 · 마지막 위치에서 다음 토큰 선택"]
    E --> F["사전학습 GPT 가중치"]
    F --> H["Ch6 · 스팸 분류용 파인튜닝 또는 LoRA"]
    F --> I["Ch7 · SFT로 지시문과 응답 학습"]
    I -.-> J["Ch7 · DPO로 응답 선호도 학습"]
```

Ch3 Attention은 **Ch4 Transformer Block 안에 들어가는 부품**이다. 전체 흐름도의 Ch3 → Ch4는 공부하는 순서다. Ch6 분류와 Ch7 응답 학습은 사전학습 GPT를 활용하는 각각의 실습이다. 점선은 SFT 후 DPO를 적용할 수 있다는 연결을 뜻한다. 이 저장소의 DPO 노트북은 Policy와 Reference에 같은 GPT-2 Medium 체크포인트를 불러온다.

## 2. Ch2~4 · 토큰 ID가 다음 토큰 점수가 되는 과정

```mermaid
flowchart TD
    A["토크나이저 · 문장을 토큰 ID로 변환"] --> B["Dataset · 입력과 다음 토큰 정답 만들기"]
    B --> C["입력 ID · DataLoader로 배치 구성"]
    B --> T["정답 ID · Loss 계산까지 보관"]
    C --> D["토큰 벡터와 위치 벡터 더하기"]
    D --> E["Transformer Block · Attention과 FFN 반복"]
    E --> F["최종 LayerNorm과 출력층"]
    F --> G["각 위치의 다음 토큰 점수"]
    G --> H["학습 · 모든 위치에서 Loss 계산"]
    T --> H
    G --> I["생성 · 마지막 위치에서 다음 토큰 선택"]
    I --> J["선택한 토큰을 입력 끝에 추가"]
    J --> D
```

**Ch2 Dataset과 Embedding.** 토큰 ID가 `[10, 20, 30, 40]`이면 입력은 `[10, 20, 30]`, 정답은 `[20, 30, 40]`이다. 각 입력 위치의 정답은 원문에서 바로 다음 토큰을 가져온다. `stride`는 다음 샘플의 시작점을 얼마나 옮길지 정한다. 모델 입력에는 토큰 임베딩과 위치 임베딩을 더한다. 정답은 토큰 ID 형태로 보관한다.

**Ch3 Attention.** 같은 입력을 Q, K, V로 각각 선형 변환한다. Q와 K를 비교하면 각 위치가 다른 위치를 얼마나 참고할지 점수가 나온다. 이전 위치와 현재 위치만 볼 수 있도록 미래 위치를 가린 후, 키 축으로 Softmax를 적용한다. 가중치로 V를 합치면 각 위치의 문맥 벡터가 된다.

```mermaid
flowchart TD
    A["입력 벡터"] --> B["Q · K · V 투영과 Head 분리"]
    B --> C["Q와 K 내적 · 점수 스케일링"]
    C --> D["미래 위치 마스킹 · 키 축 Softmax"]
    D --> E["Attention 가중치로 V 가중합"]
    E --> F["Head 결과 결합 · 출력 투영"]
```

멀티헤드에서는 토큰별 **특징 축**을 Head로 나눈다. 각 Head가 토큰 위치 간 점수를 계산한다. 예를 들어 특징 768개를 12개 Head로 나누면 Head마다 특징 64개를 쓰고, 전체 Attention 점수의 shape은 `(B, 12, T, T)`다. 위 그림은 핵심 연산 위주다. 실습 코드에서는 Softmax 뒤에 Dropout도 적용한다.

**Ch4 GPT.** 블록 전반부는 `LayerNorm → Causal Attention → 입력 더하기`이고, 후반부는 `LayerNorm → FFN → 입력 더하기`다. Attention은 토큰 간 정보를 섞고, FFN은 각 토큰의 특징을 변환한다. 블록을 반복한 뒤 최종 LayerNorm과 출력층을 통과하면 각 위치에서 다음 토큰 후보의 점수인 logits가 나온다.

| 데이터 | Shape | 내용 |
| --- | --- | --- |
| 입력 및 정답 ID | `(B, T)` 각각 | 샘플마다 입력 ID와 한 칸 이동한 정답 ID |
| 임베딩 및 각 GPT 블록의 출력 | `(B, T, D)` | 각 위치의 특징 벡터 |
| GPT의 다음 토큰 logits | `(B, T, V)` | 각 입력 위치마다 단어장 전체의 후보 점수 |
| 생성에 사용하는 logits | `(B, V)` | `logits[:, -1, :]`로 고른 마지막 위치의 후보 점수 |

`B`는 배치 크기, `T`는 토큰 개수, `D`는 임베딩 차원, `V`는 단어장 크기다. 예를 들어 입력이 `[10, 20, 30]`이면 학습할 때는 세 위치의 점수를 모두 채점한다. 생성할 때는 `30` 위치의 점수로 다음 토큰을 고르고 입력 끝에 붙여 반복한다.

## 3. Ch5~7 · 정답과 Loss, 업데이트 대상이 어떻게 달라지는가

| 실습 | 입력과 정답 | Loss에 넣는 출력 | 업데이트 대상 |
| --- | --- | --- | --- |
| **Ch5 Pretraining** | 원문 토큰과 한 칸 이동한 다음 토큰 ID | `(B, T, V)`를 `(B*T, V)`로, 정답 `(B, T)`를 `(B*T,)`로 펴서 Cross-Entropy | GPT 가중치 |
| **Ch6 Classification** | 메시지와 스팸/정상 라벨 | 출력층을 2개 클래스로 교체하고 마지막 위치 점수 `(B, 2)`를 라벨 `(B,)`와 비교 | 새 분류층, 마지막 Transformer Block, 최종 LayerNorm |
| **Ch6 LoRA** | 같은 스팸/정상 분류 데이터 | 분류 Loss는 동일. Linear 출력에 학습 가능한 저랭크 보정값을 더함 | 이 실습은 기존 파라미터를 동결한 뒤 추가한 LoRA 행렬을 학습 |
| **Ch7 SFT** | 지시문과 모범 응답을 포맷팅한 텍스트 | 다음 토큰 Cross-Entropy. 실습의 기본 collate는 첫 종료 토큰을 유지하고 뒤따르는 패딩을 `-100`으로 지정 | 지시문 형식에 맞춰 답하도록 GPT를 파인튜닝 |
| **Ch7 DPO** | 동일 지시문에 대한 선호 응답과 비선호 응답 | Policy와 Reference가 두 응답에 매긴 로그 확률 네 개로 선호도 차이를 계산 | Policy만 업데이트하고 Reference는 고정 |

**Ch5가 자기지도학습인 이유.** 다음 토큰 정답을 원문에서 자동으로 만든다. 학습 루프는 `예측 → Cross-Entropy → loss.backward() → optimizer.step()` 순서다. Ch6 분류는 별도로 붙은 스팸 라벨을 쓰는 지도학습이다. CNN, ViT, GPT는 모델 구조를 가리키고, 지도학습과 자기지도학습은 정답을 구성하는 방식을 가리킨다.

**Train과 Validation.** Ch5 노트북은 텍스트를 앞 90%의 Train과 뒤 10%의 Validation으로 나눈다. Train Loss로 가중치를 업데이트하고, Validation Loss는 평가 모드에서 가중치 업데이트 없이 확인한다. Ch5의 평가용 분할은 Validation이다. Test는 모델과 설정을 확정한 뒤 사용하는 최종 평가 데이터다. 같은 구분은 ResNet18과 ViT에도 적용된다.

**Ch7의 두 실습.** SFT는 예시 응답이 들어 있는 시퀀스를 다음 토큰 예측 방식으로 학습한다. DPO에서는 각 모델에서 `선호 응답 점수 - 비선호 응답 점수`를 계산하고, Policy의 차이가 Reference보다 커지는 방향으로 학습한다. DPO 노트북에서 응답 점수를 만들 때는 다음 토큰 위치를 정렬하고 `log_softmax`와 `gather`로 해당 토큰의 로그 확률을 골라, 선택된 응답 위치를 평균한다.

## 강의 기록과 노트북

- [Day 1 · 토큰화, 데이터셋, Causal Attention](day-01/README.md)
- [Day 2 · GPT 구조, 사전학습, 파인튜닝](day-02/README.md)
- [Ch2~7 실습 노트북 목록](llm_hands_on_/README.md)
- [LLM·LVM 개념 흐름도 모음](../FLOWCHARTS.md)
