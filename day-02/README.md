# Day 02 GPT 아키텍처 개념 및 실습

2026년 12월 1일 · 교육 2일차

## 1. 강의 주제 및 학습 목표

입력 토큰이 멀티헤드 어텐션(Multi-Head Attention)과 트랜스포머 블록(Transformer Block)을 거쳐 다음 토큰의 로짓(Logits)으로 변환되는 과정을 이해한다. [공개 강의 자료](https://github.com/heury/llm_hands_on)

## 2. 핵심 개념 및 용어

- **멀티헤드 어텐션**은 쿼리·키·값(Q/K/V)의 특징 축을 여러 헤드로 나눈다. 각 헤드는 전체 입력 토큰을 대상으로 관계를 계산하며 출력 투영(Output Projection)이 헤드 결과를 섞는다.
- **층 정규화(LayerNorm)**는 토큰별 특징을 정규화하고 학습 가능한 스케일과 이동량을 적용한다.
- **순방향 신경망(Feed-Forward Network)**은 토큰별로 특징을 변환한다. 두 선형 계층 사이의 GELU가 비선형성을 더한다.
- **잔차 연결(Residual Connection)**은 부분 계층의 출력에 입력을 더해 정보와 기울기가 흐를 경로를 제공한다.

## 3. 동작 원리 및 아키텍처

토큰·위치 임베딩 → 트랜스포머 블록 반복 → 최종 LayerNorm → 출력 투영 순서로 계산한다. 학습 페이지에서 다룬 사전 정규화(Pre-LayerNorm) 구조는 Attention과 Feed-Forward 각각의 앞에 정규화를 적용하고 각 결과를 해당 입력에 더한다.

시퀀스 길이가 T이고 헤드 수가 H일 때, 순진한 구현에서 점수 텐서의 모양은 (B, H, T, T)다. 쿼리와 키를 내적한 뒤 미래 위치를 마스킹하고 키 축에 소프트맥스(Softmax)를 적용한다. 추론에서는 마지막 입력 위치의 로짓에서 다음 토큰을 고르고 입력 끝에 붙이는 과정을 반복한다.

## 4. 실습 코드 및 실행 방법

**AI 보충 예제.** PyTorch가 설치된 Python 환경에서 아래 셀을 실행하면 헤드 분할과 점수 텐서의 모양을 확인할 수 있다.

```python
import torch

batch, tokens, heads, head_dim = 2, 5, 4, 8
q = torch.zeros(batch, tokens, heads * head_dim)
k = torch.zeros_like(q)

# 토큰별 특징을 헤드로 나누고 헤드 축을 토큰 축 앞으로 이동한다.
q = q.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
k = k.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
scores = (q @ k.transpose(-2, -1)) / head_dim**0.5

# 각 헤드에서 모든 쿼리와 키 위치의 조합마다 점수가 하나 생긴다.
assert scores.shape == (batch, heads, tokens, tokens)
```

## 5. 교육 중 질문과 답변

- **헤드는 무엇을 나누나?** 선형 투영을 거친 Q/K/V의 특징 축을 나눈다. 각 헤드는 전체 토큰을 본다.
- **어텐션 점수가 왜 토큰 × 토큰인가?** 쿼리 위치 한 개와 키 위치 한 개의 벡터 내적이 점수 하나를 만들기 때문이다.
- **선형 변환과 `view`의 차이는?** 선형 변환은 가중치로 특징값을 계산한다. `view`는 조건을 만족할 때 텐서의 원소를 공유하면서 모양을 바꾼다.

## 6. 모바일 성능 분석 업무 적용 방안

**AI 보충 제안(미검증).** 공개 모델에서 입력 길이를 늘리며 첫 토큰 지연 시간(Time to First Token)과 피크 메모리를 함께 측정한다. 점수 행렬을 실제로 만드는 구현에서는 그 크기가 입력 길이의 제곱에 비례한다. 커널이 점수 행렬을 구체화하는지와 텐서의 연속 배치 변환이 복사를 유발하는지는 프로파일링으로 확인한다.

## 7. 핵심 요약 및 복습 항목

- Q/K/V의 특징 분할과 두 번의 축 교환을 텐서 모양으로 설명한다.
- Pre-LayerNorm, Attention, Feed-Forward, 잔차 연결의 순서를 복습한다.
- 토큰 ID에서 로짓까지 모양을 추적하고, 마지막 위치의 로짓으로 다음 토큰을 고르는 과정을 확인한다.
