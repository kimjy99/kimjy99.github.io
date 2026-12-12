---
title: "[논문리뷰] Better & Faster Large Language Models via Multi-token Prediction"
last_modified_at: 2026-12-12
categories:
  - 논문리뷰
tags:
  - NLP
  - LLM
  - ICML
  - Meta
excerpt: "MTP 논문 리뷰 (ICML 2024)"
use_math: true
classes: wide
---

> ICML 2024. [[Paper](https://arxiv.org/abs/2404.19737)] [[Hugging Face](https://huggingface.co/facebook/multi-token-prediction)]  
> Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve  
> FAIR at Meta  
> 30 Apr 2024  

<center><img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig1.webp" | relative_url}}' width="100%"></center>

## Introduction
Next-token prediction을 활용한 teacher forcing 방식은 로컬한 패턴에만 매몰되어, 더 복잡하고 어려운 판단 과정은 간과하게 된다. 결과적으로, 오늘날 최고 수준의 next-token prediction 모델이 인간 어린이와 동일한 수준의 유창성에 도달하기 위해서는 인간보다 수십 배, 혹은 그 이상으로 훨씬 더 많은 데이터가 필요하다.

본 논문에서는 LLM이 한 번에 여러 토큰을 예측하도록 학습하는 것이 해당 모델들의 샘플 효율성을 향상시키는 방향으로 작용할 것이라고 주장한다. Multi-token prediction은 LLM이 학습 corpus 내 각 위치에서 향후 $n$개의 토큰을 한꺼번에, 그리고 병렬적으로 예측하도록 유도한다. Multi-token prediction은 비용이 들지 않으면서도 구현이 간단하며, 더 강력하고 빠른 transformer 모델을 학습시키기 위한 효과적인 개선 방안이다.

## Method
표준 언어 모델링은 next-token prediction task를 수행함으로써 대규모 텍스트 corpus $x_1, \ldots, x_T$에 대해 학습한다. 구체적으로, cross-entropy loss를 최소화시키며, 과거 토큰 히스토리 $$x_{t:1} = (x_t, \ldots, x_1)$$이 주어졌을 때 다음 토큰인 $x_{t+1}$이 나타날 확률을 최대화하도록 설계되었다.

$$
\begin{equation}
L_1 = - \sum_t \log P_\theta (x_{t+1} \mid x_{t:1})
\end{equation}
$$

($$P_\theta$$는 학습 중인 LLM)

본 논문에서는 학습 corpus의 각 위치에서 모델이 $n$개의 미래 토큰을 한꺼번에 예측하도록 하는 multi-token prediction을 구현함으로써, $L_1$을 일반화한다.

$$
\begin{equation}
L_n = - \sum_t \log P_\theta (x_{t+n:t+1} \mid x_{t:1})
\end{equation}
$$

문제를 다루기 쉽게 만들기 위해, LLM $$P_\theta$$가 공유된 몸통을 사용하여 관측된 컨텍스트 $x_{t:1}$에 대한 latent 표현 $z_{t:1}$을 생성하고, 이를 $n$개의 독립적인 head에 입력하여 $n$개의 미래 토큰 각각을 병렬로 예측한다고 가정하였다. 이는 multi-token prediction cross-entropy loss를 다음과 같이 분해할 수 있게 한다.

$$
\begin{aligned}
L_n &= - \sum_t \log P_\theta (x_{t+n:t+1} \mid z_{t:1}) \cdot P_\theta (z_{t:1} \mid x_{t:1}) \\
&= - \sum_t \sum_{i=1}^n \log P_\theta (x_{t+i} \mid z_{t:1}) \cdot P_\theta (z_{t:1} \mid x_{t:1})
\end{aligned}
$$

실제로 아키텍처는 관측된 컨텍스트 $x_{t:1}$로부터 hidden representation $z_{t:1}$을 생성하는 공유 transformer 몸통 $f_s$, transformer layer $f_{h_i}$ 형태로 구현된 $n$개의 독립적인 출력 head, 그리고 공유 unembedding 행렬 $f_u$로 구성된다. 따라서 $n$개의 미래 토큰을 예측하기 위해 다음과 같이 계산을 수행한다.

$$
\begin{equation}
P_\theta (x_{t+i} \mid x_{t:1}) = \textrm{softmax} (f_u (f_{h_i} (f_s (x_{t:1})))), \quad \textrm{for} \; i = 1, \ldots, n
\end{equation}
$$

##### 메모리 효율적인 구현
Multi-token predictor를 학습시킬 때 겪는 큰 어려움 중 하나는 GPU 메모리 사용량을 줄이는 것이다. 현재의 LLM을 살펴보면, vocabulary 크기 $V$가 latent 표현의 차원 $d$보다 훨씬 크다. 따라서 logit 벡터가 GPU 메모리 사용량의 병목 현상을 일으키는 주된 요인이 된다. 모든 logit과 그 gradient를 메모리에 전부 올리는 단순한 방식의 구현은, 허용 가능한 batch 크기와 전반적인 GPU 메모리 활용도를 크게 제한한다.

<center><img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig2.webp" | relative_url}}' width="52%"></center>
<br>
이러한 문제를 해결하기 위해, 본 논문에서는 forward pass와 backward pass 연산 과정을 세심하게 조정하는 방식을 제안하였다. 구체적으로, 공유 몸통 $f_s$를 통과하는 forward pass 이후, 각 독립적인 출력 head $f_{h_i}$에 대한 forward pass와 backward pass를 순차적으로 수행하며 몸통에 gradient를 누적한다. 이때 출력 head $f_{h_i}$에 대한 logit과 gradient가 생성되지만, 다음 출력 head $f_{h_{i+1}}$로 넘어가기 전에 이들은 메모리에서 해제된다. 결과적으로 $$\partial L_n / \partial f_s$$만 저장하면 된다. 이를 통해, 성능 저하 없이 GPU 메모리 사용량의 최대치를 $O(nV + d)$에서 $O(V + d)$로 줄였다.

##### Inference
Inference 시의 가장 기본적인 사용법은 next-token prediction head $$P_\theta (x_{t+1} \mid x_{t:1})$$를 사용하여 autoregressive하게 일반적인 next-token prediction을 수행하는 것이며, 나머지 예측은 모두 무시된다. 그러나 추가 출력 head를 활용한 self-speculative decoding 방법을 통해 next-token prediction head에서 디코딩 속도를 향상시킬 수 있다.

## Experiments
### 1. Results on real data
다음은 모델 크기에 따른 $n$-token prediction 모델의 성능을 비교한 결과이다.

<center><img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig3.webp" | relative_url}}' width="45%"></center>
<br>
다음은 학습 데이터 크기와 vocabulary에 따른 모델의 성능을 비교한 결과이다. 효율적인 byte level 학습이 가능함을 알 수 있다.

<center><img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-table1.webp" | relative_url}}' width="84%"></center>
<br>
다음은 $n$-token prediction으로 학습시킨 모델을 $n^\prime$-token prediction으로 fine-tuning한 결과이다. (CodeContests)

<center><img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig4.webp" | relative_url}}' width="38%"></center>
<br>
다음은 (왼쪽) 객관식과 (오른쪽) 텍스트 요약에 대한 성능을 비교한 결과이다.

<div style="display: flex; align-items: start; justify-content: center">
  <img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig5.webp" | relative_url}}' width="38%">
  <div style="flex-grow: 0; width: 5%;"></div>
  <img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig6.webp" | relative_url}}' width="38%">
</div>

### 2. Ablations on synthetic data
다음은 (왼쪽) 귀납적 추론과 (오른쪽) 수학 연산에 대한 성능을 비교한 결과이다.

<div style="display: flex; align-items: start; justify-content: center">
  <img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig7.webp" | relative_url}}' width="38%">
  <div style="flex-grow: 0; width: 5%;"></div>
  <img src='{{"/assets/img/multi-token-prediction/multi-token-prediction-fig8.webp" | relative_url}}' width="38%">
</div>