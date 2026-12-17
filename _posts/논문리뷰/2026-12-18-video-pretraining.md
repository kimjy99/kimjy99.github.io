---
title: "[논문리뷰] Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos"
last_modified_at: 2026-12-18
categories:
  - 논문리뷰
tags:
  - Reinforcement Learning
  - OpenAI
  - NeurIPS
excerpt: "VPT 논문 리뷰 (NeurIPS 2022)"
use_math: true
classes: wide
---

> NeurIPS 2022. [[Paper](https://arxiv.org/abs/2206.11795)] [[Page](https://openai.com/index/vpt/)] [[Github](https://github.com/openai/video-pre-training)]  
> Bowen Baker, Ilge Akkaya, Peter Zhokhov, Joost Huizinga, Jie Tang, Adrien Ecoffet, Brandon Houghton, Raul Sampedro, Jeff Clune  
> OpenAI | University of British Columbia  
> 23 Jun 2022  

## Introduction
본 논문에서는 인터넷 규모의 방대한 레이블이 없는 동영상 데이터셋을 활용하고, 간단한 semi-supervised imitation learning 방식을 적용함으로써, 대규모 범용 foundation model을 학습시키는 패러다임을 순차적 의사결정 도메인으로 확장하고자 하였다. 이 방법을 **Video PreTraining (VPT)**이라 부르며, 마인크래프트 환경에서 그 효과를 입증하였다.

기존의 semi-supervised imitation learning 방법들은 명시적인 action 레이블이 거의 없거나 전혀 없는 상태에서 학습하는 것을 목표로 한다. 그러나 이러한 방법들은 대개 학습 과정에서 policy가 환경을 탐색하는 능력에 의존하기 때문에, 탐색 병목 현상에 취약할 수 있다. 또한, 기존 연구들은 대부분 데이터가 비교적 적은 환경에서 실험되었다. 본 논문에서는 훨씬 더 방대한 데이터를 활용하므로, 훨씬 단순한 방법으로도 우수한 성능을 달성할 수 있다. 이는 텍스트와 같은 다른 데이터 모달리티의 사전 학습 과정에서 이미 입증된 경향이기도 하다.

구체적으로, 레이블이 없는 대규모 데이터셋이 주어졌을 때, 소량의 레이블이 있는 데이터를 활용하여 Inverse Dynamics Model (IDM)을 학습시킨다. 이 모델은 동영상 내 각 timestep에서 수행된 action을 예측한다. Behavioral Cloning (BC)은 과거의 observation만을 바탕으로 의도와 미래 행동의 분포를 추론해야 하므로, 학습에 많은 양의 데이터가 필요할 수 있다. 반면, IDM은 비인과적 방식, 즉 과거와 미래의 프레임을 모두 참조하여 action을 추론할 수 있기 때문에 훨씬 단순하다.

학습된 IDM을 통해 생성된 pseudo-label을 사용하여, 레이블이 없던 기존 데이터셋 내 행동 분포를 모방하도록 모델을 대규모로 학습시킨다. 이 과정에서는 모델이 직접 환경과 상호작용할 필요가 없으므로, 환경 내 탐색 병목 현상 문제도 발생하지 않는다. 이렇게 학습된 모델은 BC나 RL을 통해 downstream task에 맞춰 fine-tuning할 수 있다.

저자들은 마인크래프트를 실험 환경으로 선택했는데, 그 이유는 온라인상에 방대한 양의 동영상 데이터가 존재하고 매우 자유도가 높은 샌드박스 게임이기 때문이다. 본 논문에서는 인간이 사용하는 것과 동일한 마인크래프트의 기본 인터페이스를 그대로 사용하였다. 이를 통해 인간의 행동 분포를 가장 정확하게 모델링하고, 동영상 데이터와 실제 환경 간의 도메인 격차를 줄일 수 있으며, 데이터 수집을 용이하게 하고, 모델 맞춤형 인터페이스를 직접 설계할 필요를 없앨 수 있다.

이러한 선택에 따라, 모델은 초당 20프레임으로 작동하며, 마우스와 키보드를 사용하여 인간용 GUI와 상호작용해야 한다. 기본 인터페이스를 그대로 사용하는 방식은 환경 탐색의 난이도를 대폭 높인다. 이로 인해 RL을 처음부터 적용할 경우, 대부분의 단순한 작업조차 거의 수행하기 어렵게 된다. 본 논문에서는 마인크래프트에서의 결과만을 다루고 있지만, VPT 방법론은 범용적이며 다른 어떤 영역에도 적용될 수 있다.

## Method
<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig2.webp" | relative_url}}' width="90%"></center>

##### Inverse Dynamics Models (IDM)
우선 소량의 레이블이 있는 데이터를 수집하여 inverse dynamics model (IDM)인 $$p_\textrm{IDM} (a_t \vert o_{1:T})$$를 학습시킨다. IDM은 $T$개의 observation으로 구성된 궤적 $o_{1:T}$가 주어졌을 때, 특정 시점 $t$에서의 action $a_t$에 대한 negative log-likelihood를 최소화하는 것을 목표로 한다.

Imitation learning policy와 달리, IDM은 비인과적일 수 있다. 즉, 시점 $t$에서의 action $a_t$를 예측할 때 과거뿐만 아니라 미래의 사건까지 고려할 수 있다. 과거 프레임만을 바탕으로 인간의 의도 분포를 모델링하는 behavioral cloning (BC) 방식과 비교했을 때, 환경 역학을 역으로 학습하는 것이 더 쉽고 데이터 효율적이다. 이렇게 학습된 IDM은 온라인 동영상에 레이블을 다는 데 활용될 수 있으며, 이를 통해 BC와 같이 더 어려운 task를 수행하는 데 필요한 대량의 데이터를 확보할 수 있다.

##### 데이터 필터링
저자들은 웹에서 관련 키워드를 검색하여 대규모 마인크래프트 동영상 데이터셋을 수집했다. 온라인 동영상은 종종 플레이어의 얼굴 영상, 채널 로고, 워터마크 등과 같은 오버레이된 요소가 포함되거나, 컴퓨터가 아닌 다른 플랫폼에서 다른 게임 플레이 방식으로 수집되거나, 생존 모드가 아닌 다른 게임 모드의 동영상인 경우가 있다.

시각적 요소가 없고 생존 모드에서 가져온 데이터를 깨끗한 데이터라고 부르고, 그 외의 모든 데이터를 깨끗하지 않은 데이터라고 부른다. 충분한 데이터, 충분히 큰 모델, 그리고 충분한 학습 컴퓨팅 자원이 있다면, 깨끗한 동영상과 깨끗하지 않은 동영상 모두로 학습된 BC 모델은 깨끗한 마인크래프트 환경에서도 좋은 성능을 보일 가능성이 높다. 그러나 단순화와 학습 컴퓨팅 효율성을 위해, 저자들은 동영상의 깨끗하지 않은 세그먼트를 필터링하여 제거하여 약 7만 시간 분량의 `web_clean` 데이터셋을 만들었다.

##### VPT Foundation Model
표준 behavioral cloning을 사용하여 foundation model을 학습시킨다. 즉, 깨끗한 데이터에서 IDM이 예측한 action의 negative log-likelihood를 최소화한다. 길이 $T$의 특정 궤적에 대해 다음 식을 최소화한다.

$$
\begin{equation}
\min_\theta \sum_{t \in [1 \ldots T]} -\log \pi_\theta (a_t \vert o_1, \ldots, o_t), \quad \textrm{where} \; a_t \sim p_\textrm{IDM}(a_t \vert o_1, \ldots, o_t, \ldots, o_T)
\end{equation}
$$

이 모델은 유의미한 zero-shot 동작을 보이며, imitation learning과 RL을 모두 활용한 fine-tuning을 통해 훨씬 더 복잡한 기술을 수행할 수 있다.

## Experiments
### 1. Performance of the Inverse Dynamics Model
다음은 IDM 학습 데이터 양에 따른 키 입력 정확도와 마우스 이동 $R^2$이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig3a.webp" | relative_url}}' width="55%"></center>
<br>
다음은 같은 데이터로 학습했을 때 IDM과 BC의 데이터 효율을 비교한 결과이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig3b.webp" | relative_url}}' width="53%"></center>

### 2. VPT Foundation Model Training and Zero-Shot Performance
다음은 VPT foundation model의 loss curve이다. (Contractor Data는 GT 레이블이 있지만 foundation model 학습에 쓰지 않은 데이터셋)

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig4a.webp" | relative_url}}' width="55%"></center>
<br>
다음은 학습이 진행됨에 따라 60분 에피소드 하나에서 얻거나 만든 아이템의 평균 개수이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig4b.webp" | relative_url}}' width="57%"></center>

### 3. Fine-Tuning with Behavioral Cloning
저자들은 BC fine-tuning을 위해 `earlygame_keyword` 데이터셋과 `contractor_house` 데이터셋을 구축하였다. `earlygame_keyword`는 `web_clean`에서 게임 초반 부분만 골라낸 약 3천 시간 분량의 데이터셋이고, `contractor_house`는 사람이 직접 플레이한 약 420시간의 집 짓기 데이터셋이다.

다음은 BC fine-tuning에 대한 결과이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig5a.webp" | relative_url}}' width="55%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig5b.webp" | relative_url}}' width="55%"></center>

### 4. Fine-Tuning with Reinforcement Learning
다음은 랜덤 초기화한 모델, VPT foundation model, `earlygame_keyword`로 BC fine-tuning한 모델을 각각 RL로 fine-tuning한 결과이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig7.webp" | relative_url}}' width="100%"></center>

### 5. Data Scaling Properties of the Foundation Model
다음은 foundation model 학습 데이터 양에 따른 foundation model의 zero-shot 성능을 비교한 결과이다. (점선 왼쪽은 GT 레이블이 있는 Contractor Data, 오른쪽은 IDM으로 pseudo-label을 붙인 웹 데이터)

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig8a.webp" | relative_url}}' width="55%"></center>
<br>
다음은 학습 데이터 양이 다른 각 foundation model을 `contractor_house`로 BC fine-tuning한 결과이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig8b.webp" | relative_url}}' width="55%"></center>

### 6. Effect of Inverse Dynamics Model Quality on Behavioral Cloning
다음은 학습 데이터 양이 다른 각 IDM의 레이블을 쓰는 `earlygame_keyword`로 BC fine-tuning한 모델의 zero-shot 성능을 비교한 결과이다.

<center><img src='{{"/assets/img/video-pretraining/video-pretraining-fig9.webp" | relative_url}}' width="55%"></center>