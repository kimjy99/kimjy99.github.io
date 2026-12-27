---
title: "[논문리뷰] Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"
last_modified_at: 2026-12-28
categories:
  - 논문리뷰
tags:
  - NLP
  - LLM
  - NeurIPS
excerpt: "Gated Attention 논문 리뷰 (NeurIPS 2025 Best Paper)"
use_math: true
classes: wide
---

> NeurIPS 2025 (Best Paper). [[Paper](https://arxiv.org/abs/2505.06708)] [[Github](https://github.com/qiuzh20/gated_attention)]  
> Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, Junyang Lin  
> Qwen Team, Alibaba Group | University of Edinburgh | Stanford University | MIT | Tsinghua University  
> 10 May 2025  

## Introduction
Gating 메커니즘은 LSTM과 같은 초기 모델부터 최근의 state space model, linear attention, 그리고 softmax attention에 이르기까지 널리 활용되어 왔다. 그러나 기존 연구에서는 gating의 구체적인 효과를 체계적으로 분석한 사례가 드물다.

본 논문에서는 gating이 적용된 softmax attention 변형 모델들을 체계적으로 조사하기 위해 포괄적인 실험을 수행했다. 구체적으로, 3.5조 개의 토큰으로 구성된 데이터셋을 사용하여 학습된 15B MoE 모델과 1.7B dense 모델의 30가지 변형에 대한 종합적인 비교 분석을 진행했다.

실험 결과, Scaled Dot-Product Attention (SDPA) 이후에 head별 sigmoid gate를 적용하는 간단한 수정만으로도 성능이 일관되게 향상되었다. 이러한 수정은 학습 안정성을 높이고, 더 높은 learning rate를 허용하며, scalability를 개선하는 효과도 보여주었다.

다양한 gating 위치와 계산 변형을 비교함으로써, 저자들은 이러한 효과가 두 가지 핵심 요인에 기인한다는 것을 밝혀냈다.

1. Softmax attention의 low-rank 매핑에 비선형성을 도입
2. Query에 기반한 sparse한 gating 점수를 적용하여 SDPA 출력을 조절

특히, 이러한 sparse gating 메커니즘은 attention sink를 완화하고 긴 컨텍스트에 대한 extrapolation 성능을 향상시킨다.

## Method
변조할 입력을 $Y$, gating 점수를 계산하는 데 사용되는 또 다른 입력을 $X$, gate의 학습 가능한 파라미터를 $W_\theta$, activation function을 $\sigma$라고 하면, gating이 적용된 출력 $Y^\prime$은 다음과 같이 계산된다.

$$
\begin{equation}
Y^\prime = g(Y, X, W_\theta, \sigma) = Y \odot \sigma (X W_\theta)
\end{equation}
$$

Gating 점수인 $\sigma (X W_\theta)$는 일종의 동적 필터 역할을 하며, $Y$의 feature를 선택적으로 보존하거나 제거함으로써 $Y$로부터의 정보 흐름을 제어한다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-fig1.webp" | relative_url}}' width="80%"></center>
<br>
본 논문에서는 attention layer 내 gating 메커니즘의 여러 변형을 포괄적으로 조사하였다. 구체적으로 다음 5가지 핵심 측면에 초점을 맞추었다.

1. **Gating을 적용하는 위치**
   - Q, K, V projection 이후 ($G_2$, $G_3$, $G_4$)
   - SDPA 출력 이후 ($G_1$)
   - 최종적으로 결합된 multi-head attention 출력 이후 ($G_5$)
2. **Gating 점수에 대한 세분성**
   - Headwise: 하나의 스칼라 gating 점수가 attention head의 전체 출력을 조절
   - Elementwise: Gating 점수가 입력 $Y$와 동일한 차원을 가진 벡터로 구성
3. **Head별 개별 적용 또는 공유**
   - Head-Specific: 각 attention head가 고유한 gating 점수를 가짐
   - Head-Shared: 모든 head가 $W_\theta$와 gating 점수를 공유
4. **곱셈 방식 또는 덧셈 방식**
   - Multiplicative: $$Y^\prime = Y \cdot \sigma (X W_\theta)$$
   - Additive: $$Y^\prime = Y + \sigma (X W_\theta)$$
5. **Activation Function**
   - SiLU와 sigmoid를 고려
   - Additive gating에는 출력 범위가 제한되지 않는 SiLU만을 사용

또한, gating이 효과적인 이유를 더 깊이 분석하기 위해, identity mapping이나 RMSNorm을 적용하는 경우도 함께 고려하였다.

## Experiments
### 1. Main Results
다음은 4천억 토큰으로 학습된 15A2B MoE 모델에 대한 성능 비교 결과이다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table1.webp" | relative_url}}' width="100%"></center>

1. SDPA와 value 출력에 gating을 하는 것이 효과적이다.
2. 서로 다른 attention head에 각기 다른 gating 점수를 적용하는 것이 중요하다.
3. Multiplicative gating이 additive gating보다 더 좋다.
4. Sigmoid가 SiLU보다 더 좋다.

다음은 다양한 learning rate, batch size, 모델 구성에 따른 성능 비교 결과이다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table2.webp" | relative_url}}' width="100%"></center>

1. Gating은 다양한 세팅에서 효과적이다.
2. Gating은 안정성을 향상시키고 scaling을 용이하게 한다.

### 2. Analysis
##### 비선형성은 attention 내 low-rank 매핑의 표현력을 향상시킨다.
Multi-head attention에서, $k$번째 head에 대응하는 $i$번째 토큰의 output은 다음과 같이 표현된다.

$$
\begin{equation}
o_i^k = (\sum_{j=0}^i S_{ij}^k \cdot X_j W_V^k) W_O^k = \sum_{j=0}^i S_{ij}^k \cdot X_j (W_V^k W_O^k) \\
\end{equation}
$$

($W_V^k \in \mathbb{R}^{d_\textrm{model} \times d_k}$와 $W_O^k \in \mathbb{R}^{d_k \times d_\textrm{model}}$는 $k$번째 head에 대응하는 value layer와 output layer의 파라미터, $S_{ij}^k$는 $k$번째 head에서 $i$번째 토큰이 $j$번째 토큰을 참조할 때의 attention 점수, $X_j$는 토큰 $j$에 대한 attention 입력값)

$d_k < d_\textrm{model}$인 경우 $W_V^k W_O^k$를 하나의 low-rank linear mapping으로 통합하여 모든 $X_j$에 적용할 수 있다. [Grouped-query attention (GQA)](https://kimjy99.github.io/논문리뷰/gqa)를 사용하는 경우, 동일한 그룹 내의 head들끼리 $W_V$를 공유하게 되어 모델의 표현력을 더욱 감소시킨다. 두 linear mapping 사이에 비선형성을 추가하면 그 표현력을 향상시켜 low-rank 문제를 완화할 수 있다.

$$
\begin{aligned}
o_i^k &= \left( \sum_{j=0}^i S_{ij}^k \cdot \textrm{Non-Linearity-Map} (X_j W_V^k) \right) W_O^k \\
o_i^k &= \textrm{Non-Linearity-Map} \left( \sum_{j=0}^i S_{ij}^k \cdot X_j W_V^k \right) W_O^k
\end{aligned}
$$

다음은 다양한 비선형성 도입에 대한 성능 비교 결과이다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table3.webp" | relative_url}}' width="86%"></center>
<br>
효과적인 gating을 통해 나타나는 성능 향상은 $W_V$와 $W_O$ 사이에 비선형성이 도입된 결과일 가능성이 높다.

##### Gating은 input-dependent sparsity를 도입한다.
저자들은 SDPA 출력과 value 위치, 즉 $G_1$과 $G_2$ 위치에 gating이 적용된 모델들의 gating 점수를 분석하였다. 모든 layer에 대한 평균 gating 점수와 점수 분포는 아래와 같다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table4a.webp" | relative_url}}' width="91%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/gated-attention/gated-attention-fig3.webp" | relative_url}}' width="100%"></center>
<br>
주요 관찰 결과는 다음과 같다.

**(1) 유효 gating 점수는 sparse하다.** SDPA 출력 gating은 가장 낮은 평균 gating 점수를 보인다. 또한, SDPA 출력 gating 점수 분포는 0 근처에 크게 집중되어 있어 상당한 sparsity를 나타내며, 이는 해당 방식의 우수한 성능과도 일치한다.

**(2) Attention head별 sparsity가 중요하다.** Head 간에 동일한 gating 점수를 공유하도록 강제하면 전체적인 gating 점수가 상승하고 성능 향상 폭은 감소한다. 이는 개별 attention head가 입력 데이터의 서로 다른 측면을 포착하기 때문이다.

**(3) Query 의존성이 중요하다.** Value gating $G_2$의 점수는 SDPA 출력 gating $G_1$의 점수보다 높게 나타나지만, 성능은 더 낮다. 이는 gating 점수의 sparsity가 key와 value에 의해 결정될 때보다 query에 의존적일 때 더 효과적임을 시사한다. SDPA 출력 gating 점수는 현재 query에 대응하는 hidden state로부터 도출되며, 이는 gating 점수의 sparsity가 해당 query와 관련 없는 컨텍스트 정보를 걸러낼 수 있음을 의미한다.

Query 의존성의 중요성을 추가로 검증하기 위해, 저자들은 학습 가능한 파라미터($q \times d_k$)를 0으로 초기화하고 sigmoid 함수를 적용한 뒤 이를 SDPA 출력에 곱하는 input-independent gating 방식을 도입했다. 표에서 볼 수 있듯이, input-independent gating은 비선형성이 도입된 덕분에 baseline보다 향상된 성능을 보인다. 또한 높은 gating 점수는 sparsity가 입력값에 의존해야 한다는 점을 뒷받침한다.

**(4) 덜 sparse한 gating일수록 성능은 더 나빠진다.** Gating 점수의 sparsity가 갖는 중요성을 추가로 검증하기 위해, 저자들은 gating 공식에서 sparsity를 줄여서 테스트해 보았다. 구체적으로, sigmoid 함수를 수정된 Non-Sparse (NS) 버전으로 대체하였다.

$$
\begin{equation}
\textrm{NS-sigmoid} (x) = 0.5 + 0.5 \cdot \textrm{sigmoid} (x)
\end{equation}
$$

이는 gating 점수를 $[0.5, 1.0]$ 내로 제한한다. 이를 통해 비선형성을 도입하는 동시에 gating 점수의 sparsity를 제거할 수 있다. 표에서 볼 수 있듯이, NS-sigmoid gating을 사용했을 때의 성능 향상 폭은 sigmoid gating을 사용했을 때보다 작다.

##### SDPA 출력 gating은 attention sink를 감소시킨다.
Gating이 입력값에 따라 SDPA 출력에 sparsity를 도입한다는 점에 착안하여, 저자들은 이 메커니즘이 현재 query 토큰과 무관한 컨텍스트를 걸러냄으로써 attention sink 현상을 완화할 수 있을 것이라는 가설을 세웠다. 이를 검증하기 위해, 저자들은 첫 번째 토큰에 할당된 attention 점수의 비율인 F-Attn과, 각 layer별 최대 hidden state activation 값의 평균인 M-Act를 계산하였다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table4.webp" | relative_url}}' width="100%"></center>
<br>
다음과 같은 점을 관찰할 수 있다.

1. SDPA 출력에서 ($G_1$) head-wise, element-wise query-dependent sigmoid gating을 적용하면 F-Attn이 크게 감소하고 M-Act가 줄어든다.
2. Head 간에 공유 gating 점수를 적용하거나 value projection 후에만 gating을 적용하면 ($G_2$) M-Act는 감소하지만 F-Attn은 감소하지 않는다. 이는 head별 gating의 중요성을 강조하며 큰 activation이 attention sink의 필수 조건이 아님을 시사한다.
3. Gating의 입력 의존성을 줄이거나 sparsity를 줄이면 M-Act와 F-Attn이 모두 증가한다.

종합적으로 이러한 관찰 결과는 SDPA 출력에 대한 입력 의존적인 head별 gating이 상당한 sparsity를 도입하여 attention sink를 완화한다는 것을 시사한다. 또한 SDPA 출력의 sparsity는 모델 내의 큰 activation 값을 감소시키며, sparsity가 증가할수록 activation 값이 작아진다. 이는 gating을 통한 학습 안정성 향상을 설명할 수 있다. 큰 activation 값을 줄임으로써 모델은 BF16 학습 중 numerical error에 덜 민감해진다.

##### SDPA 출력 gating은 컨텍스트 길이 확장을 용이하게 한다.
저자들은 attention sink가 나타나지 않는 패턴을 바탕으로, 긴 컨텍스트 환경에서 SDPA gating이 미치는 영향을 평가하였다. 구체적으로, 3.5T 토큰으로 학습된 모델들의 컨텍스트 길이를 확장하였다. [RoPE](https://kimjy99.github.io/논문리뷰/roformer) base 값을 10k에서 1M으로 늘리고, 시퀀스 길이가 32k인 데이터를 사용하여 800억 토큰만큼 추가 학습을 진행하였다. 이를 통해 컨텍스트 길이가 32k인 모델을 얻었다. 이후 [YaRN](https://arxiv.org/abs/2309.00071)을 사용하여 컨텍스트 길이를 128k까지 확장하였다.

<center><img src='{{"/assets/img/gated-attention/gated-attention-table5.webp" | relative_url}}' width="68%"></center>
<br>
관찰된 내용은 다음과 같다.

1. 32k 설정에서, gating이 적용된 모델들은 baseline 모델보다 약간 더 나은 성능을 보인다. 이는 학습된 컨텍스트 길이 범위 내에서는 attention sink 현상이 모델의 긴 컨텍스트 성능에 악영향을 미치지 않을 수 있음을 시사한다.
2. YaRN을 사용하여 컨텍스트 길이를 128k로 확장했을 때, baseline 모델과 gating 적용 모델 모두 기존 32k 범위 내에서 성능 저하를 보인다. 다만, gating이 적용된 모델의 경우 이러한 성능 저하가 상대적으로 덜 두드러진다.
3. 64k 및 128k 컨텍스트 길이에서, gating이 적용된 모델은 baseline 모델보다 훨씬 뛰어난 성능을 보인다. 즉, gating을 추가하는 것이 모델이 컨텍스트 길이 확장에 적응하는 데 도움을 준다.

한 가지 가능한 설명은, baseline 모델은 attention 점수 분포를 조정하기 위해 attention sink에 의존한다는 점이다. YaRN과 같은 기법을 적용하여 RoPE base를 수정할 경우, attention sink 패턴은 별도의 추가 학습 없이 새로운 환경에 적응하기 어려울 수 있으며, 이로 인해 눈에 띄는 성능 저하가 발생할 수 있다. 반면, gating이 적용된 모델은 정보 흐름을 제어하기 위해 주로 입력값에 의존하는 gating 점수를 활용하므로, 이러한 변화에 더 robust하게 대응할 수 있다.