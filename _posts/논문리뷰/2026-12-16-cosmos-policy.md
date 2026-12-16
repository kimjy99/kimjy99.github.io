---
title: "[논문리뷰] Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning"
last_modified_at: 2026-12-16
categories:
  - 논문리뷰
tags:
  - Diffusion
  - Reinforcement Learning
  - World Model
  - ICLR
  - NVIDIA
excerpt: "Cosmos Policy 논문 리뷰 (ICLR 2026)"
use_math: true
classes: wide
---

> ICLR 2026. [[Paper](https://arxiv.org/abs/2601.16163)] [[Page](https://research.nvidia.com/labs/cosmos-lab/cosmos-policy/)] [[Github](https://github.com/nvlabs/cosmos-policy)]  
> Moo Jin Kim, Yihuai Gao, Tsung-Yi Lin, Yen-Chen Lin, Yunhao Ge, Grace Lam, Percy Liang, Shuran Song, Ming-Yu Liu, Chelsea Finn, Jinwei Gu  
> NVIDIA | Stanford University  
> 22 Jan 2026  

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig1.webp" | relative_url}}' width="100%"></center>

## Introduction
본 논문에서는 로봇 제어를 위해 동영상 모델을 효과적으로 활용하는 방법과, policy rollout 데이터를 통합하여 world model을 개선하고 보다 효과적으로 planning하는 방법을 탐구하였다.

기존 연구들은 로봇 action 데이터와 action이 없는 인터넷 동영상 데이터를 모두 활용하여 일반화 가능한 policy를 학습시키고 적은 양의 데모 데이터로 새로운 task를 수행하는 등 로봇 조작에 동영상 모델을 적용하는 데 상당한 진전을 이루었다. 그러나 이러한 연구들은 여러 단계의 학습 과정(ex. 동영상 fine-tuning 후 action 모듈 학습)을 필요로 하고, 별도의 action diffuser나 inverse dynamics 모델과 같은 새로운 아키텍처 구성 요소를 도입한다. 통합 video-action 모델을 학습시키는 경우 사전 학습된 동영상 모델을 활용하지 못하는 데 한계가 있다.

본 논문에서는 이러한 한계를 극복하기 위해 **Cosmos Policy**를 제안하였다. Cosmos Policy는 사전 학습된 동영상 모델을 기반으로, 로봇 데모 데이터를 활용한 단일 단계의 post-training을 거쳐 구축된 효과적인 로봇 policy이다. 별도의 action 모듈이나 알고리즘을 정교하게 설계해야 했던 기존 연구들과 달리, Cosmos Policy는 모델 구조를 전혀 수정하지 않으며, 대신 사전 학습된 모델의 핵심 학습 메커니즘을 활용하여 action 분포를 포착하였다.

동영상 모델은 복잡하고 고차원적인 멀티모달 분포를 모델링하는 데 탁월하며, 수백 개의 프레임으로 구성된 시간적으로 일관된 동영상을 생성할 수 있다. 저자들은 이러한 동영상 모델의 학습 알고리즘이 action을 다른 모달리티와 함께 표현하는 데 매우 적합할 것이라고 가정했다. 이러한 논리에 따라, 저자들은 동영상 모델을 직접 fine-tuning하여 로봇의 action, 미래 state 이미지, 그리고 미래 state value를 동시에 생성하도록 했다. 이때 이 모든 요소는 모델의 latent diffusion 시퀀스 내에서 latent 프레임 형태로 인코딩된다.

미래 state와 value에 대한 예측을 바탕으로, Cosmos Policy는 best-of-N sampling 방식을 통해 planning한다. 구체적으로는 여러 후보 action들을 생성하고, 그에 따른 미래 state를 상상한 뒤, 예측된 value를 기준으로 state들의 순위를 매겨 가장 높은 value를 지닌 action을 실행하는 방식이다. 이러한 탐색 과정을 통해 성공 가능성이 더 높은 task 궤적을 생성할 수 있다.

## Method
### 1. Latent Frame Injection: Incorporating New Modalities
기존 [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2) 모델은 이미지와 텍스트 설명을 입력으로 받아 단일 카메라 시점에 대한 짧은 동영상을 생성한다. 이 모델은 로봇 proprioception (ex. joint 각도, end-effector 포즈, gripper 상태)을 입력으로 받거나, 로봇의 action 또는 state value를 출력으로 생성하거나, 여러 카메라 시점을 처리하는 기능을 지원하지 않는다. 그런데 이러한 요소들은 모두 로봇 조작 policy를 구현하는 데 있어 바람직하거나 필수적인 것들이다.

새로운 모델 구성 요소를 설계하거나 아키텍처를 수정하는 대신, 본 논문에서는 추가적인 모달리티를 새로운 latent 프레임으로 인코딩하여 동영상 모델의 latent diffusion 시퀀스에 직접 주입하는 방식을 제안하였다. 동영상 내 이미지들에 대응하는 $(1 + T^\prime) \times H^\prime \times W^\prime \times 16$ 크기의 latent 프레임 시퀀스가 주어지면, 기존 이미지 latent 프레임들 사이에 새로운 모달리티와 추가 카메라 시점의 이미지들을 새로운 latent 프레임 형태로 삽입하여 결합한다. 카메라 시점의 경우, 단순히 이미지 시퀀스 수준에서 추가 카메라 이미지를 삽입하기만 하면 된다. 이후 모델은 이러한 추가 시점들을 처리할 수 있도록 fine-tuning된다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig2.webp" | relative_url}}' width="100%"></center>
<br>
예를 들어, 고정된 3인칭 카메라 2대와 손목 카메라 1대를 갖춘 로봇 플랫폼의 경우, latent 시퀀스는 11개의 latent 프레임으로 구성된다. 

1. Placeholder
2. 로봇 proprioception (새 모달리티)
3. 손목 카메라 이미지 (새 카메라 시점)
4. 첫 번째 3인칭 카메라 이미지
5. 두 번째 3인칭 카메라 이미지 (새 카메라 시점)
6. Action chunk (새 모달리티)
7. 미래의 로봇 proprioception (새 모달리티)
8. 미래의 손목 카메라 이미지 (새 카메라 시점)
9. 미래의 첫 번째 3인칭 카메라 이미지
10. 미래의 두 번째 3인칭 카메라 이미지 (새 카메라 시점)
11. 미래 state value (새 모달리티)

새로운 모달리티를 latent 프레임으로 인코딩하기 위해, 각 $H^\prime \times W^\prime \times C^\prime$ 크기의 latent 볼륨을 로봇 proprioception, action chunk, 또는 state value의 정규화된 복사본으로 채운다 (단순히 $[-1, 1]$로 rescaling).

시퀀스 내 이러한 모달리티 배열은 $(s, a, s^\prime, V(s^\prime))$ 형태를 나타내며, 이를 통해 왼쪽에서 오른쪽으로 action, 미래 state, 그리고 미래 state value를 autoregressive하게 디코딩할 수 있다. 여기서 $s$와 $s^\prime$는 각각 시점 $t$와 $t+K$에서의 observation들로만 구성되며, $K$는 action chunk의 크기이다. 즉, 입력 히스토리를 사용하거나 이후 여러 시점에 걸친 미래 프레임을 예측하지는 않는다. 

Latent 주입 방식은 유연성이 뛰어나 다양한 로봇 설정에 맞게 조정할 수 있다. 예를 들어, 3인칭 카메라가 1대뿐인 로봇의 경우, 추가 카메라 시점에 해당하는 latent 프레임을 제거하기만 하면 되며, 이 경우 3, 5, 8, 10번째 latent 프레임이 제거되어 총 7개의 latent 프레임만 남게 된다.

### 2. Joint Training of Policy, World Model, and Value Function
##### 공동 학습 objective 구현
이제 로봇 policy 학습과 호환되는 추가 모달리티 및 카메라 시점을 통합한 latent diffusion 체계를 갖추었으므로, 로봇 데이터를 사용하여 동영상 모델을 policy로 변환할 수 있다.

각 학습 단계마다 $(s, a, s^\prime, V(s^\prime))$ 튜플로 구성된 batch를 샘플링한다. Batch의 50%는 데모 데이터셋에서 샘플링하여 policy $p(a, s^\prime, V(s^\prime) \vert s)$를 학습시키는 데 사용하며, 나머지 50%는 rollout 데이터셋에서 샘플링하여 두 부분으로 나눈다. 한 부분은 world model $p(s^\prime, V(s^\prime) \vert s, a)$를 학습시키는 데 사용하고, 다른 한 부분은 value function $p(V(s^\prime) \vert s, a, s^\prime)$를 학습시키는 데 사용한다.

Latent diffusion 시퀀스 중 어떤 부분을 조건으로 사용하고 어떤 부분을 생성 타겟으로 사용할지 결정하는 컨디셔닝 체계에 따라, 이 세 가지 함수 중 무엇을 학습할지가 정해진다. 초기 단계에서 rollout 데이터셋은 데모 데이터셋을 포함하는 상위 집합이며, 실패한 데모 사례가 있다면 이 또한 포함한다. 여기서 실패한 데모란 환경에서 재실행했을 때 task를 성공적으로 완료하지 못한 사례를 의미한다.

Policy와 world model 학습에는 보조 타겟들이 포함된다. 즉, policy는 단순히 $p(a \vert s)$를 모델링하는 것이 아니라 $p(a, s^\prime, V(s^\prime) \vert s)$를 모델링하도록 학습되며, world model은 단순히 $p(s^\prime \vert s, a)$를 학습하는 것이 아니라 $p(s^\prime, V(s^\prime) \vert s, a)$를 학습한다. 이러한 보조 supervision은 policy 성능을 향상시킨다.

또한, 초기 Cosmos Policy 학습 과정에서 $V(s^\prime)$에 대한 예측은 전체 latent prefix, 즉 $(s, a, s^\prime)$ 전체를 조건으로 하여 이루어진다. 그러나 이후 policy rollout 데이터를 사용하여 이 체크포인트를 fine-tuning함으로써 미래 state와 value를 더 정확하게 예측하는 모델을 만들 때, 입력 마스킹을 통해 value 생성의 조건을 $(s, a, s^\prime)$의 부분 집합으로 설정할 수 있다. 입력 마스크를 어떻게 선택하느냐에 따라 value function이 state value $V(s^\prime)$을 나타낼지, 아니면 state-action value $Q(s, a)$를 나타낼지가 결정된다.

##### 병렬 디코딩과 autoregressive 디코딩
Cosmos Policy는 할당된 학습 샘플을 바탕으로 타겟 $(a, s^\prime, V(s^\prime))$을 공동으로 또는 조건부로 예측하도록 학습되므로, action, 미래 state, value를 병렬로 동시에 생성하거나, 왼쪽에서 오른쪽으로 순차적으로 생성하는 autoregressive 방식으로 생성할 수 있다.

병렬 디코딩은 속도가 더 빠르며, autoregressive 디코딩은 더 높은 품질의 예측을 가능하게 할 뿐만 아니라 policy, world model, value function 각각에 대해 별도의 체크포인트를 사용할 수 있게 해준다. Planning 없이 직접 policy를 평가하는 경우에는 task 수행에 action $a$만 필요하므로, 나머지 두 출력값은 버릴 수 있다. 따라서 이러한 경우에는 병렬 디코딩을 사용한다. 반면, planning을 포함한 평가에서는 더 정확한 미래 state 및 value 예측을 위해 autoregressive 디코딩을 사용한다.

### 3. Planning with Cosmos Policy's World Model and Value Function
Cosmos Policy는 planning 없는 direct policy, 또는 미래 state와 value 예측을 활용하여 더 우수한 action을 탐색하는 planning policy로 배포될 수 있다. 그러나 데모 데이터만으로 학습하는 것은 효과적인 planning을 위해 충분하지 않다. 이는 데모 데이터가 성공적인 결과만을 포함하고 있어, world model과 value function이 제한된 state-action 분포만을 접하게 되고, 결과적으로 해당 분포를 벗어난 상황에서는 일반화에 어려움을 겪을 수 있기 때문이다. 따라서 policy를 실제로 실행하여 얻은 데이터를 수집하고, 이러한 경험을 통해 학습하는 과정이 매우 중요하다.

##### Rollout 경험을 통한 학습
다양한 초기 조건에서 Cosmos Policy를 실행하여 rollout 데이터를 수집하고, 이때 에이전트의 trajectory와 에피소드 결과(성공/실패 또는 점수)를 기록한다. 이렇게 수집된 rollout 데이터셋을 활용하여 Cosmos Policy 체크포인트를 fine-tuning하는데, 이때 world model과 value function 예측에 더 큰 비중을 둔다. 구체적으로, 각 학습 batch의 90%는 world model과 value function을 학습시키는 데 균등하게 할당되며, 나머지 10%만이 policy 학습에 사용된다.

저자들은 dual deployment 방식을 제안하였다. 기존의 Cosmos Policy 체크포인트는 policy 역할을 수행하며 (policy 모델), fine-tuning된 체크포인트는 world model과 value function 역할을 수행한다 (planning 모델). 이러한 방식을 통해, fine-tuning된 world model과 value function이 기존 policy에 의해 수집된 on-policy 데이터를 바탕으로 학습되도록 보장할 수 있다.

##### Model-based planning
Policy 모델과 planning 모델이 주어졌을 때, 다음과 같은 방식으로 best-of-N sampling을 구현한다.

1. Policy로부터 여러 action 후보를 샘플링
2. Planning 모델을 사용하여 각 action 후보에 대한 미래 state와 value를 예측
3. 예측된 value가 가장 높은 state로 이어지는 action을 선택하여 실행

더 높은 정확도를 확보하고, 미래 state 및 value 분포를 더 잘 모델링하기 위해, 예측 결과를 앙상블한다. 구체적으로, 각 action에 대해 world model을 3회, 각 미래 state에 대해 value function을 5회 쿼리함으로써, 결과적으로 각 action 후보당 총 15개의 value 예측값을 얻는다.

그리고 이 예측값들을 다수결 평균 방식을 통해 통합한다. 즉, 고정된 threshold를 기준으로 다수가 성공을 예측하는지 실패를 예측하는지를 판별한 뒤, 해당 다수 그룹 내의 예측값들만을 평균한다. 이러한 접근 방식은 value 예측값이 bimodal이거나 분산이 클 경우, 단순 평균을 사용하는 것보다 outlier에 대해 훨씬 더 robust하다.

탐색 과정을 가속화하기 위해, best-of-N sampling 방식에서 병렬 inference를 사용하여 N개의 GPU를 활용한다. 또한, 연산 비용이 추가로 증가하는 것을 방지하고자, action chunk의 일부만 실행하는 대신 전체 action chunk를 실행한다.

## Experiments
### 1. Comparing against State-of-the-Art Imitation Policies without Planning
다음은 LIBERO 시뮬레이션 벤치마크 결과이다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-table1.webp" | relative_url}}' width="67%"></center>
<br>
다음은 RoboCasa 시뮬레이션 벤치마크 결과이다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-table2.webp" | relative_url}}' width="73%"></center>
<br>
다음은 실제 ALOHA 플랫폼에서의 결과이다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig4.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig3.webp" | relative_url}}' width="100%"></center>

### 2. Evaluations of Cosmos Policy with Model-Based Planning
다음은 model-based planning 결과이다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig7.webp" | relative_url}}' width="84%"></center>
<br>
다음은 기본 체크포인트와 fine-tuning한 체크포인트의 미래 state 예측 결과를 비교한 것이다.

<center><img src='{{"/assets/img/cosmos-policy/cosmos-policy-fig6.webp" | relative_url}}' width="80%"></center>