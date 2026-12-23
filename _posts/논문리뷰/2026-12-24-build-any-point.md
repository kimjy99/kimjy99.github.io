---
title: "[논문리뷰] BuildAnyPoint: 3D Building Structured Abstraction from Diverse Point Clouds"
last_modified_at: 2026-12-24
categories:
  - 논문리뷰
tags:
  - DiT
  - Diffusion
  - 3D Vision
  - CVPR
excerpt: "BuildAnyPoint 논문 리뷰 (CVPR 2026)"
use_math: true
classes: wide
---

> CVPR 2026. [[Paper](https://arxiv.org/abs/2602.23645)] [[Page](https://ai4city-hkust.github.io/BuildAnyPoint/)]  
> Tongyan Hua, Haoran Gong, Yuan Liu, Di Wang, Ying-Cong Chen, Wufan Zhao  
> HKUST(GZ) | Xi'an Jiaotong University | HKUST  
> 27 Feb 2026  

<center><img src='{{"/assets/img/build-any-point/build-any-point-fig1.webp" | relative_url}}' width="100%"></center>

## Introduction
본 논문에서는 포인트 클라우드로부터 3D 건물의 분포를 명시적으로 복원하는 **BuildAnyPoint**를 제안하였다. 결과적으로 생성된 dense하고 균일한 포인트 클라우드는 SOTA autoregressive 메쉬 생성 모델에 필요한 고품질 입력값을 모방하여 높은 수준의 geometry 디테일을 유지할 수 있도록 한다. 핵심 아이디어는 solution space를 그럴듯한 shape의 분포로 제한하는 명시적인 3D generative prior를 활용하는 것이다. 이를 통해 sparse하거나 노이즈가 많은 입력에 대한 overfitting을 방지하고 더 광범위한 geometry에 일반화될 수 있다.

본 논문의 주요 목표는 다양한 포인트 클라우드 분포로부터 3D 건물을 재구성하는 일반화 가능한 프레임워크를 개발하는 것이다. 이러한 목표를 달성하기 위해, 3D generative prior를 점진적으로 모델링하고 이를 3D 건물을 나타내는 순차적 토큰으로 변환하는 엔진인 **Loosely Cascaded Diffusion Transformer (Loca-DiT)**를 설계했다. Loca-DiT는 두 가지 핵심 단계로 구성된다.

1. 계층적 3D latent diffusion process를 활용하여 노이즈가 많은 포인트 클라우드로부터 건물의 geometric prior를 안정적으로 복구하고, dense한 포인트 클라우드로 변환될 수 있는 중간 표현을 생성한다.
2. 이 중간 표현은 autoregressive transformer의 조건부 입력으로 사용되어 고품질의 메쉬를 생성한다.

이러한 느슨한 계단식 구조는 latent space의 모달리티 격차를 해소하여, 다양한 포인트 입력에 적합한 명시적 feature grid에서 구조화된 메쉬 재구성을 위한 순차적 토큰으로의 전환을 가능하게 한다.

## Method
본 논문의 목표는 임의의 분포를 갖는 입력 포인트 클라우드 $$\mathcal{P}_\textrm{in}$$으로부터 구조화된 3D building abstraction $\mathcal{M}$을 생성하기 위한 조건부 분포 $$p_\textrm{BAP} (\mathcal{M} \vert \mathcal{P}_\textrm{in})$$을 학습하는 생성 프레임워크를 개발하는 것이다.

<center><img src='{{"/assets/img/build-any-point/build-any-point-fig3.webp" | relative_url}}' width="60%"></center>
<br>
이는 계단식 생성 프로세스를 통해 구현된다. 파이프라인은 긴밀하게 연결된 일련의 latent space 변환으로 구성된다. 먼저 입력을 dense latent grid $$\mathcal{G}_d$$로 인코딩한 다음, 이를 sparse grid $$\mathcal{G}_s$$로 정제한다. 마지막으로, 명시적인 3D 표현을 토큰 시퀀스 $$\mathcal{T}_P$$로 직렬화(serialize)하여 목표 메쉬 표현 $$\mathcal{T}_M$$의 생성을 가이드하는 프롬프트로 사용한다.

### 1. Latent Transition
서로 다른 latent space를 설계하는 것은 비정형적이고 sparse한 포인트 클라우드와 정형화된 건물 메쉬 사이의 상당한 도메인 격차를 해소해야 할 필요성에서 비롯된다. 포인트 클라우드는 geometry 디테일을 포착하기 위해 continuous하고 dense한 latent space에 인코딩하는 것이 가장 좋지만, 메쉬는 구조화된 토폴로지를 생성하기 위해 discrete하고 순차적인 표현이 필요하다. 그러나 직접 정렬은 종종 바람직하지 않은 결과를 초래한다.

본 논문에서는 표현 학습의 세 가지 전용 단계를 통해 이 문제를 해결하였다.

1. Dense latent grid $$\mathcal{G}_d$$는 노이즈와 누락된 데이터를 처리하면서 완전한 geometric prior를 복원한다.
2. Sparse latent grid $$\mathcal{G}_s$$는 이 prior를 간결하고 구조적으로 최적화된 표현으로 정제한다.
3. 순차적 토큰 $\mathcal{T}$는 생성적 시퀀스 모델링을 위해 명시적인 3D prior를 재구성한다.

이러한 의도적인 분리를 통해 각 단계는 특화될 수 있으며, 다양하고 까다로운 포인트 클라우드 분포에서도 안정적인 성능을 구현할 수 있다.

<center><img src='{{"/assets/img/build-any-point/build-any-point-fig4.webp" | relative_url}}' width="56%"></center>
<br>
Latent 인코딩 방식은 각 모달리티를 그에 최적화된 latent space로 매핑하도록 설계되었으며, 이를 통해 모달리티 간 정렬을 강화한다. 이는 일련의 인코딩 및 tokenization 단계를 거쳐 수행된다. 본 모델은 GT 메쉬에서 균일하게 샘플링된 점들을 사용하여 기반이 되는 포인트 클라우드 분포를 모델링한다. 이 점들은 낮은 해상도와 높은 해상도의 sparse grid $$\mathcal{P}_\textrm{mid}$$와 $$\mathcal{P}_\textrm{out}$$으로 voxelize되며, 이후 별도의 [sparse VAE](https://arxiv.org/abs/2312.03806) 구조를 통해 압축된다.

특히, 낮은 해상도의 sparse grid를 latent space로 압축하는 과정에서 bottleneck에 densification 연산이 적용되는데, 이를 통해 sparse grid가 dense grid $$\mathcal{G}_d$$로 변환된다. 이 단계는 디코더 $$\mathcal{D}_d$$에 완전한 공간적 컨텍스트를 제공하여, 점유된 영역과 점유되지 않은 영역을 모두 고려할 수 있도록 한다. 결과적으로, 일련의 업샘플링과 pruning 과정을 포함하는 디코딩 단계에서, 모델은 dense grid로부터 점유되지 않은 공간을 제거함으로써 완전한 shape을 재구성할 수 있게 된다.

기본 geometry를 복원한 후, 정교화된 고해상도 geometry를 두 개의 latent space에 임베딩한다. 이 공간들은 상호 제약 조건으로 작용하여, 대상 모달리티와 입력 데이터 간의 정렬을 강제하도록 설계되었다. 구체적으로, sparse VAE와 [Michelangelo](https://arxiv.org/abs/2306.17115)의 포인트 클라우드 인코더를 각각 사용하여, GT 포인트 클라우드의 고해상도 voxelization 데이터를 명시적인 3D sparse latent grid $$\mathcal{G}_s$$와 고정 길이 토큰 시퀀스 $$\mathcal{T}_P$$로 인코딩한다. 동일한 입력에 대한 이러한 이중 인코딩 방식은 명시적 3D generative prior를 구체적으로 구현해 낸다.

$$
\begin{equation}
\mathcal{T}_P = \{t_p^1, t_p^2, \ldots, t_p^M\} = \mathcal{E}_p (\mathcal{P}_\textrm{out})
\end{equation}
$$

여기서 $$\mathcal{T}_P$$는 복원된 geometry의 세부적 특징들을 포착하며, 이를 통해 타겟 메쉬 토큰 시퀀스 $$\mathcal{T}_M$$과의 정렬을 확립한다. 이때 $$\mathcal{T}_M$$은 Mesh Tokenization $$\mathcal{TM}$$을 거쳐 GT 메쉬로부터 도출되며, 해당 메쉬를 압축되고 discrete한 형태로 표현한다.

따라서 autoregressive 모델을 위한 전체 토큰 시퀀스는 $$\mathcal{T} = \{\mathcal{T}_P, \mathcal{T}_M\}$$이 되며, 여기서 $$\mathcal{T}_M$$은 $$\mathcal{T}_P$$를 조건으로 하여 생성된다.

### 2. Loosely Cascaded Diffusion Transformer
Loca-DiT는 목표 조건부 분포 $$p_\textrm{BAP} (\mathcal{M} \vert \mathcal{P}_\textrm{in})$$을 확률적 구조를 갖추면서도 서로 느슨하게 결합된 두 단계로 분해하여 학습한다.

1. Latent diffusion model을 통해 구현되는 geometry 완성 단계는 입력 포인트 클라우드로부터 완전한 shape $$\mathcal{P}_\textrm{out}$$을 복원한다.
2. Autoregressive transformer를 통해 구현되는 구조적 메쉬 생성 단계는 완성된 shape을 조건으로 하여 메쉬를 생성한다.

Geometry 완성 단계는 다음과 같이 분해될 수 있다.

$$
\begin{equation}
p(\mathcal{P}_\textrm{out} \vert \mathcal{P}_\textrm{in}) = \iint p_{\mathcal{D}_s} (\mathcal{P}_\textrm{out} \vert \mathcal{G}_s) \cdot p_{\theta_s} (\mathcal{G}_s \vert \mathcal{G}_d) \cdot p_{\theta_d} (\mathcal{G}_d \vert \mathcal{P}_\textrm{in}) d \mathcal{G}_d d \mathcal{G}_s
\end{equation}
$$

($$\theta_d$$와 $$\theta_s$$는 각각 $$\mathcal{G}_d$$와 $$\mathcal{G}_s$$를 샘플링하는 latent diffusion model의 파라미터, $$\mathcal{D}_s$$는 sparse VAE 디코더의 파라미터)

Autoregressive한 메쉬 생성 단계는 다음과 같이 분해될 수 있다.

$$
\begin{equation}
p(\mathcal{M} \vert \mathcal{P}_\textrm{out}) = \prod_{i=1}^N p_\phi (t_i \vert t_{< i}, \mathcal{E}_p (\mathcal{P}_\textrm{out}))
\end{equation}
$$

($\phi$는 transformer의 파라미터, $N$은 총 토큰 수)

### 3. Implementation Details
##### Latent diffusion training
저자들은 [XCube](https://arxiv.org/abs/2312.03806)에서 제시된 hierarchical sparse VAE와 diffusion 프레임워크를 기반으로 모델을 구축하였다. 구체적으로, coarse level과 fine level에서 VAE와 diffusion model을 각각 독립적으로 학습시킨다.

VAE 학습 과정에서는 생성된 출력과 타겟 출력 간의 binary cross-entropy와, 학습된 posterior 분포와 prior Gaussian 분포 간의 KL divergence로 구성된 loss를 최적화한다. 또한, 메쉬 geometry의 autoregressive한 inference를 지원하기 위해 vertex normal을 학습하는 과정도 포함된다.

Diffusion model은 각 timestep에서의 예측값과 VAE posterior 및 noise schedule로부터 도출된 레퍼런스 값 사이의 loss를 최소화하는 방식으로 학습된다. 특히, 조건 네트워크 $c$ 역할을 하는 [Sat2City](https://kimjy99.github.io/논문리뷰/sat2city)의 포인트 인코더를 도입하여 입력 포인트 클라우드 $$\mathcal{P}_\textrm{in}$$을 voxel grid 형태로 quantize하고, 이를 latent feature와 concat한다. 이러한 구성을 통해 조건부 diffusion process 전반에 걸쳐, 예측된 $\mathcal{G}^\prime$가 VAE를 통해 얻어진 실제 분포 $\mathcal{G}$와 일치하도록 학습할 수 있다.

##### Autoregressive transformer training
Autoregressive transformer는 [MeshAnything V2](https://kimjy99.github.io/논문리뷰/mesh-anything-v2)를 기반으로 구축되었다. 학습 과정에서 모델은 GT 포인트 클라우드와 아티스트가 만든 메쉬 쌍을 활용한다. 메쉬는 Adjacent Mesh Tokenization을 통해 압축된 토큰 시퀀스 $$\mathcal{T}_M$$으로 변환되고, 포인트 클라우드는 컨디셔닝 토큰 prefix $$\mathcal{T}_P$$로 인코딩된다. 그런 다음 transformer 모델 $\phi$는 conditional log-likelihood를 최대화하여 메쉬 토큰을 autoregressive하게 예측하도록 학습된다.

Inference 시, 모델은 latent diffusion model에 의해 생성된 포인트 클라우드로 컨디셔닝되고, 추론된 vertex normal을 추가하여 생성된 geometry와 정렬되는 메쉬를 합성한다.

## Experiments
### 1. Building Structured Abstraction Comparison
다음은 3D 건물 추상화에 대한 비교 결과이다.

<center><img src='{{"/assets/img/build-any-point/build-any-point-fig5.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/build-any-point/build-any-point-table1.webp" | relative_url}}' width="44%"></center>

### 2. Building Point Cloud Completion Comparison
다음은 3D 건물 포인트 클라우드 완성에 대한 비교 결과이다.

<center><img src='{{"/assets/img/build-any-point/build-any-point-fig6.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/build-any-point/build-any-point-table2.webp" | relative_url}}' width="42%"></center>

### 3. Ablation Study
다음은 Loca-DiT의 계단식 설계에 대한 ablation 결과이다.

<div style="display: flex; align-items: center; justify-content: center">
  <img src='{{"/assets/img/build-any-point/build-any-point-fig7.webp" | relative_url}}' width="45%">
  <div style="flex-grow: 0; width: 1%;"></div>
  <img src='{{"/assets/img/build-any-point/build-any-point-fig8.webp" | relative_url}}' width="54%">
</div>
<br>
다음은 autoregressive transformer의 3D generative prior에 대한 ablation 결과이다.

<center><img src='{{"/assets/img/build-any-point/build-any-point-table3.webp" | relative_url}}' width="38%"></center>