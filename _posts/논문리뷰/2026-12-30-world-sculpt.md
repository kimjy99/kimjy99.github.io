---
title: "[논문리뷰] WorldSculpt: Generating Compositional Worlds from Grounded Videos"
last_modified_at: 2026-12-30
categories:
  - 논문리뷰
tags:
  - Diffusion
  - 3D Vision
  - Mesh Generation
excerpt: "WorldSculpt 논문 리뷰"
use_math: true
classes: wide
---

> arXiv 2026. [[Paper](https://arxiv.org/abs/2609.05416)] [[Page](https://alaya-lab.github.io/WorldSculpt/)] [[Github](https://github.com/AlayaLab/WorldSculpt)]  
> Muyao Niu, Jixuan He, Ruihan Yu, Lian Fu, Yonghao Yu, Zheng-Hui Huang, Yifan Zhan, Fengbo Lan, Yongtao Ge, Yinqiang Zheng, Kaipeng Zhang, Zhixiang Wang  
> Alaya Lab | The University of Tokyo   
> 4 Sep 2026  

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig1.webp" | relative_url}}' width="100%"></center>

## Introduction
본 논문에서는 수백 개의 object가 포함된 복잡한 장면을 강력한 단일 시점, 단일 object generative prior를 기반으로 합성적으로 생성할 수 있음을 보여준다. 핵심 아이디어는 object-level generative prior를 유지하면서 멀티뷰 컨디셔닝 경로를 추가하는 것이다.

각 object에 대해 먼저 장면 observation을 이용하여 anchor-aligned canonical frame을 구성한 다음, 뷰별 [DINOv3](https://kimjy99.github.io/논문리뷰/dinov3) feature를 해당 canonical voxel로 추출한다. 서로 다른 뷰의 feature는 순열 불변성을 가지며 가변 입력 개수를 지원하는 [IBR](https://arxiv.org/abs/2102.13090) 방식의 aggregator를 사용하여 융합된다. 집계된 3D 조건은 0으로 초기화된 projection layer를 통해 고정된 prior에 주입되고, [LoRA](https://kimjy99.github.io/논문리뷰/lora)는 사전 학습된 네트워크가 추가적인 멀티뷰 정보를 활용하도록 조정한다.

결과적으로, 관측되지 않은 영역은 불완전한 상태로 남겨두는 대신 그럴듯하게 생성될 수 있으며, 복원된 geometry는 사용 가능한 멀티뷰 증거에 기반을 두고 있다. 각 object는 anchor에 정렬된 정규 좌표계에서 개별 메쉬로 생성된 다음, object 간 융합이나 공동 shape 최적화 없이 canonical-to-world transformation을 통해 장면에 배치된다.

중요한 것은 장면 수준의 학습을 필요로 하지 않는다는 점이다. Prior는 canonical space의 개별 object에 대해서만 fine-tuning되지만, 수백 개의 object가 밀집되어 가려진 대규모 장면에서도 테스트 시점에 일반화된다. 또한, 복잡한 장면에서 흔히 발생하는 부분적이고 손상된 관측에 대한 robustness를 향상시키기 위해 conditioning-view augmentation 커리큘럼을 도입하였다.

## Method
<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig2.webp" | relative_url}}' width="100%"></center>
<br>
$N$개의 이미지 집합 $$\{I_n\}_{n=1}^N$$이 주어졌을 때, 각 이미지에 대한 카메라 intrinsic $$\{K_n\}_{n=1}^N$$과 camera-to-world extrinsic $$\{T_n^{cw}\}_{n=1}^N$$는 이미 알고 있다고 가정한다. 각 object $k$에 대하여, 해당 object가 보이는 모든 뷰에서의 instance mask $S_{kn}$와 대략적인 world-space localization box $$B_k^\textrm{loc}$$를 사용할 수 있다고 가정한다.

본 논문의 목표는 합성적 장면 표현을 생성하는 것이다.

$$
\begin{equation}
\mathcal{M} = \{ (\mathcal{M}_k^\textrm{c}, T_k^\textrm{ow}) \}_{k=1}^K
\end{equation}
$$

여기서 $$\mathcal{M}_k^\textrm{c}$$는 object $k$의 canonical frame에서 생성된 개별 메쉬이고, $$T_k^\textrm{ow}$$는 해당 canonical frame을 월드 좌표계로 매핑한다. 이에 대응하는 world-space 메쉬는 다음과 같다.

$$
\begin{equation}
\mathcal{M}_k^\textrm{w} = T_k^\textrm{ow} (\mathcal{M}_k^\textrm{c})
\end{equation}
$$

이 장면은 하나의 통합된 표현이 아니라 개별적으로 접근 가능한 object 메쉬들의 집합으로 구성되어 있어, 렌더링, 시뮬레이션, 콘텐츠 제작과 같은 후속 파이프라인에 바로 활용하기에 적합하다.

본 방법은 크게 세 단계로 이루어진다.

1. 각 object에 대해 anchor를 기준으로 정렬된 가상의 canonical frame을 구축하고, 해당 object에 대한 장면 observation을 이 프레임으로 매핑한다.
2. 멀티뷰 정보를 조건으로 활용하는 3D generative prior를 사용하여 각 object의 메쉬를 생성한다.
3. 생성된 메쉬에 canonical-to-world transformation을 하여 원래의 공간으로 되돌린다.

### 1. Anchor-aligned object canonicalization
##### Anchor view와 canonical cube
대략적인 localization box $B_k^\textrm{loc}$은 생성 영역으로 직접 사용되지 않는다. 이 영역의 각 변 길이는 일반적으로 서로 다르지만, 생성 모델은 정규화된 정육면체 내에서 작동한다. 또한, 이 영역의 방향은 localization 과정을 통해 결정되는데, 이는 사전 학습된 object prior가 가정하는 카메라 기준의 canonical orientation과 일치하지 않을 수 있다.

따라서 각 object에 대해, anchor를 기준으로 정렬된 가상의 canonical cube를 구성한다. Object $k$가 관찰되는 뷰들의 집합을 $$\mathcal{I}_k$$라고 하자. 이 $$\mathcal{I}_k$$에서 하나의 시점 $a_k$를 anchor로 선택한다. Inference 시에는 object가 가장 온전하게 관찰되는 뷰를 anchor로 선택하며, 학습 단계에서는 가능한 뷰들 중에서 무작위로 하나를 샘플링한다. 이 anchor는 가상의 canonical frame의 방향을 결정하는데, 이때 anchor 카메라가 object를 바라보는 방향이 canonical frame의 정면 방향이 된다.

정규화된 큐브 $\mathcal{V} = [ -\frac{1}{2}, \frac{1}{2} ]^3$를 canonical domain으로 사용한다. $$B_k^\textrm{loc}$$의 중심을 $c_k$라 하고, 그 가장 긴 변의 길이를 초기값 $s_k$라고 하자. 회전 행렬 $R_k \in \textrm{SO}(3)$는 anchor 카메라의 방향에 의해 결정되며, 이를 통해 anchor 뷰가 canonical viewing convention에 맞춰 매핑된다. 이때 canonical-to-world transformation은 다음과 같다.

$$
\begin{equation}
T_k^\textrm{ow} = \begin{bmatrix} s_k R_k & c_k \\ 0 & 1 \end{bmatrix}
\end{equation}
$$

이는 canonical point $x \in \mathcal{V}$를 다음과 같이 매핑한다.

$$
\begin{equation}
x_k^\textrm{w} = s_k R_k x + c_k
\end{equation}
$$

$s_k$는 등방성이므로, $$T_k^\textrm{ow}$$는 생성된 object의 비율을 보존하는 닮음 변환이다.

Localization box가 정확하지 않을 수 있다. 따라서 결과 큐브의 projection이 선택된 모든 뷰에서 object 마스크를 덮을 때까지 $c_k$와 $R_k$를 고정한 상태에서 $s_k$를 증가시킨다. 이 조정은 뷰별 crop에 의해 object가 잘리는 것을 방지하는 동시에 모든 observation에서 일관된 canonical frame을 유지한다.

##### Canonical view에서의 observation 및 crop을 고려한 projection
선택된 각 뷰 $$n \in \mathcal{I}_k$$에 대해, anchor에 정렬된 큐브를 이미지 평면으로 projection하고, projection된 영역에 맞춰 이미지를 crop한다. 이후 $S_{kn}$을 사용하여 배경을 마스킹 처리하고, 생성 모델의 입력 해상도에 맞춰 crop된 이미지를 resize한다. 이렇게 object 중심의 이미지 $$\bar{I}_{kn}$$을 얻는다.

Crop과 resize는 이미지 좌표계를 변경한다. $A_{kn}$을 원본 이미지 좌표계에서 resize된 crop의 좌표계로의 변환이라 하자. 조정된 카메라 intrinsic은 다음과 같다.

$$
\begin{equation}
\bar{K}_{kn} = A_{kn} K_n
\end{equation}
$$

Canonical voxel $x$에 대하여, crop된 observation에서의 위치는 다음과 같다.

$$
\begin{equation}
\pi_{kn} (x) = \Pi \left( \bar{K}_{kn} \begin{bmatrix} I_3 & 0 \end{bmatrix} (T_n^{cw})^{-1} T_k^\textrm{ow} \tilde{x} \right) \\
\textrm{where} \quad \tilde{x} = [x^\top, 1]^\top, \quad \Pi ([u, v, d]^\top) = [u/d, v/d]^\top
\end{equation}
$$

이 식은 object가 입력 뷰의 중심에 위치한다고 가정하지 않으면서도, object의 위치, 방향, 크기, 그리고 이미지 내에서 중심에서 벗어난 위치까지 고려한다.

### 2. Multi-view conditioned object generation
##### Generative prior
저자들은 [TRELLIS.2](https://arxiv.org/abs/2512.14692)의 structured-latent backbone을 기반으로 구축된 3D 생성 모델인 [Pixal3D](https://arxiv.org/abs/2605.10922)를 기반으로 object generator를 구축하였다. Pixal3D는 일련의 flow matching 단계를 통해 object를 생성하며, 저자들은 object geometry를 결정하는 첫 두 단계를 사용하였다. Sparse structure 단계는 $64^3$ 격자에서 대략적인 occupancy를 예측하고, shape 단계는 점유된 voxel 위에 고해상도 sparse structured latent를 생성한다. 생성된 latent는 메쉬로 디코딩된다.

기존 Pixal3D 모델은 포즈 정보가 없는 단일 RGB 이미지를 cross-attention을 통해 입력받는다. 따라서 이 모델이 출력하는 방향, 위치, 크기는 카메라 geometry와 명시적으로 연결되기보다는, 단일 이미지 학습 방식 내에 암묵적으로 포함되어 있다. 반면, 본 논문에서 설정한 환경은 포즈 정보가 포함된 일관된 observation들을 제공하며, 이 observation들은 생성되는 object가 알고 있는 좌표계 내에서 제약을 받도록 한다. 

저자들은 사전 학습된 object prior를 그대로 유지하면서, 멀티뷰 컨디셔닝 경로를 도입함으로써 object 생성이 anchor-aligned canonical volume을 기반으로 이루어지도록 하였다.

##### Multi-view feature lifting
각각의 canonical observation $$\bar{I}_{kn}$$은 [DINOv3](https://kimjy99.github.io/논문리뷰/dinov3)를 사용하여 독립적으로 인코딩되어 dense feature map이 생성된다.

$$
\begin{equation}
F_{kn} = E_\textrm{DINO} (\bar{I}_{kn})
\end{equation}
$$

Canonical volume 내의 각 voxel $x$에 대해, 뷰 $n$으로부터의 feature를 해당 voxel이 projection된 이미지 위치에서 샘플링한다.

$$
\begin{equation}
g_n (x) = F_{kn} (\pi_{kn} (x))
\end{equation}
$$

이 연산은 각 2D feature map을 3D feature grid로 변환하는데, 이때 공간 좌표는 모든 뷰에서 공유된다. 따라서 동일한 canonical 위치에 대한 observation들은 cross-view 집계가 이루어지기 전에 정렬된다.

##### Permutation-invariant view aggregation
Object $k$에 대해 선택된 컨디셔닝 뷰들의 집합을 $$\mathcal{J}_k \subseteq \mathcal{I}_k$$라 하고, $L_k = \vert \mathcal{J}_k \vert$라고 하자. [IBRNet](https://arxiv.org/abs/2102.13090) 방식의 모듈을 사용하여 각 voxel에서의 feature들을 집계한다. 이 모듈은 가변적인 개수의 뷰를 입력으로 받을 수 있으며, 뷰들의 순서와는 무관하게 작동한다.

각 canonical voxel $x$에 대해, 먼저 cross-view 평균과 분산을 계산한다.

$$
\begin{equation}
\mu (x) = \frac{1}{L_k} \sum_{n \in \mathcal{J}_k} g_n (x) \\
\sigma^2 (x) = \frac{1}{L_k} \sum_{n \in \mathcal{J}_k} g_n (x) \odot g_n (x) - \mu (x) \odot \mu (x)
\end{equation}
$$

($\odot$은 element-wise multiplication)

이어서 두 개의 MLP가 각 feature를 정제하고, 해당 feature의 aggregation logit을 예측한다.

$$
\begin{equation}
g_n^\prime (x) = \textrm{MLP}_\textrm{feat} \left( \left[ g_n (x), \mu (x), \sigma^2 (x) \right] \right) \\
w_n (x) = \textrm{MLP}_\textrm{weight} \left( \left[ g_n (x), \mu (x), \sigma^2 (x) \right] \right)
\end{equation}
$$

최종 voxel feature는 cross-view 평균에 softmax 가중치가 적용된 residual을 더한 것이다.

$$
\begin{equation}
g_\textrm{out} (x) = \mu (x) + \sum_{n \in \mathcal{J}_k} \alpha_n (x) g_n^\prime (x), \quad \alpha_n (x) = \frac{\exp (w_n (x))}{\sum_{m \in \mathcal{J}_k} \exp (w_m (x))}
\end{equation}
$$

$$\textrm{MLP}_\textrm{feat}$$의 마지막 layer는 0으로 초기화된다. 따라서 aggregator는 정확한 cross-view 평균으로 시작하여 학습 중에 뷰에 따른 residual 보정을 점진적으로 학습한다. 이 연산을 모든 voxel에 적용하면 집계된 3D 컨디셔닝 그리드 $G_k$가 생성된다.

선택된 모든 뷰는 $G_k$에 기여하는 반면, 기존 Pixal3D cross-attention 인터페이스에서 사용되는 글로벌 이미지 토큰은 anchor observation $$\bar{I}_{k a_k}$$에서만 추출된다. Anchor 토큰은 사전 학습된 모델의 단일 이미지 컨디셔닝 규칙을 유지하며, $G_k$는 나머지 뷰에서 추가적인 증거를 제공한다.

##### 컨디셔닝 주입
Pixal3D의 두 가지 geometry 단계 모두에 $G_k$를 주입한다. 각 transformer block에서 집계된 조건은 현재 3D 토큰 위치와 정렬되고, block feature 차원으로 projection되어 해당 block feature에 더해진다. 원래 Pixal3D 파라미터는 고정하고, [LoRA](https://kimjy99.github.io/논문리뷰/lora)를 사용하여 attention 및 block별 projection layer를 조정한다. Multi-view aggregator와 0으로 초기화된 컨디셔닝 주입 layer는 완전히 학습된다. 이러한 디자인은 사전 학습된 object prior의 완성 능력을 유지하면서 denoiser가 여러 뷰에서 공간적으로 정렬된 증거를 사용할 수 있도록 한다.

### 3. Training
##### 랜덤 뷰 학습
Sparse-structure 단계 및 shape 단계는 각각의 GT latent 타겟을 사용하여 독립적으로 학습된다. 각 학습 object에 대해 가변적인 개수의 컨디셔닝 뷰를 샘플링하고 그중 하나를 무작위로 anchor로 선택한다. 샘플링된 anchor는 해당 학습 예제의 canonical orientation을 정의하며, 컨디셔닝 뷰와 타겟 latent는 동일한 anchor 정렬 프레임으로 표현된다. Anchor와 observation 개수를 변경함으로써 모델은 다양한 카메라 구성에 노출되지만, aggregator 아키텍처는 순열 불변성을 유지한다.

Multi-view aggregator, 컨디셔닝 주입 layer, 그리고 LoRA 파라미터들만이 최적화된다. 사전 학습된 Pixal3D generator의 나머지 모든 파라미터는 고정 상태로 유지된다.

##### Conditioning-view augmentation
학습에 사용되는 깨끗한 object 렌더링 이미지는 복잡한 장면에서 발견되는 불완전하고 손상된 observation과 상당한 차이를 보인다. 본 논문에서는 conditioning-view augmentation 커리큘럼을 통해 이러한 차이를 줄였다. Augmentation은 입력 observation에만 적용되며, supervision 타겟에는 적용되지 않는다.

저자들은 네 가지 유형의 degradation을 독립적으로 적용하였다.

1. 카메라와 대상 object 사이에 랜덤 2D 마스크나 3D 일관성을 유지하는 occluder를 배치하여 occlusion을 시뮬레이션한다.
2. Anchor 포즈는 그대로 유지한 채, 그 외 observation의 카메라 포즈에 변동을 준다.
3. Segmentation 경계를 변형하거나 품질을 저하시킴으로써 마스크 오차를 도입한다.
4. Observation을 다운샘플링하여 object가 이미지 내에서 아주 작은 영역만을 차지하는 상황을 시뮬레이션한다.

학습 과정에서 각 degradation의 강도는 0부터 최대치까지 점진적으로 증가하며, 이를 통해 모델은 더 어려운 입력을 접하기 전에 먼저 깨끗한 observation을 바탕으로 학습할 수 있게 된다.

### 4. Inference and scene composition
Inference 시에는 각 object를 독립적으로 처리한다. 먼저 object가 가장 완전하게 관찰되는 뷰를 anchor로 선택하고, anchor-aligned canonical cube를 구성한다. 초기 큐브가 모든 후보 뷰에서 object 마스크를 완전히 덮지 못하는 경우, 중심과 방향은 고정한 채 변의 길이를 늘린다.

그런 다음, object의 보이는 영역이 더 큰 observation을 우선시하여 제한된 개수의 컨디셔닝 뷰를 선택하고, 각 컨디셔닝 뷰에 대한 마스킹된 crop과 crop-aware projection function을 생성한다.

각 object는 멀티뷰 컨디셔닝을 사용하여 두 개의 Pixal3D geometry 단계를 실행하여 생성된다. Sparse-structure 단계는 shape 단계에서 사용되는 대략적인 voxel을 예측한다. 그런 다음 shape 단계의 latent는 개별 canonical-space 메쉬 $$\mathcal{M}_k^\textrm{c}$$로 디코딩된다.

메쉬는 canonical-to-world transformation을 사용하여 장면에 배치된다.

$$
\begin{equation}
\mathcal{M}_k^\textrm{w} = T_k^\textrm{ow} (\mathcal{M}_k^\textrm{c})
\end{equation}
$$

이러한 메쉬들을 모두 모아 최종 장면을 만든다.

$$
\begin{equation}
\mathcal{M}^\textrm{w} = \{ \mathcal{M}_k^\textrm{w} \}_{k=1}^K
\end{equation}
$$

## Experiments
### 1. Canonical-Space Single-Object Generation
다음은 Toys4k에서의 canonical-space 생성에 대한 비교 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table2.webp" | relative_url}}' width="100%"></center>

### 2. Multi-object Scene Generation
다음은 Toys4k-Scene에서 장면 생성에 대한 비교 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig4.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table3b.webp" | relative_url}}' width="37%"></center>
<br>
다음은 HouseCat6D에서 장면 생성에 대한 비교 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig5.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table3a.webp" | relative_url}}' width="37%"></center>

### 3. UE-MeshyScene Generation
다음은 UE-MeshyScene에서 장면 생성에 대한 비교 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig6.webp" | relative_url}}' width="100%"></center>
<span style="display: block; margin: 1px 0;"></span>
<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table4.webp" | relative_url}}' width="52%"></center>

### 4. Ablation: Multi-View Fusion
다음은 Toys4k에서의 멀티뷰 융합에 대한 ablation 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table5.webp" | relative_url}}' width="100%"></center>
<br>
다음은 HouseCat6D, Toys4k-Scene, UE-MeshyScene에서의 멀티뷰 융합에 대한 ablation 결과이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-table6.webp" | relative_url}}' width="100%"></center>

### 5. Application: Converting Generated 3D Worlds into Compositional Meshes
다음은 Marble로 생성한 3DGS 장면을 메쉬로 변환한 예시이다.

<center><img src='{{"/assets/img/world-sculpt/world-sculpt-fig7.webp" | relative_url}}' width="100%"></center>