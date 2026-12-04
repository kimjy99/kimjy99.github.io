---
title: "[논문리뷰] Geometry in Style: 3D Stylization via Surface Normal Deformation"
last_modified_at: 2026-12-04
categories:
  - 논문리뷰
tags:
  - Diffusion
  - 3D Vision
  - CVPR
excerpt: "Geometry in Style 논문 리뷰 (CVPR 2025)"
use_math: true
classes: wide
---

> CVPR 2025. [[Paper](https://arxiv.org/abs/2503.23241)] [[Page](https://threedle.github.io/geometry-in-style/)] [[Github](https://github.com/threedle/geometry-in-style/)]  
> Nam Anh Dinh, Itai Lang, Hyunwoo Kim, Oded Stein, Rana Hanocka  
> University of Chicago | University of Southern California  
> 29 Mar 2025  

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig1.webp" | relative_url}}' width="100%"></center>

## Introduction
최근 머신러닝 파이프라인에서는 신경망을 이용한 shape manipulation 전략의 하나로 deformation 기법이 도입되고 있다. 하지만 기존의 학습 기반 방식들은 전통적인 방식을 온전히 구현하지 못하는 경우가 많다. 단순히 표면적인 변화를 주어 스타일을 바꾸는 데 그치거나, 반대로 과도한 변형을 가해 원래 shape의 고유한 identity를 훼손해 버리기 때문이다. 본 논문에서 제안하는 **Geometry in Style**은 텍스트 프롬프트를 활용하여, 마치 조각가가 작업하듯 원래 shape의 identity는 유지하면서도 독특한 shape을 만들어내는 deformation을 생성한다.

본 논문에서는 삼각형 메쉬의 deformation을 각 vertex 주변 영역에 대한 target normal을 통해 표현하며, **differentiable As-Rigid-As-Possible (dARAP)** 기법을 사용하여 이러한 표현으로부터 deformation을 도출한다. dARAP는 local rigidity를 최적화하도록 설계되어, 세밀한 deformation을 생성하면서도 원래 shape의 identity를 유지할 수 있을 만큼 충분히 제약적인 deformation을 만들어낸다. dARAP는 각 vertex 주변 영역을 개별적으로 회전시켜 해당 영역의 normal이 target normal과 일치하도록 만들고, 이어지는 global step을 통해 모든 회전된 주변 영역들에 가장 잘 부합하는 전체적인 deformation을 산출한다.

무엇보다 중요한 점은 dARAP가 미분 가능하다는 것이며, 이를 통해 신경망의 한 layer로 활용될 수 있다는 것이다. 이는 기존 ARAP 방식에서 수렴할 때까지 반복하던 local 및 global step을, 미분이 가능한 단 한 번의 local 및 global step으로 대체함으로써 달성된다. 고정된 target vertex 위치를 사용하는 기존 ARAP은 수렴을 위해 여러 번의 iteration이 필요한 반면, target normal을 활용하는 dARAP는 단 한 번의 iteration만으로도 고품질의 deformation을 구현해 낸다.

본 논문에서는 dARAP를 text-to-image (T2I) 모델에서 도출된 visual loss와 결합하여, Geometry in Style을 구현하기 위한 deformation 과정을 수행한다. 이 visual loss는 cascaded T2I 모델을 활용하여 고충실도 deformation을 가능하게 하며, 별도의 3D 학습 데이터 없이도 사용자가 입력한 텍스트 프롬프트를 통해 임의의 shape을 특정 스타일이 적용된 object로 변형할 수 있도록 한다. 따라서 텍스트 프롬프트를 통해 직관적으로 지정한 다양한 스타일을 여러 shape의 object에 적용할 수 있다. 또한, 본 방법론은 deformation 결과에 대한 제어 기능을 제공하여, 최적화가 완료된 후에도 사용자가 stylization 효과의 강도를 쉽게 조절할 수 있도록 한다.

## Method
본 논문의 방법은 입력으로 소스 삼각형 메쉬 $\mathcal{M} = (\mathcal{V}, \mathcal{F})$와 텍스트 프롬프트 $\textbf{x}$를 받는다. $\textbf{x}$가 나타내는 스타일과 의미적으로 일치하는 deformation된 메쉬 $$\mathcal{M}^\ast = (\mathcal{V}^\ast, \mathcal{F})$$를 얻는 것이 목표이다.

$\mathcal{M}$의 각 vertex별 unit normal 벡터를 최적화함으로써 이러한 deformation을 찾아낸다. $\vert \mathcal{V} \vert$개의 vertex로 구성된 메쉬의 경우, gradient descent를 통해 $\vert \mathcal{V} \vert \times 3$ 크기의 벡터를 직접 최적화한다. 이렇게 얻어진 vertex별 벡터 $$\hat{\mathcal{U}} = \{\hat{u}_k\}$$는 target normal 벡터로 간주된다. local step에서는 이 벡터들을 사용하여 각 vertex의 회전 행렬 $$\hat{\mathcal{R}} = \{\hat{R}_k \in \textrm{SO}(3)\}$$을 구하고, global step에서는 최종적으로 변형된 vertex 위치 $$\hat{\mathcal{V}}$$를 계산한다.

이러한 local step과 global step으로 구성된 쌍을 **dARAP**이라 부른다. dARAP는 고전적인 ARAP 최적화 방식에서 수렴할 때까지 반복되는 여러 번의 local-global iteration에서 영감을 받았으나, 이를 단 한 번의 local step과 global step으로 압축하여 미분 가능한 모듈 형태로 구현한 것이다. 따라서 신경망 최적화나 딥러닝 파이프라인 내에서 활용이 가능하다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig3.webp" | relative_url}}' width="92%"></center>

### 1. Local Rotations from Normals
Vertex $k$와 edge neighborhood $$\mathcal{N}_k$$에 대해, 현재 추정된 target normal $$\hat{u}_k$$와 원래 normal $u_k$를 이용하여 벡터 묶음 $$\mathcal{N}_k \cup \{u_k\}$$을 $$\mathcal{N}_k \cup \{\hat{u}_k\}$$로 변환하는 최적 회전을 계산한다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig4.webp" | relative_url}}' width="50%"></center>
<br>
최적 회전 $$\hat{R}_k$$는 고정된 vertex $$\hat{v}_k$$에 대한 ARAP 에너지를 최소화한다.

$$
\begin{equation}
\hat{R}_k = \underset{R_k}{\textrm{argmin}} \sum_{(i,j) \in \mathcal{N}_k} w_{ij} \| R_k e_{ij} - e_{ij} \|_2^2 + \lambda a_k \| R_k u_k - \hat{u}_k \|_2^2
\end{equation}
$$

($a_k$는 vertex $k$의 Voronoi mass이고, $\lambda$는 hyperparameter이며, $$e_{ij} \in \mathcal{N}_k$$는 edge 벡터, $w_{ij}$는 edge들의 cotangent 가중치)

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-inset.webp" | relative_url}}' width="19%"></center>
<br>
[Normal-Driven Spherical Shape Analogies](https://arxiv.org/abs/2104.11993)와 마찬가지로, 저자들은 spokes-and-rims neighborhood 구조를 선택하였다. 이 구조는 vertex의 1-ring에 속하는 halfedge들과 이들의 twin halfedge, 그리고 해당 vertex의 반대편에 위치한 halfedge들로 구성된다.

이 최소화 문제는 각 neighborhood에 대한 orthogonal Procrustes problem이며, 다음을 찾음으로써 해결할 수 있다.

$$
\begin{equation}
X_k = \begin{bmatrix} E_k & u_k \end{bmatrix} \begin{bmatrix} W_k & \\ & \lambda a_k \end{bmatrix} \begin{bmatrix} E_k^\top \\ \hat{u}_k^\top \end{bmatrix}
\end{equation}
$$

($E_k$는 $$\mathcal{N}_k$$의 변형되지 않은 edge 벡터를 열로 갖는 $$3 \times \vert \mathcal{N}_k \vert$$ 행렬, $W_k$는 $$\mathcal{N}_k$$ edge의 cotangent 가중치를 원소로 갖는 $$\vert \mathcal{N}_k \vert \times \vert \mathcal{N}_k \vert$$ 대각 행렬)

$X_k$의 SVD를 취하면 $$\hat{R}_k$$를 구할 수 있다.

$$
\begin{equation}
U_k \Sigma_k V_k^\top = X_k, \quad \hat{R}_k = V_k U_k^\top
\end{equation}
$$

고전적인 ARAP 최적화 식 $$\sum_{e_{ij} \in \mathcal{N}_k} w_{ij} \| R_k e_{ij} - e_{ij}^\prime \|_2^2$$에서, $$e_{ij}^\prime$$는 이전 ARAP 최적화 iteration에서 출력된, 변형된 edge의 최신 벡터이다. dARAP는 더 큰 최적화 과정이나 학습 파이프라인 내에서 미분 가능한 모듈로 사용되도록 설계되었으므로, ARAP의 반복적인 local-global step을 단 한 번의 local step과 한 번의 global step으로 압축한다. 이에 따라 $$e_{ij}^\prime$$는 $e_{ij}$와 동일한 것으로 간주된다.

또한, $$\hat{u}_k$$를 향한 회전 강도를 조절하는 $\lambda$를 충분히 큰 값으로 설정함으로써, 단 한 번의 local step만으로도 정교한 deformation을 수행하는 데 필요한 표현력과 강도를 확보할 수 있다. 동시에, Procrustes problem을 푸는 과정을 통해 shape identity가 유지되도록 정규화가 이루어지므로, 별도의 identity regularization loss를 추가할 필요가 없다.

### 2. Global Solve from Local Rotations
Local step을 통해 각 neighborhood별 회전 행렬 $$\hat{R}_k$$를 얻은 후, $$\hat{R}_k$$를 고정하고 변형된 vertex 위치를 구하여 에너지를 최소화한다. 즉, 다음 조건을 만족하는 변형된 vertex $$\hat{\mathcal{V}}$$를 찾는다.

$$
\begin{equation}
\hat{\mathcal{V}} = \underset{\tilde{\mathcal{V}}}{\textrm{argmin}} \sum_{k \in \{1, \ldots, \vert \mathcal{V} \vert\}} \sum_{(i,j) \in \mathcal{N}_k} w_{ij} \| R_k e_{ij} - \tilde{e}_{ij} \|_2^2 \\
\textrm{where} \quad e_{ij} = (v_j - v_i), \; \tilde{e}_{ij} = (\tilde{v}_j - \tilde{v}_i)
\end{equation}
$$

이는 $\hat{\mathcal{V}}$에 대한 linear least squares 최적화 문제이다. 따라서 $\hat{\mathcal{V}}$에 대해 미분한 후 이를 0으로 두면, $\hat{\mathcal{V}}$에 대한 선형 방정식을 얻을 수 있다.

$$
\begin{equation}
L \hat{\mathcal{V}} = \begin{bmatrix} \textrm{rhs} (1)^\top \\ \vdots \\ \textrm{rhs} (\vert \mathcal{V} \vert)^\top \end{bmatrix} \\
\textrm{rhs} (k) = \sum_{(k,m,n) \in \mathcal{N}_k^F} \frac{R_k + R_m + R_n}{3} \left( \frac{w_{km}}{2} e_{km} + \frac{w_{kn}}{2} e_{kn} \right)
\end{equation}
$$

($$\mathcal{N}_k^F$$는 vertex $k$에 인접한 face들, $w_{km}$과 $w_{kn}$은 각각 edge $(k, m)$ 및 $(k, n)$에 대한 cotangent weight, $L$은 cotangent Laplacian)

### 3. Optimization Using a Semantic Visual Loss
최적화 과정은 사전 학습된 T2I diffusion model을 통해 가이드된다. [Nvdiffrast](https://arxiv.org/abs/2011.03277)를 사용하여 변형된 메쉬를 여러 시점에서 렌더링한 다음, 이 렌더링된 결과물들을 semantic visual loss에 입력한다. 본 논문에서는 DeepFloyd IF의 1단계와 2단계를 활용하는 [Cascaded Score Distillation (CSD)](https://arxiv.org/abs/2311.09571) 기법을 사용하였다.

## Experiments
- 구현 디테일
  - stylization 강도: $\lambda = 8$
  - optimizer: Adam (learning rate: 0.002)
  - epochs: 2,500
  - 전체 최적화는 A40 GPU 1개에서 약 2시간 15분 소요

### 1. Properties of Geometry in Style
다음은 동일한 텍스트 입력에 대하여 입력 메쉬가 달라졌을 때의 결과를 비교한 예시들이다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig6.webp" | relative_url}}' width="55%"></center>
<br>
다음은 포즈가 보존되는 예시이다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig7.webp" | relative_url}}' width="60%"></center>
<br>
다음은 stylization 강도 $\lambda$에 따른 최적화 결과를 비교한 예시이다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig8.webp" | relative_url}}' width="60%"></center>

### 2. Evaluation
다음은 baseline들과의 비교 결과이다.

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-fig9.webp" | relative_url}}' width="65%"></center>
<br>
다음은 변형된 shape과 원본 shape 간의 삼각형 면적 비율에 대한 평균과 표준편차이다. (평균은 1에 가까울수록 좋고, 표준편차는 낮을수록 좋음)

<center><img src='{{"/assets/img/geometry-in-style/geometry-in-style-table1.webp" | relative_url}}' width="45%"></center>