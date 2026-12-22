---
title: "[논문리뷰] Vision Transformers Need Registers"
last_modified_at: 2026-12-22
categories:
  - 논문리뷰
tags:
  - Computer Vision
  - ViT
  - ICLR
  - Meta
excerpt: "Vision Transformers Need Registers 논문 리뷰 (ICLR 2024 Oral)"
use_math: true
classes: wide
---

> ICLR 2024 (Oral). [[Paper](https://arxiv.org/abs/2309.16588)]  
> Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski  
> FAIR, Meta  
> 28 Sep 2023  

<center><img src='{{"/assets/img/vit-register/vit-register-fig1.webp" | relative_url}}' width="88%"></center>

## Introduction
[DINO](https://kimjy99.github.io/논문리뷰/dino)는 이미지의 semantic layout에 관한 명시적 정보를 포함한다. 실제로 정성적 분석 결과에 따르면, 마지막 attention layer는 이미지 내에서 semantic하게 일관된 부분에 자연스럽게 집중하며, 종종 해석 가능한 attention map을 생성한다. 이러한 특성을 활용하여 [LOST](https://arxiv.org/abs/2109.14279)와 같은 object discovery 알고리즘은 DINO를 기반으로 구축되었으며, attention map에서 정보를 수집함으로써 supervision 없이도 object를 탐지할 수 있다.

[DINOv2](https://kimjy99.github.io/논문리뷰/dinov2)는 dense prediction task를 처리할 수 있는 feature들을 제공한다. DINOv2 feature들은 고정된 backbone과 linear 모델을 사용하여 monocular depth estimation과 semantic segmentation을 성공적으로 수행할 수 있도록 한다. 그럼에도 불구하고, LOST에서 feature 추출에 DINOv2를 사용했을 때 실망스러운 성능을 보였다. 이는 DINOv2가 DINO와는 다른 방식으로 동작함을 시사한다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig2.webp" | relative_url}}' width="80%"></center>
<br>
위 그림에서 볼 수 있듯이, DINOv2의 feature map에는 DINO에 없었던 아티팩트가 나타난다. 또한 supervised learning 기반의 다른 ViT에서도 유사한 아티팩트가 나타나며, 이는 DINO가 예외적인 경우이며, DINOv2 모델은 ViT의 기본 동작과 일치함을 시사한다.

본 논문에서는 이러한 현상을 더 깊이 이해하고, 이와 같은 아티팩트를 탐지하기 위한 방법을 개발하고자 했다. 해당 토큰들은 출력 단계에서 대략 10배 더 큰 norm을 가지며, 전체 시퀀스에서 약 2%만을 차지한다. 또한, 이러한 토큰들은 ViT의 중간 layer 부근에서 나타나며, 충분히 큰 규모의 transformer를 충분히 오랫동안 학습시켰을 때에만 등장한다. 특히, 이러한 outlier 토큰들은 주변 패치와 유사한 패치들에서 나타나는데, 이는 해당 패치들이 추가적인 정보를 거의 담고 있지 않음을 의미한다.

저자들은 outlier 토큰들이 어떤 정보를 담고 있는지 파악하기 위해 간단한 linear 모델을 사용하여 이를 평가하였다. 분석 결과, outlier 토큰은 일반 토큰에 비해 이미지 내 원래 위치나 해당 패치 내의 원래 픽셀에 관한 정보를 더 적게 담고 있는 것으로 나타났다. 이는 모델이 추론 과정에서 해당 패치들이 지닌 로컬 정보를 폐기한다는 점을 시사한다. 반면, outlier 패치만을 사용하여 이미지 classifier를 학습시킬 경우 다른 패치들을 사용했을 때보다 훨씬 높은 정확도를 보이는데, 이는 outlier 패치들이 이미지에 관한 글로벌 정보를 포함하고 있음을 암시한다. 즉, 모델은 유용한 정보가 거의 없는 패치를 식별하는 법을 학습하며, 해당 패치에 대응하는 토큰을 재활용하여 공간적 정보는 버리는 대신 이미지 전체의 글로벌 정보를 집약하는 것이다.

이러한 해석은 제한된 토큰 집합 내에서 연산을 수행할 수 있도록 하는 transformer 모델의 내부 메커니즘과 일치한다. 이 가설을 검증하기 위해 입력 이미지와 무관하게 **register**라고 부르는 추가 토큰을 토큰 시퀀스에 추가했다. 이러한 수정 사항을 적용한 모델과 적용하지 않은 모델을 각각 학습시킨 결과, outlier 토큰이 시퀀스에서 완전히 사라지는 것을 관찰했다. 결과적으로, dense prediction task에서 모델의 성능이 향상되었고, 생성된 feature map은 훨씬 더 부드러워졌다. 이러한 부드러운 feature map을 통해 앞서 언급한 LOST와 같은 방법을 업데이트된 모델에 적용할 수 있다.

## Method
대부분의 ViT는 attention map에서 아티팩트를 나타낸다. Unsupervised learning 기반의 [DINO](https://kimjy99.github.io/논문리뷰/dino) backbone은 로컬 feature의 품질과 attention map의 해석 가능성 측면에서 이전부터 좋은 평가를 받아왔다. 놀랍게도, 후속 모델인 [DINOv2](https://kimjy99.github.io/논문리뷰/dinov2)는 우수한 로컬 정보를 유지하고 있음에도 불구하고, attention map에서 바람직하지 않은 아티팩트를 보인다.

### 1. Artifacts in the local features of DINOv2
##### 아티팩트는 norm 값이 매우 큰 outlier 토큰을 의미한다.
아티팩트 패치와 일반 패치 사이의 중요한 차이점은 모델 출력 단계에서의 토큰 임베딩 norm 값에 있다. 아래 그림은 DINO와 DINOv2 모델의 로컬 feature norm 값을 비교한 결과이다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig3.webp" | relative_url}}' width="83%"></center>
<br>
아티팩트 패치의 norm 값이 다른 패치들에 비해 훨씬 크다는 것을 명확히 알 수 있다. 또한 소규모 이미지 데이터셋에 대한 feature norm 값의 분포가 뚜렷한 bimodal distribution을 보인다.

이를 바탕으로 간단한 기준을 설정할 수 있다. 저자들은 norm 값이 150을 초과하는 토큰을 high-norm 토큰으로 정의하고, 일반 토큰과 비교하여 이들의 특성을 분석하였다. 이렇게 임의로 설정한 threshold는 모델에 따라 달라질 수 있다.

##### 대규모 모델을 학습시키는 과정에서 outlier가 나타난다.
다음은 40개의 layer들로 구성된 DINOv2 ViT-g 모델에 대한 high-norm 토큰 분석 결과이다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig4.webp" | relative_url}}' width="82%"></center>

1. Norm 값이 매우 큰 이러한 outlier 패치들은 대략 15번째 layer를 기점으로 다른 패치들과 구분되기 시작한다.
2. DINOv2 학습 과정에 따른 norm 값의 분포를 살펴보면, 이러한 outlier는 전체 학습 기간의 3분의 1이 지난 시점부터 나타나기 시작한다.
3. 다양한 크기의 모델들을 분석해 보면, 가장 큰 세 가지 모델에서만 이러한 outlier가 관찰된다.

##### High-norm 토큰은 패치 정보가 중복되는 위치에 나타난다.
저자들은 ViT의 초기 단계인 patch embedding layer 직후에서, high-norm 토큰들과 그 주변 4개 토큰 간의 코사인 유사도를 측정했다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig5a.webp" | relative_url}}' width="27%"></center>
<br>
그 결과, high-norm 토큰들은 주변 패치와 매우 유사한 패치들에서 발견됨을 알 수 있다. 이는 해당 패치들에 중복된 정보가 포함되어 있음을 시사하며, 모델이 이 정보들을 제거하더라도 이미지 표현의 품질은 저하되지 않을 수 있음을 의미한다. 이는 이러한 토큰들이 주로 균일한 배경 영역에서 나타난다는 정성적 관찰 결과와도 일치한다.

##### High-norm 토큰은 로컬 정보를 거의 담고 있지 않다.
High-norm 토큰의 특성을 더 잘 파악하기 위해, 저자들은 패치 임베딩에 linear probing을 하여 위치 예측과 픽셀 재구성이라는 두 가지 task를 수행하였다. 각 task에 대해 패치 임베딩을 입력으로 사용하는 linear 모델을 학습시키고, 해당 모델의 성능을 측정하였다. 또한, high-norm 토큰을 사용했을 때의 성능과 그렇지 않은 토큰을 사용했을 때의 성능을 비교함으로써, high-norm 토큰이 일반적인 토큰과는 다른 정보를 담고 있는지 확인하고자 하였다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig5b.webp" | relative_url}}' width="45%"></center>
<br>
실험 결과, high-norm 토큰들은 다른 토큰들에 비해 두 task의 예측 정확도가 모두 낮았다. 이는 해당 토큰들이 이미지 내 자신의 위치에 관한 정보를 더 적게 담고 있음을 시사한다. 또한 high-norm 토큰들이 이미지를 재구성하는 데 필요한 정보를 다른 토큰들보다 더 적게 포함하고 있음을 시사한다.

##### 아티팩트는 글로벌 정보를 담고 있다.
High-norm 토큰들에 글로벌 정보가 어느 정도 포함되어 있는지 평가하기 위해, 저자들은 표준 이미지 표현 학습 벤치마크를 사용하여 이를 검증하고자 하였다. Image classification 데이터셋에 포함된 각 이미지를 DINOv2-g 모델에 통과시켜 패치 임베딩을 추출한다. 이 임베딩들 중에서 high-norm 토큰 또는 일반적인 토큰 중 하나를 무작위로 선택하여, 이를 해당 이미지의 표현으로 간주한다. 이후, 이 표현을 바탕으로 이미지 클래스를 예측하는 logistic regression classifier를 학습시키고 그 정확도를 측정하였다.

<center><img src='{{"/assets/img/vit-register/vit-register-table1.webp" | relative_url}}' width="73%"></center>
<br>
실험 결과, high-norm 토큰들이 다른 토큰들에 비해 훨씬 더 높은 정확도를 보였다. 이는 outlier 토큰들이 다른 패치 토큰들보다 더 많은 글로벌 정보를 포함하고 있음을 시사한다.

### 2. Hypothesis and remediation
이러한 관찰을 바탕으로, 저자들은 다음과 같은 가설을 제시하였다.

> 충분히 학습된 대규모 모델은 중복 토큰을 식별하는 법을 배우며, 이를 글로벌 정보를 저장, 처리 및 검색하기 위한 공간으로 활용한다. 

이러한 동작 자체가 반드시 나쁜 것은 아니지만, 그것이 패치 토큰 내부에서 일어난다는 점은 바람직하지 않다. 실제로 이는 모델이 로컬 패치 정보를 폐기하게 만들며, 결과적으로 dense prediction task에서 성능 저하를 초래할 가능성이 있다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig6.webp" | relative_url}}' width="65%"></center>
<br>
따라서 저자들은 모델이 register로 사용할 수 있도록 시퀀스에 새로운 토큰을 명시적으로 추가하는 간단한 해결책을 제안하였다. Register 토큰은 patch embedding layer 이후에 학습 가능한 값을 가지며, [CLS] 토큰과 유사하게 추가된다. ViT의 마지막 단계에서 register 토큰은 제거되고, [CLS] 토큰과 패치 토큰은 평소처럼 이미지 표현으로 사용된다.

이 메커니즘은 NLP 분야의 번역 task를 개선하는 [Memory Transformer](https://arxiv.org/abs/2006.11527)에서 처음 제안되었다. 흥미롭게도, 이 메커니즘은 ViT에 자연스러운 정당성을 부여하고, 기존에 존재했던 해석 가능성 및 성능 문제를 해결한다.

저자들은 다양한 모델에서 아티팩트가 나타나게 된 원인이 되는 학습의 구체적인 측면을 완전히 규명하지는 못했다. 사전 학습 패러다임이 어느 정도 영향을 미치는 것으로 보이는데, 이는 OpenCLIP과 DeiT-III 모델에서 B와 L 모두 outlier가 관찰된다는 점을 통해 알 수 있다. 그러나 모델 크기와 학습 기간 또한 중요한 역할을 한다.

## Experiments
### 1. Evaluation of the proposed solution
다음은 register 토큰 유무에 따른 출력 norm 분포를 비교한 결과이다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig7.webp" | relative_url}}' width="80%"></center>
<br>
다음은 register 토큰 유무에 따른 downstream 성능을 비교한 결과이다.

<center><img src='{{"/assets/img/vit-register/vit-register-table2.webp" | relative_url}}' width="70%"></center>
<br>
다음은 사용된 register 토큰 수에 대한 ablation 결과이다. (DINOv2)

<center><img src='{{"/assets/img/vit-register/vit-register-fig8.webp" | relative_url}}' width="82%"></center>

### 2. Object discovery
다음은 [LOST](https://arxiv.org/abs/2109.14279)를 사용하였을 때 register 토큰 유무에 따른 unsupervised object discovery 성능을 비교한 결과이다.

<center><img src='{{"/assets/img/vit-register/vit-register-table3.webp" | relative_url}}' width="45%"></center>

### 3. Qualitative evaluation of registers
다음은 [CLS] 토큰과 register 토큰의 attention map을 시각적으로 비교한 예시이다.

<center><img src='{{"/assets/img/vit-register/vit-register-fig9.webp" | relative_url}}' width="90%"></center>