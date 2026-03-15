# 개와 고양이 이미지 분류 모델 분석 및 선정 보고서

## 1. 문제 정의 및 목표

* **주제**: Image Classification을 이용한 개와 고양이 이미지 구분
* **목표**: 사용자가 업로드한 이미지가 '개'인지 '고양이'인지 높은 정확도로 분류하는 모델을 선정하고, 이를 웹 서비스에 통합함.
* **제약 사항**:
  * GitHub 저장소 용량 관리를 위해 모델 파일 크기를 **50MB 이하**로 제한함.
  * 오픈소스 모델만 사용하며 사유 모델(Proprietary Model)은 제외함.

## 2. 모델 선정 과정

### 2.1. 후보 모델군 탐색
Hugging Face의 Image Classification 모델 중 파일 크기와 ImageNet-1k 성능을 기준으로 3종의 경량 모델을 후보로 선정함.

| 모델 | Top-1 정확도 | 파라미터 (M) | 파일 크기 (MB) |
| --- | --- | --- | --- |
| [facebook/regnet-y-004](https://huggingface.co/facebook/regnet-y-004) | 75.47 | 5.29 | 20.17 |
| [google/efficientnet-b0](https://huggingface.co/google/efficientnet-b0) | 74.02 | 4.34 | 16.57 |
| [facebook/deit-tiny-distilled-patch16-224](https://huggingface.co/facebook/deit-tiny-distilled-patch16-224) | 72.99 | 5.91 | 22.55 |

### 2.2. 평가 데이터 및 메트릭
* **데이터셋**: Kaggle [Dogs vs. Cats](https://www.kaggle.com/competitions/dogs-vs-cats) 데이터셋 중 1,000장(고양이 500, 개 500) 샘플링.
* **평가 지표**: Accuracy, Precision, Recall, F1 Score, Confusion Matrix, 추론 속도(ms/img), 메모리 사용량.

## 3. 실험 결과 및 분석

### 3.1. 실험 환경
* **CPU**: Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz
* **GPU**: NVIDIA GeForce RTX 3050 (6 GB)
* **RAM**: 16.0GB

### 3.2. 성능 비교 결과
| 모델명 | Accuracy | Precision | Recall | F1 Score | 추론 속도 | 메모리 | Confusion Matrix (Cat/Dog) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **google/efficientnet-b0** | **0.7040** | **0.7853** | 0.5614 | **0.6547** | 24.57ms | 1.16MB | [[423, 77], [219, 281]] |
| facebook/regnet-y-004 | 0.6670 | 0.7177 | 0.5507 | 0.6232 | 20.53ms | 7.21MB | [[392, 108], [225, 275]] |
| facebook/deit-tiny-distilled | 0.6738 | 0.7262 | 0.5579 | 0.6310 | **17.98ms** | **0.45MB** | [[395, 105], [221, 279]] |

### 3.3. 결과 분석
1. **성능 우위**: `google/efficientnet-b0`가 가장 높은 정확도와 정밀도를 기록함. 개/고양이 분류 업무에서 가장 신뢰할 수 있는 예측력을 보여줌.
2. **효율 우위**: `facebook/deit-tiny-distilled` 모델은 압도적인 메모리 효율(0.45MB)과 가장 빠른 추론 속도를 보여줌. 
3. **한계점**: 모든 모델에서 실제 '개'를 '고양이'로 오분류하는 비중(낮은 Recall)이 공통적으로 나타남. 이는 ImageNet-1k 사전학습 모델의 특징으로 판단되며, 향후 특정 도메인 데이터로의 파인튜닝이 필요함.

## 4. 최종 모델 선정 및 계획

1. **최종 모델**: **`google/efficientnet-b0`**
   - **사유**: 웹 서비스 환경에서 1MB 남짓한 메모리 차이보다 3% 이상의 정확도 향상이 실질적인 사용자 경험에 더 큰 이점을 제공한다고 판단함.
2. **향후 계획**:
   - 선정된 모델을 기반으로 Python/Flask 이미지 분류 API 개발.
   - Recall 성능 보완을 위해 추가 학습 데이터 확보 및 미세 조정(Fine-tuning) 검토.