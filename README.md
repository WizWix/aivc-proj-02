# 🐾 Dogs vs Cats Classifier (개와 고양이 이미지 분류 서비스)

Hugging Face의 이미지 분류 모델(Transformers)을 활용하여 사용자가 업로드한 이미지가 **개**인지 **고양이**인지 판별하는 웹 서비스 프로젝트입니다.

> [!NOTE]
> 본 프로젝트는 현재 개발 진행 중(WIP)인 프로젝트로, 모델 성능 평가 및 기본 API 구현이 완료된 상태입니다.

---

## 🚀 주요 기능

- **실시간 이미지 분류**: 사용자가 업로드한 이미지를 분석하여 개 또는 고양이 여부를 판별합니다.
- **경량 모델 활용**: GitHub 저장소 및 서비스 효율성을 위해 50MB 이하의 경량 오픈소스 모델을 사용합니다.
- **모델 성능 비교**: RegNet, EfficientNet, DeiT 등 다양한 모델의 성능을 비교 분석하여 최적의 모델을 선정합니다.
- **로컬 추론 지원**: 모델을 로컬에 다운로드하여 외부 API 호출 없이 독립적으로 실행 가능합니다.

## 🛠 기술 스택

- **Backend**: Python, FastAPI, Uvicorn
- **AI/ML**: PyTorch, Hugging Face Transformers, Scikit-learn
- **Frontend**: HTML5, Vanilla CSS, JavaScript (Modern UI with Glassmorphism)
- **Data Analysis**: Pillow, NumPy, tqdm, psutil

## 📁 프로젝트 구조

```text
.
├── data/               # 평가용 데이터셋 (cats/dogs 하위 디렉토리 필요)
├── models/             # 로컬에 저장된 학습 모델 파일
├── templates/          # 웹 UI 템플릿 (index.html)
├── main.py             # FastAPI 서비스 실행 엔트리포인트
├── download_models.py  # 모델 다운로드 및 로컬 저장 스크립트
├── evaluate_models.py  # 모델 성능 측정 및 비교 스크립트
├── RESEARCH.md         # 모델 선정 과정 및 실험 결과 보고서
└── requirements.txt    # 의존성 패키지 목록
```

## ⚙️ 설치 및 실행 방법

### 1. 가상환경 설정 및 패키지 설치
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 모델 다운로드
최초 실행 시, 실험에 필요한 모델들을 로컬에 저장해야 합니다.
```bash
python download_models.py
```

### 3. 서비스 실행
```bash
python main.py
```
실행 후 브라우저에서 `http://localhost:8000`에 접속하여 서비스를 이용할 수 있습니다.

### 4. 모델 평가 (선택 사항)
`data/test/cat` 및 `data/test/dog` 폴더에 이미지를 배치한 후 성능을 측정할 수 있습니다.
```bash
python evaluate_models.py
```

## 📊 실험 결과 요약

`RESEARCH.md`의 분석 결과에 따르면, 다음과 같은 성능 지표를 확인했습니다.

| 모델명 | Accuracy | Speed (Inference) | Memory Usage |
| :--- | :---: | :---: | :---: |
| **EfficientNet-B0** | **0.7040** | 24.57ms | 1.16MB |
| RegNet-Y-004 | 0.6670 | 20.53ms | 7.21MB |
| DeiT-Tiny | 0.6738 | **17.98ms** | **0.45MB** |

*현재 `main.py`는 테스트를 위해 **DeiT-Tiny** 모델을 사용 중이며, 향후 **EfficientNet-B0**로 정식 교체될 예정입니다.*

---

## 📝 향후 계획 (TODO)

- [ ] `main.py`의 기본 모델을 최종 선정된 EfficientNet-B0로 변경
- [ ] 더 많은 데이터를 활용한 모델 미세 조정(Fine-tuning)
- [ ] 결과 페이지 UI 개선 (차트 추가 등)
- [ ] Docker 기반 배포 환경 구축
