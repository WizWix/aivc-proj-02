import torch
import time
import os
import psutil
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
from tqdm import tqdm
import warnings

# 경고 메시지 무시
warnings.filterwarnings("ignore")


def get_memory_usage():
    """현재 프로세스의 메모리 사용량을 MB 단위로 반환"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def is_cat_or_dog(label):
    """ImageNet 라벨을 고양이(0) 또는 개(1)로 매핑. 매핑 실패 시 -1 반환."""
    cat_keywords = [
        "cat",
        "tabby",
        "tiger cat",
        "persian cat",
        "siamese cat",
        "egyptian cat",
    ]
    dog_keywords = [
        "dog",
        "terrier",
        "retriever",
        "spaniel",
        "shepherd",
        "hound",
        "poodle",
        "collie",
        "pug",
        "beagle",
    ]

    label = label.lower()
    for kw in cat_keywords:
        if kw in label:
            return 0  # Cat
    for kw in dog_keywords:
        if kw in label:
            return 1  # Dog
    return -1  # Other


def evaluate_model(model_name, dataset_path):
    print(f"\n[{model_name}] 평가 시작...")

    # 모델 로드 전 메모리 측정
    start_mem = get_memory_usage()

    # 프로세서 및 모델 로드
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
    except Exception as e:
        print(f"모델 로드 중 오류 발생: {e}")
        return None

    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # 모델 로드 후 메모리 측정
    after_load_mem = get_memory_usage()
    model_mem = after_load_mem - start_mem

    y_true = []
    y_pred = []
    inference_times = []

    # 데이터 구조: dataset_path/cats, dataset_path/dogs
    categories = {"cat": 0, "dog": 1}

    processed_count = 0
    for category, label_id in categories.items():
        cat_dir = os.path.join(dataset_path, category)
        if not os.path.exists(cat_dir):
            print(f"경고: {cat_dir} 경로가 존재하지 않습니다.")
            continue

        files = [
            f
            for f in os.listdir(cat_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not files:
            continue

        print(f" - {category} 이미지 {len(files)}장 처리 중...")

        for f in tqdm(files):
            img_path = os.path.join(cat_dir, f)
            try:
                image = Image.open(img_path).convert("RGB")

                # 전처리
                inputs = processor(images=image, return_tensors="pt").to(device)

                # 추론 및 시간 측정
                start_time = time.time()
                with torch.no_grad():
                    outputs = model(**inputs)
                end_time = time.time()

                inference_times.append((end_time - start_time) * 1000)  # ms

                # 결과 해석 (ImageNet 1k 라벨 매핑)
                logits = outputs.logits
                predicted_class_idx = logits.argmax(-1).item()
                predicted_label = model.config.id2label[predicted_class_idx]

                pred_id = is_cat_or_dog(predicted_label)
                if pred_id == -1:
                    # 매핑 실패 시 틀린 것으로 간주하거나 기본값 설정 (여기서는 틀린 것으로 간주)
                    pred_id = 1 - label_id

                y_pred.append(pred_id)
                y_true.append(label_id)
                processed_count += 1

            except Exception as e:
                print(f"파일 처리 실패 ({f}): {e}")

    if processed_count == 0:
        print("평가할 이미지가 없습니다.")
        return None

    # 메트릭 계산
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    avg_speed = np.mean(inference_times)

    print(
        f"[{model_name}] 결과: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}, Speed={avg_speed:.2f}ms/img, Mem={model_mem:.2f}MB"
    )
    print(f"Confusion Matrix:\n{cm}")

    return {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "speed": avg_speed,
        "memory": model_mem,
    }


if __name__ == "__main__":
    candidate_models = [
        "models/regnet-y-004",
        "models/efficientnet-b0",
        "models/deit-tiny-distilled-patch16-224",
    ]

    # 데이터셋 경로 (Kaggle 데이터를 해당 경로에 압축 해제하거나 샘플 데이터를 사용하세요)
    # 현재 환경에서는 sample 이미지를 생성하여 data/test에 배치해 두었습니다.
    data_path = "data/test"

    if not os.path.exists(data_path):
        os.makedirs(os.path.join(data_path, "cat"), exist_ok=True)
        os.makedirs(os.path.join(data_path, "dog"), exist_ok=True)
        print(
            f"'{data_path}' 디렉토리가 생성되었습니다. 이미지를 분류별 폴더에 넣어주세요."
        )

    results = []
    for m_name in candidate_models:
        res = evaluate_model(m_name, data_path)
        if res:
            results.append(res)

    # 최종 결과 요약 출력
    if results:
        print("\n" + "=" * 105)
        print(
            f"{'Model Name':<45} | {'Acc':<6} | {'Prec':<6} | {'Rec':<6} | {'F1':<6} | {'Speed':<10} | {'Memory'}"
        )
        print("-" * 105)
        for r in results:
            print(
                f"{r['model']:<45} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['speed']:>7.2f} ms | {r['memory']:>6.2f} MB"
            )
        print("=" * 105)
    else:
        print("\n평가 결과를 생성하지 못했습니다. 데이터를 확인해 주세요.")
