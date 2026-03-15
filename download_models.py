from transformers import AutoImageProcessor, AutoModelForImageClassification
import os

candidate_models = [
    "facebook/regnet-y-004",
    "google/efficientnet-b0",
    "facebook/deit-tiny-distilled-patch16-224"
]

base_dir = "models"
os.makedirs(base_dir, exist_ok=True)

for model_name in candidate_models:
    print(f"\n[{model_name}] 다운로드 시작...")
    
    # 로컬 저장 경로 설정 (슬래시를 언더바로 변경하거나 폴더 구조 유지)
    local_name = model_name.split('/')[-1]
    save_path = os.path.join(base_dir, local_name)
    
    if os.path.exists(save_path):
        print(f"이미 {save_path}에 모델이 존재합니다. 건너뜁니다.")
        continue
        
    # 모델 및 프로세서 다운로드
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    
    # 로컬에 저장
    processor.save_pretrained(save_path)
    model.save_pretrained(save_path)
    
    print(f"[{model_name}] -> {save_path} 저장 완료")

print("\n모든 모델 다운로드 및 로컬 저장 완료.")
