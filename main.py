from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
# from fastapi.staticfiles import StaticFiles
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import io
import uvicorn

app = FastAPI(title="Dogs vs Cats Classifier")

# 템플릿 설정
templates = Jinja2Templates(directory="templates")

# 모델 로드 (DeiT) - 로컬 경로 사용
MODEL_NAME = "models/deit-tiny-distilled-patch16-224"
print(f"Loading model: {MODEL_NAME}...")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def is_cat_or_dog(label):
    cat_keywords = ['cat', 'tabby', 'tiger cat', 'persian cat', 'siamese cat', 'egyptian cat']
    dog_keywords = ['dog', 'terrier', 'retriever', 'spaniel', 'shepherd', 'hound', 'poodle', 'collie', 'pug', 'beagle']
    
    label = label.lower()
    for kw in cat_keywords:
        if kw in label:
            return "고양이 (Cat)"
    for kw in dog_keywords:
        if kw in label:
            return "개 (Dog)"
    return f"기타 ({label})"

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # 전처리
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    # 추론
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    label = model.config.id2label[predicted_class_idx]
    
    result = is_cat_or_dog(label)
    confidence = torch.softmax(logits, dim=-1)[0][predicted_class_idx].item()
    
    return {
        "result": result,
        "label": label,
        "confidence": f"{confidence * 100:.2f}%"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
