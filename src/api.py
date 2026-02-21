from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

app = FastAPI(title="BERT Sentiment API")

# Path where your training script saves the model
MODEL_PATH = os.getenv("MODEL_PATH", "./model_output")

# Global variables for model and tokenizer
model = None
tokenizer = None

@app.on_event("startup")
def load_model():
    global model, tokenizer
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval() # Set to evaluation mode

class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict(request: TextRequest):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    inputs = tokenizer(request.text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    confidence, predicted_class = torch.max(probs, dim=1)
    
    sentiment = "positive" if predicted_class.item() == 1 else "negative"
    return {
        "sentiment": sentiment, 
        "confidence": float(confidence.item())
    }