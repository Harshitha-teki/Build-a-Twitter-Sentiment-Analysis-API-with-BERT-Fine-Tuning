import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import argparse
import os

def batch_predict(input_file, output_file, model_path):
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    df = pd.read_csv(input_file)
    if 'text' not in df.columns:
        raise ValueError("CSV must contain a 'text' column")

    results = []
    print("Running predictions...")
    
    for text in df['text']:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
        
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(probs, dim=1)
        
        sentiment = "positive" if predicted_class.item() == 1 else "negative"
        results.append({"predicted_sentiment": sentiment, "confidence": round(float(confidence.item()), 4)})

    res_df = pd.concat([df, pd.DataFrame(results)], axis=1)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    res_df.to_csv(output_file, index=False)
    print(f"Saved results to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", default="data/unseen/predict_data.csv")
    parser.add_argument("--output-file", default="results/predictions.csv")
    parser.add_argument("--model-path", default="model_output")
    args = parser.parse_args()
    
    batch_predict(args.input_file, args.output_file, args.model_path)