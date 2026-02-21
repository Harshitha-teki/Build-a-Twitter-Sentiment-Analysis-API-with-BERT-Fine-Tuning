import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1_score": f1, "precision": precision, "recall": recall}

def train():
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load processed data
    dataset = load_dataset('csv', data_files={'train': 'data/processed/train.csv', 'test': 'data/processed/test.csv'})
    
    # SPEED FIX: Use a shorter max_length (128 instead of 512) for much faster CPU training
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    print("Tokenizing datasets...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # SPEED FIX: Slicing the data BEFORE passing it to the Trainer
    print("Slicing datasets for speed...")
    train_dataset = tokenized_datasets["train"].shuffle(seed=42).select(range(400))
    test_dataset = tokenized_datasets["test"].shuffle(seed=42).select(range(100))
    
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # SPEED FIX: Optimized TrainingArguments for CPU
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,
        per_device_train_batch_size=16, # Increased batch size for CPU efficiency
        eval_strategy="epoch", 
        save_strategy="no",            # Don't save checkpoints mid-way
        logging_dir='./logs',
        use_cpu=True,                  # Ensure it focuses on CPU
        report_to="none"               # Skip external logging
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("Starting training (this should take ~5-10 minutes)...")
    trainer.train()
    
    # Save Artifacts
    os.makedirs('model_output', exist_ok=True)
    model.save_pretrained('model_output')
    tokenizer.save_pretrained('model_output')
    
    # Save Metrics (results/metrics.json)
    print("Evaluating...")
    metrics = trainer.evaluate()
    
    # Map metrics to match your mandatory requirements names
    final_metrics = {
        "accuracy": float(metrics.get("eval_accuracy", 0)),
        "f1_score": float(metrics.get("eval_f1_score", 0)),
        "precision": float(metrics.get("eval_precision", 0)),
        "recall": float(metrics.get("eval_recall", 0))
    }

    os.makedirs('results', exist_ok=True)
    with open('results/metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=4)

    # Save Run Summary (results/run_summary.json) for MLOps requirement
    run_summary = {
        "hyperparameters": {
            "model_name": model_name,
            "learning_rate": training_args.learning_rate,
            "batch_size": training_args.per_device_train_batch_size,
            "num_epochs": training_args.num_train_epochs
        },
        "final_metrics": {
            "accuracy": final_metrics["accuracy"],
            "f1_score": final_metrics["f1_score"]
        }
    }
    with open('results/run_summary.json', 'w') as f:
        json.dump(run_summary, f, indent=4)
    
    print("Training complete! Files saved in model_output/ and results/")

if __name__ == "__main__":
    train()