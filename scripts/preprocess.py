import os
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def preprocess():
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    df = pd.DataFrame(dataset['train'])
    
    # Cleaning: Simple whitespace removal
    df['text'] = df['text'].str.replace(r'<br />', ' ', regex=True).str.strip()
    
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    os.makedirs('data/processed', exist_ok=True)
    train_df.to_csv('data/processed/train.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    print("Preprocessing complete. Files saved to data/processed/")

if __name__ == "__main__":
    preprocess()