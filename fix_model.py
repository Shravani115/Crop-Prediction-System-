"""
Script to fix and retrain the crop prediction model
This ensures the model is saved correctly using joblib
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("=" * 60)
    print("Crop Prediction Model - Fix and Retrain")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = 'data/crop_recommendation_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"\n❌ Dataset not found at {dataset_path}")
        print("Please run generate_dataset.py first to create the dataset.")
        return
    
    # Load data
    print(f"\n📊 Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    print(f"✅ Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")
    
    # Prepare data
    print("\n🔧 Preparing data...")
    # Create engineered features (same as notebook)
    df = df.copy()
    df['N_P_ratio'] = df['N'] / (df['P'] + 1)  # Add 1 to avoid division by zero
    df['N_K_ratio'] = df['N'] / (df['K'] + 1)
    df['P_K_ratio'] = df['P'] / (df['K'] + 1)
    df['total_nutrients'] = df['N'] + df['P'] + df['K']
    df['temp_humidity'] = df['temperature'] * df['humidity'] / 100
    
    # Select features (same as notebook)
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
                    'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'total_nutrients', 'temp_humidity']
    X = df[feature_cols]
    y = df['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Training set: {X_train.shape[0]} samples")
    print(f"✅ Test set: {X_test.shape[0]} samples")
    
    # Train model
    print("\n🌱 Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("✅ Model trained successfully!")
    
    # Evaluate
    print("\n📈 Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Save model
    print("\n💾 Saving model...")
    os.makedirs('models', exist_ok=True)
    
    # Remove old model files if they exist
    old_files = [
        'models/crop_recommendation_model.pkl',
        'crop_recommendation_model.pkl'
    ]
    for file in old_files:
        if os.path.exists(file):
            try:
                os.remove(file)
                print(f"🗑️  Removed old model: {file}")
            except:
                pass
    
    # Save new model
    model_path = 'models/crop_recommendation_model.pkl'
    joblib.dump(model, model_path)
    print(f"✅ Model saved successfully to {model_path}")
    
    print("\n" + "=" * 60)
    print("✅ Model fixed and retrained successfully!")
    print("=" * 60)
    print("\nYou can now run the Streamlit app:")
    print("  streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()

