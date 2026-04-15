"""
Crop Recommendation Model Training Script
This script trains a machine learning model to recommend crops based on soil and weather conditions.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load the crop recommendation dataset"""
    try:
        df = pd.read_csv('data/crop_recommendation_dataset.csv')
        return df
    except FileNotFoundError:
        print("Dataset not found! Please run generate_dataset.py first.")
        return None

def preprocess_data(df):
    """Preprocess the data for training"""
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
    
    return X, y

def train_model(X, y):
    """Train the Random Forest model"""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize and train the model
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return model, X_test, y_test, y_pred

def save_model(model):
    """Save the trained model"""
    import os
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/crop_recommendation_model.pkl')
    print("\nModel saved as 'models/crop_recommendation_model.pkl'")

def main():
    """Main function"""
    print("=" * 60)
    print("Crop Recommendation Model Training")
    print("=" * 60)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    print(f"\nDataset loaded: {df.shape}")
    print(f"Number of unique crops: {df['label'].nunique()}")
    print(f"Crops: {', '.join(df['label'].unique())}")
    
    # Preprocess data
    X, y = preprocess_data(df)
    print(f"\nFeatures: {list(X.columns)}")
    
    # Train model
    model, X_test, y_test, y_pred = train_model(X, y)
    
    # Save model
    save_model(model)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()


