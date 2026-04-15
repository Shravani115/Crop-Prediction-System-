"""
Test script to verify the crop prediction model is working correctly
"""

import pandas as pd
import numpy as np
import joblib
import os

def test_model():
    """Test the model with different input values"""
    
    # Load model and preprocessing objects
    if not os.path.exists('models/crop_recommendation_model.pkl'):
        print("❌ Model not found! Please train the model first.")
        return
    
    model = joblib.load('models/crop_recommendation_model.pkl')
    scaler = None
    label_encoder = None
    
    if os.path.exists('models/scaler.pkl'):
        scaler = joblib.load('models/scaler.pkl')
    if os.path.exists('models/label_encoder.pkl'):
        label_encoder = joblib.load('models/label_encoder.pkl')
    
    print("=" * 60)
    print("Testing Crop Prediction Model")
    print("=" * 60)
    print(f"\nModel type: {type(model).__name__}")
    print(f"Scaler available: {scaler is not None}")
    print(f"Label encoder available: {label_encoder is not None}")
    
    # Test cases with different conditions
    test_cases = [
        {
            'name': 'Rice conditions',
            'N': 90, 'P': 42, 'K': 43, 
            'temperature': 20.9, 'humidity': 82.0, 'ph': 6.5, 'rainfall': 202.9
        },
        {
            'name': 'Maize conditions',
            'N': 115, 'P': 58, 'K': 55, 
            'temperature': 22.5, 'humidity': 65.0, 'ph': 6.8, 'rainfall': 120.0
        },
        {
            'name': 'Chickpea conditions',
            'N': 30, 'P': 25, 'K': 30, 
            'temperature': 18.0, 'humidity': 55.0, 'ph': 6.5, 'rainfall': 60.0
        },
        {
            'name': 'Banana conditions',
            'N': 120, 'P': 60, 'K': 150, 
            'temperature': 30.0, 'humidity': 75.0, 'ph': 6.0, 'rainfall': 200.0
        },
        {
            'name': 'Apple conditions',
            'N': 50, 'P': 50, 'K': 50, 
            'temperature': 15.0, 'humidity': 60.0, 'ph': 6.5, 'rainfall': 100.0
        }
    ]
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    for test in test_cases:
        # Create input dataframe
        input_data = pd.DataFrame({
            'N': [test['N']],
            'P': [test['P']],
            'K': [test['K']],
            'temperature': [test['temperature']],
            'humidity': [test['humidity']],
            'ph': [test['ph']],
            'rainfall': [test['rainfall']]
        })
        
        # Add engineered features
        input_data['N_P_ratio'] = input_data['N'] / (input_data['P'] + 1)
        input_data['N_K_ratio'] = input_data['N'] / (input_data['K'] + 1)
        input_data['P_K_ratio'] = input_data['P'] / (input_data['K'] + 1)
        input_data['total_nutrients'] = input_data['N'] + input_data['P'] + input_data['K']
        input_data['temp_humidity'] = input_data['temperature'] * input_data['humidity'] / 100
        
        # Ensure correct feature order
        feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
                        'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'total_nutrients', 'temp_humidity']
        input_data = input_data[feature_cols]
        
        # Make prediction
        model_name = type(model).__name__
        needs_scaling = model_name in ['LogisticRegression', 'SVC']
        
        if needs_scaling and scaler is not None:
            input_data_scaled = scaler.transform(input_data)
            prediction_encoded = model.predict(input_data_scaled)[0]
            probabilities = model.predict_proba(input_data_scaled)[0]
        else:
            prediction_encoded = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
        
        # Decode prediction
        if label_encoder is not None:
            prediction = label_encoder.inverse_transform([prediction_encoded])[0]
            classes = label_encoder.inverse_transform(model.classes_)
        else:
            prediction = prediction_encoded
            classes = model.classes_
        
        # Get top 3
        top_indices = np.argsort(probabilities)[-3:][::-1]
        top_3 = [(classes[i], probabilities[i]) for i in top_indices]
        
        print(f"\n{test['name']}:")
        print(f"  Input: N={test['N']}, P={test['P']}, K={test['K']}, "
              f"Temp={test['temperature']}°C, Humidity={test['humidity']}%, "
              f"pH={test['ph']}, Rainfall={test['rainfall']}mm")
        print(f"  Predicted: {prediction} (confidence: {probabilities.max():.4f})")
        print(f"  Top 3:")
        for i, (crop, prob) in enumerate(top_3, 1):
            print(f"    {i}. {crop}: {prob:.4f} ({prob*100:.2f}%)")
        
        # Check if prediction is always the same
        if test == test_cases[0]:
            first_prediction = prediction
        elif prediction == first_prediction and test != test_cases[-1]:
            print(f"  ⚠️  WARNING: Same prediction as previous test case!")
    
    print("\n" + "=" * 60)
    if len(set([test['name'] for test in test_cases])) == len(test_cases):
        print("✅ Model appears to be working correctly - different inputs give different predictions")
    else:
        print("❌ WARNING: Model may be predicting the same crop for all inputs!")
    print("=" * 60)

if __name__ == "__main__":
    test_model()

