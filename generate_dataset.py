"""
Dataset Generation Script for Crop Recommendation System
This script generates a synthetic dataset for crop prediction based on soil and weather conditions.
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Define crop types and their optimal conditions
crops_data = {
    'rice': {
        'N': (80, 120), 'P': (50, 100), 'K': (50, 100),
        'temperature': (20, 30), 'humidity': (80, 90), 'ph': (5.5, 7.0), 'rainfall': (150, 300)
    },
    'maize': {
        'N': (100, 150), 'P': (50, 100), 'K': (50, 100),
        'temperature': (18, 27), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'chickpea': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (15, 25), 'humidity': (40, 70), 'ph': (6.0, 7.5), 'rainfall': (40, 80)
    },
    'kidneybeans': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (20, 30), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 100)
    },
    'pigeonpeas': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (20, 30), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (60, 120)
    },
    'mothbeans': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (25, 35), 'humidity': (40, 70), 'ph': (6.0, 7.5), 'rainfall': (30, 80)
    },
    'mungbean': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (25, 35), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 100)
    },
    'blackgram': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (25, 35), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 100)
    },
    'lentil': {
        'N': (20, 50), 'P': (20, 50), 'K': (20, 50),
        'temperature': (15, 25), 'humidity': (40, 70), 'ph': (6.0, 7.5), 'rainfall': (40, 80)
    },
    'pomegranate': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (20, 30), 'humidity': (50, 70), 'ph': (5.5, 7.0), 'rainfall': (50, 150)
    },
    'banana': {
        'N': (100, 150), 'P': (50, 100), 'K': (100, 200),
        'temperature': (25, 35), 'humidity': (60, 90), 'ph': (5.5, 7.0), 'rainfall': (100, 250)
    },
    'mango': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (50, 80), 'ph': (5.5, 7.0), 'rainfall': (100, 200)
    },
    'grapes': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (15, 25), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'watermelon': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'muskmelon': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'apple': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (10, 20), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'orange': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (20, 30), 'humidity': (50, 80), 'ph': (5.5, 7.0), 'rainfall': (100, 200)
    },
    'papaya': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (60, 90), 'ph': (5.5, 7.0), 'rainfall': (100, 250)
    },
    'coconut': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (60, 90), 'ph': (5.5, 7.0), 'rainfall': (150, 300)
    },
    'cotton': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (20, 30), 'humidity': (50, 80), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'jute': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (25, 35), 'humidity': (60, 90), 'ph': (6.0, 7.5), 'rainfall': (150, 300)
    },
    'coffee': {
        'N': (50, 100), 'P': (50, 100), 'K': (50, 100),
        'temperature': (15, 25), 'humidity': (60, 90), 'ph': (5.5, 7.0), 'rainfall': (150, 300)
    }
}

def generate_crop_data(crop_name, conditions, num_samples=100):
    """Generate synthetic data for a specific crop"""
    data = []
    for _ in range(num_samples):
        # Generate values around optimal conditions with some variance
        N = np.random.normal(
            np.mean(conditions['N']), 
            (conditions['N'][1] - conditions['N'][0]) / 4
        )
        P = np.random.normal(
            np.mean(conditions['P']), 
            (conditions['P'][1] - conditions['P'][0]) / 4
        )
        K = np.random.normal(
            np.mean(conditions['K']), 
            (conditions['K'][1] - conditions['K'][0]) / 4
        )
        temperature = np.random.normal(
            np.mean(conditions['temperature']), 
            (conditions['temperature'][1] - conditions['temperature'][0]) / 4
        )
        humidity = np.random.normal(
            np.mean(conditions['humidity']), 
            (conditions['humidity'][1] - conditions['humidity'][0]) / 4
        )
        ph = np.random.normal(
            np.mean(conditions['ph']), 
            (conditions['ph'][1] - conditions['ph'][0]) / 4
        )
        rainfall = np.random.normal(
            np.mean(conditions['rainfall']), 
            (conditions['rainfall'][1] - conditions['rainfall'][0]) / 4
        )
        
        # Ensure values are within reasonable bounds
        N = max(0, min(200, N))
        P = max(0, min(200, P))
        K = max(0, min(200, K))
        temperature = max(0, min(50, temperature))
        humidity = max(0, min(100, humidity))
        ph = max(3.5, min(9.0, ph))
        rainfall = max(0, min(400, rainfall))
        
        data.append({
            'N': round(N, 2),
            'P': round(P, 2),
            'K': round(K, 2),
            'temperature': round(temperature, 2),
            'humidity': round(humidity, 2),
            'ph': round(ph, 2),
            'rainfall': round(rainfall, 2),
            'label': crop_name
        })
    
    return data

# Generate dataset
all_data = []
for crop, conditions in crops_data.items():
    all_data.extend(generate_crop_data(crop, conditions, num_samples=150))

# Add some noise/random samples
for _ in range(500):
    all_data.append({
        'N': np.random.uniform(0, 200),
        'P': np.random.uniform(0, 200),
        'K': np.random.uniform(0, 200),
        'temperature': np.random.uniform(0, 50),
        'humidity': np.random.uniform(0, 100),
        'ph': np.random.uniform(3.5, 9.0),
        'rainfall': np.random.uniform(0, 400),
        'label': np.random.choice(list(crops_data.keys()))
    })

# Create DataFrame
df = pd.DataFrame(all_data)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
import os
os.makedirs('data', exist_ok=True)
df.to_csv('data/crop_recommendation_dataset.csv', index=False)
print(f"Dataset generated successfully!")
print(f"Shape: {df.shape}")
print(f"\nCrop distribution:")
print(df['label'].value_counts())
print(f"\nFirst few rows:")
print(df.head())
print(f"\nDataset statistics:")
print(df.describe())


