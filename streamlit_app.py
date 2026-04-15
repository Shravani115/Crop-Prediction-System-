"""
Streamlit Web Application for Crop Recommendation System
This app provides an interactive interface for crop prediction based on soil and weather conditions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4CAF50;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #E8F5E9;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #4CAF50;
        margin-top: 2rem;
    }
    .feature-box {
        background-color: #F1F8E9;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model, scaler, and label encoder"""
    try:
        model = None
        scaler = None
        label_encoder = None
        
        # Try loading from models folder first
        if os.path.exists('models/crop_recommendation_model.pkl'):
            model = joblib.load('models/crop_recommendation_model.pkl')
            # Try to load scaler if it exists
            if os.path.exists('models/scaler.pkl'):
                scaler = joblib.load('models/scaler.pkl')
            # Try to load label encoder if it exists
            if os.path.exists('models/label_encoder.pkl'):
                label_encoder = joblib.load('models/label_encoder.pkl')
        # Fallback to root directory (for backward compatibility)
        elif os.path.exists('crop_recommendation_model.pkl'):
            model = joblib.load('crop_recommendation_model.pkl')
        
        if model is None:
            st.error("Model file not found! Please train the model first by running train_model.py or the Jupyter notebook")
            return None, None, None
        
        return model, scaler, label_encoder
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please retrain the model using the Jupyter notebook or train_model.py script.")
        return None, None, None

def get_crop_info(crop_name):
    """Get information about a specific crop"""
    crop_info = {
        'rice': {
            'description': 'Rice is a staple food crop that requires high humidity and rainfall.',
            'season': 'Kharif (Monsoon)',
            'duration': '90-150 days'
        },
        'maize': {
            'description': 'Maize is a versatile crop used for food, feed, and industrial purposes.',
            'season': 'Kharif/Rabi',
            'duration': '80-100 days'
        },
        'chickpea': {
            'description': 'Chickpea is a protein-rich legume crop.',
            'season': 'Rabi (Winter)',
            'duration': '90-120 days'
        },
        'kidneybeans': {
            'description': 'Kidney beans are nutritious legumes rich in protein and fiber.',
            'season': 'Kharif',
            'duration': '90-120 days'
        },
        'pigeonpeas': {
            'description': 'Pigeon peas are drought-resistant legumes.',
            'season': 'Kharif',
            'duration': '120-180 days'
        },
        'mothbeans': {
            'description': 'Moth beans are drought-tolerant legumes.',
            'season': 'Kharif',
            'duration': '60-90 days'
        },
        'mungbean': {
            'description': 'Mung beans are fast-growing legumes.',
            'season': 'Kharif/Rabi',
            'duration': '60-90 days'
        },
        'blackgram': {
            'description': 'Black gram is a protein-rich pulse crop.',
            'season': 'Kharif',
            'duration': '80-100 days'
        },
        'lentil': {
            'description': 'Lentils are nutritious legumes.',
            'season': 'Rabi',
            'duration': '80-100 days'
        },
        'pomegranate': {
            'description': 'Pomegranate is a fruit crop with high nutritional value.',
            'season': 'Perennial',
            'duration': '5-6 years to full production'
        },
        'banana': {
            'description': 'Banana is a tropical fruit crop.',
            'season': 'Perennial',
            'duration': '9-12 months'
        },
        'mango': {
            'description': 'Mango is the king of fruits.',
            'season': 'Perennial',
            'duration': '3-5 years to full production'
        },
        'grapes': {
            'description': 'Grapes are grown for fresh consumption and wine making.',
            'season': 'Perennial',
            'duration': '2-3 years to full production'
        },
        'watermelon': {
            'description': 'Watermelon is a refreshing summer fruit.',
            'season': 'Summer',
            'duration': '70-90 days'
        },
        'muskmelon': {
            'description': 'Muskmelon is a sweet summer fruit.',
            'season': 'Summer',
            'duration': '70-90 days'
        },
        'apple': {
            'description': 'Apple is a temperate fruit crop.',
            'season': 'Perennial',
            'duration': '3-5 years to full production'
        },
        'orange': {
            'description': 'Orange is a citrus fruit rich in Vitamin C.',
            'season': 'Perennial',
            'duration': '3-4 years to full production'
        },
        'papaya': {
            'description': 'Papaya is a tropical fruit with high nutritional value.',
            'season': 'Perennial',
            'duration': '6-9 months'
        },
        'coconut': {
            'description': 'Coconut is a versatile tropical crop.',
            'season': 'Perennial',
            'duration': '5-7 years to full production'
        },
        'cotton': {
            'description': 'Cotton is a fiber crop used in textile industry.',
            'season': 'Kharif',
            'duration': '150-180 days'
        },
        'jute': {
            'description': 'Jute is a natural fiber crop.',
            'season': 'Kharif',
            'duration': '120-150 days'
        },
        'coffee': {
            'description': 'Coffee is a cash crop grown in hilly regions.',
            'season': 'Perennial',
            'duration': '3-4 years to full production'
        }
    }
    return crop_info.get(crop_name.lower(), {
        'description': 'Information not available.',
        'season': 'N/A',
        'duration': 'N/A'
    })

def main():
    """Main application function"""
    # Header
    st.markdown('<p class="main-header">🌾 Crop Recommendation System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Get AI-powered crop recommendations based on your soil and weather conditions</p>', unsafe_allow_html=True)
    
    # Load model, scaler, and label encoder
    model, scaler, label_encoder = load_model()
    if model is None:
        st.stop()
    
    # Sidebar for input
    st.sidebar.header("📊 Input Parameters")
    st.sidebar.markdown("Enter the soil and weather conditions:")
    
    # Input fields
    N = st.sidebar.slider("Nitrogen (N) - ppm", 0, 200, 50, help="Nitrogen content in parts per million")
    P = st.sidebar.slider("Phosphorus (P) - ppm", 0, 200, 50, help="Phosphorus content in parts per million")
    K = st.sidebar.slider("Potassium (K) - ppm", 0, 200, 50, help="Potassium content in parts per million")
    temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 25.0, 0.1, help="Average temperature in Celsius")
    humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0, 0.1, help="Relative humidity percentage")
    ph = st.sidebar.slider("pH Level", 3.5, 9.0, 6.5, 0.1, help="Soil pH level (3.5-9.0)")
    rainfall = st.sidebar.slider("Rainfall (mm)", 0.0, 400.0, 100.0, 0.1, help="Annual rainfall in millimeters")
    
    # Create input dataframe with all features (including engineered features)
    input_data = pd.DataFrame({
        'N': [N],
        'P': [P],
        'K': [K],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall': [rainfall]
    })
    
    # Add engineered features (same as in the notebook)
    input_data['N_P_ratio'] = input_data['N'] / (input_data['P'] + 1)  # Add 1 to avoid division by zero
    input_data['N_K_ratio'] = input_data['N'] / (input_data['K'] + 1)
    input_data['P_K_ratio'] = input_data['P'] / (input_data['K'] + 1)
    input_data['total_nutrients'] = input_data['N'] + input_data['P'] + input_data['K']
    input_data['temp_humidity'] = input_data['temperature'] * input_data['humidity'] / 100
    
    # Ensure correct feature order (same as training)
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
                    'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'total_nutrients', 'temp_humidity']
    input_data = input_data[feature_cols]
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📋 Input Summary")
        st.markdown('<div class="feature-box">', unsafe_allow_html=True)
        
        # Display input values in a nice format
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        with metrics_col1:
            st.metric("Nitrogen (N)", f"{N} ppm")
            st.metric("Phosphorus (P)", f"{P} ppm")
        with metrics_col2:
            st.metric("Potassium (K)", f"{K} ppm")
            st.metric("Temperature", f"{temperature}°C")
        with metrics_col3:
            st.metric("Humidity", f"{humidity}%")
            st.metric("pH Level", f"{ph}")
        
        st.metric("Rainfall", f"{rainfall} mm")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Prediction button
        if st.button("🔮 Get Crop Recommendation", type="primary", use_container_width=True):
            try:
                # Check if model needs scaling (for Logistic Regression or SVM)
                model_name = type(model).__name__
                needs_scaling = model_name in ['LogisticRegression', 'SVC']
                
                # Apply scaling if needed and scaler is available
                if needs_scaling and scaler is not None:
                    input_data_scaled = scaler.transform(input_data)
                    prediction_encoded = model.predict(input_data_scaled)[0]
                    probabilities = model.predict_proba(input_data_scaled)[0]
                else:
                    # For tree-based models (Random Forest, etc.), no scaling needed
                    prediction_encoded = model.predict(input_data)[0]
                    probabilities = model.predict_proba(input_data)[0]
                
                classes_encoded = model.classes_
                
                # Decode predictions if label_encoder is available
                if label_encoder is not None:
                    prediction = label_encoder.inverse_transform([prediction_encoded])[0]
                    classes = label_encoder.inverse_transform(classes_encoded)
                else:
                    # Model was trained with string labels directly
                    prediction = prediction_encoded
                    classes = classes_encoded
                
                # Get top 3 predictions
                top_indices = np.argsort(probabilities)[-3:][::-1]
                top_crops = [(classes[i], probabilities[i]) for i in top_indices]
                
                # Debug info (can be removed later)
                with st.expander("🔍 Debug Information"):
                    st.write(f"Model type: {model_name}")
                    st.write(f"Needs scaling: {needs_scaling}")
                    st.write(f"Scaler available: {scaler is not None}")
                    st.write(f"Input shape: {input_data.shape}")
                    st.write(f"Features: {list(input_data.columns)}")
                    st.write(f"Raw prediction (encoded): {prediction_encoded}")
                    st.write(f"Max probability: {probabilities.max():.4f}")
                    st.write(f"Predicted crop: {prediction}")
                    st.write(f"Top 3 probabilities: {[f'{classes[i]}: {probabilities[i]:.4f}' for i in top_indices]}")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.write(f"Input data:\n{input_data}")
                st.write(f"Model type: {type(model)}")
                import traceback
                st.code(traceback.format_exc())
                raise
            
            # Display results
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.success(f"🎯 **Recommended Crop: {prediction.upper()}**")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Store in session state for display in col2
            st.session_state.prediction = prediction
            st.session_state.top_crops = top_crops
            st.session_state.probabilities = dict(zip(classes, probabilities))
    
    with col2:
        st.header("📊 Results")
        
        if 'prediction' in st.session_state:
            # Display recommended crop info
            crop_info = get_crop_info(st.session_state.prediction)
            
            st.subheader(f"🌱 {st.session_state.prediction.upper()}")
            st.info(crop_info['description'])
            st.write(f"**Season:** {crop_info['season']}")
            st.write(f"**Duration:** {crop_info['duration']}")
            
            # Display top 3 recommendations
            st.subheader("🏆 Top 3 Recommendations")
            for i, (crop, prob) in enumerate(st.session_state.top_crops, 1):
                st.progress(prob, text=f"{i}. {crop.upper()} ({prob*100:.1f}%)")
    
    # Additional information section
    if 'probabilities' in st.session_state:
        st.markdown("---")
        st.header("📈 All Crop Probabilities")
        
        # Create a dataframe for better visualization
        prob_df = pd.DataFrame({
            'Crop': list(st.session_state.probabilities.keys()),
            'Probability': [p * 100 for p in st.session_state.probabilities.values()]
        }).sort_values('Probability', ascending=False)
        
        # Display as bar chart
        st.bar_chart(prob_df.set_index('Crop'))
        
        # Display as table
        st.dataframe(prob_df.style.highlight_max(axis=0, subset=['Probability']), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🌾 Crop Recommendation System | Powered by Machine Learning</p>
        <p>Enter your soil and weather conditions to get personalized crop recommendations</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()


