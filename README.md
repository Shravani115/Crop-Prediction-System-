# 🌾 Crop Prediction & Recommendation System

A machine learning-based crop recommendation system that suggests the best crops to grow based on soil and weather conditions. The system uses a Random Forest classifier and provides an interactive web interface built with Streamlit.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Details](#model-details)
- [Technologies Used](#technologies-used)

## ✨ Features

- **AI-Powered Recommendations**: Get crop recommendations based on 7 key parameters
- **Interactive Web Interface**: User-friendly Streamlit dashboard
- **Multiple Crop Support**: Recommends from 22 different crop types
- **Probability Scores**: See confidence scores for all crop predictions
- **Top 3 Recommendations**: Get the best 3 crop options for your conditions
- **Crop Information**: Learn about recommended crops including season and duration

## 📁 Project Structure

```
crop_prediction_ml_project/
│
├── data/
│   └── crop_recommendation_dataset.csv    # Main dataset (3800 records)
│
├── models/
│   ├── crop_recommendation_model.pkl      # Trained ML model
│   ├── scaler.pkl                          # Feature scaler (if needed)
│   └── label_encoder.pkl                   # Label encoder (if needed)
│
├── notebooks/
│   └── Crop_Prediction.ipynb              # Complete ML pipeline notebook
│
├── generate_dataset.py                     # Script to generate synthetic dataset
├── train_model.py                          # Script to train the ML model
├── streamlit_app.py                        # Streamlit web application
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation
└── PROJECT_REPORT.md                       # Detailed project report
```

## 🚀 Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd crop_prediction_ml_project
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### Step 1: Generate Dataset

First, generate the synthetic dataset for training:

```bash
python generate_dataset.py
```

This will create `data/crop_recommendation_dataset.csv` with sample data for 22 different crops.

### Step 2: Train the Model

**Option A: Using the Training Script**

Train the machine learning model:

```bash
python train_model.py
```

This will:
- Load the dataset
- Train a Random Forest classifier
- Evaluate the model performance
- Save the trained model as `models/crop_recommendation_model.pkl`

**Option B: Using the Jupyter Notebook (Recommended)**

For a complete analysis with visualizations:

```bash
jupyter notebook notebooks/Crop_Prediction.ipynb
```

The notebook includes:
- Complete data exploration and visualization
- Feature engineering
- Multiple model comparison
- Model evaluation with detailed metrics
- Feature importance analysis
- Sample predictions

### Step 3: Run the Streamlit App

Launch the web application:

```bash
streamlit run streamlit_app.py
```

The app will open in your default web browser at `http://localhost:8501`

### Using the Application

1. **Adjust Input Parameters** in the sidebar:
   - Nitrogen (N) - ppm
   - Phosphorus (P) - ppm
   - Potassium (K) - ppm
   - Temperature (°C)
   - Humidity (%)
   - pH Level
   - Rainfall (mm)

2. **Click "Get Crop Recommendation"** to see:
   - The recommended crop
   - Top 3 crop recommendations with probabilities
   - Information about the recommended crop
   - Probability scores for all crops

## 🔬 How It Works

### Input Features

The model uses 7 key features to make recommendations:

1. **Nitrogen (N)**: Essential for leaf growth and green color
2. **Phosphorus (P)**: Important for root development and flowering
3. **Potassium (K)**: Helps with overall plant health and disease resistance
4. **Temperature**: Average temperature in Celsius
5. **Humidity**: Relative humidity percentage
6. **pH Level**: Soil acidity/alkalinity (3.5-9.0)
7. **Rainfall**: Annual rainfall in millimeters

### Model Architecture

- **Algorithm**: Random Forest Classifier
- **Number of Trees**: 100
- **Max Depth**: 20
- **Training/Test Split**: 80/20

### Supported Crops

The system can recommend from 22 different crops:

**Cereals & Grains:**
- Rice, Maize

**Legumes:**
- Chickpea, Kidneybeans, Pigeonpeas, Mothbeans, Mungbean, Blackgram, Lentil

**Fruits:**
- Pomegranate, Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Coconut

**Cash Crops:**
- Cotton, Jute, Coffee

## 📊 Model Details

- **Accuracy**: Achieves 98% accuracy on test data
- **F1 Score**: 0.98 (weighted average)
- **Training Time**: ~2-3 seconds on standard hardware
- **Prediction Time**: <100ms per prediction
- **Models Evaluated**: Random Forest, Gradient Boosting, Decision Tree, Logistic Regression, SVM
- **Best Model**: Random Forest Classifier

## 📓 Jupyter Notebook

The notebook (`notebooks/Crop_Prediction.ipynb`) contains a complete machine learning pipeline:

1. **Data Exploration**: Understanding the dataset structure and distributions
2. **Data Preprocessing**: Cleaning and preparing data for modeling
3. **Feature Engineering**: Creating additional meaningful features
4. **Exploratory Data Analysis**: Visualizing patterns and relationships
5. **Model Training**: Training multiple ML models
6. **Model Evaluation**: Comparing model performance
7. **Model Selection**: Choosing the best model
8. **Feature Importance**: Understanding which features matter most
9. **Predictions**: Making crop recommendations

## 📄 Project Report

See `PROJECT_REPORT.md` for:
- Detailed methodology
- Complete results and analysis
- Implementation details
- Challenges and solutions
- Future enhancements

## 🛠 Technologies Used

- **Python 3.8+**: Programming language
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning library
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Random Forest**: Ensemble learning algorithm

## 📝 Notes

- The dataset is synthetic and generated based on optimal conditions for each crop
- For production use, consider training on real agricultural data
- The model can be improved by:
  - Using real-world datasets
  - Adding more features (soil type, elevation, etc.)
  - Implementing ensemble methods
  - Fine-tuning hyperparameters

## 🤝 Contributing

Feel free to contribute by:
- Adding more crop types
- Improving the dataset
- Enhancing the UI/UX
- Adding new features

## 📄 License

This project is open source and available for educational purposes.

---

**Happy Farming! 🌾**


