"""
Quick Start Script
This script runs the complete setup: generates dataset and trains the model.
"""

import subprocess
import sys
import os

def run_script(script_name):
    """Run a Python script and check for errors"""
    print(f"\n{'='*60}")
    print(f"Running {script_name}...")
    print('='*60)
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, 
                              text=True, 
                              check=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}:")
        print(e.stderr)
        return False

def main():
    """Main function to set up the project"""
    print("\n" + "="*60)
    print("🌾 Crop Prediction ML Project - Quick Start")
    print("="*60)
    
    # Check if dataset exists
    if not os.path.exists('crop_recommendation_dataset.csv'):
        print("\n📊 Step 1: Generating dataset...")
        if not run_script('generate_dataset.py'):
            print("\n❌ Failed to generate dataset. Exiting.")
            return
    else:
        print("\n✅ Dataset already exists. Skipping generation.")
    
    # Check if model exists
    if not os.path.exists('crop_recommendation_model.pkl'):
        print("\n🤖 Step 2: Training model...")
        if not run_script('train_model.py'):
            print("\n❌ Failed to train model. Exiting.")
            return
    else:
        print("\n✅ Model already exists. Skipping training.")
    
    print("\n" + "="*60)
    print("✅ Setup Complete!")
    print("="*60)
    print("\n🚀 To run the Streamlit app, use:")
    print("   streamlit run streamlit_app.py")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()


