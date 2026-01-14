"""
Setup script for AI/ML Model
Checks dependencies and trains the model if needed
"""

import sys
import subprocess

def check_dependencies():
    """Check if required ML dependencies are installed"""
    required_packages = {
        'sklearn': 'scikit-learn',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'joblib': 'joblib'
    }
    
    missing = []
    for module, package in required_packages.items():
        try:
            __import__(module)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [MISSING] {package}")
            missing.append(package)
    
    return missing

def install_dependencies(missing):
    """Install missing dependencies"""
    if missing:
        print(f"\nInstalling missing packages: {', '.join(missing)}")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("\n[SUCCESS] All dependencies installed!")
            return True
        except subprocess.CalledProcessError:
            print("\n[ERROR] Failed to install dependencies. Please install manually:")
            print(f"  pip install {' '.join(missing)}")
            return False
    return True

def check_model():
    """Check if ML model exists"""
    import os
    if os.path.exists("blood_test_ml_model.pkl"):
        print("\n[OK] ML model found: blood_test_ml_model.pkl")
        return True
    else:
        print("\n[MISSING] ML model not found. Need to train.")
        return False

def train_model():
    """Train the ML model"""
    print("\n" + "="*80)
    print("TRAINING AI MODEL")
    print("="*80)
    try:
        from train_model import main as train_main
        train_main()
        return True
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        return False

def main():
    print("="*80)
    print("BLOOD TEST ANALYZER - AI MODEL SETUP")
    print("="*80)
    
    print("\n[1/3] Checking dependencies...")
    missing = check_dependencies()
    
    if missing:
        print("\n[2/3] Installing dependencies...")
        if not install_dependencies(missing):
            print("\n[FAILED] Please install dependencies manually and run again.")
            return
    else:
        print("\n[2/3] All dependencies installed!")
    
    print("\n[3/3] Checking ML model...")
    if not check_model():
        print("\nTraining ML model...")
        if train_model():
            print("\n" + "="*80)
            print("[SUCCESS] AI Model is ready!")
            print("="*80)
            print("\nYou can now use the analyzer with ML predictions:")
            print("  python blood_test_analyzer.py")
            print("  streamlit run app.py")
        else:
            print("\n[FAILED] Model training failed.")
    else:
        print("\n" + "="*80)
        print("[SUCCESS] AI Model is ready!")
        print("="*80)
        print("\nThe analyzer will use ML predictions automatically.")

if __name__ == "__main__":
    main()




