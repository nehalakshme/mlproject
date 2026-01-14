"""
Setup script for X-Ray AI Model
Checks dependencies and trains the model
"""

import sys
import subprocess
import os

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = {
        'tensorflow': 'tensorflow',
        'PIL': 'Pillow',
        'sklearn': 'scikit-learn',
        'numpy': 'numpy'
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
    """Check if X-Ray model exists"""
    if os.path.exists("xray_model.h5") and os.path.exists("xray_model_config.json"):
        print("\n[OK] X-Ray model found")
        return True
    else:
        print("\n[MISSING] X-Ray model not found. Need to train.")
        return False

def train_model():
    """Train the X-Ray model"""
    print("\n" + "="*80)
    print("TRAINING X-RAY AI MODEL")
    print("="*80)
    print("\nThis will train a CNN model to:")
    print("  - Detect body parts (chest, arm, leg, hand, foot, spine)")
    print("  - Identify fractures")
    print("  - Provide confidence scores")
    print("\nTraining may take 5-10 minutes...")
    
    # First run a quick test
    print("\nRunning pre-flight checks...")
    try:
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, "test_xray_training.py"],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0:
            print("\n[WARNING] Pre-flight checks failed:")
            print(result.stdout)
            print(result.stderr)
            response = input("\nContinue anyway? (y/n): ")
            if response.lower() != 'y':
                return False
    except Exception as e:
        print(f"[WARNING] Pre-flight check error: {e}")
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return False
    
    try:
        from train_xray_model import main as train_main
        success = train_main()
        return success
    except ImportError as e:
        print(f"\n[ERROR] Import failed: {e}")
        print("\nPlease install missing dependencies:")
        print("  pip install tensorflow Pillow scikit-learn numpy")
        return False
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        print("\nFull error traceback:")
        traceback.print_exc()
        print("\n" + "="*80)
        print("TROUBLESHOOTING TIPS")
        print("="*80)
        print("\n1. Check if TensorFlow is installed:")
        print("   python -c 'import tensorflow; print(tensorflow.__version__)'")
        print("\n2. Try installing dependencies:")
        print("   pip install --upgrade tensorflow Pillow scikit-learn numpy")
        print("\n3. If memory issues, reduce training data:")
        print("   Edit train_xray_model.py: change n_samples=2000 to n_samples=1000")
        print("\n4. Check Python version (requires 3.8+):")
        print("   python --version")
        return False

def main():
    print("="*80)
    print("X-RAY AI MODEL SETUP")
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
    
    print("\n[3/3] Checking X-Ray model...")
    if not check_model():
        print("\nTraining X-Ray model...")
        if train_model():
            print("\n" + "="*80)
            print("[SUCCESS] X-Ray AI Model is ready!")
            print("="*80)
            print("\nThe X-Ray analyzer will now use AI predictions.")
        else:
            print("\n[FAILED] Model training failed.")
    else:
        print("\n" + "="*80)
        print("[SUCCESS] X-Ray AI Model is ready!")
        print("="*80)
        print("\nThe analyzer will use the trained model automatically.")

if __name__ == "__main__":
    main()

